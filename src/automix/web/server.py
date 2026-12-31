"""FastAPI backend for AutoMix v0.6 local Web DJ Player, Curve Studio & PersonalDJNet."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..analyzer import analyze_track
from ..curves import get_all_presets, normalize_curves
from ..io_audio import SUPPORTED_EXTENSIONS, discover_audio_files, load_audio
from ..learner import (
    delete_user_demo,
    get_model_status,
    predict_personal_curves,
    save_user_demo,
    train_personal_model,
)
from ..mixer import mix_playlist, prepare_studio_stem_deck, render_single_transition_bridge
from ..models import TrackAnalysis, TransitionStyle
from ..planner import order_playlist, plan_transition

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CACHE_ROOT = _REPO_ROOT / ".cache"
_ANALYSIS_CACHE_DIR = _CACHE_ROOT / "analysis"
_WAVEFORM_CACHE_DIR = _CACHE_ROOT / "waveforms"
_STUDIO_DECKS_DIR = _CACHE_ROOT / "studio_decks"
_ALLOWED_STEM_FILES = {
    "a_drums.wav",
    "a_bass.wav",
    "a_other.wav",
    "a_vocals.wav",
    "b_drums.wav",
    "b_bass.wav",
    "b_other.wav",
    "b_vocals.wav",
}
_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def _safe_filename(name: str, default_ext: str = ".wav") -> str:
    stem = Path(name).stem
    ext = Path(name).suffix.lower() or default_ext
    if ext not in {".wav", ".mp3", ".flac", ".ogg"}:
        ext = default_ext
    cleaned = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", stem).strip("_")
    return f"{cleaned or 'automix_render'}{ext}"


def _media_type(path: Path) -> str:
    return {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".opus": "audio/opus",
    }.get(path.suffix.lower(), "application/octet-stream")


def _downsample_envelope(values: list[float], bins: int = 64) -> list[float]:
    if not values:
        return [0.0] * bins
    arr = np.asarray(values, dtype=np.float64)
    mx = float(np.max(arr)) if arr.size else 1.0
    if mx > 1e-8:
        arr = arr / mx
    idxs = np.linspace(0, len(arr) - 1, bins)
    sampled = np.interp(idxs, np.arange(len(arr)), arr)
    return [round(float(v), 3) for v in sampled]


def _analysis_cache_key(path: Path) -> Path:
    st = path.stat()
    raw = f"v0.6:{path.resolve()}:{st.st_size}:{st.st_mtime_ns}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return _ANALYSIS_CACHE_DIR / f"{digest}.json"


def _get_cached_analysis(path: Path) -> TrackAnalysis:
    _ensure_dirs(_ANALYSIS_CACHE_DIR)
    cpath = _analysis_cache_key(path)
    if cpath.is_file():
        try:
            data = json.loads(cpath.read_text(encoding="utf-8"))
            return TrackAnalysis(**data)
        except Exception:
            pass
    analysis = analyze_track(path)
    try:
        cpath.write_text(json.dumps(asdict(analysis), ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return analysis


def _track_payload(a: TrackAnalysis) -> dict[str, Any]:
    summary = a.to_summary_dict()
    summary["energy_bars"] = _downsample_envelope(a.bar_energies, 64)
    summary["audio_url"] = f"/api/track_audio?path={quote(a.path, safe='')}"
    return summary


def _compute_waveform_peaks(audio_path: Path, bins: int = 800) -> dict[str, Any]:
    _ensure_dirs(_WAVEFORM_CACHE_DIR)
    st = audio_path.stat()
    raw = f"wf:{audio_path.resolve()}:{st.st_size}:{st.st_mtime_ns}:{bins}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    cache_file = _WAVEFORM_CACHE_DIR / f"{digest}.json"
    if cache_file.is_file():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    stereo, sr = load_audio(audio_path)
    mono = np.mean(stereo, axis=0)
    n = mono.shape[0]
    dur = float(n / sr) if sr > 0 else 0.0
    if n == 0:
        peaks = [0.0] * bins
    else:
        edges = np.linspace(0, n, bins + 1, dtype=np.int64)
        raw_peaks = np.zeros(bins, dtype=np.float32)
        for i in range(bins):
            s0, s1 = int(edges[i]), int(edges[i + 1])
            if s1 > s0:
                raw_peaks[i] = float(np.max(np.abs(mono[s0:s1])))
        mx = float(np.max(raw_peaks)) if raw_peaks.size else 1.0
        if mx > 1e-8:
            raw_peaks = raw_peaks / mx
        peaks = [round(float(v), 3) for v in raw_peaks]

    payload = {"duration_sec": round(dur, 3), "sample_rate": sr, "peaks": peaks}
    try:
        cache_file.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass
    return payload


def _get_device_label() -> dict[str, str]:
    try:
        from ..stems import get_compute_device

        dev = get_compute_device()
        if dev == "cuda":
            import torch

            return {"device": "cuda", "label": f"CUDA · {torch.cuda.get_device_name(0)}"}
        return {"device": "cpu", "label": "CPU"}
    except Exception:
        return {"device": "cpu", "label": "CPU"}


class ScanRequest(BaseModel):
    folder: str


class ReorderRequest(BaseModel):
    paths: list[str]


class RenderRequest(BaseModel):
    paths: list[str]
    style: TransitionStyle = "auto"
    bars: int | None = None
    reorder: bool = True
    preview_only: bool = True
    use_stems: bool = False
    output_name: str | None = None


class SessionPlanRequest(BaseModel):
    paths: list[str]
    style: TransitionStyle = "auto"
    bars: int | None = None
    reorder: bool = True
    use_stems: bool = True


class StudioAuditionRequest(BaseModel):
    track_a_path: str
    track_b_path: str
    mix_out_bar_a: int | None = None
    mix_in_bar_b: int | None = None
    overlap_bars: int = 32
    curves: dict[str, list[float]]


class StudioPredictRequest(BaseModel):
    track_a_path: str
    track_b_path: str
    mix_out_bar_a: int | None = None
    mix_in_bar_b: int | None = None
    overlap_bars: int = 32
    lead_bars: int = 4
    beat_offset_b: float = 0.0


class StudioPrepareRequest(BaseModel):
    track_a_path: str
    track_b_path: str
    mix_out_bar_a: int | None = None
    mix_in_bar_b: int | None = None
    overlap_bars: int = 32
    lead_bars: int = 4
    beat_offset_b: float = 0.0


class TrainDemoRequest(BaseModel):
    track_a_path: str
    track_b_path: str
    mix_out_bar_a: int | None = None
    mix_in_bar_b: int | None = None
    overlap_bars: int = 32
    lead_bars: int = 4
    beat_offset_b: float = 0.0
    curves: dict[str, list[float]]
    note: str = ""


def create_app(music_dir: Path | str | None = None, outputs_dir: Path | str | None = None) -> FastAPI:
    """Create the FastAPI app for AutoMix v0.6."""
    out_dir_init = Path(outputs_dir or (_REPO_ROOT / "outputs")).resolve()
    bridges_dir = out_dir_init / "_bridges"
    state: dict[str, Any] = {
        "music_dir": Path(music_dir or (_REPO_ROOT / "music")).resolve(),
        "outputs_dir": out_dir_init,
        "bridges_dir": bridges_dir,
        "jobs": {},
        "jobs_lock": threading.Lock(),
        "sessions": {},
        "sessions_lock": threading.Lock(),
    }
    _ensure_dirs(state["music_dir"], state["outputs_dir"], bridges_dir, _ANALYSIS_CACHE_DIR, _WAVEFORM_CACHE_DIR, _STUDIO_DECKS_DIR)
    device_info = _get_device_label()

    app = FastAPI(title="AutoMix v0.8 Local AI DJ Console", version="0.8.0")
    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        if not html_path.is_file():
            raise HTTPException(status_code=404, detail="index.html not found")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.8.0",
            "device": device_info["device"],
            "device_label": device_info["label"],
            "music_dir": str(state["music_dir"]),
            "outputs_dir": str(state["outputs_dir"]),
            "model_status": get_model_status(),
        }

    def _scan_tracks(folder: Path) -> list[dict[str, Any]]:
        dirs: list[Path] = []
        if folder.is_dir():
            dirs.append(folder)
        tracks_fallback = _REPO_ROOT / "tracks"
        if tracks_fallback.is_dir() and tracks_fallback.resolve() != folder.resolve():
            dirs.append(tracks_fallback)
        if not dirs:
            return []
        files = discover_audio_files(dirs)
        return [_track_payload(_get_cached_analysis(fp)) for fp in files]

    @app.get("/api/library")
    def get_library() -> dict[str, Any]:
        tracks = _scan_tracks(state["music_dir"])
        return {"music_dir": str(state["music_dir"]), "tracks": tracks}

    @app.post("/api/scan")
    def scan_folder(req: ScanRequest) -> dict[str, Any]:
        target = Path(req.folder).expanduser().resolve()
        if not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Folder does not exist: {target}")
        state["music_dir"] = target
        tracks = _scan_tracks(target)
        return {"music_dir": str(target), "tracks": tracks}

    @app.post("/api/upload")
    async def upload_tracks(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        saved: list[dict[str, Any]] = []
        for uf in files:
            raw_name = Path(uf.filename or "upload.wav").name
            ext = Path(raw_name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            dest = state["music_dir"] / raw_name
            content = await uf.read()
            dest.write_bytes(content)
            saved.append(_track_payload(_get_cached_analysis(dest)))
        if not saved:
            raise HTTPException(status_code=400, detail="No supported audio files uploaded.")
        return {"uploaded": saved}

    @app.post("/api/reorder")
    def reorder_tracks(req: ReorderRequest) -> dict[str, Any]:
        if not req.paths:
            return {"tracks": []}
        analyses = [_get_cached_analysis(Path(p)) for p in req.paths if Path(p).is_file()]
        ordered = order_playlist(analyses)
        return {"tracks": [_track_payload(t) for t in ordered]}

    @app.get("/api/track_audio")
    def stream_track_audio(path: str = Query(...)) -> FileResponse:
        target = Path(path).resolve()
        if not target.is_file() or target.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=404, detail="Audio track not found")
        return FileResponse(str(target), media_type=_media_type(target), filename=target.name)

    @app.get("/api/track_overview")
    def track_overview(path: str = Query(...)) -> dict[str, Any]:
        target = Path(path).resolve()
        if not target.is_file() or target.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=404, detail="Audio track not found")
        ta = _get_cached_analysis(target)
        wf = _compute_waveform_peaks(target, bins=240)
        return {
            "path": ta.path,
            "title": ta.title,
            "duration_sec": round(ta.duration_sec, 3),
            "bpm": ta.bpm,
            "key_name": ta.key_name,
            "camelot": ta.camelot,
            "num_bars": ta.num_bars,
            "body_rms_db": round(ta.body_rms_db, 2),
            "downbeat_times": [round(float(t), 4) for t in ta.downbeat_times],
            "mix_in_bar": ta.mix_in_bar,
            "groove_in_bar": ta.groove_in_bar,
            "intro_end_bar": ta.intro_end_bar,
            "outro_start_bar": ta.outro_start_bar,
            "mix_out_bar": ta.mix_out_bar,
            "active_end_bar": ta.active_end_bar,
            "peaks": wf["peaks"],
        }

    # ---------------- Live Continuous AutoMix Session ----------------
    @app.post("/api/session/plan")
    def plan_session(req: SessionPlanRequest) -> dict[str, Any]:
        valid_paths = [Path(p) for p in req.paths if Path(p).is_file()]
        if len(valid_paths) < 2:
            raise HTTPException(status_code=400, detail="Select at least 2 tracks for continuous AutoMix.")

        analyses = [_get_cached_analysis(p) for p in valid_paths]
        if req.reorder:
            analyses = order_playlist(analyses)

        session_id = uuid.uuid4().hex[:10]
        plans = [
            plan_transition(
                analyses[i],
                analyses[i + 1],
                style=req.style,
                preferred_bars=req.bars,
                use_stems=req.use_stems,
            )
            for i in range(len(analyses) - 1)
        ]

        transitions: list[dict[str, Any]] = []
        for i, pl in enumerate(plans):
            transitions.append(
                {
                    "index": i,
                    "status": "pending",
                    "style": pl.style,
                    "overlap_bars": pl.overlap_bars,
                    "track_a_title": analyses[i].title,
                    "track_b_title": analyses[i + 1].title,
                    "a_cut_sec": round(pl.mix_out_time_a, 3),
                    "b_resume_sec": None,
                    "bridge_duration_sec": None,
                    "bridge_url": None,
                    "gain_db_b": round(pl.gain_db_b, 2),
                    "error": None,
                    "meta": pl.to_dict(),
                }
            )

        session_rec: dict[str, Any] = {
            "session_id": session_id,
            "created_at": time.time(),
            "tracks": [_track_payload(t) for t in analyses],
            "transitions": transitions,
        }
        with state["sessions_lock"]:
            state["sessions"][session_id] = session_rec

        def _bg_render_bridges() -> None:
            os.environ.setdefault("TORCH_HOME", str(_CACHE_ROOT / "torch"))
            os.environ.setdefault("HF_HOME", str(_CACHE_ROOT / "hf"))
            os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
            for i, pl in enumerate(plans):
                with state["sessions_lock"]:
                    state["sessions"][session_id]["transitions"][i]["status"] = "rendering"
                bridge_file = state["bridges_dir"] / f"{session_id}_tr_{i}.wav"
                try:
                    res = render_single_transition_bridge(
                        track_a=analyses[i],
                        track_b=analyses[i + 1],
                        style=req.style,
                        overlap_bars=req.bars,
                        output_bridge_path=bridge_file,
                        preview_mode=False,
                        use_stems=req.use_stems,
                    )
                    with state["sessions_lock"]:
                        tr = state["sessions"][session_id]["transitions"][i]
                        tr["status"] = "ready"
                        tr["a_cut_sec"] = res["a_cut_sec"]
                        tr["b_resume_sec"] = res["b_resume_sec"]
                        tr["bridge_duration_sec"] = res["bridge_duration_sec"]
                        tr["gain_db_b"] = res["gain_db_b"]
                        tr["bridge_url"] = f"/api/bridge/{bridge_file.name}"
                        tr["meta"] = res["report"]["transitions"][0]
                except Exception as exc:
                    with state["sessions_lock"]:
                        tr = state["sessions"][session_id]["transitions"][i]
                        tr["status"] = "error"
                        tr["error"] = str(exc)

        threading.Thread(target=_bg_render_bridges, daemon=True).start()
        return session_rec

    @app.get("/api/session/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        with state["sessions_lock"]:
            rec = state["sessions"].get(session_id)
            if rec is None:
                raise HTTPException(status_code=404, detail="Session not found")
            return json.loads(json.dumps(rec))

    @app.get("/api/bridge/{filename}")
    def serve_bridge(filename: str) -> FileResponse:
        clean = Path(filename).name
        if clean != filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        target = (state["bridges_dir"] / clean).resolve()
        if target.parent != state["bridges_dir"].resolve() or not target.is_file():
            raise HTTPException(status_code=404, detail="Bridge file not found")
        return FileResponse(str(target), media_type=_media_type(target), filename=target.name)

    # ---------------- Curve Studio & Instant PersonalDJNet Training ----------------
    @app.get("/api/curves/presets")
    def get_presets() -> dict[str, Any]:
        return {"presets": get_all_presets(), "model_status": get_model_status()}

    def _studio_deck_id(
        pa: Path,
        pb: Path,
        out_bar: int | None,
        in_bar: int | None,
        overlap_bars: int,
        lead_bars: int = 0,
        beat_offset_b: float = 0.0,
    ) -> str:
        raw_key = (
            f"v0.8:{pa}:{pa.stat().st_size}:{pb}:{pb.stat().st_size}:"
            f"{out_bar}:{in_bar}:{overlap_bars}:{int(lead_bars)}:{round(float(beat_offset_b), 2)}"
        )
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]

    def _load_deck_stems_arrays(
        pa: Path,
        pb: Path,
        overlap_bars: int,
        out_bar: int | None,
        in_bar: int | None,
        lead_bars: int = 0,
        beat_offset_b: float = 0.0,
    ) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
        deck_id = _studio_deck_id(pa, pb, out_bar, in_bar, overlap_bars, lead_bars, beat_offset_b)
        deck_dir = _STUDIO_DECKS_DIR / deck_id
        if not deck_dir.is_dir() or not all((deck_dir / fn).is_file() for fn in _ALLOWED_STEM_FILES):
            return None, None
        try:
            import soundfile as sf

            meta_path = deck_dir / "meta.json"
            s0, s1 = 0, None
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                sr_m = int(meta.get("sample_rate", 44100))
                if "lead_in_samples" in meta and "overlap_samples" in meta:
                    s0 = int(meta["lead_in_samples"])
                    s1 = s0 + int(meta["overlap_samples"])
                elif "overlap_start_sec" in meta and "overlap_end_sec" in meta:
                    s0 = int(round(float(meta["overlap_start_sec"]) * sr_m))
                    s1 = int(round(float(meta["overlap_end_sec"]) * sr_m))

            sa: dict[str, np.ndarray] = {}
            sb: dict[str, np.ndarray] = {}
            for nm in ("drums", "bass", "other", "vocals"):
                da, _ = sf.read(str(deck_dir / f"a_{nm}.wav"), dtype="float32")
                db, _ = sf.read(str(deck_dir / f"b_{nm}.wav"), dtype="float32")
                a_arr = da.T if da.ndim == 2 else np.stack([da, da], axis=0)
                b_arr = db.T if db.ndim == 2 else np.stack([db, db], axis=0)
                sa[nm] = a_arr[:, s0:s1] if s1 is not None else a_arr
                sb[nm] = b_arr[:, s0:s1] if s1 is not None else b_arr
            return sa, sb
        except Exception:
            return None, None

    @app.post("/api/studio/predict")
    def studio_predict(req: StudioPredictRequest) -> dict[str, Any]:
        pa, pb = Path(req.track_a_path).resolve(), Path(req.track_b_path).resolve()
        if not pa.is_file() or not pb.is_file():
            raise HTTPException(status_code=400, detail="Invalid track paths.")
        ta = _get_cached_analysis(pa)
        tb = _get_cached_analysis(pb)
        sa, sb = _load_deck_stems_arrays(
            pa, pb, req.overlap_bars, req.mix_out_bar_a, req.mix_in_bar_b, req.lead_bars, req.beat_offset_b
        )
        curves, meta = predict_personal_curves(ta, tb, stems_a=sa, stems_b=sb, overlap_bars=req.overlap_bars)
        return {"curves": curves, "meta": meta}

    @app.post("/api/studio/prepare_stems")
    def studio_prepare_stems(req: StudioPrepareRequest) -> dict[str, Any]:
        pa, pb = Path(req.track_a_path).resolve(), Path(req.track_b_path).resolve()
        if not pa.is_file() or not pb.is_file():
            raise HTTPException(status_code=400, detail="Track A and Track B must be valid local files.")
        ta = _get_cached_analysis(pa)
        tb = _get_cached_analysis(pb)
        lead_bars = max(0, min(int(req.lead_bars), 8))
        beat_off = float(np.clip(req.beat_offset_b, -4.0, 4.0))
        deck_id = _studio_deck_id(pa, pb, req.mix_out_bar_a, req.mix_in_bar_b, req.overlap_bars, lead_bars, beat_off)
        deck_dir = _STUDIO_DECKS_DIR / deck_id
        meta = prepare_studio_stem_deck(
            track_a=ta,
            track_b=tb,
            overlap_bars=req.overlap_bars,
            deck_dir=deck_dir,
            mix_out_bar_a=req.mix_out_bar_a,
            mix_in_bar_b=req.mix_in_bar_b,
            lead_bars=lead_bars,
            beat_offset_b=beat_off,
        )
        urls = {fn[:-4]: f"/api/studio/stem/{deck_id}/{fn}" for fn in sorted(_ALLOWED_STEM_FILES)}
        return {"deck_id": deck_id, **meta, "urls": urls}

    @app.get("/api/studio/stem/{deck_id}/{stem_file}")
    def serve_studio_stem(deck_id: str, stem_file: str) -> FileResponse:
        if not re.fullmatch(r"[a-f0-9]{8,32}", deck_id):
            raise HTTPException(status_code=400, detail="Invalid deck_id")
        if stem_file not in _ALLOWED_STEM_FILES:
            raise HTTPException(status_code=400, detail="Invalid stem filename")
        target = (_STUDIO_DECKS_DIR / deck_id / stem_file).resolve()
        if target.parent != (_STUDIO_DECKS_DIR / deck_id).resolve() or not target.is_file():
            raise HTTPException(status_code=404, detail="Stem file not found")
        return FileResponse(str(target), media_type="audio/wav", filename=stem_file)

    @app.post("/api/studio/audition")
    def studio_audition(req: StudioAuditionRequest) -> dict[str, Any]:
        pa, pb = Path(req.track_a_path), Path(req.track_b_path)
        if not pa.is_file() or not pb.is_file():
            raise HTTPException(status_code=400, detail="Track A and Track B must be valid local files.")
        ta = _get_cached_analysis(pa)
        tb = _get_cached_analysis(pb)
        norm = normalize_curves(req.curves)
        ts = time.strftime("%H%M%S")
        out_path = state["outputs_dir"] / f"studio_audition_{req.overlap_bars}b_{ts}.wav"
        res = render_single_transition_bridge(
            track_a=ta,
            track_b=tb,
            style="stem_progressive",
            overlap_bars=req.overlap_bars,
            output_bridge_path=out_path,
            custom_curves=norm,
            mix_out_bar_a=req.mix_out_bar_a,
            mix_in_bar_b=req.mix_in_bar_b,
            preview_mode=True,
            preview_pad_sec=8.0,
            use_stems=True,
        )
        return {
            "filename": res["filename"],
            "report": res["report"],
            "curves": norm,
            "duration_sec": res["report"]["output_duration_sec"],
        }

    @app.get("/api/train/status")
    def train_status() -> dict[str, Any]:
        return get_model_status()

    @app.post("/api/train/demo")
    def save_and_train_demo(req: TrainDemoRequest) -> dict[str, Any]:
        pa, pb = Path(req.track_a_path).resolve(), Path(req.track_b_path).resolve()
        if not pa.is_file() or not pb.is_file():
            raise HTTPException(status_code=400, detail="Track A and Track B must be valid local files.")
        ta = _get_cached_analysis(pa)
        tb = _get_cached_analysis(pb)
        default_pl = plan_transition(ta, tb, style="stem_progressive", preferred_bars=req.overlap_bars, use_stems=True)
        out_bar_a = req.mix_out_bar_a if req.mix_out_bar_a is not None else default_pl.mix_out_bar_a
        in_bar_b = req.mix_in_bar_b if req.mix_in_bar_b is not None else default_pl.mix_in_bar_b
        out_off = int(out_bar_a - default_pl.mix_out_bar_a)
        in_off = int(in_bar_b - default_pl.mix_in_bar_b)

        sa, sb = _load_deck_stems_arrays(
            pa, pb, req.overlap_bars, req.mix_out_bar_a, req.mix_in_bar_b, req.lead_bars, req.beat_offset_b
        )
        demo = save_user_demo(
            track_a=ta,
            track_b=tb,
            overlap_bars=req.overlap_bars,
            mix_out_offset_bars=out_off,
            mix_in_offset_bars=in_off,
            curves=req.curves,
            note=req.note,
            stems_a=sa,
            stems_b=sb,
            mix_out_bar_a=out_bar_a,
            mix_in_bar_b=in_bar_b,
        )
        train_metrics = train_personal_model(profile="fast")
        return {
            "demo": demo,
            "train_metrics": train_metrics,
            "model_status": get_model_status(),
            "used_stem_features": bool(sa is not None and sb is not None),
        }

    @app.delete("/api/train/demo/{demo_id}")
    def remove_demo(demo_id: str) -> dict[str, Any]:
        removed = delete_user_demo(demo_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Demo not found")
        status = get_model_status()
        if status["demo_count"] > 0:
            train_personal_model(profile="fast")
            status = get_model_status()
        return {"deleted": True, "model_status": status}

    # ---------------- Batch Render Lab ----------------
    @app.post("/api/render")
    def start_render(req: RenderRequest) -> dict[str, Any]:
        valid_paths = [Path(p) for p in req.paths if Path(p).is_file()]
        if len(valid_paths) < 2:
            raise HTTPException(status_code=400, detail="Select at least 2 tracks to render a mix.")

        job_id = uuid.uuid4().hex[:12]
        ts = time.strftime("%H%M%S")
        mode_tag = "preview" if req.preview_only else "full"
        default_name = f"mix_{req.style}_{req.bars or 'auto'}b_{mode_tag}_{ts}.wav"
        filename = _safe_filename(req.output_name or default_name, default_ext=".wav")
        out_path = state["outputs_dir"] / filename

        job_record: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "message": f"Starting {req.style} render ({len(valid_paths)} tracks)...",
            "output_name": filename,
            "started_at": time.time(),
            "report": None,
            "error": None,
        }
        with state["jobs_lock"]:
            state["jobs"][job_id] = job_record

        def _worker() -> None:
            try:
                os.environ.setdefault("TORCH_HOME", str(_CACHE_ROOT / "torch"))
                os.environ.setdefault("HF_HOME", str(_CACHE_ROOT / "hf"))
                os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
                with state["jobs_lock"]:
                    state["jobs"][job_id]["message"] = (
                        "Analyzing tracks & rendering transition (Demucs GPU stems if enabled)..."
                    )
                report = mix_playlist(
                    track_paths=valid_paths,
                    output_path=out_path,
                    style=req.style,
                    overlap_bars=req.bars,
                    reorder=req.reorder,
                    preview_only=req.preview_only,
                    use_stems=req.use_stems,
                )
                with state["jobs_lock"]:
                    state["jobs"][job_id]["status"] = "done"
                    state["jobs"][job_id]["message"] = f"Rendered {filename} ({report['output_duration_sec']:.1f}s)"
                    state["jobs"][job_id]["report"] = report
                    state["jobs"][job_id]["finished_at"] = time.time()
            except Exception as exc:
                with state["jobs_lock"]:
                    state["jobs"][job_id]["status"] = "error"
                    state["jobs"][job_id]["error"] = str(exc)
                    state["jobs"][job_id]["message"] = f"Error: {exc}"
                    state["jobs"][job_id]["finished_at"] = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": "running", "output_name": filename}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        with state["jobs_lock"]:
            rec = state["jobs"].get(job_id)
            if rec is None:
                raise HTTPException(status_code=404, detail="Job not found")
            return dict(rec)

    @app.get("/api/renders")
    def list_renders() -> dict[str, Any]:
        out_dir: Path = state["outputs_dir"]
        items: list[dict[str, Any]] = []
        if out_dir.is_dir():
            audio_files = [
                p
                for p in out_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}
            ]
            audio_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for fp in audio_files:
                rep_path = fp.with_name(f"{fp.stem}_report.json")
                report = None
                if rep_path.is_file():
                    try:
                        report = json.loads(rep_path.read_text(encoding="utf-8"))
                    except Exception:
                        report = None
                st = fp.stat()
                items.append(
                    {
                        "filename": fp.name,
                        "size_mb": round(st.st_size / (1024 * 1024), 2),
                        "mtime": st.st_mtime,
                        "duration_sec": report.get("output_duration_sec") if report else None,
                        "version": report.get("version") if report else None,
                        "preview_only": report.get("preview_only") if report else None,
                        "report": report,
                    }
                )
        return {"outputs_dir": str(out_dir), "renders": items}

    def _safe_output_path(filename: str) -> Path:
        clean = Path(filename).name
        if clean != filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        target = (state["outputs_dir"] / clean).resolve()
        if target.parent != state["outputs_dir"].resolve() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return target

    @app.get("/api/audio/{filename}")
    def serve_audio(filename: str) -> FileResponse:
        target = _safe_output_path(filename)
        return FileResponse(str(target), media_type=_media_type(target), filename=target.name)

    @app.get("/api/waveform/{filename}")
    def get_waveform(filename: str) -> dict[str, Any]:
        target = _safe_output_path(filename)
        wf = _compute_waveform_peaks(target, bins=800)
        rep_path = target.with_name(f"{target.stem}_report.json")
        report = None
        if rep_path.is_file():
            try:
                report = json.loads(rep_path.read_text(encoding="utf-8"))
            except Exception:
                report = None
        wf["filename"] = target.name
        wf["report"] = report
        return wf

    return app
