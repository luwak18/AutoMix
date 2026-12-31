"""GPU-accelerated local-region 4-stem separation using Demucs (htdemucs) with disk caching."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

STEM_NAMES = ("drums", "bass", "vocals", "other")

# Ensure all model weights/caches stay on D:\AutoMix\.cache\ (never on C:)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_CACHE_ROOT = _REPO_ROOT / ".cache"
_STEM_CACHE_DIR = _CACHE_ROOT / "stems"


def _ensure_cache_env() -> None:
    _CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    (_CACHE_ROOT / "torch").mkdir(parents=True, exist_ok=True)
    (_CACHE_ROOT / "hf").mkdir(parents=True, exist_ok=True)
    _STEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(_CACHE_ROOT / "torch"))
    os.environ.setdefault("HF_HOME", str(_CACHE_ROOT / "hf"))
    os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))


_ensure_cache_env()

_MODEL_CACHE: dict[tuple[str, str], object] = {}


def get_compute_device(prefer_gpu: bool = True) -> str:
    """Return 'cuda' if a real CUDA tensor op succeeds, else 'cpu'."""
    if not prefer_gpu:
        return "cpu"
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        t = torch.ones(1, device="cuda")
        _ = (t + 1.0).item()
        return "cuda"
    except Exception:
        return "cpu"


def _load_demucs_model(model_name: str = "htdemucs", device: str | None = None):
    """Load and cache a Demucs model instance on the target device."""
    _ensure_cache_env()
    target_device = device or get_compute_device()
    key = (model_name, target_device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key], target_device

    from demucs.pretrained import get_model

    model = get_model(model_name)
    model.to(target_device).eval()
    _MODEL_CACHE[key] = model
    return model, target_device


def _ensure_stereo_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2, :]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _resample_stereo(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    from math import gcd

    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    out = resample_poly(audio.astype(np.float64), up, down, axis=-1)
    return np.ascontiguousarray(out, dtype=np.float32)


def _cache_path_for(cache_key: str, model_name: str) -> Path:
    digest = hashlib.sha256(f"{model_name}:{cache_key}".encode("utf-8")).hexdigest()[:24]
    return _STEM_CACHE_DIR / f"{digest}.npz"


def separate_segment(
    audio: np.ndarray,
    sr: int,
    cache_key: str | None = None,
    model_name: str = "htdemucs",
) -> dict[str, np.ndarray]:
    """Separate stereo audio (2, N) into {'drums', 'bass', 'vocals', 'other'} float32 arrays."""
    _ensure_cache_env()
    stereo = _ensure_stereo_float32(audio)
    orig_len = stereo.shape[1]

    cache_file = _cache_path_for(cache_key, model_name) if cache_key else None
    if cache_file is not None and cache_file.is_file():
        try:
            with np.load(cache_file) as data:
                if all(k in data for k in STEM_NAMES) and data["drums"].shape == (2, orig_len):
                    return {k: np.ascontiguousarray(data[k], dtype=np.float32) for k in STEM_NAMES}
        except Exception:
            pass

    import torch
    from demucs.apply import apply_model

    model, device = _load_demucs_model(model_name=model_name)
    model_sr = int(model.samplerate)
    work = _resample_stereo(stereo, sr, model_sr) if sr != model_sr else stereo

    wav = torch.from_numpy(work).unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        sources_tensor = apply_model(
            model,
            wav,
            device=device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
        )
    if device == "cuda":
        torch.cuda.synchronize()

    sources_np = sources_tensor.squeeze(0).detach().cpu().numpy()
    result: dict[str, np.ndarray] = {}
    for idx, src_name in enumerate(model.sources):
        arr = _ensure_stereo_float32(sources_np[idx])
        if sr != model_sr:
            arr = _resample_stereo(arr, model_sr, sr)
        if arr.shape[1] > orig_len:
            arr = arr[:, :orig_len]
        elif arr.shape[1] < orig_len:
            pad = np.zeros((2, orig_len - arr.shape[1]), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=1)
        result[str(src_name)] = np.ascontiguousarray(arr, dtype=np.float32)

    for k in STEM_NAMES:
        result.setdefault(k, np.zeros((2, orig_len), dtype=np.float32))

    if cache_file is not None:
        try:
            _STEM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_file,
                **{k: result[k].astype(np.float16) for k in STEM_NAMES},
            )
        except Exception:
            pass

    return result


def separate_track_slice(
    full_audio: np.ndarray,
    sr: int,
    start_sample: int,
    length_samples: int,
    track_id: str,
    pad_sec: float = 2.0,
    model_name: str = "htdemucs",
) -> dict[str, np.ndarray]:
    """Separate [start_sample : start_sample + length_samples] with context padding on both sides."""
    stereo = _ensure_stereo_float32(full_audio)
    total = stereo.shape[1]
    start_sample = int(max(0, min(start_sample, total)))
    length_samples = int(max(1, length_samples))
    end_sample = min(total, start_sample + length_samples)

    pad = int(round(max(0.0, pad_sec) * sr))
    ctx_start = max(0, start_sample - pad)
    ctx_end = min(total, end_sample + pad)
    ctx_audio = stereo[:, ctx_start:ctx_end]

    cache_key = f"{track_id}:{sr}:{ctx_start}:{ctx_end}:{start_sample}:{length_samples}"
    ctx_stems = separate_segment(ctx_audio, sr, cache_key=cache_key, model_name=model_name)

    rel_start = start_sample - ctx_start
    rel_end = rel_start + (end_sample - start_sample)
    out: dict[str, np.ndarray] = {}
    for k in STEM_NAMES:
        seg = ctx_stems[k][:, rel_start:rel_end]
        if seg.shape[1] < length_samples:
            seg = np.concatenate([seg, np.zeros((2, length_samples - seg.shape[1]), dtype=np.float32)], axis=1)
        out[k] = np.ascontiguousarray(seg, dtype=np.float32)
    return out


def analyze_stem_activity(stems: dict[str, np.ndarray], sr: int, n_bars: int) -> dict[str, list[float]]:
    """Compute per-bar RMS dB activity for each of the 4 stems."""
    n_bars = max(1, int(n_bars))
    activity: dict[str, list[float]] = {}
    for name in STEM_NAMES:
        arr = stems.get(name)
        if arr is None or arr.size == 0:
            activity[name] = [-90.0] * n_bars
            continue
        n = arr.shape[1]
        vals: list[float] = []
        for b in range(n_bars):
            s0 = int(round(b * n / n_bars))
            s1 = int(round((b + 1) * n / n_bars))
            if s1 <= s0:
                vals.append(-90.0)
                continue
            seg = arr[:, s0:s1].astype(np.float64)
            rms = float(np.sqrt(np.mean(np.square(seg)) + 1e-12))
            vals.append(round(float(20.0 * np.log10(max(rms, 1e-9))), 1))
        activity[name] = vals
    return activity
