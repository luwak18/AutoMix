"""Tests for AutoMix v0.6: Curves, PersonalDJNet instant training, Live Session, and Curve Studio API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from automix import learner
from automix.curves import (
    CURVE_KEYS,
    CURVE_VECTOR_DIM,
    N_CURVE_POINTS,
    curves_to_vector,
    get_preset_curves,
    vector_to_curves,
)
from automix.io_audio import TARGET_SR, save_audio
from automix.models import TrackAnalysis
from automix.web.server import create_app

SR = TARGET_SR


def _make_analysis(title: str, path: str, bpm: float = 123.0, n_bars: int = 128) -> TrackAnalysis:
    beat_sec = 60.0 / bpm
    return TrackAnalysis(
        path=path,
        title=title,
        duration_sec=float(n_bars * 4 * beat_sec),
        sample_rate=SR,
        bpm=bpm,
        beat_times=[float(i * beat_sec) for i in range(n_bars * 4)],
        downbeat_times=[float(i * 4 * beat_sec) for i in range(n_bars)],
        bar_energies=[0.3] * n_bars,
        bar_bass_energies=[0.25] * n_bars,
        key_name="G major",
        camelot="9B",
        body_rms_db=-8.0,
        mix_in_bar=0,
        mix_out_bar=n_bars - 32,
        intro_end_bar=16,
        outro_start_bar=n_bars - 16,
        phrase_anchor_bar=0,
        groove_in_bar=0,
        active_end_bar=n_bars,
    )


def _make_kick_wav(bpm: float = 124.0, dur_sec: float = 14.0) -> np.ndarray:
    n = int(round(dur_sec * SR))
    sig = np.zeros(n, dtype=np.float32)
    beat_sec = 60.0 / bpm
    kl = int(0.2 * SR)
    tk = np.arange(kl, dtype=np.float64) / SR
    kw = (np.sin(2.0 * np.pi * 60.0 * tk) * np.exp(-tk * 14.0) * 0.85).astype(np.float32)
    t = 0.0
    while t + 0.01 < dur_sec:
        pos = int(round(t * SR))
        end = min(n, pos + kl)
        sig[pos:end] += kw[: end - pos]
        t += beat_sec
    return np.stack([sig, sig], axis=0)


def test_curves_roundtrip_and_presets() -> None:
    preset = get_preset_curves("stem_progressive")
    assert set(preset.keys()) == set(CURVE_KEYS)
    assert all(len(v) == N_CURVE_POINTS for v in preset.values())

    vec = curves_to_vector(preset)
    assert vec.shape == (CURVE_VECTOR_DIM,)
    back = vector_to_curves(vec)
    for k in CURVE_KEYS:
        assert np.allclose(preset[k], back[k], atol=1e-4)


def test_personal_dj_train_and_predict(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(learner, "DATASET_PATH", tmp_path / "demos.jsonl")
    monkeypatch.setattr(learner, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(learner, "MODEL_PATH", tmp_path / "models" / "temporal_dj_v2.pt")
    monkeypatch.setattr(learner, "MODEL_META_PATH", tmp_path / "models" / "temporal_dj_v2_meta.json")

    ta = _make_analysis("A", "a.wav", bpm=123.0)
    tb = _make_analysis("B", "b.wav", bpm=124.0)

    # Create a distinctive target curve: heavy early echo & muted A vocals
    custom = get_preset_curves("stem_progressive")
    custom["a_echo"] = [0.95] * N_CURVE_POINTS
    custom["a_vocals"] = [0.05] * N_CURVE_POINTS

    demo = learner.save_user_demo(
        ta, tb, overlap_bars=16, mix_out_offset_bars=0, mix_in_offset_bars=0, curves=custom, note="test"
    )
    assert demo["demo_id"]

    metrics = learner.train_personal_model(epochs=160, lr=5e-3)
    assert metrics["trained"] is True
    assert metrics["demo_count"] == 1
    assert metrics["loss_end"] < metrics["loss_start"]

    pred, pmeta = learner.predict_personal_curves(ta, tb)
    assert pmeta["trained"] is True
    assert pmeta["demo_count"] == 1
    assert float(np.mean(pred["a_echo"])) > 0.65
    assert float(np.mean(pred["a_vocals"])) < 0.35

    assert learner.delete_user_demo(demo["demo_id"]) is True
    assert learner.get_model_status()["demo_count"] == 0


def test_v06_web_api_endpoints(tmp_path: Path) -> None:
    music_dir = tmp_path / "music"
    out_dir = tmp_path / "outputs"
    music_dir.mkdir()
    out_dir.mkdir()

    t1 = music_dir / "t1.wav"
    t2 = music_dir / "t2.wav"
    save_audio(t1, _make_kick_wav(123.0, 14.0), SR)
    save_audio(t2, _make_kick_wav(124.0, 14.0), SR)

    app = create_app(music_dir=music_dir, outputs_dir=out_dir)
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["version"] == "0.8.0"

    ov = client.get("/api/track_overview", params={"path": str(t1)})
    assert ov.status_code == 200
    assert len(ov.json()["peaks"]) == 240
    assert ov.json()["num_bars"] > 0

    pr = client.get("/api/curves/presets")
    assert pr.status_code == 200
    assert "stem_progressive" in pr.json()["presets"]

    ts = client.get("/api/train/status")
    assert ts.status_code == 200

    # Track audio streaming
    ta_resp = client.get("/api/track_audio", params={"path": str(t1)})
    assert ta_resp.status_code == 200 and len(ta_resp.content) > 1000

    # Plan live session (use bass_swap for quick test without downloading/running Demucs)
    sess = client.post(
        "/api/session/plan",
        json={"paths": [str(t1), str(t2)], "style": "bass_swap", "bars": 4, "reorder": False, "use_stems": False},
    )
    assert sess.status_code == 200
    sid = sess.json()["session_id"]
    poll = client.get(f"/api/session/{sid}")
    assert poll.status_code == 200
    assert len(poll.json()["transitions"]) == 1


def test_prepare_studio_stem_deck_and_endpoint(tmp_path: Path, monkeypatch) -> None:
    import soundfile as sf

    from automix.mixer import prepare_studio_stem_deck
    from automix.web import server as web_server

    ta = _make_analysis("A", "a.wav", bpm=123.0, n_bars=48)
    tb = _make_analysis("B", "b.wav", bpm=124.0, n_bars=48)
    bars = 8
    n_a = int(round(bars * 4 * (60.0 / 123.0) * SR))
    n_b = int(round(bars * 4 * (60.0 / 124.0) * SR))
    mock_a = {k: _make_kick_wav(123.0, n_a / SR)[:, :n_a] for k in ("drums", "bass", "other", "vocals")}
    mock_b = {k: _make_kick_wav(124.0, n_b / SR)[:, :n_b] for k in ("drums", "bass", "other", "vocals")}

    deck_root = tmp_path / "studio_decks"
    deck_id = "0123456789abcdef"
    deck_dir = deck_root / deck_id
    meta1 = prepare_studio_stem_deck(ta, tb, overlap_bars=bars, deck_dir=deck_dir, stems_a=mock_a, stems_b=mock_b)
    assert meta1["cached"] is False
    assert meta1["num_samples"] == n_a
    for prefix in ("a", "b"):
        for nm in ("drums", "bass", "other", "vocals"):
            wav_p = deck_dir / f"{prefix}_{nm}.wav"
            assert wav_p.is_file()
            data, sr = sf.read(str(wav_p))
            assert sr == SR and data.shape == (n_a, 2)

    meta2 = prepare_studio_stem_deck(ta, tb, overlap_bars=bars, deck_dir=deck_dir, stems_a=mock_a, stems_b=mock_b)
    assert meta2["cached"] is True

    monkeypatch.setattr(web_server, "_STUDIO_DECKS_DIR", deck_root)
    app = web_server.create_app(music_dir=tmp_path, outputs_dir=tmp_path / "out")
    client = TestClient(app)

    ok = client.get(f"/api/studio/stem/{deck_id}/a_drums.wav")
    assert ok.status_code == 200 and len(ok.content) > 1000
    bad_name = client.get(f"/api/studio/stem/{deck_id}/evil.wav")
    assert bad_name.status_code == 400
    bad_id = client.get("/api/studio/stem/../../etc/a_drums.wav")
    assert bad_id.status_code in (400, 404)


def test_prepare_studio_deck_with_lead_bars_and_peaks(tmp_path: Path) -> None:
    import soundfile as sf

    from automix.mixer import prepare_studio_stem_deck

    ta = _make_analysis("A", "a.wav", bpm=123.0, n_bars=48)
    tb = _make_analysis("B", "b.wav", bpm=124.0, n_bars=48)
    ov_bars = 8
    lead_bars = 4
    bar_sec_a = 4.0 * 60.0 / 123.0
    bar_sec_b = 4.0 * 60.0 / 124.0
    n_total_a = int(round((lead_bars + ov_bars + lead_bars) * bar_sec_a * SR))
    n_active_b = int(round((ov_bars + lead_bars) * bar_sec_b * SR))

    mock_a = {k: _make_kick_wav(123.0, n_total_a / SR + 0.5)[:, :n_total_a] for k in ("drums", "bass", "other", "vocals")}
    mock_b = {k: _make_kick_wav(124.0, n_active_b / SR + 0.5)[:, :n_active_b] for k in ("drums", "bass", "other", "vocals")}

    deck_dir = tmp_path / "lead_deck"
    meta = prepare_studio_stem_deck(
        ta,
        tb,
        overlap_bars=ov_bars,
        deck_dir=deck_dir,
        mix_out_bar_a=12,
        mix_in_bar_b=4,
        lead_bars=lead_bars,
        stems_a=mock_a,
        stems_b=mock_b,
    )
    assert meta["overlap_start_sec"] > 0.0
    assert meta["overlap_end_sec"] < meta["duration_sec"]
    assert len(meta["peaks_a"]) == 400
    assert len(meta["peaks_b"]) == 400
    for prefix in ("a", "b"):
        for nm in ("drums", "bass", "other", "vocals"):
            d, sr = sf.read(str(deck_dir / f"{prefix}_{nm}.wav"))
            assert sr == SR and d.shape == (meta["num_samples"], 2)


