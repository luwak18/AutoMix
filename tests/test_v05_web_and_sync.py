"""Tests for AutoMix v0.5: Kick Phase Lock, loop_build_drop, and local Web API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from automix.dsp import find_kick_phase_lag, shift_stereo_padded
from automix.io_audio import TARGET_SR, save_audio
from automix.mixer import render_transition
from automix.models import TransitionPlan
from automix.web.server import create_app

SR = TARGET_SR


def _make_kick_train(bpm: float = 124.0, duration_sec: float = 10.0) -> np.ndarray:
    n = int(round(duration_sec * SR))
    sig = np.zeros(n, dtype=np.float32)
    beat_sec = 60.0 / bpm
    kick_len = int(0.22 * SR)
    tk = np.arange(kick_len, dtype=np.float64) / SR
    kf = 48.0 + 120.0 * np.exp(-tk * 38.0)
    kw = (np.sin(2.0 * np.pi * np.cumsum(kf) / SR) * np.exp(-tk * 14.0) * 0.9).astype(np.float32)

    t = 0.0
    while t + 0.01 < duration_sec:
        pos = int(round(t * SR))
        end = min(n, pos + kick_len)
        sig[pos:end] += kw[: end - pos]
        t += beat_sec
    return np.stack([sig, sig], axis=0)


def test_kick_phase_alignment_fixes_offset() -> None:
    kick_a = _make_kick_train(bpm=124.0, duration_sec=12.0)
    # Shift B earlier by +16 ms (706 samples) so B[t] = A[t + 706]
    shift = int(round(0.016 * SR))
    kick_b = np.zeros_like(kick_a)
    kick_b[:, :-shift] = kick_a[:, shift:]

    lag = find_kick_phase_lag(kick_a, kick_b, SR)
    lag_ms = lag / SR * 1000.0
    assert abs(lag_ms - 16.0) <= 2.0, f"Expected lag near +16.0 ms, got {lag_ms:+.2f} ms"

    aligned_b = shift_stereo_padded(kick_b, lag, sr=SR)
    residual_lag = find_kick_phase_lag(kick_a, aligned_b, SR)
    residual_ms = abs(residual_lag / SR * 1000.0)
    assert residual_ms < 1.0, f"Expected residual < 1.0 ms, got {residual_ms:.2f} ms"


def test_loop_build_drop_transition() -> None:
    audio_a = _make_kick_train(bpm=123.0, duration_sec=25.0)
    audio_b = _make_kick_train(bpm=124.0, duration_sec=25.0)
    plan = TransitionPlan(
        track_a_path="a.wav",
        track_b_path="b.wav",
        style="loop_build_drop",
        overlap_bars=8,
        bpm_a=123.0,
        bpm_b=124.0,
        mix_out_bar_a=0,
        mix_out_time_a=0.0,
        mix_in_bar_b=0,
        mix_in_time_b=0.0,
        gain_db_b=0.0,
        camelot_score=0.9,
        reason="test loop build drop",
    )
    out, meta = render_transition(audio_a, audio_b, plan, sr=SR)
    assert out.ndim == 2 and out.shape[0] == 2
    assert out.shape[1] > SR * 15
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0 + 1e-5
    assert float(np.sqrt(np.mean(out**2))) > 0.05
    assert meta["style"] == "loop_build_drop"
    assert meta["drop_hit_offset_sec"] > 10.0


def test_web_api_endpoints(tmp_path: Path) -> None:
    music_dir = tmp_path / "music"
    out_dir = tmp_path / "outputs"
    music_dir.mkdir()
    out_dir.mkdir()

    t1 = music_dir / "track_a.wav"
    t2 = music_dir / "track_b.wav"
    r1 = out_dir / "demo_render.wav"
    save_audio(t1, _make_kick_train(124.0, 16.0), SR)
    save_audio(t2, _make_kick_train(125.0, 16.0), SR)
    save_audio(r1, _make_kick_train(124.0, 8.0), SR)

    app = create_app(music_dir=music_dir, outputs_dir=out_dir)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"

    lib = client.get("/api/library")
    assert lib.status_code == 200
    assert len(lib.json()["tracks"]) >= 2

    reord = client.post("/api/reorder", json={"paths": [str(t2), str(t1)]})
    assert reord.status_code == 200
    assert len(reord.json()["tracks"]) == 2

    renders = client.get("/api/renders")
    assert renders.status_code == 200
    assert any(x["filename"] == "demo_render.wav" for x in renders.json()["renders"])

    wf = client.get("/api/waveform/demo_render.wav")
    assert wf.status_code == 200
    assert len(wf.json()["peaks"]) == 800

    audio = client.get("/api/audio/demo_render.wav")
    assert audio.status_code == 200
    assert len(audio.content) > 10000
