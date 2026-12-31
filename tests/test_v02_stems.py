"""Unit tests for AutoMix v0.2 Adaptive Spectral EQ, Vocal Clash Guard, and 4-stem transitions."""

from __future__ import annotations

import numpy as np
import pytest

from automix.dsp import apply_adaptive_spectral_eq, apply_highpass_fixed, make_piecewise_curve
from automix.io_audio import TARGET_SR
from automix.mixer import render_stem_transition
from automix.models import TrackAnalysis, TransitionPlan

SR = TARGET_SR


def _make_dummy_analysis(path: str, bpm: float = 124.0, n_bars: int = 128) -> TrackAnalysis:
    beat_sec = 60.0 / bpm
    downbeats = [float(i * 4 * beat_sec) for i in range(n_bars)]
    return TrackAnalysis(
        path=path,
        title=path,
        duration_sec=float(n_bars * 4 * beat_sec),
        sample_rate=SR,
        bpm=bpm,
        beat_times=[float(i * beat_sec) for i in range(n_bars * 4)],
        downbeat_times=downbeats,
        bar_energies=[0.3] * n_bars,
        bar_bass_energies=[0.25] * n_bars,
        key_name="C major",
        camelot="8B",
        body_rms_db=-9.0,
        mix_in_bar=0,
        mix_out_bar=n_bars - 32,
        intro_end_bar=16,
        outro_start_bar=n_bars - 16,
        phrase_anchor_bar=0,
        groove_in_bar=0,
        active_end_bar=n_bars,
    )


def _make_tone(freq_hz: float, n_samples: int, amp: float = 0.25) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / SR
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return np.stack([wave, wave], axis=0)


def _make_mock_stems(n_samples: int, include_vocal: bool = True) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    drums = _make_tone(65.0, n_samples, 0.25) + rng.standard_normal((2, n_samples)).astype(np.float32) * 0.04
    bass = _make_tone(55.0, n_samples, 0.28)
    other = _make_tone(880.0, n_samples, 0.22) + _make_tone(440.0, n_samples, 0.14)
    vocals = _make_tone(660.0, n_samples, 0.26) if include_vocal else np.zeros((2, n_samples), dtype=np.float32)
    return {"drums": drums, "bass": bass, "other": other, "vocals": vocals}


def test_apply_highpass_fixed_attenuates_sub() -> None:
    n = SR * 2
    sub = _make_tone(50.0, n, 0.5)
    hp = apply_highpass_fixed(sub, SR, cutoff_hz=180.0)
    assert hp.shape == sub.shape
    assert np.all(np.isfinite(hp))
    in_rms = float(np.sqrt(np.mean(sub**2)))
    out_rms = float(np.sqrt(np.mean(hp**2)))
    assert out_rms < 0.15 * in_rms


def test_adaptive_spectral_eq_reduces_clash() -> None:
    n = SR * 4
    # Dense competing mid (800 Hz) + high (5000 Hz) tones on both tracks
    a = _make_tone(800.0, n, 0.35) + _make_tone(5000.0, n, 0.25)
    b = _make_tone(820.0, n, 0.35) + _make_tone(5200.0, n, 0.25)
    dom_b = make_piecewise_curve(n, [(0.0, 0.0), (1.0, 1.0)])
    out, stats = apply_adaptive_spectral_eq(a, b, SR, dominance_b=dom_b)

    assert out.shape == (2, n)
    assert np.all(np.isfinite(out))
    assert stats["max_mid_duck_a_db"] > 0.5, f"Expected mid ducking > 0.5 dB, got {stats}"
    assert stats["max_high_duck_a_db"] > 0.5, f"Expected high ducking > 0.5 dB, got {stats}"
    assert stats["max_mid_duck_b_db"] > 0.5, f"Expected mid ducking on B > 0.5 dB, got {stats}"


@pytest.mark.parametrize("style", ["stem_progressive", "stem_drums_first", "stem_vocal_bridge"])
def test_stem_transitions_with_mock_stems(style: str) -> None:
    bars = 16 if style != "stem_progressive" else 32
    bpm_a, bpm_b = 123.0, 124.0
    n_a = int(round(bars * 4 * (60.0 / bpm_a) * SR))
    n_b = int(round(bars * 4 * (60.0 / bpm_b) * SR))

    stems_a = _make_mock_stems(n_a, include_vocal=True)
    stems_b = _make_mock_stems(n_b, include_vocal=True)
    audio_a = sum(stems_a.values())
    audio_b = sum(stems_b.values())

    plan = TransitionPlan(
        track_a_path="mock_a.wav",
        track_b_path="mock_b.wav",
        style=style,  # type: ignore[arg-type]
        overlap_bars=bars,
        bpm_a=bpm_a,
        bpm_b=bpm_b,
        mix_out_bar_a=0,
        mix_out_time_a=0.0,
        mix_in_bar_b=0,
        mix_in_time_b=0.0,
        gain_db_b=0.0,
        camelot_score=0.9,
        reason="unit test",
    )

    out, meta = render_stem_transition(audio_a, audio_b, plan, sr=SR, stems_a=stems_a, stems_b=stems_b)
    assert out.shape == (2, n_a)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0 + 1e-5
    assert float(np.sqrt(np.mean(out**2))) > 0.05
    assert meta["style"] == style
    assert meta["stem_device"] == "precomputed"
    assert meta["vocal_clash_stats"]["vocal_clash_ratio"] > 0.5
    assert meta["vocal_clash_stats"]["max_vocal_duck_a_db"] > 1.0
    assert meta["adaptive_eq_stats"]["max_mid_duck_a_db"] > 0.5
    assert len(meta["stem_activity_a"]["drums"]) == bars
    assert len(meta["stem_activity_b"]["other"]) == bars
