"""Automated tests for the AutoMix v0.1 analysis, DSP, planning, and CLI pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from automix.analyzer import analyze_track
from automix.dsp import split_3band_isolator, time_stretch_exact
from automix.io_audio import TARGET_SR, save_audio
from automix.mixer import mix_playlist, render_transition
from automix.planner import camelot_compatibility, order_playlist, plan_transition

SR = TARGET_SR


def _note_freq(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _synthesize_edm_track(
    bpm: float,
    root_midi: int,
    n_bars: int,
    intro_bars: int,
    outro_bars: int,
    sr: int = SR,
    gain: float = 0.72,
) -> np.ndarray:
    """Create a musical stereo 4/4 EDM track with clear kick, sub bass, hats, and minor pad."""
    beat_sec = 60.0 / bpm
    total_beats = n_bars * 4
    total_samples = int(round(total_beats * beat_sec * sr))
    t = np.arange(total_samples, dtype=np.float64) / sr

    left = np.zeros(total_samples, dtype=np.float64)
    right = np.zeros(total_samples, dtype=np.float64)

    rng = np.random.default_rng(seed=int(bpm * 100) + root_midi)

    # Prebuild a punchy 4-on-the-floor kick
    kick_len = int(0.28 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / sr
    kick_freq = 48.0 + 115.0 * np.exp(-tk * 36.0)
    kick_phase = 2.0 * np.pi * np.cumsum(kick_freq) / sr
    kick_env = np.exp(-tk * 12.0) * (1.0 - np.exp(-tk * 450.0))
    kick_wave = np.sin(kick_phase) * kick_env * 0.92

    # Prebuild crisp offbeat hi-hat
    hat_len = int(0.08 * sr)
    th = np.arange(hat_len, dtype=np.float64) / sr
    hat_noise = rng.standard_normal(hat_len)
    # High-pass flavor via first difference
    hat_hp = np.diff(hat_noise, prepend=0.0)
    hat_wave = hat_hp * np.exp(-th * 55.0) * 0.22

    # Place kicks on every beat, hats on every offbeat, light downbeat accent
    for b in range(total_beats):
        pos = int(round(b * beat_sec * sr))
        end_k = min(total_samples, pos + kick_len)
        k_amp = 1.08 if (b % 4 == 0) else 0.96
        k_seg = kick_wave[: end_k - pos] * k_amp
        left[pos:end_k] += k_seg
        right[pos:end_k] += k_seg

        off_pos = int(round((b + 0.5) * beat_sec * sr))
        if off_pos < total_samples:
            end_h = min(total_samples, off_pos + hat_len)
            h_seg = hat_wave[: end_h - off_pos]
            left[off_pos:end_h] += h_seg * (0.9 if b % 2 == 0 else 1.1)
            right[off_pos:end_h] += h_seg * (1.1 if b % 2 == 0 else 0.9)

    # Minor progression across 4-bar phrases: i - VI - VII - i
    prog_offsets = [0, -4, -2, 0]
    body_start_bar = intro_bars
    body_end_bar = n_bars - outro_bars

    for bar in range(n_bars):
        is_body = body_start_bar <= bar < body_end_bar
        s0 = int(round(bar * 4 * beat_sec * sr))
        s1 = min(total_samples, int(round((bar + 1) * 4 * beat_sec * sr)))
        if s1 <= s0:
            continue
        seg_t = t[s0:s1] - t[s0]
        chord_root = root_midi + prog_offsets[bar % 4]
        if is_body:
            # Rolling sub bass on 8th notes
            f_bass = _note_freq(chord_root - 12)
            eighth_phase = (seg_t / (beat_sec * 0.5)) % 1.0
            bass_env = np.exp(-eighth_phase * 5.0) * (1.0 - np.exp(-eighth_phase * 80.0))
            bass_sig = (np.sin(2.0 * np.pi * f_bass * seg_t) + 0.3 * np.sin(4.0 * np.pi * f_bass * seg_t)) * bass_env * 0.52
            left[s0:s1] += bass_sig
            right[s0:s1] += bass_sig

            # Stereo minor triad pad
            notes = [chord_root, chord_root + 3, chord_root + 7, chord_root + 12]
            pad_l = np.zeros_like(seg_t)
            pad_r = np.zeros_like(seg_t)
            for idx, n in enumerate(notes):
                f = _note_freq(n)
                det = 1.003 if idx % 2 == 0 else 0.997
                pad_l += np.sin(2.0 * np.pi * f * seg_t) * 0.08
                pad_r += np.sin(2.0 * np.pi * (f * det) * seg_t) * 0.08
            bar_env = np.sin(np.pi * np.clip(seg_t / (4.0 * beat_sec), 0.0, 1.0)) ** 0.35
            left[s0:s1] += pad_l * bar_env
            right[s0:s1] += pad_r * bar_env

    stereo = np.stack([left, right], axis=0)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0:
        stereo = stereo / peak * gain
    return np.ascontiguousarray(stereo, dtype=np.float32)


@pytest.fixture(scope="module")
def synth_tracks(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    d = tmp_path_factory.mktemp("synth_edm")
    p1 = d / "synth_house_126_Am.wav"
    p2 = d / "synth_techno_128_Em.wav"
    a1 = _synthesize_edm_track(bpm=126.0, root_midi=57, n_bars=48, intro_bars=8, outro_bars=16)  # A minor
    a2 = _synthesize_edm_track(bpm=128.0, root_midi=64, n_bars=48, intro_bars=16, outro_bars=8)  # E minor
    save_audio(p1, a1, SR)
    save_audio(p2, a2, SR)
    return p1, p2


def test_analyzer_bpm_and_grid(synth_tracks: tuple[Path, Path]) -> None:
    p1, p2 = synth_tracks
    t1 = analyze_track(p1)
    t2 = analyze_track(p2)

    assert abs(t1.bpm - 126.0) <= 0.8, f"Expected ~126 BPM, got {t1.bpm}"
    assert abs(t2.bpm - 128.0) <= 0.8, f"Expected ~128 BPM, got {t2.bpm}"

    # Downbeats spaced by ~4 beats
    b1_period = 60.0 / t1.bpm
    db_diffs_1 = np.diff(t1.downbeat_times)
    assert np.allclose(db_diffs_1, 4.0 * b1_period, atol=0.05)

    b2_period = 60.0 / t2.bpm
    db_diffs_2 = np.diff(t2.downbeat_times)
    assert np.allclose(db_diffs_2, 4.0 * b2_period, atol=0.05)

    assert t1.camelot.endswith(("A", "B"))
    assert t2.camelot.endswith(("A", "B"))
    assert t1.num_bars >= 40
    assert t2.num_bars >= 40


def test_isolator_perfect_reconstruction() -> None:
    rng = np.random.default_rng(42)
    audio = rng.standard_normal((2, SR * 2)).astype(np.float32) * 0.25
    low, mid, high = split_3band_isolator(audio, SR)
    assert low.shape == audio.shape
    assert mid.shape == audio.shape
    assert high.shape == audio.shape
    assert np.allclose(low + mid + high, audio, atol=1e-4)


def test_time_stretch_exact_length() -> None:
    t = np.arange(SR * 2, dtype=np.float32) / SR
    sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    stereo = np.stack([sig, sig * 0.8], axis=0)
    target = int(round(SR * 2 * 1.031))
    out = time_stretch_exact(stereo, SR, target)
    assert out.shape == (2, target)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) > 0.05


def test_camelot_and_ordering(synth_tracks: tuple[Path, Path]) -> None:
    assert camelot_compatibility("8A", "8A") == 1.0
    assert camelot_compatibility("8A", "9A") == 0.9
    assert camelot_compatibility("8A", "8B") == 0.9
    assert camelot_compatibility("8A", "10A") == 0.75

    p1, p2 = synth_tracks
    t1 = analyze_track(p1)
    t2 = analyze_track(p2)
    ordered = order_playlist([t2, t1])
    assert len(ordered) == 2


@pytest.mark.parametrize("style", ["bass_swap", "hpf_echo_out", "smooth_long"])
def test_all_transition_styles(synth_tracks: tuple[Path, Path], style: str) -> None:
    from automix.io_audio import load_audio

    p1, p2 = synth_tracks
    t1 = analyze_track(p1)
    t2 = analyze_track(p2)
    a1, _ = load_audio(p1, SR)
    a2, _ = load_audio(p2, SR)

    preferred_bars = 8 if style == "hpf_echo_out" else (16 if style == "bass_swap" else 24)
    plan = plan_transition(t1, t2, style=style, preferred_bars=preferred_bars)  # type: ignore[arg-type]
    seg, info = render_transition(a1, a2, plan, SR)

    assert seg.ndim == 2 and seg.shape[0] == 2
    assert seg.shape[1] > SR * 5
    assert np.all(np.isfinite(seg))
    assert float(np.max(np.abs(seg))) <= 1.0 + 1e-5
    assert float(np.sqrt(np.mean(seg**2))) > 0.05
    assert info["style"] == style


def test_cli_end_to_end(synth_tracks: tuple[Path, Path], tmp_path: Path) -> None:
    p1, p2 = synth_tracks
    out_wav = tmp_path / "cli_preview.wav"

    res_analyze = subprocess.run(
        [sys.executable, "-m", "automix.cli", "analyze", str(p1), str(p2)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_analyze.returncode == 0, res_analyze.stderr
    assert "synth_house_126_Am" in res_analyze.stdout
    assert "synth_techno_128_Em" in res_analyze.stdout

    res_mix = subprocess.run(
        [
            sys.executable,
            "-m",
            "automix.cli",
            "mix",
            str(p1),
            str(p2),
            "-o",
            str(out_wav),
            "--preview-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_mix.returncode == 0, res_mix.stderr
    assert out_wav.is_file() and out_wav.stat().st_size > 100_000

    report_path = out_wav.with_name(f"{out_wav.stem}_report.json")
    assert report_path.is_file()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(data["transitions"]) == 1
    assert data["output_duration_sec"] > 20.0


def test_breakdown_not_picked_as_outro_and_pickup_alignment(tmp_path: Path) -> None:
    """Mid-track breakdown must not be chosen as outro, and 1-bar pickup must align phrase phase."""
    bpm = 124.0
    beat_sec = 60.0 / bpm
    bar_samples = int(round(4.0 * beat_sec * SR))
    # Build 65 bars: 1-bar quiet pickup + 8-bar intro + 16-bar drop1 + 16-bar breakdown + 16-bar drop2 + 8-bar outro
    body = _synthesize_edm_track(bpm=bpm, root_midi=60, n_bars=64, intro_bars=8, outro_bars=8)
    # Carve a mid-track breakdown across bars 24..40 (low sub/energy)
    bd_s0 = 24 * bar_samples
    bd_s1 = 40 * bar_samples
    body[:, bd_s0:bd_s1] *= 0.22
    # Prepend 1-bar quiet pickup
    pickup = np.zeros((2, bar_samples), dtype=np.float32)
    pickup[:, bar_samples // 2 :] = body[:, : bar_samples - bar_samples // 2] * 0.08
    full = np.concatenate([pickup, body], axis=1)

    p = tmp_path / "pickup_breakdown_124.wav"
    save_audio(p, full, SR)
    analysis = analyze_track(p)

    assert abs(analysis.bpm - 124.0) <= 0.1
    # Must land AFTER the second drop (bars 41..57 in 65-bar shifted coords), never inside breakdown (bars 25..41)
    assert analysis.mix_out_bar >= 41, f"mix_out_bar landed too early: {analysis.mix_out_bar}"
    assert analysis.phrase_anchor_bar == 1, f"expected anchor 1 after 1-bar pickup, got {analysis.phrase_anchor_bar}"
    assert analysis.mix_in_bar >= 1, f"expected mix_in_bar to skip pickup bar 0, got {analysis.mix_in_bar}"

