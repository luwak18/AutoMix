"""Tests for AutoMix v0.7: Acoustic/Harmonic 32x48 sequence features, DifferentiableStemMixer, and TemporalDJNet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from automix import learner
from automix.curves import CURVE_KEYS, N_CURVE_POINTS, get_preset_curves
from automix.diff_mixer import DifferentiableStemMixer, fit_curves_to_target_mix
from automix.features import SEQ_FEAT_DIM, SEQ_STEPS, extract_full_mel_pair, extract_transition_sequence
from automix.io_audio import TARGET_SR
from automix.models import TrackAnalysis

SR = TARGET_SR


def _make_analysis(title: str, path: str, bpm: float = 124.0, n_bars: int = 128) -> TrackAnalysis:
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


def _tone(freq: float, n: int, amp: float = 0.25) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SR
    w = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return np.stack([w, w], axis=0)


def test_acoustic_sequence_distinguishes_pad_vs_bright_lead_and_clash() -> None:
    n = SR * 4
    rng = np.random.default_rng(12)
    # Dark pad (220 Hz sine) vs bright noisy lead (high-freq + white noise)
    dark_pad = _tone(220.0, n, 0.25)
    bright_lead = _tone(4200.0, n, 0.20) + rng.standard_normal((2, n)).astype(np.float32) * 0.08

    # Exact pitch match (A4=440 vs A4=440) vs semitone clash (A4=440 vs A#4=466.16)
    a4 = _tone(440.0, n, 0.25)
    asharp4 = _tone(466.16, n, 0.25)
    dark_pad_clash = _tone(233.08, n, 0.25)  # A#3

    ta = _make_analysis("A", "a.wav")
    tb = _make_analysis("B", "b.wav")

    stems_pad_match = {"drums": _tone(60, n, 0.1), "bass": _tone(55, n, 0.1), "other": dark_pad, "vocals": a4}
    stems_lead_match = {"drums": _tone(60, n, 0.1), "bass": _tone(55, n, 0.1), "other": bright_lead, "vocals": a4}
    stems_clash = {"drums": _tone(60, n, 0.1), "bass": _tone(55, n, 0.1), "other": dark_pad_clash, "vocals": asharp4}

    seq_match = extract_transition_sequence(ta, tb, overlap_bars=16, stems_a=stems_pad_match, stems_b=stems_pad_match, sr=SR)
    seq_lead = extract_transition_sequence(ta, tb, overlap_bars=16, stems_a=stems_pad_match, stems_b=stems_lead_match, sr=SR)
    seq_clash = extract_transition_sequence(ta, tb, overlap_bars=16, stems_a=stems_pad_match, stems_b=stems_clash, sr=SR)

    assert seq_match.shape == (SEQ_STEPS, SEQ_FEAT_DIM)
    assert np.all(np.isfinite(seq_match))

    # Track B 'other' centroid index: 16 + 2*4 + 1 = 25
    assert float(np.mean(seq_lead[:, 25])) > float(np.mean(seq_match[:, 25])) + 0.15
    # Harmonic similarity (dim 32) higher for exact match than semitone clash
    assert float(np.mean(seq_match[:, 32])) > float(np.mean(seq_clash[:, 32])) + 0.2
    # Semitone clash (dim 33) higher for A4 vs A#4 than A4 vs A4
    assert float(np.mean(seq_clash[:, 33])) > float(np.mean(seq_match[:, 33])) + 0.1

    mel = extract_full_mel_pair(stems_pad_match, stems_lead_match, sr=SR, n_mels=32, n_frames=64)
    assert mel.shape == (8, 32, 64)
    assert np.all(np.isfinite(mel))


def test_differentiable_mixer_recovers_curves() -> None:
    n = SR * 4
    # Distinct frequencies per stem so STFT gradient cleanly identifies every stem!
    stems_a = {
        "drums": _tone(95.0, n, 0.25),
        "bass": _tone(55.0, n, 0.30),
        "other": _tone(520.0, n, 0.22),
        "vocals": _tone(1320.0, n, 0.20),
    }
    stems_b = {
        "drums": _tone(125.0, n, 0.25),
        "bass": _tone(73.0, n, 0.30),
        "other": _tone(780.0, n, 0.22),
        "vocals": _tone(1980.0, n, 0.20),
    }

    # Build known asymmetric ground-truth curve: A bass cuts off at midpoint, B other enters early
    gt = torch.zeros((1, len(CURVE_KEYS), 32), dtype=torch.float32)
    gt[0, 0, :] = torch.linspace(1.0, 0.1, 32)  # a_drums
    gt[0, 1, :16] = 1.0                          # a_bass early only
    gt[0, 2, :] = torch.linspace(1.0, 0.0, 32)  # a_other
    gt[0, 3, :] = 0.2                            # a_vocals low
    gt[0, 4, :] = torch.linspace(0.0, 1.0, 32)  # b_drums
    gt[0, 5, 16:] = 1.0                          # b_bass late only
    gt[0, 6, :] = 0.9                            # b_other strong throughout
    gt[0, 7, :] = torch.linspace(0.0, 0.8, 32)  # b_vocals

    mixer = DifferentiableStemMixer(sr=SR, bpm=124.0)
    sa_t = torch.from_numpy(np.stack([stems_a[k] for k in ("drums", "bass", "other", "vocals")], axis=0)).unsqueeze(0)
    sb_t = torch.from_numpy(np.stack([stems_b[k] for k in ("drums", "bass", "other", "vocals")], axis=0)).unsqueeze(0)
    with torch.no_grad():
        target_mix = mixer(sa_t, sb_t, gt, bpm=124.0).squeeze(0).numpy()

    recovered, metrics = fit_curves_to_target_mix(
        stems_a, stems_b, target_mix, sr=SR, bpm_a=124.0, n_steps=16, iters=120, lr=0.10
    )
    assert metrics["loss_end"] < 0.45 * metrics["loss_start"], f"Expected big STFT loss drop: {metrics}"
    assert all(len(recovered[k]) == N_CURVE_POINTS for k in CURVE_KEYS)
    # Check key qualitative recovery: A bass early > late, B bass late > early, B other stays high
    assert np.mean(recovered["a_bass"][:3]) > np.mean(recovered["a_bass"][-3:]) + 0.35
    assert np.mean(recovered["b_bass"][-3:]) > np.mean(recovered["b_bass"][:3]) + 0.35
    assert float(np.mean(recovered["b_other"])) > 0.55


def test_temporal_dj_net_fast_and_full_profiles(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(learner, "DATASET_PATH", tmp_path / "demos.jsonl")
    monkeypatch.setattr(learner, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(learner, "MODEL_PATH", tmp_path / "models" / "temporal_dj_v2.pt")
    monkeypatch.setattr(learner, "MODEL_META_PATH", tmp_path / "models" / "temporal_dj_v2_meta.json")

    # Verify both fast & full model shapes build cleanly
    for prof in ("fast", "full"):
        model, _ = learner._build_temporal_dj_net(profile=prof)
        x = torch.randn(2, SEQ_STEPS, SEQ_FEAT_DIM)
        c, m = model(x)
        assert c.shape == (2, len(CURVE_KEYS), SEQ_STEPS)
        assert m.shape == (2, 2)
        assert torch.all((c >= 0.0) & (c <= 1.0))

    ta = _make_analysis("A", "a.wav", bpm=123.0)
    tb = _make_analysis("B", "b.wav", bpm=124.0)
    n = SR * 2
    stems_a = {k: _tone(220.0 + i * 100.0, n, 0.2) for i, k in enumerate(("drums", "bass", "other", "vocals"))}
    stems_b = {k: _tone(330.0 + i * 100.0, n, 0.2) for i, k in enumerate(("drums", "bass", "other", "vocals"))}

    custom = get_preset_curves("stem_progressive")
    custom["a_echo"] = [0.92] * N_CURVE_POINTS
    custom["a_vocals"] = [0.06] * N_CURVE_POINTS

    demo = learner.save_user_demo(
        ta, tb, overlap_bars=16, mix_out_offset_bars=0, mix_in_offset_bars=0,
        curves=custom, stems_a=stems_a, stems_b=stems_b, note="v0.7 test",
    )
    assert demo["has_stem_sequence"] is True
    assert len(demo["seq_features"]) == SEQ_STEPS
    assert len(demo["seq_features"][0]) == SEQ_FEAT_DIM

    metrics = learner.train_personal_model(profile="fast", epochs=120, lr=4e-3)
    assert metrics["trained"] is True
    assert metrics["loss_end"] < metrics["loss_start"]
    assert metrics["feature_shape"] == [SEQ_STEPS, SEQ_FEAT_DIM]

    pred, pmeta = learner.predict_personal_curves(ta, tb, stems_a=stems_a, stems_b=stems_b, overlap_bars=16)
    assert pmeta["trained"] is True
    assert pmeta["used_stem_features"] is True
    assert float(np.mean(pred["a_echo"])) > 0.65
    assert float(np.mean(pred["a_vocals"])) < 0.35
