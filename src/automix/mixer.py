"""Transition renderer and full-playlist AutoMix orchestrator (v0.2 with 4-stem & Adaptive EQ)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .analyzer import analyze_track
from .curves import expand_curve, get_preset_curves, normalize_curves
from .dsp import (
    apply_3band_automation,
    apply_adaptive_spectral_eq,
    apply_beat_echo_out,
    apply_dynamic_hpf_sweep,
    apply_highpass_fixed,
    crossfade_concat,
    find_kick_phase_lag,
    make_piecewise_curve,
    render_tempo_glide,
    shift_stereo_padded,
    soft_limiter,
    time_stretch_exact,
)
from .io_audio import TARGET_SR, load_audio, save_audio
from .models import TrackAnalysis, TransitionPlan, TransitionStyle
from .planner import order_playlist, plan_transition

STEM_NAMES = ("drums", "bass", "vocals", "other")


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _pad_or_slice(audio: np.ndarray, start: int, length: int) -> np.ndarray:
    """Slice audio[start : start + length], zero-padding at the end if shorter."""
    n = audio.shape[1]
    s0 = max(0, min(start, n))
    s1 = max(s0, min(start + length, n))
    seg = audio[:, s0:s1]
    if seg.shape[1] < length:
        pad = np.zeros((2, length - seg.shape[1]), dtype=np.float32)
        seg = np.concatenate([seg, pad], axis=1)
    return np.ascontiguousarray(seg, dtype=np.float32)


def _compute_vocal_clash_curves(
    voc_a: np.ndarray,
    voc_b: np.ndarray,
    sr: int,
    dominance_b: np.ndarray,
    threshold_db: float = -28.0,
    max_duck_db: float = 12.0,
    window_sec: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Detect simultaneous active vocals and return smooth gain multipliers (gain_a, gain_b, stats)."""
    from scipy.ndimage import uniform_filter1d

    n = min(voc_a.shape[1], voc_b.shape[1], dominance_b.shape[0])
    win = max(1, int(round(window_sec * sr)))

    rms_a = np.sqrt(np.maximum(uniform_filter1d(np.mean(np.square(voc_a[:, :n].astype(np.float64)), axis=0), size=win, mode="nearest"), 1e-12))
    rms_b = np.sqrt(np.maximum(uniform_filter1d(np.mean(np.square(voc_b[:, :n].astype(np.float64)), axis=0), size=win, mode="nearest"), 1e-12))

    thresh = 10.0 ** (threshold_db / 20.0)
    full_ref = 10.0 ** (-18.0 / 20.0)
    active_a = np.clip((rms_a - thresh) / max(full_ref - thresh, 1e-6), 0.0, 1.0)
    active_b = np.clip((rms_b - thresh) / max(full_ref - thresh, 1e-6), 0.0, 1.0)
    clash = active_a * active_b

    dom_b = np.clip(dominance_b[:n].astype(np.float64), 0.0, 1.0)
    dom_a = 1.0 - dom_b

    duck_a_db = max_duck_db * clash * dom_b
    duck_b_db = max_duck_db * clash * dom_a

    gain_a = np.power(10.0, -duck_a_db / 20.0).astype(np.float32)
    gain_b = np.power(10.0, -duck_b_db / 20.0).astype(np.float32)
    stats = {
        "vocal_clash_ratio": round(float(np.mean(clash > 0.05)), 3),
        "max_vocal_duck_a_db": round(float(np.max(duck_a_db)), 2),
        "max_vocal_duck_b_db": round(float(np.max(duck_b_db)), 2),
    }
    return gain_a, gain_b, stats


def _add_tail_echo(stem: np.ndarray, sr: int, bpm: float, start_frac: float = 0.75) -> np.ndarray:
    """Apply gentle HPF lift + beat-synced Echo Out over the trailing fraction of a stem."""
    n = stem.shape[1]
    cut_idx = max(0, min(n - 64, int(round(start_frac * n))))
    if n - cut_idx < int(0.5 * sr):
        return stem
    head = stem[:, :cut_idx]
    fade_len = min(int(0.02 * sr), head.shape[1], n - cut_idx)
    tail_src = stem[:, cut_idx:]
    tail_hpf = apply_dynamic_hpf_sweep(tail_src, sr, start_hz=120.0, end_hz=2200.0)
    echoed = apply_beat_echo_out(
        tail_hpf,
        sr,
        bpm=bpm,
        tail_beats=4.0,
        delay_beats=0.75,
        feedback=0.45,
        damp_hz=4200.0,
    )
    # Request n - cut_idx + fade_len samples so crossfade_concat lands on exact length n
    need_len = (n - cut_idx) + fade_len
    echoed_fit = _pad_or_slice(echoed, 0, need_len)
    # Smooth 40ms fade into end so tail doesn't click
    fade_n = min(int(0.04 * sr), echoed_fit.shape[1])
    if fade_n > 1:
        echoed_fit = echoed_fit.copy()
        echoed_fit[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[np.newaxis, :]
    out = crossfade_concat(head, echoed_fit, fade_len)
    return _pad_or_slice(out, 0, n)


def _normalize_stem_dict(stems: dict[str, np.ndarray], target_len: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        arr = stems.get(name)
        if arr is None:
            out[name] = np.zeros((2, target_len), dtype=np.float32)
        else:
            out[name] = _pad_or_slice(np.asarray(arr, dtype=np.float32), 0, target_len)
    return out


def render_stem_transition(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    plan: TransitionPlan,
    sr: int = TARGET_SR,
    stems_a: dict[str, np.ndarray] | None = None,
    stems_b: dict[str, np.ndarray] | None = None,
    custom_curves: dict[str, list[float]] | None = None,
    track_a_analysis: TrackAnalysis | None = None,
    track_b_analysis: TrackAnalysis | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render a 4-stem AI DJ transition with Vocal Clash Guard, Kick Lock, and Adaptive EQ."""
    from .stems import analyze_stem_activity, get_compute_device, separate_track_slice

    start_a = max(0, int(round(plan.mix_out_time_a * sr)))
    start_b = max(0, int(round(plan.mix_in_time_b * sr)))
    gain_b = _db_to_lin(plan.gain_db_b)

    bar_sec_a = 4.0 * 60.0 / max(plan.bpm_a, 30.0)
    bar_sec_b = 4.0 * 60.0 / max(plan.bpm_b, 30.0)
    n_ov_a = max(sr, int(round(plan.overlap_bars * bar_sec_a * sr)))
    n_ov_b_native = max(sr, int(round(plan.overlap_bars * bar_sec_b * sr)))

    device_used = "precomputed"
    if stems_a is None:
        device_used = get_compute_device()
        track_a_id = f"{Path(plan.track_a_path).stem}_{Path(plan.track_a_path).stat().st_size if Path(plan.track_a_path).is_file() else 0}"
        raw_stems_a = separate_track_slice(audio_a, sr, start_a, n_ov_a, track_id=track_a_id, pad_sec=2.0)
    else:
        raw_stems_a = stems_a

    if stems_b is None:
        if device_used == "precomputed":
            device_used = get_compute_device()
        track_b_id = f"{Path(plan.track_b_path).stem}_{Path(plan.track_b_path).stat().st_size if Path(plan.track_b_path).is_file() else 0}"
        raw_stems_b = separate_track_slice(audio_b, sr, start_b, n_ov_b_native, track_id=track_b_id, pad_sec=2.0)
    else:
        raw_stems_b = stems_b

    sa = _normalize_stem_dict(raw_stems_a, n_ov_a)
    sb_native = _normalize_stem_dict(raw_stems_b, n_ov_b_native)

    # Stretch each of Track B's 4 stems individually to exact n_ov_a so phase stays 100% locked
    sb: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        sb[name] = time_stretch_exact(sb_native[name] * gain_b, sr, n_ov_a)

    # Sub-millisecond Kick-Transient Phase Lock across all 4 stems of B (eliminates flamming / "跑马")
    if plan.style in {"stem_progressive", "my_ai_dj"}:
        # B's first half may be a beatless atmospheric intro; lock on the active second half
        ref_start = n_ov_a // 2
        kick_lag = find_kick_phase_lag(sa["drums"][:, ref_start:], sb["drums"][:, ref_start:], sr)
    else:
        kick_lag = find_kick_phase_lag(sa["drums"], sb["drums"], sr)
    if kick_lag != 0:
        for name in STEM_NAMES:
            sb[name] = shift_stereo_padded(sb[name], kick_lag, sr=sr)
    kick_corr_ms = round(kick_lag / sr * 1000.0, 2)

    # Precompute activity logs (per bar) for transparency in report
    stem_activity_a = analyze_stem_activity(sa, sr, plan.overlap_bars)
    stem_activity_b = analyze_stem_activity(sb, sr, plan.overlap_bars)

    # High-passed drum copies prevent double-kick overlap during handoff
    a_drums_hp = apply_highpass_fixed(sa["drums"], sr, cutoff_hz=180.0)
    b_drums_hp = apply_highpass_fixed(sb["drums"], sr, cutoff_hz=180.0)

    personal_meta: dict[str, Any] | None = None
    applied_curves: dict[str, list[float]] | None = None
    if custom_curves is not None:
        applied_curves = normalize_curves(custom_curves)
    elif plan.style == "my_ai_dj":
        from .learner import predict_personal_curves

        ta_feat = track_a_analysis or analyze_track(plan.track_a_path, target_sr=sr) if Path(plan.track_a_path).is_file() else None
        tb_feat = track_b_analysis or analyze_track(plan.track_b_path, target_sr=sr) if Path(plan.track_b_path).is_file() else None
        if ta_feat is not None and tb_feat is not None:
            applied_curves, personal_meta = predict_personal_curves(
                ta_feat,
                tb_feat,
                stem_act_a=stem_activity_a,
                stem_act_b=stem_activity_b,
                stems_a=sa,
                stems_b=sb,
                overlap_bars=plan.overlap_bars,
            )
        else:
            applied_curves = get_preset_curves("stem_progressive")

    if applied_curves is not None:
        # Drive 4-stem mix + HPF + Echo directly from the 10 editable/neural curves
        a_dr_c = expand_curve(applied_curves["a_drums"], n_ov_a)
        a_bass_c = expand_curve(applied_curves["a_bass"], n_ov_a)
        a_oth_c = expand_curve(applied_curves["a_other"], n_ov_a)
        a_voc_c = expand_curve(applied_curves["a_vocals"], n_ov_a)

        b_dr_c = expand_curve(applied_curves["b_drums"], n_ov_a)
        b_bass_c = expand_curve(applied_curves["b_bass"], n_ov_a)
        b_oth_c = expand_curve(applied_curves["b_other"], n_ov_a)
        b_voc_c = expand_curve(applied_curves["b_vocals"], n_ov_a)

        a_hpf_c = expand_curve(applied_curves["a_hpf"], n_ov_a)
        a_echo_c = expand_curve(applied_curves["a_echo"], n_ov_a)

        dom_b = np.clip((b_bass_c + b_dr_c + b_oth_c) / 3.0, 0.0, 1.0)
        # Smoothly blend dry vs HPF-swept drums/other according to a_hpf curve
        a_dr_mix = sa["drums"] * (1.0 - a_hpf_c)[np.newaxis, :] + a_drums_hp * a_hpf_c[np.newaxis, :]
        a_oth_hp = apply_dynamic_hpf_sweep(sa["other"], sr, start_hz=45.0, end_hz=2200.0)
        a_oth_blended = sa["other"] * (1.0 - 0.85 * a_hpf_c)[np.newaxis, :] + a_oth_hp * (0.85 * a_hpf_c)[np.newaxis, :]

        # Apply beat-synced Echo Out wash weighted by a_echo curve
        if float(np.max(a_echo_c)) > 0.05:
            a_oth_echo = _add_tail_echo(a_oth_blended, sr, plan.bpm_a, start_frac=0.68)
            a_voc_echo = _add_tail_echo(sa["vocals"], sr, plan.bpm_a, start_frac=0.70)
            a_other_proc = a_oth_blended * (1.0 - a_echo_c)[np.newaxis, :] + a_oth_echo * a_echo_c[np.newaxis, :]
            a_voc_proc = sa["vocals"] * (1.0 - a_echo_c)[np.newaxis, :] + a_voc_echo * a_echo_c[np.newaxis, :]
        else:
            a_other_proc = a_oth_blended
            a_voc_proc = sa["vocals"]

        # Automatically high-pass incoming B drums while B bass is still muted (< 0.4) to avoid double kick
        b_full_mask = np.clip((b_bass_c - 0.15) / 0.45, 0.0, 1.0)
        b_dr_mix = b_drums_hp * (1.0 - b_full_mask)[np.newaxis, :] + sb["drums"] * b_full_mask[np.newaxis, :]

        vg_a, vg_b, vocal_stats = _compute_vocal_clash_curves(a_voc_proc, sb["vocals"], sr, dom_b)
        mix_a = (
            a_dr_mix * a_dr_c[np.newaxis, :]
            + sa["bass"] * a_bass_c[np.newaxis, :]
            + a_other_proc * a_oth_c[np.newaxis, :]
            + a_voc_proc * (a_voc_c * vg_a)[np.newaxis, :]
        )
        mix_b = (
            b_dr_mix * b_dr_c[np.newaxis, :]
            + sb["bass"] * b_bass_c[np.newaxis, :]
            + sb["other"] * b_oth_c[np.newaxis, :]
            + sb["vocals"] * (b_voc_c * vg_b)[np.newaxis, :]
        )
    else:
        if plan.style == "stem_drums_first":
            dom_b = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.42, 0.35), (0.58, 0.72), (1.0, 1.0)])
            a_dr_full = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.47, 1.0), (0.53, 0.0), (1.0, 0.0)])
            a_dr_hp = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.47, 0.0), (0.52, 0.55), (0.75, 0.0), (1.0, 0.0)])
            a_bass_c = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.47, 1.0), (0.53, 0.0), (1.0, 0.0)])
            a_oth_c = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.45, 0.80), (0.82, 0.25), (1.0, 0.0)])
            a_voc_c = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.55, 0.75), (0.85, 0.20), (1.0, 0.0)])

            b_dr_hp = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.46, 0.70), (0.52, 0.0), (1.0, 0.0)])
            b_dr_full = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.47, 0.0), (0.53, 1.0), (1.0, 1.0)])
            b_bass_c = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.47, 0.0), (0.53, 1.0), (1.0, 1.0)])
            b_oth_c = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.45, 0.22), (0.82, 1.0), (1.0, 1.0)])
            b_voc_c = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.45, 0.18), (0.82, 1.0), (1.0, 1.0)])

            a_other_proc = apply_dynamic_hpf_sweep(sa["other"], sr, start_hz=40.0, end_hz=1800.0)
            a_voc_proc = sa["vocals"]
        elif plan.style == "stem_vocal_bridge":
            dom_b = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.35, 0.45), (0.65, 0.65), (1.0, 1.0)])
            a_dr_full = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.35, 1.0), (0.42, 0.0), (1.0, 0.0)])
            a_dr_hp = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.35, 0.0), (0.42, 0.35), (0.58, 0.0), (1.0, 0.0)])
            a_bass_c = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.35, 1.0), (0.42, 0.0), (1.0, 0.0)])
            a_oth_c = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.35, 0.85), (0.75, 0.55), (1.0, 0.0)])
            a_voc_c = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.35, 0.90), (0.75, 0.62), (1.0, 0.0)])

            b_dr_hp = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.34, 0.65), (0.40, 0.0), (1.0, 0.0)])
            b_dr_full = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.35, 0.0), (0.42, 1.0), (1.0, 1.0)])
            b_bass_c = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.35, 0.0), (0.42, 1.0), (1.0, 1.0)])
            b_oth_c = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.62, 0.15), (0.92, 1.0), (1.0, 1.0)])
            b_voc_c = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.62, 0.0), (0.92, 1.0), (1.0, 1.0)])

            a_other_proc = _add_tail_echo(sa["other"], sr, plan.bpm_a, start_frac=0.75)
            a_voc_proc = _add_tail_echo(sa["vocals"], sr, plan.bpm_a, start_frac=0.75)
        else:
            dom_b = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.30, 0.25), (0.50, 0.50), (0.75, 0.80), (1.0, 1.0)])
            a_dr_full = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.48, 1.0), (0.52, 0.0), (1.0, 0.0)])
            a_dr_hp = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.48, 0.0), (0.52, 0.65), (0.72, 0.45), (0.85, 0.0), (1.0, 0.0)])
            a_bass_c = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.47, 1.0), (0.53, 0.0), (1.0, 0.0)])
            a_oth_c = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.45, 0.68), (0.72, 0.40), (1.0, 0.0)])
            a_voc_c = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.50, 0.78), (0.75, 0.42), (0.95, 0.0), (1.0, 0.0)])

            b_dr_hp = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.22, 0.0), (0.48, 0.55), (0.52, 0.0), (1.0, 0.0)])
            b_dr_full = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.47, 0.0), (0.53, 1.0), (1.0, 1.0)])
            b_bass_c = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.47, 0.0), (0.53, 1.0), (1.0, 1.0)])
            b_oth_c = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.25, 0.50), (0.55, 0.85), (0.85, 1.0), (1.0, 1.0)])
            b_voc_c = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.15, 0.0), (0.55, 0.65), (0.85, 1.0), (1.0, 1.0)])

            a_other_proc = _add_tail_echo(sa["other"], sr, plan.bpm_a, start_frac=0.75)
            a_voc_proc = _add_tail_echo(sa["vocals"], sr, plan.bpm_a, start_frac=0.78)

        vg_a, vg_b, vocal_stats = _compute_vocal_clash_curves(a_voc_proc, sb["vocals"], sr, dom_b)
        mix_a = (
            sa["drums"] * a_dr_full[np.newaxis, :]
            + a_drums_hp * a_dr_hp[np.newaxis, :]
            + sa["bass"] * a_bass_c[np.newaxis, :]
            + a_other_proc * a_oth_c[np.newaxis, :]
            + a_voc_proc * (a_voc_c * vg_a)[np.newaxis, :]
        )
        mix_b = (
            sb["drums"] * b_dr_full[np.newaxis, :]
            + b_drums_hp * b_dr_hp[np.newaxis, :]
            + sb["bass"] * b_bass_c[np.newaxis, :]
            + sb["other"] * b_oth_c[np.newaxis, :]
            + sb["vocals"] * (b_voc_c * vg_b)[np.newaxis, :]
        )
        applied_curves = get_preset_curves(plan.style)

    blended, eq_stats = apply_adaptive_spectral_eq(mix_a, mix_b, sr, dominance_b=dom_b)
    mix = soft_limiter(blended, ceiling_db=-0.5)

    meta = {
        "style": plan.style,
        "stem_device": device_used,
        "kick_phase_correction_ms": kick_corr_ms,
        "a_start_sample": start_a,
        "a_end_sample": min(audio_a.shape[1], start_a + n_ov_a),
        "b_start_sample": start_b,
        "b_tail_start_sample": min(audio_b.shape[1], start_b + n_ov_b_native),
        "b_exit_bpm": float(plan.bpm_a),
        "transition_samples": int(mix.shape[1]),
        "transition_duration_sec": round(mix.shape[1] / sr, 3),
        "adaptive_eq_stats": eq_stats,
        "vocal_clash_stats": vocal_stats,
        "stem_activity_a": stem_activity_a,
        "stem_activity_b": stem_activity_b,
        "applied_curves": applied_curves,
    }
    if personal_meta is not None:
        meta["personal_model_meta"] = personal_meta
    return mix, meta


def _build_loop_repeat(unit: np.ndarray, reps: int, sr: int, xfade_ms: float = 8.0) -> np.ndarray:
    """Repeat a rhythmic loop slice with short seam crossfades to avoid clicks."""
    if reps <= 0 or unit.shape[1] == 0:
        return np.zeros((2, 0), dtype=np.float32)
    if reps == 1:
        return unit.copy()
    xfade = min(int(round(xfade_ms * 1e-3 * sr)), unit.shape[1] // 4)
    out = unit.copy()
    for _ in range(reps - 1):
        out = crossfade_concat(out, unit, xfade)
    return _pad_or_slice(out, 0, unit.shape[1] * reps)


def render_transition(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    plan: TransitionPlan,
    sr: int = TARGET_SR,
    custom_curves: dict[str, list[float]] | None = None,
    use_stems_for_loop: bool = True,
    track_a_analysis: TrackAnalysis | None = None,
    track_b_analysis: TrackAnalysis | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render a DJ transition segment between Track A and Track B.

    Dispatches stem_* / my_ai_dj styles (or custom_curves) to render_stem_transition.
    """
    if plan.style.startswith("stem_") or plan.style == "my_ai_dj" or custom_curves is not None:
        return render_stem_transition(
            audio_a,
            audio_b,
            plan,
            sr=sr,
            custom_curves=custom_curves,
            track_a_analysis=track_a_analysis,
            track_b_analysis=track_b_analysis,
        )

    start_a = max(0, int(round(plan.mix_out_time_a * sr)))
    start_b = max(0, int(round(plan.mix_in_time_b * sr)))
    gain_b = _db_to_lin(plan.gain_db_b)

    bar_sec_a = 4.0 * 60.0 / max(plan.bpm_a, 30.0)
    bar_sec_b = 4.0 * 60.0 / max(plan.bpm_b, 30.0)
    n_ov_a = max(sr, int(round(plan.overlap_bars * bar_sec_a * sr)))
    n_ov_b_native = max(sr, int(round(plan.overlap_bars * bar_sec_b * sr)))

    if plan.style == "loop_build_drop":
        # Stem-aware Build-up: loop/roll ONLY drums (+ HPF bass) while vocals & pads glide unchopped!
        beat_len_a = max(64, int(round((60.0 / max(plan.bpm_a, 30.0)) * sr)))
        bar_len_a = beat_len_a * 4
        build_len = max(bar_len_a * 2, int(round(plan.overlap_bars * bar_sec_a * sr)))
        breath_len = max(64, beat_len_a // 2)
        n_core = max(sr, build_len - breath_len)

        used_stem_loop = False
        device_used = "full_mix"
        if use_stems_for_loop and Path(plan.track_a_path).is_file():
            try:
                from .stems import get_compute_device, separate_track_slice

                device_used = get_compute_device()
                tid_a = f"{Path(plan.track_a_path).stem}_{Path(plan.track_a_path).stat().st_size}"
                st_a = separate_track_slice(audio_a, sr, start_a, build_len, track_id=tid_a, pad_sec=2.0)

                drum_bar = _pad_or_slice(st_a["drums"], 0, bar_len_a)
                bass_bar = apply_highpass_fixed(_pad_or_slice(st_a["bass"], 0, bar_len_a), sr, cutoff_hz=120.0)
                perc_bar = drum_bar + 0.55 * bass_bar

                # Musical drum-only loop build (NO harsh 1/4-beat chainsaw!)
                p1 = _build_loop_repeat(perc_bar, 4, sr, xfade_ms=10.0)              # 4 bars: 1-bar groove
                p2 = _build_loop_repeat(perc_bar[:, : beat_len_a * 2], 4, sr, 8.0)   # 2 bars: 2-beat build
                p3 = _build_loop_repeat(perc_bar[:, :beat_len_a], 4, sr, 8.0)        # 1 bar : 1-beat build
                p4 = _build_loop_repeat(perc_bar[:, : max(32, beat_len_a // 2)], 6, sr, 6.0)  # 3 beats: 1/2-beat roll
                perc_roll = _pad_or_slice(np.concatenate([p1, p2, p3, p4], axis=1), 0, n_core)

                # Rise HPF gently on drums while ramping tension
                perc_h1 = apply_dynamic_hpf_sweep(perc_roll[:, : n_core // 2], sr, start_hz=40.0, end_hz=320.0)
                perc_h2 = apply_dynamic_hpf_sweep(perc_roll[:, n_core // 2 :], sr, start_hz=320.0, end_hz=1400.0)
                perc_swept = _pad_or_slice(
                    crossfade_concat(perc_h1, perc_h2, min(int(0.015 * sr), perc_h1.shape[1], perc_h2.shape[1])),
                    0,
                    n_core,
                )
                perc_env = make_piecewise_curve(n_core, [(0.0, 1.0), (0.75, 1.08), (0.94, 1.15), (1.0, 0.20)])
                perc_swept = perc_swept * perc_env[np.newaxis, :]

                # Vocals & Other (Lead/Pad) stay COMPLETELY UNCHOPPED and glide into warm HPF + Echo wash!
                smooth_a = _pad_or_slice(st_a["vocals"] + st_a["other"], 0, n_core)
                smooth_hpf = apply_dynamic_hpf_sweep(smooth_a, sr, start_hz=60.0, end_hz=1600.0)
                smooth_env = make_piecewise_curve(n_core, [(0.0, 1.0), (0.65, 0.90), (0.92, 0.65), (1.0, 0.25)])
                build_mix = perc_swept + smooth_hpf * smooth_env[np.newaxis, :]
                used_stem_loop = True
            except Exception:
                used_stem_loop = False

        if not used_stem_loop:
            src_bar = _pad_or_slice(audio_a, start_a, bar_len_a)
            p1 = _build_loop_repeat(src_bar, 4, sr, 10.0)
            p2 = _build_loop_repeat(src_bar[:, : beat_len_a * 2], 4, sr, 8.0)
            p3 = _build_loop_repeat(src_bar[:, :beat_len_a], 4, sr, 8.0)
            p4 = _build_loop_repeat(src_bar[:, : max(32, beat_len_a // 2)], 6, sr, 6.0)
            roll_core = _pad_or_slice(np.concatenate([p1, p2, p3, p4], axis=1), 0, n_core)
            h1 = apply_dynamic_hpf_sweep(roll_core[:, : n_core // 2], sr, start_hz=45.0, end_hz=600.0)
            h2 = apply_dynamic_hpf_sweep(roll_core[:, n_core // 2 :], sr, start_hz=600.0, end_hz=2000.0)
            build_mix = _pad_or_slice(crossfade_concat(h1, h2, min(int(0.015 * sr), h1.shape[1], h2.shape[1])), 0, n_core)
            build_mix *= make_piecewise_curve(n_core, [(0.0, 1.0), (0.8, 1.08), (1.0, 0.95)])[np.newaxis, :]

        # Subtle teasing whisper of Track B's drop entry inside the build
        bpm_diff_ratio = abs(plan.bpm_b - plan.bpm_a) / max(plan.bpm_a, 1e-6)
        b_tease_native = max(sr, int(round(bar_len_a * (plan.bpm_a / max(plan.bpm_b, 30.0))))) if bpm_diff_ratio <= 0.08 else bar_len_a
        b_drop_preview = _pad_or_slice(audio_b, start_b, b_tease_native) * gain_b
        if bpm_diff_ratio <= 0.08:
            b_drop_preview = time_stretch_exact(b_drop_preview, sr, bar_len_a)
        b_tease_hp = apply_highpass_fixed(b_drop_preview, sr, cutoff_hz=1100.0)
        tease_env = make_piecewise_curve(n_core, [(0.0, 0.0), (0.50, 0.05), (0.90, 0.20), (1.0, 0.0)])
        tease_bed = np.zeros((2, n_core), dtype=np.float32)
        t_off = max(0, n_core - bar_len_a * 2)
        tease_bed[:, t_off:] = _pad_or_slice(_build_loop_repeat(b_tease_hp, 2, sr), 0, n_core - t_off)
        build_mix = build_mix + tease_bed * tease_env[np.newaxis, :]

        echoed = apply_beat_echo_out(
            build_mix,
            sr,
            bpm=plan.bpm_a,
            tail_beats=3.0,
            delay_beats=0.75,
            feedback=0.45,
            damp_hz=4400.0,
        )
        drop_pos = build_len
        drop_tail_len = max(bar_len_a * 2, int(round(2.0 * bar_sec_a * sr)))
        total_len = drop_pos + drop_tail_len

        b_needed_native = (
            max(sr, int(round(drop_tail_len * (plan.bpm_a / max(plan.bpm_b, 30.0)))))
            if bpm_diff_ratio <= 0.08
            else drop_tail_len
        )
        b_drop_raw = _pad_or_slice(audio_b, start_b, b_needed_native) * gain_b
        if bpm_diff_ratio <= 0.08:
            b_drop = time_stretch_exact(b_drop_raw, sr, drop_tail_len)
            b_exit_bpm = plan.bpm_a
        else:
            b_drop = b_drop_raw
            b_exit_bpm = plan.bpm_b

        canvas = _pad_or_slice(echoed, 0, total_len)
        if total_len > drop_pos:
            wash_env = make_piecewise_curve(total_len - drop_pos, [(0.0, 0.78), (0.40, 0.25), (1.0, 0.0)])
            canvas[:, drop_pos:] *= wash_env[np.newaxis, :]
            end_b = min(total_len, drop_pos + b_drop.shape[1])
            canvas[:, drop_pos:end_b] += b_drop[:, : end_b - drop_pos]

        mix = soft_limiter(canvas, ceiling_db=-0.5)
        meta = {
            "style": plan.style,
            "stem_device": device_used if used_stem_loop else "full_mix",
            "used_stem_loop": used_stem_loop,
            "kick_phase_correction_ms": 0.0,
            "a_start_sample": start_a,
            "a_end_sample": min(audio_a.shape[1], start_a + build_len),
            "b_start_sample": start_b,
            "b_tail_start_sample": min(audio_b.shape[1], start_b + b_needed_native),
            "b_exit_bpm": float(b_exit_bpm),
            "transition_samples": int(mix.shape[1]),
            "transition_duration_sec": round(mix.shape[1] / sr, 3),
            "drop_hit_offset_sec": round(drop_pos / sr, 3),
        }
        return mix, meta

    if plan.style == "hpf_echo_out":
        # Track A sweeps HPF up and throws into a beat-synced Echo Out tail
        seg_a_raw = _pad_or_slice(audio_a, start_a, n_ov_a)
        seg_a_hpf = apply_dynamic_hpf_sweep(seg_a_raw, sr, start_hz=35.0, end_hz=2800.0)
        seg_a_echo = apply_beat_echo_out(
            seg_a_hpf,
            sr,
            bpm=plan.bpm_a,
            tail_beats=8.0,
            delay_beats=0.75,
            feedback=0.52,
        )

        # Fade A out right through the throw point
        n_total = seg_a_echo.shape[1]
        cut_pos = seg_a_raw.shape[1]
        # Track B enters cleanly at its native tempo (or beat-matched if close within 8%)
        bpm_diff_ratio = abs(plan.bpm_b - plan.bpm_a) / max(plan.bpm_a, 1e-6)
        b_entry_offset = max(0, cut_pos - int(round(2.0 * bar_sec_b * sr)))

        b_needed_native = max(sr, n_total - b_entry_offset)
        if bpm_diff_ratio <= 0.08:
            b_native_len = max(sr, int(round(b_needed_native * (plan.bpm_a / max(plan.bpm_b, 30.0)))))
            seg_b_raw = _pad_or_slice(audio_b, start_b, b_native_len) * gain_b
            seg_b = time_stretch_exact(seg_b_raw, sr, b_needed_native)
            b_consumed_end = min(audio_b.shape[1], start_b + b_native_len)
            b_exit_bpm = plan.bpm_a
        else:
            seg_b = _pad_or_slice(audio_b, start_b, b_needed_native) * gain_b
            b_consumed_end = min(audio_b.shape[1], start_b + b_needed_native)
            b_exit_bpm = plan.bpm_b

        # Brief 2-bar high/mid tease before dropping full low-end
        b_low = make_piecewise_curve(seg_b.shape[1], [(0.0, 0.0), (0.35, 0.0), (0.45, 1.0), (1.0, 1.0)])
        b_mid = make_piecewise_curve(seg_b.shape[1], [(0.0, 0.35), (0.35, 0.90), (0.45, 1.0), (1.0, 1.0)])
        b_high = make_piecewise_curve(seg_b.shape[1], [(0.0, 0.65), (0.30, 1.0), (1.0, 1.0)])
        seg_b_eq = apply_3band_automation(seg_b, sr, b_low, b_mid, b_high)

        mix = seg_a_echo.copy()
        end_b = min(mix.shape[1], b_entry_offset + seg_b_eq.shape[1])
        mix[:, b_entry_offset:end_b] += seg_b_eq[:, : end_b - b_entry_offset]
        mix = soft_limiter(mix, ceiling_db=-0.5)

        meta = {
            "style": plan.style,
            "a_start_sample": start_a,
            "a_end_sample": min(audio_a.shape[1], start_a + n_ov_a),
            "b_start_sample": start_b,
            "b_tail_start_sample": b_consumed_end,
            "b_exit_bpm": float(b_exit_bpm),
            "transition_samples": int(mix.shape[1]),
            "transition_duration_sec": round(mix.shape[1] / sr, 3),
        }
        return mix, meta

    # Beat-matched 3-band EQ blends: bass_swap & smooth_long
    seg_a = _pad_or_slice(audio_a, start_a, n_ov_a)
    seg_b_raw = _pad_or_slice(audio_b, start_b, n_ov_b_native) * gain_b
    seg_b = time_stretch_exact(seg_b_raw, sr, n_ov_a)

    # Sub-millisecond Kick-Transient Phase Lock (eliminates flamming / "跑马")
    kick_lag = find_kick_phase_lag(seg_a, seg_b, sr)
    if kick_lag != 0:
        seg_b = shift_stereo_padded(seg_b, kick_lag, sr=sr)
    kick_corr_ms = round(kick_lag / sr * 1000.0, 2)

    if plan.style == "smooth_long":
        a_low = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.46, 1.0), (0.54, 0.0), (1.0, 0.0)])
        a_mid = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.30, 0.90), (0.68, 0.42), (1.0, 0.0)])
        a_high = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.38, 0.80), (0.75, 0.35), (1.0, 0.0)])

        b_low = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.46, 0.0), (0.54, 1.0), (1.0, 1.0)])
        b_mid = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.28, 0.45), (0.62, 0.88), (1.0, 1.0)])
        b_high = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.20, 0.65), (0.55, 0.95), (1.0, 1.0)])
    else:
        # Classic DJ bass_swap: crisp swap right on the halfway phrase boundary
        a_low = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.48, 1.0), (0.52, 0.0), (1.0, 0.0)])
        a_mid = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.32, 0.85), (0.70, 0.35), (1.0, 0.0)])
        a_high = make_piecewise_curve(n_ov_a, [(0.0, 1.0), (0.35, 0.75), (0.72, 0.30), (1.0, 0.0)])

        b_low = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.48, 0.0), (0.52, 1.0), (1.0, 1.0)])
        b_mid = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.28, 0.45), (0.62, 0.85), (1.0, 1.0)])
        b_high = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (0.22, 0.75), (0.58, 0.95), (1.0, 1.0)])

    seg_a_eq = apply_3band_automation(seg_a, sr, a_low, a_mid, a_high)
    seg_b_eq = apply_3band_automation(seg_b, sr, b_low, b_mid, b_high)

    dom_b = make_piecewise_curve(n_ov_a, [(0.0, 0.0), (1.0, 1.0)])
    blended, eq_stats = apply_adaptive_spectral_eq(seg_a_eq, seg_b_eq, sr, dominance_b=dom_b)
    mix = soft_limiter(blended, ceiling_db=-0.5)
    meta = {
        "style": plan.style,
        "kick_phase_correction_ms": kick_corr_ms,
        "a_start_sample": start_a,
        "a_end_sample": min(audio_a.shape[1], start_a + n_ov_a),
        "b_start_sample": start_b,
        "b_tail_start_sample": min(audio_b.shape[1], start_b + n_ov_b_native),
        "b_exit_bpm": float(plan.bpm_a),
        "transition_samples": int(mix.shape[1]),
        "transition_duration_sec": round(mix.shape[1] / sr, 3),
        "adaptive_eq_stats": eq_stats,
    }
    return mix, meta


def _attach_transition_meta(entry: dict[str, Any], meta: dict[str, Any]) -> None:
    for key in (
        "stem_device",
        "used_stem_loop",
        "kick_phase_correction_ms",
        "drop_hit_offset_sec",
        "adaptive_eq_stats",
        "vocal_clash_stats",
        "stem_activity_a",
        "stem_activity_b",
        "applied_curves",
        "personal_model_meta",
    ):
        if key in meta:
            entry[key] = meta[key]


def render_single_transition_bridge(
    track_a: TrackAnalysis,
    track_b: TrackAnalysis,
    style: TransitionStyle,
    overlap_bars: int | None,
    output_bridge_path: str | Path,
    custom_curves: dict[str, list[float]] | None = None,
    mix_out_bar_a: int | None = None,
    mix_in_bar_b: int | None = None,
    preview_mode: bool = False,
    preview_pad_sec: float = 10.0,
    use_stems: bool = True,
) -> dict[str, Any]:
    """Render a single transition bridge (for continuous playback or fast Curve Studio audition)."""
    sr = TARGET_SR
    a_audio, _ = load_audio(track_a.path, target_sr=sr)
    b_audio, _ = load_audio(track_b.path, target_sr=sr)

    plan = plan_transition(track_a, track_b, style=style, preferred_bars=overlap_bars, use_stems=use_stems)
    if mix_out_bar_a is not None:
        bar_a = max(0, min(int(mix_out_bar_a), max(0, track_a.num_bars - 2)))
        plan.mix_out_bar_a = bar_a
        plan.mix_out_time_a = float(track_a.downbeat_times[bar_a])
    if mix_in_bar_b is not None:
        bar_b = max(0, min(int(mix_in_bar_b), max(0, track_b.num_bars - 2)))
        plan.mix_in_bar_b = bar_b
        plan.mix_in_time_b = float(track_b.downbeat_times[bar_b])

    trans_seg, meta = render_transition(
        a_audio,
        b_audio,
        plan,
        sr=sr,
        custom_curves=custom_curves,
        track_a_analysis=track_a,
        track_b_analysis=track_b,
    )

    seam_xfade = int(round(0.012 * sr))
    gain_b = _db_to_lin(plan.gain_db_b)
    if preview_mode:
        pad_samples = int(round(preview_pad_sec * sr))
        pre_end = meta["a_start_sample"]
        pre_start = max(0, pre_end - pad_samples)
        pre_seg = a_audio[:, pre_start:pre_end]

        post_start = meta["b_tail_start_sample"]
        post_end = min(b_audio.shape[1], post_start + pad_samples + int(round(4 * 4 * 60 / max(plan.bpm_b, 30.0) * sr)))
        post_raw = b_audio[:, post_start:post_end] * gain_b
        post_glided = render_tempo_glide(post_raw, sr, meta["b_exit_bpm"], plan.bpm_b, max_glide_bars=4)
        post_seg = post_glided[:, : min(post_glided.shape[1], pad_samples)]

        out_audio = crossfade_concat(pre_seg, trans_seg, seam_xfade)
        out_audio = crossfade_concat(out_audio, post_seg, seam_xfade)
        t_start_out = max(0.0, (pre_seg.shape[1] - seam_xfade) / sr)
        t_end_out = t_start_out + trans_seg.shape[1] / sr
    else:
        out_audio = trans_seg
        t_start_out = 0.0
        t_end_out = trans_seg.shape[1] / sr

    out_audio = soft_limiter(out_audio, ceiling_db=-0.5)
    saved_audio = save_audio(output_bridge_path, out_audio, sr=sr)

    entry = plan.to_dict()
    entry.update(
        {
            "track_a_title": track_a.title,
            "track_b_title": track_b.title,
            "output_start_sec": round(t_start_out, 3),
            "output_end_sec": round(t_end_out, 3),
            "transition_duration_sec": meta["transition_duration_sec"],
        }
    )
    _attach_transition_meta(entry, meta)

    report = {
        "version": "0.8.0",
        "preview_only": preview_mode,
        "reordered": False,
        "use_stems": bool(custom_curves is not None or plan.style.startswith("stem_") or plan.style == "my_ai_dj"),
        "sample_rate": sr,
        "output_path": str(saved_audio.resolve()),
        "output_duration_sec": round(out_audio.shape[1] / sr, 3),
        "tracks": [track_a.to_summary_dict(), track_b.to_summary_dict()],
        "transitions": [entry],
    }
    report_path = saved_audio.with_name(f"{saved_audio.stem}_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "filename": saved_audio.name,
        "output_path": str(saved_audio.resolve()),
        "report_path": str(report_path.resolve()),
        "a_cut_sec": round(meta["a_start_sample"] / sr, 4),
        "b_resume_sec": round(meta["b_tail_start_sample"] / sr, 4),
        "bridge_duration_sec": round(trans_seg.shape[1] / sr, 4),
        "gain_db_b": round(plan.gain_db_b, 2),
        "b_exit_bpm": round(float(meta["b_exit_bpm"]), 3),
        "report": report,
        "applied_curves": meta.get("applied_curves"),
    }


def _compute_peak_envelope(audio: np.ndarray, bins: int = 400) -> list[float]:
    """Compute normalized mono peak envelope (bins,) for stacked waveform display."""
    mono = np.mean(audio, axis=0) if audio.ndim == 2 else audio
    n = mono.shape[0]
    if n == 0:
        return [0.0] * bins
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    peaks = np.zeros(bins, dtype=np.float32)
    for i in range(bins):
        s0, s1 = int(edges[i]), int(edges[i + 1])
        if s1 > s0:
            peaks[i] = float(np.max(np.abs(mono[s0:s1])))
    mx = float(np.max(peaks)) if peaks.size else 1.0
    if mx > 1e-8:
        peaks = peaks / mx
    return [round(float(v), 3) for v in peaks]


def prepare_studio_stem_deck(
    track_a: TrackAnalysis,
    track_b: TrackAnalysis,
    overlap_bars: int,
    deck_dir: str | Path,
    mix_out_bar_a: int | None = None,
    mix_in_bar_b: int | None = None,
    lead_bars: int = 0,
    beat_offset_b: float = 0.0,
    stems_a: dict[str, np.ndarray] | None = None,
    stems_b: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Prepare and cache 8 phase-locked PCM_16 WAV stems with optional lead-in/out & waveforms."""
    import soundfile as sf

    from .stems import get_compute_device, separate_track_slice

    ddir = Path(deck_dir)
    meta_path = ddir / "meta.json"
    expected_files = [f"{prefix}_{nm}.wav" for prefix in ("a", "b") for nm in STEM_NAMES]
    if meta_path.is_file() and all((ddir / fn).is_file() for fn in expected_files):
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cached_meta["cached"] = True
            return cached_meta
        except Exception:
            pass

    sr = TARGET_SR
    lead_bars = max(0, min(int(lead_bars), 8))
    beat_offset_b = float(np.clip(beat_offset_b, -4.0, 4.0))

    plan = plan_transition(track_a, track_b, style="stem_progressive", preferred_bars=overlap_bars, use_stems=True)
    if mix_out_bar_a is not None:
        bar_a = max(0, min(int(mix_out_bar_a), max(0, track_a.num_bars - 2)))
        plan.mix_out_bar_a = bar_a
        plan.mix_out_time_a = float(track_a.downbeat_times[bar_a])
    if mix_in_bar_b is not None:
        bar_b = max(0, min(int(mix_in_bar_b), max(0, track_b.num_bars - 2)))
        plan.mix_in_bar_b = bar_b
        plan.mix_in_time_b = float(track_b.downbeat_times[bar_b])

    start_a = max(0, int(round(plan.mix_out_time_a * sr)))
    beat_sec_b = 60.0 / max(plan.bpm_b, 30.0)
    beat_slip_b = int(round(beat_offset_b * beat_sec_b * sr))
    start_b = max(0, int(round(plan.mix_in_time_b * sr)) + beat_slip_b)

    gain_b = _db_to_lin(plan.gain_db_b)
    bar_sec_a = 4.0 * 60.0 / max(plan.bpm_a, 30.0)
    bar_sec_b = 4.0 * 60.0 / max(plan.bpm_b, 30.0)
    n_ov_a = max(sr, int(round(plan.overlap_bars * bar_sec_a * sr)))
    n_ov_b_native = max(sr, int(round(plan.overlap_bars * bar_sec_b * sr)))

    lead_in_samples = min(start_a, int(round(lead_bars * bar_sec_a * sr))) if lead_bars > 0 else 0
    lead_out_samples = int(round(lead_bars * bar_sec_a * sr)) if lead_bars > 0 else 0
    lead_out_b_native = int(round(lead_bars * bar_sec_b * sr)) if lead_bars > 0 else 0
    total_samples = lead_in_samples + n_ov_a + lead_out_samples

    a_slice_start = max(0, start_a - lead_in_samples)
    a_slice_len = lead_in_samples + n_ov_a + lead_out_samples
    b_slice_len_native = n_ov_b_native + lead_out_b_native
    b_target_len = n_ov_a + lead_out_samples

    device_used = "precomputed"
    if stems_a is None:
        a_audio, _ = load_audio(track_a.path, target_sr=sr)
        device_used = get_compute_device()
        tid_a = f"{Path(track_a.path).stem}_{Path(track_a.path).stat().st_size if Path(track_a.path).is_file() else 0}"
        raw_a = separate_track_slice(a_audio, sr, a_slice_start, a_slice_len, track_id=tid_a, pad_sec=2.0)
    else:
        raw_a = stems_a

    if stems_b is None:
        b_audio, _ = load_audio(track_b.path, target_sr=sr)
        if device_used == "precomputed":
            device_used = get_compute_device()
        tid_b = f"{Path(track_b.path).stem}_{Path(track_b.path).stat().st_size if Path(track_b.path).is_file() else 0}"
        raw_b = separate_track_slice(b_audio, sr, start_b, b_slice_len_native, track_id=tid_b, pad_sec=2.0)
    else:
        raw_b = stems_b

    sa = _normalize_stem_dict(raw_a, total_samples)
    sb_native = _normalize_stem_dict(raw_b, b_slice_len_native)

    sb_active: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        sb_active[name] = time_stretch_exact(sb_native[name] * gain_b, sr, b_target_len)

    # Sub-millisecond Kick-Transient Phase Lock strictly on the overlap region
    ov_a_drums = sa["drums"][:, lead_in_samples : lead_in_samples + n_ov_a]
    ov_b_drums = sb_active["drums"][:, :n_ov_a]
    if plan.overlap_bars >= 24:
        ref_start = n_ov_a // 2
        kick_lag = find_kick_phase_lag(ov_a_drums[:, ref_start:], ov_b_drums[:, ref_start:], sr)
    else:
        kick_lag = find_kick_phase_lag(ov_a_drums, ov_b_drums, sr)
    if kick_lag != 0:
        for name in STEM_NAMES:
            sb_active[name] = shift_stereo_padded(sb_active[name], kick_lag, sr=sr)
    kick_corr_ms = round(kick_lag / sr * 1000.0, 2)

    # Left-pad B with lead_in_samples of silence so B enters right at overlap_start_sec
    sb: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        if lead_in_samples > 0:
            pad_l = np.zeros((2, lead_in_samples), dtype=np.float32)
            sb[name] = _pad_or_slice(np.concatenate([pad_l, sb_active[name]], axis=1), 0, total_samples)
        else:
            sb[name] = _pad_or_slice(sb_active[name], 0, total_samples)

    # Compute 400-bin stacked waveform peak envelopes
    sum_a = sum(sa[k] for k in STEM_NAMES)
    sum_b = sum(sb[k] for k in STEM_NAMES)
    peaks_a = _compute_peak_envelope(sum_a, bins=400)
    peaks_b = _compute_peak_envelope(sum_b, bins=400)

    ddir.mkdir(parents=True, exist_ok=True)
    for name in STEM_NAMES:
        wa = np.clip(np.nan_to_num(sa[name], nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        wb = np.clip(np.nan_to_num(sb[name], nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        sf.write(str(ddir / f"a_{name}.wav"), wa.T, sr, subtype="PCM_16")
        sf.write(str(ddir / f"b_{name}.wav"), wb.T, sr, subtype="PCM_16")

    meta = {
        "duration_sec": round(total_samples / sr, 4),
        "sample_rate": sr,
        "num_samples": int(total_samples),
        "overlap_samples": int(n_ov_a),
        "lead_in_samples": int(lead_in_samples),
        "lead_out_samples": int(lead_out_samples),
        "overlap_start_sec": round(lead_in_samples / sr, 4),
        "overlap_end_sec": round((lead_in_samples + n_ov_a) / sr, 4),
        "lead_in_sec": round(lead_in_samples / sr, 4),
        "lead_out_sec": round(lead_out_samples / sr, 4),
        "lead_bars": int(lead_bars),
        "beat_offset_b": round(beat_offset_b, 3),
        "bar_sec_a": round(bar_sec_a, 5),
        "bpm_a": round(float(plan.bpm_a), 3),
        "bpm_b": round(float(plan.bpm_b), 3),
        "mix_out_bar_a": int(plan.mix_out_bar_a),
        "mix_in_bar_b": int(plan.mix_in_bar_b),
        "mix_out_time_a": round(float(plan.mix_out_time_a), 3),
        "mix_in_time_b": round(float(start_b / sr), 3),
        "overlap_bars": int(plan.overlap_bars),
        "kick_phase_correction_ms": kick_corr_ms,
        "gain_db_b": round(float(plan.gain_db_b), 2),
        "stem_device": device_used,
        "peaks_a": peaks_a,
        "peaks_b": peaks_b,
        "cached": False,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def mix_playlist(
    track_paths: list[str | Path],
    output_path: str | Path,
    style: TransitionStyle = "auto",
    overlap_bars: int | None = None,
    reorder: bool = True,
    preview_only: bool = False,
    preview_pad_sec: float = 16.0,
    use_stems: bool = False,
) -> dict[str, Any]:
    """Analyze, optionally reorder, transition-render, and export a seamless DJ mix."""
    if len(track_paths) < 2:
        raise ValueError("mix_playlist requires at least 2 tracks.")

    analyses: list[TrackAnalysis] = [analyze_track(p, target_sr=TARGET_SR) for p in track_paths]
    if reorder:
        analyses = order_playlist(analyses)

    # Load stereo audio for each ordered track
    audios = [load_audio(tr.path, target_sr=TARGET_SR)[0] for tr in analyses]
    sr = TARGET_SR
    seam_xfade = int(round(0.012 * sr))  # 12ms raised-cosine seam protection
    pad_samples = int(round(preview_pad_sec * sr))

    # Build plans
    plans: list[TransitionPlan] = []
    for i in range(len(analyses) - 1):
        plans.append(
            plan_transition(
                analyses[i],
                analyses[i + 1],
                style=style,
                preferred_bars=overlap_bars,
                use_stems=use_stems,
            )
        )

    transitions_report: list[dict[str, Any]] = []
    if preview_only:
        output = np.zeros((2, 0), dtype=np.float32)
        for i, plan in enumerate(plans):
            a_audio = audios[i]
            b_audio = audios[i + 1]
            gain_b = _db_to_lin(plan.gain_db_b)
            trans_seg, meta = render_transition(a_audio, b_audio, plan, sr=sr)

            pre_end = meta["a_start_sample"]
            pre_start = max(0, pre_end - pad_samples)
            pre_seg = a_audio[:, pre_start:pre_end]

            post_start = meta["b_tail_start_sample"]
            post_end = min(b_audio.shape[1], post_start + pad_samples + int(round(4 * 4 * 60 / max(plan.bpm_b, 30.0) * sr)))
            post_raw = b_audio[:, post_start:post_end] * gain_b
            post_glided = render_tempo_glide(post_raw, sr, meta["b_exit_bpm"], plan.bpm_b, max_glide_bars=4)
            post_seg = post_glided[:, : min(post_glided.shape[1], pad_samples)]

            chunk = crossfade_concat(pre_seg, trans_seg, seam_xfade)
            chunk = crossfade_concat(chunk, post_seg, seam_xfade)

            # Fade edges slightly if multiple previews are concatenated
            if len(plans) > 1:
                edge = min(int(0.2 * sr), chunk.shape[1] // 4)
                chunk[:, :edge] *= np.linspace(0.0, 1.0, edge, dtype=np.float32)[np.newaxis, :]
                chunk[:, -edge:] *= np.linspace(1.0, 0.0, edge, dtype=np.float32)[np.newaxis, :]

            t_start_in_out = (output.shape[1] + max(0, pre_seg.shape[1] - seam_xfade)) / sr
            output = np.concatenate([output, chunk], axis=1) if output.shape[1] > 0 else chunk
            t_end_in_out = t_start_in_out + trans_seg.shape[1] / sr

            entry = plan.to_dict()
            entry.update(
                {
                    "track_a_title": analyses[i].title,
                    "track_b_title": analyses[i + 1].title,
                    "output_start_sec": round(t_start_in_out, 3),
                    "output_end_sec": round(t_end_in_out, 3),
                    "transition_duration_sec": meta["transition_duration_sec"],
                }
            )
            _attach_transition_meta(entry, meta)
            transitions_report.append(entry)
    else:
        # Full continuous mix
        output = np.zeros((2, 0), dtype=np.float32)
        cur_start_sample = 0
        cur_entry_bpm = analyses[0].bpm
        cur_gain = 1.0

        for i, plan in enumerate(plans):
            a_audio = audios[i]
            b_audio = audios[i + 1]
            trans_seg, meta = render_transition(a_audio, b_audio, plan, sr=sr)

            # Body of Track A from cur_start_sample up to mix_out start
            body_end = meta["a_start_sample"]
            body_a = a_audio[:, cur_start_sample:body_end] * cur_gain
            if i > 0:
                body_a = render_tempo_glide(body_a, sr, cur_entry_bpm, plan.bpm_a, max_glide_bars=8)

            output = crossfade_concat(output, body_a, seam_xfade if i > 0 else 0)
            t_start_in_out = max(0.0, (output.shape[1] - seam_xfade) / sr)
            output = crossfade_concat(output, trans_seg, seam_xfade)
            t_end_in_out = output.shape[1] / sr

            entry = plan.to_dict()
            entry.update(
                {
                    "track_a_title": analyses[i].title,
                    "track_b_title": analyses[i + 1].title,
                    "output_start_sec": round(t_start_in_out, 3),
                    "output_end_sec": round(t_end_in_out, 3),
                    "transition_duration_sec": meta["transition_duration_sec"],
                }
            )
            _attach_transition_meta(entry, meta)
            transitions_report.append(entry)

            cur_start_sample = meta["b_tail_start_sample"]
            cur_entry_bpm = meta["b_exit_bpm"]
            cur_gain = _db_to_lin(plan.gain_db_b)

        # Remaining tail of the final track
        final_tail = audios[-1][:, cur_start_sample:] * cur_gain
        final_tail = render_tempo_glide(final_tail, sr, cur_entry_bpm, analyses[-1].bpm, max_glide_bars=8)
        output = crossfade_concat(output, final_tail, seam_xfade)

    output = soft_limiter(output, ceiling_db=-0.5)
    saved_audio = save_audio(output_path, output, sr=sr)

    report_path = saved_audio.with_name(f"{saved_audio.stem}_report.json")
    report = {
        "version": "0.8.0",
        "preview_only": preview_only,
        "reordered": reorder,
        "use_stems": use_stems or style.startswith("stem_") or style == "my_ai_dj",
        "sample_rate": sr,
        "output_path": str(saved_audio.resolve()),
        "report_path": str(report_path.resolve()),
        "output_duration_sec": round(output.shape[1] / sr, 3),
        "tracks": [t.to_summary_dict() for t in analyses],
        "transitions": transitions_report,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
