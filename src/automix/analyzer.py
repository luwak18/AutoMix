"""Standalone audio analysis: EDM-tuned BPM/beatgrid, downbeat, phrases, and Camelot key."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
from mutagen import File as MutagenFile
from scipy.signal import butter, sosfiltfilt

from .io_audio import TARGET_SR, load_audio
from .models import TrackAnalysis

# Krumhansl-Schmuckler key profiles (C, C#, D, ..., B)
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Camelot wheel mapping
_MAJOR_TO_CAMELOT = {
    "C": "8B",
    "C#": "3B",
    "D": "10B",
    "D#": "5B",
    "E": "12B",
    "F": "7B",
    "F#": "2B",
    "G": "9B",
    "G#": "4B",
    "A": "11B",
    "A#": "6B",
    "B": "1B",
}
_MINOR_TO_CAMELOT = {
    "C": "5A",
    "C#": "12A",
    "D": "7A",
    "D#": "2A",
    "E": "9A",
    "F": "4A",
    "F#": "11A",
    "G": "6A",
    "G#": "1A",
    "A": "8A",
    "A#": "3A",
    "B": "10A",
}


def _read_optional_tags(path: Path) -> dict[str, Any]:
    """Read standard BPM/Key/Title metadata if present (purely diagnostic)."""
    meta: dict[str, Any] = {}
    try:
        audio_file = MutagenFile(str(path), easy=True)
        if audio_file is None or audio_file.tags is None:
            return meta
        for tag_key, out_key in (("title", "title"), ("bpm", "tag_bpm"), ("key", "tag_key")):
            val = audio_file.tags.get(tag_key)
            if val:
                meta[out_key] = str(val[0]) if isinstance(val, list) else str(val)
    except Exception:
        pass
    return meta


def _rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))
    return float(20.0 * np.log10(max(rms, 1e-9)))


def _bandpass_sub(mono: np.ndarray, sr: int, low_hz: float = 35.0, high_hz: float = 135.0) -> np.ndarray:
    sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, mono).astype(np.float32)


def _normalize_edm_bpm(bpm: float) -> float:
    if bpm <= 0.0 or not np.isfinite(bpm):
        return 126.0
    while bpm < 85.0 and bpm * 2.0 <= 185.0:
        bpm *= 2.0
    while bpm > 185.0 and bpm * 0.5 >= 85.0:
        bpm *= 0.5
    return float(bpm)


def _estimate_bpm_and_grid(
    mono: np.ndarray,
    sub_mono: np.ndarray,
    sr: int,
    duration_sec: float,
    hop_length: int = 512,
) -> tuple[float, list[float], np.ndarray]:
    """Estimate EDM-tuned constant BPM and phase-locked beatgrid."""
    onset_full = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop_length)
    onset_sub = librosa.onset.onset_strength(y=sub_mono, sr=sr, hop_length=hop_length)

    # Blend full onset and kick/sub-bass onset for strong 4/4 lock
    def _norm(v: np.ndarray) -> np.ndarray:
        mx = float(np.max(v)) if v.size else 0.0
        return v / mx if mx > 1e-8 else v

    onset_combined = 0.45 * _norm(onset_full) + 0.55 * _norm(onset_sub)

    tempo_raw, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_combined,
        sr=sr,
        hop_length=hop_length,
        trim=False,
    )
    tempo_val = float(np.atleast_1d(tempo_raw)[0])

    if beat_frames.size >= 8:
        beat_times_raw = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
        ibis = np.diff(beat_times_raw)
        valid_ibis = ibis[(ibis > 0.25) & (ibis < 1.2)]
        if valid_ibis.size >= 6:
            med_ibi = float(np.median(valid_ibis))
            # Refine using inlier IBIs within 5% of median
            inliers = valid_ibis[np.abs(valid_ibis - med_ibi) <= 0.05 * med_ibi]
            if inliers.size >= 4:
                bpm_est = 60.0 / float(np.mean(inliers))
            else:
                bpm_est = 60.0 / med_ibi
        else:
            bpm_est = tempo_val
    else:
        bpm_est = tempo_val

    bpm = _normalize_edm_bpm(bpm_est)

    # Fine tempo refinement (+/- 1.5% around bpm) using onset comb score
    period = 60.0 / bpm
    env_len = onset_combined.size
    frame_rate = sr / hop_length

    def _comb_score(cand_period: float, phase: float) -> float:
        times = np.arange(phase, duration_sec, cand_period)
        idxs = np.round(times * frame_rate).astype(np.int64)
        idxs = idxs[(idxs >= 0) & (idxs < env_len)]
        if idxs.size == 0:
            return 0.0
        return float(np.mean(onset_combined[idxs]))

    # Scan phase offset at initial BPM first (coarse then fine)
    coarse_phases = np.linspace(0.0, period, 80, endpoint=False)
    best_phase = float(max(coarse_phases, key=lambda ph: _comb_score(period, float(ph))))

    # Small fine sweep for BPM to minimize long-track drift
    best_bpm = bpm
    best_score = _comb_score(period, best_phase)
    for delta in np.linspace(-0.8, 0.8, 33):
        cand_bpm = bpm + float(delta)
        cand_period = 60.0 / cand_bpm
        # Re-center phase over first few beats
        ph = best_phase % cand_period
        sc = _comb_score(cand_period, ph)
        if sc > best_score:
            best_score = sc
            best_bpm = cand_bpm

    bpm = float(round(best_bpm, 2))
    # Snap integer-close electronic BPMs to prevent slow drift over 32-bar blends
    if abs(bpm - round(bpm)) <= 0.06:
        bpm = float(round(bpm))
    period = 60.0 / bpm

    # Final fine phase lock at rounded BPM
    fine_phases = np.linspace(0.0, period, 120, endpoint=False)
    best_phase = float(max(fine_phases, key=lambda ph: _comb_score(period, float(ph))))

    beat_times = np.arange(best_phase, duration_sec, period, dtype=np.float64)
    return bpm, [float(t) for t in beat_times], onset_combined


def _align_downbeats(
    beat_times: list[float],
    mono: np.ndarray,
    sub_mono: np.ndarray,
    onset_combined: np.ndarray,
    sr: int,
    hop_length: int = 512,
) -> tuple[list[float], list[float], list[float]]:
    """Select bar-1 phase offset (0..3) and compute bar-level RMS & bass energies."""
    if len(beat_times) < 4:
        return [0.0], [_rms_db(mono)], [_rms_db(sub_mono)]

    frame_rate = sr / hop_length
    bt = np.asarray(beat_times, dtype=np.float64)
    beat_env = np.zeros(len(bt), dtype=np.float64)
    for i, t in enumerate(bt):
        idx = int(round(t * frame_rate))
        lo = max(0, idx - 1)
        hi = min(onset_combined.size, idx + 2)
        if lo < hi:
            beat_env[i] = float(np.max(onset_combined[lo:hi]))

    # Compute per-beat RMS and sub-bass RMS for phrase-boundary cueing
    beat_rms = np.zeros(len(bt), dtype=np.float64)
    beat_sub = np.zeros(len(bt), dtype=np.float64)
    for i in range(len(bt)):
        s0 = int(round(bt[i] * sr))
        s1 = int(round((bt[i + 1] if i + 1 < len(bt) else len(mono) / sr) * sr))
        s0 = max(0, min(s0, len(mono) - 1))
        s1 = max(s0 + 1, min(s1, len(mono)))
        beat_rms[i] = float(np.sqrt(np.mean(np.square(mono[s0:s1], dtype=np.float64)) + 1e-12))
        beat_sub[i] = float(np.sqrt(np.mean(np.square(sub_mono[s0:s1], dtype=np.float64)) + 1e-12))

    best_offset = 0
    best_score = -1.0
    for offset in range(4):
        idxs = np.arange(offset, len(bt), 4)
        if idxs.size == 0:
            continue
        onset_score = float(np.mean(beat_env[idxs]))
        # Score by top-6 largest 4-beat sub-bass + RMS step contrasts
        steps: list[float] = []
        for idx in idxs:
            if idx >= 4 and idx + 4 <= len(beat_rms):
                sub_jump = abs(float(np.mean(beat_sub[idx : idx + 4])) - float(np.mean(beat_sub[idx - 4 : idx])))
                rms_jump = abs(float(np.mean(beat_rms[idx : idx + 4])) - float(np.mean(beat_rms[idx - 4 : idx])))
                steps.append(sub_jump + 0.5 * rms_jump)
        if steps:
            steps.sort(reverse=True)
            top_k = min(6, len(steps))
            phrase_step_score = float(np.mean(steps[:top_k]))
        else:
            phrase_step_score = 0.0
        combined = phrase_step_score + 0.03 * onset_score
        if combined > best_score:
            best_score = combined
            best_offset = offset

    downbeat_times = [float(bt[i]) for i in range(best_offset, len(bt), 4)]
    bar_energies: list[float] = []
    bar_bass_energies: list[float] = []
    total_len = len(mono)
    period_bar = 4.0 * float(np.median(np.diff(bt))) if len(bt) > 1 else 2.0

    for i, t0 in enumerate(downbeat_times):
        t1 = downbeat_times[i + 1] if i + 1 < len(downbeat_times) else min(total_len / sr, t0 + period_bar)
        s0 = max(0, min(int(round(t0 * sr)), total_len - 1))
        s1 = max(s0 + 1, min(int(round(t1 * sr)), total_len))
        seg = mono[s0:s1]
        seg_sub = sub_mono[s0:s1]
        bar_energies.append(float(np.sqrt(np.mean(np.square(seg, dtype=np.float64)) + 1e-12)))
        bar_bass_energies.append(float(np.sqrt(np.mean(np.square(seg_sub, dtype=np.float64)) + 1e-12)))

    return downbeat_times, bar_energies, bar_bass_energies


def _detect_key(mono: np.ndarray, sr: int) -> tuple[str, str]:
    """Detect musical key via CQT chroma + Krumhansl-Schmuckler correlation."""
    # Subsample long tracks for speed while keeping representative harmonic content
    max_samples = sr * 180
    if len(mono) > max_samples:
        start = (len(mono) - max_samples) // 2
        analysis_sig = mono[start : start + max_samples]
    else:
        analysis_sig = mono

    try:
        chroma = librosa.feature.chroma_cqt(
            y=analysis_sig,
            sr=sr,
            hop_length=2048,
            bins_per_octave=36,
        )
    except Exception:
        chroma = librosa.feature.chroma_stft(y=analysis_sig, sr=sr, hop_length=2048)

    profile = np.mean(chroma, axis=1)
    if not np.any(profile > 0):
        return "C major", "8B"

    best_corr = -2.0
    best_name = "C major"
    best_cam = "8B"

    for shift in range(12):
        maj_rot = np.roll(_KS_MAJOR, shift)
        min_rot = np.roll(_KS_MINOR, shift)
        corr_maj = float(np.corrcoef(profile, maj_rot)[0, 1])
        corr_min = float(np.corrcoef(profile, min_rot)[0, 1])
        pitch = _PITCH_NAMES[shift]
        if np.isfinite(corr_maj) and corr_maj > best_corr:
            best_corr = corr_maj
            best_name = f"{pitch} major"
            best_cam = _MAJOR_TO_CAMELOT[pitch]
        if np.isfinite(corr_min) and corr_min > best_corr:
            best_corr = corr_min
            best_name = f"{pitch} minor"
            best_cam = _MINOR_TO_CAMELOT[pitch]

    return best_name, best_cam


def _segment_phrases(
    bar_energies: list[float],
    bar_bass_energies: list[float],
) -> tuple[int, int, int, int, int, int, int]:
    """Return (mix_in_bar, groove_in_bar, intro_end_bar, outro_start_bar, mix_out_bar, active_end_bar, phrase_anchor_bar)."""
    n_bars = len(bar_energies)
    if n_bars <= 8:
        out = max(0, n_bars - 4)
        return 0, 0, 0, out, out, n_bars, 0

    energies = np.asarray(bar_energies, dtype=np.float64)
    bass = np.asarray(bar_bass_energies, dtype=np.float64)
    bass_ref = float(np.percentile(bass, 85)) if bass.size else 0.0
    energy_ref = float(np.percentile(energies, 85)) if energies.size else 0.0
    step = 8 if n_bars >= 40 else 4

    # Step A: phrase_anchor_bar (0..7 modulo phase of 8-bar phrases)
    phrase_anchor_bar = 0
    if n_bars >= 24:
        contrasts: dict[int, float] = {}
        for b in range(4, n_bars - 3):
            b_jump = abs(float(np.mean(bass[b : b + 4])) - float(np.mean(bass[b - 4 : b])))
            e_jump = abs(float(np.mean(energies[b : b + 4])) - float(np.mean(energies[b - 4 : b])))
            contrasts[b] = b_jump + 0.5 * e_jump
        best_res_score = -1.0
        for r in range(8):
            vals = sorted([v for k, v in contrasts.items() if k % 8 == r], reverse=True)
            res_score = float(sum(vals[:5]))
            if res_score > best_res_score:
                best_res_score = res_score
                phrase_anchor_bar = r

    # Step B: active_end_bar (last phrase-aligned boundary covering audible music)
    end_thresh = max(0.03, 0.22 * energy_ref)
    active_idxs = np.where(energies >= end_thresh)[0]
    last_active = int(active_idxs[-1]) if active_idxs.size else (n_bars - 1)
    # First phrase-aligned bar strictly after last_active (or nearest if near end)
    rem = (last_active + 1 - phrase_anchor_bar) % step
    snapped_end = (last_active + 1) if rem == 0 else (last_active + 1 + (step - rem))
    if snapped_end > n_bars:
        # Clamp back to largest phrase-aligned bar <= n_bars that stays >= last_active - step//2
        prev_aligned = snapped_end - step
        active_end_bar = prev_aligned if (prev_aligned >= last_active - step // 2 and prev_aligned > 0) else n_bars
    else:
        active_end_bar = snapped_end

    # Step C: candidate phrase bars inside [phrase_anchor_bar, active_end_bar)
    phrase_bars = [b for b in range(phrase_anchor_bar % step, active_end_bar, step)]
    if not phrase_bars:
        phrase_bars = list(range(0, active_end_bar, step)) or [0]

    # mix_in_bar: first phrase bar where audible audio starts (skips quiet pickup bar)
    in_thresh = max(0.02, 0.15 * energy_ref)
    mix_in_bar = phrase_bars[0]
    for b in phrase_bars:
        win_end = min(n_bars, b + 4)
        if float(np.mean(energies[b:win_end])) >= in_thresh:
            mix_in_bar = b
            break

    # groove_in_bar: first phrase bar (>= mix_in_bar, first 40%) where kick/bass groove enters
    groove_in_bar = mix_in_bar
    if bass_ref > 1e-6:
        max_groove = max(mix_in_bar + 1, int(active_end_bar * 0.40))
        for b in phrase_bars:
            if b < mix_in_bar or b > max_groove:
                continue
            win_end = min(n_bars, b + 4)
            if float(np.mean(bass[b:win_end])) >= 0.40 * bass_ref:
                groove_in_bar = b
                break

    # intro_end_bar: first phrase bar (>= groove_in_bar, first 55%) reaching full drop bass energy
    intro_end_bar = groove_in_bar
    if bass_ref > 1e-6:
        max_intro = max(groove_in_bar + 1, int(active_end_bar * 0.55))
        for b in phrase_bars:
            if b < groove_in_bar or b > max_intro:
                continue
            win_end = min(n_bars, b + 4)
            if float(np.mean(bass[b:win_end])) >= 0.70 * bass_ref:
                intro_end_bar = b
                break

    # Step D: outro_start_bar & mix_out_bar anchored AFTER the final drop
    high_idxs = np.where((bass[:active_end_bar] >= 0.72 * bass_ref) & (energies[:active_end_bar] >= 0.72 * energy_ref))[0]
    if high_idxs.size:
        last_high_bar = int(high_idxs[-1])
        after_drop = [b for b in phrase_bars if b > last_high_bar]
        if after_drop:
            outro_start_bar = after_drop[0]
        else:
            outro_start_bar = max(mix_in_bar, active_end_bar - step)
    else:
        outro_start_bar = max(mix_in_bar, active_end_bar - (16 if n_bars >= 48 else 8))

    default_outro_bars = 16 if n_bars >= 48 else 8
    if active_end_bar - outro_start_bar >= default_outro_bars:
        mix_out_bar = outro_start_bar
    else:
        ideal = active_end_bar - default_outro_bars
        valid = [b for b in phrase_bars if (intro_end_bar + 8 <= b <= active_end_bar - 8)]
        if not valid:
            valid = [b for b in phrase_bars if b <= max(0, active_end_bar - 8)] or [phrase_bars[0]]
        mix_out_bar = min(valid, key=lambda b: abs(b - ideal))

    return (
        int(mix_in_bar),
        int(groove_in_bar),
        int(intro_end_bar),
        int(outro_start_bar),
        int(mix_out_bar),
        int(active_end_bar),
        int(phrase_anchor_bar),
    )


def analyze_track(path: str | Path, target_sr: int = TARGET_SR) -> TrackAnalysis:
    """Analyze a local audio track completely standalone (no Serato required)."""
    p = Path(path)
    stereo, sr = load_audio(p, target_sr=target_sr)
    mono = np.mean(stereo, axis=0, dtype=np.float32)
    duration_sec = float(stereo.shape[1] / sr)

    sub_mono = _bandpass_sub(mono, sr)
    bpm, beat_times, onset_combined = _estimate_bpm_and_grid(mono, sub_mono, sr, duration_sec)
    downbeat_times, bar_energies, bar_bass_energies = _align_downbeats(
        beat_times, mono, sub_mono, onset_combined, sr
    )
    key_name, camelot = _detect_key(mono, sr)
    (
        mix_in_bar,
        groove_in_bar,
        intro_end_bar,
        outro_start_bar,
        mix_out_bar,
        active_end_bar,
        phrase_anchor_bar,
    ) = _segment_phrases(bar_energies, bar_bass_energies)

    # Body loudness from bars at or above median energy
    arr_e = np.asarray(bar_energies, dtype=np.float64)
    med_e = float(np.median(arr_e)) if arr_e.size else 0.0
    loud_bars = arr_e[arr_e >= med_e] if arr_e.size else np.array([1e-6])
    body_rms = float(np.mean(loud_bars)) if loud_bars.size else 1e-6
    body_rms_db = float(20.0 * np.log10(max(body_rms, 1e-9)))

    meta = _read_optional_tags(p)
    title = meta.get("title") or p.stem

    return TrackAnalysis(
        path=str(p.resolve()),
        title=title,
        duration_sec=duration_sec,
        sample_rate=sr,
        bpm=bpm,
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        bar_energies=bar_energies,
        bar_bass_energies=bar_bass_energies,
        key_name=key_name,
        camelot=camelot,
        body_rms_db=body_rms_db,
        mix_in_bar=mix_in_bar,
        mix_out_bar=mix_out_bar,
        intro_end_bar=intro_end_bar,
        outro_start_bar=outro_start_bar,
        source_metadata=meta,
        phrase_anchor_bar=phrase_anchor_bar,
        groove_in_bar=groove_in_bar,
        active_end_bar=active_end_bar,
    )
