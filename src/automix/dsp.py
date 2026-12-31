"""Audio DSP primitives for AutoMix: Rubber Band stretching, zero-phase 3-band isolator, HPF sweep, Echo Out."""

from __future__ import annotations

import numpy as np
import pedalboard
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, correlate, sosfiltfilt


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2, :]
    return np.ascontiguousarray(arr, dtype=np.float32)


def time_stretch_exact(audio: np.ndarray, sr: int, target_samples: int) -> np.ndarray:
    """Time-stretch stereo audio without changing pitch so length == target_samples exactly.

    Runtime-verified pedalboard 0.9.26 semantics:
      stretch_factor > 1.0 speeds up / shortens audio: out_len ~= in_len / stretch_factor.
      Therefore stretch_factor = in_len / target_samples = target_bpm / source_bpm.
    """
    stereo = _ensure_stereo(audio)
    in_len = stereo.shape[1]
    target_samples = int(max(1, target_samples))

    if abs(target_samples - in_len) <= 2:
        out = stereo
    else:
        stretch_factor = float(in_len) / float(target_samples)
        # Keep factor inside sane bounds to avoid extreme Rubber Band artifacts
        stretch_factor = float(np.clip(stretch_factor, 0.5, 2.0))
        out = pedalboard.time_stretch(
            stereo,
            float(sr),
            stretch_factor=stretch_factor,
            pitch_shift_in_semitones=0.0,
            high_quality=True,
            transient_mode="crisp",
            retain_phase_continuity=True,
            preserve_formants=True,
        )
        out = _ensure_stereo(out)

    cur_len = out.shape[1]
    if cur_len > target_samples:
        out = out[:, :target_samples].copy()
        fade_len = min(int(0.002 * sr), out.shape[1])
        if fade_len > 1:
            ramp = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
            out[:, -fade_len:] *= ramp
    elif cur_len < target_samples:
        pad = np.zeros((2, target_samples - cur_len), dtype=np.float32)
        out = np.concatenate([out, pad], axis=1)

    return np.ascontiguousarray(out, dtype=np.float32)


def split_3band_isolator(
    audio: np.ndarray,
    sr: int,
    low_cut: float = 250.0,
    high_cut: float = 2500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-phase 3-band DJ isolator split guaranteeing low + mid + high == audio."""
    stereo = _ensure_stereo(audio)
    # Use float64 for clean numerical precision in sosfiltfilt
    x = stereo.astype(np.float64)
    nyq = 0.5 * sr
    lc = float(np.clip(low_cut, 40.0, nyq * 0.4))
    hc = float(np.clip(high_cut, lc * 2.0, nyq * 0.85))

    if x.shape[1] < 32:
        zeros = np.zeros_like(stereo)
        return zeros, stereo.copy(), zeros

    sos_low = butter(2, lc, btype="lowpass", fs=sr, output="sos")
    sos_high = butter(2, hc, btype="highpass", fs=sr, output="sos")

    low = sosfiltfilt(sos_low, x, axis=-1)
    high = sosfiltfilt(sos_high, x, axis=-1)
    mid = x - low - high

    return (
        np.ascontiguousarray(low, dtype=np.float32),
        np.ascontiguousarray(mid, dtype=np.float32),
        np.ascontiguousarray(high, dtype=np.float32),
    )


def apply_3band_automation(
    audio: np.ndarray,
    sr: int,
    low_curve: np.ndarray,
    mid_curve: np.ndarray,
    high_curve: np.ndarray,
    low_cut: float = 250.0,
    high_cut: float = 2500.0,
) -> np.ndarray:
    """Apply sample-accurate 3-band EQ automation curves to stereo audio."""
    low, mid, high = split_3band_isolator(audio, sr, low_cut=low_cut, high_cut=high_cut)
    n = low.shape[1]
    lc = np.asarray(low_curve, dtype=np.float32)[:n]
    mc = np.asarray(mid_curve, dtype=np.float32)[:n]
    hc = np.asarray(high_curve, dtype=np.float32)[:n]
    out = low * lc[np.newaxis, :] + mid * mc[np.newaxis, :] + high * hc[np.newaxis, :]
    return np.ascontiguousarray(out, dtype=np.float32)


def make_piecewise_curve(n_samples: int, keyframes: list[tuple[float, float]]) -> np.ndarray:
    """Generate a smooth raised-cosine curve across n_samples from normalized keyframes."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if not keyframes:
        return np.ones(n_samples, dtype=np.float32)

    pts = sorted([(float(p), float(v)) for p, v in keyframes], key=lambda item: item[0])
    pos = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    curve = np.full(n_samples, pts[0][1], dtype=np.float64)

    for (p0, v0), (p1, v1) in zip(pts[:-1], pts[1:]):
        if p1 <= p0:
            curve[pos >= p1] = v1
            continue
        mask = (pos >= p0) & (pos <= p1)
        if np.any(mask):
            t = (pos[mask] - p0) / (p1 - p0)
            smooth = 0.5 * (1.0 - np.cos(np.pi * t))
            curve[mask] = v0 + (v1 - v0) * smooth

    curve[pos >= pts[-1][0]] = pts[-1][1]
    return curve.astype(np.float32)


def apply_dynamic_hpf_sweep(
    audio: np.ndarray,
    sr: int,
    start_hz: float = 35.0,
    end_hz: float = 2600.0,
    n_stages: int = 8,
) -> np.ndarray:
    """Smooth, click-free logarithmic HPF sweep via crossfaded zero-phase filter bank."""
    stereo = _ensure_stereo(audio)
    n = stereo.shape[1]
    if n < 64:
        return stereo.copy()

    nyq = 0.5 * sr
    f0 = float(np.clip(start_hz, 20.0, nyq * 0.4))
    f1 = float(np.clip(end_hz, f0 * 1.1, nyq * 0.8))

    # Build a small bank of logarithmically spaced HPFs (stage 0 is dry/lowest cut)
    freqs = np.geomspace(f0, f1, n_stages)
    filtered: list[np.ndarray] = [stereo.astype(np.float64)]
    for freq in freqs[1:]:
        sos = butter(2, float(freq), btype="highpass", fs=sr, output="sos")
        filtered.append(sosfiltfilt(sos, stereo.astype(np.float64), axis=-1))

    # Smoothly morph stage index with a raised-cosine/exponential progression
    prog = np.linspace(0.0, 1.0, n, dtype=np.float64) ** 1.15
    stage_pos = prog * (n_stages - 1)
    out = np.zeros((2, n), dtype=np.float64)

    for idx in range(n_stages):
        # Triangular/cosine blending weight around stage idx
        dist = np.abs(stage_pos - idx)
        w = np.where(dist < 1.0, 0.5 * (1.0 + np.cos(np.pi * dist)), 0.0)
        if np.any(w > 0.0):
            out += filtered[idx] * w[np.newaxis, :]

    return np.ascontiguousarray(out, dtype=np.float32)


def apply_beat_echo_out(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    tail_beats: float = 8.0,
    delay_beats: float = 0.75,
    feedback: float = 0.52,
    damp_hz: float = 4500.0,
) -> np.ndarray:
    """Stereo beat-synced tape-style Echo Out extending into a clean decaying tail."""
    stereo = _ensure_stereo(audio)
    n_in = stereo.shape[1]
    beat_sec = 60.0 / max(bpm, 30.0)
    delay_samples = max(1, int(round(delay_beats * beat_sec * sr)))
    tail_samples = max(delay_samples, int(round(tail_beats * beat_sec * sr)))
    n_total = n_in + tail_samples

    # Gentle LPF darkening for natural tape-delay repeats (applied per feedback tap)
    sos_damp = butter(1, float(np.clip(damp_hz, 800.0, 0.45 * sr)), btype="lowpass", fs=sr, output="sos")

    # Build wet feed: emphasize the last 2 beats before cut (classic Serato Echo Out throw)
    feed = np.zeros((2, n_total), dtype=np.float64)
    throw_len = min(n_in, int(round(2.0 * beat_sec * sr)))
    if throw_len > 0:
        throw_env = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, throw_len))
        feed[:, n_in - throw_len : n_in] = stereo[:, n_in - throw_len : n_in].astype(np.float64) * throw_env[np.newaxis, :]

    # Generate discrete darkened echoes (fast, exact, zero instability)
    wet = np.zeros((2, n_total), dtype=np.float64)
    cur_tap = feed.copy()
    gain = float(np.clip(feedback, 0.1, 0.82))
    max_taps = max(1, int(np.ceil(tail_samples / delay_samples)) + 2)

    for tap in range(1, max_taps + 1):
        shift = tap * delay_samples
        if shift >= n_total:
            break
        cur_tap = sosfiltfilt(sos_damp, cur_tap, axis=-1) if cur_tap.shape[1] > 16 else cur_tap
        amp = gain**tap
        # Slight stereo ping-pong warmth
        tap_sig = cur_tap[:, : n_total - shift] * amp
        if tap % 2 == 1:
            wet[0, shift:] += tap_sig[0] * 1.05
            wet[1, shift:] += tap_sig[1] * 0.85
        else:
            wet[0, shift:] += tap_sig[0] * 0.85
            wet[1, shift:] += tap_sig[1] * 1.05

    # Fade dry tail cleanly out over the final 0.5 beat so cut never clicks
    dry = np.zeros((2, n_total), dtype=np.float64)
    dry[:, :n_in] = stereo.astype(np.float64)
    fade_n = min(n_in, max(64, int(round(0.25 * beat_sec * sr))))
    dry[:, n_in - fade_n : n_in] *= np.linspace(1.0, 0.0, fade_n)[np.newaxis, :]

    # Smooth tail fade-out on final 1 beat
    tail_fade = min(n_total, max(64, int(round(1.0 * beat_sec * sr))))
    wet[:, -tail_fade:] *= (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, tail_fade))))[np.newaxis, :]

    out = dry + 0.82 * wet
    return np.ascontiguousarray(out, dtype=np.float32)


def soft_limiter(audio: np.ndarray, ceiling_db: float = -0.5, knee_db: float = -3.0) -> np.ndarray:
    """Transparent soft-knee limiter leaving levels below knee_db untouched."""
    stereo = _ensure_stereo(audio).astype(np.float64)
    ceiling = 10.0 ** (ceiling_db / 20.0)
    knee = 10.0 ** (knee_db / 20.0)
    if knee >= ceiling:
        return np.clip(stereo, -ceiling, ceiling).astype(np.float32)

    abs_x = np.abs(stereo)
    span = ceiling - knee
    compressed = np.where(
        abs_x <= knee,
        abs_x,
        knee + span * np.tanh((abs_x - knee) / max(span, 1e-6)),
    )
    out = np.sign(stereo) * np.minimum(compressed, ceiling)
    return np.ascontiguousarray(out, dtype=np.float32)


def crossfade_concat(a: np.ndarray, b: np.ndarray, fade_samples: int) -> np.ndarray:
    """Concatenate two stereo arrays with a short raised-cosine crossfade to prevent clicks."""
    sa = _ensure_stereo(a)
    sb = _ensure_stereo(b)
    if sa.shape[1] == 0:
        return sb.copy()
    if sb.shape[1] == 0:
        return sa.copy()

    n_fade = min(int(max(0, fade_samples)), sa.shape[1], sb.shape[1])
    if n_fade <= 1:
        return np.concatenate([sa, sb], axis=1)

    t = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
    fade_out = 0.5 * (1.0 + np.cos(np.pi * t))
    fade_in = 1.0 - fade_out
    seam = sa[:, -n_fade:] * fade_out[np.newaxis, :] + sb[:, :n_fade] * fade_in[np.newaxis, :]
    return np.ascontiguousarray(np.concatenate([sa[:, :-n_fade], seam, sb[:, n_fade:]], axis=1), dtype=np.float32)


def render_tempo_glide(
    audio: np.ndarray,
    sr: int,
    start_bpm: float,
    end_bpm: float,
    max_glide_bars: int = 8,
) -> np.ndarray:
    """Smoothly glide post-overlap audio from start_bpm back to its native end_bpm.

    Splits the glide region into 1-bar chunks with 30ms raised-cosine overlap-add crossfades.
    """
    stereo = _ensure_stereo(audio)
    if abs(end_bpm - start_bpm) <= 0.25 or stereo.shape[1] < sr:
        return stereo

    avg_bpm = 0.5 * (start_bpm + end_bpm)
    bar_samples_native = int(round(4.0 * 60.0 / max(end_bpm, 30.0) * sr))
    if bar_samples_native <= int(0.1 * sr):
        return stereo

    n_bars = min(max_glide_bars, max(1, stereo.shape[1] // bar_samples_native))
    glide_native_len = min(stereo.shape[1], n_bars * bar_samples_native)
    glide_src = stereo[:, :glide_native_len]
    remainder = stereo[:, glide_native_len:]

    xfade = int(round(0.030 * sr))
    out = np.zeros((2, 0), dtype=np.float32)

    for i in range(n_bars):
        # Step smoothly from start_bpm -> end_bpm across bars
        frac = (i + 0.5) / n_bars
        bar_bpm = start_bpm + (end_bpm - start_bpm) * frac
        s0 = i * bar_samples_native
        s1 = min(glide_native_len, s0 + bar_samples_native + (xfade if i < n_bars - 1 else 0))
        chunk = glide_src[:, s0:s1]
        if chunk.shape[1] < 64:
            continue
        # Target length scaled by end_bpm / bar_bpm
        target_len = int(round(chunk.shape[1] * (end_bpm / max(bar_bpm, 30.0))))
        stretched_chunk = time_stretch_exact(chunk, sr, target_len)
        out = crossfade_concat(out, stretched_chunk, xfade if i > 0 else 0)

    if remainder.shape[1] > 0:
        out = crossfade_concat(out, remainder, min(xfade, int(0.015 * sr)))
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_highpass_fixed(
    audio: np.ndarray,
    sr: int,
    cutoff_hz: float = 180.0,
) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth HPF to strip sub-kick from overlapping drums."""
    stereo = _ensure_stereo(audio)
    if stereo.shape[1] < 32:
        return stereo.copy()
    fc = float(np.clip(cutoff_hz, 25.0, 0.45 * sr))
    sos = butter(2, fc, btype="highpass", fs=sr, output="sos")
    out = sosfiltfilt(sos, stereo.astype(np.float64), axis=-1)
    return np.ascontiguousarray(out, dtype=np.float32)


def _band_rms_envelope(band: np.ndarray, sr: int, window_sec: float = 0.25) -> np.ndarray:
    """Compute smooth mono RMS envelope (N,) for a stereo band in milliseconds."""
    power = np.mean(np.square(band.astype(np.float64)), axis=0)
    win = max(1, int(round(window_sec * sr)))
    smoothed = uniform_filter1d(power, size=win, mode="nearest")
    return np.sqrt(np.maximum(smoothed, 1e-12))


def apply_adaptive_spectral_eq(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    dominance_b: np.ndarray | None = None,
    mid_max_duck_db: float = 4.5,
    high_max_duck_db: float = 3.5,
    low_max_duck_db: float = 6.0,
    floor_db: float = -34.0,
    low_cut: float = 250.0,
    high_cut: float = 2500.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Dynamically duck clashing 3-band energy between Track A and Track B.

    Returns (summed_stereo, stats_dict).
    """
    sa = _ensure_stereo(audio_a)
    sb = _ensure_stereo(audio_b)
    n = min(sa.shape[1], sb.shape[1])
    sa = sa[:, :n]
    sb = sb[:, :n]

    if dominance_b is None:
        dom_b = make_piecewise_curve(n, [(0.0, 0.0), (1.0, 1.0)]).astype(np.float64)
    else:
        dom_b = np.clip(np.asarray(dominance_b, dtype=np.float64)[:n], 0.0, 1.0)
    dom_a = 1.0 - dom_b

    low_a, mid_a, high_a = split_3band_isolator(sa, sr, low_cut=low_cut, high_cut=high_cut)
    low_b, mid_b, high_b = split_3band_isolator(sb, sr, low_cut=low_cut, high_cut=high_cut)

    floor_lin = 10.0 ** (floor_db / 20.0)
    ref_scale = 10.0 ** (-18.0 / 20.0)
    summed = np.zeros((2, n), dtype=np.float64)
    stats: dict[str, float] = {}

    bands = (
        ("low", low_a, low_b, float(low_max_duck_db)),
        ("mid", mid_a, mid_b, float(mid_max_duck_db)),
        ("high", high_a, high_b, float(high_max_duck_db)),
    )

    for name, ba, bb, max_duck in bands:
        env_a = _band_rms_envelope(ba, sr)
        env_b = _band_rms_envelope(bb, sr)

        both_active = np.clip((np.minimum(env_a, env_b) - floor_lin) / max(ref_scale - floor_lin, 1e-6), 0.0, 1.0)
        balance = np.minimum(env_a, env_b) / (np.maximum(env_a, env_b) + 1e-6)
        clash = both_active * balance

        duck_a_db = max_duck * clash * dom_b
        duck_b_db = max_duck * clash * dom_a

        gain_a = np.power(10.0, -duck_a_db / 20.0)
        gain_b = np.power(10.0, -duck_b_db / 20.0)

        summed += ba.astype(np.float64) * gain_a[np.newaxis, :]
        summed += bb.astype(np.float64) * gain_b[np.newaxis, :]

        stats[f"avg_{name}_duck_a_db"] = round(float(np.mean(duck_a_db)), 2)
        stats[f"max_{name}_duck_a_db"] = round(float(np.max(duck_a_db)), 2)
        stats[f"avg_{name}_duck_b_db"] = round(float(np.mean(duck_b_db)), 2)
        stats[f"max_{name}_duck_b_db"] = round(float(np.max(duck_b_db)), 2)

    return np.ascontiguousarray(summed, dtype=np.float32), stats


def find_kick_phase_lag(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    sr: int,
    max_lag_ms: float = 60.0,
) -> int:
    """Find sub-millisecond kick-transient lag between Track A and Track B.

    Returns lag in samples to shift Track B right (positive = delay B, negative = advance B)
    so B's kick transients lock tightly onto A's kicks.
    """
    a = np.asarray(sig_a, dtype=np.float64)
    b = np.asarray(sig_b, dtype=np.float64)
    if a.ndim == 2:
        a = np.mean(a, axis=0)
    if b.ndim == 2:
        b = np.mean(b, axis=0)

    n = min(a.shape[0], b.shape[0])
    if n < int(0.5 * sr):
        return 0
    a = a[:n]
    b = b[:n]

    # Focus on the active middle 60% when long enough
    if n >= sr * 8:
        s0 = int(round(0.2 * n))
        s1 = int(round(0.8 * n))
        a = a[s0:s1]
        b = b[s0:s1]

    sos = butter(4, [40.0, min(130.0, 0.4 * sr)], btype="bandpass", fs=sr, output="sos")
    sub_a = sosfiltfilt(sos, a)
    sub_b = sosfiltfilt(sos, b)

    # Half-wave positive transient envelope smoothed with 6ms window
    win = max(1, int(round(0.006 * sr)))
    env_a = uniform_filter1d(np.maximum(0.0, np.diff(np.abs(sub_a), prepend=0.0)), size=win, mode="nearest")
    env_b = uniform_filter1d(np.maximum(0.0, np.diff(np.abs(sub_b), prepend=0.0)), size=win, mode="nearest")

    if float(np.max(env_a)) < 1e-5 or float(np.max(env_b)) < 1e-5:
        return 0

    max_lag = max(1, min(int(round(max_lag_ms * 1e-3 * sr)), len(env_a) // 4))
    xc = correlate(env_a, env_b, mode="full", method="fft")
    center = len(env_b) - 1
    lo = center - max_lag
    hi = center + max_lag + 1
    window = xc[lo:hi]

    peak_offset = int(np.argmax(window))
    peak_val = float(window[peak_offset])
    zero_val = float(xc[center])
    med_val = float(np.median(window))

    # Reject weak/ambient matches so beatless passages aren't shifted randomly
    if peak_val <= 1.08 * max(zero_val, 1e-12) and peak_val <= 1.35 * max(med_val, 1e-12):
        return 0

    return peak_offset - max_lag


def shift_stereo_padded(audio: np.ndarray, lag_samples: int, sr: int = 44100) -> np.ndarray:
    """Shift stereo (2, N) by lag_samples (positive = delay/right, negative = advance/left).

    Preserves exact shape (2, N) and adds a tiny 5ms micro-fade at the exposed edge.
    """
    stereo = _ensure_stereo(audio)
    lag = int(lag_samples)
    n = stereo.shape[1]
    if lag == 0 or n == 0:
        return stereo.copy()

    out = np.zeros_like(stereo)
    fade_len = min(int(round(0.005 * sr)), n // 4)

    if lag > 0:
        if lag >= n:
            return out
        out[:, lag:] = stereo[:, : n - lag]
        if fade_len > 1:
            ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            out[:, lag : min(n, lag + fade_len)] *= ramp[: min(fade_len, n - lag)][np.newaxis, :]
    else:
        adv = -lag
        if adv >= n:
            return out
        out[:, : n - adv] = stereo[:, adv:]
        if fade_len > 1:
            ramp = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
            end_pos = n - adv
            start_f = max(0, end_pos - fade_len)
            out[:, start_f:end_pos] *= ramp[-(end_pos - start_f) :][np.newaxis, :]

    return np.ascontiguousarray(out, dtype=np.float32)
