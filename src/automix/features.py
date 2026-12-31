"""Rich per-step Acoustic, Timbre, and Harmonic-Clash sequence feature extractor for AutoMix v0.7."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .models import TrackAnalysis
from .planner import camelot_compatibility

SEQ_STEPS = 32
SEQ_FEAT_DIM = 48
STEM_KEYS: tuple[str, ...] = ("drums", "bass", "other", "vocals")


def _to_mono(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        return np.mean(arr, axis=0, dtype=np.float32)
    return arr


def _compute_step_spectral_stats(
    audio: np.ndarray,
    sr: int,
    n_steps: int = SEQ_STEPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-step (rms_norm, centroid_norm, flatness_norm, onset_norm) in [0, 1]."""
    mono = _to_mono(audio)
    n = mono.shape[0]
    if n < 64:
        z = np.zeros(n_steps, dtype=np.float32)
        return z, z.copy(), z.copy(), z.copy()

    n_fft = 1024
    hop = 512
    # Pad very short audio
    if n < n_fft:
        mono = np.pad(mono, (0, n_fft - n))

    # Vectorized STFT magnitude via librosa
    mag = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop, center=True)).astype(np.float64)
    freqs = np.linspace(0.0, 0.5 * sr, mag.shape[0], dtype=np.float64)
    n_frames = mag.shape[1]

    # Per-frame RMS
    rms_frames = np.sqrt(np.mean(np.square(mag), axis=0) + 1e-12)
    # Per-frame spectral centroid (Hz -> log normalized over 80..10000 Hz)
    mag_sum = np.sum(mag, axis=0) + 1e-12
    cent_hz = np.sum(mag * freqs[:, np.newaxis], axis=0) / mag_sum
    log_lo, log_hi = np.log10(80.0), np.log10(10000.0)
    cent_frames = np.clip((np.log10(np.maximum(cent_hz, 80.0)) - log_lo) / (log_hi - log_lo), 0.0, 1.0)
    # Per-frame spectral flatness (geometric / arithmetic mean)
    log_mag = np.log(np.maximum(mag, 1e-10))
    geom = np.exp(np.mean(log_mag, axis=0))
    arith = np.mean(mag, axis=0) + 1e-10
    flat_frames = np.clip(geom / arith, 0.0, 1.0)
    # Per-frame positive spectral flux (onset density)
    diff = np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1]))
    flux_frames = np.mean(diff, axis=0)

    # Aggregate frames into n_steps buckets
    edges = np.linspace(0, n_frames, n_steps + 1, dtype=np.int64)
    rms_s = np.zeros(n_steps, dtype=np.float32)
    cent_s = np.zeros(n_steps, dtype=np.float32)
    flat_s = np.zeros(n_steps, dtype=np.float32)
    onset_s = np.zeros(n_steps, dtype=np.float32)

    # Direct time-domain RMS per step gives exact dBFS scale
    t_edges = np.linspace(0, mono.shape[0], n_steps + 1, dtype=np.int64)
    flux_ref = max(float(np.percentile(flux_frames, 95)), 1e-5)

    for i in range(n_steps):
        ts0, ts1 = int(t_edges[i]), max(int(t_edges[i]) + 1, int(t_edges[i + 1]))
        td_rms = float(np.sqrt(np.mean(np.square(mono[ts0:ts1].astype(np.float64))) + 1e-12))
        db = 20.0 * np.log10(max(td_rms, 1e-9))
        rms_s[i] = float(np.clip((db + 45.0) / 40.0, 0.0, 1.0))

        fs0, fs1 = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
        fs1 = min(n_frames, fs1)
        weights = rms_frames[fs0:fs1] + 1e-9
        cent_s[i] = float(np.sum(cent_frames[fs0:fs1] * weights) / np.sum(weights))
        flat_s[i] = float(np.mean(flat_frames[fs0:fs1]))
        onset_s[i] = float(np.clip(np.mean(flux_frames[fs0:fs1]) / flux_ref, 0.0, 1.0))

    return rms_s, cent_s, flat_s, onset_s


def _compute_chroma_and_clash(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    n_steps: int = SEQ_STEPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (harmonic_sim (T,), semitone_clash (T,), band_clash (T, 3))."""
    ma = _to_mono(audio_a)
    mb = _to_mono(audio_b)
    n = min(ma.shape[0], mb.shape[0])
    if n < 256:
        return (
            np.full(n_steps, 0.5, dtype=np.float32),
            np.zeros(n_steps, dtype=np.float32),
            np.zeros((n_steps, 3), dtype=np.float32),
        )
    ma = ma[:n]
    mb = mb[:n]

    hop = 1024
    try:
        ca = librosa.feature.chroma_cqt(y=ma, sr=sr, hop_length=hop, bins_per_octave=36)
        cb = librosa.feature.chroma_cqt(y=mb, sr=sr, hop_length=hop, bins_per_octave=36)
    except Exception:
        ca = librosa.feature.chroma_stft(y=ma, sr=sr, n_fft=4096, hop_length=hop)
        cb = librosa.feature.chroma_stft(y=mb, sr=sr, n_fft=4096, hop_length=hop)
    nf = min(ca.shape[1], cb.shape[1])
    edges = np.linspace(0, nf, n_steps + 1, dtype=np.int64)

    harm_sim = np.zeros(n_steps, dtype=np.float32)
    semi_clash = np.zeros(n_steps, dtype=np.float32)

    for i in range(n_steps):
        s0, s1 = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
        s1 = min(nf, s1)
        va = np.mean(ca[:, s0:s1], axis=1)
        vb = np.mean(cb[:, s0:s1], axis=1)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na < 1e-6 or nb < 1e-6:
            harm_sim[i] = 0.5
            semi_clash[i] = 0.0
            continue
        ua = va / na
        ub = vb / nb
        harm_sim[i] = float(np.clip(np.dot(ua, ub), 0.0, 1.0))
        # Adjacent semitone clash (±1 bin energy overlap)
        neighbors = np.roll(ub, 1) + np.roll(ub, -1)
        semi_clash[i] = float(np.clip(np.sum(ua * neighbors) * 0.75, 0.0, 1.0))

    # 3-band simultaneous energy clash (low <250Hz, mid 250-2500Hz, high >2500Hz)
    nyq = 0.5 * sr
    sos_low = butter(2, min(250.0, nyq * 0.4), btype="lowpass", fs=sr, output="sos")
    sos_high = butter(2, min(2500.0, nyq * 0.8), btype="highpass", fs=sr, output="sos")
    la = sosfiltfilt(sos_low, ma.astype(np.float64))
    ha = sosfiltfilt(sos_high, ma.astype(np.float64))
    mia = ma.astype(np.float64) - la - ha

    lb = sosfiltfilt(sos_low, mb.astype(np.float64))
    hb = sosfiltfilt(sos_high, mb.astype(np.float64))
    mib = mb.astype(np.float64) - lb - hb

    band_clash = np.zeros((n_steps, 3), dtype=np.float32)
    t_edges = np.linspace(0, n, n_steps + 1, dtype=np.int64)
    for i in range(n_steps):
        ts0, ts1 = int(t_edges[i]), max(int(t_edges[i]) + 1, int(t_edges[i + 1]))
        for bi, (ba, bb) in enumerate(((la, lb), (mia, mib), (ha, hb))):
            ra = float(np.sqrt(np.mean(np.square(ba[ts0:ts1])) + 1e-12))
            rb = float(np.sqrt(np.mean(np.square(bb[ts0:ts1])) + 1e-12))
            band_clash[i, bi] = float(np.clip(min(ra, rb) / 0.18, 0.0, 1.0))

    return harm_sim, semi_clash, band_clash


def extract_transition_sequence(
    track_a: TrackAnalysis,
    track_b: TrackAnalysis,
    overlap_bars: int = 32,
    stems_a: dict[str, np.ndarray] | None = None,
    stems_b: dict[str, np.ndarray] | None = None,
    sr: int = 44100,
    n_steps: int = SEQ_STEPS,
) -> np.ndarray:
    """Extract rich (32, 48) float32 Acoustic + Timbre + Harmonic-Clash sequence features.

    Layout per step (48 dims):
      0..15  : Track A 4 stems × (rms, centroid, flatness, onset)
      16..31 : Track B 4 stems × (rms, centroid, flatness, onset)
      32     : harmonic_sim (cosine similarity of 12-bin chroma)
      33     : semitone_clash (±1 semitone clash energy)
      34..36 : band_clash (low, mid, high simultaneous energy)
      37..47 : [progress, is_4bar, is_8bar, bpm_a_n, bpm_b_n, bpm_diff_n,
                cam_score, rms_diff_n, overlap_bars_n, a_tail_e, b_head_e]
    """
    seq = np.zeros((n_steps, SEQ_FEAT_DIM), dtype=np.float32)

    if stems_a is not None and stems_b is not None:
        # 4-stem acoustic & timbre stats (32 dims)
        for idx, k in enumerate(STEM_KEYS):
            ra, ca, fa, oa = _compute_step_spectral_stats(stems_a[k], sr, n_steps)
            rb, cb, fb, ob = _compute_step_spectral_stats(stems_b[k], sr, n_steps)
            off_a = idx * 4
            off_b = 16 + idx * 4
            seq[:, off_a : off_a + 4] = np.stack([ra, ca, fa, oa], axis=1)
            seq[:, off_b : off_b + 4] = np.stack([rb, cb, fb, ob], axis=1)

        # Harmonic clash computed on melodic stems (other + vocals) for clean chord accuracy
        harm_a = stems_a["other"] + stems_a["vocals"]
        harm_b = stems_b["other"] + stems_b["vocals"]
        h_sim, s_clash, _ = _compute_chroma_and_clash(harm_a, harm_b, sr, n_steps)
        full_a = sum(stems_a[k] for k in STEM_KEYS)
        full_b = sum(stems_b[k] for k in STEM_KEYS)
        _, _, b_clash = _compute_chroma_and_clash(full_a, full_b, sr, n_steps)

        seq[:, 32] = h_sim
        seq[:, 33] = s_clash
        seq[:, 34:37] = b_clash
    else:
        # Informative structural fallback when stems are not yet separated
        e_a = np.asarray(track_a.bar_energies or [0.25], dtype=np.float64)
        b_a = np.asarray(track_a.bar_bass_energies or [0.20], dtype=np.float64)
        e_b = np.asarray(track_b.bar_energies or [0.25], dtype=np.float64)
        b_b = np.asarray(track_b.bar_bass_energies or [0.20], dtype=np.float64)

        tail_a = e_a[max(0, len(e_a) - overlap_bars) :]
        tail_ba = b_a[max(0, len(b_a) - overlap_bars) :]
        head_b = e_b[: min(len(e_b), overlap_bars)]
        head_bb = b_b[: min(len(b_b), overlap_bars)]

        xs = np.linspace(0.0, 1.0, n_steps)
        def _resamp(arr: np.ndarray) -> np.ndarray:
            ref = max(float(np.percentile(arr, 90)), 1e-6)
            return np.clip(np.interp(xs, np.linspace(0.0, 1.0, max(1, len(arr))), arr / ref), 0.0, 1.0).astype(np.float32)

        ea_s, ba_s = _resamp(tail_a), _resamp(tail_ba)
        eb_s, bb_s = _resamp(head_b), _resamp(head_bb)

        # Fill approximate per-stem slots with neutral timbre defaults (0.45..0.55)
        for idx, val_a, val_b in ((0, ba_s, bb_s), (1, ba_s, bb_s), (2, ea_s, eb_s), (3, ea_s * 0.4, eb_s * 0.4)):
            seq[:, idx * 4] = val_a
            seq[:, idx * 4 + 1 : idx * 4 + 4] = 0.5
            seq[:, 16 + idx * 4] = val_b
            seq[:, 16 + idx * 4 + 1 : 16 + idx * 4 + 4] = 0.5

        cam = float(camelot_compatibility(track_a.camelot, track_b.camelot))
        seq[:, 32] = cam
        seq[:, 33] = float(np.clip(1.0 - cam, 0.0, 1.0)) * 0.5
        seq[:, 34] = np.minimum(ba_s, bb_s)
        seq[:, 35] = np.minimum(ea_s, eb_s)
        seq[:, 36] = np.minimum(ea_s, eb_s) * 0.7

    # Temporal, phrase boundary, and global context (dims 37..47 = 11 dims)
    progress = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)
    bar_pos = np.linspace(0.0, float(max(1, overlap_bars)), n_steps, endpoint=False)
    is_4bar = ((np.floor(bar_pos) % 4) == 0).astype(np.float32)
    is_8bar = ((np.floor(bar_pos) % 8) == 0).astype(np.float32)

    bpm_a_n = float(np.clip((track_a.bpm - 70.0) / 120.0, 0.0, 1.0))
    bpm_b_n = float(np.clip((track_b.bpm - 70.0) / 120.0, 0.0, 1.0))
    bpm_diff_n = float(np.clip(abs(track_b.bpm - track_a.bpm) / max(track_a.bpm, 1e-6) * 5.0, 0.0, 1.0))
    cam_score = float(camelot_compatibility(track_a.camelot, track_b.camelot))
    rms_diff_n = float(np.clip(((track_a.body_rms_db - track_b.body_rms_db) + 12.0) / 24.0, 0.0, 1.0))
    ov_n = float(np.clip(overlap_bars / 32.0, 0.0, 1.0))

    ea_all = np.asarray(track_a.bar_energies or [0.2], dtype=np.float64)
    eb_all = np.asarray(track_b.bar_energies or [0.2], dtype=np.float64)
    a_tail_e = float(np.clip(np.mean(ea_all[-max(1, len(ea_all) // 5) :]) / max(float(np.percentile(ea_all, 85)), 1e-6), 0.0, 1.0))
    b_head_e = float(np.clip(np.mean(eb_all[: max(1, len(eb_all) // 5)]) / max(float(np.percentile(eb_all, 85)), 1e-6), 0.0, 1.0))

    seq[:, 37] = progress
    seq[:, 38] = is_4bar
    seq[:, 39] = is_8bar
    seq[:, 40] = bpm_a_n
    seq[:, 41] = bpm_b_n
    seq[:, 42] = bpm_diff_n
    seq[:, 43] = cam_score
    seq[:, 44] = rms_diff_n
    seq[:, 45] = ov_n
    seq[:, 46] = a_tail_e
    seq[:, 47] = b_head_e

    return np.nan_to_num(seq, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def extract_full_mel_pair(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    sr: int = 44100,
    n_mels: int = 64,
    n_frames: int = 128,
) -> np.ndarray:
    """Extract (8, n_mels, n_frames) normalized log-Mel spectrograms for cloud/full GPU training."""
    out = np.zeros((8, n_mels, n_frames), dtype=np.float32)
    ordered = [stems_a[k] for k in STEM_KEYS] + [stems_b[k] for k in STEM_KEYS]
    for i, arr in enumerate(ordered):
        mono = _to_mono(arr)
        hop = max(256, mono.shape[0] // max(1, n_frames))
        mel = librosa.feature.melspectrogram(y=mono, sr=sr, n_fft=2048, hop_length=hop, n_mels=n_mels)
        log_mel = librosa.power_to_db(np.maximum(mel, 1e-10), ref=1.0)
        norm = np.clip((log_mel + 80.0) / 80.0, 0.0, 1.0)
        # Resize time axis smoothly to exact n_frames
        if norm.shape[1] != n_frames:
            src_x = np.linspace(0.0, 1.0, norm.shape[1])
            dst_x = np.linspace(0.0, 1.0, n_frames)
            resized = np.stack([np.interp(dst_x, src_x, norm[m]) for m in range(n_mels)], axis=0)
            out[i] = resized.astype(np.float32)
        else:
            out[i] = norm.astype(np.float32)
    return out
