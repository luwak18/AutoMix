"""Canonical 9-point DJ transition curve definitions, presets, and expansion helpers."""

from __future__ import annotations

import numpy as np

from .dsp import make_piecewise_curve

CURVE_KEYS: tuple[str, ...] = (
    "a_drums",
    "a_bass",
    "a_other",
    "a_vocals",
    "b_drums",
    "b_bass",
    "b_other",
    "b_vocals",
    "a_hpf",
    "a_echo",
)
N_CURVE_POINTS = 9
CURVE_VECTOR_DIM = len(CURVE_KEYS) * N_CURVE_POINTS  # 90

# Normalized time positions: 0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0
CURVE_POSITIONS: tuple[float, ...] = tuple(i / (N_CURVE_POINTS - 1) for i in range(N_CURVE_POINTS))

_PRESETS: dict[str, dict[str, list[float]]] = {
    "stem_progressive": {
        "a_drums":  [1.00, 1.00, 1.00, 0.96, 0.70, 0.52, 0.38, 0.08, 0.00],
        "a_bass":   [1.00, 1.00, 1.00, 1.00, 0.45, 0.00, 0.00, 0.00, 0.00],
        "a_other":  [1.00, 0.92, 0.82, 0.70, 0.58, 0.45, 0.34, 0.14, 0.00],
        "a_vocals": [1.00, 0.95, 0.88, 0.82, 0.74, 0.56, 0.38, 0.16, 0.00],
        "b_drums":  [0.00, 0.00, 0.15, 0.42, 0.72, 0.95, 1.00, 1.00, 1.00],
        "b_bass":   [0.00, 0.00, 0.00, 0.00, 0.55, 1.00, 1.00, 1.00, 1.00],
        "b_other":  [0.00, 0.28, 0.50, 0.68, 0.82, 0.92, 0.98, 1.00, 1.00],
        "b_vocals": [0.00, 0.00, 0.18, 0.38, 0.58, 0.78, 0.92, 1.00, 1.00],
        "a_hpf":    [0.00, 0.00, 0.05, 0.12, 0.28, 0.48, 0.68, 0.85, 1.00],
        "a_echo":   [0.00, 0.00, 0.00, 0.00, 0.00, 0.15, 0.45, 0.78, 0.92],
    },
    "stem_drums_first": {
        "a_drums":  [1.00, 1.00, 1.00, 0.95, 0.60, 0.35, 0.05, 0.00, 0.00],
        "a_bass":   [1.00, 1.00, 1.00, 1.00, 0.45, 0.00, 0.00, 0.00, 0.00],
        "a_other":  [1.00, 0.95, 0.90, 0.82, 0.68, 0.48, 0.28, 0.12, 0.00],
        "a_vocals": [1.00, 0.96, 0.90, 0.84, 0.72, 0.52, 0.28, 0.10, 0.00],
        "b_drums":  [0.00, 0.24, 0.48, 0.68, 0.85, 1.00, 1.00, 1.00, 1.00],
        "b_bass":   [0.00, 0.00, 0.00, 0.00, 0.55, 1.00, 1.00, 1.00, 1.00],
        "b_other":  [0.00, 0.04, 0.10, 0.18, 0.32, 0.58, 0.85, 1.00, 1.00],
        "b_vocals": [0.00, 0.00, 0.05, 0.12, 0.26, 0.54, 0.84, 1.00, 1.00],
        "a_hpf":    [0.00, 0.00, 0.08, 0.18, 0.35, 0.55, 0.75, 0.92, 1.00],
        "a_echo":   [0.00, 0.00, 0.00, 0.00, 0.00, 0.08, 0.25, 0.48, 0.60],
    },
    "stem_vocal_bridge": {
        "a_drums":  [1.00, 1.00, 0.95, 0.30, 0.12, 0.00, 0.00, 0.00, 0.00],
        "a_bass":   [1.00, 1.00, 0.95, 0.18, 0.00, 0.00, 0.00, 0.00, 0.00],
        "a_other":  [1.00, 0.96, 0.90, 0.84, 0.74, 0.64, 0.52, 0.24, 0.00],
        "a_vocals": [1.00, 1.00, 0.95, 0.88, 0.80, 0.72, 0.60, 0.28, 0.00],
        "b_drums":  [0.00, 0.25, 0.55, 0.88, 1.00, 1.00, 1.00, 1.00, 1.00],
        "b_bass":   [0.00, 0.00, 0.15, 0.82, 1.00, 1.00, 1.00, 1.00, 1.00],
        "b_other":  [0.00, 0.00, 0.00, 0.05, 0.10, 0.25, 0.58, 0.90, 1.00],
        "b_vocals": [0.00, 0.00, 0.00, 0.00, 0.00, 0.15, 0.50, 0.88, 1.00],
        "a_hpf":    [0.00, 0.00, 0.05, 0.15, 0.22, 0.35, 0.55, 0.78, 0.95],
        "a_echo":   [0.00, 0.00, 0.00, 0.05, 0.12, 0.25, 0.55, 0.88, 1.00],
    },
}


def get_preset_curves(style: str = "stem_progressive") -> dict[str, list[float]]:
    """Return a copy of the canonical 9-point curve preset for a given stem style."""
    src = _PRESETS.get(style, _PRESETS["stem_progressive"])
    return {k: [round(float(v), 4) for v in src[k]] for k in CURVE_KEYS}


def get_all_presets() -> dict[str, dict[str, list[float]]]:
    """Return all built-in curve presets."""
    return {name: get_preset_curves(name) for name in _PRESETS}


def normalize_curves(
    raw: dict[str, list[float]] | None,
    fallback_style: str = "stem_progressive",
) -> dict[str, list[float]]:
    """Validate, resample to N_CURVE_POINTS, and clamp all curve values to [0.0, 1.0]."""
    base = get_preset_curves(fallback_style)
    if not raw:
        return base

    target_x = np.linspace(0.0, 1.0, N_CURVE_POINTS, dtype=np.float64)
    out: dict[str, list[float]] = {}
    for key in CURVE_KEYS:
        vals = raw.get(key)
        if not vals or not isinstance(vals, (list, tuple)):
            out[key] = base[key]
            continue
        arr = np.asarray([float(v) for v in vals], dtype=np.float64)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if arr.size == 1:
            resampled = np.full(N_CURVE_POINTS, float(arr[0]), dtype=np.float64)
        elif arr.size == N_CURVE_POINTS:
            resampled = arr
        else:
            src_x = np.linspace(0.0, 1.0, arr.size, dtype=np.float64)
            resampled = np.interp(target_x, src_x, arr)
        resampled = np.clip(resampled, 0.0, 1.0)
        out[key] = [round(float(v), 4) for v in resampled]
    return out


def curves_to_vector(curves: dict[str, list[float]]) -> np.ndarray:
    """Flatten normalized curves dict into float32 vector of shape (90,)."""
    norm = normalize_curves(curves)
    flat: list[float] = []
    for k in CURVE_KEYS:
        flat.extend(norm[k])
    return np.asarray(flat, dtype=np.float32)


def vector_to_curves(vec: np.ndarray) -> dict[str, list[float]]:
    """Unflatten a (90,) array back into a normalized curves dict."""
    arr = np.clip(np.asarray(vec, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if arr.size < CURVE_VECTOR_DIM:
        padded = np.zeros(CURVE_VECTOR_DIM, dtype=np.float64)
        padded[: arr.size] = arr
        arr = padded
    out: dict[str, list[float]] = {}
    for idx, k in enumerate(CURVE_KEYS):
        seg = arr[idx * N_CURVE_POINTS : (idx + 1) * N_CURVE_POINTS]
        out[k] = [round(float(v), 4) for v in seg]
    return out


def expand_curve(points: list[float], n_samples: int) -> np.ndarray:
    """Expand a control-point list to a smooth raised-cosine envelope across n_samples."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    pts_arr = np.clip(np.asarray(points, dtype=np.float64), 0.0, 1.0)
    if pts_arr.size == 0:
        return np.ones(n_samples, dtype=np.float32)
    if pts_arr.size == 1:
        return np.full(n_samples, float(pts_arr[0]), dtype=np.float32)
    keyframes = [(i / (pts_arr.size - 1), float(v)) for i, v in enumerate(pts_arr)]
    return make_piecewise_curve(n_samples, keyframes)
