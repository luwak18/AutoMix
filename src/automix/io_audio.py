"""Audio loading and saving utilities with pedalboard + ffmpeg fallback."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard.io import AudioFile

TARGET_SR = 44100
SUPPORTED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".aiff",
    ".aif",
    ".m4a",
    ".aac",
    ".opus",
    ".wma",
}


def _ensure_stereo_float32(audio: np.ndarray) -> np.ndarray:
    """Convert audio array of shape (C, N) or (N,) to (2, N) float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2, :]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _load_with_ffmpeg(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    """Decode arbitrary audio formats to stereo float32 PCM via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(f"Cannot decode {path.name}: pedalboard failed and ffmpeg is not in PATH.")

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(target_sr),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode '{path}': {err}")

    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size == 0:
        raise RuntimeError(f"ffmpeg produced empty audio for '{path}'.")
    stereo = raw.reshape(-1, 2).T
    return np.ascontiguousarray(stereo, dtype=np.float32), target_sr


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Load an audio file as stereo (2, N) float32 at target_sr."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    audio: np.ndarray | None = None
    sr: int = target_sr

    # Primary loader: pedalboard native C++ decoder (fast for wav/mp3/flac/ogg/aiff)
    if p.suffix.lower() not in {".m4a", ".aac", ".opus", ".wma"}:
        try:
            with AudioFile(str(p), "r") as f:
                if f.samplerate != target_sr:
                    rf = f.resampled_to(target_sr)
                    audio = rf.read(rf.frames)
                    sr = target_sr
                else:
                    audio = f.read(f.frames)
                    sr = int(f.samplerate)
        except Exception:
            audio = None

    if audio is None:
        audio, sr = _load_with_ffmpeg(p, target_sr)

    stereo = _ensure_stereo_float32(audio)
    # Guard against NaN/Inf and extreme peaks without altering normal levels
    stereo = np.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak > 1.0:
        stereo = stereo / peak
    return stereo, sr


def save_audio(path: str | Path, audio: np.ndarray, sr: int = TARGET_SR) -> Path:
    """Save stereo (2, N) float32 audio to WAV, FLAC, or MP3."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    stereo = _ensure_stereo_float32(audio)
    stereo = np.clip(np.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    ext = p.suffix.lower()

    if ext in {".wav", ".flac", ".ogg"}:
        subtype = "PCM_24" if ext in {".wav", ".flac"} else None
        if subtype:
            sf.write(str(p), stereo.T, sr, subtype=subtype)
        else:
            sf.write(str(p), stereo.T, sr)
    elif ext == ".mp3":
        try:
            with AudioFile(str(p), "w", samplerate=sr, num_channels=2) as f:
                f.write(stereo)
        except Exception:
            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffmpeg_bin:
                raise
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(sr),
                "-ac",
                "2",
                "-i",
                "pipe:0",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(p),
            ]
            proc = subprocess.run(
                cmd,
                input=stereo.T.tobytes(),
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed to write mp3 '{p}': {err}")
    else:
        raise ValueError(f"Unsupported output format '{ext}'. Use .wav, .flac, .ogg, or .mp3.")

    return p


def discover_audio_files(paths: list[str | Path]) -> list[Path]:
    """Expand file/directory arguments into a sorted list of supported audio files."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append(child)
        elif p.is_file():
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(p)
        else:
            raise FileNotFoundError(f"Path not found: {p}")
    return found
