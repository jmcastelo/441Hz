"""Audio decoding.

ffmpeg handles every common format and resamples quickly, so it is the primary decoder.
libsndfile (via soundfile) is the fallback when ffmpeg is unavailable.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np


class DecodeError(RuntimeError):
    pass


def load_audio(path: str | Path, sample_rate: int) -> np.ndarray:
    """Decode a file to a mono float32 signal at `sample_rate`."""
    path = Path(path)
    if shutil.which("ffmpeg"):
        return _load_ffmpeg(path, sample_rate)
    return _load_soundfile(path, sample_rate)


def _load_ffmpeg(path: Path, sample_rate: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(path),
        "-map", "0:a:0",          # first audio stream only (ignore cover art)
        "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode(errors="replace").strip().splitlines()
        raise DecodeError(msg[-1] if msg else f"ffmpeg failed on {path}")
    signal = np.frombuffer(proc.stdout, dtype=np.float32)
    if signal.size == 0:
        raise DecodeError(f"no audio decoded from {path}")
    return signal.copy()


def _load_soundfile(path: Path, sample_rate: int) -> np.ndarray:
    import librosa
    import soundfile as sf

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:  # libsndfile raises various types
        raise DecodeError(str(exc)) from exc
    signal = data.mean(axis=1)
    if sr != sample_rate:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=sample_rate)
    return signal.astype(np.float32)
