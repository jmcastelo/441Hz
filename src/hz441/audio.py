"""Audio decoding.

ffmpeg handles every common format and resamples quickly, so it is the primary decoder.
libsndfile (via soundfile) is the fallback when ffmpeg is unavailable.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

LEAD_IN = 0.25          # s


class DecodeError(RuntimeError):
    pass


def load_audio(path: str | Path, sample_rate: int, offset: float = 0.0,
               duration: float | None = None, stereo: bool = False) -> np.ndarray:
    """Decode a file to a mono float32 signal at `sample_rate`; with `offset` and `duration` (seconds),
    only that part (seeking, so a few seconds of a long song decode quickly). With `stereo`, two channels,
    (2, samples); a mono file gives two alike."""
    path = Path(path)
    if shutil.which("ffmpeg"):
        return _load_ffmpeg(path, sample_rate, offset, duration, stereo)
    return _load_soundfile(path, sample_rate, offset, duration, stereo)


def ffmpeg_input(path: str | Path, offset: float = 0.0, duration: float | None = None) -> list[str]:
    """ffmpeg's arguments to read `path`, or `duration` seconds of it from `offset`. After a seek into an Ogg file the
    first packet may not decode, and the sound would start up to 23 ms late: so it seeks `LEAD_IN` too early, and leaves
    that much out by its time stamps."""
    lead = min(LEAD_IN, offset)
    args = ["-ss", f"{offset - lead:.6f}"] if offset > lead else []
    args += ["-i", str(path)]
    args += ["-ss", f"{lead:.6f}"] if lead > 0 else []
    return args + (["-t", f"{duration:.6f}"] if duration else [])


def _load_ffmpeg(path: Path, sample_rate: int, offset: float = 0.0, duration: float | None = None,
                 stereo: bool = False) -> np.ndarray:
    if stereo and _channels(path) == 1:     # ffmpeg would make two channels of one 3 dB quieter
        return np.stack([_load_ffmpeg(path, sample_rate, offset, duration)] * 2)
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        *ffmpeg_input(path, offset, duration),
        "-map", "0:a:0",          # first audio stream only (ignore cover art)
        "-ac", "2" if stereo else "1", "-ar", str(sample_rate),
        "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode(errors="replace").strip().splitlines()
        raise DecodeError(msg[-1] if msg else f"ffmpeg failed on {path}")
    signal = np.frombuffer(proc.stdout, dtype=np.float32)
    if signal.size == 0:
        raise DecodeError(f"no audio decoded from {path}")
    return signal.reshape(-1, 2).T.copy() if stereo else signal.copy()


def _channels(path: Path) -> int | None:
    """Of the first audio stream; None if ffprobe cannot tell."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
           "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
    try:
        return int(subprocess.run(cmd, capture_output=True, text=True).stdout.split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _load_soundfile(path: Path, sample_rate: int, offset: float = 0.0, duration: float | None = None,
                    stereo: bool = False) -> np.ndarray:
    import librosa
    import soundfile as sf

    try:
        rate = sf.info(str(path)).samplerate
        start = int(round(offset * rate))
        stop = start + int(round(duration * rate)) if duration else None
        data, sr = sf.read(str(path), dtype="float32", always_2d=True, start=start, stop=stop)
    except Exception as exc:  # libsndfile raises various types
        raise DecodeError(str(exc)) from exc
    if stereo:
        signal = data[:, [0, min(1, data.shape[1] - 1)]].T
    else:
        signal = data.mean(axis=1)
    if sr != sample_rate:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=sample_rate)
    return np.ascontiguousarray(signal, dtype=np.float32)
