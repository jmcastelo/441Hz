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
LAST_PAGE = 256 * 1024  # frames: the most that a page of an Ogg Vorbis file holds, and a little more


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
    read = ["ffmpeg", "-nostdin", "-v", "error", *ffmpeg_input(path, offset, duration),
            "-map", "0:a:0",      # first audio stream only (ignore cover art)
            "-ar", str(sample_rate)]
    if stereo:                  # as many channels as there are, told by the header: ffmpeg would make two of one 3 dB quieter
        out = _run([*read, "-c:a", "pcm_f32be", "-f", "au", "-"], path)
        header = np.frombuffer(out[:24], dtype=">u4")       # ".snd", where the sound begins, its size, coding, rate, channels
        if len(header) == 6 and header[5] <= 2:
            signal = np.frombuffer(out, dtype=">f4", offset=int(header[1])).astype(np.float32).reshape(-1, header[5]).T
            _some(signal, path)
            return np.repeat(signal, 2, axis=0) if len(signal) == 1 else np.ascontiguousarray(signal)
    signal = np.frombuffer(_run([*read, "-ac", "2" if stereo else "1", "-f", "f32le", "-"], path), dtype=np.float32)
    return _some(signal, path).reshape(-1, 2).T.copy() if stereo else _some(signal, path).copy()


def _run(command: list[str], path: Path) -> bytes:
    proc = subprocess.run(command, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode(errors="replace").strip().splitlines()
        raise DecodeError(msg[-1] if msg else f"ffmpeg failed on {path}")
    return proc.stdout


def _some(signal: np.ndarray, path: Path) -> np.ndarray:
    if signal.size == 0:
        raise DecodeError(f"no audio decoded from {path}")
    return signal


def go_to(file, frame: int) -> None:
    """Have an open `soundfile.SoundFile` read from `frame` on. In an Ogg file libsndfile counts a page's frames back from its end,
    which in the last page is not where the sound would end but where it was cut: up to 1024 frames off. So it goes to the page
    before, and reads on from there."""
    frame = min(frame, len(file))
    start = min(frame, max(0, len(file) - LAST_PAGE)) if file.format == "OGG" else frame
    if start != file.tell():
        file.seek(start)
    if frame > start:
        file.read(frame - start, dtype="float32")


def _load_soundfile(path: Path, sample_rate: int, offset: float = 0.0, duration: float | None = None,
                    stereo: bool = False) -> np.ndarray:
    import librosa
    import soundfile as sf

    try:
        with sf.SoundFile(str(path)) as file:
            sr = file.samplerate
            go_to(file, int(round(offset * sr)))
            data = file.read(int(round(duration * sr)) if duration else -1, dtype="float32", always_2d=True)
    except Exception as exc:  # libsndfile raises various types
        raise DecodeError(str(exc)) from exc
    if stereo:
        signal = data[:, [0, min(1, data.shape[1] - 1)]].T
    else:
        signal = data.mean(axis=1)
    if sr != sample_rate:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=sample_rate)
    return np.ascontiguousarray(signal, dtype=np.float32)
