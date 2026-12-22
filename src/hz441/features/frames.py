"""Frame-level analysis of one song (about 43 values a second), for timelines and meters.

The stored features are per beat. For a closer look at one song, its audio is analysed again per
frame with exactly the same feature code (`extract.frame_groups`), so every measure, and through a
space's fitted model every component, is also available per frame in the same units. The
within-beat variation measures (`*_var`) become a rolling standard deviation over about one beat, and
the groove is read over the beat-long stretch from each frame, and the modulation spectrum over the
window centred on each frame (as on each beat).
Takes a second or more per song; nothing is stored. An excerpt (`analyse_file(..., span=)`, a walk's
piece) takes a fraction of that: with the song-wide values stored with its beat features
(`TrackFeatures.frame_song`) its frames come out as the whole song's would, away from its edges, which
lie a margin outside the span.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..config import FeatureConfig
from .extract import _STD_SCALES, frame_groups, groove_frames, modulation_at, modulation_envelopes
from .pitch import song_stats

FINE_MELS = 128     # bands of the detailed spectrogram (display only)
MARGIN = 2.0        # s of audio analysed on each side of an excerpt's span (the VQT's longest filters,
                    # the beat-long rolling windows and the STFT padding then do not reach the span)


@dataclass
class FrameFeatures:
    """Same groups as TrackFeatures (name -> (n, d)), one row per frame."""
    frame_rate: float
    groups: dict[str, np.ndarray] = field(default_factory=dict)
    duration: float = 0.0        # of the audio analysed
    start: float = 0.0           # song time of the first frame (an excerpt's; 0 for a whole song)
    song: dict = field(default_factory=dict)   # the song-wide values the measures use (`pitch.song_stats`)
    span: tuple[float, float] | None = None   # an excerpt's span (song seconds); None: the whole song
    beat_seconds: float = 0.5    # the song's typical segment: the `*_std` windows, harmonic change's step

    def covers(self, t: float) -> bool:
        """Song time `t` reads as in the whole song's analysis (an excerpt: its span, and up to half
        its margin beyond, where a crossfade may still read it)."""
        return self.span is None or self.span[0] - MARGIN / 2 <= t <= self.span[1] + MARGIN / 2

    @property
    def n_frames(self) -> int:
        return len(self.groups["rms"])

    @property
    def times(self) -> np.ndarray:
        return (self.start + np.arange(self.n_frames) / self.frame_rate).astype(np.float32)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.groups[name]


def _rolling_std(x: np.ndarray, size: int) -> np.ndarray:
    """Standard deviation over a centred window of `size` frames, per column. x: (n, d)."""
    x = x.astype(np.float64)
    mean = uniform_filter1d(x, size, axis=0, mode="nearest")
    mean_sq = uniform_filter1d(x ** 2, size, axis=0, mode="nearest")
    return np.sqrt(np.maximum(mean_sq - mean ** 2, 0.0)).astype(np.float32)


def frame_features(signal: np.ndarray, cfg: FeatureConfig, beat_seconds: float = 0.5,
                   fine_mels: int = FINE_MELS, song: dict | None = None, start: float | None = None
                   ) -> FrameFeatures:
    """Per-frame feature groups of a decoded signal. `beat_seconds`: window of the `*_std` groups
    (the song's typical segment length, so values match the per-beat ones in scale). For an excerpt:
    `start`, its song time, and `song`, the whole song's values (estimated on the excerpt if empty)."""
    frame_rate = cfg.sample_rate / cfg.hop_length
    song = dict(song or {})
    frames, _, tuning = frame_groups(signal, cfg, fine_mels=fine_mels, tuning=song.get("tuning"))
    if "notes_level" not in song:
        song = song_stats(frames["notes"].T, frames["pitch"].T, tuning)
    groups = {name: v.T.astype(np.float32) for name, v in frames.items()}
    size = max(2, int(round(beat_seconds * frame_rate)))
    for name, scale in _STD_SCALES.items():
        groups[f"{name}_std"] = _rolling_std(scale(frames[name]).T, size)
    groups["groove"] = groove_frames(frames["p_onset"][0], size, frame_rate)     # read over the beat from each frame
    env, rate = modulation_envelopes(signal, cfg.sample_rate)
    n = frames["rms"].shape[1]
    groups["modulation"] = modulation_at(env, rate, np.arange(n) / frame_rate)
    return FrameFeatures(frame_rate=frame_rate, groups=groups, duration=len(signal) / cfg.sample_rate,
                         start=start or 0.0, song=song, beat_seconds=float(beat_seconds))


def analyse_file(path: str, cfg: FeatureConfig, beat_seconds: float = 0.5,
                 span: tuple[float, float] | None = None, song: dict | None = None) -> FrameFeatures:
    """The whole song, or with `span` (song seconds) only that part (plus `MARGIN` on each side);
    `song`: its stored `frame_song`, so the excerpt reads as the whole song would."""
    from ..audio import load_audio

    if span is None:
        return frame_features(load_audio(path, cfg.sample_rate), cfg, beat_seconds)
    hop_seconds = cfg.hop_length / cfg.sample_rate
    start = np.floor(max(0.0, span[0] - MARGIN) / hop_seconds) * hop_seconds   # on the song's frame grid
    length = span[1] + MARGIN - start
    signal = load_audio(path, cfg.sample_rate, offset=start, duration=length)
    ff = frame_features(signal, cfg, beat_seconds, song=song, start=float(start))
    ff.span = (float(span[0]), float(span[1]))
    return ff
