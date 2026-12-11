"""Per-track feature extraction.

A track is cut into segments (one per beat by default) and each segment is described by
several feature groups, stored separately so analyses can pick which notion of
"sounding similar" to use:

    mel       log-mel spectrum (dB)             overall spectral content / timbre + pitch range
    pitch     energy per semitone, C1–B7 (84)   pitch over octaves, overtones included (dB)
    notes     note estimates, C1–B7 (84)        the notes that would explain what sounds
    chroma    notes per pitch class (12)        harmony, key, chords
    mfcc      mel-frequency cepstral coeffs     timbre, instrumentation
    rms       loudness                          dynamics
    centroid  spectral centroid (Hz)            brightness
    flatness  spectral flatness                 noisiness vs tonality
    onset     onset strength                    rhythmic activity

For the four scalar measures, the within-segment standard deviation is stored too
(`*_std`, computed on the same scale the measures are used on: dB, log2 Hz, log10, raw).
It separates e.g. a held chord (steady) from an arpeggio or a drum fill (fluctuating).

`pitch`, `notes` and `chroma` come from a variable-Q transform (see `pitch.py`); chroma is the
notes folded into one octave, so its bass is clean and overtones do not count as pitch classes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np

from ..config import FeatureConfig
from .pitch import estimate_tuning, pitch_groups, song_stats

FEATURE_GROUPS = ("mel", "pitch", "notes", "chroma", "mfcc", "rms", "centroid", "flatness", "onset",
                  "rms_std", "centroid_std", "flatness_std", "onset_std")


@dataclass
class TrackFeatures:
    times: np.ndarray            # (n,) segment start times in seconds
    durations: np.ndarray        # (n,) segment durations in seconds
    groups: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (n, d) float32
    duration: float = 0.0        # track duration in seconds
    tempo: float = 0.0           # estimated tempo in BPM (0 if none)
    segmentation: str = "fixed"  # grid actually used
    # The song-wide values its per-frame analysis depends on (`pitch.song_stats`), so an excerpt
    # can be analysed frame by frame exactly as the whole song would be.
    frame_song: dict = field(default_factory=dict)

    @property
    def n_segments(self) -> int:
        return len(self.times)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.groups[name]


def segment_boundaries(n_frames: int, frame_rate: float, cfg: FeatureConfig,
                       beat_frames: np.ndarray | None) -> tuple[np.ndarray, str]:
    """Frame indices where segments start, plus the grid name actually used."""
    duration = n_frames / frame_rate
    use_beats = (
        cfg.segmentation == "beats"
        and beat_frames is not None
        # Fewer than one beat every 3 s means no usable pulse (ambient, speech, noise).
        and len(beat_frames) >= max(4, duration / 3.0)
    )
    if use_beats:
        starts = np.unique(np.concatenate([[0], beat_frames.astype(int)]))
        starts = starts[starts < n_frames]
        # Merge segments that are too short into the following one.
        min_len = max(1, int(round(cfg.min_segment_seconds * frame_rate)))
        kept = [starts[0]]
        for s in starts[1:]:
            if s - kept[-1] >= min_len:
                kept.append(s)
        return np.asarray(kept, dtype=int), "beats"
    step = max(1, int(round(cfg.segment_seconds * frame_rate)))
    return np.arange(0, n_frames, step, dtype=int), "fixed"


def _segment_mean(frames: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Average frame-level features (d, n_frames) over segments -> (n_segments, d)."""
    n_frames = frames.shape[1]
    lengths = np.diff(np.append(starts, n_frames))
    sums = np.add.reduceat(frames, starts, axis=1)
    return (sums / lengths).T.astype(np.float32)


def _segment_std(frames: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Standard deviation of frame-level features (d, n_frames) within segments -> (n_segments, d)."""
    frames = frames.astype(np.float64)
    n_frames = frames.shape[1]
    lengths = np.diff(np.append(starts, n_frames))
    mean = np.add.reduceat(frames, starts, axis=1) / lengths
    mean_sq = np.add.reduceat(frames ** 2, starts, axis=1) / lengths
    return np.sqrt(np.maximum(mean_sq - mean ** 2, 0.0)).T.astype(np.float32)


# Scales on which within-segment variation is measured (match embedding.measures).
_STD_SCALES = {
    "rms": lambda v: 20 * np.log10(np.maximum(v, 1e-5)),
    "centroid": lambda v: np.log2(np.maximum(v, 20.0)),
    "flatness": lambda v: np.log10(np.maximum(v, 1e-6)),
    "onset": lambda v: v,
}


def frame_groups(signal: np.ndarray, cfg: FeatureConfig, fine_mels: int = 0, tuning: float | None = None
                 ) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    """Frame-level feature groups {name: (d, n_frames)}, the onset envelope and the tuning used
    (`tuning`: the song's, for an excerpt; estimated otherwise).

    With `fine_mels`, also "mel_fine": a log-mel spectrum with that many bands, for display.
    """
    sr, hop = cfg.sample_rate, cfg.hop_length
    stft = librosa.stft(signal, n_fft=cfg.n_fft, hop_length=hop)
    magnitude = np.abs(stft)
    power = magnitude ** 2
    del stft

    mel_power = librosa.feature.melspectrogram(S=power, sr=sr, n_mels=cfg.n_mels,
                                               fmin=cfg.fmin, fmax=cfg.fmax)
    # Absolute reference (not per-track max) so levels are comparable across songs.
    log_mel = librosa.power_to_db(mel_power, ref=1.0, amin=1e-10, top_db=None)
    log_mel = np.maximum(log_mel, -100.0)

    frames = {
        "mel": log_mel,
        "mfcc": librosa.feature.mfcc(S=log_mel, n_mfcc=cfg.n_mfcc),
        "rms": librosa.feature.rms(S=magnitude, frame_length=cfg.n_fft),
        "centroid": librosa.feature.spectral_centroid(S=magnitude, sr=sr),
        "flatness": librosa.feature.spectral_flatness(S=magnitude),
    }
    if tuning is None:
        tuning = estimate_tuning(signal, sr, power)
    frames.update(pitch_groups(signal, sr, hop, tuning=tuning))
    onset_env = librosa.onset.onset_strength(S=log_mel, sr=sr)
    frames["onset"] = onset_env[np.newaxis, :]

    if fine_mels:
        fine = librosa.feature.melspectrogram(S=power, sr=sr, n_mels=fine_mels, fmin=cfg.fmin, fmax=cfg.fmax)
        frames["mel_fine"] = np.maximum(librosa.power_to_db(fine, ref=1.0, amin=1e-10, top_db=None), -100.0)

    n_frames = log_mel.shape[1]
    for name, value in frames.items():  # guard against off-by-one frame counts
        if value.shape[1] < n_frames:
            value = np.pad(value, ((0, 0), (0, n_frames - value.shape[1])), mode="edge")
        frames[name] = value[:, :n_frames]
    return frames, onset_env[:n_frames], tuning


def extract_features(signal: np.ndarray, cfg: FeatureConfig) -> TrackFeatures:
    sr, hop = cfg.sample_rate, cfg.hop_length
    frame_rate = sr / hop
    duration = len(signal) / sr
    frames, onset_env, tuning = frame_groups(signal, cfg)
    n_frames = frames["mel"].shape[1]

    tempo, beat_frames = 0.0, None
    if cfg.segmentation == "beats":
        tempo_arr, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr,
                                                         hop_length=hop, units="frames")
        tempo = float(np.atleast_1d(tempo_arr)[0])

    starts, grid = segment_boundaries(n_frames, frame_rate, cfg, beat_frames)
    groups = {name: _segment_mean(value, starts) for name, value in frames.items()}
    for name, scale in _STD_SCALES.items():
        groups[f"{name}_std"] = _segment_std(scale(frames[name]), starts)

    times = starts / frame_rate
    durations = np.diff(np.append(starts, n_frames)) / frame_rate
    return TrackFeatures(
        times=times.astype(np.float32),
        durations=durations.astype(np.float32),
        groups=groups,
        duration=duration,
        tempo=tempo if grid == "beats" else 0.0,
        segmentation=grid,
        frame_song=song_stats(frames["notes"].T, frames["pitch"].T, tuning),
    )
