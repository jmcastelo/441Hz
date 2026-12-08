"""Per-track feature extraction.

A track is cut into segments (one per beat by default) and each segment is described by
several feature groups, stored separately so analyses can pick which notion of
"sounding similar" to use:

    mel       log-mel spectrum (dB)             overall spectral content / timbre + pitch range
    chroma    energy per pitch class (12)       harmony, key, chords
    mfcc      mel-frequency cepstral coeffs     timbre, instrumentation
    rms       loudness                          dynamics
    centroid  spectral centroid (Hz)            brightness
    flatness  spectral flatness                 noisiness vs tonality
    onset     onset strength                    rhythmic activity
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np

from ..config import FeatureConfig

FEATURE_GROUPS = ("mel", "chroma", "mfcc", "rms", "centroid", "flatness", "onset")


@dataclass
class TrackFeatures:
    times: np.ndarray            # (n,) segment start times in seconds
    durations: np.ndarray        # (n,) segment durations in seconds
    groups: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (n, d) float32
    duration: float = 0.0        # track duration in seconds
    tempo: float = 0.0           # estimated tempo in BPM (0 if none)
    segmentation: str = "fixed"  # grid actually used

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


def extract_features(signal: np.ndarray, cfg: FeatureConfig) -> TrackFeatures:
    sr, hop = cfg.sample_rate, cfg.hop_length
    frame_rate = sr / hop
    duration = len(signal) / sr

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
        "chroma": librosa.feature.chroma_stft(S=power, sr=sr),
        "mfcc": librosa.feature.mfcc(S=log_mel, n_mfcc=cfg.n_mfcc),
        "rms": librosa.feature.rms(S=magnitude, frame_length=cfg.n_fft),
        "centroid": librosa.feature.spectral_centroid(S=magnitude, sr=sr),
        "flatness": librosa.feature.spectral_flatness(S=magnitude),
    }
    onset_env = librosa.onset.onset_strength(S=log_mel, sr=sr)
    frames["onset"] = onset_env[np.newaxis, :]

    n_frames = log_mel.shape[1]
    for name, value in frames.items():  # guard against off-by-one frame counts
        frames[name] = value[:, :n_frames]

    tempo, beat_frames = 0.0, None
    if cfg.segmentation == "beats":
        tempo_arr, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr,
                                                         hop_length=hop, units="frames")
        tempo = float(np.atleast_1d(tempo_arr)[0])

    starts, grid = segment_boundaries(n_frames, frame_rate, cfg, beat_frames)
    groups = {name: _segment_mean(value, starts) for name, value in frames.items()}

    times = starts / frame_rate
    durations = np.diff(np.append(starts, n_frames)) / frame_rate
    return TrackFeatures(
        times=times.astype(np.float32),
        durations=durations.astype(np.float32),
        groups=groups,
        duration=duration,
        tempo=tempo if grid == "beats" else 0.0,
        segmentation=grid,
    )
