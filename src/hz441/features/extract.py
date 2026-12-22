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
    groove    percussive onsets at 8 places     the rhythm inside the beat (over their mean)
              across the beat (8)
    p_rms     percussive loudness               how loud the drums and other hits are
    p_share   percussive share of the energy    drums against sustained sound
    p_onset   percussive onset strength         rhythmic activity of the hits
    p_mfcc    percussive MFCC (13)              the timbre of the hits (kit, claps, shakers…)
    modulation  modulation spectrum (6 × 5)     how each band's loudness flickers within about
                                                a second: tremolo, syllables, shimmer, roughness

For the four scalar measures, the within-segment standard deviation is stored too
(`*_std`, computed on the same scale the measures are used on: dB, log2 Hz, log10, raw).
It separates e.g. a held chord (steady) from an arpeggio or a drum fill (fluctuating).

The percussive groups come from a harmonic–percussive separation (median filtering, librosa's
`hpss`) of a mel spectrogram with three times the bands of `mel` (`PERC_SPLIT`), so it costs about
as much again as the rest of the analysis (the full STFT took seven times as long and agreed with it
at 0.93–0.99 per value). The percussive part is folded into `mel`'s bands for its onsets and MFCC.

`modulation` is, per segment, a modulation spectrum (`modulation_at`): six bands of the signal
(`MOD_BANDS`), each band's amplitude envelope about 170 times a second, and over a 1.5 s window
centred on the segment the envelope's depth (divided by its mean, less 1) analysed into five octave
bands of rate from 1.5 to 48 Hz (`MOD_RATES`): the log10 power, band by band (30 values, rates
fastest last). It is independent of loudness; silent windows, and bands far below the window's
loudest (`MOD_RANGE_DB`), read `MOD_FLOOR`.

`pitch`, `notes` and `chroma` come from a variable-Q transform (see `pitch.py`); chroma is the
notes folded into one octave, so its bass is clean and overtones do not count as pitch classes.

Besides the segments, each song keeps the short-scale DFA exponents of ten of its frame series
(`TrackFeatures.scaling`, `fluctuation.py`): how its loudness, brightness and other measures move
within a bar or two.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import get_window

from ..config import FeatureConfig
from .beats import LEAD, place_beats, track_beats
from .fluctuation import scaling_exponents
from .pitch import estimate_tuning, pitch_groups, song_stats

FEATURE_GROUPS = ("mel", "pitch", "notes", "chroma", "mfcc", "rms", "centroid", "flatness", "onset",
                  "rms_std", "centroid_std", "flatness_std", "onset_std",
                  "groove", "p_rms", "p_share", "p_onset", "p_mfcc", "modulation")
PERC_SPLIT = 3            # the separation's mel bands: this many per band of `mel`
PERC_KERNEL = (31, 17)    # its median filters: frames (harmonic), bands (percussive)
GROOVE_STEPS = 8          # places across a beat where the groove reads the percussive onsets
ONSET_LAG = 0.033         # s: the percussive onset strength peaks this long after a hit (its 93 ms window)
P_MFCC = 13               # coefficients of the percussive MFCC
MOD_BANDS = (30.0, 150.0, 400.0, 1000.0, 2500.0, 6000.0, 11000.0)   # Hz: the modulation's six bands
MOD_RATES = (1.5, 3.0, 6.0, 12.0, 24.0, 48.0)       # Hz: its five octave bands of rate
MOD_HOP = 128             # samples between envelope values: 172 a second at 22 050 Hz (rates to 86 Hz);
                          # a quarter of the frames' hop, so an excerpt, cut on the frame grid, has
                          # its envelope values where the whole song has them
MOD_WINDOW = 1.5          # s: the window centred on each segment (or frame)
MOD_FFTS = ((512, 400.0), (256, MOD_BANDS[-1]))     # STFT window for the bands up to each edge (Hz)
MOD_SILENT = 1e-5         # rms amplitude of a band (-100 dB) below which a window is silent
MOD_RANGE_DB = 50.0       # …or this far below the window's loudest band (masked; a pure tone's
                          # neighbouring bands hold only the 256-sample window's leakage, -30 to -60 dB)
MOD_FLOOR = -5.0          # log10 power: silence, and the least modulation stored


@dataclass
class TrackFeatures:
    times: np.ndarray            # (n,) segment start times in seconds
    durations: np.ndarray        # (n,) segment durations in seconds
    groups: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (n, d) float32
    duration: float = 0.0        # track duration in seconds
    tempo: float = 0.0           # median tempo in BPM (0 if none)
    segmentation: str = "fixed"  # grid actually used
    # How many segments at the start and at the end are not beats on clear onsets (`features.beats`): the
    # lead-in and the beats of a fade or a held ending, where the tempo is carried on.
    ends: tuple[int, int] = (0, 0)
    # (n,) bool: segments that start at a clear hit of their own, so their start is exact to a few ms; the
    # others were moved by the song's usual delay (`features.beats.place_beats`).
    hits: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    # The song-wide values its per-frame analysis depends on (`pitch.song_stats`), so an excerpt
    # can be analysed frame by frame exactly as the whole song would be.
    frame_song: dict = field(default_factory=dict)
    # Short-scale DFA exponents of ten frame series (`fluctuation.scaling_exponents`): {series: α}.
    scaling: dict = field(default_factory=dict)

    @property
    def n_segments(self) -> int:
        return len(self.times)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.groups[name]


def group_width(name: str, cfg: FeatureConfig) -> int:
    """How many numbers a stored feature group holds per segment."""
    from .pitch import N_NOTES

    widths = {"mel": cfg.n_mels, "mfcc": cfg.n_mfcc, "p_mfcc": P_MFCC, "pitch": N_NOTES, "notes": N_NOTES,
              "chroma": 12, "groove": GROOVE_STEPS,
              "modulation": (len(MOD_BANDS) - 1) * (len(MOD_RATES) - 1)}
    return widths.get(name, 1)


def segment_boundaries(n_frames: int, frame_rate: float, cfg: FeatureConfig,
                       beat_frames: np.ndarray | None, tracked: int | None = None) -> tuple[np.ndarray, str]:
    """Where segments start, in frames (fractions of one, as the beats), plus the grid name actually used.
    `tracked`: how many of the beats are on clear onsets (None: all), which decides whether the song has a
    usable pulse."""
    duration = n_frames / frame_rate
    use_beats = (
        cfg.segmentation == "beats"
        and beat_frames is not None
        # Fewer than one beat every 3 s means no usable pulse (ambient, speech, noise).
        and (len(beat_frames) if tracked is None else tracked) >= max(4, duration / 3.0)
    )
    if use_beats:
        starts = np.unique(np.concatenate([[0], beat_frames]))
        starts = starts[starts < n_frames]
        # Merge segments that are too short into the following one.
        min_len = max(1, int(round(cfg.min_segment_seconds * frame_rate)))
        kept = [starts[0]]
        for s in starts[1:]:
            if s - kept[-1] >= min_len - 0.5:
                kept.append(s)
        if len(kept) > 1 and n_frames - kept[-1] < min_len - 0.5:     # …and a short remainder into the last beat
            kept.pop()
        return np.asarray(kept), "beats"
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


def _hz(f: float) -> str:
    return f"{f / 1000:g}k" if f >= 1000 else f"{f:g}"


def modulation_rows() -> list[str]:
    """Names of the modulation spectrum's 30 values: band, then rate (fastest last in each band)."""
    return [f"{_hz(lo)}–{_hz(hi)} Hz · {_hz(a)}–{_hz(b)} Hz"
            for lo, hi in zip(MOD_BANDS[:-1], MOD_BANDS[1:]) for a, b in zip(MOD_RATES[:-1], MOD_RATES[1:])]


def modulation_envelopes(signal: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """The six bands' amplitude envelopes (6, m), the rms amplitude of each band, and their rate (values
    a second). From short STFTs at a hop of `MOD_HOP` samples, their power summed over each band's bins
    (Parseval: the band's mean square); a 512-sample window for the bands below 400 Hz, which a
    256-sample one resolves into too few bins, 256 above, whose time resolution keeps rates to 48 Hz."""
    hop = MOD_HOP
    signal = np.asarray(signal, dtype=np.float32)
    bands = list(zip(MOD_BANDS[:-1], MOD_BANDS[1:]))
    out: list[np.ndarray | None] = [None] * len(bands)
    low = 0.0
    for n_fft, edge in MOD_FFTS:
        power = np.abs(librosa.stft(signal, n_fft=n_fft, hop_length=hop, center=True)) ** 2
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        scale = 2.0 / (n_fft * (get_window("hann", n_fft, fftbins=True) ** 2).sum())
        for i, (lo, hi) in enumerate(bands):
            if low < hi <= edge:
                sel = (freqs >= lo) & (freqs < hi)
                out[i] = np.sqrt(power[sel].sum(axis=0) * scale)
        low = edge
    return np.array(out, dtype=np.float64), sr / hop


def modulation_at(envelopes: np.ndarray, rate: float, centres: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """The modulation spectrum around each time in `centres` (s): per band, over a `MOD_WINDOW` Hann
    window, the envelope over its weighted mean less 1 (the modulation depth), its power spectrum
    summed over the octave bands of `MOD_RATES`; log10, floored at `MOD_FLOOR` (silent, or
    `MOD_RANGE_DB` below the loudest band of the window: the floor).
    (n, bands × rates), the rates of a band together."""
    n_bands, m = envelopes.shape
    n_rates = len(MOD_RATES) - 1
    width = int(round(MOD_WINDOW * rate)) | 1
    half = width // 2
    pad = np.pad(envelopes, ((0, 0), (half, half)), mode="reflect" if m > half else "edge")
    hann = np.hanning(width)
    freqs = rfftfreq(width, 1.0 / rate)
    pool = np.stack([(freqs >= a) & (freqs < b) for a, b in zip(MOD_RATES[:-1], MOD_RATES[1:])], axis=1)
    at = np.clip(np.round(np.asarray(centres, dtype=np.float64) * rate).astype(int), 0, max(m - 1, 0))
    out = np.empty((len(at), n_bands, n_rates), dtype=np.float32)
    floor = 10.0 ** MOD_FLOOR
    for s in range(0, len(at), chunk):
        idx = at[s:s + chunk, None] + np.arange(width)[None, :]
        seg = pad[:, idx]                                             # (bands, k, width)
        mean = (seg * hann).sum(axis=-1) / hann.sum()
        depth = seg / np.maximum(mean, 1e-12)[..., None] - 1.0
        # One-sided power, scaled so that its sum over all rates is the window-weighted mean square
        # of the depth (Parseval): a 50 % sinusoidal tremolo puts 0.125 (rms 35 %) in its rate band.
        spec = 2.0 * np.abs(rfft(depth * hann, axis=-1)) ** 2 / (width * (hann ** 2).sum())
        logp = np.log10(spec @ pool + floor)
        quiet = (mean < MOD_SILENT) | (mean < mean.max(axis=0) * 10 ** (-MOD_RANGE_DB / 20))
        logp[quiet] = MOD_FLOOR
        out[s:s + chunk] = logp.transpose(1, 0, 2)
    return out.reshape(len(at), n_bands * n_rates)


def modulation_segments(env: np.ndarray, rate: float, starts: np.ndarray, n_frames: int,
                        frame_rate: float) -> np.ndarray:
    """The modulation spectrum of each segment, over a window centred on it, from the bands' envelopes."""
    lengths = np.diff(np.append(starts, n_frames))
    return modulation_at(env, rate, (starts + lengths / 2.0) / frame_rate)


def percussive_groups(power: np.ndarray, rms: np.ndarray, cfg: FeatureConfig) -> dict[str, np.ndarray]:
    """Frame-level percussive groups from the STFT power and the frames' loudness (rms): a
    harmonic–percussive separation of a mel spectrogram of `PERC_SPLIT` times `cfg.n_mels` bands, the
    percussive part folded into `cfg.n_mels` bands for its onset strength and MFCC. `p_rms` is the
    loudness times the square root of the percussive share, so it reads in the units of loudness."""
    sr = cfg.sample_rate
    fine = librosa.feature.melspectrogram(S=power, sr=sr, n_mels=cfg.n_mels * PERC_SPLIT, fmin=cfg.fmin,
                                          fmax=cfg.fmax)
    harm, perc = librosa.decompose.hpss(fine, kernel_size=PERC_KERNEL, margin=1.0, power=2.0)
    share = perc.sum(axis=0) / np.maximum(perc.sum(axis=0) + harm.sum(axis=0), 1e-12)
    folded = perc.reshape(cfg.n_mels, PERC_SPLIT, -1).sum(axis=1)
    log_perc = np.maximum(librosa.power_to_db(folded, ref=1.0, amin=1e-10, top_db=None), -100.0)
    return {
        "p_rms": rms * np.sqrt(share)[np.newaxis, :],
        "p_share": share[np.newaxis, :],
        "p_onset": librosa.onset.onset_strength(S=log_perc, sr=sr)[np.newaxis, :],
        "p_mfcc": librosa.feature.mfcc(S=log_perc, n_mfcc=P_MFCC),
    }


def _groove_at(onset: np.ndarray, a: np.ndarray, b: np.ndarray, frame_rate: float) -> np.ndarray:
    """The percussive onsets at `GROOVE_STEPS` places across each beat [a, b) (frames), the first at its
    hit, over their mean: (n, GROOVE_STEPS), 1 where the beat is even. A beat starts `LEAD` before its hit,
    whose onset strength peaks `ONSET_LAG` after it."""
    a, b = a.astype(np.float64), np.maximum(b, a + 2).astype(np.float64)
    steps = np.arange(GROOVE_STEPS) / GROOVE_STEPS
    places = a[:, None] + (b - a)[:, None] * steps[None, :] + (LEAD + ONSET_LAG) * frame_rate
    g = np.interp(places, np.arange(len(onset)), onset)
    return (g / np.maximum(g.mean(axis=1, keepdims=True), 1e-6)).astype(np.float32)


def groove_segments(onset: np.ndarray, starts: np.ndarray, frame_rate: float) -> np.ndarray:
    """The groove of each segment (beat) from the frames' percussive onsets."""
    ends = np.append(starts[1:], len(onset))
    return _groove_at(onset, starts, ends, frame_rate)


def groove_frames(onset: np.ndarray, size: int, frame_rate: float) -> np.ndarray:
    """The groove read from each frame over the next `size` frames (about a beat): per frame, as
    per beat when the frame starts a beat."""
    a = np.arange(len(onset))
    return _groove_at(onset, a, a + size, frame_rate)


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
    frames.update(percussive_groups(power, frames["rms"], cfg))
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

    env, rate = modulation_envelopes(signal, sr)
    beats = (place_beats(track_beats(onset_env, cfg), env, rate, frame_rate) if cfg.segmentation == "beats"
             else None)
    starts, grid = segment_boundaries(n_frames, frame_rate, cfg, beats and beats.frames, beats and beats.tracked)
    # The last clear beat runs to one that is not, so its length is not measured either.
    ends = ((int(np.sum(starts < beats.first)), int(np.sum(starts >= beats.last))) if grid == "beats"
            else (0, 1))                                      # a fixed grid ends in a remainder
    hits = np.isin(starts, beats.frames[beats.hit]) if grid == "beats" else np.zeros(len(starts), bool)
    cuts = np.round(starts).astype(int)                       # whole frames, for the averages
    groups = {name: _segment_mean(value, cuts) for name, value in frames.items()}
    for name, scale in _STD_SCALES.items():
        groups[f"{name}_std"] = _segment_std(scale(frames[name]), cuts)
    groups["groove"] = groove_segments(frames["p_onset"][0], starts, frame_rate)
    groups["modulation"] = modulation_segments(env, rate, starts, n_frames, frame_rate)

    times = starts / frame_rate
    durations = np.diff(np.append(starts, n_frames)) / frame_rate
    return TrackFeatures(
        times=times.astype(np.float32),
        durations=durations.astype(np.float32),
        groups=groups,
        duration=duration,
        tempo=beats.tempo if grid == "beats" else 0.0,
        segmentation=grid,
        ends=ends,
        hits=hits,
        frame_song=song_stats(frames["notes"].T, frames["pitch"].T, tuning),
        scaling=scaling_exponents(frames),
    )
