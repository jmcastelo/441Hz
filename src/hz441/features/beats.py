"""A song's beats: librosa's tracker (Ellis 2007), led by a tempo that may change along the song.

The tracker looks for beats that fall on strong onsets and lie about a beat period apart. By default
the period is one for the whole song, the lag at which its onset envelope repeats best, with a leaning
towards 120 beats a minute. A song that changes tempo is then counted at a wrong one for a while, and
a song whose onsets favour 120 may be counted at a wrong one throughout. Here the period is a path
through time (`tempo_path`): each second the lags compete by how well the 8 s around repeat at them,
and changing lag costs, so the tempo moves only where the onsets ask for it.

The tracker also drops the beats at a song's ends whose onsets are weak (a fade, a held chord, a quiet
coda), which left everything after the last one kept as a single segment, some over a minute long. All
of them are kept, and the ones it would have dropped are told apart (`Beats.first`, `Beats.last`):
there the tempo is mostly carried on, not heard, so what measures the pulse leaves them out.

The tracker works on the frames of the analysis, 23 ms apart, whose window of 93 ms makes the onset
strength peak late: its beats fall some 39 ms after the hits, give or take half a frame. So each is
then moved to its hit (`place_beats`), the sharpest rise near it of the six band envelopes that the
modulation spectrum is read from (a value every 6 ms, windows of 12 and 23 ms), and starts just before
it (`LEAD`). A beat with no clear hit moves by its song's usual delay.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from ..config import FeatureConfig

WINDOW = 8.0                  # s: the window whose repetition is measured (librosa's default)
SMOOTH = 4.0                  # s: the repetition is averaged over this long before the lags compete
SLOWEST, FASTEST = 30.0, 287.0    # beats a minute the path may take
CHANGE = 10.0                 # the cost of an octave's change of tempo, in seconds of perfect repetition
LEAN = 0.05                   # the leaning towards the whole song's tempo, a second…
LEAN_WIDTH = 0.5              # …at this many octaves from it
LEAD = 0.008                  # s: a beat starts this long before its hit, so what plays from it has the attack
HIT_FROM, HIT_TO = -0.09, 0.04    # s: where a beat's hit is looked for, from the tracked beat
HIT_NEAR = 0.02               # s: …mostly this near the song's usual delay
HIT_CLEAR = 3.0               # a rise this many times the song's median one is a clear hit
USUAL_DELAY = 0.039           # s: the tracked beats' delay in a song with too few clear hits
FEW_HITS = 8
RISE_FLOOR = 1e-3             # of a band's peak: quieter changes are no rises


@dataclass
class Beats:
    frames: np.ndarray        # every beat, in frames (fractions of one once placed)
    first: float              # frame of the first and last beats on clear onsets (0 and -1: none)
    last: float
    tempo: float              # median tempo between them, beats a minute (0: no beats)
    hit: np.ndarray | None = None     # bool: beats placed at a clear hit of their own

    @property
    def tracked(self) -> int:
        """How many beats lie from the first clear one to the last."""
        return int(np.count_nonzero((self.frames >= self.first) & (self.frames <= self.last)))


def tempo_path(onset_env: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """The tempo at each frame (beats a minute): the best path through the lags' autocorrelation.

    With r_t(l) the autocorrelation at lag l around second t and b(l) the lag's tempo, it maximises
    the sum over t of  r_t(l_t) - LEAN (log2(b(l_t) / b_song) / LEAN_WIDTH)² - CHANGE |log2(b(l_t) / b(l_t-1))|.
    """
    sr, hop = cfg.sample_rate, cfg.hop_length
    rate = sr / hop
    window = int(librosa.time_to_frames(WINDOW, sr=sr, hop_length=hop))
    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop, win_length=window)
    song = float(np.atleast_1d(librosa.feature.tempo(tg=tg, sr=sr, hop_length=hop))[0])
    lags = np.arange(int(np.ceil(60 * rate / FASTEST)), int(60 * rate / SLOWEST) + 1)
    octaves = np.log2(60 * rate / lags)
    step = max(1, int(rate))
    r = uniform_filter1d(tg[lags], max(1, int(SMOOTH * rate)), axis=1, mode="nearest")[:, ::step].T
    gain = r - LEAN * ((octaves - np.log2(song)) / LEAN_WIDTH) ** 2
    cost = CHANGE * np.abs(octaves[:, None] - octaves[None])
    score, back = gain[0], []
    for g in gain[1:]:
        total = score[:, None] - cost
        best = total.argmax(axis=0)
        back.append(best)
        score = total[best, np.arange(len(best))] + g
    path = [int(score.argmax())]
    for best in reversed(back):
        path.append(int(best[path[-1]]))
    return np.repeat(60 * rate / lags[path[::-1]], step)[:len(onset_env)]


def track_beats(onset_env: np.ndarray, cfg: FeatureConfig) -> Beats:
    if not np.any(onset_env):
        return Beats(np.zeros(0, int), 0, -1, 0.0)
    tempo = tempo_path(onset_env, cfg)
    clear, every = (librosa.beat.beat_track(onset_envelope=onset_env, sr=cfg.sample_rate, hop_length=cfg.hop_length,
                                            bpm=tempo, trim=trim, units="frames")[1].astype(int)
                    for trim in (True, False))
    if not len(clear):
        return Beats(every, 0, -1, 0.0)
    first, last = int(clear[0]), int(clear[-1])
    return Beats(every, first, last, float(np.median(tempo[first:last + 1])))


def rises(envelopes: np.ndarray) -> np.ndarray:
    """How sharply the sound rises at each value of the bands' amplitude envelopes (bands, m): the sum
    over the bands of the growth of their log amplitude over two values."""
    top = envelopes.max(axis=1, keepdims=True)
    level = np.log(np.maximum(envelopes, RISE_FLOOR * top + 1e-7))
    out = np.zeros(envelopes.shape[1])
    out[2:] = np.maximum(level[:, 2:] - level[:, :-2], 0.0).sum(axis=0)
    return out


def find_hits(envelopes: np.ndarray, rate: float, beats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the time of each beat's hit, whether it is a clear one), from tracked beat times (s) and the
    bands' envelopes at `rate` values a second. The highest rise around each beat gives the song's
    usual delay; then the highest near that delay, placed between values by a parabola through it."""
    beats = np.asarray(beats, np.float64)
    rise = rises(envelopes)
    if not len(beats) or len(rise) < 3:
        return beats - USUAL_DELAY, np.zeros(len(beats), bool)
    at = (np.round(beats * rate).astype(int)[:, None]
          + np.arange(int(np.floor(HIT_FROM * rate)), int(np.ceil(HIT_TO * rate)) + 1))
    inside = (at >= 1) & (at < len(rise) - 1)
    at = np.clip(at, 1, len(rise) - 2)
    near = np.where(inside, rise[at], 0.0)
    from_beat = at / rate - beats[:, None]
    every = np.arange(len(beats))

    def highest(weight) -> tuple[np.ndarray, np.ndarray]:
        i = at[every, (near * weight).argmax(axis=1)]
        a, b, c = rise[i - 1], rise[i], rise[i + 1]
        bend = a - 2 * b + c
        shift = np.where(bend < 0, 0.5 * (a - c) / np.where(bend < 0, bend, -1.0), 0.0)
        return (i + np.clip(shift, -0.5, 0.5)) / rate, b * inside.any(axis=1)

    usual = float(np.median(highest(1.0)[0] - beats))
    hits, height = highest(np.exp(-0.5 * ((from_beat - usual) / HIT_NEAR) ** 2))
    clear = height > HIT_CLEAR * max(float(np.median(rise)), 1e-6)
    delay = float(np.median((hits - beats)[clear])) if clear.sum() >= FEW_HITS else -USUAL_DELAY
    return np.where(clear, hits, beats + delay), clear


def place_beats(beats: Beats, envelopes: np.ndarray, rate: float, frame_rate: float) -> Beats:
    """The beats moved to start just before their hits, in fractions of a frame."""
    if not len(beats.frames):
        return beats
    hits, clear = find_hits(envelopes, rate, beats.frames / frame_rate)
    placed = np.maximum.accumulate(np.maximum(hits - LEAD, 0.0)) * frame_rate
    ends = {}
    for name in ("first", "last"):
        i = np.flatnonzero(beats.frames == getattr(beats, name))
        ends[name] = float(placed[i[0]]) if len(i) else getattr(beats, name)
    return Beats(placed, ends["first"], ends["last"], beats.tempo, clear)
