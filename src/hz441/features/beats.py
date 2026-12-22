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


@dataclass
class Beats:
    frames: np.ndarray        # every beat, in frames
    first: int                # frame of the first and last beats on clear onsets (0 and -1: none)
    last: int
    tempo: float              # median tempo between them, beats a minute (0: no beats)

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
