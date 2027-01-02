"""The lead voice and the backing voices of a song: whether it has any, from how loud the two are.

Mega 53 gives the backing voices besides the whole voice, and the lead is the voice without them. It gives something for them in
every song: an echo or a breath where one sings alone, and now and then the lead itself, taken for them. So a song has backing
voices if they come near the lead in some of its singing, and do not hold more of the voice than it does. And somebody has to sing:
the voice of a piece for piano and guitar is what the network took for one in a few seconds of these.
"""

from __future__ import annotations

import numpy as np

LEAD_VOICE, BACKING = SINGERS = ("lead voice", "backing voices")
WINDOW = 5          # steps of the levels (half a second), over which the two are compared
SINGS = -30.0       # dB beside the song's loudness: louder than this somebody sings …
SUNG = 0.05         # … in a song in which that is so for this share of its time
NEAR = 12.0         # dB: no more than this under the lead, backing voices are heard as such …
OFTEN = 0.1         # … and a song that has them has them so in this share of its singing
MOST = 0.5          # of the voice's energy: with more, the lead has been taken for them


def _windows(levels: np.ndarray) -> np.ndarray:
    """The mean of the levels in each half second."""
    cuts = np.arange(0, len(levels), WINDOW)
    return np.add.reduceat(levels.astype(np.float64), cuts) / np.diff(np.append(cuts, len(levels))) if len(cuts) else np.zeros(0)


def sings(voice: np.ndarray, song: np.ndarray) -> np.ndarray:
    """(half seconds,) whether somebody sings, from the levels of the voice and of the whole song; never, if it is too seldom."""
    there = _windows(voice) > 10 ** (SINGS / 10) * song.mean() if len(song) else np.zeros(0, bool)
    return there if len(there) and there.mean() >= SUNG else np.zeros(len(there), bool)


def has_backing(lead: np.ndarray, backing: np.ndarray, song: np.ndarray) -> bool:
    """Whether a song has backing voices, from the levels of its two voices and of the whole."""
    sung, one, others = sings(lead + backing, song), _windows(lead), _windows(backing)
    near = others[sung] > 10 ** (-NEAR / 10) * one[sung]
    return bool(near.any() and near.mean() >= OFTEN and others[sung].sum() <= MOST * (one + others)[sung].sum())
