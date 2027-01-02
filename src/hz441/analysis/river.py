"""The river of a band (M49): each part and instrument is a stream as wide as it is loud, one upon another round a middle line
(a *streamgraph*: Byron & Wattenberg 2008).

- The **width** of a stream is the amplitude of the part, 10^(dB/20) with dB beside the song's own loudness: 1 when it is as
  loud as the song is on the whole, a tenth at −20 dB; nothing where it does not play (`parts.PLAYS`). In dB, a part one can
  hardly hear would be half as wide as the loudest.
- The streams keep one **order** in every song: from the drums and the bass at the foot, through those who accompany, to those
  who sing and lead at the top.
- **Soft edges**: the widths are averaged over some beats round each moment (a Gaussian window), or the drums would tear the
  river into threads.
- The **river** is as wide as the parts are loud together; its **shares** always fill the height, except where hardly anybody
  plays (`THIN`), so that silence does not show who is loudest in it.

No Qt.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from ..parts.pair import LEFT
from ..parts.voices import BACKING
from .parts import PLAYS

ORDER = ("drums", "percussion", "bass", LEFT, "rest", "synthesiser", "organ", "piano", "plucked strings", "acoustic guitar",
         "electric guitar", "cellos", "violins", "low brass", "woodwinds", "saxophone", "trumpet", BACKING, "voice")     # from the foot up
FULL, OVER = 99.7, 2.0  # this percentile of a song's widths fills the height, once they are softened over so many beats
THIN = 0.15             # total width under which the shares do not fill the height


def widths(levels: np.ndarray) -> np.ndarray:
    """The width of levels in dB: 0 where a part does not play, NaN where the song is not separated."""
    levels = np.asarray(levels, np.float32)
    return np.where(np.isnan(levels), np.nan, np.where(levels > PLAYS, 10 ** (levels / 20), 0)).astype(np.float32)


def streams(level: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """The streams from the foot up, and their widths (beats, streams), from the level of each part and instrument: a song's
    instruments, with what they leave, stand in the place of the rest."""
    names = [name for name in ORDER if name in level and not (name == "rest" and LEFT in level)]
    return names, np.stack([widths(level[name]) for name in names], axis=1)


def softened(width: np.ndarray, beats: float) -> np.ndarray:
    """Widths averaged over some `beats` round each one (the standard deviation of the window); nothing where not known."""
    return gaussian_filter1d(np.nan_to_num(width).astype(np.float64), max(beats, 1e-3), axis=0, mode="nearest")


def full_width(width: np.ndarray) -> float:
    """The width that fills the height of the river: a single loud beat does not make the rest of it thin."""
    total = softened(width, OVER).sum(axis=1)
    return max(float(np.percentile(total, FULL)), THIN) if len(total) else 1.0


def between(width: np.ndarray, beat: np.ndarray) -> np.ndarray:
    """(moments, streams) `softened` widths at places between the beats, given in beats, along a curve without corners."""
    return np.stack([np.maximum(map_coordinates(w, [beat], order=3, mode="nearest"), 0) for w in width.T], axis=1)


def banks(width: np.ndarray, full: float, shares: bool) -> np.ndarray:
    """(streams + 1, moments) the edges of the streams from the foot up, in 0–1 of the height, from `softened` widths."""
    total = width.sum(axis=1)
    tall = np.maximum(total, THIN) if shares else np.maximum(total, full)       # (nothing leaves the picture)
    edges = np.concatenate([np.zeros((len(width), 1)), np.cumsum(width, axis=1)], axis=1) / tall[:, None]
    return (edges + (1 - edges[:, -1:]) / 2).T
