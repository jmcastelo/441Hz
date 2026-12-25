"""A song against itself, time across and down, as images of any size: what the Song panel's square (`song_matrix`) and the small
ones of the songs side by side (`matrix_view`) draw, worked out in one place.

- `SimilaritySquare`: how alike every two moments sound;
- `RecurrenceSquare`: where the song comes back, the brighter the larger the share of the pairs of beats in a point that recur;
- `ReturnsSquare`: where each part or instrument, or the tune, plays the same again (`analysis.comes_back`), in its own colour.
  Where several do, the colour is their mixture, and the brighter the more of those who play there repeat themselves. Darker
  ground: none of them plays. The tune has the colour of whoever leads at the moment across.

A square knows its song's beats, gives an `image` of so many points a side (the first axis across), and `says` what is at two beats.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from ..analysis.comes_back import BEATS, TUNE, Returns
from ..analysis.lead import Lead
from ..analysis.parts import label
from ..analysis.recurrence import shares
from ..analysis.similarity import pooled_similarity, time_grid
from .form_strip import form_rgba
from .part_colours import COLOURS, GROUND
from .tapestry_view import inferno_rgb

LEVELS = (-0.5, 0.95)                   # the likeness drawn darkest and brightest: nearly all there is, in nearly every song
FULL, LIFT = 0.5, 0.6                   # half of a point's pairs of beats give it all of its colour; thin lines are lifted
HELD = np.array([68, 68, 75], np.float32) / 255         # a recurrence dropped as a held sound
PLAIN = np.array([232, 232, 238], np.float32) / 255     # … and one without the colour of a part
FAINT, CURVE = 0.36, 1.3                # passages this share of the limit alike begin to show; the limit has the full colour
TOGETHER = 0.7                          # below 1: brighter where only some of the parts repeat
QUIET = 0.55                            # the ground where none of the parts shown plays, beside the other
AWAY = 0.02                             # a return is named rather than one a beat nearer if it is so much more alike
_GROUND = np.array(GROUND.getRgbF()[:3], np.float32)


class Beats(NamedTuple):
    """When the beats of a song begin and end, and how long it is, in seconds."""

    times: np.ndarray
    ends: np.ndarray
    duration: float

    def at(self, seconds: float) -> int:
        return int(np.clip(np.searchsorted(self.times, seconds, side="right") - 1, 0, len(self.times) - 1))

    def points(self, bins: int) -> np.ndarray:
        """The first beat that each point of an even grid of time stands for, of at most so many points (none finer than a quarter
        of a second): of the beats whose middle is in it, or the one that goes on in a point without any."""
        idx, width = time_grid(self.times, self.duration, bins)
        first = np.searchsorted((self.times + self.ends) / 2, np.arange(len(idx) + 1) * width)
        return np.where(first[1:] > first[:-1], first[:-1], idx)


def clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _bytes(image: np.ndarray) -> np.ndarray:
    return (255 * np.clip(image, 0, 1)).round().astype(np.uint8)


class Square:
    """A song against itself."""

    def __init__(self, beats: Beats) -> None:
        self.beats = beats

    def image(self, bins: int) -> np.ndarray:
        """(k, k, 3) uint8, of at most so many `Beats.points` a side."""
        cuts, at = np.unique(self.beats.points(bins), return_inverse=True)
        return self.pooled(cuts)[at][:, at]

    def pooled(self, cuts: np.ndarray) -> np.ndarray:
        """(k, k, 3) uint8, a point for the beats between two `cuts` (rising, from each to the next)."""
        raise NotImplementedError

    def says(self, i: int, j: int, reach: int = 1) -> str:
        """What is at two beats, or within `reach` beats of them; nothing if there is nothing to tell."""
        return ""


# --- how alike -----------------------------------------------------------------------------------


class SimilaritySquare(Square):
    def __init__(self, beats: Beats, x: np.ndarray) -> None:
        """`x`: (beats, dimensions) where each beat is in a space."""
        super().__init__(beats)
        self.x = np.asarray(x, np.float64)

    def pooled(self, cuts):
        low, high = LEVELS
        return _bytes(inferno_rgb((pooled_similarity(self.x, cuts) - low) / (high - low)))

    def says(self, i, j, reach=1):
        z = self.x - self.x.mean(axis=0)
        alike = z[i] @ z[j] / max(float(np.linalg.norm(z[i]) * np.linalg.norm(z[j])), 1e-9)
        return f"Alike: {alike:.2f}".replace("-", "−")


# --- where it comes back -------------------------------------------------------------------------


def brightness(share: np.ndarray) -> np.ndarray:
    """0–1: how much of its colour a point gets, from the share of its pairs of beats that recur."""
    return np.clip(share / FULL, 0, 1) ** LIFT


def part_colours(labels: np.ndarray) -> np.ndarray:
    """(beats, 3) 0–1 the colours of the form's parts (A = 0; −1, none: `PLAIN`)."""
    labels = np.asarray(labels, np.int64)
    return np.where(labels[:, None] >= 0, form_rgba(np.maximum(labels, 0))[:, :3], PLAIN).astype(np.float32)


class RecurrenceSquare(Square):
    def __init__(self, beats: Beats, pairs: np.ndarray, colours: np.ndarray | None = None, held: np.ndarray | None = None) -> None:
        """`pairs`: (2, m) the pairs of beats that recur (`recurrence.pairs`), each point in the colour of its beat across
        (`colours`: (beats, 3) 0–1; `PLAIN` without them). `held`: those dropped as held sounds, grey."""
        super().__init__(beats)
        self.pairs, self.held = pairs, held
        self.colours = np.tile(PLAIN, (len(beats.times), 1)) if colours is None else colours

    def pooled(self, cuts):
        image, n = np.tile(_GROUND, (len(cuts), len(cuts), 1)), len(self.beats.times)
        for pairs, colour in ((self.held, HELD), (self.pairs, self.colours[cuts][:, None])):
            if pairs is not None:
                image += (colour - image) * brightness(shares(pairs, cuts, n))[..., None]
        return _bytes(image)

    def says(self, i, j, reach=1):
        """The nearest pair that recurs."""
        a, b = sorted((i, j))
        apart = np.abs(self.pairs - np.array([[a], [b]])).max(axis=0) if self.pairs.size else np.array([reach + 1])
        k = int(apart.argmin())
        if apart[k] > reach:
            return ""
        first, second = (clock(float(self.beats.times[x])) for x in self.pairs[:, k])
        return f"The sound of {first} comes back at {second}"


# --- what comes back -----------------------------------------------------------------------------


def strength(alike: np.ndarray, most: float) -> np.ndarray:
    """0–1: how much of its colour a pair of passages gets, all of it from the limit (`most`) up; 0 for NaN."""
    share = (np.nan_to_num(alike, nan=0.0) / most - FAINT) / (1 - FAINT)
    return np.clip(share, 0.0, 1.0) ** CURVE


def returns_image(found: Sequence[tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
    """(k, k, 3) uint8 from the (likeness (k, k), colour in 0–1, limit) of each part shown: the mixture of the colours of those
    that repeat themselves at each point, and the brighter the more of those that play there do. A colour is (3,), or (k, 1, 3) one
    for each moment across."""
    shape = found[0][0].shape
    mixed, total, playing = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for alike, colour, most in found:
        v = strength(alike, most).astype(np.float32)
        mixed += v[..., None] * np.asarray(colour, np.float32)
        total += v
        playing += np.isfinite(alike)
    hue = mixed / np.maximum(total, 1e-6)[..., None]
    amount = total / np.maximum(playing, 1)
    if len(found) > 1:
        amount = amount ** TOGETHER
    image = _GROUND + (hue - _GROUND) * amount[..., None]
    image[playing == 0] = _GROUND * QUIET
    return _bytes(image)


class ReturnsSquare(Square):
    def __init__(self, beats: Beats, shown: Mapping[str, Returns], lead: Lead | None = None) -> None:
        """`shown`: what comes back of each part, and of the tune (`TUNE`), whose colours are those of who leads (`lead`)."""
        super().__init__(beats)
        self.shown, self.lead = dict(shown), lead

    def players(self) -> set[str]:
        """The parts whose colours it has."""
        led = {self.lead.names[i] for _, _, i in self.lead.stretches()} - {"drums"} if TUNE in self.shown else set()
        return led | (set(self.shown) - {TUNE})

    def _colour(self, name: str, cuts: np.ndarray) -> np.ndarray:
        if name != TUNE:
            return np.array(COLOURS[name].getRgbF()[:3])
        own = np.array([COLOURS[who].getRgbF()[:3] for who in self.lead.names])
        return own[self.lead.who[cuts]][:, None]

    def pooled(self, cuts):
        return returns_image([(r.pooled(cuts), self._colour(name, cuts), r.limit) for name, r in self.shown.items()])

    def repeats(self, i: int, j: int, reach: int = 1) -> tuple[list[str], int, int] | None:
        """(the parts, the beat, the other beat) of the passages that are the same within `reach` beats of two beats, those of the
        most alike and nearest; None if there are none, or if they are one and the same."""
        near = np.arange(-reach, reach + 1)
        a, b = i + near[:, None], j + near[None, :]
        apart = np.abs(a - b) >= BEATS
        away = AWAY * (np.abs(near)[:, None] + np.abs(near))
        names, best, where = [], -np.inf, (0, 0)
        for name, r in self.shown.items():
            alike = np.where(apart, np.nan_to_num(r.alike(a, b), nan=-1.0), -1.0) / r.limit
            if alike.max() > 1:
                names.append(name)
                score = np.where(alike > 1, alike - away, -np.inf)
                if score.max() > best:
                    best, (k, m) = score.max(), np.unravel_index(score.argmax(), score.shape)
                    where = int(a[k, 0]), int(b[0, m])
        return (names, *sorted(where)) if names else None

    def _named(self, name: str, first: int, second: int) -> str:
        """The tune's name says who leads, there and there."""
        if name != TUNE:
            return label(name)
        who = [label(self.lead.names[self.lead.who[b]]).lower() for b in (first, second)]
        return f"{label(name)} ({who[0]})" if who[0] == who[1] else f"{label(name)} ({who[0]}, then {who[1]})"

    def says(self, i, j, reach=1):
        found = self.repeats(i, j, reach)
        if found is None:
            return ""
        names, first, second = found
        said = [self._named(name, first, second) for name in names]
        t = self.beats.times
        return (f"{', '.join([said[0], *(x[0].lower() + x[1:] for x in said[1:])])}: {BEATS} beats at {clock(float(t[first]))} "
                f"come back at {clock(float(t[second]))}")
