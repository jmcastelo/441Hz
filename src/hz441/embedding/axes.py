"""Display axes: each of X, Y, Z can come from any source describing the same segments.

Sources: a scalar measure (loudness, brightness, ...), a principal component of any space, an
axis of any space's 3D layout (UMAP, densMAP, PaCMAP, t-SNE: `layouts.py`), an axis of the Tonnetz
(the beat's pitch classes on the circles of fifths, minor thirds and major thirds), or time
(seconds, or the fraction of the song: 0 at its start, 1 at its end). All spaces fitted on the same
tracks have the same rows, so mixing sources keeps every trajectory consistent ("aligned"
embeddings, see Embedding.aligned_with).

Scaling: when all three axes are components of one space, they share one scale, so the picture
keeps the true proportions between components. Tonnetz axes are centred on 0 (no tonal direction)
and share one scale, so its circles stay round. Otherwise every axis is centred and scaled on its
own (robustly: median and MAD over non-silent segments), because loudness in dB and a
dimensionless component cannot share a unit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .layouts import label as layout_label

# The six axes of the Tonnetz (`features.pitch.tonnetz`): two for each circle.
TONNETZ_AXES = ("Fifths 1", "Fifths 2", "Minor thirds 1", "Minor thirds 2", "Major thirds 1", "Major thirds 2")
PITCH_CLASSES = ("C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")
FIFTHS_ORDER = tuple((7 * k) % 12 for k in range(12))     # C G D A E B F♯ C♯ A♭ E♭ B♭ F
from .measures import MEASURES
from .model import Embedding


@dataclass(frozen=True)
class AxisSource:
    kind: str           # "measure", "pc", "layout", "tonnetz" or "time"
    space: str = ""     # for "pc" and "layout"
    index: int = 0      # component (0-based), layout axis, Tonnetz axis, or time unit (0 = s, 1 = fraction)
    measure: str = ""   # for "measure"
    layout: str = ""    # for "layout": its name ("umap", "densmap", "pacmap", "tsne")

    @classmethod
    def pc(cls, space: str, index: int) -> AxisSource:
        return cls("pc", space=space, index=index)

    @classmethod
    def of_layout(cls, space: str, layout: str, index: int) -> AxisSource:
        return cls("layout", space=space, index=index, layout=layout)

    @classmethod
    def of_tonnetz(cls, index: int) -> AxisSource:
        return cls("tonnetz", index=index)

    @classmethod
    def time(cls, fraction: bool = False) -> AxisSource:
        return cls("time", index=int(fraction))

    @classmethod
    def of_measure(cls, name: str) -> AxisSource:
        return cls("measure", measure=name)

    def key(self) -> str:
        """Stable text form, for saving the choice between sessions."""
        if self.kind == "measure":
            return f"measure:{self.measure}"
        if self.kind == "layout":
            return f"layout:{self.space}:{self.layout}:{self.index}"
        return f"{self.kind}:{self.space}:{self.index}"

    @classmethod
    def from_key(cls, key: str) -> AxisSource | None:
        parts = str(key).split(":")
        try:
            if parts[0] == "measure" and parts[1] in MEASURES:
                return cls.of_measure(parts[1])
            if parts[0] == "time":
                return cls.time(parts[2] == "1")
            if parts[0] == "tonnetz" and 0 <= int(parts[2]) < len(TONNETZ_AXES):
                return cls.of_tonnetz(int(parts[2]))
            if parts[0] == "pc":
                return cls.pc(parts[1], int(parts[2]))
            if parts[0] == "layout":
                return cls.of_layout(parts[1], parts[2], int(parts[3]))
        except (IndexError, ValueError):
            pass
        return None

    def short(self) -> str:
        """Axis caption: 'PC2', 'densMAP 1', 'Loudness (dB)'."""
        if self.kind == "measure":
            return MEASURES[self.measure].label
        if self.kind == "time":
            return "Time (fraction of song)" if self.index else "Time (s)"
        if self.kind == "tonnetz":
            return TONNETZ_AXES[self.index]
        return f"PC{self.index + 1}" if self.kind == "pc" else f"{layout_label(self.layout)} {self.index + 1}"


def saved_key_candidates(key: str) -> list[str]:
    """The keys an axis saved in an earlier session stands for, best first: a UMAP axis saved before
    named layouts ('umap:<space>:<i>') is the space's UMAP if it has one, else its densMAP."""
    parts = str(key).split(":")
    if parts[0] == "umap" and len(parts) == 3:
        return [f"layout:{parts[1]}:umap:{parts[2]}", f"layout:{parts[1]}:densmap:{parts[2]}"]
    return [str(key)]


def describe(source: AxisSource, emb: Embedding | None) -> str:
    """Readable description, e.g. 'PC2 · loudness (11%)' for a component of `emb`."""
    if source.kind in ("measure", "time", "tonnetz"):
        return source.short()
    if source.kind == "layout" or emb is None:
        return source.short()
    k = source.index
    return f"PC{k + 1} · {emb.component_label(k)} ({emb.explained_variance_ratio[k]:.0%})"


def values(source: AxisSource, get: Callable[[str], Embedding], base: Embedding) -> np.ndarray:
    """Per-segment values (N,) of a source, in `base`'s row order.

    `get(name)` returns the embedding of a space; it must be aligned with `base`.
    """
    if source.kind == "measure":
        return base.scalar(source.measure)
    if source.kind == "time":
        return base.times / song_durations(base) if source.index else base.times
    if source.kind == "tonnetz":
        if base.tonnetz is None:
            raise ValueError(f"space '{base.name}' has no Tonnetz values")
        return base.tonnetz[:, source.index]
    emb = base if source.space == base.name else get(source.space)
    if not emb.aligned_with(base):
        raise ValueError(f"space '{source.space}' is out of date (different tracks); update the library")
    if source.kind == "pc":
        return emb.coords[:, source.index]
    if source.layout not in emb.layouts:
        raise ValueError(f"space '{source.space}' has no {layout_label(source.layout)} layout")
    return emb.layouts[source.layout][:, source.index]


def song_durations(emb: Embedding) -> np.ndarray:
    """(N,) the duration of the song each segment belongs to."""
    last = emb.offsets[1:] - 1
    ends = emb.times[last] + emb.durations[last]
    return np.repeat(np.maximum(ends, 1e-6), np.diff(emb.offsets)).astype(np.float32)


def _robust(v: np.ndarray) -> tuple[float, float]:
    centre = float(np.median(v))
    spread = 1.4826 * float(np.median(np.abs(v - centre)))
    if spread <= 1e-9:
        spread = float(v.std())
    return centre, max(spread, 1e-9)


def display_scales(sources: list[AxisSource], columns: list[np.ndarray], silent: np.ndarray
                   ) -> list[tuple[float, float]]:
    """(centre, spread) of each axis: shown position = (value − centre) / spread."""
    audible = ~silent if (~silent).any() else np.ones_like(silent)
    one_space_pcs = all(s.kind == "pc" for s in sources) and len({s.space for s in sources}) == 1
    if one_space_pcs:
        # PCs are centred already; one common unit: the spread of the most varied chosen component.
        spread = max(max(float(c[audible].std()) for c in columns), 1e-9)
        return [(0.0, spread)] * len(columns)
    scales = [_robust(c[audible]) for c in columns]
    tonnetz = [i for i, s in enumerate(sources) if s.kind == "tonnetz"]
    if tonnetz:
        # Centred on "no tonal direction" and on one scale, so the circles stay round.
        spread = max(max(float(np.sqrt((columns[i][audible] ** 2).mean())) for i in tonnetz), 1e-9)
        for i in tonnetz:
            scales[i] = (0.0, spread)
    return scales


def display_coords(sources: list[AxisSource], columns: list[np.ndarray], silent: np.ndarray) -> np.ndarray:
    """Scale the three columns for display (see module docstring). Returns (N, 3) float32."""
    out = np.empty((len(columns[0]), 3), dtype=np.float32)
    for i, (c, (centre, spread)) in enumerate(zip(columns, display_scales(sources, columns, silent))):
        out[:, i] = (c - centre) / spread
    return out


# --- ticks in units -----------------------------------------------------------------------

def _nice_step(span: float, target: int = 5) -> float:
    """A step of 1, 2 or 5 × 10^k giving about `target` ticks over `span`."""
    raw = max(span, 1e-12) / target
    mag = 10 ** np.floor(np.log10(raw))
    return float(next((m * mag for m in (1, 2, 5) if m * mag >= raw), 10 * mag))


def _linear(lo: float, hi: float, fmt) -> list[tuple[float, str]]:
    step = _nice_step(hi - lo)
    first = np.ceil(lo / step) * step
    return [(float(v), fmt(float(v), step)) for v in np.arange(first, hi + step * 1e-6, step)]


def _plain(v: float, step: float, unit: str = "", sign: str = "") -> str:
    decimals = max(0, int(np.ceil(-np.log10(step) - 1e-9)))
    text = f"{abs(v) if sign else v:.{decimals}f}".replace("-", "−")   # a real minus: a hyphen is lost on a line
    return f"{sign}{text}{unit}"


def _hz(v: float) -> str:
    return f"{v / 1000:g} kHz" if v >= 1000 else f"{v:g} Hz"


def _clock(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def tonnetz_ticks(index: int) -> list[tuple[float, str]]:
    """Where each pitch class alone lies along a Tonnetz axis (a beat with several lies between
    them), pitch classes at the same place named together ('G F' on the first fifths axis)."""
    from ..features.pitch import TONNETZ_BASIS

    places: dict[float, list[str]] = {}
    for pc in FIFTHS_ORDER:
        places.setdefault(round(float(TONNETZ_BASIS[pc, index]), 3), []).append(PITCH_CLASSES[pc])
    # A place shared by more than four (the thirds' axes) would not read as a tick.
    return sorted((v + 0.0, " ".join(names)) for v, names in places.items() if len(names) <= 4)


def axis_ticks(source: AxisSource, lo: float, hi: float) -> list[tuple[float, str]]:
    """Ticks (stored value, label in units) between stored values `lo` and `hi`, for axes that have
    units (measures and time) and the Tonnetz (pitch classes); none for components and layout axes,
    which have no unit."""
    from ..features.pitch import note_name

    if hi <= lo or source.kind in ("pc", "layout"):
        return []
    if source.kind == "tonnetz":
        return [(v, t) for v, t in tonnetz_ticks(source.index) if lo <= v <= hi]
    if source.kind == "time":
        if source.index:   # fraction of the song
            return [(f, f"{f:.0%}") for f in (0.0, 0.25, 0.5, 0.75, 1.0) if lo <= f <= hi]
        step = next((s for s in (5, 10, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600) if (hi - lo) / s <= 6), 7200)
        first = np.ceil(lo / step) * step
        return [(float(v), _clock(v)) for v in np.arange(first, hi + 1e-6, step)]
    name = source.measure
    if name == "brightness":                                   # stored as log2 Hz
        hz = [m * 10 ** k for k in range(1, 5) for m in (1, 2, 5)]
        ticks = [(float(np.log2(f)), _hz(f)) for f in hz if lo <= np.log2(f) <= hi]
        return ticks if len(ticks) >= 2 else _linear(lo, hi, lambda v, _s: _hz(round(2 ** v, -1)))
    if name == "noisiness":                                    # stored as log10 flatness
        ticks = [(float(k), f"{10.0 ** k:g}") for k in range(-8, 1) if lo <= k <= hi]
        return ticks if len(ticks) >= 2 else _linear(lo, hi, lambda v, _s: f"{10 ** v:.2g}")
    if name == "register":                                     # MIDI numbers, named by note
        step = 12 if hi - lo > 24 else 6 if hi - lo > 9 else 2 if hi - lo > 4 else 1
        first = np.ceil(lo / step) * step
        return [(float(v), note_name(v)) for v in np.arange(first, hi + 1e-6, step)]
    units = {"loudness": (" dB", ""), "loudness_var": (" dB", "±"), "brightness_var": (" oct", "±"),
             "pitch_spread": (" st", "±")}
    unit, sign = units.get(name, ("", ""))
    return _linear(lo, hi, lambda v, step: _plain(v, step, unit, sign))
