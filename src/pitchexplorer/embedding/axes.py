"""Display axes: each of X, Y, Z can come from any source describing the same segments.

Sources: a scalar measure (loudness, brightness, ...), a principal component of any space, or a
UMAP axis of any space. All spaces fitted on the same tracks have the same rows, so mixing
sources keeps every trajectory consistent ("aligned" embeddings, see Embedding.aligned_with).

Scaling: when all three axes are components of one space, they share one scale, so the picture
keeps the true proportions between components. Otherwise every axis is centred and scaled
on its own (robustly: median and MAD over non-silent segments), because loudness in dB and a
dimensionless component cannot share a unit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .measures import MEASURES
from .model import Embedding


@dataclass(frozen=True)
class AxisSource:
    kind: str           # "measure", "pc" or "umap"
    space: str = ""     # for "pc" and "umap"
    index: int = 0      # component (0-based) or UMAP axis
    measure: str = ""   # for "measure"

    @classmethod
    def pc(cls, space: str, index: int) -> AxisSource:
        return cls("pc", space=space, index=index)

    @classmethod
    def umap(cls, space: str, index: int) -> AxisSource:
        return cls("umap", space=space, index=index)

    @classmethod
    def of_measure(cls, name: str) -> AxisSource:
        return cls("measure", measure=name)

    def key(self) -> str:
        """Stable text form, for saving the choice between sessions."""
        return f"measure:{self.measure}" if self.kind == "measure" else f"{self.kind}:{self.space}:{self.index}"

    @classmethod
    def from_key(cls, key: str) -> AxisSource | None:
        parts = str(key).split(":")
        try:
            if parts[0] == "measure" and parts[1] in MEASURES:
                return cls.of_measure(parts[1])
            if parts[0] in ("pc", "umap"):
                return cls(parts[0], space=parts[1], index=int(parts[2]))
        except (IndexError, ValueError):
            pass
        return None

    def short(self) -> str:
        """Axis caption: 'PC2', 'UMAP 1', 'Loudness (dB)'."""
        if self.kind == "measure":
            return MEASURES[self.measure].label
        return f"PC{self.index + 1}" if self.kind == "pc" else f"UMAP {self.index + 1}"


def describe(source: AxisSource, emb: Embedding | None) -> str:
    """Readable description, e.g. 'PC2 · loudness (11%)' for a component of `emb`."""
    if source.kind == "measure":
        return source.short()
    if source.kind == "umap" or emb is None:
        return source.short()
    k = source.index
    return f"PC{k + 1} · {emb.component_label(k)} ({emb.explained_variance_ratio[k]:.0%})"


def values(source: AxisSource, get: Callable[[str], Embedding], base: Embedding) -> np.ndarray:
    """Per-segment values (N,) of a source, in `base`'s row order.

    `get(name)` returns the embedding of a space; it must be aligned with `base`.
    """
    if source.kind == "measure":
        return base.scalar(source.measure)
    emb = base if source.space == base.name else get(source.space)
    if not emb.aligned_with(base):
        raise ValueError(f"space '{source.space}' is out of date (different tracks); update the library")
    if source.kind == "pc":
        return emb.coords[:, source.index]
    if emb.umap is None:
        raise ValueError(f"space '{source.space}' has no UMAP projection")
    return emb.umap[:, source.index]


def _robust(v: np.ndarray) -> tuple[float, float]:
    centre = float(np.median(v))
    spread = 1.4826 * float(np.median(np.abs(v - centre)))
    if spread <= 1e-9:
        spread = float(v.std())
    return centre, max(spread, 1e-9)


def display_coords(sources: list[AxisSource], columns: list[np.ndarray], silent: np.ndarray) -> np.ndarray:
    """Scale the three columns for display (see module docstring). Returns (N, 3) float32."""
    audible = ~silent if (~silent).any() else np.ones_like(silent)
    out = np.empty((len(columns[0]), 3), dtype=np.float32)
    one_space_pcs = all(s.kind == "pc" for s in sources) and len({s.space for s in sources}) == 1
    if one_space_pcs:
        # PCs are centred already; one common unit: the spread of the most varied chosen component.
        spread = max(float(c[audible].std()) for c in columns)
        for i, c in enumerate(columns):
            out[:, i] = c / max(spread, 1e-9)
    else:
        for i, c in enumerate(columns):
            centre, spread = _robust(c[audible])
            out[:, i] = (c - centre) / spread
    return out
