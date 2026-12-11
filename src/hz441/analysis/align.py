"""Comparing two songs: cross-similarity and a dynamic-time-warping (DTW) alignment.

Coordinates come from one space, which is already centred on the whole library, so cosine
similarity is measured against the library's average sound (not re-centred on the two songs,
which would exaggerate differences between two similar songs).

If one recording is much longer than the other (e.g. a song against a whole album in one file),
the shorter one is aligned as a *subsequence* of the longer one: DTW finds where it fits best.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .similarity import pool

SUBSEQUENCE_RATIO = 1.8   # length ratio above which the shorter song is searched inside the longer


@dataclass
class Alignment:
    similarity: np.ndarray   # (n, m) cosine similarity, A segments × B segments (pooled)
    times_a: np.ndarray      # (n,) start times of A's (pooled) segments
    times_b: np.ndarray      # (m,) start times of B's (pooled) segments
    path_a: np.ndarray       # (p,) times in A along the alignment path, increasing
    path_b: np.ndarray       # (p,) matching times in B
    distance: float          # mean cost along the path relative to the typical cost (lower = closer)
    subsequence: bool        # True if the shorter song was located inside the longer one

    def b_at(self, t_a: float) -> float | None:
        """Time in B aligned with time `t_a` in A (None outside the aligned stretch)."""
        if not len(self.path_a) or t_a < self.path_a[0] or t_a > self.path_a[-1]:
            return None
        return float(np.interp(t_a, self.path_a, self.path_b))

    def a_at(self, t_b: float) -> float | None:
        if not len(self.path_b) or t_b < self.path_b[0] or t_b > self.path_b[-1]:
            return None
        return float(np.interp(t_b, self.path_b, self.path_a))


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def align(x: np.ndarray, times_x: np.ndarray, y: np.ndarray, times_y: np.ndarray,
          max_segments: int = 1500) -> Alignment:
    """Cross-similarity of A (x) and B (y) and their DTW alignment path, in seconds."""
    import librosa

    x, tx = pool(np.asarray(x, np.float64), times_x, max_segments)
    y, ty = pool(np.asarray(y, np.float64), times_y, max_segments)
    sim = _unit(x) @ _unit(y).T
    # Euclidean distances via |x|² + |y|² - 2 x·y (no (n, m, d) intermediate).
    sq = (x ** 2).sum(1)[:, None] + (y ** 2).sum(1)[None, :] - 2 * x @ y.T
    cost = np.sqrt(np.maximum(sq, 0))
    longer = max(len(x), len(y)) / max(min(len(x), len(y)), 1)
    subseq = longer >= SUBSEQUENCE_RATIO
    if subseq and len(x) > len(y):
        _, wp = librosa.sequence.dtw(C=cost.T, subseq=True)    # B located inside A
        wp = wp[:, ::-1]
    elif subseq:
        _, wp = librosa.sequence.dtw(C=cost, subseq=True)      # A located inside B
    else:
        _, wp = librosa.sequence.dtw(C=cost)
    wp = wp[::-1]                                              # librosa returns it end-first
    path_cost = float(cost[wp[:, 0], wp[:, 1]].mean())
    typical = float(np.median(cost))
    return Alignment(similarity=sim.astype(np.float32), times_a=tx, times_b=ty,
                     path_a=tx[wp[:, 0]], path_b=ty[wp[:, 1]],
                     distance=path_cost / max(typical, 1e-9), subsequence=subseq)
