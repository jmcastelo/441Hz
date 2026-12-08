"""Songs as sequences of shared sound states (see embedding.fit_states)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon

from ..embedding.model import Embedding


def state_histogram(emb: Embedding, track_id: int, weighted: bool = True) -> np.ndarray:
    """Fraction of the song's non-silent part (by time if `weighted`, else by segment count)
    spent in each state."""
    states = emb.track_states(track_id)
    keep = states >= 0
    weights = emb.durations[emb.rows(track_id)][keep] if weighted else None
    h = np.bincount(states[keep], weights=weights, minlength=emb.n_states).astype(float)
    return h / max(h.sum(), 1e-9)


def transition_matrix(emb: Embedding, track_id: int | None = None, self_loops: bool = False) -> np.ndarray:
    """Row-normalised state-transition probabilities, for one song or the whole library.

    Transitions into or out of silence (state -1) are ignored.
    """
    n = emb.n_states
    t = np.zeros((n, n))
    track_ids = emb.track_ids if track_id is None else [track_id]
    for tid in track_ids:
        s = emb.track_states(tid)
        a, b = s[:-1], s[1:]
        ok = (a >= 0) & (b >= 0)
        np.add.at(t, (a[ok], b[ok]), 1)
    if not self_loops:
        np.fill_diagonal(t, 0)
    return t / np.maximum(t.sum(axis=1, keepdims=True), 1e-9)


def run_lengths(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(state, length) of each run of identical consecutive states (-1 = silence)."""
    if len(states) == 0:
        return np.array([], int), np.array([], int)
    change = np.flatnonzero(np.diff(states)) + 1
    starts = np.concatenate([[0], change])
    lengths = np.diff(np.concatenate([starts, [len(states)]]))
    return states[starts], lengths


def similar_songs(emb: Embedding, track_id: int, k: int = 10) -> list[tuple[int, float]]:
    """Songs whose state usage is closest (Jensen-Shannon distance) to `track_id`'s."""
    ref = state_histogram(emb, track_id)
    scores = []
    for tid in emb.track_ids:
        if tid == track_id:
            continue
        scores.append((int(tid), float(jensenshannon(ref, state_histogram(emb, int(tid))))))
    scores.sort(key=lambda s: s[1])
    return scores[:k]
