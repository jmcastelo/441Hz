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


def state_histograms(emb: Embedding, weighted: bool = True) -> np.ndarray:
    """(n_tracks, n_states): every track's state usage at once (rows in `emb.track_ids` order)."""
    owner = np.repeat(np.arange(len(emb.track_ids)), np.diff(emb.offsets))
    keep = emb.states >= 0
    h = np.zeros((len(emb.track_ids), emb.n_states))
    np.add.at(h, (owner[keep], emb.states[keep]), emb.durations[keep] if weighted else 1.0)
    return h / np.maximum(h.sum(axis=1, keepdims=True), 1e-9)


def _js(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon distance (base 2, in [0, 1]) between p (K,) and each row of q (T, K)."""
    m = 0.5 * (p[None, :] + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_p = np.where(p > 0, p * np.log2(p / m), 0).sum(axis=1)
        kl_q = np.where(q > 0, q * np.log2(q / m), 0).sum(axis=1)
    return np.sqrt(np.maximum(0.5 * (kl_p + kl_q), 0))


def similar_songs(emb: Embedding, track_id: int, k: int = 10,
                  histograms: np.ndarray | None = None) -> list[tuple[int, float]]:
    """Songs whose state usage is closest (Jensen-Shannon distance, 0 = identical) to `track_id`'s.

    Pass `histograms` (from `state_histograms`) to reuse them across queries.
    """
    h = state_histograms(emb) if histograms is None else histograms
    i = int(np.flatnonzero(emb.track_ids == track_id)[0])
    d = _js(h[i], h)
    d[i] = np.inf
    order = np.argsort(d)[:k]
    return [(int(emb.track_ids[j]), float(d[j])) for j in order if np.isfinite(d[j])]
