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


def transition_counts(emb: Embedding, track_id: int | None = None) -> np.ndarray:
    """(K, K) number of changes from state i to state j (self-loops on the diagonal), for one song
    or the whole library. Transitions into or out of silence (state -1) and across songs are ignored."""
    n = emb.n_states
    if track_id is None:
        s = emb.states
        a, b = s[:-1], s[1:]
        ok = (a >= 0) & (b >= 0)
        ok[emb.offsets[1:-1] - 1] = False          # last segment of a song -> first of the next
    else:
        s = emb.track_states(track_id)
        a, b = s[:-1], s[1:]
        ok = (a >= 0) & (b >= 0)
    return np.bincount(a[ok] * n + b[ok], minlength=n * n).reshape(n, n).astype(float)


def transition_matrix(emb: Embedding, track_id: int | None = None, self_loops: bool = False) -> np.ndarray:
    """Row-normalised state-transition probabilities, for one song or the whole library.

    Transitions into or out of silence (state -1) are ignored.
    """
    t = transition_counts(emb, track_id)
    if not self_loops:
        np.fill_diagonal(t, 0)
    return t / np.maximum(t.sum(axis=1, keepdims=True), 1e-9)


def state_shares(emb: Embedding) -> np.ndarray:
    """(K,) fraction of the library's non-silent time spent in each state."""
    keep = emb.states >= 0
    h = np.bincount(emb.states[keep], weights=emb.durations[keep], minlength=emb.n_states)
    return h / max(h.sum(), 1e-9)


def state_profiles(emb: Embedding, scalars: list[str]) -> np.ndarray:
    """(K, len(scalars)): mean of each scalar measure over each state's segments, as a percentile
    of that measure across the library (0 = lowest, 1 = highest), so measures are comparable."""
    keep = emb.states >= 0
    k = emb.n_states
    out = np.full((k, len(scalars)), np.nan)
    counts = np.bincount(emb.states[keep], minlength=k)
    for j, name in enumerate(scalars):
        v = emb.scalar(name)[keep]
        rank = np.argsort(np.argsort(v)) / max(len(v) - 1, 1)
        out[:, j] = np.bincount(emb.states[keep], weights=rank, minlength=k) / np.maximum(counts, 1)
    out[counts == 0] = np.nan
    return out


def longest_run(emb: Embedding, track_id: int, state: int, then: int | None = None) -> float | None:
    """Start time (s) of the song's longest stretch in `state`; with `then`, of its longest stretch in
    `state` that is directly followed by `then` (None if it never happens)."""
    states = emb.track_states(track_id)
    times = emb.track_times(track_id)
    labels, lengths = run_lengths(states)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    ok = labels == state
    if then is not None:
        ok[:-1] &= labels[1:] == then
        ok[-1] = False
    if not ok.any():
        return None
    i = np.flatnonzero(ok)[np.argmax(lengths[ok])]
    return float(times[starts[i]])


def _runs(emb: Embedding, track_id: int):
    """The song's runs of one state: (state, start time, end time) arrays."""
    rows = emb.rows(track_id)
    states, times, durations = emb.states[rows], emb.times[rows], emb.durations[rows]
    labels, lengths = run_lengths(states)
    first = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)
    last = first + lengths - 1
    return labels, times[first].astype(float), (times[last] + durations[last]).astype(float)


def stretches(emb: Embedding, track_id: int, state: int) -> list[tuple[float, float]]:
    """(start, end) in seconds of every stretch of `state` in the song, in time order."""
    labels, start, end = _runs(emb, track_id)
    return [(float(a), float(b)) for a, b in zip(start[labels == state], end[labels == state])]


def changes(emb: Embedding, track_id: int, a: int, b: int) -> list[tuple[float, float, float]]:
    """(start of the `a` stretch, the change, end of the `b` stretch) for every place where the song
    goes straight from state `a` to state `b`, in time order."""
    labels, start, end = _runs(emb, track_id)
    idx = np.flatnonzero((labels[:-1] == a) & (labels[1:] == b))
    return [(float(start[i]), float(start[i + 1]), float(end[i + 1])) for i in idx]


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
