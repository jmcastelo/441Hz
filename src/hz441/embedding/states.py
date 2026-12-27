"""Sound states: the kinds of sound that all the songs of a space share. Fitting them, giving them to beats that were not there
when they were fitted, and carrying them over when the space is fitted again.

Three models: k-means (a beat is of the state whose centre is nearest), a Gaussian mixture ("gmm": it also says how sure that is) and
a "sticky" hidden Markov model ("hmm": a mixture whose beats like to stay in their state). `state_centers` holds the centres of any
of them; the mixtures also need their `state_weights` and `state_covariances` to be used again.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky

from ..progress import Progress, report
from .model import Embedding, _sample_rows

SAMPLE = 200_000        # beats a mixture is fitted on
STEP = 100_000          # beats sorted at a time
RIDGE = 1e-4            # added to the variances of a mixture's states
GAIN = 0.01             # carried over, the centres go on moving while each step brings the new songs at least this much nearer to them
MAX_STEPS = 20


# --- fitting ------------------------------------------------------------------------------------------------

def fit_states(emb: Embedding, n_states: int = 64, method: str = "kmeans", sample: int = SAMPLE,
               seed: int = 0, p_stay: float = 0.9, progress: Progress | None = None) -> Embedding:
    """Cluster the non-silent segments into a shared vocabulary of sound states (in place).

    kmeans: fast, hard assignments. gmm: full-covariance Gaussian mixture fitted on a sample;
    every segment also gets the probability of its state (`state_confidence`).
    hmm: "sticky" hidden Markov model: GMM emissions, and each beat stays in the same state with
    probability `p_stay` (else moves to any other). Decoded with Viterbi per run of non-silent
    segments, so timelines don't flicker beat to beat; `state_transitions` holds how often each
    state was followed by each other one.
    """
    active = np.flatnonzero(~emb.silent)
    x = emb.coords[active]
    n_states = max(1, min(n_states, len(x)))
    report(progress, f"States ({method})", 0, 0)
    if method == "kmeans":
        km = MiniBatchKMeans(n_clusters=n_states, random_state=seed, batch_size=4096, n_init=3,
                             max_no_improvement=20)
        labels = km.fit_predict(x)
        order = _by_population(labels, n_states)
        _store_centers(emb, active, np.argsort(order)[labels], km.cluster_centers_[order])
    elif method in ("gmm", "hmm"):
        rows = _sample_rows(len(x), sample, np.random.default_rng(seed))
        mixture = GaussianMixture(n_components=n_states, covariance_type="full", reg_covar=RIDGE, max_iter=200,
                                  random_state=seed).fit(x[rows])
        labels, confidence = _sort(mixture, emb, active, method, p_stay, progress)
        order = _by_population(labels, n_states)
        _store_mixture(emb, active, np.argsort(order)[labels], confidence, mixture, order, method)
    else:
        raise ValueError(f"unknown state model {method!r}; use 'kmeans', 'gmm' or 'hmm'")
    _describe(emb, method, n_states, p_stay)
    return emb


def suggest_n_states(emb: Embedding, candidates: Sequence[int] = (8, 16, 24, 32, 48, 64, 96, 128),
                     sample: int = 30_000, seed: int = 0,
                     progress: Progress | None = None) -> list[tuple[int, float]]:
    """BIC of a full-covariance GMM for each candidate number of states (lower is better)."""
    x = emb.coords[~emb.silent]
    x = x[_sample_rows(len(x), sample, np.random.default_rng(seed))]
    out = []
    usable = [c for c in candidates if c < len(x) // 10]
    for i, n in enumerate(usable):
        gmm = GaussianMixture(n_components=n, covariance_type="full", reg_covar=RIDGE, max_iter=100,
                              random_state=seed).fit(x)
        out.append((n, float(gmm.bic(x))))
        report(progress, "Suggesting states (BIC)", i + 1, len(usable))
    return out


def _by_population(labels: np.ndarray, n: int) -> np.ndarray:
    """The states in the order of how many beats they have: state 0 becomes the most common sound."""
    return np.argsort(-np.bincount(labels, minlength=n))


# --- beats that were not there ------------------------------------------------------------------------------

def can_assign(space: Embedding) -> bool:
    """Whether the states of this space can be given to other beats. (Mixtures saved before December 2026 cannot.)"""
    return space.states is None or space.settings.get("state_model") == "kmeans" or space.state_covariances is not None


def assign_states(space: Embedding, emb: Embedding) -> None:
    """Give the beats of `emb`, which lie in the same space, the states that `space` was fitted with (in place)."""
    if space.states is None:
        return
    if not can_assign(space):
        raise ValueError(f"the states of '{space.name}' were saved without what other beats need")
    active, method = np.flatnonzero(~emb.silent), space.settings["state_model"]
    if method == "kmeans":
        _store_centers(emb, active, _nearest(emb.coords[active], space.state_centers)[0], space.state_centers)
        return
    mixture = _mixture(space.state_weights, space.state_centers, space.state_covariances)
    labels, confidence = _sort(mixture, emb, active, method, space.settings.get("p_stay", 0.9), None)
    _store_mixture(emb, active, labels, confidence, mixture, np.arange(space.n_states), method)


# --- fitting again ------------------------------------------------------------------------------------------

def carry_states(emb: Embedding, old: Embedding, sample: int = SAMPLE, seed: int = 0, progress: Progress | None = None) -> Embedding:
    """States for a space that was fitted again, which go on from those it had (`old`), in place: each is again where the beats are
    that had it, under the same number. So most beats keep their state, and its colour, where a fit from nothing would give them all
    another. The states then move a little for the songs that `old` was not fitted on, as far as that serves them."""
    method, n = old.settings["state_model"], old.n_states
    active = np.flatnonzero(~emb.silent)
    before, new = _states_before(emb, old)
    x, before, new = emb.coords[active], before[active], new[active]
    report(progress, f"States ({method}): going on from those there were", 0, 0)
    if method == "kmeans":
        labels, centers = _move(x, _centers_of(x, before, n), new)
        _store_centers(emb, active, labels, centers)
    else:
        rows = _sample_rows(len(x), sample, np.random.default_rng(seed))
        mixture = _mixture_of(x[rows], before[rows], n)
        if new.any():
            mixture = _one_step(mixture, x[rows])
        p_stay = old.settings.get("p_stay", 0.9)
        labels, confidence = _sort(mixture, emb, active, method, p_stay, progress)
        _store_mixture(emb, active, labels, confidence, mixture, np.arange(n), method)
    _describe(emb, method, n, old.settings.get("p_stay", 0.9))
    return emb


def _states_before(emb: Embedding, old: Embedding) -> tuple[np.ndarray, np.ndarray]:
    """The state that each beat had, -1 for none, and which beats are of songs that `old` was not fitted on."""
    before, new = np.full(emb.n_segments, -1, np.int64), np.ones(emb.n_segments, bool)
    for t in emb.track_ids:
        rows = emb.rows(t)
        if t in old and len(states := old.track_states(t)) == rows.stop - rows.start:
            before[rows] = states
            new[rows] = old.is_placed(t)
    return before, new


def _centers_of(x: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    """The mean of each state's beats. A state that has lost all of its beats goes to the one that is farthest from any other."""
    known = labels >= 0
    counts = np.bincount(labels[known], minlength=n)
    centers = np.stack([np.bincount(labels[known], x[known, j], n) for j in range(x.shape[1])], axis=1) / np.maximum(counts, 1)[:, None]
    empty = np.flatnonzero(counts == 0)
    if len(empty) and len(empty) < n:
        far = _nearest(x, centers[counts > 0])[1]
        for s in empty:
            centers[s] = x[np.argmax(far)]
            far = np.minimum(far, ((x - centers[s]) ** 2).sum(axis=1))
    return centers


def _move(x: np.ndarray, centers: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """k-means from these centres, as long as a step brings the `new` beats clearly nearer to their centres."""
    labels, far = _nearest(x, centers)
    for _ in range(MAX_STEPS if new.any() else 0):
        moved = _centers_of(x, labels, len(centers))
        again, nearer = _nearest(x, moved)
        if nearer[new].mean() > (1 - GAIN) * far[new].mean():
            break
        labels, far, centers = again, nearer, moved
    return labels, centers


def _mixture_of(x: np.ndarray, labels: np.ndarray, n: int) -> GaussianMixture:
    """The mixture whose states hold the beats with these labels. A state with too few to have a shape of its own takes the one that
    the others have on average."""
    d = x.shape[1]
    centers = _centers_of(x, labels, n).astype(np.float64)
    counts = np.bincount(labels[labels >= 0], minlength=n)
    shapes, enough = np.zeros((n, d, d)), counts > 2 * d
    for s in np.flatnonzero(enough):
        z = x[labels == s] - centers[s]
        shapes[s] = z.T @ z / len(z)
    known = labels >= 0
    z = x[known] - centers[labels[known]]
    shapes[~enough] = z.T @ z / max(len(z), 1)
    shapes += RIDGE * np.eye(d)
    weights = np.maximum(counts, 1.0)
    return _mixture(weights / weights.sum(), centers, shapes)


def _one_step(mixture: GaussianMixture, x: np.ndarray) -> GaussianMixture:
    """One step of expectation and maximisation from here."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianMixture(n_components=len(mixture.weights_), covariance_type="full", reg_covar=RIDGE, max_iter=1,
                               weights_init=mixture.weights_, means_init=mixture.means_,
                               precisions_init=np.linalg.inv(mixture.covariances_)).fit(x)


# --- sorting beats into states ------------------------------------------------------------------------------

def _nearest(x: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest centre of each beat, and the square of how far it is."""
    centers = np.asarray(centers, x.dtype)
    labels, far = np.empty(len(x), np.int64), np.empty(len(x), np.float32)
    square = (centers ** 2).sum(axis=1)
    for a in range(0, len(x), STEP):
        part = x[a:a + STEP]
        d = (part ** 2).sum(axis=1)[:, None] + square - 2 * part @ centers.T
        labels[a:a + STEP] = d.argmin(axis=1)
        far[a:a + STEP] = np.maximum(d.min(axis=1), 0.0)
    return labels, far


def _mixture(weights: np.ndarray, centers: np.ndarray, covariances: np.ndarray) -> GaussianMixture:
    """A mixture as if it had been fitted."""
    m = GaussianMixture(n_components=len(weights), covariance_type="full")
    m.weights_, m.means_, m.covariances_ = (np.asarray(v, np.float64) for v in (weights, centers, covariances))
    m.precisions_cholesky_ = _compute_precision_cholesky(m.covariances_, "full")
    return m


def _sort(mixture: GaussianMixture, emb: Embedding, active: np.ndarray, method: str, p_stay: float,
          progress: Progress | None) -> tuple[np.ndarray, np.ndarray]:
    """The state of each of these beats, and its probability."""
    x = emb.coords[active]
    labels, confidence = np.empty(len(x), np.int64), np.empty(len(x), np.float32)
    if method == "gmm":
        for a in range(0, len(x), STEP):
            p = mixture.predict_proba(x[a:a + STEP])
            labels[a:a + STEP], confidence[a:a + STEP] = p.argmax(axis=1), p.max(axis=1)
            report(progress, "States (gmm): assigning", min(a + STEP, len(x)), len(x))
        return labels, confidence
    a = 0
    for i, n in enumerate(_runs(emb, active)):
        ll = mixture._estimate_weighted_log_prob(x[a:a + n])        # (n, K) log p(x, state)
        labels[a:a + n], confidence[a:a + n] = _sticky_decode(ll, p_stay)
        a += n
        if i % 20 == 0:
            report(progress, "States (hmm): decoding", a, len(x))
    return labels, confidence


def _runs(emb: Embedding, active: np.ndarray) -> np.ndarray:
    """Lengths of the runs of consecutive non-silent segments within tracks (they partition `active`)."""
    if not len(active):
        return np.zeros(0, np.int64)
    start = np.ones(len(active), dtype=bool)
    start[1:] = np.diff(active) != 1
    start |= np.isin(active, emb.offsets[:-1])
    return np.diff(np.append(np.flatnonzero(start), len(active)))


def _sticky_decode(loglik: np.ndarray, p_stay: float) -> tuple[np.ndarray, np.ndarray]:
    """Most likely state path and its posterior probabilities under a sticky Markov chain.

    Transitions: stay with probability `p_stay`, else move to any other state uniformly. With
    that structure every step costs O(K) instead of O(K²) (numba-compiled, see _sticky.py).
    """
    from ._sticky import decode

    k = loglik.shape[1]
    log_stay = np.log(p_stay)
    log_move = np.log((1 - p_stay) / max(k - 1, 1))
    return decode(np.ascontiguousarray(loglik, dtype=np.float64), log_stay, log_move)


def _transitions(emb: Embedding, active: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    """How often each state is followed by each other one, counted from the timelines."""
    counts = np.zeros((n, n))
    within = np.ones(max(len(labels) - 1, 0), dtype=bool)
    within[np.cumsum(_runs(emb, active))[:-1] - 1] = False          # no transitions across runs
    np.add.at(counts, (labels[:-1][within], labels[1:][within]), 1)
    np.fill_diagonal(counts, 0)
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)


# --- in the space -------------------------------------------------------------------------------------------

def _store_centers(emb: Embedding, active: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> None:
    emb.states = np.full(emb.n_segments, -1, dtype=np.int32)
    emb.states[active] = labels
    emb.state_centers = np.asarray(centers, np.float32)
    emb.state_confidence = emb.state_transitions = emb.state_weights = emb.state_covariances = None


def _store_mixture(emb: Embedding, active: np.ndarray, labels: np.ndarray, confidence: np.ndarray, mixture: GaussianMixture,
                   order: np.ndarray, method: str) -> None:
    """`order`: which of the mixture's states is each of the space's."""
    _store_centers(emb, active, labels, mixture.means_[order])
    emb.state_confidence = np.zeros(emb.n_segments, dtype=np.float32)
    emb.state_confidence[active] = confidence
    emb.state_weights, emb.state_covariances = mixture.weights_[order], mixture.covariances_[order]
    if method == "hmm":
        emb.state_transitions = _transitions(emb, active, labels, len(order)).astype(np.float32)


def _describe(emb: Embedding, method: str, n: int, p_stay: float) -> None:
    emb.settings.update(state_model=method, n_states=int(n))
    if method == "hmm":
        emb.settings.update(p_stay=float(p_stay))


__all__ = ["assign_states", "can_assign", "carry_states", "fit_states", "suggest_n_states"]
