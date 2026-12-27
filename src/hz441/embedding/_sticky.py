"""Numba kernels for the sticky HMM (see states._sticky_decode).

Transitions: stay with log-probability `log_stay`, move to any *other* state with `log_move`.
Because every off-diagonal entry is equal, the best (or total) predecessor of state j is either
j itself or the best (total) over all states except j, so each step is O(K), not O(K²).
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _logsumexp(v):
    m = v.max()
    if not np.isfinite(m):
        return m
    return m + np.log(np.exp(v - m).sum())


@njit(cache=True)
def _log_excluding(total, a):
    """log(sum_i exp(v_i) - exp(a)) given total = logsumexp(v) and a = one of the v_i."""
    if a >= total:
        return -np.inf
    return total + np.log1p(-np.exp(a - total))


@njit(cache=True)
def decode(loglik, log_stay, log_move):
    n, k = loglik.shape
    path = np.empty(n, dtype=np.int64)
    conf = np.empty(n, dtype=np.float32)
    if n == 0:
        return path, conf
    # --- Viterbi ---
    back = np.empty((n, k), dtype=np.int64)
    delta = loglik[0] - np.log(k)
    for t in range(1, n):
        best = np.argmax(delta)
        second = -1
        for j in range(k):
            if j != best and (second < 0 or delta[j] > delta[second]):
                second = j
        new = np.empty(k)
        for j in range(k):
            src = best if best != j else second
            stay = delta[j] + log_stay
            move = delta[src] + log_move if src >= 0 else -np.inf
            if stay >= move:
                new[j] = stay + loglik[t, j]
                back[t, j] = j
            else:
                new[j] = move + loglik[t, j]
                back[t, j] = src
        delta = new
    path[n - 1] = np.argmax(delta)
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    # --- forward-backward posteriors, for the confidence of the chosen state ---
    alpha = np.empty((n, k))
    alpha[0] = loglik[0] - np.log(k)
    for t in range(1, n):
        total = _logsumexp(alpha[t - 1])
        for j in range(k):
            a = alpha[t - 1, j]
            alpha[t, j] = loglik[t, j] + np.logaddexp(a + log_stay, _log_excluding(total, a) + log_move)
    beta = np.zeros((n, k))
    for t in range(n - 2, -1, -1):
        w = loglik[t + 1] + beta[t + 1]
        total = _logsumexp(w)
        for i in range(k):
            beta[t, i] = np.logaddexp(w[i] + log_stay, _log_excluding(total, w[i]) + log_move)
    for t in range(n):
        g = alpha[t] + beta[t]
        conf[t] = np.exp(g[path[t]] - _logsumexp(g))
    return path, conf
