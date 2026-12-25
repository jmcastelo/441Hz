"""Similarity within and between songs, from embedding coordinates or raw view matrices."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d


def _normalise(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-9)


def self_similarity(x: np.ndarray) -> np.ndarray:
    """Cosine self-similarity (n, n) of a song's segments. Repeated sections show up as
    off-diagonal stripes."""
    z = _normalise(x)
    return z @ z.T


def pooled_similarity(x: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """(k, k) the self-similarity made small: the mean over the segments between two `cuts` (rising, from each to the next) across
    and down. As a cosine is a product, that is the product of the segments' mean directions."""
    z, cuts = _normalise(np.asarray(x, np.float64)), np.asarray(cuts, np.int64)
    mean = np.add.reduceat(z, cuts, axis=0) / np.diff(np.append(cuts, len(z)))[:, None]
    return mean @ mean.T


def cross_similarity(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cosine similarity (n, m) between segments of two songs, centred on their joint mean."""
    mean = np.vstack([x, y]).mean(axis=0, keepdims=True)
    zx, zy = x - mean, y - mean
    zx /= np.maximum(np.linalg.norm(zx, axis=1, keepdims=True), 1e-9)
    zy /= np.maximum(np.linalg.norm(zy, axis=1, keepdims=True), 1e-9)
    return zx @ zy.T


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Moving average along time, to show a trajectory's structure through frame jitter."""
    if window <= 1:
        return x
    return uniform_filter1d(x, size=window, axis=0, mode="nearest")


def speed(x: np.ndarray) -> np.ndarray:
    """Distance moved per segment along a trajectory (n,). Peaks mark changes of section."""
    d = np.linalg.norm(np.diff(x, axis=0), axis=1)
    return np.concatenate([[d[0] if len(d) else 0.0], d])


def novelty(ssm: np.ndarray, kernel_size: int = 16) -> np.ndarray:
    """Foote novelty curve: a checkerboard kernel slid along the self-similarity diagonal.
    Peaks are boundaries between sections."""
    half = kernel_size // 2
    sign = np.ones(kernel_size)
    sign[:half] = -1
    gauss = np.exp(-0.5 * (np.linspace(-1, 1, kernel_size) * 2) ** 2)
    kernel = np.outer(sign, sign) * np.outer(gauss, gauss)
    n = len(ssm)
    padded = np.pad(ssm, half, mode="constant")
    # All kernel-sized windows along the diagonal at once: (n, k, k) view, no copies.
    w = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
    out = np.einsum("iijk,jk->i", w[:n, :n], kernel) if n else np.zeros(0)
    out -= out.min()
    return out / max(out.max(), 1e-9)


def section_boundaries(nov: np.ndarray, times: np.ndarray, min_gap: float = 8.0,
                       prominence: float = 0.12) -> np.ndarray:
    """Times (s) of section boundaries: prominent novelty peaks at least `min_gap` seconds apart."""
    from scipy.signal import find_peaks

    if len(nov) < 3:
        return np.zeros(0)
    seg = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    peaks, _ = find_peaks(nov, prominence=prominence, distance=max(1, int(round(min_gap / max(seg, 1e-3)))))
    return times[peaks]


def pool(x: np.ndarray, times: np.ndarray, max_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Average consecutive rows so at most `max_n` remain (long recordings); times of each group's start."""
    n = len(x)
    factor = int(np.ceil(n / max_n)) if n > max_n else 1
    if factor == 1:
        return x, times
    m = n // factor * factor
    pooled = x[:m].reshape(-1, factor, x.shape[1]).mean(axis=1)
    if m < n:
        pooled = np.vstack([pooled, x[m:].mean(axis=0, keepdims=True)])
    return pooled, times[::factor][:len(pooled)]


def time_grid(times: np.ndarray, end: float, max_bins: int = 1500) -> tuple[np.ndarray, float]:
    """Index of the segment playing in each bin of a uniform time grid over [0, end), and the bin width.

    Lets segment-level matrices (non-uniform beats) be drawn as images with a true time axis.
    """
    bins = int(min(max_bins, max(1, np.ceil(end / 0.25))))  # no finer than 0.25 s
    width = end / bins
    centres = (np.arange(bins) + 0.5) * width
    idx = np.clip(np.searchsorted(times, centres, side="right") - 1, 0, len(times) - 1)
    return idx, width
