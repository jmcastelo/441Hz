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
    out = np.empty(n)
    for i in range(n):
        out[i] = np.sum(padded[i:i + kernel_size, i:i + kernel_size] * kernel)
    out -= out.min()
    return out / max(out.max(), 1e-9)
