"""3D layouts of a space, for viewing: UMAP, densMAP, PaCMAP and t-SNE.

A layout places every segment of a space in three dimensions so that similar segments lie close.
Its axes have no meaning; how faithful it is to the space is measured (`layout_quality`). Each
shows the library differently (How it works, 3D layouts):

- **UMAP**: the clearest clumps, evenly sized and spaced (umap-learn's 0.6 pipeline);
- **densMAP**: UMAP keeping each region's density, and with it distances (the 0.5 pipeline, which
  kept them best);
- **PaCMAP**: near, mid-near and far pairs: a rounder body with arms;
- **t-SNE** (openTSNE, Barnes–Hut): the finest local structure; `exaggeration` above 1 packs clusters
  tighter (about 4 looks like UMAP), `dof` below 1 splits them into finer islands (above 1, towards
  one crowded ball). dof = 1 has a fast path: any other value takes about twice as long.

**One sample, placed once.** Every layout is fitted on the same sample of audible segments (up to
`SAMPLE`, seed 0), starting from the space's first three components; every other segment is then
placed from its `NEIGHBOURS` nearest sampled segments in the space's coordinates, found once for all
the layouts fitted together (`Placement`): at the inverse-distance-weighted mean of their places
(UMAP, densMAP, PaCMAP: keeps distances best), or at the nearest one's place plus a small jitter
(t-SNE: keeps more neighbours, and no stray segments between its islands).

No Qt here.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors

from ..progress import Progress, report

SAMPLE = 50_000       # segments a layout is fitted on
DIMS = 16             # components a layout is fitted from (fewer if the space has fewer)
NEIGHBOURS = 8        # sampled segments a segment outside the sample is placed from
JITTER = 0.25         # nearest placement: jitter, as a share of the median gap between sampled segments
TSNE_EXAGGERATION = (1.0, 30.0)   # range offered
TSNE_DOF = (0.1, 10.0)
TSNE_THREADED = 2_000  # t-SNE uses all threads from this many points; below, its threads cost more than they save


@dataclass(frozen=True)
class LayoutKind:
    name: str
    label: str
    placement: str     # "mean" or "nearest"
    fit_seconds: float  # fit on SAMPLE segments with the reference's REFERENCE_THREADS (placing on top)
    one_thread: float   # the same on one thread: with fit_seconds, how the fit shrinks with threads
    about: str          # one line for tooltips


LAYOUTS: dict[str, LayoutKind] = {k.name: k for k in (
    LayoutKind("umap", "UMAP", "mean", 7, 36, "the clearest clumps, evenly sized and spaced"),
    LayoutKind("densmap", "densMAP", "mean", 15, 73, "clumps with faithful sizes and distances"),
    LayoutKind("pacmap", "PaCMAP", "mean", 17, 21, "a rounder body with arms"),
    LayoutKind("tsne", "t-SNE", "nearest", 158, 640, "the finest local structure; dof below 1: many islands"),
)}
# Placing a million segments (their neighbours are found once, for all the layouts fitted together):
# seconds with the reference's threads, and on one.
PLACE_SECONDS = (11.0, 40.0)
# The times above were measured on the reference processor of How it works, Cost (Intel Core
# i3-10105, 4 cores, 8 threads): estimates scale them to this computer's threads (`scaled`).
REFERENCE_THREADS = 8


def label(name: str) -> str:
    return LAYOUTS[name].label if name in LAYOUTS else name


def ordered(names) -> list[str]:
    """Known layout names, in registry order, without duplicates."""
    wanted = set(names)
    return [n for n in LAYOUTS if n in wanted]


def scaled(seconds: float, one_thread: float, threads: int) -> float:
    """A time measured with the reference's threads (`seconds`) and on one (`one_thread`), for
    `threads`: Amdahl's law, t = s + p / n, with the serial part s and the parallel part p solved
    from the two measurements (the threads beyond a core's first are folded into p)."""
    p = max(one_thread - seconds, 0.0) / (1 - 1 / REFERENCE_THREADS)
    return one_thread - p + p / max(threads, 1)


def estimate_seconds(names, segments: int, audible: int, tsne_dof: float = 1.0,
                     threads: int | None = None) -> float:
    """Rough time to fit `names` on a space of `segments` (`audible` of them non-silent), on
    `threads` processor threads (this computer's by default), at the reference processor's speed
    per thread."""
    threads = threads or os.cpu_count() or 1
    scale = min(audible, SAMPLE) / SAMPLE
    fit = sum(scaled(LAYOUTS[n].fit_seconds, LAYOUTS[n].one_thread, threads)
              * (1.8 if n == "tsne" and tsne_dof != 1.0 else 1.0) for n in ordered(names))
    rest = max(segments - min(audible, SAMPLE), 0)
    return fit * scale + (scaled(*PLACE_SECONDS, threads) * rest / 1e6 if names else 0.0)


def sample_rows(silent: np.ndarray, n: int = SAMPLE, seed: int = 0) -> np.ndarray:
    """The audible segments layouts are fitted on (all of them, if there are at most `n`)."""
    active = np.flatnonzero(~np.asarray(silent, bool))
    if len(active) <= n:
        return active
    return active[np.sort(np.random.default_rng(seed).choice(len(active), size=n, replace=False))]


def pca_start(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """A starting layout: the first three components, scaled to ±10. A space of two components gets
    a third axis of small noise."""
    start = np.zeros((len(x), 3))
    d = min(3, x.shape[1])
    start[:, :d] = x[:, :d]
    peak = np.abs(start[:, :d]).max() if len(x) else 0.0
    start *= 10.0 / peak if peak > 0 else 1.0
    if d < 3:
        start[:, d:] = np.random.default_rng(seed).normal(0.0, 0.01, (len(x), 3 - d))
    return start


class Placement:
    """The segments outside the sample, each with its nearest sampled segments (found once)."""

    def __init__(self, x: np.ndarray, rows: np.ndarray, progress: Progress | None = None):
        self.n, self.rows = len(x), np.asarray(rows)
        self.rest = np.setdiff1d(np.arange(self.n), self.rows)
        k = min(NEIGHBOURS, len(self.rows))
        self.index = np.zeros((len(self.rest), k), np.int64)
        self.weights = np.zeros((len(self.rest), k), np.float32)
        if not len(self.rest):
            return
        nn = NearestNeighbors(n_neighbors=k, n_jobs=-1).fit(x[self.rows])
        step = 50_000
        for start in range(0, len(self.rest), step):
            chunk = self.rest[start:start + step]
            dist, idx = nn.kneighbors(x[chunk])
            w = 1.0 / np.maximum(dist, 1e-6)
            self.index[start:start + step] = idx
            self.weights[start:start + step] = w / w.sum(axis=1, keepdims=True)
            report(progress, "Layouts: finding where the other segments go", min(start + step, len(self.rest)),
                   len(self.rest))

    def place(self, fitted: np.ndarray, how: str, seed: int = 0) -> np.ndarray:
        """(N, 3): the sample at its fitted places, every other segment placed from them."""
        out = np.empty((self.n, 3), np.float32)
        out[self.rows] = fitted
        if not len(self.rest):
            return out
        if how == "nearest":
            gap = NearestNeighbors(n_neighbors=2).fit(fitted).kneighbors(fitted)[0][:, 1] if len(fitted) > 1 \
                else np.zeros(1)
            sd = JITTER * float(np.median(gap))
            noise = np.random.default_rng(seed).normal(0.0, sd, (len(self.rest), 3))
            out[self.rest] = fitted[self.index[:, 0]] + noise
        else:
            out[self.rest] = np.einsum("nk,nkd->nd", self.weights, fitted[self.index])
        return out


# --- the fits: (sample coordinates, start, options) -> (n, 3) ----------------------------------

def _umap(x, start, options, density):
    import umap  # imported lazily: pulls in numba and compiles on first use

    # No random_state: fixing it forces UMAP single-threaded, and layouts needn't be reproducible.
    reducer = umap.UMAP(n_components=3, n_neighbors=min(30, len(x) - 1), min_dist=0.1, init=start,
                        densmap=density, compatibility_layout=density, n_jobs=-1)
    return reducer.fit(x).embedding_, {"pipeline": "0.5" if density else "0.6", "n_neighbors": 30, "min_dist": 0.1}


def _pacmap(x, start, options):
    import pacmap

    logging.getLogger("pacmap").setLevel(logging.ERROR)   # its notes on 3D and on the search are expected
    n_neighbors = min(10, len(x) - 2)
    reducer = pacmap.PaCMAP(n_components=3, n_neighbors=n_neighbors, MN_ratio=0.5, FP_ratio=2.0, apply_pca=False)
    return reducer.fit_transform(x, init=start), {"n_neighbors": n_neighbors, "MN_ratio": 0.5, "FP_ratio": 2.0}


def _tsne(x, start, options):
    from openTSNE import TSNE

    exaggeration = float(np.clip(options.get("tsne_exaggeration", 1.0), *TSNE_EXAGGERATION))
    dof = float(np.clip(options.get("tsne_dof", 1.0), *TSNE_DOF))
    perplexity = float(min(30.0, max((len(x) - 1) / 3.0, 1.0)))
    init = start / max(float(start[:, 0].std()), 1e-12) * 1e-4      # openTSNE's convention for a start
    tsne = TSNE(n_components=3, perplexity=perplexity, exaggeration=exaggeration, dof=dof,
                negative_gradient_method="bh", initialization=init, random_state=options.get("seed", 0),
                n_jobs=-1 if len(x) >= TSNE_THREADED else 1)
    return np.asarray(tsne.fit(x)), {"exaggeration": exaggeration, "dof": dof, "perplexity": perplexity}


_FITS = {
    "umap": lambda x, s, o: _umap(x, s, o, density=False),
    "densmap": lambda x, s, o: _umap(x, s, o, density=True),
    "pacmap": _pacmap,
    "tsne": _tsne,
}


def fit_layouts(emb, names, tsne_exaggeration: float = 1.0, tsne_dof: float = 1.0, sample: int = SAMPLE,
                seed: int = 0, progress: Progress | None = None) -> list[str]:
    """Fit the named layouts of a space (in place: `emb.layouts`, `emb.settings['layouts']`), on one
    sample, the other segments placed once for all. Returns the names fitted."""
    names = ordered(names)
    if not names:
        return []
    x = np.ascontiguousarray(emb.coords[:, :min(DIMS, emb.coords.shape[1])], dtype=np.float32)
    rows = sample_rows(emb.silent, sample, seed)
    if len(rows) < 5:
        raise ValueError("too few audible segments for a layout")
    start = pca_start(x[rows], seed)
    placement = Placement(x, rows, progress)
    active = np.flatnonzero(~emb.silent)
    options = {"tsne_exaggeration": tsne_exaggeration, "tsne_dof": tsne_dof, "seed": seed}
    settings = emb.settings.setdefault("layouts", {})
    for name in names:
        kind = LAYOUTS[name]
        report(progress, f"Layouts: fitting {kind.label}", 0, 0)
        t = time.monotonic()
        fitted, params = _FITS[name](x[rows], start, options)
        out = placement.place(np.asarray(fitted, np.float32), kind.placement, seed)
        emb.layouts[name] = out - np.median(out[active], axis=0)
        settings[name] = {"dims": int(x.shape[1]), "sample": int(len(rows)), "start": "pca",
                          "placement": kind.placement, **params, "seconds": round(time.monotonic() - t, 1)}
    return names
