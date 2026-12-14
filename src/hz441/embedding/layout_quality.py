"""How faithfully a 3D layout shows a space: neighbours kept and distances kept.

A layout (the first three components, or a 3D layout: UMAP, densMAP, PaCMAP, t-SNE) is compared with the space's full coordinates
(all its components) on samples of audible beats:

- **neighbours kept**: of each beat's `K` nearest beats in the full space, the share that are also
  among its `K` nearest in the layout. Measured within a fixed reference sample (`REFERENCE` beats),
  so that "nearest" means the same at any library size: among a million beats, the 10 nearest are
  far finer neighbours than among forty thousand.
- **ρ**: the Spearman correlation between full-space and layout distances, over all pairs of
  `PAIRS` beats; **ρ far**: the same over the far half of those pairs (does the large-scale
  arrangement hold?).

The layout is measured as shown (display coordinates, `axes.display_coords`): a 3D layout's axes
are scaled each on its own. Silent beats are left out, as from fitting and searches.

No Qt here.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

from .axes import AxisSource, display_coords

K = 10              # neighbours compared per beat
REFERENCE = 20_000  # beats among which neighbours are found
QUERIES = 2_000     # beats whose neighbours are compared
PAIRS = 2_000       # beats whose pairwise distances are compared (about 2 million pairs)


SEED = 20_241   # not 0: fits draw their samples with seed 0, and a reference drawn the same way would
                # be the very beats a layout was fitted on (exactly so for equal sizes), not the ones
                # placed afterwards, which flatters it


def layout_quality(full: np.ndarray, layout: np.ndarray, silent: np.ndarray | None = None,
                   seed: int = SEED) -> dict[str, float]:
    """{'neighbours', 'rho', 'rho_far', 'beats'} of `layout` (N, 3) against `full` (N, k)."""
    rows = np.arange(len(full)) if silent is None else np.flatnonzero(~np.asarray(silent, bool))
    rng = np.random.default_rng(seed)
    if len(rows) > REFERENCE:
        rows = np.sort(rng.choice(rows, REFERENCE, replace=False))
    x = np.asarray(full[rows], np.float64)
    y = np.asarray(layout[rows], np.float64)
    n = len(rows)
    out = {"neighbours": float("nan"), "rho": float("nan"), "rho_far": float("nan"), "beats": int(n)}
    if n < 3:
        return out

    k = min(K, n - 1)
    q = rng.choice(n, min(QUERIES, n), replace=False)
    near_x = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x[q], return_distance=False)
    near_y = NearestNeighbors(n_neighbors=k + 1).fit(y).kneighbors(y[q], return_distance=False)
    kept = [len((set(a) - {i}) & (set(b) - {i})) / k for i, a, b in zip(q, near_x, near_y)]
    out["neighbours"] = float(np.mean(kept))

    p = rng.choice(n, min(PAIRS, n), replace=False)
    dx, dy = pdist(x[p]), pdist(y[p])
    out["rho"] = _spearman(dx, dy)
    far = dx > np.median(dx)
    out["rho_far"] = _spearman(dx[far], dy[far])
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def measure_layouts(emb, names=None) -> dict[str, dict[str, float]]:
    """The measures of a space's stored layouts, as the 3D view shows them: 'pca' (PC1–3, if the
    space has three components) and each 3D layout (`emb.layouts`; only `names` if given)."""
    out = {}
    layouts = []
    if emb.coords.shape[1] >= 3 and (names is None or "pca" in names):
        layouts.append(("pca", [AxisSource.pc(emb.name, i) for i in range(3)], emb.coords[:, :3]))
    for name, y in emb.layouts.items():
        if names is None or name in names:
            layouts.append((name, [AxisSource.of_layout(emb.name, name, i) for i in range(3)], y))
    for key, sources, cols in layouts:
        shown = display_coords(sources, [cols[:, i] for i in range(3)], emb.silent)
        out[key] = {name: (round(v, 4) if isinstance(v, float) else v)
                    for name, v in layout_quality(emb.coords, shown, emb.silent).items()}
    return out


def describe(quality: dict | None) -> str:
    """'neighbours kept 16 % · distances ρ 0.65, far 0.47' ('' without measures)."""
    if not quality or not np.isfinite(quality.get("neighbours", np.nan)):
        return ""
    return (f"neighbours kept {100 * quality['neighbours']:.0f} % · distances ρ {quality['rho']:.2f}, "
            f"far {quality['rho_far']:.2f}")
