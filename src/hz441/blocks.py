"""The nine blocks of measures, each on its own: what walks judge their jumps on.

A space weighs its measures by *blocks* (`embedding.measures`: spectrum, harmony, pitch, bass,
timbre, dynamics, register, percussion, modulation) and mixes them in one PCA. Walks instead keep
the blocks apart, so that a jump can be judged on a weighted choice of them (`walk.py`):

- each block's columns, for the selection's beats, are read from the feature files, standardised
  over the audible beats and reduced by PCA to at most `DIMENSIONS` (94 dimensions in all);
- each block's **scale** ν is the median distance between two random audible beats in it, so
  that dividing a block's distances by it puts every block on one ruler.

A space chooses which blocks judge (`space_blocks`: the blocks its measures belong to; a context
space its source's), and *Present* (`present`) is those blocks at 1 with the percussion block
raised to keep the share of the weight it has in the space of every measure (2.5 against 1 for
each of the other eight: the weights that rank jumps most like the walks before blocks, which
added the percussive measures to a space's coordinates at a quarter of their variance).

Starting points for other walks (`SCORES`, New ideas §17.8.4; `score_weights`): *The space's
blocks* (each at 1), *Full Spectrum* (all nine at 1), *Rhythm Lock* (percussion, a little dynamics,
a floor of spectrum and harmony so the joins stay musical), *Harmonic Lock* (harmony, pitch and bass
sharing one weight, register), *Timbral Drift* (spectrum and timbre, some dynamics) and *Dynamic
Pulse* (dynamics, percussion, modulation). Weights are relative: only their ratios matter.

A junction's **seam** (`Blocks.seam`, New ideas §17.10) is a fixed ruler beside the score, the same
whatever the weights: the step from the last beat played to the first beat landed, each block's
distance over its median **step** within songs (the distance between consecutive audible beats of a
song), the nine averaged at equal weight, as a mid-rank percentile among the same quantity over
every pair of consecutive audible beats within the selection's songs (`seam_reference`). 50 is a
change as ordinary as a song's from one beat to the next; 0 smaller than any; 100 larger than any.

Reading and reducing takes about 2 s for 90 000 beats on one core (6–7 s for 300 000); the
blocks of a selection are kept by the project (`Project.walk_blocks`). No Qt here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .embedding.measures import MEASURES, measure_values

BLOCKS: tuple[str, ...] = ("spectrum", "harmony", "pitch", "bass", "timbre", "dynamics", "register",
                           "percussion", "modulation")
DIMENSIONS = 12           # a block's coordinates: at most this many principal components
SCALE_PAIRS = 200_000     # random pairs of audible beats measured for a block's scale
PERCUSSION = 2.5          # Present: the percussion block's weight when the eight others are at 1
PERCUSSION_SHARE = PERCUSSION / (PERCUSSION + len(BLOCKS) - 1)   # its share of the weight, in any space

Weights = tuple[tuple[str, float], ...]

LABELS = {"spectrum": "Spectrum", "harmony": "Harmony", "pitch": "Pitch", "bass": "Bass", "timbre": "Timbre",
          "dynamics": "Dynamics", "register": "Register", "percussion": "Percussion", "modulation": "Modulation"}
PRESENT, SPACE = "Present", "The space's blocks"
SCORES: dict[str, dict[str, float]] = {
    "Full Spectrum": {b: 1.0 for b in BLOCKS},
    "Rhythm Lock": {"spectrum": 0.1, "harmony": 0.1, "dynamics": 0.3, "percussion": 1.0},
    "Harmonic Lock": {"harmony": 0.5, "pitch": 0.3, "bass": 0.2, "register": 0.1},
    "Timbral Drift": {"spectrum": 0.5, "timbre": 0.5, "dynamics": 0.2},
    "Dynamic Pulse": {"dynamics": 0.6, "percussion": 0.3, "modulation": 0.3},
}


@dataclass
class Blocks:
    """The blocks' coordinates for a space's beats (rows as the space's), their scales, and the
    blocks the space chooses (`space`)."""
    parts: dict[str, np.ndarray]          # block -> (N, ≤ DIMENSIONS) float32
    scale: dict[str, float]               # block -> median distance between two audible beats
    space: tuple[str, ...] = field(default=BLOCKS)
    step: dict[str, float] = field(default_factory=dict)            # block -> median step within songs
    seam_steps: np.ndarray = field(default_factory=lambda: np.zeros(0))   # songs' own steps, sorted

    def seam(self, a: int, c: int) -> float:
        """The seam of a junction from beat `a` (the last played) to beat `c` (the first landed): a
        percentile, 0–100, among songs' own steps between consecutive beats (NaN without a reference
        or a beat)."""
        if not len(self.seam_steps) or a < 0 or c < 0:
            return float("nan")
        v = float(_steps(self.parts, self.step, np.array([a]), np.array([c]))[0])
        lo = np.searchsorted(self.seam_steps, v, side="left")
        hi = np.searchsorted(self.seam_steps, v, side="right")
        return float(100.0 * (lo + 0.5 * (hi - lo)) / len(self.seam_steps))


def block_of(measure: str) -> str:
    return MEASURES[measure].block


def space_blocks(measures: Iterable[str]) -> tuple[str, ...]:
    """The blocks a space's measures belong to, in `BLOCKS` order (all of them if none is known)."""
    have = {block_of(m) for m in measures if m in MEASURES}
    return tuple(b for b in BLOCKS if b in have) or BLOCKS


def present(space: Iterable[str]) -> Weights:
    """*Present*: the space's blocks at 1, the percussion block at `PERCUSSION_SHARE` of the weight
    (2.5 when the eight others are at 1); the percussion block alone if the space has nothing else."""
    space = tuple(space)
    others = [b for b in space if b != "percussion"]
    if not others:
        return (("percussion", 1.0),)
    perc = PERCUSSION_SHARE * len(others) / (1 - PERCUSSION_SHARE)
    return as_weights({**{b: 1.0 for b in others}, "percussion": round(perc, 4)})


def score_weights(name: str, space: Iterable[str]) -> Weights:
    """A named score's weights for a space (`PRESENT`, `SPACE` or one of `SCORES`)."""
    if name == PRESENT:
        return present(space)
    if name == SPACE:
        return as_weights({b: 1.0 for b in space})
    return as_weights(SCORES[name])


def as_weights(weights: Mapping[str, float] | Iterable) -> Weights:
    """Weights in `BLOCKS` order, only those above 0 (from a mapping or (block, weight) pairs)."""
    w = dict(weights.items() if isinstance(weights, Mapping) else weights)
    unknown = set(w) - set(BLOCKS)
    if unknown:
        raise ValueError(f"unknown blocks {sorted(unknown)}; choose from {list(BLOCKS)}")
    return tuple((b, float(w[b])) for b in BLOCKS if b in w and float(w[b]) > 0)


def read_blocks(load: Callable[[int], object], emb) -> Blocks:
    """The blocks of `emb`'s beats: `load(track_id)` gives a track's per-beat features (with every
    group the measures need), rows as the space's."""
    names = {b: [m for m in MEASURES if block_of(m) == b] for b in BLOCKS}
    per_block: dict[str, list[np.ndarray]] = {b: [] for b in BLOCKS}
    for i, tid in enumerate(emb.track_ids):
        feats = load(int(tid))
        n = int(emb.offsets[i + 1] - emb.offsets[i])
        for b in BLOCKS:
            x = np.hstack([np.nan_to_num(measure_values(feats, m)) for m in names[b]]).astype(np.float32)
            if len(x) != n:
                raise ValueError(f"track {tid}: {len(x)} beats in its features, {n} in the space")
            per_block[b].append(x)
    audible = ~np.asarray(emb.silent, bool)
    if not audible.any():
        audible = np.ones(len(audible), bool)
    parts, scale = {}, {}
    for b in BLOCKS:
        parts[b] = reduce(np.vstack(per_block[b]), audible)
        scale[b] = median_distance(parts[b], audible)
    step, steps = seam_reference(parts, np.asarray(emb.offsets), audible)
    return Blocks(parts, scale, step=step, seam_steps=steps)


def _steps(parts: Mapping[str, np.ndarray], step: Mapping[str, float], a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """From rows `a` to rows `c`: each block's distance over its step, the blocks averaged."""
    total = np.zeros(len(a))
    for b, s in step.items():
        x = parts[b]
        total += np.linalg.norm(x[c].astype(np.float64) - x[a], axis=1) / s
    return total / max(1, len(step))


def seam_reference(parts: Mapping[str, np.ndarray], offsets: np.ndarray, audible: np.ndarray
                   ) -> tuple[dict[str, float], np.ndarray]:
    """Each block's median step between consecutive audible beats within songs (1 if it is 0), and
    every such pair's step on the blocks averaged (`_steps`), sorted: the seam's reference."""
    n = len(audible)
    t = np.arange(n - 1)
    same = np.ones(n - 1, bool)
    same[np.asarray(offsets[1:-1], int) - 1] = False             # the last beat of a song: no next beat
    t = t[same & audible[:-1] & audible[1:]]
    if not len(t):
        return {}, np.zeros(0)
    step = {}
    for b, x in parts.items():
        step[b] = float(np.median(np.linalg.norm(x[t + 1].astype(np.float64) - x[t], axis=1))) or 1.0
    return step, np.sort(_steps(parts, step, t, t + 1))


def reduce(x: np.ndarray, audible: np.ndarray, dims: int = DIMENSIONS) -> np.ndarray:
    """Columns standardised over the audible rows, then their first `dims` principal components."""
    from sklearn.decomposition import PCA

    ref = x[audible]
    sd = ref.std(axis=0)
    z = (x - ref.mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)
    if z.shape[1] > dims and len(ref) > dims:
        pca = PCA(n_components=dims, svd_solver="randomized", random_state=0).fit(z[audible])
        z = pca.transform(z)
    return np.ascontiguousarray(z, np.float32)


def median_distance(x: np.ndarray, audible: np.ndarray, pairs: int = SCALE_PAIRS, seed: int = 0) -> float:
    """The median distance between two random audible rows (1 if it is 0)."""
    idx = np.flatnonzero(audible)
    rng = np.random.default_rng(seed)
    a, b = rng.choice(idx, pairs), rng.choice(idx, pairs)
    return float(np.median(np.linalg.norm(x[a] - x[b], axis=1))) or 1.0
