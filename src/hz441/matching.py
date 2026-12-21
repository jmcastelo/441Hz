"""Matching passages across songs: the engine of the shadow voice (and later of walks).

A **corpus** is a space (an `Embedding`) and a pool of songs. Passages are windows of consecutive
beats of one song; two passages of n beats are compared **aligned**, beat by beat: their distance
is the mean of the n distances between corresponding beats in the space's full coordinates.

**Window search.** Finding the passages closest to a given one is done in two stages:

1. *Candidates*: every window of `m` beats is described by the means of up to four consecutive
   sub-windows (so a window keeps its shape over time, coarsely), computed from running sums (in
   32 bits, restarted at each song: windows never cross songs, and the sums stay small). A
   brute-force search over these descriptors (one table per window length `m`, cached; squared
   distances by matrix products in float32, a chunk of queries at a time) returns candidates for
   many queries at once. Window lengths are rounded down to `BUCKETS`, so a
   few indexes serve every block length.
2. *Scores*: the candidates are scored exactly, aligned beat by beat over the full length.

**Junctions.** How well a passage would *join* what has just been played: its preceding beats in
its own song against the last beats played, each beat further back weighing `DECAY` times less
(look back). The natural continuation of what was played joins perfectly (distance 0).

**Variety.** Picking among the best k scores, weighted by exp(−(score − best) / T), with a seeded
random generator: k = 1 always takes the best. The shadow's T is `TEMPERATURE`; walks give their
own, relative to their scores.

No Qt here.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
PARTS = 4              # sub-windows per window descriptor (fewer for shorter windows)
DECAY = 0.75           # weight of each beat further back at a junction
TEMPERATURE = 0.1      # variety (the shadow): how much worse than the best a pick may be (in space distance)
KEEP_INDEXES = 3       # window indexes kept in memory (about 40 MB each for 150 000 beats)
QUERY_CHUNK = 16       # queries searched together (each needs a row of distances to every window)
MIN_AUDIBLE = 0.5      # a window needs at least this share of audible beats (and an audible first beat)


@dataclass
class _Table:
    """Descriptors of the windows of one length, ready for a brute-force search."""
    rows: np.ndarray       # start row of each window
    desc: np.ndarray       # (windows, dims) float32
    norms: np.ndarray      # squared norms of desc

    def nearest(self, q: np.ndarray, k: int) -> np.ndarray:
        """(len(q), k) indexes into `rows` of the nearest windows, nearest first."""
        k = min(k, len(self.rows))
        out = np.empty((len(q), k), int)
        for c in range(0, len(q), QUERY_CHUNK):
            qc = q[c:c + QUERY_CHUNK]
            d = self.norms[None, :] - 2.0 * (qc @ self.desc.T)      # |x|² − 2 q·x (|q|² is constant per row)
            part = np.argpartition(d, k - 1, axis=1)[:, :k] if k < d.shape[1] else np.tile(np.arange(d.shape[1]), (len(qc), 1))
            order = np.argsort(np.take_along_axis(d, part, axis=1), axis=1, kind="stable")
            out[c:c + len(qc)] = np.take_along_axis(part, order, axis=1)
        return out


def bucket(n: int) -> int:
    """The window length used to search for passages of n beats."""
    return max(b for b in BUCKETS if b <= max(1, n))


def _parts(m: int) -> np.ndarray:
    """Sub-window boundaries (offsets) of a window of m beats."""
    q = min(m, PARTS)
    return np.round(np.linspace(0, m, q + 1)).astype(int)


GROOVE_SHARE = 0.25     # walks and the shadow: the percussive block's variance, a share of the coordinates'


def groove_coords(emb, share: float) -> np.ndarray:
    """The space's coordinates with its percussive block (`Embedding.percussive`: groove, percussive
    timbre, loudness, share, activity) appended, each column standardised on the audible beats and
    the block scaled to `share` of the coordinates' total variance; so jumps are judged on the sound
    and the groove. The coordinates alone if `share` is 0 or the space has no percussive block."""
    X = np.asarray(emb.coords, np.float32)
    P = getattr(emb, "percussive", None)
    if share <= 0 or P is None or len(P) != len(X):
        return X
    audible = ~np.asarray(emb.silent, bool)
    ref = P[audible] if audible.any() else P
    sd = ref.std(axis=0)
    Z = (P - ref.mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)
    total = float(X[audible].var(axis=0).sum()) if audible.any() else float(X.var(axis=0).sum())
    spread = float(Z[audible].var(axis=0).sum()) if audible.any() else float(Z.var(axis=0).sum())
    if spread <= 0:
        return X
    return np.hstack([X, Z * np.sqrt(share * total / spread)]).astype(np.float32)


class Corpus:
    """A space and the songs passages may come from (`pool`: track ids; None = all); with `groove`,
    judged on the coordinates plus the percussive block at that share (`groove_coords`); with `X`,
    on those coordinates instead (rows as the space's: walks search their weighted blocks)."""

    def __init__(self, emb, pool: Iterable[int] | None = None, groove: float = 0.0, X: np.ndarray | None = None):
        self.emb = emb
        self.groove = float(groove)
        self.X = np.ascontiguousarray(groove_coords(emb, groove) if X is None else X, dtype=np.float32)
        n = len(self.X)
        counts = np.diff(emb.offsets)
        self.owner = np.repeat(emb.track_ids, counts)
        self.song = np.repeat(np.arange(len(emb.track_ids)), counts)     # index into emb.track_ids
        self.start = np.repeat(emb.offsets[:-1], counts)                  # first row of each row's song
        self.end = np.repeat(emb.offsets[1:], counts)                     # row after each row's song
        self.audible = ~np.asarray(emb.silent, bool)
        self.in_pool = np.ones(n, bool) if pool is None else np.isin(self.owner, list(pool))
        self._prefix = _running_sums(self.X, emb.offsets)
        self._audible_prefix = np.concatenate([[0], np.cumsum(self.audible)])
        self._indexes: OrderedDict[int, _Table] = OrderedDict()

    @property
    def n_songs(self) -> int:
        return len(self.emb.track_ids)

    def song_index(self, track_id: int) -> int:
        return int(np.flatnonzero(self.emb.track_ids == track_id)[0])

    # --- window descriptors and their indexes ----------------------------------------------

    def descriptors(self, rows: np.ndarray, m: int) -> np.ndarray:
        """(len(rows), parts × dims) descriptors of the windows of m beats starting at `rows`."""
        rows = np.asarray(rows, int)
        offs = _parts(m)
        P, d = self._prefix, self.X.shape[1]
        out = np.empty((len(rows), d * (len(offs) - 1)), np.float32)
        step = 16384      # rows at a time
        for c in range(0, len(rows), step):
            r = rows[c:c + step] + self.song[rows[c:c + step]]       # in the running sums: one row more per song
            for i, (a, b) in enumerate(zip(offs[:-1], offs[1:])):
                out[c:c + len(r), i * d:(i + 1) * d] = (P[r + b] - P[r + a]) / (b - a)
        return out

    def window_rows(self, m: int) -> np.ndarray:
        """Rows where a window of m beats may start: in the pool, inside one song, mostly audible."""
        r = np.arange(len(self.X))
        fits = r + m <= self.end
        ok = self.in_pool & self.audible & fits
        rows = r[ok]
        audible = self._audible_prefix[rows + m] - self._audible_prefix[rows]
        return rows[audible >= MIN_AUDIBLE * m]

    def _index(self, m: int) -> _Table:
        if m in self._indexes:
            self._indexes.move_to_end(m)
            return self._indexes[m]
        rows = self.window_rows(m)
        desc = self.descriptors(rows, m)
        table = _Table(rows, desc, np.einsum("ij,ij->i", desc, desc))
        self._indexes[m] = table
        while len(self._indexes) > KEEP_INDEXES:
            self._indexes.popitem(last=False)
        return table

    # --- search ------------------------------------------------------------------------------

    def candidates(self, queries: Sequence[int], n: int, song_ok: np.ndarray, k: int = 100,
                   max_k: int = 3200) -> list[np.ndarray]:
        """For each query row, start rows of up to k passages of n beats close to the n beats from it,
        from songs where `song_ok` (bool per song index) is true, whole windows inside their song.
        The index is searched for more neighbours when too few are usable."""
        m = bucket(n)
        table = self._index(m)
        rows = table.rows
        out: list[np.ndarray] = [np.zeros(0, int) for _ in queries]
        if not len(rows) or not len(queries):
            return out
        usable_row = song_ok[self.song[rows]] & (rows + n <= self.end[rows])
        todo = list(range(len(queries)))
        ask = min(len(rows), 3 * k)
        q = self.descriptors(np.asarray(queries, int), m)
        while todo:
            idx = table.nearest(q[todo], ask)
            again = []
            for t, found in zip(todo, idx):
                keep = found[usable_row[found]]
                out[t] = rows[keep[:k]]
                if len(keep) < k and ask < min(len(rows), max_k):
                    again.append(t)
            todo = again
            ask = min(len(rows), ask * 4, max_k)
        return out

    def aligned(self, row: int, n: int, cands: np.ndarray) -> np.ndarray:
        """Aligned distances between the n beats from `row` and the n beats from each candidate."""
        cands = np.asarray(cands, int)
        if not len(cands):
            return np.zeros(0)
        steps = np.arange(n)
        diff = self.X[cands[:, None] + steps] - self.X[row + steps][None]
        return np.linalg.norm(diff, axis=2).mean(axis=1)

    def junction(self, history: Sequence[int], cands: np.ndarray, look_back: int) -> np.ndarray:
        """`junction` in this corpus's coordinates."""
        return junction(self.X, self.start, history, cands, look_back)


def _running_sums(X: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Running sums of X's rows in 32 bits, restarted at each song: song k's rows r give entries
    r + k (a zero row before each song's first, the sum to its last row after it), so a window of
    a song's rows [a, b) sums to P[b + k] − P[a + k]."""
    n, d = X.shape
    k = len(offsets) - 1
    P = np.zeros((n + k, d), np.float32)
    for s in range(k):
        a, b = int(offsets[s]), int(offsets[s + 1])
        if b > a:
            P[a + s + 1:b + s + 1] = np.cumsum(X[a:b], axis=0, dtype=np.float64)
    return P


def junction(X: np.ndarray, start: np.ndarray, history: Sequence[int], cands: np.ndarray,
             look_back: int) -> np.ndarray:
    """How well each candidate joins what was played (`history`: rows played, oldest first), in
    coordinates X (`start`: each row's song's first row): its preceding beats in its own song against
    the last `look_back` beats played, each beat further back weighing DECAY times less. A candidate
    at its song's start is compared by its own first beat against the last beat played instead."""
    cands = np.asarray(cands, int)
    h = np.asarray(history[-look_back:], int) if look_back > 0 else np.zeros(0, int)
    if not len(cands) or not len(h):
        return np.zeros(len(cands))
    back = len(h)
    total = np.zeros(len(cands))
    weight = np.zeros(len(cands))
    for i in range(1, back + 1):          # i beats back
        prev = cands - i
        ok = prev >= start[cands]
        w = DECAY ** (i - 1)
        d = np.linalg.norm(X[np.where(ok, prev, cands)] - X[h[-i]], axis=1)
        total += np.where(ok, w * d, 0.0)
        weight += np.where(ok, w, 0.0)
    first = np.linalg.norm(X[cands] - X[h[-1]], axis=1)
    return np.where(weight > 0, total / np.maximum(weight, 1e-12), first)


def pick(scores: np.ndarray, variety: int, rng: np.random.Generator, temperature: float = TEMPERATURE) -> int:
    """Index of the chosen score: among the `variety` best, weighted towards the best by
    exp(−(score − best) / `temperature`)."""
    order = np.argsort(scores, kind="stable")
    if variety <= 1 or len(order) == 1:
        return int(order[0])
    top = order[:variety]
    w = np.exp(-(scores[top] - scores[top[0]]) / max(temperature, 1e-12))
    return int(top[rng.choice(len(top), p=w / w.sum())])
