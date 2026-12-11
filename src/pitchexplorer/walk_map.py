"""A map of how well a space's songs join, for routing journeys (see `walk.py`).

Each song is cut into regions of `REGION_BEATS` beats. An edge is a jump from a cut in one region
into a beat of another song's region, with the walk's own junction score (look back and ahead
as the walk's options; the cut's history is its own song's preceding beats); the best jump of
each pair of regions is kept. Within a song a walk plays on from a region into the next ones,
and leaves only after it has landed (two layers of nodes: *landed* and *may leave*).

From a goal (a set of beats), one backward search per cap on the junctions gives every region
the best worst junction with which the goal can be reached after landing there (`reach`): an
optimistic guide (it may wait in a song as long as it likes; the walk's pieces may not), which the
walk's route search follows, scoring every jump exactly. `direct` tells from which regions the
goal is reached in one good jump, and where in it.

Built once per space, pool and look back / ahead (about 10 s for 300 songs); no Qt here.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order

REGION_BEATS = 16
CUT_STEP = 8          # beats between the cuts sampled in each song
CANDIDATES = 60       # jumps found from each cut
CAPS = 60             # junction caps tried by `reach` (quantiles of the edges' scores)
CAP_SHARE = 0.5       # the highest cap: this quantile of the edges (worse jumps are no way to go)


class WalkMap:
    def __init__(self, walker, options, cancelled=None):
        """`walker`: a `walk.Walker` (its space and pool); `options`: a `walk.WalkOptions` (its look
        back and ahead are used). `cancelled()`: stop early (the map is then unusable)."""
        cp, emb = walker.corpus, walker.emb
        rows = len(cp.X)
        self.region = np.empty(rows, np.int32)
        song_of, first = [], []
        for i, t in enumerate(emb.track_ids):
            sl = emb.rows(int(t))
            for a in range(sl.start, sl.stop, REGION_BEATS):
                self.region[a:min(a + REGION_BEATS, sl.stop)] = len(song_of)
                song_of.append(i)
                first.append(a)
        self.song = np.array(song_of, np.int32)
        self.first = np.array(first, np.int64)
        self.n = len(self.song)
        self.next = np.flatnonzero(self.song[:-1] == self.song[1:])     # region r plays on into r + 1
        back = max(1, options.look_back)
        cuts = []
        for t in emb.track_ids:
            sl = emb.rows(int(t))
            for q in range(sl.start + back - 1, sl.stop - 1, CUT_STEP):
                if cp.audible[q - back + 1:q + 2].all():
                    cuts.append(q)
        in_pool = np.zeros(cp.n_songs, bool)
        in_pool[np.unique(cp.song[cp.in_pool])] = True
        none = np.zeros(rows, bool)
        U, V, S, C = [], [], [], []
        self.complete = True
        for b in range(0, len(cuts), 512):
            if cancelled is not None and cancelled():
                self.complete = False
                return
            batch = cuts[b:b + 512]
            found = walker.jumps([(q, list(range(q - back + 1, q + 1))) for q in batch], options, in_pool, none,
                                 k=CANDIDATES)
            for q, (c, sc) in zip(batch, found):
                m = cp.song[c] != cp.song[q]
                U.append(np.full(m.sum(), self.region[q], np.int32))
                V.append(self.region[c[m]])
                S.append(sc[m].astype(np.float32))
                C.append(c[m])
        U, V, S, C = (np.concatenate(x) if x else np.zeros(0) for x in (U, V, S, C))
        order = np.lexsort((S, V, U))                     # the best jump of each pair of regions
        U, V, S, C = U[order], V[order], S[order], C[order]
        keep = np.ones(len(U), bool)
        keep[1:] = (U[1:] != U[:-1]) | (V[1:] != V[:-1])
        self.u, self.v, self.score = U[keep].astype(np.int32), V[keep].astype(np.int32), S[keep]
        self.caps = np.quantile(self.score, np.linspace(0.0005, CAP_SHARE, CAPS)) if len(self.score) else np.zeros(0)

    # --- questions ----------------------------------------------------------------------------

    def regions_of(self, rows: np.ndarray) -> np.ndarray:
        return np.unique(self.region[np.asarray(rows, int)])

    def reach(self, goal_rows: np.ndarray) -> np.ndarray:
        """Per region: the best worst junction with which the goal can be reached after landing
        there (0 in the goal; beyond the highest cap: the highest cap plus one)."""
        goal = self.regions_of(goal_rows)
        n = self.n
        h = np.full(n, np.inf)
        h[goal] = 0.0
        hub = 2 * n                          # landed(r) = r, may leave(r) = n + r; the hub leads to the goal
        play_from = np.concatenate([self.next, n + self.next])
        play_to = np.concatenate([n + self.next + 1, n + self.next + 1])
        for cap in self.caps:
            k = self.score <= cap
            # Reversed edges: whoever reaches the goal from a node is found from the goal.
            src = np.concatenate([self.v[k], play_to, np.full(len(goal), hub)])
            dst = np.concatenate([n + self.u[k], play_from, goal])
            g = sp.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(2 * n + 1, 2 * n + 1))
            seen = breadth_first_order(g, hub, directed=True, return_predecessors=False)
            landed = seen[seen < n]
            h[landed] = np.minimum(h[landed], cap)
        top = (self.caps[-1] if len(self.caps) else 0.0) + 1.0
        return np.where(np.isfinite(h), h, top)
