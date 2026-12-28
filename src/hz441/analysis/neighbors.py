"""Find passages that sound alike anywhere in the library."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors

from ..embedding.model import Embedding


@dataclass
class Match:
    track_id: int
    time: float        # start of the matching passage (s)
    distance: float
    row: int           # global segment index in the embedding


class PassageIndex:
    """Nearest-neighbour search over short passages (a few consecutive segments).

    Matching passages rather than single segments avoids spurious matches on one
    isolated chord or drum hit: each passage is the concatenation of `context`
    consecutive segment coordinates. Passages containing silent segments are left out:
    all silences sound alike, so they would only match each other.
    """

    def __init__(self, emb: Embedding, n_dims: int = 12, context: int = 4):
        self.emb = emb
        self.n_dims = min(n_dims, emb.coords.shape[1])
        self.context = context
        self.vectors, self.rows = self._passages()
        self.nn = NearestNeighbors(n_neighbors=50, algorithm="auto").fit(self.vectors)

    def _passages(self) -> tuple[np.ndarray, np.ndarray]:
        x = self.emb.coords[:, :self.n_dims]
        vecs, rows = [], []
        c = self.context
        for i in range(len(self.emb.track_ids)):
            a, b = int(self.emb.offsets[i]), int(self.emb.offsets[i + 1])
            if b - a < c:
                continue
            # Stack shifted copies: row j holds segments j..j+c-1 of this track.
            window = np.hstack([x[a + k:b - c + 1 + k] for k in range(c)])
            quiet = np.zeros(b - a - c + 1, dtype=bool)
            for k in range(c):
                quiet |= self.emb.silent[a + k:b - c + 1 + k]
            vecs.append(window[~quiet])
            rows.append(np.arange(a, b - c + 1)[~quiet])
        if not sum(map(len, vecs)):
            raise ValueError("no song of this space has any")
        return np.vstack(vecs).astype(np.float32), np.concatenate(rows)

    def _passage_of(self, row: int) -> np.ndarray:
        """The query passage starting at `row` (built directly, so silent rows can be queried too)."""
        owner = int(self.emb.segment_owner(np.array([row]))[0])
        sl = self.emb.rows(owner)
        start = int(np.clip(row, sl.start, max(sl.start, sl.stop - self.context)))
        rows = np.clip(np.arange(start, start + self.context), sl.start, sl.stop - 1)
        return self.emb.coords[rows, :self.n_dims].reshape(-1).astype(np.float32)

    def query(self, track_id: int, time: float, k: int = 10, other_tracks_only: bool = True,
              min_gap: float = 8.0, max_per_track: int | None = 2) -> list[Match]:
        """Passages most similar to the one starting at `time` in `track_id`.

        Results from the same track are excluded (or, if allowed, must be at least
        `min_gap` seconds away). Matches within `min_gap` of each other in the same track
        count once, and each track contributes at most `max_per_track` matches so one long
        recording cannot fill the whole list.
        """
        row = self.emb.segment_at(track_id, time)
        q = self._passage_of(row)[np.newaxis, :]
        n = min(len(self.vectors), max(k * 50, 500))
        while True:  # widen the candidate pool until k distinct matches are found
            dist, idx = self.nn.kneighbors(q, n_neighbors=n)
            matches = self._collect(dist[0], idx[0], track_id, time, k, other_tracks_only,
                                    min_gap, max_per_track)
            if len(matches) >= k or n >= len(self.vectors) or n >= 200_000:
                return matches
            n = min(len(self.vectors), n * 4)

    def _collect(self, dists, idxs, track_id, time, k, other_tracks_only, min_gap,
                 max_per_track) -> list[Match]:
        rows = self.rows[idxs]
        owners, times = self.emb.segment_owner(rows), self.emb.times[rows]
        return [Match(int(owners[i]), float(times[i]), float(dists[i]), int(rows[i]))
                for i in spread(owners, times, track_id, time, k, other_tracks_only, min_gap, max_per_track)]


def spread(owners: np.ndarray, times: np.ndarray, track_id: int, time: float, k: int, other_tracks_only: bool,
           min_gap: float, max_per_track: int | None) -> list[int]:
    """The places of the first k of these passages (songs and start times, the best first) that are worth listing
    apart: at least `min_gap` seconds from those kept in the same song and from the source, and at most
    `max_per_track` in one song."""
    kept: list[int] = []
    of_song: dict[int, list[float]] = {}
    for i, (owner, t) in enumerate(zip(owners.tolist(), times.tolist())):
        if owner == track_id and (other_tracks_only or abs(t - time) < min_gap):
            continue
        before = of_song.setdefault(owner, [])
        if max_per_track is not None and len(before) >= max_per_track or any(abs(u - t) < min_gap for u in before):
            continue
        before.append(t)
        kept.append(i)
        if len(kept) == k:
            break
    return kept
