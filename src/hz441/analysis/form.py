"""How a song is built, in a space: three measures of its form, and its sections as points.

Three numbers per song (M23's spike on the user's library: nearly independent of one another,
Spearman |ρ| ≤ 0.04, and not predictable from the song's sound, R² ≤ 0.26 from 73 numbers
describing it):

- **Repetition**: the share of the song's 16-beat stretches (one every 2 beats) whose closest
  stretch elsewhere in the song (at least 16 beats away) is nearer than half the song's typical
  distance between its stretches (the median over those pairs). The distance of two stretches is
  the mean distance of their beats in step. 0: nothing comes back; 1: everything does. Median
  0.27 (10th percentile 0, 90th 0.75): Carl Orff 0.58, Henry Purcell 0. The measure is relative to
  the song's own spread, so a sound that stays (or drifts slowly) for longer than a stretch counts
  as coming back: a steady drift scores 1, random walks 0.4–0.9, Aindulmedir's ambient pieces 0.91–0.99.
- **Sounds used**: 2 to the entropy (in bits) of the song's states over its audible beats, the
  number of equally used states that would be as varied. Median 12.4 (4.3–20.4).
- **Parts a minute**: how many labelled parts (`structure`) a minute of the song holds. Median 2.3.

The measures depend on the space (its coordinates, states and labelled parts), so they are kept
with the space (`Embedding.form`), not with the song summaries.

**Sections as points**: each labelled part of at least `MIN_SECTION` audible beats, described by
the mean of its audible beats' coordinates; or by its *role*, that mean minus its song's mean (its
audible beats'). By their sound, sections gather with their own song and artist (35 % of the 10
nearest from the same song, 47 % of the others from the same artist: 6–7 times chance); by their
role, much less by artist (18 %). No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .structure import structure_of

STRETCH = 16          # beats in a stretch compared for repetition
STRETCH_STEP = 2      # one stretch every this many beats
NEAR = 0.5            # a stretch repeats when its closest is under this share of the typical distance
MIN_SECTION = 8       # audible beats for a part to be a section point

FORM_MEASURES = ("repetition", "sounds", "parts_per_minute")
FORM_LABELS = {"repetition": "Repetition", "sounds": "Sounds used", "parts_per_minute": "Parts a minute"}
FORM_TIPS = {
    "repetition": "The share of the song's 16-beat stretches that come back elsewhere in it (nearer than "
                  "half its typical distance between stretches): 0 nothing returns, 1 everything does",
    "sounds": "How many sound states the song uses: 2 to the entropy of its states (equally used states "
              "that would be as varied)",
    "parts_per_minute": "Labelled parts (A, B, C…) a minute: how often the song changes section",
}


def repetition(x: np.ndarray, stretch: int = STRETCH, step: int = STRETCH_STEP, near: float = NEAR) -> float:
    """The share of a song's stretches that come back (see the module); NaN for a song too short to
    have two stretches `stretch` beats apart."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n > 3000:                                   # a long song: at most about 1 500 stretches
        step = max(step, (n - stretch) // 1500 + 1)
    starts = np.arange(0, n - stretch + 1, step)
    if len(starts) < 2:
        return float("nan")
    dtype = np.float64 if n <= 3000 else np.float32
    sq = np.sum(x ** 2, axis=1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0.0)).astype(dtype)
    # Cumulative sums along diagonals: c[i + 1, j + 1] = c[i, j] + d[i, j], so a stretch pair's sum
    # of distances in step is c[a + W, b + W] − c[a, b].
    c = np.zeros((n + 1, n + 1), dtype=dtype)
    for i in range(n):
        c[i + 1, 1:] = c[i, :-1] + d[i]
    pair = (c[np.ix_(starts + stretch, starts + stretch)] - c[np.ix_(starts, starts)]) / stretch
    far = np.abs(starts[:, None] - starts[None, :]) >= stretch
    if not far.any():
        return float("nan")
    typical = float(np.median(pair[far]))
    closest = np.where(far, pair, np.inf).min(axis=1)
    ok = np.isfinite(closest)
    return float(np.mean(closest[ok] < near * typical)) if typical > 0 else 1.0


def sounds_used(states: np.ndarray) -> float:
    """2 to the entropy (bits) of the states (−1, silence, left out); NaN without any."""
    s = np.asarray(states)
    s = s[s >= 0]
    if not len(s):
        return float("nan")
    h = np.bincount(s) / len(s)
    h = h[h > 0]
    return float(2 ** -(h * np.log2(h)).sum())


def song_form(emb, i: int) -> np.ndarray:
    """(3,) the form measures (`FORM_MEASURES`) of the space's i-th song (by position)."""
    a, b = int(emb.offsets[i]), int(emb.offsets[i + 1])
    minutes = float(emb.durations[a:b].sum()) / 60
    n_parts = len(structure_of(emb.parts[a:b]).parts) if emb.parts is not None else 0
    return np.array([
        repetition(emb.coords[a:b]),
        sounds_used(emb.states[a:b]) if emb.states is not None else np.nan,
        n_parts / minutes if minutes > 0 and n_parts else np.nan,
    ], dtype=np.float32)


def form_measures(emb, progress=None) -> np.ndarray:
    """(T, 3) every song's form measures, to store as `Embedding.form` (after its parts)."""
    from threadpoolctl import threadpool_limits

    from ..progress import report

    out = np.empty((len(emb.track_ids), len(FORM_MEASURES)), dtype=np.float32)
    with threadpool_limits(1):                     # small matrices: one thread is faster
        for i in range(len(emb.track_ids)):
            out[i] = song_form(emb, i)
            if i % 10 == 0 or i + 1 == len(emb.track_ids):
                report(progress, "Song form measures", i + 1, len(emb.track_ids))
    return out


def form_values(emb, track_ids, name: str) -> np.ndarray:
    """One form measure for each of `track_ids` (NaN for songs not in the space or without it)."""
    if emb.form is None:
        return np.full(len(track_ids), np.nan, dtype=np.float32)
    j = FORM_MEASURES.index(name)
    out = np.full(len(track_ids), np.nan, dtype=np.float32)
    for k, t in enumerate(track_ids):
        i = emb._index.get(int(t))
        if i is not None:
            out[k] = emb.form[i, j]
    return out


# --- sections as points ---------------------------------------------------------------------

@dataclass(frozen=True)
class Sections:
    """Every section of a space's songs: parts with at least `MIN_SECTION` audible beats."""
    track_ids: np.ndarray     # (S,) the song of each section
    labels: np.ndarray        # (S,) its letter, as a string
    starts: np.ndarray        # (S,) its first row (global, in the space)
    ends: np.ndarray          # (S,) the row after its last
    means: np.ndarray         # (S, k) the mean of its audible beats' coordinates
    song_means: np.ndarray    # (S, k) the mean of its song's audible beats' coordinates
    nth: np.ndarray           # (S,) which time its letter plays in the song (1: the first; all parts counted)
    repeats: np.ndarray       # (S,) how many parts of the song have its letter

    def __len__(self) -> int:
        return len(self.track_ids)

    def part_name(self, s: int) -> str:
        """"B2" (part B's second time) for a letter that comes back, else "B"."""
        return f"{self.labels[s]}{self.nth[s]}" if self.repeats[s] > 1 else str(self.labels[s])

    def points(self, role: bool = False) -> np.ndarray:
        """(S, k): each section's sound, or (`role`) its sound relative to its song's."""
        return self.means - self.song_means if role else self.means

    def name(self, s: int, label) -> str:
        """"Song [B2]" for section s, `label(track_id)` naming the song."""
        return f"{label(int(self.track_ids[s]))} [{self.part_name(s)}]"


def song_sections(emb, track_ids=None, min_beats: int = MIN_SECTION) -> Sections:
    """The sections of the space's songs (of `track_ids` only, if given), from its stored parts."""
    if emb.parts is None:
        raise ValueError("this space has no song forms yet")
    wanted = None if track_ids is None else {int(t) for t in track_ids}
    tids, labels, starts, ends, means, song_means, nth, repeats = [], [], [], [], [], [], [], []
    for i, tid in enumerate(emb.track_ids):
        if wanted is not None and int(tid) not in wanted:
            continue
        a, b = int(emb.offsets[i]), int(emb.offsets[i + 1])
        audible = ~emb.silent[a:b]
        if not audible.any():
            continue
        mean = emb.coords[a:b][audible].mean(axis=0)
        st = structure_of(emb.parts[a:b])
        seen: dict[str, int] = {}
        for p in st.parts:
            seen[p.label] = seen.get(p.label, 0) + 1
            sl = slice(a + p.start, a + p.end)
            keep = ~emb.silent[sl]
            if keep.sum() < min_beats:
                continue
            tids.append(int(tid))
            labels.append(p.label)
            starts.append(sl.start)
            ends.append(sl.stop)
            means.append(emb.coords[sl][keep].mean(axis=0))
            song_means.append(mean)
            nth.append(seen[p.label])
            repeats.append(len(st.of(p.label)))
    k = emb.coords.shape[1]
    return Sections(np.asarray(tids, np.int64), np.asarray(labels, dtype="<U1"), np.asarray(starts, np.int64),
                    np.asarray(ends, np.int64), np.asarray(means, np.float32).reshape(-1, k),
                    np.asarray(song_means, np.float32).reshape(-1, k), np.asarray(nth, np.int64),
                    np.asarray(repeats, np.int64))


def nearest_sections(sections: Sections, s: int, n: int = 10, role: bool = False) -> list[tuple[int, float]]:
    """The n sections nearest section s (by sound, or by role), with their distances."""
    x = sections.points(role)
    d = np.sqrt(np.sum((x - x[s]) ** 2, axis=1))
    d[s] = np.inf
    order = np.argsort(d)[:n]
    return [(int(j), float(d[j])) for j in order if np.isfinite(d[j])]
