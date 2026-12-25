"""The song map: songs as points, placed by a perspective (M13).

A *perspective* is a set of items: any of the measures (as for spaces), plus "key" (pitch classes
by key), "fifths" (the song's mean place on the circle of fifths), "tempo", "states" (time per
sound state in a space) and "form" (how the song is built in a space: repetition, sounds used,
parts a minute; `form.py`). Each song becomes one vector:

1. the summary statistics of the chosen items (`profiles.py`); a missing value takes the column's
   median;
2. standardised across the songs (mean 0, spread 1) and capped at ±`CAP` spreads, so one odd song
   cannot take an axis; constant columns are zero;
3. weighted by block, as the spaces are: every block present has the same total variance (the
   dynamics and texture scalars and tempo share the "dynamics" block, register and pitch spread the
   "register" block; every other item, form too, is a block of its own),
   so 64 spectrum bands do not outvote three loudness values;
4. sound states: the square root of each song's state shares (Hellinger distance, close to the
   Jensen–Shannon distance of the Songs tab), centred, not standardised, then weighted as a block.

`song_map` places the songs: PCA of those vectors, signs fixed so each axis's strongest
statistic increases along it, with each statistic's correlation with each axis (for the arrows of
a biplot and the axis names) and the share of the songs' variation each axis carries. Distances in
the full vectors give the nearest songs.

`layout_points` places them instead so that each keeps its nearest (M25): UMAP, densMAP, PaCMAP or
t-SNE, fitted on the full vectors (not on a few of their components, which lose neighbours),
started from the PCA map and seeded (the same map every time), then turned onto the PCA map
(orthogonal Procrustes: rotation, reflection, one scale), so that switching layouts keeps the
songs on about the same side. `placed_map` gives such a placement the PCA map's correlations (a
linear summary of a non-linear map) and no variance shares; `map_quality` says how faithful a map
is (neighbours kept, distance correlations).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..embedding.measures import DYNAMICS, MEASURES, PITCH, SCALARS
from .profiles import Profiles

CAP = 4.0
ITEMS: tuple[str, ...] = tuple(MEASURES) + ("key", "fifths", "tempo", "states", "form", "songstats")
ITEM_LABELS = {**{m: MEASURES[m].label.split(" (")[0] for m in MEASURES},
               "harmony": "Harmony (key-free)", "key": "Key (pitch classes)", "fifths": "Circle of fifths (key)", "tempo": "Tempo",
               "states": "Sound states (current space)", "form": "Form (current space)",
               "songstats": "Song statistics (current space)"}
DEFAULT_ITEMS: tuple[str, ...] = tuple(MEASURES) + ("tempo",)
PRESETS: dict[str, tuple[str, ...]] = {
    "Everything": DEFAULT_ITEMS,
    "Dynamics": DYNAMICS + ("tempo",),
    "Pitch": PITCH,
    "Spectrum": ("spectrum",),
    "Timbre": ("timbre",),
    "Harmony": ("harmony",),
    "Key": ("key",),
    "Circle of fifths": ("fifths",),
    "Sound states": ("states",),
    "Form": ("form",),
    "Song statistics": ("songstats",),
    "Modulation": ("modulation", "mod_depth", "mod_rate"),
}
# What a high / low value of a scalar measure sounds like (for axis names).
WORDS = {
    "loudness": ("louder", "quieter"),
    "brightness": ("brighter", "darker"),
    "noisiness": ("noisier", "more tonal"),
    "onset": ("busier", "sparser"),
    "loudness_var": ("more dynamic", "steadier in level"),
    "brightness_var": ("changing brightness", "steady brightness"),
    "noisiness_var": ("changing noisiness", "steady noisiness"),
    "onset_var": ("uneven rhythm", "even rhythm"),
    "tempo": ("faster", "slower"),
    "register": ("higher", "lower"),
    "pitch_spread": ("wider range", "narrower range"),
    "harmonic_change": ("harmonically busier", "harmonically steadier"),
    "mod_depth": ("more flickering", "steadier sound"),
    "mod_rate": ("faster flicker", "slower flicker"),
    "form.repetition": ("more repetitive", "less repetitive"),
    "form.sounds": ("more sounds", "fewer sounds"),
    "form.parts_per_minute": ("more sections", "fewer sections"),
    "songstat.tune_pitch": ("higher tune", "lower tune"),
    "songstat.tune_returns": ("a tune that comes back", "a tune that does not"),
    "songstat.bass_returns": ("a bass that comes back", "a bass that does not"),
    "songstat.voice_share": ("more voice", "less voice"),
    "songstat.drums_share": ("more drums", "fewer drums"),
    "songstat.bass_share": ("bass more often", "bass less often"),
    "songstat.winds_share": ("more winds", "fewer winds"),
    "songstat.guitars_share": ("more guitars", "fewer guitars"),
    "songstat.keyboards_share": ("more keyboards", "fewer keyboards"),
    "songstat.strings_share": ("more strings", "fewer strings"),
    "songstat.turns": ("sides that take turns", "no turns"),
}
ORDINALS = ("1st", "2nd", "3rd")
# Spectrum regions (upper edge in Hz, name), so neighbouring bands share one word.
REGIONS = ((80, "deep bass"), (250, "bass"), (800, "low mids"), (2500, "mids"), (6000, "upper mids"),
           (float("inf"), "highs"))


def region(hz: float) -> str:
    return next(name for top, name in REGIONS if hz < top)


def block_of(item: str) -> str:
    if item == "tempo":
        return "dynamics"
    return MEASURES[item].block if item in MEASURES else item


@dataclass(frozen=True)
class Column:
    """One coordinate of the perspective vectors."""
    key: str      # statistic key ("brightness.median") or "state.<s>"
    label: str
    item: str     # perspective item
    high: str     # words for a high value ("brighter")
    low: str


def _words(stat_key: str, item: str, label: str) -> tuple[str, str]:
    if item in WORDS:
        return WORDS[item]
    if item == "spectrum":
        r = region(float(label.rsplit(" at ", 1)[-1].split()[0]))
        return f"more {r}", f"less {r}"
    if item == "timbre":
        if ".spread." in stat_key:
            return "changing timbre", "steady timbre"
        name = label.split(", ", 1)[-1].replace(" mean", "")
        return f"{name} higher", f"{name} lower"
    if item == "key":
        p = label.rsplit(" ", 1)[-1]
        return f"more {p}", f"less {p}"
    if stat_key == "fifths.x":
        return "towards C", "towards F♯"
    if stat_key == "fifths.y":
        return "towards A", "towards E♭"
    if stat_key == "harmony.clarity":
        return "tonally clearer", "tonally vaguer"
    if stat_key == "harmony.0":
        return "one pitch class dominant", "pitch classes even"
    if item == "harmony":
        what = label.split(", ", 1)[-1].replace(" above the strongest", "")
        return f"more {what}", f"less {what}"
    if item == "pitch":
        octave = label.rsplit(" ", 1)[-1]
        return f"more notes in {octave}", f"fewer notes in {octave}"
    if stat_key == "bass.amount":
        return "heavier bass", "lighter bass"
    if item == "bass":
        p = label.rsplit(" ", 1)[-1]
        return f"more bass on {p}", f"less bass on {p}"
    return f"more {label.lower()}", f"less {label.lower()}"


def _standardise(x: np.ndarray, together: bool = False) -> np.ndarray:
    """Columns centred and scaled to spread 1 (missing values: the median), capped at ±CAP.
    `together`: one spread for all the columns (a circle stays round)."""
    x = x.astype(np.float64, copy=True)
    if len(x) == 0:                         # no songs (a library not analysed yet): nothing to scale
        return x
    for j in range(x.shape[1]):
        bad = ~np.isfinite(x[:, j])
        if bad.any():
            ok = x[~bad, j]
            x[bad, j] = np.median(ok) if len(ok) else 0.0
    sd = x.std(axis=0)
    if together:
        sd = np.full_like(sd, float(np.sqrt((sd ** 2).mean())))
    x = (x - x.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)
    x[:, sd <= 1e-12] = 0.0
    return np.clip(x, -CAP, CAP)


def perspective_matrix(profiles: Profiles, items: Sequence[str], histograms: np.ndarray | None = None,
                       form: np.ndarray | None = None,
                       songstats: np.ndarray | None = None) -> tuple[np.ndarray, list[Column]]:
    """(songs × columns) weighted vectors and their columns, for `items` (in `ITEMS` order).
    `histograms`: (songs × states) state shares in `profiles.track_ids` order, needed for "states";
    `form`: (songs × 3) the form measures (`form.FORM_MEASURES`), in that order, needed for "form";
    `songstats`: (songs × statistics) the song statistics (`song_stats.STATS` order), needed for "songstats"."""
    from .form import FORM_LABELS, FORM_MEASURES
    from .song_stats import STATS

    items = [i for i in ITEMS if i in set(items)]
    if "states" in items and histograms is None:
        items.remove("states")
    if "form" in items and form is None:
        items.remove("form")
    if "songstats" in items and songstats is None:
        items.remove("songstats")
    blocks: dict[str, tuple[list[np.ndarray], list[Column]]] = {}
    for item in items:
        if item == "states":
            h = np.sqrt(np.clip(np.asarray(histograms, np.float64), 0, None))
            part = h - h.mean(axis=0) if len(h) else h
            cols = [Column(f"state.{s}", f"State {s}", "states", f"more state {s}", f"less state {s}")
                    for s in range(h.shape[1])]
        elif item == "form":
            part = _standardise(np.asarray(form, np.float64))
            cols = [Column(f"form.{k}", FORM_LABELS[k], "form", *WORDS[f"form.{k}"]) for k in FORM_MEASURES]
        elif item == "songstats":           # missing values (no clear key) at the median: the centre
            part = _standardise(np.asarray(songstats, np.float64))
            cols = [Column(f"songstat.{s.key}", s.label, "songstats",
                           *WORDS.get(f"songstat.{s.key}", (f"more {s.label.lower()}", f"less {s.label.lower()}")))
                    for s in STATS]
        else:
            idx = profiles.columns_of(item)
            part = _standardise(profiles.values[:, idx], together=item == "fifths")
            cols = [Column(profiles.stats[j].key, profiles.stats[j].label, item,
                           *_words(profiles.stats[j].key, item, profiles.stats[j].label)) for j in idx]
        parts, columns = blocks.setdefault(block_of(item), ([], []))
        parts.append(part)
        columns.extend(cols)
    xs, columns = [], []
    for parts, cols in blocks.values():
        x = np.hstack(parts)
        total = x.var(axis=0).sum() if len(x) else 0.0
        xs.append(x / np.sqrt(total) if total > 1e-12 else x)
        columns.extend(cols)
    if not xs:
        return np.zeros((len(profiles), 0)), []
    return np.hstack(xs), columns


@dataclass
class SongMap:
    track_ids: np.ndarray   # (n,)
    coords: np.ndarray      # (n, k) positions along the main directions
    explained: np.ndarray   # (k,) share of the songs' total variation along each axis
    corr: np.ndarray        # (C, k) correlation of each column with each axis
    columns: list[Column]
    title: str = ""         # a neighbour layout's name ("t-SNE"): its axes have no order nor variance share

    @property
    def coverage(self) -> np.ndarray:
        """(k,) share of the variation shown by the first 1, 2, 3… axes."""
        return np.cumsum(self.explained)

    def axis_words(self, k: int, n: int = 2) -> tuple[list[str], list[str]]:
        """Words for the positive and negative ends of axis k, from its most correlated columns
        (distinct words only, at most `n` each)."""
        order = np.argsort(-np.abs(self.corr[:, k]))
        pos: list[str] = []
        neg: list[str] = []
        for j in order:
            if abs(self.corr[j, k]) < 0.4 or (len(pos) >= n and len(neg) >= n):
                break
            c = self.columns[j]
            hi, lo = (c.high, c.low) if self.corr[j, k] > 0 else (c.low, c.high)
            if hi not in pos and len(pos) < n:
                pos.append(hi)
            if lo not in neg and len(neg) < n:
                neg.append(lo)
        return pos, neg

    def axis_head(self, k: int) -> str:
        """'1st (41 %)' for the PCA map; 't-SNE 1' for a neighbour layout."""
        if self.title:
            return f"{self.title} {k + 1}"
        return f"{ORDINALS[k] if k < len(ORDINALS) else f'{k + 1}th'} ({100 * self.explained[k]:.0f} %)"

    def axis_name(self, k: int) -> str:
        """E.g. '1st (41 %): louder, brighter ↔ quieter, darker'."""
        pos, neg = self.axis_words(k)
        head = self.axis_head(k)
        if not pos:
            return f"{head}: mixed"
        return f"{head}: {', '.join(pos)} ↔ {', '.join(neg)}"

    def arrows(self, n: int = 10, dims: int = 2, min_gap: float = 0.07) -> list[tuple[int, str]]:
        """The `n` statistics best shown by the first `dims` axes (longest arrows), as (column, label):
        one per measure (or spectrum region, timbre coefficient…), none whose tip nearly
        coincides with a longer one's (closer than `min_gap`, in correlation units)."""
        c = self.corr[:, :dims]
        length = np.linalg.norm(c, axis=1)
        kept: list[tuple[int, str]] = []
        groups: set[str] = set()
        for j in np.argsort(-length):
            if len(kept) >= n or length[j] <= 0:
                break
            group, label = arrow_group(self.columns[j])
            if group in groups or any(np.linalg.norm(c[j] - c[i]) < min_gap for i, _ in kept):
                continue
            groups.add(group)
            kept.append((int(j), label))
        return kept


def arrow_group(col: Column) -> tuple[str, str]:
    """(group, label) of a column's arrow: the percentiles of one measure share an arrow, and so do
    the bands of one spectrum region and the spreads of the MFCCs."""
    if col.item in SCALARS or col.item == "tempo":
        return col.item, ITEM_LABELS[col.item]
    if col.item == "spectrum":
        r = col.high.removeprefix("more ")
        return f"spectrum:{r}", f"Spectrum, {r}"
    if col.item == "timbre":
        if ".spread." in col.key:
            return "timbre:spread", "Timbre changes"
        return col.key, col.label.replace(" mean", "")
    return col.key, col.label


def _correlations(xc: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """(C, k) correlation of each centred column of `xc` with each column of `coords` (0 where either is
    constant)."""
    yc = coords - coords.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (xc.T @ yc) / len(xc) / np.outer(xc.std(axis=0), yc.std(axis=0))
    return np.nan_to_num(corr)


def song_map(x: np.ndarray, track_ids: Sequence[int], columns: list[Column], k: int = 3) -> SongMap:
    """PCA of the perspective vectors `x` (from `perspective_matrix`)."""
    n = len(x)
    ids = np.asarray(track_ids, dtype=np.int64)
    k = max(1, min(k, n - 1, x.shape[1])) if n > 1 and x.shape[1] else 0
    if k == 0:
        return SongMap(ids, np.zeros((n, 3)), np.zeros(3), np.zeros((len(columns), 3)), columns)
    xc = x - x.mean(axis=0)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    coords = u[:, :k] * s[:k]
    total = (s ** 2).sum()
    explained = (s[:k] ** 2) / total if total > 0 else np.zeros(k)
    corr = _correlations(xc, coords)
    for a in range(k):                       # the axis's strongest column increases along it
        j = int(np.argmax(np.abs(corr[:, a])))
        if corr[j, a] < 0:
            coords[:, a] *= -1
            corr[:, a] *= -1
    pad = 3 - k
    if pad > 0:                              # always three axes (a flat map has zeros)
        coords = np.hstack([coords, np.zeros((n, pad))])
        explained = np.concatenate([explained, np.zeros(pad)])
        corr = np.hstack([corr, np.zeros((len(columns), pad))])
    return SongMap(ids, coords, explained, corr, columns)



# --- neighbour layouts (M25) ---------------------------------------------------------------------

SONG_LAYOUTS: tuple[str, ...] = ("umap", "densmap", "pacmap", "tsne")   # names of `embedding.layouts`
MIN_POINTS = 10          # below this, the PCA map is shown instead (neighbourhoods would be the whole set)
TSNE_THREADED = 2_000    # t-SNE uses all threads from this many points; below, its threads cost more than they save


def _start(reference: np.ndarray, dims: int, seed: int) -> np.ndarray:
    """The PCA map as a start, scaled to ±10; an axis it lacks (a flat map) gets small noise."""
    start = np.array(reference[:, :dims], np.float64)
    flat = start.std(axis=0) < 1e-12
    peak = np.abs(start).max() if start.size else 0.0
    start *= 10.0 / peak if peak > 0 else 1.0
    if flat.any():
        start[:, flat] = np.random.default_rng(seed).normal(0.0, 0.01, (len(start), int(flat.sum())))
    return start


def _fit(x: np.ndarray, method: str, dims: int, start: np.ndarray, seed: int) -> np.ndarray:
    n = len(x)
    if method in ("umap", "densmap"):
        import umap  # lazily: pulls in numba and compiles on first use

        # As the 3D view: the 0.6 pipeline for UMAP, the 0.5 one for densMAP (it keeps distances a little
        # better; M25's spike on songs agreed). A seed makes UMAP single-threaded: enough for songs.
        density = method == "densmap"
        reducer = umap.UMAP(n_components=dims, n_neighbors=min(15, n - 1), min_dist=0.1, init=start,
                            densmap=density, compatibility_layout=density, random_state=seed, n_jobs=1)
        return reducer.fit_transform(x)
    if method == "pacmap":
        import logging

        import pacmap

        logging.getLogger("pacmap").setLevel(logging.ERROR)   # its notes on 3D and on the search are expected
        reducer = pacmap.PaCMAP(n_components=dims, n_neighbors=max(2, min(10, n - 3)), MN_ratio=0.5,
                                FP_ratio=2.0, apply_pca=False, random_state=seed)
        return reducer.fit_transform(x, init=start)
    if method == "tsne":
        from openTSNE import TSNE

        init = start / max(float(start[:, 0].std()), 1e-12) * 1e-4     # openTSNE's convention for a start
        tsne = TSNE(n_components=dims, perplexity=float(min(30.0, max((n - 1) / 3.0, 1.0))),
                    initialization=init, negative_gradient_method="bh", random_state=seed,
                    n_jobs=-1 if n >= TSNE_THREADED else 1)
        return np.asarray(tsne.fit(x))
    raise ValueError(f"unknown layout {method!r}")


def align(y: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """`y` turned onto `reference` (both (n, d)): the rotation or reflection R and the scale s that
    minimise ‖s (y − ȳ) R − (ref − r̄ef)‖ (orthogonal Procrustes), then moved to the reference's centre."""
    from scipy.linalg import orthogonal_procrustes

    yc = y - y.mean(axis=0)
    rc = reference - reference.mean(axis=0)
    norm = float(np.sum(yc ** 2))
    if norm <= 1e-24:
        return np.broadcast_to(reference.mean(axis=0), y.shape).copy()
    r, trace = orthogonal_procrustes(yc, rc)
    return (trace / norm) * yc @ r + reference.mean(axis=0)


def layout_points(x: np.ndarray, method: str, dims: int, reference: np.ndarray | None = None,
                  seed: int = 0) -> np.ndarray:
    """(n, dims): the points `x` (n, columns) placed by a neighbour layout (`SONG_LAYOUTS`), started
    from and aligned to `reference` (the PCA map's coordinates, (n, ≥ dims); computed if not given).
    Fewer than `MIN_POINTS` points, or a method of "pca": the reference itself."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if reference is None:
        reference = song_map(x, np.arange(len(x)), [None] * x.shape[1], k=3).coords
    ref = np.asarray(reference, np.float64)[:, :dims]
    if method == "pca" or len(x) < MIN_POINTS or x.shape[1] == 0:
        return ref.copy()
    y = _fit(x, method, dims, _start(ref, dims, seed), seed)
    return align(np.asarray(y, np.float64), ref)


def placed_map(x: np.ndarray, track_ids: Sequence[int], columns: list[Column], coords: np.ndarray,
               title: str = "") -> SongMap:
    """A `SongMap` of points placed otherwise (`coords`, (n, 2 or 3)), titled by the layout's name: each
    column's correlation with each coordinate (a linear summary of a non-linear map) and no variance
    shares (zero)."""
    n = len(x)
    coords = np.asarray(coords, np.float64)
    if coords.shape[1] < 3:
        coords = np.hstack([coords, np.zeros((n, 3 - coords.shape[1]))])
    corr = _correlations(x - x.mean(axis=0), coords) if n > 1 and x.shape[1] else np.zeros((len(columns), 3))
    return SongMap(np.asarray(track_ids, np.int64), coords, np.zeros(3), corr, columns, title)


def map_quality(x: np.ndarray, coords: np.ndarray) -> dict[str, float]:
    """How faithfully `coords` show the full vectors `x`, as the 3D view measures its layouts
    (`embedding.layout_quality`): neighbours kept (of the 10 nearest), ρ and ρ far of the
    distances; exact up to 2 000 points, sampled above."""
    from ..embedding.layout_quality import layout_quality

    return layout_quality(np.asarray(x, np.float64), np.asarray(coords, np.float64))

GROUPINGS = {"artist": "Artist", "album": "Album", "genre": "Genre", "decade": "Decade",
             "selection": "Selection"}
MISSING = {"artist": "Unknown artist", "album": "Unknown album", "genre": "No genre", "decade": "No year",
           "selection": "In no other selection"}


def split_genres(text: str | None) -> list[str]:
    """'Soft Rock; Pop' → ['Soft Rock', 'Pop'] (also split on '/' and ',')."""
    if not text:
        return []
    for sep in ("/", ","):
        text = text.replace(sep, ";")
    return [g.strip() for g in text.split(";") if g.strip()]


def group_songs(by: str, tracks: dict, track_ids: Sequence[int],
                memberships: dict[str, set[int]] | None = None) -> dict[str, list[int]]:
    """Groups of songs by a tag (`GROUPINGS`): {group name: [row in `track_ids`, ...]}, largest first,
    songs without the tag in a group of their own (last). A song can be in several genres (split
    tags) and several selections (`memberships`: selection name → song ids)."""
    groups: dict[str, list[int]] = {}
    names: dict[str, str] = {}          # case-folded → first spelling seen (genres)
    missing: list[int] = []
    for row, tid in enumerate(track_ids):
        t = tracks.get(int(tid))
        if by == "artist":
            keys = [t.artist] if t is not None and t.artist else []
        elif by == "album":
            keys = [t.album] if t is not None and t.album else []
        elif by == "genre":
            keys = split_genres(t.genre if t is not None else None)
        elif by == "decade":
            keys = [f"{t.year // 10 * 10}s"] if t is not None and t.year else []
        elif by == "selection":
            keys = [name for name, ids in (memberships or {}).items() if int(tid) in ids]
        else:
            raise ValueError(f"unknown grouping {by!r}")
        if not keys:
            missing.append(row)
        for k in dict.fromkeys(keys):
            k = names.setdefault(k.casefold(), k)
            groups.setdefault(k, []).append(row)
    ordered = dict(sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0].casefold())))
    if missing:
        ordered[MISSING[by]] = missing
    return ordered


def outline(points: np.ndarray) -> np.ndarray:
    """The 2D outline of a group of points: its convex hull as a closed polygon (k+1, 2); for two
    distinct points, or points on one line, the segment between the extremes (2, 2); else empty."""
    pts = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 2:
        return np.zeros((0, 2))
    if len(pts) >= 3:
        from scipy.spatial import ConvexHull, QhullError

        try:
            h = ConvexHull(pts)
            return pts[np.r_[h.vertices, h.vertices[0]]]
        except QhullError:
            pass                               # collinear: fall through to the segment
    d = pts - pts.mean(axis=0)
    u = np.linalg.svd(d, full_matrices=False)[2][0]
    t = d @ u
    return pts[[int(np.argmin(t)), int(np.argmax(t))]]


def outline3d(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A group's outline in 3D: (vertices (v, 3), triangles (t, 3), edges (e, 2)).

    Four or more points not in one plane: the convex hull's surface, with edges only where faces
    meet at an angle (flat faces are split into triangles, but those inner lines are left out).
    Points in one plane: the 2D hull within that plane (a fan of triangles). Points on a line, or
    two points: one edge between the extremes and no triangles. Fewer: empty.
    """
    pts = np.unique(np.asarray(points, dtype=float).reshape(-1, 3), axis=0)
    pts = pts[np.isfinite(pts).all(axis=1)]
    empty_t, empty_e = np.zeros((0, 3), int), np.zeros((0, 2), int)
    if len(pts) < 2:
        return np.zeros((0, 3)), empty_t, empty_e
    centre = pts.mean(axis=0)
    _, sv, vt = np.linalg.svd(pts - centre, full_matrices=False)
    scale = sv[0] if sv[0] > 0 else 1.0
    if len(pts) >= 4 and sv[-1] > 1e-6 * scale:
        from scipy.spatial import ConvexHull, QhullError

        try:
            h = ConvexHull(pts)
        except QhullError:
            h = None
        if h is not None:
            tri = h.simplices
            normals = h.equations[:, :3]
            edges: dict[tuple[int, int], list[int]] = {}
            for f, (a, b, c) in enumerate(tri):
                for e in ((a, b), (b, c), (c, a)):
                    edges.setdefault(tuple(sorted(e)), []).append(f)
            keep = [e for e, faces in edges.items()
                    if len(faces) != 2 or float(normals[faces[0]] @ normals[faces[1]]) < 1 - 1e-6]
            return pts, tri.astype(int), np.array(keep, dtype=int).reshape(-1, 2)
    if len(sv) >= 2 and sv[1] > 1e-6 * scale and len(pts) >= 3:        # flat: hull within the plane
        flat = (pts - centre) @ vt[:2].T
        ring = outline(flat)[:-1]
        idx = [int(np.flatnonzero((flat == q).all(axis=1))[0]) for q in ring]
        verts = pts[idx]
        tri = np.array([[0, i, i + 1] for i in range(1, len(verts) - 1)], dtype=int).reshape(-1, 3)
        edges = np.array([[i, (i + 1) % len(verts)] for i in range(len(verts))], dtype=int)
        return verts, tri, edges
    t = (pts - centre) @ vt[0]
    ends = pts[[int(np.argmin(t)), int(np.argmax(t))]]
    return ends, empty_t, np.array([[0, 1]])


def histograms_for(histograms: np.ndarray, hist_ids: Sequence[int], track_ids: Sequence[int]) -> np.ndarray:
    """State shares (from `states.state_histograms`, rows in `hist_ids` order) for `track_ids`;
    a song missing from the space gets the average shares (it then sits at the centre)."""
    row = {int(t): i for i, t in enumerate(hist_ids)}
    mean = histograms.mean(axis=0) if len(histograms) else np.zeros(histograms.shape[1])
    return np.array([histograms[row[int(t)]] if int(t) in row else mean for t in track_ids]).reshape(
        len(track_ids), histograms.shape[1])


MAX_MATRIX = 1500      # songs: beyond this the distance matrix is not drawn (memory, ordering time)


def distance_matrix(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(distances (n, n), order): Euclidean distances between the perspective vectors, and an order of
    the songs from hierarchical clustering (average linkage, optimal leaf order), so that groups of
    similar songs sit next to each other and show as blocks."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import pdist, squareform

    n = len(x)
    if n < 2 or x.shape[1] == 0:
        return np.zeros((n, n)), np.arange(n)
    condensed = pdist(x)
    if not condensed.any():
        return squareform(condensed), np.arange(n)
    order = leaves_list(linkage(condensed, method="average", optimal_ordering=True))
    return squareform(condensed), order


def nearest(x: np.ndarray, i: int, k: int = 10) -> list[tuple[int, float]]:
    """The `k` rows closest to row `i` in the full perspective vectors: (row, distance)."""
    d = np.linalg.norm(x - x[i], axis=1)
    d[i] = np.inf
    order = np.argsort(d)[:k]
    return [(int(j), float(d[j])) for j in order if np.isfinite(d[j])]


__all__ = ["CAP", "Column", "DEFAULT_ITEMS", "GROUPINGS", "group_songs", "outline", "outline3d", "split_genres", "ITEMS", "ITEM_LABELS", "PRESETS", "SongMap", "arrow_group", "block_of", "distance_matrix", "histograms_for", "nearest",
           "perspective_matrix", "song_map", "SONG_LAYOUTS", "MIN_POINTS", "align", "layout_points", "placed_map",
           "map_quality"]
