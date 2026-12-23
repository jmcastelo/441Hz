"""A walk's values over time, for the Timelines panel's *The walk* mode.

A walk (or song walk) is a row of pieces, each a stretch of a song (`shadow.Piece`: where it starts
in its song, how long it lasts there, `source_length` when stretched, and where it plays in the
walk). Any song track (`timeline.song_series`) becomes a walk track by taking, for each piece, its
song's values over its stretch and placing them at the piece's time in the walk (a stretched piece
squeezed to the time it plays). Novelty and speed are computed on the walk's own coordinates: they
show how much the sound moves at each jump; repeats and stays too, from the walk's own recurrence
plot (a song walk's returns are copies, so they repeat).

Per frame, each piece's values come from an analysis of its stretch (`frames_for(piece)`: an excerpt
of its song, or the whole song's analysis); a piece whose analysis is not ready yet keeps its
per-beat values (curves) or is left blank (images, whose per-frame rows may be finer). States and
novelty stay per beat.

Tracks only a walk has (`WALK_TRACKS`):

    walk:songs      a band per piece, in its song's colour        (kind "bands", values: track ids)
    walk:parts      a song walk's parts (B2: part B's second time) (kind "bands", values: part index)
    walk:junction   a stem at each jump, its height the junction   (kind "stems"; `marks`: returns)
    walk:groove     how much the groove changes at each jump       (kind "stems")
    walk:palette    distinct sound states played so far            (curve, per beat)
    walk:tempo      the BPM each piece plays at                    (curve, a step per piece)
    walk:gain       each piece's loudness correction (dB)          (curve, a step per piece)

No Qt.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import numpy as np

from .timeline import RECURRENCE_TRACKS, Series, SongContext, song_novelty, song_series, song_speed, track_label

WALK_TRACKS = {"walk:songs": "Songs", "walk:parts": "Parts", "walk:junction": "Junctions",
               "walk:groove": "Groove change", "walk:palette": "Palette", "walk:tempo": "Tempo",
               "walk:gain": "Gain"}
WALK_PRESET = ["walk:songs", "walk:parts", "walk:junction", "spectrogram", "states", "novelty"]
GROOVE_BEATS = 4        # groove change: the beats before a jump against the beats after it


def walk_label(key: str, emb=None) -> str:
    return WALK_TRACKS.get(key) or track_label(key, emb)


def walk_length(pieces: Sequence) -> float:
    return float(pieces[-1].at + pieces[-1].length) if pieces else 0.0


def _span(p) -> tuple[float, float, float]:
    """(start in its song, seconds there, walk seconds per song second)."""
    src = p.source_length if p.source_length > 0 else p.length
    return float(p.start), float(src), float(p.length / src) if src > 0 else 1.0


def _cut(times: np.ndarray, p) -> tuple[np.ndarray, np.ndarray]:
    """The indexes of a song's values within piece p's stretch, and their times in the walk."""
    start, src, k = _span(p)
    i = np.flatnonzero((times >= start - 1e-6) & (times < start + src - 1e-6))
    return i, p.at + (times[i] - start) * k


def piece_at(pieces: Sequence, t: float) -> int:
    """The index of the piece playing at walk time t (-1: none)."""
    starts = [p.at for p in pieces]
    i = int(np.searchsorted(starts, t, side="right")) - 1
    return i if 0 <= i < len(pieces) and t < pieces[i].at + pieces[i].length else -1


def song_time(p, t: float) -> float:
    """Walk time t (within piece p) as a time in p's song."""
    start, _src, k = _span(p)
    return start + (t - p.at) / k


def span_of(p) -> tuple[int, float, float]:
    """A piece's stretch of its song: (track id, start, end) in song seconds."""
    start, src, _k = _span(p)
    return int(p.track_id), start, start + src


def walk_series(key: str, pieces: Sequence, context: Callable[[int], SongContext], emb=None,
                per_frame: bool = False, cache: dict | None = None,
                frames_for: Callable[[object], object] | None = None) -> Series:
    """One track of a walk: `context(track_id)` gives each song's `SongContext`; `cache` keeps
    song series between calls; per frame, `frames_for(piece)` gives the analysis covering a piece
    (`features.frames.FrameFeatures`), or None while it is not ready."""
    cache = {} if cache is None else cache
    per_frame = per_frame and frames_for is not None
    label = walk_label(key, emb)
    duration = walk_length(pieces)
    if key in WALK_TRACKS:
        return _walk_track(key, pieces, context, emb, cache, label, duration)
    if key in RECURRENCE_TRACKS:
        from .recurrence import windowed_track

        times, coords, _owner = _walk_coords(pieces, context, emb.name if emb is not None else "", cache)
        k = ("walk recurrence", len(times), float(times[-1]) if len(times) else 0.0)
        if k not in cache:
            cache[k] = windowed_track(coords)
        return Series("curve", times, cache[k][0 if key == "repeats" else 1].astype(np.float32), duration, label)
    if key in ("novelty", "speed"):
        times, coords, _owner = _walk_coords(pieces, context, emb.name if emb is not None else "", cache,
                                             frames_for if per_frame and key == "speed" else None)
        if not len(times):
            return Series("curve", times, np.zeros(0, np.float32), duration, label)
        if key == "novelty":
            return Series("curve", *song_novelty(coords, times), duration, label)
        return Series("curve", times, song_speed(coords, times), duration, label, unit="/s")
    cut = []                                           # (times, values, per frame) per piece
    for p in pieces:
        ff = frames_for(p) if per_frame else None
        s = _song(key, p.track_id, context, False, cache) if ff is None else _song_frames(key, p, ff, context, cache)
        i, t = _cut(s.times, p)
        cut.append((t, s.values[i], s, s.per_frame))
    if not cut:
        return Series("curve", np.zeros(0), np.zeros(0, np.float32), duration, label)
    fine = next((s for _t, _v, s, f in cut if f), None)
    first = fine or cut[0][2]
    values = []
    for _t, v, _s, _f in cut:
        if v.ndim == 2 and fine is not None and v.shape[1] != fine.values.shape[1]:
            v = np.full((len(v), fine.values.shape[1]), np.nan, np.float32)   # finer rows: blank until analysed
        values.append(v)
    return dataclasses.replace(first, times=np.concatenate([t for t, *_ in cut]), values=np.concatenate(values),
                               duration=duration, label=label, per_frame=fine is not None)


def _song(key: str, tid: int, context, per_frame: bool, cache: dict) -> Series:
    k = (key, int(tid), per_frame)
    if k not in cache:
        cache[k] = song_series(key, context(int(tid)), per_frame)
    return cache[k]


def _song_frames(key: str, p, ff, context, cache: dict) -> Series:
    """A song track from the analysis `ff` covering piece p (an excerpt, or the whole song's)."""
    span, parts = getattr(ff, "span", None), "voice_notes" in ff.groups     # (None: the whole song's; its parts come later)
    k = (key, "frames", int(p.track_id), span, parts)
    if k not in cache:
        cache[k] = song_series(key, dataclasses.replace(context(int(p.track_id)), frames=ff, _cache={}), True)
    return cache[k]


def _walk_coords(pieces, context, space: str, cache: dict, frames_for=None):
    """(times, coordinates, piece index) of the walk in a space: per beat, or per frame for the
    pieces `frames_for` has an analysis of (and the space a model)."""
    ts, cs, owner = [], [], []
    for n, p in enumerate(pieces):
        ff = frames_for(p) if frames_for is not None else None
        k = ("coords", space, int(p.track_id), ("frames", getattr(ff, "span", None)) if ff is not None else None)
        if k not in cache:
            ctx = context(int(p.track_id))
            if ff is not None and ctx.model(space) is not None:
                cache[k] = dataclasses.replace(ctx, frames=ff, _cache={}).coords(space, True)
            else:
                cache[k] = ctx.coords(space, False)
        times, coords = cache[k]
        i, t = _cut(times, p)
        ts.append(t)
        cs.append(coords[i])
        owner.append(np.full(len(i), n))
    if not ts:
        return np.zeros(0), np.zeros((0, 1)), np.zeros(0, int)
    return np.concatenate(ts), np.concatenate(cs), np.concatenate(owner)


def _steps(pieces, values) -> tuple[np.ndarray, np.ndarray]:
    """A value per piece as a step curve (two points a piece)."""
    t = np.array([[p.at, p.at + p.length * 0.999] for p in pieces]).reshape(-1)
    return t, np.repeat(np.asarray(values, np.float32), 2)


def is_return(pieces, i: int) -> bool:
    """Piece i starts a song walk's part coming back (B2, C3…)."""
    part = getattr(pieces[i], "part", "")
    return (i > 0 and part[:1].isupper() and part[1:].isdigit() and part[1:] != "1"
            and getattr(pieces[i - 1], "part", "") != part)


def _walk_track(key, pieces, context, emb, cache, label, duration) -> Series:
    at = np.array([p.at for p in pieces], np.float64)
    if key == "walk:songs":
        return Series("bands", at, np.array([p.track_id for p in pieces], np.int64), duration, label)
    if key == "walk:parts":
        names = [getattr(p, "part", "") for p in pieces]
        letters = sorted({n[:1] for n in names if n[:1].isupper()})
        values = np.array([letters.index(n[:1]) if n[:1] in letters else -1 for n in names], np.int64)
        return Series("bands", at, values, duration, label, rows=names)
    if key == "walk:junction":
        v = np.array([np.nan] + [p.distance for p in pieces[1:]], np.float32)
        marks = np.array([is_return(pieces, i) for i in range(len(pieces))], bool)
        return Series("stems", at, v, duration, label, marks=marks)
    if key == "walk:groove":
        g = walk_series("measure:groove", pieces, context, emb, False, cache)
        owner = np.searchsorted(at, g.times + 1e-9, side="right") - 1
        v = np.full(len(pieces), np.nan, np.float32)
        for i in range(1, len(pieces)):
            before, after = g.values[owner == i - 1], g.values[owner == i]
            if len(before) and len(after):
                v[i] = float(np.linalg.norm(before[-GROOVE_BEATS:].mean(0) - after[:GROOVE_BEATS].mean(0)))
        return Series("stems", at, v, duration, label)
    if key == "walk:palette":
        st = walk_series("states", pieces, context, emb, False, cache)
        seen, out = set(), np.zeros(len(st.values), np.float32)
        for i, s in enumerate(st.values):
            if s >= 0:
                seen.add(int(s))
            out[i] = len(seen)
        return Series("curve", st.times, out, duration, label, unit="states")
    if key == "walk:tempo":
        bpm = [60.0 * max(1, getattr(p, "beats", 1)) / p.length if p.length > 0 else np.nan for p in pieces]
        return Series("curve", *_steps(pieces, bpm), duration, label, unit="BPM")
    if key == "walk:gain":
        return Series("curve", *_steps(pieces, [p.gain_db for p in pieces]), duration, label, unit="dB")
    raise KeyError(key)
