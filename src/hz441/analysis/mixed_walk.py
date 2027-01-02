"""A walk that mixes parts, over time: its values for the Timelines panel's *The walk* mode.

Where an ordinary walk plays one song at a time, here four sound together (`parts_walk.PartsPlan`), and none of them whole.
So a track is read in one of two ways:

- **From the lanes**, what belongs to a part: each piece's values come from its own song, where the piece lies in it, moved
  in key as it is played; and in it from the part or the instrument that plays there (`PartPiece.source`), whatever the lane is
  called.
  The *Tune* is that of the voice's lane, a singer's or an instrument's line, and where that rests the line of whoever leads
  in the song that carries the harmony, if it is heard there: any instrument in the rest, but in the place of the rest only itself.
  The *Bass note* is that of the bass's lane, and the curves of the parts are the levels of the four lanes.
  *Who plays*, the *River* and the *Shares* tell the instruments apart: a row, or a stream, for each part and each instrument
  that plays in the walk, wherever it does; the same one in two lanes at once, of two songs, sounds as loud as both together.
  The levels are those heard, in dB beside the starting song's loudness: a piece's in its song, L, and what
  its song's loudness and its gain add, L + (ℓ_song + g) − ℓ_start. The *Chords* are read from the notes of the three
  pitched lanes together (`harmony.chords`), as a song's are from its own parts: so they are the chords that sound, and
  less sure where the lanes disagree.
- **From the sound of the walk itself**, all else: the spectrogram, the loudness, every measure and component, the states,
  the novelty. Nothing stored holds them, as the mixture was never a song. The walk is rendered stretch by stretch
  (`STRETCH` beats) and analysed with the very code of the songs (`hear`), and what falls in each of its beats is pooled as in
  a song's. A state is the one whose centre is nearest, which is what k-means states are.

No Qt.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from ..config import FeatureConfig
from ..embedding.model import DEFAULT_SILENCE_DB
from ..features.extract import _STD_SCALES, _segment_mean, _segment_std, groove_segments
from ..features.frames import MARGIN, FrameFeatures, frame_features
from ..lanes import FOUR, others_may
from ..parts import PARTS
from .harmony import chords
from .parts import FLOOR, PLAYS, song_power
from .parts import LABELS as PART_LABELS
from .parts import label as part_label
from .river import ORDER
from .timeline import (BAND_TRACKS, LINES, RECURRENCE_TRACKS, Series, SongContext, band_series, chord_values, is_part, song_novelty,
                       song_series, song_speed)
from .walk_timeline import GROOVE_BEATS, walk_label, walk_series

STRETCH = 32            # beats analysed at a time
NOT_A_SONG = "this space cannot place a sound that is not in the library"
OF_LANES = {"chords", "form", "walk:songs", "walk:parts", "walk:junction", "walk:groove", "walk:tempo", "walk:gain", *LINES}


def from_sound(key: str) -> bool:
    """Whether a track is read from the walk's own sound (`hear`), and not from its lanes."""
    return key not in OF_LANES and not is_part(key)


# --- the sound of the walk ------------------------------------------------------------------

@dataclass
class Heard:
    """The analysis of a stretch of the walk: its feature groups per beat and per frame."""
    beat: int                       # the first one, counted from the walk's start
    beats: dict[str, np.ndarray]
    frame: int                      # the first one, on the walk's own grid of frames
    frames: dict[str, np.ndarray]


def players(plan) -> list[str]:
    """The parts and the instruments that play in a walk, from the foot up; the four parts always, as they begin it."""
    there = {*PARTS, *(p.source for p in plan.pieces)}
    return [name for name in ORDER if name in there]


def lane_labels(plan) -> dict[str, str]:
    """The names of the lanes beside a picture: those of the parts, or *Harmony* and *Tune* where instruments may play; an added one has its own."""
    return {key: name if key not in FOUR or others_may(key, plan.names) else PART_LABELS[FOUR[key].part] for key, name in plan.names.items()}


def mixed_label(key: str, plan, emb=None) -> str:
    """The name of a track of this walk: the level of a lane that others may play in is not that of a part."""
    lane = key.partition(":")[2]
    if key.startswith("part:") and lane in plan.names and (lane not in FOUR or others_may(lane, plan.names)):
        return f"{plan.names[lane]} level"
    return walk_label(key, emb)


def n_beats(plan) -> int:
    return plan.beat_at(plan.length)


def beat_times(plan) -> np.ndarray:
    """(n_beats + 1,) when each beat of the walk starts (s), and where the last ends."""
    return plan.when(np.arange(n_beats(plan) + 1))


def stretches(plan) -> dict[int, tuple]:
    """The walk's stretches, each with what it is made of: while that stays the same, so does its analysis."""
    out = {}
    pieces, times = plan.pieces, beat_times(plan)
    for k in range(-(-(len(times) - 1) // STRETCH)):
        beats = times[k * STRETCH:(k + 1) * STRETCH + 1]
        a, b = beats[0], beats[-1]
        out[k] = (*beats.tolist(), *((p.lane, p.source, p.track_id, p.start, p.at, p.length, p.bend, p.gain_db, p.turn, p.fade) for p in pieces
                       if p.at < b + MARGIN and p.at + p.length > a - MARGIN))
    return out


def hear(plan, sound, k: int, cfg: FeatureConfig, song: dict | None = None) -> Heard:
    """Render and analyse stretch k. `sound(track_id, part)`: a part's file; `song`: the song-wide values of the starting
    song (`FeatureStore.frame_song`), whose tuning and level the walk keeps."""
    import librosa

    from ..audition import SR
    from ..parts_sound import HEADROOM, render_parts

    rate, times = cfg.sample_rate / cfg.hop_length, beat_times(plan)[k * STRETCH:(k + 1) * STRETCH + 1]
    a, b = float(times[0]), float(times[-1])
    origin = int(max(0.0, a - MARGIN) * rate)                   # a frame: its grid is the walk's
    x = render_parts(plan, sound, (origin / rate, min(b + MARGIN, plan.length)), workers=2) / HEADROOM
    x = x.sum(axis=1) / np.sqrt(2)                              # one channel as the songs' are made (`audio.load_audio`)
    x = librosa.resample(x, orig_sr=SR, target_sr=cfg.sample_rate)
    found = frame_features(x, cfg, float(np.clip((b - a) / (len(times) - 1), 0.2, 2.0)), song=song, start=origin / rate)
    n = found.n_frames
    cuts = np.minimum(np.round(times * rate).astype(int) - origin, n)
    end = max(int(cuts[-1]), int(cuts[-2]) + 1)
    groups = {name: v.T for name, v in found.groups.items() if name != "mel_fine"}
    beats = {name: _segment_mean(v[:, :end], cuts[:-1]) for name, v in groups.items()}
    for name, scale in _STD_SCALES.items():
        beats[f"{name}_std"] = _segment_std(scale(groups[name][:, :end]), cuts[:-1])
    beats["groove"] = groove_segments(groups["p_onset"][0][:end], cuts[:-1], rate)
    middle = np.minimum((cuts[:-1] + cuts[1:]) // 2, n - 1)     # the modulation is read over a window centred on the beat
    beats["modulation"] = found["modulation"][middle]
    first, last = int(np.ceil(a * rate - 1e-6)), int(np.ceil(b * rate - 1e-6))
    return Heard(k * STRETCH, beats, first, {name: v[first - origin:last - origin] for name, v in found.groups.items()})


@dataclass
class _Rows(FrameFeatures):
    """Feature rows at any times, in the place of a song's frames."""
    at: np.ndarray | None = None

    @property
    def times(self) -> np.ndarray:
        return self.at


def _sound_series(key: str, plan, heard: Mapping[int, Heard], emb, get, model, per_frame: bool, cfg: FeatureConfig, label: str
                  ) -> Series:
    """A track of the walk's own sound; NaN (or a silent state) where it has not been analysed yet."""
    per_frame = per_frame and key not in ("states", "novelty", "walk:palette") and key not in RECURRENCE_TRACKS
    duration, rate = plan.length, cfg.sample_rate / cfg.hop_length
    times = np.arange(int(np.ceil(duration * rate - 1e-6))) / rate if per_frame else beat_times(plan)[:-1]
    n = len(times)
    parts = [heard[k] for k in sorted(heard)]
    rows = [(h.frame, h.frames) if per_frame else (h.beat, h.beats) for h in parts]
    if not rows:
        return Series("curve", times, np.full(n, np.nan, np.float32), duration, label)
    where = np.concatenate([np.arange(a, a + len(g["rms"])) for a, g in rows])
    inside = where < n
    where = where[inside]
    found = _Rows(rate, {name: np.concatenate([g[name] for _, g in rows])[inside] for name in rows[0][1]}, duration,
                  at=times[where])
    ctx = SongContext(plan.track_id, emb, get, model, None, found)

    def coords() -> np.ndarray:
        if model(emb.name) is None:
            raise ValueError(NOT_A_SONG)
        return ctx.coords(emb.name, True)[1]

    def spread(values: np.ndarray, missing=np.nan) -> np.ndarray:
        out = np.full((n, *values.shape[1:]), missing, values.dtype)
        out[where] = values
        return out

    if key in ("states", "walk:palette"):
        if emb.state_centers is None or not len(emb.state_centers):
            return Series("strip", times, np.full(n, -1, np.int32), duration, label)
        c, centres = coords().astype(np.float64), np.asarray(emb.state_centers, np.float64)
        away = (c ** 2).sum(1)[:, None] - 2 * c @ centres.T + (centres ** 2).sum(1)
        states = np.where(20 * np.log10(np.maximum(found["rms"][:, 0], 1e-10)) < DEFAULT_SILENCE_DB, -1, away.argmin(1))
        states = spread(states.astype(np.int32), -1)
        if key == "states":
            return Series("strip", times, states, duration, label)
        first = np.zeros(n, bool)
        seen, at = np.unique(states, return_index=True)
        first[at[seen >= 0]] = True
        return Series("curve", times, np.cumsum(first).astype(np.float32), duration, label, unit="states")
    if key == "novelty":
        return Series("curve", *song_novelty(coords(), found.at), duration, label)
    if key in RECURRENCE_TRACKS:
        from .recurrence import windowed_track

        values = windowed_track(coords())[0 if key == "repeats" else 1]
        return Series("curve", times, spread(values.astype(np.float32)), duration, label)
    if key == "speed":
        return Series("curve", times, spread(song_speed(coords(), found.at)), duration, label, unit="/s", per_frame=per_frame)
    if key.startswith("pc:"):
        space = key[3:].rpartition(":")[0]
        if model(emb.name if space == "@" else space) is None:
            raise ValueError(NOT_A_SONG)
    s = song_series(key, ctx, True)
    return dataclasses.replace(s, times=times, values=spread(s.values), duration=duration, label=label, per_frame=per_frame)


# --- the lanes ------------------------------------------------------------------------------

def _lane(plan, part: str, emb, values: Callable[[object], np.ndarray], shape: tuple = (), missing=np.nan) -> np.ndarray:
    """(the walk's beats, …): the values(piece) of each of a lane's pieces, one for each of its song's beats, where the
    piece plays them."""
    out = np.full((n_beats(plan), *shape), missing, np.float32)
    for p in plan.lanes[part].pieces:
        k = p.on
        a = emb.segment_at(p.track_id, p.marks[0] + 1e-6) - emb.rows(p.track_id).start
        v = values(p)[a:a + p.beats][:max(0, len(out) - k)]
        out[k:k + len(v)] = v
    return out


def _turns(plan, part: str) -> np.ndarray:
    """(beats,) how much louder (dB) than on the whole its pieces are in each beat, where their loudness glides (`PartPiece.turn`)."""
    out = np.zeros(n_beats(plan), np.float32)
    for p in plan.lanes[part].pieces:
        if p.turn:
            cuts = np.array(p.laid) if p.laid else np.linspace(0, p.length, p.beats + 1)
            v = p.louder((cuts[:-1] + cuts[1:]) / 2)[:max(0, len(out) - p.on)]
            out[p.on:p.on + len(v)] = v
    return out


def _moved(notes: np.ndarray, up: int) -> np.ndarray:
    """Notes (beats, semitones) moved up; what leaves the range is lost."""
    out = np.zeros_like(notes)
    n = notes.shape[1]
    out[:, max(0, up):n + min(0, up)] = notes[:, max(0, -up):n - max(0, up)]
    return out


def _levels(plan, part: str, emb, song: Callable[[int], SongContext], loud: Callable[[int], float], only: str = "") -> np.ndarray:
    """(beats,) dB of what a lane plays, beside the starting song's loudness; or of one part or instrument in it, `only`."""
    own = loud(plan.track_id)

    def level(p) -> np.ndarray:
        found, n = song(p.track_id).levels(), len(song(p.track_id).beat_times)
        if only and p.source != only:
            return np.full(n, FLOOR)
        return found.get(p.source, np.full(n, np.nan)) + loud(p.track_id) + p.gain_db - own
    found = np.maximum(_lane(plan, part, emb, level, missing=FLOOR), FLOOR)
    return np.where(found > FLOOR, np.maximum(found + _turns(plan, part), FLOOR), found)


def _band(plan, emb, song, loud) -> dict[str, np.ndarray]:
    """{part or instrument: (beats,) dB of it, in whichever lanes it plays}: two at once are as loud as both together."""
    out = {}
    for name in players(plan):
        lanes = [key for key, lane in plan.lanes.items() if key == name or any(p.source == name for p in lane.pieces)]
        found = np.stack([_levels(plan, part, emb, song, loud, name) for part in lanes])
        power = np.where(found <= FLOOR, 0, 10 ** (found / 10)).sum(axis=0)     # (not known: neither)
        out[name] = np.maximum(10 * np.log10(np.maximum(power, 1e-12)), FLOOR).astype(np.float32)
    return out


def _lane_series(key: str, plan, context, emb, cache: dict, label: str) -> Series:
    edges, duration = beat_times(plan), plan.length
    times = edges[:-1]

    def kept(name, tid, make):
        k = ("mixed", name, int(tid))
        if k not in cache:
            cache[k] = make()
        return cache[k]

    def song(tid) -> SongContext:
        return kept("song", tid, lambda: context(int(tid)))

    def loud(tid) -> float:
        def read():
            store = song(tid).parts
            if store is None or not store.exists(int(tid)):
                return float("nan")
            return 10 * np.log10(max(song_power(store.levels(int(tid))), 1e-12))
        return kept("loud", tid, read)

    if is_part(key):
        if key not in BAND_TRACKS:
            return Series("curve", times, _levels(plan, key.partition(":")[2], emb, song, loud), duration, label, unit="dB")
        band = _band(plan, emb, song, loud)
        if key != "parts":
            return band_series(key, times, band, duration, label)
        return Series("image", times, np.stack([*band.values()], axis=1), duration, label, rows=[part_label(name) for name in band],
                      unit="dB")
    if key in LINES:
        part = LINES[key][0]

        def line(p):
            """That of who plays in the lane, wherever it does."""
            leaders, n = song(p.track_id).leaders() if key == "tune" else None, len(song(p.track_id).beat_times)
            if leaders is not None and p.source in leaders.names:
                return leaders.lines[leaders.names.index(p.source)] + p.up
            if p.source != part:
                return np.full(n, np.nan)
            values = kept(key, p.track_id, lambda: song_series(key, song(p.track_id)).values)
            return np.where(song(p.track_id).part_levels()[PARTS.index(part)] > PLAYS, values + p.up, np.nan)

        def under(p):
            """That of the instrument that leads in the song that carries the harmony, where it is heard."""
            leaders, n = song(p.track_id).leaders(), len(song(p.track_id).beat_times)
            if leaders is None:
                return np.full(n, np.nan)
            heard = p.source == "rest" or np.array(leaders.names)[leaders.who] == p.source
            return np.where(heard, leaders.line(instruments=True), np.nan) + p.up

        own = _lane(plan, part, emb, line)
        if key == "tune":
            own = np.where(np.isfinite(own), own, _lane(plan, "rest", emb, under))
        return Series("curve", times, own, duration, label)
    if key == "chords":
        notes, known = {}, False
        for lane, kind in ((lane, kind) for lane, kind in plan.kinds.items() if kind.notes):
            def played(p):
                own = song(p.track_id).notes_of(p.source)
                if own is None:
                    return np.zeros((len(song(p.track_id).beat_times), 84), np.float32)
                return _moved(own["notes"], p.up) * 10 ** (p.gain_db / 20)
            own = _lane(plan, lane, emb, played, (84,), 0.0) * 10 ** (_turns(plan, lane)[:, None] / 20)
            notes[kind.part] = notes.get(kind.part, 0) + own
            known = known or bool(own.any())
        return Series("chords", times, chord_values(chords(notes) if known else None, len(times)), duration, label)
    if key == "walk:songs":
        ids = np.stack([_lane(plan, part, emb, lambda p: np.full(len(emb.track_times(p.track_id)), p.track_id), missing=-1)
                        for part in plan.lanes], axis=1)
        return Series("lanes", times, ids.astype(np.int64), duration, label, rows=[lane_labels(plan)[p] for p in plan.lanes])
    if key == "walk:gain":
        order = list(plan.lanes)
        gains = [_lane(plan, part, emb, lambda p: np.full(len(emb.track_times(p.track_id)), p.gain_db)) + _turns(plan, part) for part in order]
        return Series("image", times, np.stack(gains, axis=1), duration, label, rows=[lane_labels(plan)[p] for p in order], unit="dB")
    if key == "walk:junction":                                  # 1 − how far each piece's chords agree with the others'
        pieces = [p for p in plan.pieces if p.at < duration]
        return Series("stems", np.array([p.at for p in pieces]), np.array([p.distance for p in pieces], np.float32), duration, label)
    if key == "walk:groove":
        g = _lane(plan, "drums", emb,
                  lambda p: kept(key, p.track_id, lambda: song_series("measure:groove", song(p.track_id)).values), (_width(plan, song),))
        at = np.array([p.on for p in plan.lanes["drums"].pieces if p.at < duration], int)
        v = [np.nan if not i else float(np.linalg.norm(np.nan_to_num(g[max(0, i - GROOVE_BEATS):i]).mean(0)
                                                      - np.nan_to_num(g[i:i + GROOVE_BEATS]).mean(0))) for i in at]
        return Series("stems", times[at], np.array(v, np.float32), duration, label)
    if key == "walk:tempo":
        return Series("curve", times, (60 / np.diff(edges)).astype(np.float32), duration, label, unit="BPM")
    # What is left has a meaning in one song only: the one whose rest sounds.
    s = walk_series(key, plan.lanes["rest"].pieces, context, emb, False, cache)
    here = s.times < duration                                   # (the rest is planned further than the others)
    return dataclasses.replace(s, times=s.times[here], values=s.values[here], duration=duration,
                               rows=None if key == "walk:parts" else s.rows)


def _width(plan, song) -> int:
    return song_series("measure:groove", song(plan.track_id)).values.shape[1]


def mixed_series(key: str, plan, context: Callable[[int], SongContext], emb, heard: Mapping[int, Heard] | None = None,
                 per_frame: bool = False, cache: dict | None = None) -> Series:
    """One track of a walk that mixes parts. `context(track_id)`: each song's `SongContext`; `heard`: the analyses of the
    walk's own sound that are ready, by stretch."""
    label = mixed_label(key, plan, emb)
    if not from_sound(key):
        return _lane_series(key, plan, context, emb, {} if cache is None else cache, label)
    ctx = context(plan.track_id)
    return _sound_series(key, plan, heard or {}, emb, ctx.get, ctx.model, per_frame, ctx.store.cfg, label)
