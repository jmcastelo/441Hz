"""A walk that mixes parts, over time: its values for the Timelines panel's *The walk* mode.

Where an ordinary walk plays one song at a time, here four sound together (`parts_walk.PartsPlan`), and none of them whole.
So a track is read in one of two ways:

- **From the lanes**, what belongs to a part: each piece's values come from its own song, where the piece lies in it, moved
  in key as it is played. The *Tune* from the voice's lane, the *Bass note* from the bass's, the levels of the parts from
  each its own. The levels are those heard, in dB beside the starting song's loudness: a piece's in its song, L, and what
  its song's loudness and its gain add, L + (ℓ_song + g) − ℓ_start. The *Chords* are read from the notes of the three
  pitched lanes together (`harmony.chords`), as a song's are from its own parts: so they are the chords that sound, and
  less sure where the lanes disagree.
- **From the sound of the walk itself**, all else: the spectrogram, the loudness, every measure and component, the states,
  the novelty. Nothing stored holds them, as the mixture was never a song. The walk is rendered stretch by stretch
  (`STRETCH` beats) and analysed with the very code of the songs (`hear`), and its beats, which are steady, are pooled as a
  song's are. A state is the one whose centre is nearest, which is what k-means states are.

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
from ..parts import PARTS
from .harmony import chords
from .parts import FLOOR, PLAYS, song_power
from .parts import LABELS as PART_LABELS
from .timeline import LINES, RECURRENCE_TRACKS, Series, SongContext, chord_values, is_part, song_novelty, song_series, song_speed
from .walk_timeline import GROOVE_BEATS, WALK_TRACKS, walk_label, walk_series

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


def n_beats(plan) -> int:
    return int(round(plan.length / plan.beat))


def stretches(plan) -> dict[int, tuple]:
    """The walk's stretches, each with what it is made of: while that stays the same, so does its analysis."""
    out = {}
    pieces = plan.pieces
    for k in range(-(-n_beats(plan) // STRETCH)):
        a, b = _bounds(plan, k)
        out[k] = (b, *((p.lane, p.track_id, p.start, p.at, p.length, p.bend, p.gain_db, p.fade) for p in pieces
                       if p.at < b + MARGIN and p.at + p.length > a - MARGIN))
    return out


def _bounds(plan, k: int) -> tuple[float, float]:
    return k * STRETCH * plan.beat, min((k + 1) * STRETCH, n_beats(plan)) * plan.beat


def hear(plan, sound, k: int, cfg: FeatureConfig, song: dict | None = None) -> Heard:
    """Render and analyse stretch k. `sound(track_id, part)`: a part's file; `song`: the song-wide values of the starting
    song (`FeatureStore.frame_song`), whose tuning and level the walk keeps."""
    import librosa

    from ..audition import SR
    from ..parts_sound import HEADROOM, render_parts

    rate, d = cfg.sample_rate / cfg.hop_length, plan.beat
    a, b = _bounds(plan, k)
    origin = int(max(0.0, a - MARGIN) * rate)                   # a frame: its grid is the walk's
    x = render_parts(plan, sound, (origin / rate, min(b + MARGIN, plan.length)), workers=2) / HEADROOM
    x = x.sum(axis=1) / np.sqrt(2)                              # one channel as the songs' are made (`audio.load_audio`)
    x = librosa.resample(x, orig_sr=SR, target_sr=cfg.sample_rate)
    found = frame_features(x, cfg, float(np.clip(d, 0.2, 2.0)), song=song, start=origin / rate)
    n = found.n_frames
    starts = np.arange(k * STRETCH, round(b / d)) * d
    cuts = np.minimum(np.round(np.append(starts, b) * rate).astype(int) - origin, n)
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
    step = 1 / rate if per_frame else plan.beat
    n = int(np.ceil(duration * rate - 1e-6)) if per_frame else n_beats(plan)
    times = np.arange(n) * step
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
        k = int(round(p.at / plan.beat))
        a = emb.segment_at(p.track_id, p.marks[0] + 1e-6) - emb.rows(p.track_id).start
        v = values(p)[a:a + p.beats][:max(0, len(out) - k)]
        out[k:k + len(v)] = v
    return out


def _moved(notes: np.ndarray, up: int) -> np.ndarray:
    """Notes (beats, semitones) moved up; what leaves the range is lost."""
    out = np.zeros_like(notes)
    n = notes.shape[1]
    out[:, max(0, up):n + min(0, up)] = notes[:, max(0, -up):n - max(0, up)]
    return out


def _levels(plan, part: str, emb, song: Callable[[int], SongContext], loud: Callable[[int], float]) -> np.ndarray:
    """(beats,) dB of what a lane plays, beside the starting song's loudness."""
    j, own = PARTS.index(part), loud(plan.track_id)
    v = _lane(plan, part, emb, lambda p: song(p.track_id).part_levels()[j] + loud(p.track_id) + p.gain_db - own, missing=FLOOR)
    return np.maximum(v, FLOOR)


def _lane_series(key: str, plan, context, emb, cache: dict, label: str) -> Series:
    times, duration = np.arange(n_beats(plan)) * plan.beat, plan.length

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
        if key != "parts":
            return Series("curve", times, _levels(plan, key.partition(":")[2], emb, song, loud), duration, label, unit="dB")
        order = list(PART_LABELS)[::-1]                         # an image's rows go from the bottom up
        return Series("image", times, np.stack([_levels(plan, p, emb, song, loud) for p in order], axis=1), duration, label,
                      rows=[PART_LABELS[p] for p in order], unit="dB")
    if key in LINES:
        part = LINES[key][0]

        def line(p, instruments=False):
            leaders = song(p.track_id).leaders() if key == "tune" else None
            if leaders is not None:
                return leaders.line(instruments) + p.up
            if instruments:
                return np.full(len(song(p.track_id).beat_times), np.nan)
            values = kept(key, p.track_id, lambda: song_series(key, song(p.track_id)).values)
            return np.where(song(p.track_id).part_levels()[PARTS.index(part)] > PLAYS, values + p.up, np.nan)

        own = _lane(plan, part, emb, line)
        if key == "tune":                   # where nobody sings, the instrument that leads in the song whose rest is heard
            own = np.where(np.isfinite(own), own, _lane(plan, "rest", emb, lambda p: line(p, instruments=True)))
        return Series("curve", times, own, duration, label)
    if key == "chords":
        notes, known = {}, False
        for part in ("bass", "rest", "voice"):
            def played(p, part=part):
                own = song(p.track_id).part_notes()
                if own is None:
                    return np.zeros((len(song(p.track_id).beat_times), 84), np.float32)
                return _moved(own[part]["notes"], p.up) * 10 ** (p.gain_db / 20)
            notes[part] = _lane(plan, part, emb, played, (84,), 0.0)
            known = known or bool(notes[part].any())
        return Series("chords", times, chord_values(chords(notes) if known else None, len(times)), duration, label)
    if key == "walk:songs":
        ids = np.stack([_lane(plan, part, emb, lambda p: np.full(len(emb.track_times(p.track_id)), p.track_id), missing=-1)
                        for part in PARTS], axis=1)
        return Series("lanes", times, ids.astype(np.int64), duration, label, rows=[PART_LABELS[p] for p in PARTS])
    if key == "walk:gain":
        order = list(PART_LABELS)[::-1]
        gains = [_lane(plan, part, emb, lambda p: np.full(len(emb.track_times(p.track_id)), p.gain_db)) for part in order]
        return Series("image", times, np.stack(gains, axis=1), duration, label, rows=[PART_LABELS[p] for p in order], unit="dB")
    if key == "walk:junction":                                  # 1 − how far each piece's chords agree with the others'
        pieces = [p for p in plan.pieces if p.at < duration]
        return Series("stems", np.array([p.at for p in pieces]), np.array([p.distance for p in pieces], np.float32), duration, label)
    if key == "walk:groove":
        g = _lane(plan, "drums", emb,
                  lambda p: kept(key, p.track_id, lambda: song_series("measure:groove", song(p.track_id)).values), (_width(plan, song),))
        at = np.array([round(p.at / plan.beat) for p in plan.lanes["drums"].pieces if p.at < duration], int)
        v = [np.nan if not i else float(np.linalg.norm(np.nan_to_num(g[max(0, i - GROOVE_BEATS):i]).mean(0)
                                                      - np.nan_to_num(g[i:i + GROOVE_BEATS]).mean(0))) for i in at]
        return Series("stems", at * plan.beat, np.array(v, np.float32), duration, label)
    if key == "walk:tempo":
        return Series("curve", times, np.full(len(times), 60 / plan.beat, np.float32), duration, label, unit="BPM")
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
    label = walk_label(key, emb) if key in WALK_TRACKS or emb is not None else key
    if not from_sound(key):
        return _lane_series(key, plan, context, emb, {} if cache is None else cache, label)
    ctx = context(plan.track_id)
    return _sound_series(key, plan, heard or {}, emb, ctx.get, ctx.model, per_frame, ctx.store.cfg, label)
