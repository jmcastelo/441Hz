"""One song's values over time, for the Timelines panel.

A *track* is named by a key:

    measure:<name>     any measure: a scalar one is a curve, a vector one (spectrum, harmony,
                       timbre) an image with one row per column
    spectrogram        the level per mel band in dB (an image; finer bands per frame)
    pc:<space>:<k>     component k of a space ("@" = the current space)
    states             the sound states of the current space (a colour strip)
    form               the song's labelled parts in the current space (A B A B C B; bands)
    novelty            how much the sound changes around each moment (current space)
    repeats, stays     the song's repeats (REP) and stays (LAM) over the 64 beats around each
                       beat, from its recurrence plot in the current space (`analysis.recurrence`)
    tune               the line of the song's voice or lead (`analysis.tune`), a MIDI number;
                       NaN where there is none. Read from the voice alone if the song has been separated
    bass_note          the bass's note, a MIDI number, in the same way
    chords             the chords and how sure each is (`analysis.harmony`), of a song that networks have
                       heard or that has been separated
    parts              who plays: the level of the song's four separated parts (`analysis.parts`;
                       an image, a row each), for a song that has been separated (else NaN); of a song
                       shown alone (`SongContext.alone`), its instruments too, under the rest
    river, shares      the same as streams, each as wide as it is loud (`analysis.river`): the widths,
                       which the picture stacks as they are, or as each one's share of them all
    part:<name>        the level of one of them (drums, bass, rest, voice), a curve
    score              the painted score: the notes of its bass, its voice and its instruments, those of who leads told apart
                       (`analysis.score`); a walk has none
    talk               question and answer: the two sides of its band that take turns, as streams on two sides of a line
                       (`analysis.turns`): those that are proposed, or `SongContext.sides`; a walk has none (`ONE_SONG`)
    speed              how fast the song moves through the current space

Values come per beat (the stored features and spaces: instant) or per frame (about 43 a second,
from `features.frames`, analysed when needed). States, form, novelty, repeats, stays, the chords and the parts are per
beat only.

**The lines and the parts.** The tune and the bass note of a separated song come from its voice and its bass
(`SongContext.lead`), and break where these do not play. A part that plays in less than `LEADS` of the song is not its
singer or its bass player: the line is then read from the whole mix, as for the songs that have not been separated. When its
instruments were separated too, the tune is that of whoever leads at each moment, the voice or an instrument
(`analysis.lead`), unless there is hardly any.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..chords.store import ChordStore
from ..embedding.measures import DYNAMICS, MEASURES, MODULATION, PERCUSSIVE, PITCH, measure_values, space_matrix
from ..features.extract import modulation_rows
from ..embedding.model import Embedding, EmbeddingModel
from ..features.frames import FrameFeatures
from ..features.part_notes import PITCHED, part_notes
from ..features.pitch import note_labels, notes_level
from ..features.store import FeatureStore
from ..parts import PARTS
from ..parts.store import PartsStore
from .harmony import Chords, best_chords
from .lead import LEADS, Lead, who_leads
from .parts import LABELS as PART_LABELS
from .parts import PLAYS, over_beats, plays, plays_at, under_the_rest
from .parts import label as part_label
from .river import streams
from .score import Score, song_score
from .similarity import novelty, pool, self_similarity
from .top_line import at
from .tune import BASS, BASS_MIX, LEAP_BEAT, LEAP_FRAME, MIX, VOICE, Reader, reader, tune
from .turns import Sides, Talk, side_widths, talk, why_nobody

PITCH_CLASSES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
NOVELTY_SECONDS = 10.0
MAX_NOVELTY_SEGMENTS = 2000
# The lines: the part each is read from, how, and how from the whole mix.
LINES = {"tune": ("voice", VOICE, MIX), "bass_note": ("bass", BASS, BASS_MIX)}


@dataclass
class Series:
    kind: str                       # "curve", "image", "strip", "form", "chords", "river", "talk" or "score" (walks: also "bands", "stems", "lanes")
    times: np.ndarray               # (n,) start time of each value, seconds
    values: np.ndarray              # curve (n,), image (n, d), strip (n,) state numbers (-1 = silent),
                                    # form (n,) each beat's part letter as a number (A = 0)
                                    # chords (n, 6): `chord_values`; river (n, streams): `river.streams`; talk: `turns.side_widths`
    duration: float                 # song duration, seconds
    label: str
    rows: list[str] | None = None   # image: label of each row (bottom to top); walk bands: of each band; river: the streams
    unit: str = ""
    per_frame: bool = False
    marks: np.ndarray | None = None  # walk stems: which are marked (a song walk's returns)
    source: str = ""                # a song's chords: what they were read from
    talk: Talk | None = None        # who is on each side, and how much they take turns
    score: Score | None = None      # (`values` are then how loud each of its parts, `rows`, is)
    why: str = ""                   # why there are no values, if it is not the usual


@dataclass
class SongContext:
    """What a song's tracks are computed from."""
    track_id: int
    emb: Embedding                                  # the current space
    get: Callable[[str], Embedding]                 # any space of the selection, by name
    model: Callable[[str], EmbeddingModel]          # its fitted model (for per-frame components)
    store: FeatureStore
    frames: FrameFeatures | None = None             # per-frame analysis, when available
    parts: PartsStore | None = None                 # the separated parts, of the songs that have them
    heard: ChordStore | None = None                 # what the networks heard, of the songs they have
    alone: bool = False                             # shown by itself: also with what only this song has, its instruments
    sides: Sides | None = None                      # question and answer: who is on each side, if chosen by hand
    finer: bool = True                              # the painted score and the tune have the notes that Dettato heard, if it was asked
    _cache: dict = field(default_factory=dict)

    @property
    def rows(self) -> slice:
        return self.emb.rows(self.track_id)

    @property
    def beat_times(self) -> np.ndarray:
        return self.emb.times[self.rows]

    @property
    def duration(self) -> float:
        r = self.rows
        return float(self.emb.times[r][-1] + self.emb.durations[r][-1])

    def beat_seconds(self) -> float:
        return float(np.median(self.emb.durations[self.rows]))

    def coords(self, space: str, per_frame: bool) -> tuple[np.ndarray, np.ndarray]:
        """(times, coordinates) of the song in a space; per beat for a space without a model (a
        context space: its coordinates come from the states around each beat, not from frames)."""
        key = (space, per_frame)
        if key not in self._cache:
            model = self.model(space) if per_frame else None
            if model is not None:
                x = np.nan_to_num(space_matrix(self.frames, model.measures))
                self._cache[key] = (self.frames.times, model.transform(x))
            else:
                emb = self.emb if space == self.emb.name else self.get(space)
                self._cache[key] = (emb.times[emb.rows(self.track_id)], emb.coords[emb.rows(self.track_id)])
        return self._cache[key]

    def part_levels(self) -> np.ndarray:
        """(4, beats) the level of each part in dB, NaN if the song has not been separated."""
        if "parts" not in self._cache:
            if self.parts is not None and self.parts.exists(self.track_id):
                levels = over_beats(self.parts.levels(self.track_id), self.beat_times, self.emb.durations[self.rows])
            else:
                levels = np.full((len(PARTS), len(self.beat_times)), np.nan, np.float32)
            self._cache["parts"] = levels
        return self._cache["parts"]

    def instrument_levels(self) -> tuple[tuple[str, ...], np.ndarray]:
        """The song's instruments and what is left of the rest, and (instruments, beats) the level of each in dB; none if only
        its four parts were separated."""
        if "instruments" not in self._cache:
            names, levels = (), np.zeros((0, len(self.beat_times)), np.float32)
            if self.parts is not None and self.parts.exists(self.track_id) and (found := self.parts.instruments(self.track_id)):
                names, mix = found, self.parts.levels(self.track_id)[-1:]
                levels = over_beats(np.concatenate([self.parts.instrument_levels(self.track_id), mix]), self.beat_times,
                                    self.emb.durations[self.rows])
            self._cache["instruments"] = names, levels
        return self._cache["instruments"]

    def levels(self, instruments: bool = True) -> dict[str, np.ndarray]:
        """The level of each part, and of each of the song's instruments, at each beat."""
        levels = self.part_levels()
        names, own = self.instrument_levels() if instruments else ((), levels[:0])
        return dict(zip([*PARTS, *names], [*levels, *own]))

    def part_notes(self) -> dict[str, dict[str, np.ndarray]] | None:
        """The notes of the separated bass, rest and voice; None if the song has none (yet)."""
        if "part notes" not in self._cache:
            self._cache["part notes"] = None if self.parts is None else part_notes(
                self.parts, self.track_id, self.store.cfg, len(self.beat_times))
        return self._cache["part notes"]

    def notes_of(self, name: str) -> dict[str, np.ndarray] | None:
        """The notes of the bass, the rest or the voice, or of one of the song's instruments; None if they are not known."""
        if name in PITCHED or self.parts is None:
            return (self.part_notes() or {}).get(name)
        if ("notes of", name) not in self._cache:
            found = part_notes(self.parts, self.track_id, self.store.cfg, len(self.beat_times), (name,))
            self._cache["notes of", name] = None if found is None else found[name]
        return self._cache["notes of", name]

    def lead(self, part: str) -> dict[str, np.ndarray] | None:
        """The notes of a part that carries the song's tune or its bass; None if the song has not been separated, or the
        part hardly plays."""
        if self.part_notes() is None or plays(self.parts.levels(self.track_id))[PARTS.index(part)].mean() < LEADS:
            return None
        return self.part_notes()[part]

    def leaders(self) -> Lead | None:
        """Who carries the tune at each beat; None if the song's instruments were not separated, their notes have not been
        read, or those who lead hardly play."""
        if "leaders" not in self._cache:
            self._cache["leaders"] = None if self.parts is None else who_leads(
                self.parts, self.track_id, self.store.cfg, self.beat_times, self.emb.durations[self.rows], self.finer)
        return self._cache["leaders"]

    def chords(self) -> tuple[Chords | None, str]:
        """The chords, and what they were read from (`harmony.best_chords`)."""
        def notes():
            found = self.part_notes()
            return None if found is None else {part: v["notes"] for part, v in found.items()}

        return best_chords(self.track_id, self.heard, self.beat_times, self.emb.durations[self.rows], notes, lowest=True)


BEAT_ONLY = ("states", "form", "novelty", "repeats", "stays", "chords", "score")
BAND_TRACKS = {"parts": "Who plays", "river": "River", "shares": "Shares", "talk": "Question and answer"}   # pictures of all the parts together
ONE_SONG = ("talk", "score")    # tracks that a walk does not have
RECURRENCE_TRACKS = {"repeats": "Repeats", "stays": "Stays"}
# Image tracks of pitch over octaves (C1–B7, one row per semitone): key → stored feature group.
PITCH_IMAGES = {"pitch_energy": "pitch", "notes": "notes"}


def needs_frames(key: str) -> bool:
    """Whether a track can use the per-frame analysis (`BEAT_ONLY` tracks and the parts are per beat only)."""
    return key not in BEAT_ONLY and not is_part(key)


def is_part(key: str) -> bool:
    """Whether a track is read from the song's separated parts."""
    return key in BAND_TRACKS or key.startswith("part:")


def reads_parts(key: str) -> bool:
    """Whether a track changes when the song is separated: those of the parts, the lines, the score and the chords."""
    return is_part(key) or key in LINES or key in ("chords", "score")


def track_label(key: str, emb: Embedding | None = None) -> str:
    kind, _, rest = key.partition(":")
    if kind == "measure":
        return MEASURES[rest].label if rest in MEASURES else rest
    if kind == "part":
        return PART_LABELS[rest] + (" part" if rest != "rest" else "")
    if kind == "pc":
        space, _, k = rest.rpartition(":")
        space = emb.name if space == "@" and emb is not None else space
        return f"{space} PC{int(k) + 1}"
    return {"spectrogram": "Spectrogram", "pitch_energy": "Pitch energy", "notes": "Notes", "tune": "Tune",
            "bass_note": "Bass note", "score": "Painted score", "chords": "Chords",
            "states": "Sound states", "form": "Form", "novelty": "Novelty", "speed": "Speed",
            **BAND_TRACKS, **RECURRENCE_TRACKS}.get(key, key)


def track_keys(spaces: list[str], n_components: int = 4) -> list[tuple[str, list[tuple[str, str]]]]:
    """Every track that can be added, grouped: [(group, [(label, key), ...]), ...]."""
    groups = [
        ("Sound", [("Spectrogram", "spectrogram"), ("Pitch energy", "pitch_energy"), ("Notes", "notes")] +
         [(MEASURES[m].label, f"measure:{m}") for m in ("spectrum", "harmony", "timbre")]),
        ("Pitch", [("Tune", "tune"), ("Bass note", "bass_note"), ("Painted score (separated songs)", "score"), ("Chords", "chords")] +
         [(MEASURES[m].label, f"measure:{m}") for m in ("harmonic_change", *PITCH)]),
        ("Dynamics and texture", [(MEASURES[s].label, f"measure:{s}") for s in DYNAMICS]),
        ("Percussion", [(MEASURES[m].label, f"measure:{m}") for m in PERCUSSIVE]),
        ("Modulation", [(MEASURES[m].label, f"measure:{m}") for m in MODULATION]),
        ("Parts (separated songs)", [(name, key) for key, name in BAND_TRACKS.items()] + [(track_label(f"part:{p}"), f"part:{p}") for p in PART_LABELS]),
        ("Current space", [(f"PC{k + 1}", f"pc:@:{k}") for k in range(n_components)] +
         [("Sound states", "states"), ("Form (labelled parts)", "form"), ("Novelty", "novelty"),
          ("Speed", "speed"), ("Repeats", "repeats"), ("Stays", "stays")]),
    ]
    for space in spaces:
        groups.append((f"Space '{space}'", [(f"PC{k + 1}", f"pc:{space}:{k}") for k in range(n_components)]))
    return groups


def chord_values(found: Chords | None, n: int) -> np.ndarray:
    """(n, 6) the values of a "chords" series at n beats: the plain chord's number, the chance of it, the kind to name (−1:
    the plain chord alone) and its chance if the plain chord is right, the note under it (−1: its root, or not known) and the
    chance of that. NaN where the chords are not known."""
    if found is None:
        return np.full((n, 6), np.nan, np.float32)
    kind, lowest = (np.full(n, -1) if v is None else v for v in (found.kind, found.lowest))
    kind_sure, lowest_sure = (np.zeros(n) if v is None else v for v in (found.kind_sure, found.lowest_sure))
    return np.column_stack([found.chord, found.sure, kind, kind_sure, lowest, lowest_sure]).astype(np.float32)


def band_series(key: str, times: np.ndarray, level: dict[str, np.ndarray], duration: float, label: str) -> Series:
    """One of the `BAND_TRACKS` from the level of each part, and of each instrument there is, at the beats."""
    if key != "parts":
        names, width = streams(level)
        return Series("river", times, width, duration, label, rows=names)
    instruments = [name for name in level if name not in PARTS]
    order = under_the_rest(instruments)[::-1]           # an image's rows go from the bottom up
    return Series("image", times, np.stack([level[p] for p in order], axis=1), duration, label,
                  rows=[f"· {part_label(p)}" if p in instruments else part_label(p) for p in order], unit="dB")


def song_series(key: str, ctx: SongContext, per_frame: bool = False) -> Series:
    """The values of one track for one song. Per frame only if `ctx.frames` is set."""
    per_frame = per_frame and ctx.frames is not None
    kind, _, rest = key.partition(":")
    label = track_label(key, ctx.emb)
    if key in PITCH_IMAGES:
        group = PITCH_IMAGES[key]
        if per_frame:
            src, times = ctx.frames, ctx.frames.times
        else:
            src, times = ctx.store.load(ctx.track_id, (group,)), ctx.beat_times
        values = src[group].astype(np.float32)
        if key == "notes":
            values = np.sqrt(np.maximum(values, 0.0))   # magnitudes: the root shows quieter notes too
        return Series("image", times, values, ctx.duration, label, rows=note_labels(),
                      unit="dB" if key == "pitch_energy" else "", per_frame=per_frame)
    if is_part(key):
        if key == "talk":
            return _talk(ctx, label)
        if key not in BAND_TRACKS:
            return Series("curve", ctx.beat_times, ctx.part_levels()[PARTS.index(rest)], ctx.duration, label, unit="dB")
        return band_series(key, ctx.beat_times, ctx.levels(instruments=ctx.alone), ctx.duration, label)
    if key == "score":
        return _score(ctx, label)
    if key in LINES:
        times, values, per_frame = _line(key, ctx, per_frame)
        return Series("curve", times, values.astype(np.float32), ctx.duration, label, per_frame=per_frame)
    if key == "chords":
        found, source = ctx.chords()
        return Series("chords", ctx.beat_times, chord_values(found, len(ctx.beat_times)), ctx.duration, label, source=source)
    if kind == "measure" or key == "spectrogram":
        name = rest if kind == "measure" else "mel"
        if per_frame:
            src, times = ctx.frames, ctx.frames.times
            if key == "spectrogram" and "mel_fine" in src.groups:
                name = "mel_fine"
        else:
            src = ctx.store.load(ctx.track_id, (MEASURES[name].source if name in MEASURES else name,
                                                "rms"))
            times = ctx.beat_times
        if key == "spectrogram":
            values = src[name].astype(np.float32)
            return Series("image", times, values, ctx.duration, label, rows=_band_labels(values.shape[1]),
                          unit="dB", per_frame=per_frame)
        values = measure_values(src, name)
        if MEASURES[name].scalar:
            return Series("curve", times, values[:, 0], ctx.duration, label, per_frame=per_frame)
        rows = (PITCH_CLASSES if name in ("harmony", "bass") else note_labels() if name == "pitch"
                else [f"{i}/{values.shape[1]}" for i in range(values.shape[1])] if name == "groove"
                else modulation_rows() if name == "modulation" else _band_labels(values.shape[1]) if name == "spectrum"
                else [f"{name} {i + 1}" for i in range(values.shape[1])])
        return Series("image", times, values, ctx.duration, label, rows=rows, per_frame=per_frame)
    if kind == "pc":
        space, _, k = rest.rpartition(":")
        space = ctx.emb.name if space == "@" else space
        per_frame = per_frame and ctx.model(space) is not None
        times, c = ctx.coords(space, per_frame)
        return Series("curve", times, c[:, int(k)], ctx.duration, label, per_frame=per_frame)
    if key == "states":
        emb = ctx.emb
        states = emb.states[ctx.rows] if emb.states is not None else np.full(len(ctx.beat_times), -1)
        return Series("strip", ctx.beat_times, states.astype(np.int32), ctx.duration, label)
    if key == "form":
        from .structure import beat_labels, track_structure

        n = len(ctx.beat_times)
        return Series("form", ctx.beat_times, beat_labels(track_structure(ctx.emb, ctx.track_id), n).astype(np.int32),
                      ctx.duration, label)
    if key == "novelty":
        times, c = ctx.coords(ctx.emb.name, False)
        return Series("curve", *song_novelty(c, times), ctx.duration, label)
    if key in RECURRENCE_TRACKS:
        if "recurrence" not in ctx._cache:
            from .recurrence import windowed_track

            emb, rows = ctx.emb, ctx.rows
            ctx._cache["recurrence"] = windowed_track(emb.coords[rows], ~emb.silent[rows])
        values = ctx._cache["recurrence"][0 if key == "repeats" else 1]
        return Series("curve", ctx.beat_times, values.astype(np.float32), ctx.duration, label)
    if key == "speed":
        per_frame = per_frame and ctx.model(ctx.emb.name) is not None
        times, c = ctx.coords(ctx.emb.name, per_frame)
        return Series("curve", times, song_speed(c, times), ctx.duration, label, unit="/s", per_frame=per_frame)
    raise KeyError(key)


def _talk(ctx: SongContext, label: str) -> Series:
    """Question and answer; without values, and with the reason, if nobody answers."""
    level = ctx.levels()
    known = np.isfinite(level["voice"]).any()
    found = talk(level, ctx.sides) if known else None
    if found is None:
        return Series("talk", ctx.beat_times, np.full((len(ctx.beat_times), 1), np.nan, np.float32), ctx.duration, label,
                      why=why_nobody(level, ctx.sides) if known else "")
    return Series("talk", ctx.beat_times, side_widths(level, found.sides), ctx.duration, label, rows=found.sides.streams, talk=found)


def _score(ctx: SongContext, label: str) -> Series:
    """The painted score; without values if its notes are not known."""
    found = None if ctx.parts is None else song_score(ctx.parts, ctx.track_id, ctx.store.cfg, ctx.beat_times,
                                                      ctx.emb.durations[ctx.rows], ctx.leaders(), ctx.finer)
    if found is None:
        return Series("score", ctx.beat_times, np.full((len(ctx.beat_times), 1), np.nan, np.float32), ctx.duration, label)
    return Series("score", ctx.beat_times, found.level.T.astype(np.float32), ctx.duration, label, rows=list(found.names), score=found)


def _line(key: str, ctx: SongContext, per_frame: bool) -> tuple[np.ndarray, np.ndarray, bool]:
    """(times, MIDI numbers, per frame) of the tune or the bass note. The frames of a part are analysed after the mix's
    (`features.part_notes.add_part_frames`): until they are there the line is per beat."""
    part, alone, mixed = LINES[key]
    if key == "tune" and (leaders := ctx.leaders()) is not None:
        return _led(ctx, leaders, per_frame)
    lead = ctx.lead(part)
    if lead is None:
        if per_frame:
            notes = ctx.frames["notes"]
            level = ctx.frames.song.get("notes_level", notes_level(notes))      # an excerpt's: the whole song's
            return ctx.frames.times, tune(notes, ctx.frames["pitch"], level, LEAP_FRAME, mixed), True
        src = ctx.store.load(ctx.track_id, ("notes", "pitch"))
        return ctx.beat_times, tune(src["notes"], src["pitch"], leap=LEAP_BEAT, reader=mixed), False
    if per_frame and f"{part}_notes" in ctx.frames.groups:
        return ctx.frames.times, _of_part(ctx, part, notes_level(lead["notes"]), alone), True
    values = tune(lead["notes"], lead["pitch"], leap=LEAP_BEAT, reader=alone)
    return ctx.beat_times, np.where(ctx.part_levels()[PARTS.index(part)] > PLAYS, values, np.nan), False


def _of_part(ctx: SongContext, part: str, level: float, by: Reader) -> np.ndarray:
    """The line of a part, or of an instrument, per frame; `level`, of its notes in the whole song."""
    return _where_it_plays(ctx, part, tune(ctx.frames[f"{part}_notes"], ctx.frames[f"{part}_pitch"], level, LEAP_FRAME, by))


def _where_it_plays(ctx: SongContext, part: str, values: np.ndarray) -> np.ndarray:
    """The `values` (frames,) of a part or an instrument, NaN where it does not play."""
    levels, row = ctx.parts.levels(ctx.track_id), PARTS.index(part) if part in PARTS else 0
    if part not in PARTS:
        own = ctx.parts.instruments(ctx.track_id).index(part)
        levels = np.stack([ctx.parts.instrument_levels(ctx.track_id)[own], levels[-1]])
    return np.where(plays_at(levels, row, ctx.frames.times), values, np.nan)


def _led(ctx: SongContext, leaders: Lead, per_frame: bool) -> tuple[np.ndarray, np.ndarray, bool]:
    """As `_line`, the tune of whoever leads. Of those whose frames are not there yet it is per beat; a line of the finer notes
    (`Lead.tops`) needs none."""
    read = [name for name in leaders.names if per_frame and name not in leaders.tops and f"{name}_notes" in ctx.frames.groups]
    if not per_frame or not (read or leaders.tops):
        return ctx.beat_times, leaders.tune, False
    times = ctx.frames.times
    beat = np.clip(np.searchsorted(ctx.beat_times, times, side="right") - 1, 0, len(leaders.who) - 1)
    lines = {name: _where_it_plays(ctx, name, at(top, times)) for name, top in leaders.tops.items()}
    notes = part_notes(ctx.parts, ctx.track_id, ctx.store.cfg, len(ctx.beat_times), read)
    lines |= {name: _of_part(ctx, name, notes_level(notes[name]["notes"]), reader(name)) for name in read}
    values = leaders.tune[beat]
    for name, line in lines.items():
        values = np.where(leaders.who[beat] == leaders.names.index(name), line, values)
    return times, values, True


def song_novelty(coords: np.ndarray, times: np.ndarray, kernel_seconds: float = NOVELTY_SECONDS
                 ) -> tuple[np.ndarray, np.ndarray]:
    """(times, novelty) as in the Song panel: self-similarity, then a checkerboard kernel."""
    x, t = pool(coords.astype(np.float64), times, MAX_NOVELTY_SEGMENTS)
    seg = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    k = max(4, int(round(kernel_seconds / max(seg, 1e-3))) // 2 * 2)
    return t, novelty(self_similarity(x), kernel_size=k)


def song_speed(coords: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Distance moved in the space per second, at each step (the first repeats the second)."""
    if len(coords) < 2:
        return np.zeros(len(coords), np.float32)
    v = np.linalg.norm(np.diff(coords, axis=0), axis=1) / np.maximum(np.diff(times), 1e-3)
    return np.concatenate([v[:1], v]).astype(np.float32)


def smooth(series: Series, seconds: float) -> Series:
    """Moving average over about `seconds` (curves, images and rivers; strips are left as they are). Where a track has
    no value it keeps none, and its neighbours are averaged without it."""
    if seconds <= 0 or series.kind not in ("curve", "image", "river", "talk") or len(series.times) < 3:
        return series
    step = float(np.median(np.diff(series.times)))
    size = int(round(seconds / max(step, 1e-3)))
    if size < 2:
        return series
    values = series.values.astype(np.float64)
    gaps = ~np.isfinite(values)
    if gaps.any():
        held = uniform_filter1d(np.where(gaps, 0.0, 1.0), size, axis=0, mode="nearest")
        total = uniform_filter1d(np.where(gaps, 0.0, values), size, axis=0, mode="nearest")
        out = np.where(gaps, np.nan, total / np.maximum(held, 1e-9)).astype(np.float32)
        return dataclasses.replace(series, values=out)
    out = uniform_filter1d(values, size, axis=0, mode="nearest").astype(np.float32)
    return dataclasses.replace(series, values=out)


def _band_labels(n: int, fmin: float = 30.0, fmax: float = 11000.0) -> list[str]:
    import librosa

    freqs = librosa.mel_frequencies(n + 2, fmin=fmin, fmax=fmax)[1:-1]
    return [f"{f / 1000:.1f} kHz" if f >= 1000 else f"{f:.0f} Hz" for f in freqs]


# --- several songs on one time axis ------------------------------------------------------

def resample(series: Series, grid: np.ndarray, song_times: np.ndarray) -> np.ndarray:
    """Values at `song_times` (seconds in this song; NaN = none), e.g. a common grid mapped back
    into the song. Curves are interpolated, strips, forms, images and chords take the value in force."""
    ok = np.isfinite(song_times) & (song_times >= 0) & (song_times <= series.duration)
    if series.kind == "curve":
        out = np.full(len(grid), np.nan, np.float32)
        out[ok] = np.interp(song_times[ok], series.times, series.values)
        return out
    idx = np.clip(np.searchsorted(series.times, song_times[ok], side="right") - 1, 0, len(series.times) - 1)
    if series.kind in ("strip", "form"):
        out = np.full(len(grid), -2, np.int32)           # -2: outside the song
        out[ok] = series.values[idx]
        return out
    out = np.full((len(grid), series.values.shape[1]), np.nan, np.float32)
    out[ok] = series.values[idx]
    return out
