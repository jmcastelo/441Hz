"""What the pictures of a song draw (`PictureData`), made from the current space for any song and any options.

No controls here: a picture's options come as arguments, so the same song can be drawn in several ways, and several songs in
one, side by side. What is made is kept until another space is loaded.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from ..analysis import key_path as KP
from ..analysis import portrait as P
from ..analysis import rhythm_wheel as RW
from ..analysis import tapestry as T
from ..analysis.band_wheel import STRUCK, BandWheel, band_wheel, ring_names, starts_of
from ..analysis.comes_back import TUNE, song_returns, song_tune
from ..analysis.lead import has_tops, who_leads
from ..analysis.lead_portrait import LeadPortrait, lead_portrait
from ..analysis.parts import label, over_beats, song_levels
from ..analysis.recurrence import MAX_BEATS, MIN_BEATS, song_pairs
from ..analysis.river import streams
from ..analysis.score import song_score
from ..analysis.turns import side_widths, talk, why_nobody
from ..features.part_notes import FINE, GROUPS, STARTS, drum_hits, part_starts, unread
from .river import RiverShape
from .score import ScoreShape
from .song_squares import Beats, RecurrenceSquare, ReturnsSquare, SimilaritySquare, part_colours
from .state import AppState
from .talk import TalkShape
from .tapestry_view import Weave, WeaveContext, key_loudness, make_weave

NO_SPACE = "No space loaded"
NO_SONG = "No song: click one in Songs"
NO_PERCUSSION = "This space has no percussive measures (refit it to draw rhythm wheels)"
NO_INSTRUMENTS = "The instruments of this song have not been separated yet (Music → Library…)"
NOT_READ = "The notes of its instruments have not been read yet (it is done in the background, once)"
NO_LEADER = "Nobody is known to lead in this song"
NOT_SEPARATED = "This song has not been separated into parts yet (Music → Library…)"
PARTS_NOT_READ = "The notes of its parts have not been read yet (it is done in the background, once)"
NO_TUNE = "Its tune is too short to come back"
TOO_LITTLE = "Its parts play too little"
ALL_UNSURE = "All of these notes are less sure ones, and those are left out"
SCORE_RANGE = 24, 96            # MIDI: the painted score of every song has room for the notes from C1 to under C7
LENGTH = f"Recurrence needs {MIN_BEATS} to {MAX_BEATS} beats that sound"
EVERY = "every"         # of what comes back: all the parts together (beside the name of one, and `TUNE`)
KEPT = 64               # squares, the last ones asked for: they are larger than the rest


@dataclass(frozen=True)
class Rows:
    """How a tapestry lays the beats in rows."""
    beats: int = 0                  # in reading order, so many a row (0: by parts, in whole groups of beats)
    bars: int = 0                   # by parts: the groups a row (0: as makes it about square)
    group: int | None = None        # the group of beats (None: the rhythm's own), and by how many beats it is turned, …
    turn: int = 0                   # … as in the rhythm wheel


class PictureData:
    def __init__(self, state: AppState):
        self.state = state
        self._of = None                             # the space they were made from
        self._made: dict[tuple, object] = {}        # (what, …) → it
        self._squares: OrderedDict[tuple, object] = OrderedDict()       # the same, of the `KEPT` last

    # --- the space ---

    def _keep(self, key: tuple, make: Callable):
        """What was made under `key`, or `make(space)` if it was not; None without a space."""
        emb = self.state.embedding
        if self._of is not emb:
            self._made.clear()
            self._squares.clear()
            self._of = emb
        if emb is None:
            return None
        if key not in self._made:
            self._made[key] = make(emb)
        return self._made[key]

    def _keep_square(self, key: tuple, make: Callable):
        """The same, for a while."""
        emb = self.state.embedding
        if self._of is not emb or key not in self._squares:
            self._squares[key] = self._keep(key, make)
            self._made.pop(key, None)
        self._squares.move_to_end(key)
        while len(self._squares) > KEPT:
            self._squares.popitem(last=False)
        return self._squares.get(key)

    def has(self, tid: int) -> bool:
        emb = self.state.embedding
        return emb is not None and tid >= 0 and tid in emb

    def every_song(self) -> list[int]:
        """The songs of the space."""
        emb = self.state.embedding
        return [] if emb is None else emb.track_ids.tolist()

    def nothing(self) -> str:
        """Why no song is drawn."""
        return NO_SPACE if self.state.embedding is None else NO_SONG

    def scales(self) -> P.Scales | None:
        """The scales every portrait of the space is drawn on."""
        return self._keep(("scales",), P.scales)

    def rhythm_scales(self) -> RW.RhythmScales | None:
        """The scales every wheel of the space is drawn on; None in a space without percussive measures."""
        return self._keep(("rhythm scales",), RW.rhythm_scales)

    def weave_context(self) -> WeaveContext | None:
        return self._keep(("weave context",), lambda emb: WeaveContext(emb, self.state.state_palette(emb)))

    def forget_weaves(self) -> None:
        """The colours of the states changed: tapestries are woven again."""
        self._made = {key: made for key, made in self._made.items() if key[0] not in ("weave", "weave context")}

    # --- a song ---

    def portrait(self, tid: int, smooth: bool = False) -> P.Portrait | None:
        if not self.has(tid):
            return None
        return self._keep(("portrait", tid, smooth), lambda emb: P.song_portrait(emb, tid, self.scales(), smooth=smooth))

    def lead(self, tid: int, smooth: bool = False, finer: bool = True) -> LeadPortrait | None:
        """The portrait of who leads in the song (some 20 ms; not kept: its parts and notes may change); None if it is not known. With
        the `finer` notes for whom they are better, if it has them."""
        if not self.has(tid):
            return None
        project, beats = self.state.project, self._times(tid)
        try:
            lead = who_leads(project.parts, tid, project.cfg, *beats, finer)
        except (OSError, ValueError):               # removed meanwhile, or damaged
            return None
        return None if lead is None else lead_portrait(tid, *beats, lead, smooth)

    def _times(self, tid: int) -> tuple[np.ndarray, np.ndarray]:
        """The times and durations of the song's beats."""
        emb = self.state.embedding
        return emb.times[emb.rows(tid)], emb.durations[emb.rows(tid)]

    def heard_notes(self, tids: Iterable[int]) -> bool:
        """Whether Dettato has heard the notes of one of these songs."""
        return self.state.project is not None and any(self.state.project.parts.has_played(t) for t in tids if t >= 0)

    def finer_tune(self, tids: Iterable[int]) -> bool:
        """Whether the tune of one of these songs has finer notes."""
        return self.state.project is not None and any(has_tops(self.state.project.parts, t) for t in tids if t >= 0)

    def score(self, tid: int, of: str = EVERY, finer: bool = True, sure: bool = False, outlined: bool = False) -> ScoreShape | None:
        """The painted score of the song, of every part, of who leads (`TUNE`) or of one part (some 40 ms; not kept, as who leads); None
        if it is not known, or has no notes. From the `finer` notes if it has them: only the `sure` ones, or the others `outlined`."""
        if not self.has(tid):
            return None
        project, beats = self.state.project, self._times(tid)
        try:
            found = song_score(project.parts, tid, project.cfg, *beats, who_leads(project.parts, tid, project.cfg, *beats, finer), finer)
        except (OSError, ValueError):               # removed meanwhile, or damaged
            return None
        if found is not None and of != EVERY:
            found = found.only((of,))
        if found is not None and sure:
            found = found.surely()
        if found is None or not len(found.notes[1]):
            return None
        return ScoreShape(beats[0], float(beats[0][-1] + beats[1][-1]), found, SCORE_RANGE, named=True, outlined=outlined)

    def why_no_score(self, tid: int, of: str = EVERY, finer: bool = True, sure: bool = False) -> str:
        parts = self.state.project.parts
        if not self.has(tid) or not parts.exists(tid):
            return self.why_no_river(tid)
        if sure and self.score(tid, of, finer) is not None:
            return ALL_UNSURE
        if finer and parts.has_played(tid):
            return self._no_notes(of)
        if unread(parts, self.state.project.store, [tid], FINE):
            return PARTS_NOT_READ
        return self._no_notes(of)

    @staticmethod
    def _no_notes(of: str) -> str:
        return TOO_LITTLE if of == EVERY else NO_LEADER if of == TUNE else f"{label(of)}: no notes in this song"

    def why_no_leader(self, tid: int) -> str:
        if not self.has(tid):
            return self.nothing()
        parts = self.state.project.parts
        if not parts.exists(tid) or not parts.instruments(tid):
            return NO_INSTRUMENTS
        return NOT_READ if unread(parts, self.state.project.store, [tid], GROUPS) else NO_LEADER

    def part_levels(self, tid: int) -> np.ndarray | None:
        """(4, beats) how loud each part of the song is, in dB; None if it has not been separated."""
        parts = self.state.project.parts
        if not self.has(tid) or not parts.exists(tid):
            return None
        emb = self.state.embedding
        rows = emb.rows(tid)
        return over_beats(parts.levels(tid), emb.times[rows], emb.durations[rows])

    def river(self, tid: int, shares: bool = False) -> RiverShape | None:
        """The river of the song's band, as wide as it is loud, or its `shares` (a millisecond; not kept, as the song may be separated
        again); None if it has not been separated."""
        level = self._levels(tid)
        if not level:
            return None
        beats, (names, width) = self.beats(tid), streams(level)
        return RiverShape(beats.times, width, names, beats.duration, shares)

    def why_no_river(self, tid: int) -> str:
        return NOT_SEPARATED if self.has(tid) else self.nothing()

    def talk(self, tid: int) -> TalkShape | None:
        """The two sides of the song's band, those chosen by hand or those proposed (some 2 ms; not kept, as the river); None if it has
        not been separated, or nobody answers (`why_no_talk`)."""
        level = self._levels(tid)
        found = talk(level, self.state.sides.get(tid)) if level else None
        if found is None:
            return None
        beats = self.beats(tid)
        return TalkShape(beats.times, side_widths(level, found.sides), beats.duration, found)

    def why_no_talk(self, tid: int) -> str:
        level = self._levels(tid)
        return why_nobody(level, self.state.sides.get(tid)) if level else self.why_no_river(tid)

    def _levels(self, tid: int) -> dict[str, np.ndarray]:
        """How loud each of the song's parts and instruments is at each beat, in dB beside the song; none if it is not separated."""
        parts = self.state.project.parts
        if not self.has(tid) or not parts.exists(tid):
            return {}
        beats = self.beats(tid)
        try:
            return dict(zip(*song_levels(parts, tid, beats.times, beats.ends - beats.times)))
        except (OSError, ValueError):               # removed meanwhile, or damaged
            return {}

    def wheel(self, tid: int, group: int | None = None, turn: int = 0) -> RW.Wheel | None:
        """The song's rhythm wheel, on groups of so many beats (None: as its rhythm takes to come round), turned by `turn`."""
        scales = self.rhythm_scales()
        if scales is None or not self.has(tid):
            return None
        return self._keep(("wheel", tid, group, turn), lambda emb: RW.rhythm_wheel(emb, tid, scales, group, turn))

    def band_wheel(self, tid: int, group: int | None = None, turn: int = 0, finer: bool = True) -> BandWheel | None:
        """The same with a ring for each of the song's parts (some 2 ms; not kept: they may be separated or read again), from the
        `finer` notes if it has them; None if that is not known."""
        wheel, project = self.wheel(tid, group, turn), self.state.project
        if wheel is None or not project.parts.exists(tid):
            return None
        try:
            names, levels = song_levels(project.parts, tid, wheel.times, wheel.durations)
            of = project.parts, tid, project.cfg, len(wheel.times)
            played = {name: project.parts.played(tid, name) for name in ring_names(names) if finer and name not in STRUCK}
            heard = {name: starts_of(name, notes, wheel.times, wheel.durations) for name, notes in played.items() if notes is not None}
            starts, hits = part_starts(*of, [name for name in ring_names(names) if name != "drums" and name not in heard]), drum_hits(*of)
        except (OSError, ValueError):               # removed meanwhile, or damaged
            return None
        if starts is None or hits is None:
            return None
        made = band_wheel(wheel, dict(zip(names, levels)), starts, hits, heard)
        return made if made.rings else None

    def why_no_band(self, tid: int) -> str:
        """Why there is no band wheel."""
        if not self.has(tid):
            return self.nothing()
        if self.rhythm_scales() is None:
            return NO_PERCUSSION
        parts = self.state.project.parts
        if not parts.exists(tid):
            return NOT_SEPARATED
        return PARTS_NOT_READ if unread(parts, self.state.project.store, [tid], (STARTS,)) else TOO_LITTLE

    def fold(self, tid: int, group: int | None = None, turn: int = 0) -> tuple[int, np.ndarray]:
        """(group, count of the beats) a tapestry folds the song on: the rhythm wheel's, or 4 from the first beat in a space
        without percussive measures."""
        wheel = self.wheel(tid, group, turn)
        if wheel is not None:
            return wheel.group, wheel.count
        rows = self.state.embedding.rows(tid)
        return 4, np.arange(rows.stop - rows.start)

    def parts_of(self, tid: int) -> np.ndarray | None:
        """The part of the form each beat of the song is in, if the space knows."""
        emb = self.state.embedding
        parts = getattr(emb, "parts", None)
        return None if parts is None else np.asarray(parts[emb.rows(tid)])

    def tapestry(self, tid: int, rows: Rows = Rows(), keys: tuple[str, ...] = ("state",), scale: str = "song") -> Weave | None:
        """The song's tapestry: a strand for each measure of `keys`, on the song's or the space's `scale`."""
        context = self.weave_context()
        if context is None or not self.has(tid):
            return None

        def weave(emb):
            if rows.beats:
                sl = emb.rows(tid)
                layout = T.sequential(sl.stop - sl.start, rows.beats)
            else:
                group, count = self.fold(tid, rows.group, rows.turn)
                layout = T.by_parts(len(count), self.parts_of(tid), group, count, rows.bars)
            return make_weave(context, tid, layout, list(keys), scale)

        return self._keep(("weave", tid, rows, tuple(keys), scale), weave)

    def recurring_rows(self, tid: int) -> float:
        """The share of the song's rows that come back (`tapestry.recurring_rows`), on its rhythm's own group; NaN if not known."""
        wheel, emb = self.wheel(tid), self.state.embedding
        if wheel is None or emb.states is None:
            return np.nan
        return T.recurring_rows(np.asarray(emb.states[emb.rows(tid)]), self.parts_of(tid), wheel.group, wheel.count)

    def row_lengths(self, tid: int, group: int | None = None, turn: int = 0, period: int | None = None) -> list[tuple[int, str]]:
        """(beats, why) the row lengths worth trying for the song; `period`: its repeat period, if it is known."""
        if not self.has(tid):
            return []
        group, _ = self.fold(tid, group, turn)
        out = []
        for n in T.suggested_lengths(group, period):
            groups = n // group if n % group == 0 else 0
            why = ["a group" if groups == 1 else f"{groups} groups"] if groups else []
            if period and n == period:
                why.append("the repeat period")
            out.append((n, ", ".join(why)))
        return out

    def key_path(self, tid: int, smoothing: int = KP.SMOOTHING["chords"]) -> tuple[KP.KeyPath, np.ndarray] | None:
        """(the song's key path, its beats' loudness from 0 to 1 on the portrait's scale), over `smoothing` beats."""
        if not self.has(tid):
            return None
        return self._keep(("key path", tid, smoothing),
                          lambda emb: (KP.key_path(emb, tid, smoothing), key_loudness(emb, tid, self.scales())))

    # --- a song against itself ---

    def beats(self, tid: int) -> Beats:
        emb = self.state.embedding
        times, durations = emb.times[emb.rows(tid)], emb.durations[emb.rows(tid)]
        return Beats(times, times + durations, float(times[-1] + durations[-1]))

    def similarity(self, tid: int) -> SimilaritySquare | None:
        if not self.has(tid):
            return None
        return self._keep_square(("similarity", tid), lambda emb: SimilaritySquare(self.beats(tid), emb.coords[emb.rows(tid)]))

    def recurrence(self, tid: int, coloured: bool = False) -> RecurrenceSquare | None:
        """Where the song comes back; `coloured`: by the parts of its form. None if it has too few beats, or too many."""
        if not self.has(tid):
            return None
        pairs = self._keep_square(("pairs", tid), lambda emb: song_pairs(emb, tid))
        if pairs is None:
            return None
        parts = self.parts_of(tid) if coloured else None
        return RecurrenceSquare(self.beats(tid), pairs, None if parts is None else part_colours(parts))

    def returns(self, tid: int, of: str = TUNE) -> ReturnsSquare | None:
        """What comes back in the song `of` its tune, one of its parts or instruments, or `EVERY` one; None if it is not known."""
        if not self.has(tid):
            return None
        return self._keep_square(("returns", tid, of), lambda _emb: self._returns(tid, of))

    def _returns(self, tid: int, of: str) -> ReturnsSquare | None:
        project, beats = self.state.project, self.beats(tid)
        song = project.parts, tid, project.cfg, beats.times, beats.ends - beats.times
        try:
            if of == TUNE:
                found = song_tune(*song)
                return None if found is None else ReturnsSquare(beats, {TUNE: found[0]}, found[1])
            shown = song_returns(*song, only=None if of == EVERY else of)
        except (OSError, ValueError):               # removed meanwhile, or damaged
            return None
        return ReturnsSquare(beats, shown) if shown else None

    def forget_returns(self) -> None:
        """Songs were separated, or the notes of their parts read."""
        for key in [key for key in self._squares if key[0] == "returns"]:
            del self._squares[key]

    def why_no_returns(self, tid: int, of: str) -> str:
        if not self.has(tid):
            return self.nothing()
        parts = self.state.project.parts
        if not parts.exists(tid):
            return NOT_SEPARATED
        if unread(parts, self.state.project.store, [tid], GROUPS):
            return PARTS_NOT_READ
        if of == TUNE:
            why = self.why_no_leader(tid)
            return why if why != NO_LEADER or self.lead(tid) is None else NO_TUNE
        return TOO_LITTLE if of == EVERY else f"No {label(of).lower()} in this song, or hardly any"
