"""Song walks: walks with a form (parts that come back), as songs have.

A **form** is a row of slots: a letter is a part, `x` "the earlier part that joins best". A part's
first time is the walk going on for the part's length (in beats, with the walk's pieces); after, the
part replays exactly what was played the first time, except the cut before it (among the last
`CUTS` beats of what comes before) and its landing (among its first `HEAD` beats, or `LAND_BEFORE`
before); either leaves at least `KEEP_BEATS` of the part it cuts, or half of it. In `x` slots a part may come twice running, never three times; when every return is poor
(worse than `POOR` times the walk's own jumps, median) and a part of the form is still to come, it
comes instead, and its own later slot becomes `x`.

Typed forms (`parse_form`): `A32 B32 x x C24 x x x`. After a letter, its length in beats and a tempo
(`@96`: BPM; `@-10%`: relative to the song's; `@>80`: a gradual change over the part, to 80 by its
end), set at the part's first slot. Named forms in `NAMED_FORMS`; a song's own form by
`form_from_structure` (`analysis.structure`). A part with a tempo is stretched to it (pitch kept),
piece by piece, its ratios folded by 2 as walks stretch to a common beat (`walk.fold`); a form with
tempos makes the walk stretch.

A song walk may begin at its song's first beat: the song's opening, up to its first section boundary
(`INTRO_MAX` beats at most), is an **intro**, played once before the form. It ends with an
**outro** (the journey to an `Ending`, played to its song's end) or, without one, with its last
`FADE_BEATS` beats faded out. The palette (a steering option) counts the states of the whole song
walk, and in parts after the first a share (`SHARE`) of its cost applies before its size is reached:
parts are drawn to the sounds earlier parts use, sharing about as much as a song's do. No Qt.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .shadow import ShadowPlan
from .walk import (HISTORY, Ending, WalkOptions, WalkPiece, Walker, fold, piece_data, pieces_from_data,
                   recipe_options, song_end_rows, to_recipe)

DEFAULT_BEATS = 32            # a part's length unless the form sets one
BEAT_LIMITS = (4, 128)        # a typed part's length
STRUCTURE_BEATS = (12, 64)    # parts of a form from a song's structure are clipped to these lengths
STRUCTURE_SLOTS = 16          # …and the form to this many slots
BPM_LIMITS = (30.0, 300.0)
RELATIVE_LIMITS = (-50.0, 100.0)   # % of the song's tempo
CUTS = 16                     # a return cuts what comes before among its last beats…
HEAD = 12                     # …and lands among the returning part's first beats
LAND_BEFORE = 2               # …or this many before them
TRIM_COST = 0.01              # a return costs this much more (relative) per beat it cuts from the parts
KEEP_BEATS = 8                # a return cuts only the part before it, leaving this much of it (or half)
POOR = 1.4                    # a return worse than this × the walk's own jumps (median) is poor
POOR_AFTER = 4                # jumps the walk makes before a return can be judged poor
INTRO_MAX = 32                # beats: an intro is the start's song to its first section boundary, at most
INTRO_MIN = 4
FADE_BEATS = 8                # without an ending, the last beats fade out
SHARE = 0.1                   # later parts: this share of the palette's cost before its size is reached
OUTRO_MAX = 240.0             # s: an outro (the journey to the ending) is given up after this
NAMED_FORMS: dict[str, str] = {
    "Flexible": "A B x x C x x x",
    "Verse–chorus": "A B A B C B",
    "AABA": "A A B A",
    "Rondo": "A B A C A",
}
INTRO, OUTRO = "intro", "outro"

_TOKEN = re.compile(r"\s*(?:([A-Zx])(\d+)?(?:@(>)?([+-]?\d+(?:\.\d+)?)(%)?)?)")


@dataclass(frozen=True)
class Tempo:
    """A part's tempo: BPM, or % relative to the song's (`relative`); `gradual`: reached by the
    part's end, from the tempo before it."""
    value: float
    relative: bool = False
    gradual: bool = False

    def beat(self, base: float) -> float:
        """The beat (s) it asks for, the song's beat being `base`."""
        return base / (1 + self.value / 100) if self.relative else 60.0 / self.value

    def text(self) -> str:
        v = f"{self.value:+g}%" if self.relative else f"{self.value:g}"
        return "@" + (">" if self.gradual else "") + v


@dataclass(frozen=True)
class Form:
    """Slots (letters, or "x") and each part's length (beats) and tempo (None: the song's)."""
    slots: tuple[str, ...]
    beats: tuple[tuple[str, int], ...] = ()
    tempos: tuple[tuple[str, Tempo], ...] = ()

    @property
    def labels(self) -> tuple[str, ...]:
        """The parts, in order of first appearance."""
        return tuple(dict.fromkeys(s for s in self.slots if s != "x"))

    def length(self, label: str) -> int:
        return dict(self.beats).get(label, DEFAULT_BEATS)

    def tempo(self, label: str) -> Tempo | None:
        return dict(self.tempos).get(label)

    @property
    def text(self) -> str:
        """As typed (`parse_form` reads it back): lengths and tempos at each part's first slot,
        lengths left out when they are the default."""
        out, seen = [], set()
        for s in self.slots:
            t = s
            if s != "x" and s not in seen:
                seen.add(s)
                n, tempo = self.length(s), self.tempo(s)
                if n != DEFAULT_BEATS or tempo is not None:
                    t += str(n)
                if tempo is not None:
                    t += tempo.text()
            out.append(t)
        return " ".join(out)

    @property
    def total_beats(self) -> int:
        """Beats of the form if every `x` were a part of the default length (a guide: x slots
        replay whichever part comes)."""
        return sum(self.length(s) for s in self.slots)


def parse_form(text: str) -> Form:
    """A typed form (see the module): ValueError with what is wrong."""
    text = text.strip()
    if not text:
        raise ValueError("the form is empty")
    slots: list[str] = []
    beats: dict[str, int] = {}
    tempos: dict[str, Tempo] = {}
    i = 0
    while i < len(text):
        m = _TOKEN.match(text, i)
        if m is None or m.end() == i or not m.group(1):
            rest = text[i:].strip()
            if not rest:
                break
            raise ValueError(f"cannot read '{rest[:12]}': parts are capital letters, 'x' the part that joins best")
        i = m.end()
        label, n, gradual, value, pct = m.groups()
        if label == "x":
            if n or value:
                raise ValueError("'x' replays a part: it takes no length or tempo")
            if not slots:
                raise ValueError("the form cannot begin with 'x'")
            slots.append("x")
            continue
        first = label not in beats
        if n is not None:
            n = int(n)
            if not BEAT_LIMITS[0] <= n <= BEAT_LIMITS[1]:
                raise ValueError(f"{label}: a part lasts {BEAT_LIMITS[0]}–{BEAT_LIMITS[1]} beats")
            if not first and n != beats[label]:
                raise ValueError(f"{label} is {beats[label]} beats long: a length is set at its first slot")
        if value is not None:
            if not first:
                raise ValueError(f"{label}: a tempo is set at its first slot")
            v, relative = float(value), pct is not None
            if relative:
                if not RELATIVE_LIMITS[0] <= v <= RELATIVE_LIMITS[1]:
                    raise ValueError(f"{label}: a relative tempo is {RELATIVE_LIMITS[0]:g}% to +{RELATIVE_LIMITS[1]:g}%")
            elif value[0] in "+-":
                raise ValueError(f"{label}: a tempo change needs '%' ({value}%)")
            elif not BPM_LIMITS[0] <= v <= BPM_LIMITS[1]:
                raise ValueError(f"{label}: a tempo is {BPM_LIMITS[0]:g}–{BPM_LIMITS[1]:g} BPM")
            tempos[label] = Tempo(v, relative, bool(gradual))
        if first:
            beats[label] = n if n is not None else DEFAULT_BEATS
        slots.append(label)
    if not slots:
        raise ValueError("the form is empty")
    return Form(tuple(slots), tuple((k, v) for k, v in beats.items() if v != DEFAULT_BEATS), tuple(tempos.items()))


def form_from_structure(structure) -> Form:
    """A song's own form (`analysis.structure.Structure`): its labels in order, each part's length
    its first time there, clipped to `STRUCTURE_BEATS`; at most `STRUCTURE_SLOTS` slots."""
    parts = list(structure.parts)[:STRUCTURE_SLOTS]
    if not parts:
        return parse_form(NAMED_FORMS["Flexible"])
    beats: dict[str, int] = {}
    for p in parts:
        beats.setdefault(p.label, int(np.clip(p.beats, *STRUCTURE_BEATS)))
    return Form(tuple(p.label for p in parts), tuple((k, v) for k, v in beats.items() if v != DEFAULT_BEATS))


# --- pieces ----------------------------------------------------------------------------------

def rows_of(pieces: Iterable[WalkPiece]) -> list[int]:
    return [r for p in pieces for r in range(p.row, p.row + max(1, p.beats))]


def trim(emb, p: WalkPiece, first: int, last: int) -> WalkPiece:
    """Piece p played from row `first` to row `last` of its song instead (the same gain, stretched
    by the same ratio)."""
    start = float(emb.times[first])
    src = float(emb.times[last] + emb.durations[last]) - start
    r = p.length / p.source_length if p.source_length > 0 else 1.0
    return dataclasses.replace(p, start=start, length=src * r, source_length=src if p.source_length > 0 else 0.0,
                               row=int(first), beats=int(last - first + 1))


def cut_after(emb, pieces: list[WalkPiece], beats: int) -> list[WalkPiece]:
    """The pieces up to `beats` beats (the last one trimmed)."""
    out, total = [], 0
    for p in pieces:
        if total + p.beats >= beats:
            n = beats - total
            if n > 0:
                out.append(trim(emb, p, p.row, p.row + n - 1) if n < p.beats else p)
            return out
        out.append(p)
        total += p.beats
    return out


def retime(pieces: Iterable[WalkPiece]) -> list[WalkPiece]:
    """The pieces one after the other from 0."""
    out, at = [], 0.0
    for p in pieces:
        out.append(dataclasses.replace(p, at=at))
        at += p.length
    return out


def fade_out(pieces: list[WalkPiece], beats: int = FADE_BEATS) -> list[WalkPiece]:
    """The pieces (timed) with their last `beats` beats fading out to silence."""
    if not pieces:
        return pieces
    end = pieces[-1].at + pieces[-1].length
    t0, n = end, 0
    for p in reversed(pieces):                         # the time `beats` beats before the end
        take = min(p.beats, beats - n)
        t0 = p.at + p.length * (1 - take / max(1, p.beats))
        n += take
        if n >= beats:
            break
    span = max(end - t0, 1e-6)

    def u(t):
        return float(np.clip((t - t0) / span, 0.0, 1.0))
    return [dataclasses.replace(p, fade=(u(p.at), u(p.at + p.length))) if p.at + p.length > t0 else p
            for p in pieces]


def part_label(part: str) -> str:
    """"B2" -> "B"; "intro", "outro" as they are."""
    return part if part in (INTRO, OUTRO) else part[:1]


# --- the song walk ---------------------------------------------------------------------------

@dataclass
class SongWalk:
    """A song walk: its plan (each piece with its part, `WalkPiece.part`), the parts as played
    (`order`, intro and outro included), each part's stretch as first played (`bodies`), and how
    it was made (for `reroll`)."""
    form: Form
    plan: ShadowPlan
    options: WalkOptions
    order: list[str] = field(default_factory=list)
    bodies: dict[str, list[WalkPiece]] = field(default_factory=dict)
    returns: list[tuple[str, float]] = field(default_factory=list)   # (part, junction) of each return
    row: int = -1                       # where it started (the start's beat)
    lead_in: bool = False
    ending: np.ndarray | None = None    # the ending's rows (`walk.song_end_rows`), if it has one
    rerolls: int = 0
    anchor: np.ndarray | None = None    # rows the anchor option pulls to (None: the start's song)

    @property
    def ended(self) -> bool:
        """Always: a song walk is planned whole (as a walk that has ended)."""
        return True

    def ending_track(self, emb) -> int:
        """The song it ends with (-1: none, it fades out)."""
        if self.ending is None or not len(self.ending):
            return -1
        return int(emb.segment_owner(np.asarray(self.ending[:1]))[0])

    @property
    def length(self) -> float:
        return sum(p.length for p in self.plan.pieces)

    @property
    def worst_return(self) -> float:
        return max((v for _, v in self.returns if np.isfinite(v)), default=0.0)

    @property
    def form_played(self) -> str:
        """The parts as they came ("A B A A C B"), intro and outro left out."""
        return " ".join(p for p in self.order if p not in (INTRO, OUTRO))

    def part_sounds(self, emb) -> dict[str, tuple[float, float]]:
        """Per part: (sounds it uses, 2^entropy of its beats' states; the share of its beats in states
        no other part uses). Songs: about 8 sounds a part and 25 % unshared."""
        if emb.states is None or not len(emb.states):
            return {}
        rows: dict[str, list[int]] = {}
        for p in self.plan.pieces:
            lab = part_label(p.part)
            if lab and lab not in (INTRO, OUTRO):
                rows.setdefault(lab, []).extend(range(p.row, p.row + max(1, p.beats)))
        states = {lab: emb.states[np.array(r)] for lab, r in rows.items()}
        states = {lab: s[s >= 0] for lab, s in states.items()}
        out = {}
        for lab, s in states.items():
            if not len(s):
                continue
            _, counts = np.unique(s, return_counts=True)
            q = counts / counts.sum()
            others = np.unique(np.concatenate([v for k, v in states.items() if k != lab] or [np.zeros(0, int)]))
            out[lab] = (float(2 ** -(q * np.log2(q)).sum()), float(np.mean(~np.isin(s, others))))
        return out


class _Planner:
    def __init__(self, walker: Walker, form: Form, options: WalkOptions, cancelled: Callable[[], bool] | None,
                 anchor: np.ndarray | None = None):
        if any(t is not None for t in map(form.tempo, form.labels)) and options.tempo != "stretch":
            options = dataclasses.replace(options, tempo="stretch")
        self.walker, self.emb, self.form, self.options = walker, walker.emb, form, options
        self.cancelled = cancelled
        self.anchor = anchor                  # rows the anchor option pulls to (None: the start's song)
        self.pieces: list[WalkPiece] = []
        self.bodies: dict[str, list[WalkPiece]] = {}
        self.order: list[str] = []
        self.returns: list[tuple[str, float]] = []
        self.jumps: list[float] = []          # the walk's own jumps (to judge returns)
        self.beat_after: dict[str, float] = {}   # the beat at the end of each part's stretch
        self.base = 0.0                       # the song's beat
        self.crossfade = options.crossfade

    def _check(self) -> None:
        if self.cancelled is not None and self.cancelled():
            raise RuntimeError("cancelled")

    def _count(self, label: str) -> int:
        return sum(1 for o in self.order if o == label)

    def _tag(self, pieces: list[WalkPiece], part: str) -> list[WalkPiece]:
        return [dataclasses.replace(p, part=part) for p in pieces]

    def _first_walk(self, walk) -> None:
        self.base = walk.beat
        self.crossfade = walk.plan.crossfade

    # --- parts walked

    def intro(self, row: int) -> None:
        """The start's song from its first beat to its first section boundary."""
        from .analysis.structure import track_structure

        emb, cp = self.emb, self.walker.corpus
        tid = int(cp.owner[row])
        sl = emb.rows(tid)
        st = track_structure(emb, tid)
        n = min(st.parts[0].beats if len(st.parts) > 1 else 0, INTRO_MAX)
        walk = self.walker.start(sl.start, self.options, anchor=self.anchor, lead_in=True)
        self._first_walk(walk)
        if n < INTRO_MIN or walk.ended or walk.next_row > sl.start + n - 1:
            return
        piece = walk.play_to(sl.start + n - 1)
        self.bodies[INTRO] = [dataclasses.replace(piece, part=INTRO)]
        self.pieces = list(self.bodies[INTRO])
        self.order.append(INTRO)
        self.beat_after[INTRO] = self.base

    def new_part(self, label: str, row: int, lead_in: bool, attempt: int = 0, avoid: Iterable[int] = ()) -> None:
        o = self.options
        beats = self.form.length(label)
        if self.pieces:
            walk = self.walker.resume(self.pieces, o, avoid=avoid, attempt=attempt, anchor=self.anchor)
            if any(k != INTRO for k in self.bodies):    # a later part: drawn to the sounds of earlier ones
                walk.palette_early = SHARE
        else:
            walk = self.walker.start(row, dataclasses.replace(o, seed=o.seed + attempt) if attempt else o,
                                     anchor=self.anchor, lead_in=lead_in)
            self._first_walk(walk)
        k0 = len(walk.plan.pieces)
        while sum(p.beats for p in walk.plan.pieces[k0:]) < beats and not walk.ended:
            self._check()
            walk.more(4.0, self.cancelled)
        new = cut_after(self.emb, walk.plan.pieces[k0:], beats)
        if not new:
            return
        new = self._tempo(new, label)
        self.jumps += [p.distance for p in new[1 if not self.pieces else 0:] if np.isfinite(p.distance) and p.distance > 0]
        self.bodies[label] = new
        self.order.append(label)
        self.pieces = retime(self.pieces + self._tag(new, f"{label}1"))

    def _tempo(self, pieces: list[WalkPiece], label: str) -> list[WalkPiece]:
        """The part's pieces stretched to its tempo (a gradual one from the tempo before it)."""
        tempo = self.form.tempo(label)
        before = self.beat_after.get(self.order[-1], self.base) if self.order else self.base
        if tempo is None:
            self.beat_after[label] = self.base
            return pieces
        target = tempo.beat(self.base)
        self.beat_after[label] = target
        total = max(1, sum(p.beats for p in pieces))
        out, n = [], 0
        for p in pieces:
            beat = target
            if tempo.gradual:                          # linear in tempo, at the piece's middle
                f = (n + p.beats / 2) / total
                beat = 1 / ((1 - f) / before + f / target)
            n += p.beats
            src = p.source_length if p.source_length > 0 else p.length
            r = fold(beat * p.beats / src)
            out.append(dataclasses.replace(p, length=src * r, source_length=src if abs(r - 1) > 1e-3 else 0.0))
        return out

    # --- returns

    def _keep(self, label: str) -> int:
        """Beats of a part a return leaves of it, at either end: `KEEP_BEATS`, or half the part."""
        body = self.bodies.get(label[:1]) or self.bodies.get(label)
        return min(KEEP_BEATS, sum(p.beats for p in body) // 2) if body else KEEP_BEATS

    def _landing(self, label: str) -> np.ndarray:
        cp = self.walker.corpus
        first = self.bodies[label][0]
        r0 = first.row
        lose = sum(p.beats for p in self.bodies[label]) - self._keep(label)     # at most, landing late
        land = np.arange(r0 - LAND_BEFORE, r0 + max(1, min(HEAD, first.beats, lose + 1)))
        land = land[(land >= cp.start[r0]) & (land < cp.end[r0])]
        return land[cp.audible[land]]

    def best_return(self, allowed: Iterable[str]) -> tuple[float, str, int, int] | None:
        """The best return into any allowed part: (junction, part, beats cut, landing row)."""
        done = rows_of(self.pieces)
        if not done:
            return None
        last = 0                                       # beats of the part just played
        for p in reversed(self.pieces):
            if p.part != self.pieces[-1].part:
                break
            last += p.beats
        keep = min(self._keep(self.pieces[-1].part), last)
        n = max(1, min(CUTS, last - keep + 1))         # cut within it, some of it kept
        cuts = [(done[-1 - j], done[:len(done) - j][-HISTORY:]) for j in range(n)]
        lost_cut = np.arange(len(cuts))
        best = None
        for label in allowed:
            land = self._landing(label)
            if not len(land):
                continue
            val = np.stack([self.walker.jumps_into_many(cuts, land[k:k + 1], self.options)[1]
                            for k in range(len(land))], axis=1)          # cuts × landings
            lost = lost_cut[:, None] + np.maximum(land - self.bodies[label][0].row, 0)[None]
            cost = val * (1 + TRIM_COST * lost)          # beats a part loses cost a little
            j, k = np.unravel_index(int(np.argmin(cost)), cost.shape)
            if np.isfinite(cost[j, k]) and (best is None or cost[j, k] < best[4]):
                best = (float(val[j, k]), label, int(j), int(land[k]), float(cost[j, k]))
        return best[:4] if best is not None else None

    def play_return(self, found: tuple[float, str, int, int]) -> None:
        v, label, j, landing = found
        body = self.bodies[label]
        kept = cut_after(self.emb, self.pieces, len(rows_of(self.pieces)) - j)
        first = trim(self.emb, body[0], landing, body[0].row + body[0].beats - 1)
        back = [dataclasses.replace(first, join=v, distance=v)] + list(body[1:])
        self.order.append(label)
        self.returns.append((label, v))
        self.pieces = retime(kept + self._tag(back, f"{label}{self._count(label)}"))

    def replay(self, label: str) -> None:
        """A kept part (or the intro) as the song's first: nothing before it to cut."""
        self.order.append(label)
        self.pieces = retime(self._tag(self.bodies[label], label if label == INTRO else f"{label}1"))

    def poor(self, v: float) -> bool:
        return len(self.jumps) >= POOR_AFTER and v > POOR * float(np.median(self.jumps))

    # --- the form

    def run(self, slots: Iterable[str], row: int, lead_in: bool, fixed: bool = False,
            walk_anew: str = "", attempt: int = 0, avoid: Iterable[int] = ()) -> None:
        """Plays the slots. `fixed`: every slot is a letter played as it comes (a re-roll: bodies
        kept, `walk_anew` walked again)."""
        early: set[str] = set()                        # parts that came at an x slot before their own
        for slot in slots:
            self._check()
            label = slot
            if slot in (INTRO, OUTRO):
                continue
            if slot != "x" and slot in early:          # its own slot, taken early: an x now
                early.discard(slot)
                label = "x"
            if label != "x":
                if label not in self.bodies:
                    self.new_part(label, row, lead_in and not self.pieces,
                                  attempt if label == walk_anew else 0, avoid if label == walk_anew else ())
                elif not self.pieces:
                    self.replay(label)
                else:
                    found = self.best_return([label])
                    if found is None:                  # nowhere to land: it plays from its start, the cut unscored
                        found = (float("nan"), label, 0, self.bodies[label][0].row)
                    self.play_return(found)
                continue
            parts = [p for p in self.bodies if p != INTRO]
            allowed = [p for p in parts if self.order[-2:] != [p, p]]   # never three times running
            found = self.best_return(allowed or parts)
            spare = [p for p in self.form.labels if p not in self.bodies]
            if spare and not fixed and (found is None or self.poor(found[0])):
                self.new_part(spare[0], row, False)    # a poor return: the next part comes instead
                early.add(spare[0])
            elif found is not None:
                self.play_return(found)

    def outro(self, ending: np.ndarray | None) -> None:
        """The journey to the ending, played to its song's end; without one (or if it is not
        reached), the last beats fade out."""
        if ending is not None and len(ending) and self.pieces:
            walk = self.walker.resume(self.pieces, self.options, anchor=self.anchor,
                                      ending=Ending(np.asarray(ending, int), 0.0))
            k0, t0 = len(walk.plan.pieces), walk.time
            while not walk.ended and walk.time - t0 < OUTRO_MAX:
                self._check()
                walk.more(8.0, self.cancelled)
            new = walk.plan.pieces[k0:]
            if new and walk.reached and not walk.missed:
                self.jumps += [p.distance for p in new if np.isfinite(p.distance) and p.distance > 0]
                self.order.append(OUTRO)
                self.pieces = retime(self.pieces + self._tag(new, OUTRO))
                return
        self.pieces = fade_out(retime(self.pieces))

    def result(self, form: Form, row: int, lead_in: bool, ending, rerolls: int = 0) -> SongWalk:
        tid = self.pieces[0].track_id if self.pieces else int(self.walker.corpus.owner[row])
        plan = ShadowPlan(tid, self.options, list(self.pieces), crossfade=self.crossfade)
        ending = None if ending is None or not len(ending) else np.asarray(ending, int)
        return SongWalk(form, plan, self.options, list(self.order), dict(self.bodies), list(self.returns),
                        int(row), bool(lead_in), ending, rerolls, self.anchor)


def song_walk(walker: Walker, row: int, form: Form | str, options: WalkOptions = WalkOptions(),
              lead_in: bool = False, ending: np.ndarray | None = None,
              cancelled: Callable[[], bool] | None = None, anchor: np.ndarray | None = None) -> SongWalk:
    """A song walk from the beat at `row` (with `lead_in`: from its song's first beat, the opening an
    intro) through the form, ending at `ending` (rows, `walk.song_end_rows`: the outro journeys there,
    which needs the walker's journey map) or fading out. `cancelled` stops it (RuntimeError);
    `anchor`: the rows the anchor option pulls to (as `Walker.start`)."""
    form = parse_form(form) if isinstance(form, str) else form
    pl = _Planner(walker, form, options, cancelled, anchor)
    if lead_in:
        pl.intro(row)
    pl.run(form.slots, row, lead_in)
    pl.outro(ending)
    return pl.result(form, row, lead_in, ending)


def reroll(walker: Walker, song: SongWalk, label: str,
           cancelled: Callable[[], bool] | None = None) -> SongWalk:
    """The song walk with part `label` walked again: what comes before its first time kept as it
    is, the other parts kept, every return after it planned again (cuts and landings), the outro
    too."""
    if label not in song.bodies or label in (INTRO, OUTRO):
        raise ValueError(f"no part '{label}' to walk again")
    pl = _Planner(walker, song.form, song.options, cancelled, song.anchor)
    pl.bodies = {k: v for k, v in song.bodies.items() if k != label}
    pieces = song.plan.pieces
    if pieces:
        pl.base = (song.options.beat if song.options.beat > 0 else
                   float(np.median(walker.emb.durations[walker.emb.rows(pieces[0].track_id)])))
        pl.crossfade = song.plan.crossfade
    for k in pl.bodies:                                # where each kept part's tempo ends
        t = song.form.tempo(k)
        pl.beat_after[k] = t.beat(pl.base) if t is not None else pl.base
    i = song.order.index(label)                        # before its first time: kept
    n = next((k for k, p in enumerate(pieces) if p.part == f"{label}1"), len(pieces))
    pl.order = list(song.order[:i])
    pl.pieces = retime(pieces[:n])
    pl.returns = list(song.returns[:sum(1 for k, o in enumerate(pl.order)
                                        if o != INTRO and o in pl.order[:k])])
    pl.jumps = [p.distance for p in pieces[1:n] if p.part.endswith("1") and np.isfinite(p.distance) and p.distance > 0]
    rest = [o for o in song.order[i:] if o not in (INTRO, OUTRO)]
    pl.run(rest, song.row, song.lead_in, fixed=True, walk_anew=label, attempt=song.rerolls + 1,
           avoid=rows_of(song.bodies[label]))
    pl.outro(song.ending)
    return pl.result(song.form, song.row, song.lead_in, song.ending, song.rerolls + 1)


# --- recipes -------------------------------------------------------------------------------

def to_song_recipe(song: SongWalk, emb, tracks: Mapping[int, object], space: str = "", pool: str = "") -> dict:
    """A walk recipe (`walk.to_recipe`) with the form, the parts as played, each part's stretch and
    the song it ends with."""
    data = to_recipe(song.plan, song.options, tracks, space, pool)

    def songs(pieces):
        out = []
        for p in pieces:
            t = tracks.get(p.track_id)
            out.append({"track_id": p.track_id, "path": getattr(t, "path", ""),
                        "label": getattr(t, "label", f"#{p.track_id}"), **piece_data(p)})
        return out
    end = song.ending_track(emb)
    data["song"] = {"form": song.form.text, "order": song.order, "row": song.row, "lead_in": song.lead_in,
                    "ending": {"track_id": end, "path": getattr(tracks.get(end), "path", "")} if end >= 0 else None,
                    "bodies": {k: songs(v) for k, v in song.bodies.items()}}
    return data


def song_from_recipe(data: dict, emb, tracks: Mapping[int, object]) -> tuple[SongWalk | None, list[str]]:
    """A song walk from its recipe (None if the recipe is a plain walk's), and the songs missing.
    The start's row is where the first piece starts (rows are not kept across spaces)."""
    options = recipe_options(data)
    s = data.get("song")
    if not s:
        return None, []
    pieces, missing = pieces_from_data(data.get("pieces", []), emb, tracks)
    bodies = {}
    for k, items in (s.get("bodies") or {}).items():
        b, miss = pieces_from_data(items, emb, tracks)
        bodies[k] = b
        missing += [m for m in miss if m not in missing]
    ending = None
    e = s.get("ending") or {}
    found, _ = pieces_from_data([{**e, "start": 0.0, "length": 0.0}], emb, tracks) if e else ([], [])
    if found:
        ending = song_end_rows(emb, found[0].track_id)
    tid = pieces[0].track_id if pieces else -1
    plan = ShadowPlan(tid, options, retime(pieces), crossfade=options.crossfade)
    form = parse_form(s.get("form", NAMED_FORMS["Flexible"]))
    row = pieces[0].row if pieces else -1
    returns = [(part_label(p.part), p.distance) for i, p in enumerate(pieces)
               if i and p.part[1:] not in ("", "1") and p.part not in (INTRO, OUTRO)
               and pieces[i - 1].part != p.part]
    return SongWalk(form, plan, options, list(s.get("order", [])), bodies, returns, row,
                    bool(s.get("lead_in", False)), ending), missing
