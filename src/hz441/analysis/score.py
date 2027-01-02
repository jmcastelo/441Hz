"""The painted score of a song (M51): the notes of its bass, its voice and its instruments, as on the roll of a player piano, with
those of who leads told apart (`analysis.lead`).

**The finer notes** (M56) are those that Dettato heard in the parts, if it was asked (`played_score`): each from its start to its end by
the clock, of which `notes.rules` tells which count.

- **How strong** a note is, 0–1: how loud its part is at the beat in which it starts, from 0 where it does not play (`parts.PLAYS`) to
  1 at `LOUD`.
- **How sure** the network is of it. Under `LESS_SURE` about half of the notes are right.
- It **leads** if its part does for more than half of its time (`Lead.stretches`). A note is never cut.
- Where a song has **backing voices** they are a part of their own, and the voice's notes are those of the lead.

**The program's own** were read at every quarter of a beat (`features.fine_notes`, `painted_score`), for the songs that lack the others.

- **One line where there is one.** Of a part that plays one note at a time only the line is drawn that the program follows, which
  leaves the overtones out (`line_notes`).
- **Chords without their overtones** (`chord_notes`), of the guitars, the keyboards (`tune.CHORDS`) and a rest whose instruments are
  not known: a note counts if it has `STRONG` of the part's level and `BESIDE` of the strongest note of the moment, and if none is
  stronger so many semitones below it that this one lies on its overtones (`OVERTONES`).
- **How strong** a note is, 0–1: the root of its share of the part's level (1 on a line), times how loud the part is at that beat,
  from 0 where it does not play (`parts.PLAYS`) to 1 at `LOUD`. Under `SHOWN` it is left out.
- A note is a `Notes` row: it goes on as long as it is there step after step, but is cut where its part begins or ceases to lead.
- All of it twice: at `STEPS` a beat, and at one, to be drawn small (`by_beats`), where a line has the note it is on the longest.

A song's score is never half one and half the other.

Without instruments, or where nobody is known to lead, the voice is who leads. The drums have no notes. No Qt.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from ..config import FeatureConfig
from ..features.fine_notes import STEPS, FineNotes, steps
from ..features.part_notes import part_fine_notes
from ..features.pitch import MIDI_LOW, N_NOTES
from ..notes.rules import that_count
from ..parts.pair import LEFT
from ..parts.store import PartsStore
from ..parts.voices import BACKING, LEAD_VOICE
from .comes_back import TUNE
from .lead import Lead
from .parts import PLAYS, over_beats, song_levels
from .river import ORDER
from .tune import CHORDS

STRONG, BESIDE = 0.05, 0.15     # of the part's level, and of the strongest note of the moment
OVERTONES = (12, 19, 24, 28, 31, 34, 36)        # semitones over a note: its 2nd to 8th partials
LOUD = -3.0                     # dB beside the song: a part this loud has its strongest notes
SHOWN = 0.06                    # a weaker note is not drawn
EDGE = 0.002                    # of the time of all notes, the highest and the lowest: they do not count for the range
LEAST = 24                      # semitones: the narrowest range
LESS_SURE = 0.5                 # of a finer note: under this it is marked


@dataclass(frozen=True, eq=False)
class Notes:
    """The notes, each a row of these."""
    part: np.ndarray            # whose, a number among the score's names
    pitch: np.ndarray           # MIDI
    start: np.ndarray           # seconds
    end: np.ndarray
    strength: np.ndarray        # 0–1
    leads: np.ndarray           # whether its part leads there
    sure: np.ndarray            # how sure the network is of it, 0–1; NaN for those that the program read itself

    def __len__(self) -> int:
        return len(self.part)

    def of(self, which: np.ndarray) -> Notes:
        return Notes(*(getattr(self, name)[which] for name in self.__dataclass_fields__))


@dataclass(frozen=True, eq=False)
class Score:
    names: tuple[str, ...]      # of the parts, from the foot of the river up
    level: np.ndarray           # (names, beats) how loud each is, dB beside the song
    notes: dict[int, Notes]     # at so many steps a beat, 1 and `STEPS`; the finer notes, which need no steps, are at 1
    shares: dict[str, float]    # in how much of the song each has a note, and who leads (`TUNE`)

    @property
    def finer(self) -> bool:
        """Whether these are the finer notes."""
        return STEPS not in self.notes

    def of(self, which: Callable[[Notes], np.ndarray]) -> Score:
        """With the notes for which this is true."""
        return replace(self, notes={k: n.of(which(n)) for k, n in self.notes.items()})

    def only(self, whose: Collection[str]) -> Score:
        """With the notes of these parts; with `TUNE` among them, also those of who leads."""
        mine = [i for i, name in enumerate(self.names) if name in whose]
        return self.of(lambda n: np.isin(n.part, mine) | (n.leads & (TUNE in whose)))

    def surely(self) -> Score:
        """Without the notes that the network is less sure of."""
        return self.of(lambda n: ~(n.sure < LESS_SURE))

    def seconds(self) -> np.ndarray:
        """(names,) how long the notes of each part last in all."""
        n = self.notes[1]
        return np.bincount(n.part, n.end - n.start, len(self.names))

    def span(self) -> tuple[int, int]:
        """The range of its notes: the lowest, and the one above the highest."""
        n = self.notes[1]
        if not len(n):
            return MIDI_LOW, MIDI_LOW + N_NOTES
        order = np.argsort(n.pitch, kind="stable")
        held = np.cumsum((n.end - n.start)[order])
        low, high = (int(n.pitch[order[np.searchsorted(held / held[-1], q)]]) for q in (EDGE, 1 - EDGE))
        low, high = low - 1, high + 2
        more = max(LEAST - (high - low), 0)
        return low - more // 2, high + more - more // 2


class Read(Protocol):
    @property
    def finer(self) -> bool: ...


def readers(pictures: Iterable[Read]) -> str:
    """"Dettato", "441Hz" or "Dettato / 441Hz": who read the notes of these."""
    return " / ".join(sorted({"Dettato" if picture.finer else "441Hz" for picture in pictures}, reverse=True))


def line_notes(line: np.ndarray) -> np.ndarray:
    """(n, 84) 1 at the note of a line (MIDI, NaN where there is none) at each step."""
    out = np.zeros((len(line), N_NOTES), np.float32)
    at = np.flatnonzero(np.isfinite(line))
    out[at, line[at].astype(int) - MIDI_LOW] = 1
    return out


def chord_notes(share: np.ndarray) -> np.ndarray:
    """(n, 84) how strong the notes played at each step are, from their `share` of the part's level."""
    ok = (share > STRONG) & (share > BESIDE * share.max(axis=1, keepdims=True))
    for up in OVERTONES:
        ok[:, up:] &= share[:, up:] >= share[:, :-up]
    return np.where(ok, np.minimum(np.sqrt(share), 1), 0).astype(np.float32)


def by_beats(fine: FineNotes) -> FineNotes:
    """The same with one step a beat: the notes averaged, and the note its line is on the longest, the first of several."""
    line = fine.line.reshape(-1, STEPS)
    count = (line[:, :, None] == line[:, None, :]).sum(axis=2)
    return FineNotes(fine.notes.reshape(-1, STEPS, N_NOTES).mean(axis=1), line[np.arange(len(line)), count.argmax(axis=1)])


def held(strength: np.ndarray, leads: np.ndarray, edges: np.ndarray) -> Notes:
    """The notes of one part from (n, 84) how strong each is at each step, whether it `leads` there (n,), and when the steps start
    and the last one ends (n + 1,)."""
    now = np.where(strength > SHOWN, 1 + leads[:, None], 0).T               # (84, n): 0 not there, 1 there, 2 leading
    before, after = np.pad(now, ((0, 0), (1, 0)))[:, :-1], np.pad(now, ((0, 0), (0, 1)))[:, 1:]
    pitch, first = np.nonzero((now > 0) & (now != before))
    last = np.nonzero((now > 0) & (now != after))[1]
    sums = np.pad(np.cumsum(strength, axis=0, dtype=np.float64), ((1, 0), (0, 0)))
    return Notes(np.zeros(len(pitch), int), pitch + MIDI_LOW, edges[first], edges[last + 1],
                 (sums[last + 1, pitch] - sums[first, pitch]) / (last + 1 - first), now[pitch, first] == 2, np.full(len(pitch), np.nan))


def _levels(names: Sequence[str], level: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(names, beats) how loud each is, dB, and that as a strength, 0–1."""
    levels = np.stack([np.nan_to_num(level[name], nan=-np.inf) for name in names])
    return levels, np.clip((levels - PLAYS) / (LOUD - PLAYS), 0, 1)


def _together(found: Sequence[Notes]) -> Notes:
    return Notes(*(np.concatenate([getattr(n, field) for n in found]) for field in Notes.__dataclass_fields__))


def _leading(names: Sequence[str], lead: Lead | None, beats: int) -> np.ndarray:
    """(names, beats) whether each of them leads, but for long rests; nobody known to: the voice."""
    leads = np.zeros((len(names), beats), bool)
    if lead is None:
        leads[[name == "voice" for name in names]] = True
        return leads
    for first, last, who in lead.stretches():
        if lead.names[who] in names:
            leads[names.index(lead.names[who]), first:last] = True
    return leads


def played_score(played: Mapping[str, np.ndarray], level: Mapping[str, np.ndarray], lead: Lead | None, times: np.ndarray,
                 durations: np.ndarray) -> Score:
    """The score from the notes that count of these parts ((n, 4): start, end, pitch, how sure), how loud they are at each beat, and who
    leads."""
    names = tuple(name for name in ORDER if name in played)
    levels, loud = _levels(names, level)
    leads = _leading(names, lead, len(times))
    edges = np.append(times, times[-1] + durations[-1])
    found, on, tune = [], np.zeros((len(names), len(times)), bool), np.zeros(len(times), bool)
    for i, name in enumerate(names):
        start, end, pitch, sure = played[name].T
        led = np.interp([start, end], edges, np.append(0, np.cumsum(leads[i] * np.diff(edges))))
        first, last = (np.clip(np.searchsorted(edges, at, side) - 1, 0, len(times) - 1) for at, side in ((start, "right"), (end, "left")))
        found.append(Notes(np.full(len(start), i), pitch.astype(int), start, end, loud[i, first], led[1] - led[0] > (end - start) / 2, sure))
        on[i] = _touched(first, last, len(times))
        tune |= _touched(first[found[i].leads], last[found[i].leads], len(times))
    shares = {name: float(there.mean()) for name, there in zip(names, on)} | {TUNE: float(tune.mean())}
    return Score(names, levels, {1: _together(found)}, shares)


def _touched(first: np.ndarray, last: np.ndarray, beats: int) -> np.ndarray:
    """(beats,) whether any of these stretches of beats, the last one with it, is there."""
    return np.cumsum(np.bincount(first, minlength=beats + 1) - np.bincount(last + 1, minlength=beats + 1))[:beats] > 0


def painted_score(fine: Mapping[str, FineNotes], level: Mapping[str, np.ndarray], lead: Lead | None, times: np.ndarray,
                  durations: np.ndarray) -> Score:
    """The score of these parts, from their notes, how loud they are at each beat, and who leads."""
    names = tuple(name for name in ORDER if name in fine)
    levels, loud = _levels(names, level)
    if lead is None:
        leads = np.array([[name == "voice"] for name in names]) & (levels > PLAYS)
    else:
        leads = np.stack([(lead.who == lead.names.index(name) if name in lead.names else lead.who < 0) & lead.sounding for name in names])
    end = float(times[-1] + durations[-1])
    notes, played = {}, np.zeros((len(names), len(times)), bool)
    for k in (1, STEPS):
        edges = np.append(times if k == 1 else steps(times, durations), end)
        found = []
        for i, name in enumerate(names):
            read = by_beats(fine[name]) if k == 1 else fine[name]
            strength = (chord_notes(read.notes) if name in CHORDS or name == "rest" else line_notes(read.line)) * np.repeat(loud[i], k)[:, None]
            of = held(strength, np.repeat(leads[i], k), edges)
            of.part[:] = i
            found.append(of)
            if k == 1:
                played[i] = (strength > SHOWN).any(axis=1)
        notes[k] = _together(found)
    shares = {name: float(on.mean()) for name, on in zip(names, played)} | {TUNE: float((played & leads).any(axis=0).mean())}
    return Score(names, levels, notes, shares)


def song_score(store: PartsStore, track_id: int, cfg: FeatureConfig, times: np.ndarray, durations: np.ndarray, lead: Lead | None,
               finer: bool = True) -> Score | None:
    """The score of a separated song, whoever leads in it being known (`lead.who_leads`): from the notes that Dettato heard, if they are
    there and wanted (`finer`), else from the program's own; None if it is not separated, or its notes have not been read."""
    if not store.exists(track_id):
        return None
    instruments = [name for name in store.instruments(track_id) if name != LEFT]
    parts = ("bass", "voice", *(instruments or ["rest"]))
    times, durations = np.asarray(times, np.float64), np.asarray(durations, np.float64)
    heard = {part: store.played(track_id, part) for part in parts} if finer and store.has_played(track_id) else {}
    played = {part: notes for part, notes in heard.items() if notes is not None}
    level = dict(zip(*song_levels(store, track_id, times, durations)))
    if len(played) < len(parts):
        fine = part_fine_notes(store, track_id, cfg, len(times), parts)
        return None if fine is None else painted_score(fine, level, lead, times, durations)
    voices = {"voice": store.played(track_id, LEAD_VOICE), BACKING: store.played(track_id, BACKING)} if store.voices(track_id) else {}
    sung = {part: notes for part, notes in voices.items() if notes is not None}
    if len(sung) == 2:
        played |= sung
        level |= zip(sung, over_beats(np.concatenate([store.voice_levels(track_id), store.levels(track_id)[-1:]]), times, durations))
    bass = part_fine_notes(store, track_id, cfg, len(times), ("bass",))
    line = (None, None) if bass is None else (bass["bass"].line, np.append(steps(times, durations), times[-1] + durations[-1]))
    return played_score({part: that_count(part, notes, *line) for part, notes in played.items()}, level, lead, times, durations)
