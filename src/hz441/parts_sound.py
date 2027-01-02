"""The sound of a walk that mixes parts (`parts_walk`): rendered whole, or played live.

Each lane is a plan of its own, played as walks and shadows are (`shadow.py`), but for what a piece is made of
(`part_audio`): the stored sound of one part of a song, its beats laid on the walk's and its key moved (`lay.py`). The
lanes add up to the music, `HEADROOM` lower: a record is mastered so that its own parts together just fit, and those of
four records peak higher. Only the sum is kept from clipping: its peaks are bent, which hardly ever happens.

Each lane can be made softer, louder or silent while the walk plays (`gains`, which the mixer sets). With one of them louder, or where the
walk was asked to be louder (`wishes`), the peaks would be bent more often, so then a limiter lowers them beforehand (`mix.Limiter`).

Every part starts at a cut: the crossfade ends there, so that the new piece's first hit comes in whole.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path

import numpy as np

from .audition import KNEE, SR, apply_pan, decode_excerpt, soft_clip
from .lanes import FOUR
from .lay import WINDOWS, lay
from .mix import AHEAD as LIMITER_AHEAD
from .mix import Limiter
from .parts.voices import BACKING, LEAD_VOICE
from .parts_walk import PartPiece, PartsPlan
from .shadow import AHEAD, ShadowStream, crossfade_ends, faded, render_shadow

HEADROOM = 10 ** (-3 / 20)              # 3 dB
SEEN = 0.1                              # s over which the loudness of each lane is taken
Sound = Callable[[int, str], Path]      # (track id, part or instrument) -> its file (`PartsStore.sound`)


def excerpt(source: str, sound: Callable[[str], Path], start: float, seconds: float) -> np.ndarray:
    """(n, 2) float32 at SR of what a song plays from `start` (s), at most `seconds` long: of a part, of an instrument, or of its lead
    voice. That one has no file: it is the voice without those who sing behind it, if anybody does."""
    def read(what: str) -> np.ndarray:
        return decode_excerpt(str(sound(what)), start, seconds).astype(np.float32) / 32768

    if source != LEAD_VOICE:
        return read(source)
    voice = read("voice")
    if sound(BACKING).is_file():
        others = read(BACKING)[:len(voice)]
        voice[:len(others)] -= others
    return voice


def part_audio(p: PartPiece, sound: Callable[[str], Path], crossfade: float) -> tuple[int, np.ndarray]:
    """A piece's sound as `shadow.piece_audio` gives it: the sample of the walk where it starts, and float32 stereo at SR,
    its crossfades at its ends. `sound(source)`: the file of a part, or of an instrument, of its song."""
    lead, tail = crossfade_ends(crossfade)
    more = 2 * WINDOWS[p.source] / SR                           # what the windows at its ends reach for
    first = max(0.0, p.marks[0] - lead - more)
    x = excerpt(p.source, sound, first, p.marks[-1] + tail + more - first)
    marks = np.asarray(p.marks)
    beats = lead + (np.array(p.laid) if p.laid else np.linspace(0.0, p.length, len(marks)))
    n = int(round((lead + p.length + tail) * SR))
    y = lay(x, marks - first, beats, p.bend, p.source)[:n]        # (the song may end sooner)
    y = np.pad(y, ((0, n - len(y)), (0, 0))) * np.float32(10 ** (p.gain_db / 20))
    if p.turn:
        y *= 10 ** (p.louder(np.arange(n) / SR - lead).astype(np.float32)[:, None] / 20)
    return int(round((p.at - lead) * SR)), faded(y, p, crossfade, lead)


def _files(sound: Sound, ids: Iterable[int]) -> dict[int, Callable[[str], Path]]:
    """What the streams take for the files of these songs: each piece has its own of its song's."""
    return {int(t): partial(sound, int(t)) for t in ids}


def _louder(gains: Mapping[str, float]) -> bool:
    return any(gain > 1 for gain in gains.values())


def render_parts(plan: PartsPlan, sound: Sound, span: tuple[float, float] | None = None, parts: Iterable[str] | None = None,
                 workers: int = 4, fade: float = 0.0, gains: Mapping[str, float] | None = None) -> np.ndarray:
    """The walk, or its seconds `span`, stereo (n, 2) at SR; `parts`: only these lanes, not all; `fade`: a walk that does not end by
    itself fades out over its last so many seconds; `gains` of the lanes: 1 where nothing is said."""
    span, gains = (0.0, plan.length) if span is None else span, gains or {}
    lanes = [np.float32(gains.get(part, 1.0)) * render_shadow(plan.lanes[part], _files(sound, plan.lanes[part].songs()), span,
                                                              workers=workers, decode=part_audio) for part in (plan.lanes if parts is None else parts)]
    out = np.sum(lanes, axis=0) * np.float32(HEADROOM)
    n = min(int(fade * SR), len(out))
    if n and not plan.ends and not any(p.fade != (0.0, 0.0) for lane in plan.lanes.values() for p in lane.pieces[-1:]):
        out[len(out) - n:] *= (np.linspace(1, 0, n, dtype=np.float32) ** 2)[:, None]
    if _louder(gains) or plan.wishes.louder:
        out = _limited(Limiter(), np.pad(out, ((0, LIMITER_AHEAD), (0, 0))))
    return soft_clip(out)


def _limited(limiter: Limiter, y: np.ndarray) -> np.ndarray:
    """What the limiter gives back for the next frames, so low that nothing is bent any more."""
    return KNEE * limiter.push(y / np.float32(KNEE))


class PartsStream:
    """A walk that mixes parts played live, with what the player asks of a `ShadowStream`. One clock for all lanes."""

    def __init__(self):
        self.lanes = {lane: ShadowStream(part_audio, workers=1) for lane in FOUR}
        self.plan: PartsPlan | None = None
        self.level, self.pan = 1.0, 0.0
        self.gains: Mapping[str, float] = {}    # of the lanes: 1 where nothing is said. Others are put here, never changed in place
        self._limiter: Limiter | None = None    # from when a lane is louder than usual, to the next seek
        self._powers: deque[tuple[int, int, dict[str, float]]] = deque(maxlen=200)      # (first frame, end, {lane: mean square})
        self._together = threading.Lock()       # a seek moves the lanes all at once, not half before a block and half after

    def set_plan(self, plan: PartsPlan | None, sound: Sound | None = None, ids: Iterable[int] = ()) -> None:
        """`ids`: the songs the walk may come to (it grows while it plays)."""
        ids = list(ids)
        files = {} if plan is None else _files(sound, {*ids, *plan.songs()})
        with self._together:
            self.plan, had = plan, self.lanes
            if plan is not None:                                # (the walk before may have had others)
                self.lanes = {lane: had.get(lane) or self._like(had["rest"]) for lane in plan.lanes}
            self._anew()
            for part, lane in self.lanes.items():
                lane.set_plan(None if plan is None else plan.lanes[part], files)
        for gone in had.keys() - self.lanes.keys():
            had[gone].close()

    @staticmethod
    def _like(other: ShadowStream) -> ShadowStream:
        """One more lane, where this one is."""
        new = ShadowStream(part_audio, workers=1)
        new.seek(other.position)
        return new

    def revise(self, part: str) -> None:
        """A lane of the plan has other pieces (`PartsPlan.change`)."""
        if self.plan is not None:
            self.lanes[part].revise(self.plan.lanes[part])

    def decoded(self, plan: PartsPlan) -> dict[str, dict]:
        """What this plan plays soon and the one playing does not (`go_on`). It takes a moment: for another thread than the window's."""
        return {part: lane.decoded(plan.lanes[part]) for part, lane in self.lanes.items()}

    def go_on(self, plan: PartsPlan, ready: Mapping[str, dict] | None = None) -> None:
        """The same walk, planned again: it plays on where it is, without a gap if what comes is `ready`."""
        with self._together:
            self.plan = plan
            for part, lane in self.lanes.items():
                lane.revise(plan.lanes[part], (ready or {}).get(part))

    def seek(self, seconds: float) -> None:
        with self._together:
            self._anew()
            for lane in self.lanes.values():
                lane.seek(seconds)

    def _anew(self) -> None:
        """What sounds next does not go on from what sounded: it begins as loud as the lanes are by now."""
        self._limiter = None
        self._powers.clear()
        self._set_levels()

    def _set_levels(self) -> None:
        gains = self.gains
        for part, lane in self.lanes.items():
            lane.level = self.level * gains.get(part, 1.0)

    @property
    def position(self) -> float:
        limiter = self._limiter
        return self.lanes["rest"].position - (0 if limiter is None else limiter.held) / SR

    def loudness(self, seconds: float) -> dict[str, float]:
        """{lane: the mean square of what is heard of it}, over the `SEEN` seconds before this moment; nothing if that has not been
        played, or a while ago."""
        end = round(seconds * SR)
        with self._together:
            near = [(min(b, end) - max(a, end - round(SEEN * SR)), power) for a, b, power in self._powers]
        near = [(n, power) for n, power in near if n > 0]
        frames = sum(n for n, _ in near)
        return {part: sum(n * power[part] for n, power in near) / frames for part in self.lanes} if near else {}

    def piece_at(self, seconds: float) -> PartPiece | None:
        """The piece of the rest that sounds, or of another lane while it does not play."""
        found = self.plan.sounding(seconds) if self.plan is not None else {}
        return found.get("rest") or next(iter(found.values()), None)

    def prefetch(self, ahead: float = AHEAD, wait: bool = False) -> None:
        for lane in self.lanes.values():
            lane.prefetch(ahead, wait)

    def close(self) -> None:
        for lane in self.lanes.values():
            lane.close()

    def render(self, n: int) -> np.ndarray:
        with self._together:
            self._set_levels()
            if self._limiter is None and (_louder(self.gains) or (self.plan is not None and self.plan.wishes.louder)):
                self._limiter = Limiter()
            more = 0 if self._limiter is None or self._limiter.held else LIMITER_AHEAD
            at = round(self.lanes["rest"].position * SR)
            blocks = {part: lane.mix(n + more) for part, lane in self.lanes.items()}
            self._powers.append((at, at + n + more, {part: float(np.square(y).mean()) for part, y in blocks.items()} if n else {}))
            out = np.sum(list(blocks.values()), axis=0) * np.float32(HEADROOM)
            if self._limiter is not None:
                out = _limited(self._limiter, out)
        return soft_clip(apply_pan(out, float(self.pan)))
