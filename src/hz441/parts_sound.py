"""The sound of a walk that mixes parts (`parts_walk`): rendered whole, or played live.

Each lane is a plan of its own, played as walks and shadows are (`shadow.py`), but for what a piece is made of
(`part_audio`): the stored sound of one part of a song, its beats laid on the walk's and its key moved (`lay.py`). The
lanes add up to the music, `HEADROOM` lower: a record is mastered so that its own parts together just fit, and those of
four records peak higher. Only the sum is kept from clipping.

Every part starts at a cut: the crossfade ends there, so that the new piece's first hit comes in whole.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

import numpy as np

from .audition import SR, apply_pan, decode_excerpt, soft_clip
from .lay import WINDOWS, lay
from .parts import PARTS
from .parts_walk import PartPiece, PartsPlan
from .shadow import AHEAD, ShadowStream, crossfade_ends, faded, render_shadow

HEADROOM = 10 ** (-3 / 20)              # 3 dB
Sound = Callable[[int, str], Path]      # (track id, part or instrument) -> its file (`PartsStore.sound`)


def part_audio(p: PartPiece, sound: Callable[[str], Path], crossfade: float) -> tuple[int, np.ndarray]:
    """A piece's sound as `shadow.piece_audio` gives it: the sample of the walk where it starts, and float32 stereo at SR,
    its crossfades at its ends. `sound(source)`: the file of a part, or of an instrument, of its song."""
    lead, tail = crossfade_ends(crossfade)
    more = 2 * WINDOWS[p.source] / SR                           # what the windows at its ends reach for
    first = max(0.0, p.marks[0] - lead - more)
    x = decode_excerpt(str(sound(p.source)), first, p.marks[-1] + tail + more - first).astype(np.float32) / 32768
    marks = np.asarray(p.marks)
    beats = lead + (np.array(p.laid) if p.laid else np.linspace(0.0, p.length, len(marks)))
    n = int(round((lead + p.length + tail) * SR))
    y = lay(x, marks - first, beats, p.bend, p.source)[:n]        # (the song may end sooner)
    y = np.pad(y, ((0, n - len(y)), (0, 0))) * np.float32(10 ** (p.gain_db / 20))
    return int(round((p.at - lead) * SR)), faded(y, p, crossfade, lead)


def _files(sound: Sound, ids: Iterable[int]) -> dict[int, Callable[[str], Path]]:
    """What the streams take for the files of these songs: each piece has its own of its song's."""
    return {int(t): partial(sound, int(t)) for t in ids}


def render_parts(plan: PartsPlan, sound: Sound, span: tuple[float, float] | None = None, parts: Iterable[str] = PARTS,
                 workers: int = 4, fade: float = 0.0) -> np.ndarray:
    """The walk, or its seconds `span`, stereo (n, 2) at SR; `parts`: only these lanes; `fade`: a walk that does not end by
    itself fades out over its last so many seconds."""
    span = (0.0, plan.length) if span is None else span
    lanes = [render_shadow(plan.lanes[part], _files(sound, plan.lanes[part].songs()), span, workers=workers, decode=part_audio)
             for part in parts]
    out = np.sum(lanes, axis=0) * np.float32(HEADROOM)
    n = min(int(fade * SR), len(out))
    if n and not any(p.fade != (0.0, 0.0) for lane in plan.lanes.values() for p in lane.pieces[-1:]):
        out[len(out) - n:] *= (np.linspace(1, 0, n, dtype=np.float32) ** 2)[:, None]
    return soft_clip(out)


class PartsStream:
    """A walk that mixes parts played live, with what the player asks of a `ShadowStream`. One clock for the four lanes."""

    def __init__(self):
        self.lanes = {part: ShadowStream(part_audio, workers=1) for part in PARTS}
        self.plan: PartsPlan | None = None
        self.level, self.pan = 1.0, 0.0
        self._together = threading.Lock()       # a seek moves the lanes all at once, not half before a block and half after

    def set_plan(self, plan: PartsPlan | None, sound: Sound | None = None, ids: Iterable[int] = ()) -> None:
        """`ids`: the songs the walk may come to (it grows while it plays)."""
        ids = list(ids)
        files = {} if plan is None else _files(sound, {*ids, *plan.songs()})
        with self._together:
            self.plan = plan
            for part, lane in self.lanes.items():
                lane.set_plan(None if plan is None else plan.lanes[part], files)

    def revise(self, part: str) -> None:
        """A lane of the plan has other pieces (`PartsPlan.change`)."""
        if self.plan is not None:
            self.lanes[part].revise(self.plan.lanes[part])

    def seek(self, seconds: float) -> None:
        with self._together:
            for lane in self.lanes.values():
                lane.seek(seconds)

    @property
    def position(self) -> float:
        return self.lanes["rest"].position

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
            for lane in self.lanes.values():
                lane.level = self.level
            out = np.sum([lane.mix(n) for lane in self.lanes.values()], axis=0) * np.float32(HEADROOM)
        return soft_clip(apply_pan(out, float(self.pan)))
