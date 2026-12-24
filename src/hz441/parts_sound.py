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
from pathlib import Path

import numpy as np

from .audition import SR, apply_pan, decode_excerpt, soft_clip
from .lay import WINDOWS, lay
from .parts import PARTS
from .parts_walk import PartPiece, PartsPlan
from .shadow import AHEAD, ShadowStream, crossfade_ends, faded, render_shadow

HEADROOM = 10 ** (-3 / 20)              # 3 dB
Sound = Callable[[int, str], Path]      # (track id, part) -> its file (`PartsStore.sound`)


def part_audio(p: PartPiece, path: str, crossfade: float) -> tuple[int, np.ndarray]:
    """A piece's sound as `shadow.piece_audio` gives it: the sample of the walk where it starts, and float32 stereo at SR,
    its crossfades at its ends."""
    lead, tail = crossfade_ends(crossfade)
    more = 2 * WINDOWS[p.lane] / SR                             # what the windows at its ends reach for
    first = max(0.0, p.marks[0] - lead - more)
    x = decode_excerpt(path, first, p.marks[-1] + tail + more - first).astype(np.float32) / 32768
    marks = np.asarray(p.marks)
    beats = lead + np.linspace(0.0, p.length, len(marks))
    n = int(round((lead + p.length + tail) * SR))
    y = lay(x, marks - first, beats, p.bend, p.lane)[:n]        # (the song may end sooner)
    y = np.pad(y, ((0, n - len(y)), (0, 0))) * np.float32(10 ** (p.gain_db / 20))
    return int(round((p.at - lead) * SR)), faded(y, p, crossfade, lead)


def _files(plan: PartsPlan, sound: Sound, part: str, ids: Iterable[int] | None = None) -> dict[int, str]:
    return {int(t): str(sound(int(t), part)) for t in (plan.lanes[part].songs() if ids is None else ids)}


def render_parts(plan: PartsPlan, sound: Sound, span: tuple[float, float] | None = None, parts: Iterable[str] = PARTS,
                 workers: int = 4) -> np.ndarray:
    """The walk, or its seconds `span`, stereo (n, 2) at SR; `parts`: only these lanes."""
    span = (0.0, plan.length) if span is None else span
    lanes = [render_shadow(plan.lanes[part], _files(plan, sound, part), span, workers=workers, decode=part_audio)
             for part in parts]
    return soft_clip(np.sum(lanes, axis=0) * np.float32(HEADROOM))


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
        files = {} if plan is None else {part: _files(plan, sound, part, {*ids, *plan.songs()}) for part in PARTS}
        with self._together:
            self.plan = plan
            for part, lane in self.lanes.items():
                lane.set_plan(None if plan is None else plan.lanes[part], files.get(part))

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
