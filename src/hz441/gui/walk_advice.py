"""How many songs of the walk can do what the strip of wishes asks for (`who_can`; M57), found in the thread in which walks are planned.

One question at a time: while a mark is dragged the wishes change faster than songs are counted, and only the last ones matter. Until somebody has
done something with the strip, or there is a walk, nothing is asked (`wake`): the songs would have to be read for it.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, Signal

from ..walk import WalkOptions
from ..who_can import Span, WhoCan
from ..wishes import Wishes

Spans = dict[tuple[str, str], list[Span]]


class Advice(QObject):
    counted = Signal()              # the songs were counted

    def __init__(self, planner=None, walk: Callable[[], tuple | None] = lambda: None, options: Callable[[], WalkOptions | None] = lambda: None, parent=None):
        """`planner.ask` and its `answered`, as in `walks_panel`; `walk()`: the space of the walk's songs, all tracks, and the ids of those that may
        play (None: all); `options()`: those of the walk."""
        super().__init__(parent)
        self.planner, self._walk, self._options = planner, walk, options
        self.spans: Spans = {}                      # (what, lane) -> what there is to choose from, all along the row
        self.awake = False
        self._wanted: tuple | None = None           # the last question: (of which songs, about what)
        self._asked: tuple | None = None            # the one that is being answered
        self._songs: tuple[tuple, WhoCan] | None = None         # (in the planning thread) the songs, and of what they are
        if planner is not None:
            planner.answered.connect(self._answer)

    def wake(self) -> None:
        self.awake = True

    def wonder(self, wishes: Wishes, home: int | None, end: float) -> None:
        """Ask for `WhoCan.along`; `counted` follows, unless that is known."""
        walk, options = self._walk(), self._options()
        if not self.awake or self.planner is None or walk is None or options is None:
            return
        emb, _, pool = walk
        wanted = ((id(emb), None if pool is None else frozenset(pool), self.planner.read, options), (wishes.rows, home, end))
        if wanted != self._wanted:
            self._wanted = wanted
            self._ask()

    def _ask(self) -> None:
        walk, options = self._walk(), self._options()
        if self.planner is None or self._asked is not None or self._wanted is None or walk is None or options is None:
            return
        emb, tracks, pool = walk
        self._asked = which, (rows, home, end) = self._wanted

        def count(m) -> Spans:
            if self._songs is None or self._songs[0] != which:
                self._songs = which, WhoCan(m, options, pool)
            return self._songs[1].along(Wishes(rows), home, end)
        self.planner.ask((self, which, None), emb, tracks, count)

    def _answer(self, what, answer) -> None:
        if what[0] is not self:
            return
        asked, self._asked = self._asked, None
        if asked is not None and self._wanted is not None and asked[0] == self._wanted[0]:      # (else: of other songs)
            self.spans = answer or {}
            self.counted.emit()
        if asked != self._wanted:
            self._ask()
