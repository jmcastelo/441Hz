"""Rubbish is collected in the window's thread alone, and the large collections wait while the program makes the sound.

Python frees most things at once. What refers to itself, as widgets and what they call often do, is found by its collector, which
runs in whichever thread has just made one object too many. A widget that is freed in another thread than the window's can crash Qt.
So the collector's own rule is off while the program runs, and a timer of the window's thread does its work.

Nothing else in Python runs during a collection, the sound of a mix, a walk, a shadow or the Audition board included. The new objects take a
moment. All of them take 0.1 to 0.2 s in a large library, and the sound card holds 0.08 s of sound: a gap. So while such a sound plays,
a collection of many objects waits until it stops.
"""

from __future__ import annotations

import gc
from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer

from .audio_engine import playing

EVERY = 200             # ms between two looks at how much there is to do
YOUNG = 2_000           # new objects worth a collection, as for Python itself
TURNS = 10              # collections of the new objects for each one that also takes those which outlived the last ones
MANY = 100_000          # objects that take too long while a sound is made (some 10 ms)
GROWN = 0.25            # as many more than after the last collection of everything, in proportion: time for another one
TOO_MUCH = 3_000_000    # as many more, some 300 MB: it waits for the sound no longer


class Rubbish(QObject):
    def __init__(self, parent: QObject | None = None, playing: Callable[[], bool] = playing):
        super().__init__(parent)
        self._playing = playing
        self.waits = False                      # for the sound to stop: a collection of everything
        gc.disable()
        self._everything()
        self.timer = QTimer(self, interval=EVERY)
        self.timer.timeout.connect(self.look)
        self.timer.start()

    def end(self) -> None:
        """From here on Python follows its own rule again."""
        self.timer.stop()
        gc.unfreeze()
        gc.enable()

    def look(self) -> None:
        """Collect what is worth it now."""
        new, playing = gc.get_count()[0], self._playing()
        if self.waits and not playing:
            return self._everything()
        if new < YOUNG:
            return
        self._turn += 1
        both = self._turn > TURNS               # the new ones, and those that outlived the last collections
        self._young += new
        if playing and (self._young if both else new) > MANY:
            gc.freeze()                         # set aside at once, unseen; `_everything` takes them back
            self.waits, left = True, new
        else:
            left = new - gc.collect(int(both))
        if both:
            self._turn = self._young = 0
        self.more += left
        if self.more > (TOO_MUCH if playing else self.all * GROWN):
            self._everything()
        elif self.more > self.all * GROWN:
            self.waits = True

    def _everything(self) -> None:
        gc.unfreeze()
        gc.collect()
        gc.freeze()                             # (only to count them, which is quick)
        self.all = max(gc.get_freeze_count(), 10 * YOUNG)       # how many there are
        gc.unfreeze()
        self.more = 0                           # how many have come since
        self._turn = self._young = 0            # collections since the last one of both kinds, and the objects they saw
        self.waits = False


__all__ = ["Rubbish"]
