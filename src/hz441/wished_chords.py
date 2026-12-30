"""Which chords the harmony of a mixed walk is asked for, beat by beat, as they sound (M57). `parts_wishes.Guide` has one of these.

The marks of the row *chords* hold rounds (`written_chords`). One repeats from its mark to the next. Where a section comes back, it goes
on where it did the first time, and from there on into what follows.

**In which key.** They are written as if in C major or A minor, and sound in the key that is asked for. Where none is, they sound in one that the walk
looks for once (`_look`): with s_h the mean, over the ten songs that play them best with their home on h, of how much of its best four bars is on
these chords, and k_h the share of the last chords played that lies in that key, the one with the highest

    s_h + 0.1 · k_h .

Between the best key and the worst s_h differs little, so the walk goes to a near one. All marks of the row sound in it, or a verse and its
chorus would no longer belong together. No Qt.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .analysis.harmony import N_CHORDS, NONE
from .parts_choice import KEY_COST, turned
from .wishes import Row
from .written_chords import BAR, by_the_beat

if TYPE_CHECKING:
    from .parts_wishes import Guide

NEAR = 0.1              # what it is worth to a key that all of the last chords played lie in it
SOME = 10               # songs: a key is as good as those are on the whole that play the chords best in it
LOOK = 4 * BAR          # beats that a place of a song is judged by,
BLOCKS = 4              # and so many of them of long rounds
CERTAIN = np.eye(N_CHORDS, dtype=np.float32)        # (chords written, chords): 1 where one is the other; where anything may sound, all are
CERTAIN[NONE] = 1


class WishedChords:
    def __init__(self, guide: Guide):
        self.guide = guide
        self.home: int | None = None            # the key (0–11) in which they sound where none is asked for, once it is known

    @property
    def _row(self) -> tuple[int, Row]:
        return self.guide.rows.get(("chords", ""), (0, Row("chords", ())))

    def asked(self, before: float = math.inf) -> bool:
        """Whether any are asked for from some beat before this one on."""
        i, row = self._row
        return any(mark.value is not None and self.guide.beat_of(i, k) < before for k, mark in enumerate(row.marks))

    def at(self, beat: int, beats: int) -> np.ndarray | None:
        """(beats, chords) those asked for from a beat on, as they sound: 1 for the chord, or for all where any will do. None if none are."""
        found = self._written(beat, beats)
        return None if found is None else turned(CERTAIN[found], self._key(beat))

    def alike(self, beat: int, other: int, beats: int) -> bool:
        """Whether the same are asked for from two beats on, in whichever key."""
        a, b = self._written(beat, beats), self._written(other, beats)
        return a is b or (a is not None and b is not None and np.array_equal(a, b))

    def fit(self, bar: int, end: int) -> np.ndarray:
        """(end − bar,) how much of the harmony is on them in each bar, 0–1; NaN where none are asked for, or none were yet when it was chosen: the
        key in which they sound is not looked for here, or a walk would depend on when one asks what came of it."""
        out = np.full(max(end - bar, 0), np.nan)
        for k in range(len(out)) if self._row[1].marks else ():
            beat = (bar + k) * BAR
            asked, key = self._written(beat, BAR), self.guide.key_at(beat)
            key = self.home if key is None else key
            if asked is not None and key is not None:
                out[k] = float((turned(CERTAIN[asked], key) * self.guide.walk.sounding[beat:beat + BAR]).sum()) / BAR
        return out

    # --- which --------------------------------------------------------------------------------

    def _written(self, beat: int, beats: int) -> np.ndarray | None:
        """(beats,) their numbers as they are written."""
        found = self.guide.in_force("chords", "", beat)
        if found is None:
            return None
        chords = by_the_beat(str(found[1].marks[found[2]].value))
        return chords[(self._gone(*found, beat) + np.arange(beats)) % len(chords)]

    def _gone(self, i: int, row: Row, k: int, beat: int) -> int:
        """How many beats of the round have gone by at a beat for which mark k holds."""
        came, start, before = self.guide.unfolded.origin(row, k), self.guide.beat_of(i, k), 0
        if came.kind == "set":                                  # (it says again what was said before)
            if again := self.guide.comes_again(start):
                then = self.guide.in_force("chords", "", again[0])
                before = self._gone(*then, again[0]) if then else 0
            else:
                before = start - next((self.guide.beat_of(i, j) for j in range(k) if self.guide.unfolded.origin(row, j) == (came.mark, "own")), start)
        return beat - start + before

    # --- in which key ---------------------------------------------------------------------------

    def _key(self, beat: int) -> int:
        key = self.guide.key_at(beat)
        if key is None:
            key = self.home = self._look(beat) if self.home is None else self.home
        return key

    def _look(self, beat: int) -> int:
        """The key for them where none is asked for: that of the last mark that did, or the best one."""
        i, row = self.guide.rows.get(("key", ""), (0, Row("key", ())))
        if past := [k for k, mark in enumerate(row.marks) if mark.value is not None and self.guide.beat_of(i, k) <= beat]:
            return self.guide.key_of(i, row, past[-1]) or 0
        texts = dict.fromkeys(str(mark.value) for mark in self._row[1].marks if mark.value is not None)
        worth, starts = NEAR * self.guide.keys_played(beat), self._places()
        for text in texts if len(starts) else ():
            worth = worth + self._in_each_key(by_the_beat(text), starts) / len(texts)
        return int(worth.argmax())

    def _places(self) -> np.ndarray:
        """The rows from which some song of the walk can carry the harmony for `LOOK` beats."""
        walk, m = self.guide.walk, self.guide.walk.material
        s = m.windows(LOOK)[0]
        able = [walk._able(s, LOOK, "rest", source) for source in walk.band["rest"] if source in m.level]
        return s[walk.pool[m.song[s]] & np.any(able, axis=0)]

    def _in_each_key(self, chords: np.ndarray, starts: np.ndarray) -> np.ndarray:
        """(12,) how well the walk's songs play a round with its home on each note."""
        walk, m = self.guide.walk, self.guide.walk.material
        first = np.flatnonzero(np.diff(m.song[starts], prepend=-1))
        total, blocks = np.zeros(12), range(0, min(len(chords), BLOCKS * LOOK), LOOK)
        for start in blocks:
            asked = CERTAIN[chords[(start + np.arange(LOOK)) % len(chords)]]
            songs = np.stack([np.maximum.reduceat(on_them(m.chances, starts, turned(asked, up)), first) for up in range(12)])
            moved = [songs[(np.arange(12) - up) % 12] - KEY_COST * abs(up) for up in range(-walk.options.mix_keys, walk.options.mix_keys + 1)]
            total += np.sort(np.max(moved, axis=0), axis=1)[:, -SOME:].mean(1)
        return total / len(blocks)

    def home_played(self) -> int | None:
        """In which key they sounded where none was asked for, in a walk that is known only by what it plays."""
        sounding, worth = self.guide.walk.sounding, np.zeros(12)
        for beat in range(0, len(sounding) // BAR * BAR if self._row[1].marks else 0, BAR):
            asked = self._written(beat, BAR)
            if asked is not None and self.guide.key_at(beat) is None:
                worth += [float((turned(CERTAIN[asked], up) * sounding[beat:beat + BAR]).sum()) for up in range(12)]
        return int(worth.argmax()) if worth.any() else None


def on_them(chances: np.ndarray, starts: np.ndarray, asked: np.ndarray) -> np.ndarray:
    """(starts,) how much of the passages from there is on the chords asked for (beats, chords)."""
    out = np.zeros(len(starts))
    for b, chord in enumerate(asked):
        out += chances[starts + b, int(chord.argmax())] if chord.sum() == 1 else 1.0
    return out / len(asked)
