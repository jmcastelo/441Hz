"""The line under the Library window: what the ticks that wait would do, how long it would take, and the button that does it."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from ..collection import ANALYSED, Draft, analysis_seconds
from ..library import Track
from ..old_analyses import size_text
from ..parts.run import ROOM
from .refits import what_follows
from .runners import UNKNOWN_LENGTH, save_speed, saved_speed, span_text

SPEED_KEY = "analysis/speed"        # how many times faster than the music a song is analysed by one worker, as last measured
SPEED = 35.0                        # until then (a core of 2020 did 34, one of 2023 41)
BYTES_PER_SECOND = 7000             # of music, in the analysis (2.4 kB) and in the eight spaces (4.7 kB)
NOTHING = "Tick what you want in your library. Nothing happens until you press Apply."


def _workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def remember_analysis(lengths: Sequence[float], seconds: float) -> None:
    """How fast songs of these lengths were analysed together, if they were enough to keep every worker busy."""
    if len(lengths) >= 2 * _workers():
        save_speed(SPEED_KEY, sum(lengths) / _workers(), seconds)


def analysis_text(tracks: Mapping[int, Track], songs: Sequence[int]) -> tuple[str, float]:
    """How long the analysis of these songs takes, in words, and how many bytes it needs."""
    lengths = [t if (t := tracks[s].duration or 0) > 0 else UNKNOWN_LENGTH for s in songs]
    return (f"about {span_text(analysis_seconds(lengths, _workers(), saved_speed(SPEED_KEY) or SPEED))}",
            sum(lengths) * BYTES_PER_SECOND)


def music(tracks: Mapping[int, Track], songs: Sequence[int]) -> float:
    return sum(max(tracks[s].duration or 0.0, 0.0) for s in songs)


def _count(n: int) -> str:
    return f"{n:,} song{'s' * (n != 1)}"


def _what(draft: Draft) -> str:
    """The first line: what would change."""
    added, aside = draft.added, draft.aside
    said = [f"<b>{_count(len(added))} to add</b> ({span_text(music(draft.collection.songs, added))} of music)"] if added else []
    said += [f"<b>{len(aside):,} to set aside</b>" if added else f"<b>{_count(len(aside))} to set aside</b>"] if aside else []
    if said:
        return ", ".join(said) + (". What is set aside keeps all its work." if aside else ".")
    rules = draft.rules
    names = f"“{Path(next(iter(rules))).name}”" if len(rules) == 1 else f"{len(rules):,} folders"
    on = set(rules.values())
    return f"New files in {names} " + ("will join your library automatically." if on == {True} else
                                       "will no longer join your library." if on == {False} else "will be treated as you ticked them.")


def describe(draft: Draft, free: float, more: tuple[str, float] = ("", 0.0)) -> tuple[str, bool]:
    """What the ticks would do, and whether they can: there may be no room for it. `free`: bytes on the disk; `more`: what the added
    songs get besides their analysis, and its bytes (`NewSongs.cost`)."""
    if not draft.waiting:
        return NOTHING, False
    text, added, todo = _what(draft), draft.added, draft.to_analyse
    also, size = more
    if not todo:
        text += "<br>They have been analysed before, so they are back at once." if added and any(
            draft.collection.songs[s].found for s in added) else ""
        if not also:
            return text, True
    else:
        time, room = analysis_text(draft.collection.songs, todo)
        size += room
        which = "" if len(todo) == len(added) else f" of {len(todo):,} of them"
        text += f"<br>Analysis{which}: {time}, and then {what_follows(len(todo), not draft.collection.work[ANALYSED])}."
    if also:
        text += f" After that, their {also}."
    if size + ROOM > free:
        return f"{text} <b>Not enough room:</b> it takes {size_text(size)} on the disk, which has {size_text(free)} free.", False
    return f"{text} About {size_text(size)} on the disk, which has {size_text(free)} free.", True


class DraftLine(QWidget):
    applyAsked = Signal()
    undoAsked = Signal()

    def __init__(self, data_dir: Path, parent=None):
        super().__init__(parent)
        self.data_dir = data_dir
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.undo = QPushButton("Undo ticks")
        self.undo.setToolTip("Put the ticks back as they are in your library")
        self.apply = QPushButton("Apply")
        self.undo.clicked.connect(self.undoAsked)
        self.apply.clicked.connect(self.applyAsked)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.text, 1)
        row.addWidget(self.undo)
        row.addWidget(self.apply)
        self.make_room(2)

    def make_room(self, lines: int) -> None:
        """For so many lines at least, so that the tree does not jump when there is something to say."""
        self.text.setMinimumHeight(lines * self.fontMetrics().lineSpacing() + 2)

    def show_draft(self, draft: Draft, more: tuple[str, float] = ("", 0.0)) -> None:
        text, can = describe(draft, shutil.disk_usage(self.data_dir).free, more)
        self.text.setText(text)
        self.apply.setEnabled(can)
        self.undo.setEnabled(draft.waiting)


__all__ = ["DraftLine", "analysis_text", "describe", "music", "remember_analysis"]
