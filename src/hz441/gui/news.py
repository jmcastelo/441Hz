"""What a look at the music folders found, in the status bar until it is clicked: new songs, songs that are not found, and folders
that are not there."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QPushButton

from ..collection import short_path
from ..library import Track
from ..look import ScanResult
from ..music_files import under


def _songs(n: int) -> str:
    return f"{n:,} song{'s' * (n != 1)}"


class News(QPushButton):
    asked = Signal(list)            # clicked: the songs it is about

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFlat(True)
        self.setStyleSheet("color: #2a78d6;")
        self.new: set[int] = set()
        self.lost: set[int] = set()
        self.clicked.connect(self._on_click)
        self.hide()

    def tell(self, look: ScanResult, collection: Iterable[Track]) -> None:
        """Add what this look found to what has not been read yet. `collection`: the songs there are now."""
        songs = {t.id: t for t in collection}
        self.new = (self.new | set(look.new)) & songs.keys()
        self.lost = {t for t in self.lost | set(look.lost) if t in songs and not songs[t].found}
        gone = {t for t in self.lost if any(under(songs[t].path, folder) for folder in look.away)}
        said = [f"{len(self.new):,} new song{'s' * (len(self.new) != 1)}"] if self.new else []
        said += [f"{short_path(folder)} is not there" for folder in look.away]
        said += [f"{len(self.lost - gone):,} not found"] if self.lost - gone else []
        ours = [t for t in self.new if songs[t].chosen]
        about = []
        if self.new:
            about.append(f"{_songs(len(ours))} joined your library, as the folder has a tick" if ours else
                         "They are listed, and not in your library: none is in a folder with a tick")
        if len(ours) not in (0, len(self.new)):
            about.append(f"{_songs(len(self.new) - len(ours))} only listed")
        if look.away:
            about.append("The songs of a folder that is not there wait for it, with all their work")
        self.setText(", ".join(said))
        self.setToolTip("\n".join([*about, "Click to see them in the Library window."]))
        self.setVisible(bool(said))

    def _on_click(self) -> None:
        songs = sorted(self.new | self.lost)
        self.new, self.lost = set(), set()
        self.hide()
        self.asked.emit(songs)


__all__ = ["News"]
