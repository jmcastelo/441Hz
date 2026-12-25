"""The Side by side panel: the checked songs in several pictures at once, to compare them (M50).

A column for each song and a row for each picture, or the other way round. The songs are those checked in Songs, in that order, at
most `MOST`. The pictures are those of the Portraits panel (`pictures`), with options of their own: they start as comparing needs
them, the tapestry's colours on the scale of the space.

A click plays that moment and a double-click plays on from there, as in every picture, and the song that plays shows where it is in
all of its pictures. A click on a song's name focuses it, a double-click plays it.

The panel puts together what is made apart: its controls (`side_options`), the grid (`picture_grid`), the names (`side_names`) and
the views (`SideViews`), which are filled one at a time while the panel is seen, those in sight first, so that the window goes on
answering. While it is hidden nothing is worked out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QLabel, QStackedWidget, QVBoxLayout, QWidget

from .picture_data import NO_SPACE, PictureData
from .picture_grid import PictureGrid
from .picture_options import OptionsRow, PictureOptions
from .pictures import Picture, pictures_of
from .portrait_view import DIM, PortraitView
from .side_names import PictureName, SongName
from .side_options import SideOptions
from .state import AppState

MOST = 24               # songs side by side
NOTHING_CHECKED = "No song is checked: tick some in Songs to see them side by side"


class SideViews(QObject):
    """A view for each song in each picture. `keep` makes those that are missing and drops those that are not wanted; each is
    filled when its turn comes, once `go` is told and until `stop` is."""

    beatClicked = Signal(int, float, float)
    beatDoubleClicked = Signal(int, float)

    def __init__(self, pictures: Mapping[str, Picture], parent=None):
        super().__init__(parent)
        self.pictures = pictures
        self.views: dict[tuple[int, str], PortraitView] = {}        # (song, picture) → its view
        self._waiting: list[tuple[int, str]] = []
        self._playing: tuple[int, float | None] = (-1, None)
        self._going = False
        self._timer = QTimer(self, interval=0)
        self._timer.timeout.connect(self._fill)

    def keep(self, songs: Sequence[int], names: Sequence[str]) -> None:
        """Have these songs in these pictures, and nothing else."""
        wanted = [(tid, name) for name in names for tid in songs]
        for key in set(self.views) - set(wanted):
            view = self.views.pop(key)
            self.pictures[key[1]].forget(view)
            view.hide()
            view.deleteLater()
        self._waiting = [key for key in wanted if key in self._waiting or key not in self.views]
        for key in self._waiting:
            if key not in self.views:
                self.views[key] = self._make(key[1])
        self._start()

    def fill_again(self) -> None:
        """What they draw is another: each is to be filled anew."""
        self._waiting = list(self.views)
        self._start()

    def go(self) -> None:
        self._going = True
        self._start()

    def stop(self) -> None:
        self._going = False
        self._timer.stop()

    def full(self) -> bool:
        return not self._waiting

    def set_playhead(self, tid: int, seconds: float | None) -> None:
        """The song that plays, and where it is in it."""
        self._playing = tid, seconds
        for (song, _name), view in self.views.items():
            view.set_playhead(seconds if song == tid else None)

    def _make(self, name: str) -> PortraitView:
        view = self.pictures[name].view()
        view.message = ""                       # (nothing yet)
        view.set_titled(False)
        view.set_legend(False)
        view.beatClicked.connect(self.beatClicked)
        view.beatDoubleClicked.connect(self.beatDoubleClicked)
        return view

    def _start(self) -> None:
        if self._going and self._waiting:
            self._timer.start()

    def _fill(self) -> None:
        """Fill the next one; those in sight come first."""
        if not self._waiting:
            self._timer.stop()
            return
        key = next((k for k in self._waiting if not self.views[k].visibleRegion().isEmpty()), self._waiting[0])
        self._waiting.remove(key)
        view, (tid, name) = self.views[key], key
        self.pictures[name].put(view, tid)
        view.set_playhead(self._playing[1] if self._playing[0] == tid else None)


class SideBySidePanel(QWidget):
    def __init__(self, state: AppState, data: PictureData | None = None, parent=None):
        """`data`: what the pictures draw, if another panel has it already."""
        super().__init__(parent)
        self.state = state
        self.songs: list[int] = []
        self.how = PictureOptions("side", scale="space")
        self.pictures = pictures_of(data or PictureData(state), self.how)
        self.options = SideOptions({key: (p.label, p.tip) for key, p in self.pictures.items()})
        self.views = SideViews(self.pictures, self)
        self.grid = PictureGrid()
        self.grid.set_side(self.options.side())
        self.names: dict[int, SongName] = {}
        self.message = QLabel(alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        self.message.setStyleSheet(f"color: {DIM.name()};")
        self.stack = QStackedWidget()
        self.stack.addWidget(self.message)
        self.stack.addWidget(self.grid)
        controls = OptionsRow(*self.how.groups)         # (not shown yet: they come with the names of the pictures)
        controls.setParent(self)
        controls.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.options)
        layout.addWidget(self.stack, 1)
        self._stale = True                              # the songs or the pictures changed while it was hidden

        self.options.changed.connect(self.refresh)
        self.options.sideChanged.connect(self.grid.set_side)
        self.views.beatClicked.connect(lambda tid, t, d: state.request_excerpts([(tid, t, t + d)]))
        self.views.beatDoubleClicked.connect(state.request_seek)
        state.embeddingChanged.connect(lambda _e: self._on_space())
        state.shownChanged.connect(lambda _ids: self.refresh())
        state.libraryChanged.connect(self._on_library)
        for signal in (state.focusChanged, state.currentTrackChanged):
            signal.connect(lambda _t: self._mark())
        state.positionChanged.connect(lambda _s: self._move_playhead())

    # --- what is shown ---

    def refresh(self) -> None:
        """The songs checked, in the pictures ticked; when the panel is next seen, if it is not now."""
        self._stale = not self.isVisible()
        if self._stale:
            return
        checked, names = self.state.shown, self.options.pictures.chosen()
        self.songs = list(checked[:MOST])
        self.options.tell_songs(len(self.songs), len(checked))
        self.message.setText(NO_SPACE if self.state.embedding is None else NOTHING_CHECKED)
        self.stack.setCurrentWidget(self.grid if self.songs else self.message)
        self.views.keep(self.songs, names)
        across = self.options.across()
        songs, pictures = [self._song_name(t) for t in self.songs], [PictureName(self.pictures[n].label, self.pictures[n].tip) for n in names]
        cells = {(i, j) if across else (j, i): self.views.views[tid, name]
                 for i, tid in enumerate(self.songs) for j, name in enumerate(names)}
        gone = [w for w in (*self.grid.over.widgets, *self.grid.beside.widgets) if w not in songs]
        self.grid.lay(songs if across else pictures, pictures if across else songs, cells)
        for w in gone:
            w.deleteLater()
        self.names = dict(zip(self.songs, songs))
        self._mark()

    def _song_name(self, tid: int) -> SongName:
        """The name it has already, or a new one."""
        if tid in self.names:
            return self.names[tid]
        name = SongName(self.state.project.tracks()[tid], self.state.color(tid))
        name.clicked.connect(self.state.set_focus)
        name.doubleClicked.connect(lambda t: self.state.request_seek(t, 0.0))
        return name

    def _on_space(self) -> None:
        self.views.fill_again()
        self.refresh()

    def _on_library(self) -> None:
        """Titles, artists or albums may be others."""
        self.names = {}
        self.refresh()

    # --- the song that plays ---

    def _mark(self) -> None:
        focused, playing = self.state.focused_song(), self.state.current_track
        for tid, name in self.names.items():
            name.set_marks(tid == focused, tid == playing)
        self._move_playhead()

    def _move_playhead(self) -> None:
        playing = self.state.current_track
        self.views.set_playhead(playing, self.state.position if playing >= 0 else None)

    # --- seen or not ---

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if self._stale:
            self.refresh()
        self.views.go()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.views.stop()
        super().hideEvent(event)
