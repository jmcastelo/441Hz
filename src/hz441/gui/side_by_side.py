"""The Side by side panel: the checked songs in several pictures at once, to compare them (M50).

A column for each song and a row for each picture, or the other way round. The songs are those checked in Songs, in that order, at
most `MOST`. The pictures are those of the Portraits panel (`pictures`), those of a song against itself (`matrix_pictures`), the
river, question and answer, and the painted score (`river_view`, `talk_view`, `score_view`), with options of their own: they start as
comparing needs them, the tapestry's colours on the scale of the space, and what comes back of the tune.

The options of a picture open from its name (`PictureForm`). Under the name stands what its colours mean in the songs shown, and the
form says what may be compared from song to song. *Save image…* saves the whole grid with its names (`side_image`).

A click plays that moment and a double-click plays on from there, as in every picture, and the song that plays shows where it is in
all of its pictures. A click on a song's name focuses it, a double-click plays it.

The panel puts together what is made apart: its controls (`side_options`), the grid (`picture_grid`), the names (`side_names`) and
the views (`SideViews`), which are filled one at a time while the panel is seen, those in sight first, so that the window goes on
answering. While it is hidden nothing is worked out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QLabel, QMessageBox, QStackedWidget, QVBoxLayout, QWidget

from . import image_file, side_image
from .matrix_pictures import RecurrenceMatrix, ReturnsMatrix, SimilarityMatrix
from .picture_data import NO_SPACE, PictureData
from .picture_grid import PictureGrid
from .picture_options import EveryOption
from .pictures import Picture, pictures_of
from .portrait_view import DIM, PortraitView
from .river_view import RiverPicture
from .score_view import ScorePicture
from .side_names import PictureName, SongName
from .side_options import PictureForm, SideOptions
from .state import AppState
from .talk_view import TalkPicture

MOST = 24               # songs side by side
NOTHING_CHECKED = "No song is checked: tick some in Songs to see them side by side"


def every_picture(data: PictureData, options: EveryOption) -> dict[str, Picture]:
    """Those that can stand side by side, in this order."""
    return {**pictures_of(data, options), "similarity": SimilarityMatrix(data), "recurrence": RecurrenceMatrix(data, options.recurrence),
            "returns": ReturnsMatrix(data, options.returns), "river": RiverPicture(data, options.river),
            "talk": TalkPicture(data), "score": ScorePicture(data, options.score, options.reading)}


class SideViews(QObject):
    """A view for each song in each picture. `keep` makes those that are missing and drops those that are not wanted; each is
    filled when its turn comes, once `go` is told and until `stop` is; and so again when the options of its picture change."""

    filled = Signal(str)                    # a view of this picture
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
        for name, picture in pictures.items():
            picture.later = partial(self._again, name)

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

    def _again(self, name: str, _view: PortraitView, tid: int) -> None:
        if (tid, name) not in self._waiting:
            self._waiting.append((tid, name))
            self._start()

    def fill_now(self) -> None:
        """Do not wait for those that are left."""
        while self._waiting:
            self._fill()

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
        self.filled.emit(name)


class SideBySidePanel(QWidget):
    def __init__(self, state: AppState, data: PictureData | None = None, parent=None):
        """`data`: what the pictures draw, if another panel has it already."""
        super().__init__(parent)
        self.state = state
        self.songs: list[int] = []
        self.how = EveryOption("side", scale="space")
        self.pictures = every_picture(data or PictureData(state), self.how)
        self.options = SideOptions({key: (p.label, p.tip) for key, p in self.pictures.items()})
        self.views = SideViews(self.pictures, self)
        self.grid = PictureGrid()
        self.grid.set_side(self.options.side())
        self.names: dict[int, SongName] = {}
        self.heads = {key: PictureName(p.label, p.tip, self) for key, p in self.pictures.items()}
        self.form = PictureForm(self.how.groups, state.chords, self)
        self.message = QLabel(alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        self.message.setStyleSheet(f"color: {DIM.name()};")
        self.stack = QStackedWidget()
        self.stack.addWidget(self.message)
        self.stack.addWidget(self.grid)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.options)
        layout.addWidget(self.stack, 1)
        self._stale = True                              # the songs or the pictures changed while it was hidden

        self.options.changed.connect(self.refresh)
        self.options.sideChanged.connect(self.grid.set_side)
        self.options.legendChanged.connect(self._set_legend)
        self.options.save.clicked.connect(self._save)
        for name, head in self.heads.items():
            head.hide()                                 # (until its picture is chosen)
            head.set_legend(self.options.legend.isChecked())
            head.button.clicked.connect(lambda _on=False, name=name: self._open(name))
        self.views.filled.connect(self._tell_key)
        self.views.beatClicked.connect(lambda tid, t, d: state.request_excerpts([(tid, t, t + d)]))
        self.views.beatDoubleClicked.connect(state.request_seek)
        state.embeddingChanged.connect(lambda _e: self._on_space())
        state.shownChanged.connect(lambda _ids: self.refresh())
        state.libraryChanged.connect(self._on_library)
        for signal in (state.focusChanged, state.currentTrackChanged):
            signal.connect(lambda _t: self._mark())
        state.positionChanged.connect(lambda _s: self._move_playhead())
        for signal in (state.partsChanged, state.partNotesRead, state.notesHeard):
            signal.connect(self._tell_keys)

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
        songs, pictures = [self._song_name(t) for t in self.songs], [self.heads[name] for name in names]
        cells = {(i, j) if across else (j, i): self.views.views[tid, name]
                 for i, tid in enumerate(self.songs) for j, name in enumerate(names)}
        gone = [w for w in (*self.grid.over.widgets, *self.grid.beside.widgets) if isinstance(w, SongName) and w not in songs]
        self.grid.lay(songs if across else pictures, pictures if across else songs, cells)
        for w in gone:
            w.deleteLater()
        self.names = dict(zip(self.songs, songs))
        self._tell_keys()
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

    # --- the pictures' names: keys and options ---

    def _tell_key(self, name: str) -> None:
        """What the colours of a picture stand for may be another thing: other songs, other options."""
        key = self.pictures[name].key()
        self.heads[name].set_key(key)
        if self.form.picture == name:
            self.form.tell(key)

    def _tell_keys(self) -> None:
        for name in self.options.pictures.chosen():
            self._tell_key(name)

    def _set_legend(self, on: bool) -> None:
        for head in self.heads.values():
            head.set_legend(on)
        self.grid.arrange()

    def _open(self, name: str) -> None:
        """The options of a picture. *Try* offers the row lengths of the focused song, or of the first if that is not here."""
        if name == "tapestry":
            focused = self.state.focused_song()
            self.pictures[name].offer(focused if focused in self.songs else self.songs[0])
        self.form.open(name, self.pictures[name].key(), self.heads[name].button)

    # --- the image ---

    def _save(self) -> None:
        if not self.songs:
            return
        path = image_file.ask(self, "the pictures side by side", "side by side")
        if path is None:
            return
        self.views.fill_now()
        width, height = side_image.size(self.grid)
        try:
            image_file.write(path, width, height, lambda p: side_image.paint_grid(p, self.grid), image_file.fineness(width, height),
                             "Side by side")
        except OSError as exc:
            QMessageBox.warning(self, "Save image", str(exc))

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
