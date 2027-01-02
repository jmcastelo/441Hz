"""The Library window (Music → Library…): every song in the music folders, and ticks that say which of them are in the library.

- A click on a box ticks a song, or everything in a group; in a selected row, all the selected rows. A folder's tick is also for the
  files that will come to it. With a search, or a part of the songs shown, a tick takes the songs that are listed and nothing else.
- Ticks wait: the line below says what they would do, and *Apply* does it (`collection.Draft`).
- Double-click a song, or Space: hear it, whether it is in the library or not. Enter: tick.
- Folders, files and playlists dropped on the window are listed, and ticked (`dropped`).
- What songs get when they join the library, besides their analysis, has ticks of its own (`new_songs`).
- The buttons over the songs (`work_bar`) are for the selected rows, or for all that is listed if there are none.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QModelIndex, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget

from ..collection import MARKED, SHOW, VIEWS, Collection, Draft, Row, rows, short_path
from ..dropped import Dropped, Finder, find_songs, sort_out
from ..library import ALL_MUSIC
from ..music_files import iter_audio_files
from .collection_view import CollectionModel, CollectionView
from .dialogs import FailedFilesDialog, ask
from .draft_line import DraftLine
from .drops import Drops, ask_where
from .jobs import JobRunner
from .music_folders import MusicFoldersDialog
from .new_songs import NewSongs
from .persist import remember
from .place_line import PlaceLine
from .player import Player
from .preview import Preview
from .state import AppState
from .work_bar import WorkBar

OPEN = 60               # a search opens all the groups if it finds at most this many songs
WAIT_MS = 200           # after the last letter typed, before looking


class LibraryBar(QWidget):
    """How the songs are listed, and which of them."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view, self.show_box = QComboBox(), QComboBox()
        for key, name in VIEWS.items():
            self.view.addItem(name, key)
        for key, name in SHOW.items():
            self.show_box.addItem(name, key)
        self.view.setToolTip("How the songs are grouped")
        self.show_box.setToolTip("Which songs are listed. New: those that came to your music folders in the last 30 days.\n"
                                 "Set aside: those that are not in the library and have been analysed, or more.")
        self.search = QLineEdit(placeholderText="Search title, artist, album, file…")
        self.search.setClearButtonEnabled(True)
        remember(self.view, "library/view")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        for text, widget, stretch in (("View by", self.view, 0), ("", self.search, 1), ("Show", self.show_box, 0)):
            if text:
                row.addWidget(QLabel(text))
            row.addWidget(widget, stretch)
        self._typed = QTimer(self, singleShot=True, interval=WAIT_MS)
        self._typed.timeout.connect(self.changed)
        self.search.textChanged.connect(lambda: self._typed.start())
        self.view.currentIndexChanged.connect(lambda: self.changed.emit())
        self.show_box.currentIndexChanged.connect(lambda: self.changed.emit())

    @property
    def text(self) -> str:
        return self.search.text().strip()

    def count(self, collection: Collection) -> None:
        """Say beside each list how many songs are in it. Those that the main window marks are offered if there are any."""
        now = self.show_box.currentData()
        self.show_box.blockSignals(True)
        self.show_box.clear()
        for key, name in SHOW.items():
            if (n := len(collection.shown(key))) or key not in MARKED:
                self.show_box.addItem(f"{name}  ({n:,})", key)
        self.show_box.setCurrentIndex(max(self.show_box.findData(now), 0))
        self.show_box.blockSignals(False)


class LibraryWindow(QWidget):
    applied = Signal(bool)          # the library is another one; whether songs of it wait for an analysis or a place in the spaces
    lookAsked = Signal()            # the music folders are others: they are to be looked at
    said = Signal(str)              # for the status bar

    def __init__(self, state: AppState, player: Player, jobs: JobRunner, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Library")
        self.state = state
        self.bar = LibraryBar()
        self.draft = Draft(Collection({}, {}))
        self.model = CollectionModel(self.draft, state.project.parts.instruments, self, state.project.parts.voices)
        self.view = CollectionView(self.model)
        self.work = WorkBar(jobs)
        self.new = NewSongs()
        self.line = DraftLine(state.project.data_dir)
        self.preview = Preview(state, player, self)
        self.title = PlaceLine()
        folders = QPushButton("Music folders…")
        folders.setToolTip("Add or remove the folders that hold your music")
        folders.clicked.connect(self.choose_folders)
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(folders)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.bar)
        layout.addWidget(self.work)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.new)
        layout.addWidget(self.line)

        self._due = True                # what is listed may not be what the catalogue says …
        self._changes: tuple | None = None          # … as it was when it was read (`Library.changes`)
        self._marks_due = False         # other songs are marked than when they were listed
        self._read_once_painted = False
        self._listed: tuple | None = None           # the view and what of it is shown
        self._songs: list[int] = []                 # those that are listed
        self.marks: dict[str, set[int]] = {}        # what "news" and "dropped" are (`collection.MARKED`)
        self._dropped: Dropped | None = None        # waits until the music folders have been looked at
        self._later = QTimer(self, singleShot=True, interval=0)         # (one job says several times that something changed)
        self._later.timeout.connect(self._if_due)
        for changed in (state.libraryChanged, state.chordsHeard, state.notesHeard):
            changed.connect(self._on_changed)
        for changed in (state.shownChanged, state.selectionChanged):
            changed.connect(self._on_marked)
        self._selected = QTimer(self, singleShot=True, interval=0)      # (a click takes one selection away and makes another)
        self._selected.timeout.connect(self._show_work)
        self.view.selectionModel().selectionChanged.connect(lambda *_: self._selected.start())
        self.bar.changed.connect(self._list)
        self.view.ticked.connect(self.tick)
        self.view.playRequested.connect(self._play)
        self.new.changed.connect(self.show_draft)
        self.line.applyAsked.connect(self.apply)
        self.line.undoAsked.connect(self._undo)
        Drops(self).dropped.connect(self.take)
        self.preview.changed.connect(lambda: self.model.set_playing(self.preview.song))
        if not self.restoreGeometry(QSettings().value("library/geometry") or b""):
            self.resize(1000, 680)

    # --- what is listed ---

    def _on_changed(self, *_) -> None:
        self._due = True
        self._later.start()

    def _on_marked(self, *_) -> None:
        self._marks_due = True
        self._later.start()

    def _if_due(self) -> None:
        if self.isVisible():
            self.catch_up()

    def catch_up(self) -> None:
        """List the collection as it is now, if it is not listed so. (A large one takes a second to read.)"""
        if self._due or self._changes != self.state.project.library.changes():
            self.read()
        elif self._marks_due:
            self._mark_songs(self.draft.collection)
            self.bar.count(self.draft.collection)
            if self._listed is None or self._listed[1] in MARKED:
                self._list()

    def _mark_songs(self, collection: Collection) -> None:
        self._marks_due = False
        collection.marked = {**self.marks, "checked": set(self.state.shown),
                             "selection": self.state.project.members(self.state.sel) if self.state.sel != ALL_MUSIC else set()}

    def read(self) -> None:
        """List the collection as it is now. The ticks that wait go on waiting."""
        self._due, self._changes = False, self.state.project.library.changes()
        collection = self.state.project.collection()
        self._mark_songs(collection)
        self.draft.start(collection)
        self.bar.count(collection)
        self.new.read(self.state.project)
        where = [short_path(s) for s in collection.sources]
        self.title.say(f"{len(collection.songs):,} songs, {len(self.draft.now):,} in the library",
                       "" if not where else f"in {where[0]}" if len(where) == 1 else f"in {len(where)} music folders")
        self.title.setToolTip("\n".join(where))
        self._list()

    @property
    def narrowed(self) -> bool:
        """Whether only a part of the songs is listed."""
        return bool(self.bar.text) or self.bar.show_box.currentData() != "all"

    def _list(self) -> None:
        by, show, text = self.bar.view.currentData(), self.bar.show_box.currentData(), self.bar.text
        collection = self.draft.collection
        songs = collection.found(text, collection.shown(show))
        opened, picked, at = self.view.open_keys(), self.view.selected_keys(), self.view.verticalScrollBar().value()
        same = self._listed == (by, show, text)
        self._listed = (by, show, text)
        self._songs = [s for s in collection.songs if s in songs]
        self.model.set_rows(rows(by, collection, self._songs, empty=not self.narrowed), by == "folder")
        self.view.nothing = ("None of these songs is as you ask for." if collection.songs else
                             "No songs yet. Add the folder that holds your music with the button above: Music folders…")
        self.view.open_these(opened)
        if len(self.model.rows) == 1:
            self.view.setExpanded(self.model.index(0, 0), True)
        if (text or show in ("news", "dropped")) and len(songs) <= OPEN:
            self.view.expandAll()
        self.view.select_these(picked)
        self.view.verticalScrollBar().setValue(at if same else 0)
        self.show_draft()
        self._show_work()

    def show_draft(self) -> None:
        """What the ticks would do."""
        self.line.make_room(3 if self.new.kinds else 2)
        self.line.show_draft(self.draft, self.new.cost(self.draft.collection, self.draft.added, self.state.project.model_dir))

    def _show_work(self) -> None:
        """What can be done with the selected songs, or with all that are listed."""
        picked = {s for row in self.view.selected_rows() for s in row.songs}
        self.work.show_songs(self.draft.collection, [s for s in self._songs if s in picked] if picked else self._songs, bool(picked))

    def show_songs(self, show: str) -> None:
        """List one of `SHOW`."""
        self.bar.search.clear()
        self.bar.show_box.setCurrentIndex(self.bar.show_box.findData(show))

    def go_to(self, songs: Sequence[int]) -> None:
        """Select these, with everything listed."""
        self.catch_up()
        if self.narrowed:
            self.show_songs("all")
            self._list()                    # (a search is not taken back at once)
        self.view.go_to(set(songs))

    def show_news(self, songs: Sequence[int]) -> None:
        """List what a look at the music folders found."""
        self._mark("news", set(songs))

    def _mark(self, which: str, songs: set[int]) -> None:
        """These songs are one of the lists to show, and it is shown."""
        self.marks[which] = songs
        self._marks_due = True
        self.catch_up()
        self.show_songs(which if songs else "all")

    # --- what is dropped ---

    def take(self, paths: Sequence[str]) -> None:
        """Folders, files or playlists: their songs are listed, and ticked. What is in no music folder has to be added first."""
        project = self.state.project
        drop, sources = sort_out(paths), project.sources()
        add = ask_where(drop, sources, self)
        if add is None:
            return
        for path in add:
            project.add_source(path, chosen=False)
        finder = Finder(project.collection())
        self._dropped = drop
        if add or any(finder.at(str(p)) is None for p in iter_audio_files(drop.paths)):
            if self.work.jobs.busy:
                self.said.emit("What you dropped is listed as soon as the work in the background has ended")
            self.lookAsked.emit()           # (`looked` follows)
        else:
            self.looked()

    def looked(self) -> None:
        """The music folders have been looked at: what was dropped is in the collection now."""
        drop, self._dropped = self._dropped, None
        if drop is None:
            return
        self.catch_up()
        collection = self.draft.collection
        songs, missing = find_songs(drop, collection)
        for folder in drop.folders:
            self.draft.choose_folder(folder, True)
        if songs - self.draft.wanted:
            self.draft.choose(songs, True)
        self._mark("dropped", songs.union(*(collection.songs_in(folder) for folder in drop.folders)))
        if missing or drop.unusable:
            ask(FailedFilesDialog([*drop.unusable, *missing], self, "found"))

    # --- ticks ---

    def tick(self, ticked: list[Row], on: bool) -> None:
        songs = set()
        for row in ticked:
            if row.folder and not self.narrowed:
                self.draft.choose_folder(row.folder, on)
            else:
                songs.update(row.songs)
        if songs:
            self.draft.choose(songs, on)
        self._draft_changed()

    def _undo(self) -> None:
        self.draft.undo()
        self._draft_changed()

    def _draft_changed(self) -> None:
        self.model.refresh()
        self.show_draft()

    def apply(self) -> None:
        added, project = self.draft.added, self.state.project
        self.draft.apply(project)
        self.applied.emit(project.wait_for_update(added))
        self.read()

    # --- the rest ---

    def _play(self, index: QModelIndex) -> None:
        row = self.model.row(index)
        if row.song is not None:
            self.preview.toggle(self.draft.collection.songs[row.song])

    def choose_folders(self) -> None:
        dialog = MusicFoldersDialog(self.state.project, self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()
        self.new.read(self.state.project)
        if dialog.changed:
            self.state.project.refresh()
            self.lookAsked.emit()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if self._listed is None:                # for the first time: the window is there before the songs are
            self.view.nothing = "Reading your collection…"
            self._read_once_painted = True
        else:
            self.catch_up()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if self._read_once_painted:
            self._read_once_painted = False
            self._later.start()

    def closeEvent(self, event) -> None:  # noqa: N802
        """Ticks that still wait are not lost without a word."""
        if self.draft.waiting:
            answer = QMessageBox.question(self, "Library", f"Apply your ticks?<br><br>{self.line.text.text()}",
                                          QMessageBox.StandardButton.Apply | QMessageBox.StandardButton.Discard
                                          | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Apply)
            if answer == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if answer == QMessageBox.StandardButton.Apply:
                self.apply()
            else:
                self._undo()
        self.preview.pause()
        if self.marks:
            self.marks.clear()
            self._marks_due = True
        QSettings().setValue("library/geometry", self.saveGeometry())
        super().closeEvent(event)

    def shutdown(self) -> None:
        self.preview.shutdown()


__all__ = ["LibraryWindow"]
