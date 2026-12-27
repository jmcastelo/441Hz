"""The songs of the current selection, as a list or grouped in a tree (by artist, artist and album,
album, genre, decade or sound state): checkboxes choose which songs are drawn and compared, a click
on a name focuses one song (the Song and Timelines panels show it, Play plays it).

- Click a name: focus that song. Double-click a name: play it. Double-click a group: open or close it.
- Click a checkbox: show or hide that song, or every song of a group. Double-click a checkbox: only
  that song (or group) checked, or, if it already was the only one, every song the search leaves
  visible.
- Keys: Up/Down move the focus, Left/Right close and open groups, Enter checks or unchecks the
  focused song or group (Space is play/pause).
- Right-click: put songs on the Audition decks; check a group's songs.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np
from PySide6.QtCore import QModelIndex, QSettings, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QIcon, QPalette, QPixmap, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QMessageBox,
                               QPushButton, QStyle, QStyleOptionViewItem, QTreeView, QVBoxLayout, QWidget)

from ..analysis.songmap import MISSING, split_genres
from ..audition import MAX_DECKS, DeckSpec, typical_moment
from .state import AppState

TRACK_ID = Qt.ItemDataRole.UserRole + 1      # a song's id; -1 on a group
GROUP_KEY = Qt.ItemDataRole.UserRole + 2     # a group's path ("Pixies/Doolittle"), to keep it open across rebuilds
COUNT = Qt.ItemDataRole.UserRole + 3         # a group's number of songs

GROUPINGS = {"list": "Nothing", "artist": "Artist", "artist_album": "Artist › Album", "album": "Album",
             "genre": "Genre", "decade": "Decade", "state": "Sound state"}


def _details(label: str, track) -> str:
    """A song's tooltip, which the search also filters on: artist – title, album (year), file path,
    which of these were guessed from the path, and whether the file is there."""
    if track is None:
        return label
    album = (track.album or "") + (f" ({track.year})" if track.year else "")
    guessed = track.guessed_fields
    note = ("From the file's folders and name (no tag): " + ", ".join(
        {"tracknumber": "track number"}.get(f, f) for f in guessed)) if guessed else ""
    lost = "" if track.found else ("Not found: its file is not there. What was worked out about it is kept, and it is as "
                                   "before once the file is back.")
    return "\n".join(x for x in (label, album.strip(), track.path, note, lost) if x)


MANY = 300    # checking more songs than this at once asks first (the 3D view slows down)


class SongTreeView(QTreeView):
    """A tree whose checkboxes are handled apart from the rows: clicking a checkbox does not move the
    focus, and double-clicking one is reported instead of toggling it twice."""

    checkToggled = Signal(QModelIndex)
    checkDoubleClicked = Signal(QModelIndex)
    playRequested = Signal(QModelIndex)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._press: QModelIndex | None = None
        self._after_double = False

    def on_checkbox(self, pos) -> QModelIndex | None:
        index = self.indexAt(pos)
        if not index.isValid():
            return None
        option = QStyleOptionViewItem()
        self.initViewItemOption(option)
        option.rect = self.visualRect(index)
        option.features |= QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        rect = self.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, self)
        return index if rect.adjusted(-2, -2, 2, 2).contains(pos) else None

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        index = self.on_checkbox(event.position().toPoint())
        if index is not None and event.button() == Qt.MouseButton.LeftButton:
            self._press = index
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._after_double:                      # the release that ends a double-click
            self._after_double = False
            self._press = None
            event.accept()
            return
        if self._press is not None:
            index = self.on_checkbox(event.position().toPoint())
            if index is not None and index == self._press:
                self.checkToggled.emit(index)
            self._press = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        index = self.on_checkbox(event.position().toPoint())
        if index is not None:
            self._after_double = True
            self.checkDoubleClicked.emit(index)
            event.accept()
            return
        index = self.indexAt(event.position().toPoint())
        if index.isValid() and int(index.data(TRACK_ID)) >= 0:     # a song (a group opens or closes)
            self.playRequested.emit(index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentIndex().isValid():
            self.checkToggled.emit(self.currentIndex())
            event.accept()
            return
        super().keyPressEvent(event)


def _sort_name(name: str) -> str:
    """Names sorted the way people look them up: case-insensitive, without a leading "The "."""
    return re.sub(r"^the\s+", "", name.casefold())


def song_tree(by: str, tracks: dict, track_ids: Sequence[int],
              state_of: Callable[[int], tuple[int, str] | None] | None = None) -> list:
    """The songs grouped for browsing: [(group name, children), ...], where children are song ids
    or, for "artist_album", (album, song ids) groups in turn. Groups are in alphabetical order (decades
    and states in theirs), songs without the tag last; songs in an artist's albums by album year and
    track number. A song can be in several genres. `state_of(tid)`: (state, name) of the song's most
    common state, for "state". "list": [(None, song ids)]."""
    def track(tid):
        return tracks.get(int(tid))

    def label(tid):
        t = track(tid)
        return t.label.casefold() if t is not None else str(tid)

    def in_album(tid):
        t = track(tid)
        return (t.tracknumber or 0, (t.title or "").casefold()) if t is not None else (0, str(tid))

    ids = [int(t) for t in track_ids]
    if by == "list":
        return [(None, sorted(ids, key=label))]
    if by == "artist_album":
        out = []
        for artist, songs in song_tree("artist", tracks, ids):
            albums: dict[str, list[int]] = {}
            for tid in songs:
                t = track(tid)
                albums.setdefault(t.album if t is not None and t.album else MISSING["album"], []).append(tid)

            def year(item):
                name, songs = item
                years = [track(t).year for t in songs if track(t) is not None and track(t).year]
                return (name == MISSING["album"], min(years) if years else 9999, _sort_name(name))
            out.append((artist, [(name, sorted(songs, key=in_album)) for name, songs in sorted(albums.items(), key=year)]))
        return out
    groups: dict[str, list[int]] = {}
    spelling: dict[str, str] = {}
    order: dict[str, object] = {}
    missing: list[int] = []
    for tid in ids:
        t = track(tid)
        if by == "artist":
            keys = [t.artist] if t is not None and t.artist else []
        elif by == "album":
            keys = [t.album] if t is not None and t.album else []
        elif by == "genre":
            keys = split_genres(t.genre if t is not None else None)
        elif by == "decade":
            keys = [f"{t.year // 10 * 10}s"] if t is not None and t.year else []
        elif by == "state":
            found = state_of(tid) if state_of is not None else None
            keys = [found[1]] if found is not None else []
            if found is not None:
                order[found[1]] = found[0]
        else:
            raise ValueError(f"unknown grouping {by!r}")
        if not keys:
            missing.append(tid)
        for k in dict.fromkeys(keys):
            k = spelling.setdefault(k.casefold(), k)
            groups.setdefault(k, []).append(tid)
    key = (lambda name: order[name]) if by == "state" else (lambda name: name) if by == "decade" else _sort_name
    songs_key = in_album if by == "album" else label
    out = [(name, sorted(songs, key=songs_key)) for name, songs in sorted(groups.items(), key=lambda kv: key(kv[0]))]
    if missing:
        out.append((MISSING.get(by, "No sound state"), sorted(missing, key=label)))
    return out


def main_states(emb) -> dict[int, int]:
    """Each song's most common sound state (by time, silence left out), or none if all silent."""
    out = {}
    if emb is None or emb.states is None:
        return out
    for i, tid in enumerate(emb.track_ids):
        a, b = int(emb.offsets[i]), int(emb.offsets[i + 1])
        s = emb.states[a:b]
        ok = s >= 0
        if ok.any():
            out[int(tid)] = int(np.argmax(np.bincount(s[ok], weights=emb.durations[a:b][ok])))
    return out


class LibraryPanel(QWidget):
    forgetRequested = Signal(list)          # songs that are not found, to be taken out of the library

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._items: dict[int, list[QStandardItem]] = {}    # a song can be in several groups (genres)
        self._groups: list[QStandardItem] = []               # every group, parents before children
        self._updating = False
        self._open_before_search: set[str] | None = None

        self.search = QLineEdit(placeholderText="Search title, artist, album…")
        self.search.setClearButtonEnabled(True)
        self.group_box = QComboBox()
        for key, name in GROUPINGS.items():
            self.group_box.addItem(name, key)
        self.group_box.setToolTip("Group the songs in a tree, to browse them; the search opens the "
                                  "groups with matches")
        saved = QSettings().value("songs/group", "artist")
        self.group_box.setCurrentIndex(max(0, self.group_box.findData(saved)))
        self.group_box.setMinimumWidth(self.group_box.sizeHint().width())   # the search gives way first

        self.model = QStandardItemModel(self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.proxy.setFilterRole(Qt.ItemDataRole.ToolTipRole)  # the tooltip: see _details
        self.proxy.setRecursiveFilteringEnabled(True)          # a group shows when one of its songs matches
        self.proxy.setAutoAcceptChildRows(True)                # … and all its songs when it matches itself

        self.view = SongTreeView()
        self.view.setModel(self.proxy)
        self.view.setHeaderHidden(True)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.view.setUniformRowHeights(True)
        self.view.setExpandsOnDoubleClick(True)

        self.count = QLabel()
        every = QPushButton("All")
        every.setToolTip("Check every song the search leaves visible")
        every.clicked.connect(lambda: self._check_visible())
        none = QPushButton("None")
        none.setToolTip("Uncheck every song")
        none.clicked.connect(lambda: self.state.set_shown([]))

        top = QHBoxLayout()
        top.addWidget(self.search, 1)
        top.addWidget(QLabel("Group:"))
        top.addWidget(self.group_box)
        bottom = QHBoxLayout()
        bottom.addWidget(self.count, 1)
        bottom.addWidget(every)
        bottom.addWidget(none)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(top)
        layout.addWidget(self.view, 1)
        layout.addLayout(bottom)
        hint = QLabel("Check to draw and compare · click a name to focus · double-click to play")
        hint.setStyleSheet("color: gray;")
        hint.setWordWrap(True)
        hint.setToolTip("A group's checkbox checks or unchecks all its songs. Double-click a checkbox: "
                        "only that song or group, or (if nothing else was checked) all songs the search "
                        "leaves visible.\nEnter checks or unchecks the focused song or group; Space plays "
                        "or pauses.")
        layout.addWidget(hint)

        self.search.textChanged.connect(self._on_search)
        self.group_box.currentIndexChanged.connect(self._on_grouping)
        self.view.selectionModel().currentChanged.connect(self._on_current)
        self.view.checkToggled.connect(self._toggle)
        self.view.checkDoubleClicked.connect(self._solo_or_all)
        self.view.playRequested.connect(self._play)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._menu)
        state.embeddingChanged.connect(self._populate)
        state.shownChanged.connect(self._sync_checks)
        state.focusChanged.connect(self._sync_focus)
        state.currentTrackChanged.connect(self._mark_playing)

    # --- contents ---------------------------------------------------------------------

    @property
    def grouping(self) -> str:
        return self.group_box.currentData()

    def _on_grouping(self) -> None:
        QSettings().setValue("songs/group", self.grouping)
        if self.state.embedding is not None:
            self._populate(self.state.embedding)

    def _state_of(self, emb):
        info = self.state.state_info(emb)
        if info is None:
            return None
        main = main_states(emb)
        return lambda tid: (main[tid], info.name(main[tid])) if tid in main else None

    def _populate(self, emb) -> None:
        opened = self._open_groups()
        self._updating = True
        self.model.clear()
        self._items.clear()
        self._groups.clear()
        tracks = self.state.project.tracks()
        by = self.grouping
        tree = song_tree(by, tracks, [int(t) for t in emb.track_ids],
                         self._state_of(emb) if by == "state" else None)
        short = by in ("artist", "artist_album")             # the artist is the group: titles only

        def song(tid: int) -> QStandardItem:
            t = tracks.get(tid)
            label = t.label if t is not None else f"#{tid}"
            text = (t.title or label) if short and t is not None and t.artist else label
            if by in ("artist_album", "album") and t is not None and t.tracknumber:
                text = f"{t.tracknumber:02d}  {text}"
            item = QStandardItem(text)
            item.setData(tid, TRACK_ID)
            item.setCheckable(True)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setToolTip(_details(label, t))
            if t is not None and not t.found:           # dimmed
                item.setForeground(self.palette().brush(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text))
            self._items.setdefault(tid, []).append(item)
            return item

        def group(name: str, children: list, parent_key: str = "") -> QStandardItem:
            key = f"{parent_key}/{name}"
            item = QStandardItem(name)
            item.setData(-1, TRACK_ID)
            item.setData(key, GROUP_KEY)
            item.setCheckable(True)
            item.setToolTip(name)
            self._groups.append(item)
            n = 0
            for child in children:
                if isinstance(child, tuple):
                    sub = group(*child, parent_key=key)
                    item.appendRow(sub)
                    n += sub.data(COUNT)
                else:
                    item.appendRow(song(child))
                    n += 1
            item.setData(n, COUNT)
            item.setText(f"{name}  ({n})")
            return item

        for name, children in tree:
            if name is None:
                for tid in children:
                    self.model.appendRow(song(tid))
            else:
                self.model.appendRow(group(name, children))
        self.view.setRootIsDecorated(by != "list")
        self._updating = False
        self._restore_open(opened)
        self._sync_checks(self.state.shown)
        self._sync_focus(self.state.focus)
        self._mark_playing(self.state.current_track)

    def _tid(self, index: QModelIndex) -> int:
        return int(self.proxy.data(index, TRACK_ID))

    def _songs_under(self, index: QModelIndex) -> list[int]:
        """The song ids the search leaves at or under a proxy index (an invalid one: the root), in
        order, once each."""
        out = []
        stack = [index]
        while stack:
            i = stack.pop()
            if i.isValid() and self._tid(i) >= 0:
                out.append(self._tid(i))
                continue
            stack.extend(self.proxy.index(r, 0, i) for r in reversed(range(self.proxy.rowCount(i))))
        return list(dict.fromkeys(out))

    def _visible(self) -> list[int]:
        return self._songs_under(QModelIndex())

    def _update_count(self) -> None:
        visible, total = len(self._visible()), len(self._items)
        checked = len(self.state.shown)
        text = f"{visible} of {total} songs" if visible != total else f"{total} songs"
        self.count.setText(f"{checked} checked · {text}" if checked else text)

    # --- groups open and closed -----------------------------------------------------

    def _open_groups(self) -> set[str]:
        out = set()
        for item in self._groups:
            index = self.proxy.mapFromSource(item.index())
            if index.isValid() and self.view.isExpanded(index):
                out.add(item.data(GROUP_KEY))
        return out

    def _restore_open(self, keys: set[str]) -> None:
        for item in self._groups:
            if item.data(GROUP_KEY) in keys:
                index = self.proxy.mapFromSource(item.index())
                if index.isValid():
                    self.view.expand(index)

    def _on_search(self, text: str) -> None:
        """Filter; while searching, every group with a match is open (closed again as they were)."""
        if text and self._open_before_search is None:
            self._open_before_search = self._open_groups()
        self.proxy.setFilterFixedString(text)
        if text:
            self.view.expandAll()
        elif self._open_before_search is not None:
            self.view.collapseAll()
            self._restore_open(self._open_before_search)
            self._open_before_search = None
            self._sync_focus(self.state.focus)
        self._update_count()

    # --- checking ---------------------------------------------------------------------

    def _toggle(self, index: QModelIndex) -> None:
        tid = self._tid(index)
        shown = list(self.state.shown)
        if tid >= 0:
            self.state.set_shown([t for t in shown if t != tid] if tid in shown else shown + [tid])
            return
        songs = self._songs_under(index)
        if set(songs) <= set(shown):
            gone = set(songs)
            self.state.set_shown([t for t in shown if t not in gone])
        elif self._confirm(len(set(songs) | set(shown))):
            self.state.set_shown(shown + [t for t in songs if t not in shown])

    def _solo_or_all(self, index: QModelIndex) -> None:
        """Only this song or group; or, if nothing else was checked, every visible song."""
        tid = self._tid(index)
        songs = [tid] if tid >= 0 else self._songs_under(index)
        if [t for t in self.state.shown if t not in songs]:
            if self._confirm(len(songs)):
                self.state.set_shown(songs)
            return
        self._check_visible(first=songs[0] if songs else -1)

    def _confirm(self, n: int) -> bool:
        """Asks before checking more than MANY songs."""
        return n <= MANY or QMessageBox.question(
            self, "Check songs", f"Check {n} songs? Drawing that many trajectories slows the 3D view "
            "down.\n(Type in the search box to narrow the list first.)") == QMessageBox.StandardButton.Yes

    def _check_visible(self, first: int = -1) -> None:
        """Check every song the search leaves visible (`first` leads the list: it gets the first colour).
        Asks first above MANY songs."""
        visible = self._visible()
        if not self._confirm(len(visible)):
            return
        self.state.set_shown(([first] if first >= 0 else []) + [t for t in visible if t != first])

    def _play(self, index: QModelIndex) -> None:
        tid = self._tid(index)
        if tid < 0:
            return
        self.state.set_focus(tid)
        self.state.request_seek(tid, 0.0)

    def _menu(self, pos) -> None:
        index = self.view.indexAt(pos)
        menu = QMenu(self)
        if index.isValid() and self._tid(index) >= 0:
            tid = self._tid(index)
            track = self.state.project.tracks().get(tid)
            if track is None or track.found:
                playing = tid == self.state.current_track
                menu.addAction("Send to a deck" + (" (where it plays)" if playing else ""),
                               lambda: self.state.send_to_decks([DeckSpec(tid, self._cue(tid))]))
            else:
                menu.addAction("Forget this song…", lambda: self.forgetRequested.emit([tid]))
        elif index.isValid():
            songs = self._songs_under(index)
            menu.addAction(f"Check only these songs ({len(songs)})",
                           lambda: self._confirm(len(songs)) and self.state.set_shown(songs))
            menu.addAction("Add these songs to the checked ones",
                           lambda: self._confirm(len(set(songs) | set(self.state.shown))) and self.state.set_shown(
                               list(self.state.shown) + [t for t in songs if t not in self.state.shown]))
            first = songs[:MAX_DECKS]
            act = menu.addAction(f"Send these songs to the decks ({len(first)})",
                                 lambda: self.state.send_to_decks([DeckSpec(t, self._cue(t)) for t in first],
                                                                  replace=True))
            act.setToolTip(f"Replaces the decks; at most {MAX_DECKS} songs")
            menu.addSeparator()
        checked = [t for t in self.state.shown if t in self._items][:MAX_DECKS]
        act = menu.addAction(f"Send the checked songs to the decks ({len(checked)})",
                             lambda: self.state.send_to_decks([DeckSpec(t, self._cue(t)) for t in checked],
                                                              replace=True))
        act.setEnabled(bool(checked))
        act.setToolTip(f"Replaces the decks; at most {MAX_DECKS} songs")
        if self.grouping != "list":
            menu.addSeparator()
            menu.addAction("Open all groups", self.view.expandAll)
            menu.addAction("Close all groups", self.view.collapseAll)
        if lost := self.state.project.lost():
            menu.addSeparator()
            menu.addAction(f"Forget every song that is not found ({len(lost)})…", lambda: self.forgetRequested.emit(lost))
        menu.setToolTipsVisible(True)
        menu.exec(self.view.viewport().mapToGlobal(pos))

    def _cue(self, tid: int) -> float:
        """Where a song sent to a deck starts: where it plays, else its most typical moment."""
        if tid == self.state.current_track:
            return self.state.position
        emb = self.state.embedding
        return typical_moment(emb, tid) if emb is not None and tid in emb else 0.0

    def _sync_checks(self, ids: list[int]) -> None:
        """Checkboxes and colour marks follow AppState.shown (changed here or by another panel); a
        group is checked when all its songs are, partly when some are."""
        checked = set(ids)
        self._updating = True
        for tid, items in self._items.items():
            on = tid in checked
            state = Qt.CheckState.Checked if on else Qt.CheckState.Unchecked
            for item in items:
                if item.checkState() != state:
                    item.setCheckState(state)
                if on:
                    pix = QPixmap(12, 12)
                    pix.fill(self.state.color(tid))
                    item.setIcon(QIcon(pix))
                elif not item.icon().isNull():
                    item.setIcon(QIcon())
        for item in reversed(self._groups):                   # children before parents
            states = {item.child(r).checkState() for r in range(item.rowCount())}
            state = (Qt.CheckState.Checked if states == {Qt.CheckState.Checked} else
                     Qt.CheckState.Unchecked if states <= {Qt.CheckState.Unchecked} else
                     Qt.CheckState.PartiallyChecked)
            if item.checkState() != state:
                item.setCheckState(state)
        self._updating = False
        self._update_count()

    # --- focus ------------------------------------------------------------------------

    def _on_current(self, current: QModelIndex, _previous) -> None:
        if not self._updating and current.isValid() and self._tid(current) >= 0:
            self.state.set_focus(self._tid(current))

    def _sync_focus(self, tid: int) -> None:
        """The focused song is the current row (its group opened), unless a copy of it already is."""
        items = self._items.get(tid)
        if not items:
            return
        current = self.view.currentIndex()
        if current.isValid() and self._tid(current) == tid:
            return
        for item in items:
            index = self.proxy.mapFromSource(item.index())
            if index.isValid():
                self._updating = True
                parent = index.parent()
                while parent.isValid():
                    self.view.expand(parent)
                    parent = parent.parent()
                self.view.setCurrentIndex(index)
                self.view.scrollTo(index)
                self._updating = False
                return

    def _mark_playing(self, tid: int) -> None:
        """The playing song in bold, and the groups it is in."""
        playing = set()
        for item in self._items.get(tid, []):
            parent = item.parent()
            while parent is not None:
                playing.add(id(parent))
                parent = parent.parent()
        for t, items in self._items.items():
            for item in items:
                self._bold(item, t == tid)
        for item in self._groups:
            self._bold(item, id(item) in playing)

    @staticmethod
    def _bold(item: QStandardItem, on: bool) -> None:
        font = item.font()
        if font.bold() != on:
            font.setBold(on)
            item.setFont(font)
