"""The Library window: its tree with boxes to tick, the line that says what they would do, songs that are heard before they are
added, and the first start. What ticks mean, without a window: `test_draft.py`."""

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import shiboken6

from helpers import pick, said, wait
from hz441.collection import CHORDS, Collection, Draft
from hz441.library import Library, Track
from hz441.project import Project
from music_folder import tag, write


@pytest.fixture
def app():
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    yield app
    QSettings().clear()


@pytest.fixture
def answers(monkeypatch):
    """What is asked, and the answer it gets: `answers.give` (by default the button for No)."""
    from PySide6.QtWidgets import QMessageBox

    said = SimpleNamespace(asked=[], told=[], give=QMessageBox.StandardButton.No)
    monkeypatch.setattr(QMessageBox, "question", lambda _p, _t, text, *_: (said.asked.append(text), said.give)[1])
    monkeypatch.setattr(QMessageBox, "information", lambda _p, _t, text, *_: said.told.append(text))
    return said


SONGS = {"Pixies/Doolittle/1 Debaser": ("Pixies", 1989, 172), "Pixies/Doolittle/2 Tame": ("Pixies", 1989, 115),
         "Pixies/Bossa/Rock": ("Pixies", 1990, 180), "Tatum/Solo": ("Art Tatum", 1940, 3600), "odd": (None, None, 60)}


@pytest.fixture
def listed(app, tmp_path):
    """A project whose catalogue lists some songs, in the folder `m`, without files. *Doolittle* is ticked."""
    p = Project(tmp_path / "data")
    m = tmp_path / "m"
    m.mkdir()
    p.library.add_source(m, chosen=False)
    p.choose_folder(m / "Pixies" / "Doolittle")
    p.id = {}
    with p.library.db as db:
        for name, (artist, year, seconds) in SONGS.items():
            path, title = f"{m / name}.flac", name.split("/")[-1].split()[-1]
            p.id[title] = p.library.add_song(path, {"title": title, "artist": artist, "album": Path(name).parent.name or None, "genre": None,
                                                    "year": year, "duration": float(seconds)}, chosen="Doolittle" in name)
            db.execute("INSERT INTO files VALUES (?, 1, 1, ?, 1)", (path, p.id[title]))
    yield p
    p.close()


class Hands:
    """What a user does in a Library window."""

    def __init__(self, app, window):
        self.app, self.window, self.view, self.model = app, window, window.view, window.model

    def see(self):
        for _ in range(4):
            self.app.processEvents()

    def row(self, name):
        def find(rows):
            for r in rows:
                if r.name == name or (r.name.endswith(name) and r.song is not None):
                    return r
                if (inside := find(r.rows)) is not None:
                    return inside
            return None

        found = find(self.model.rows)
        assert found is not None, name
        return found

    def index(self, name, column=0):
        row = self.row(name)
        around = row.around
        while around is not None:
            self.view.setExpanded(self.model.createIndex(around.at, 0, around), True)
            around = around.around
        self.see()
        return self.model.createIndex(row.at, column, row)

    def box(self, name):
        """Where its box is."""
        from PySide6.QtWidgets import QStyle, QStyleOptionViewItem

        index, option = self.index(name), QStyleOptionViewItem()
        self.view.scrollTo(index)
        self.view.initViewItemOption(option)
        option.rect = self.view.visualRect(index)
        option.features |= QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        return self.view.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, self.view).center()

    def click(self, name, double=False):
        """With the mouse, on its box."""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        at, port = self.box(name), self.view.viewport()
        QTest.mouseClick(port, Qt.MouseButton.LeftButton, pos=at)
        if double:
            QTest.mouseDClick(port, Qt.MouseButton.LeftButton, pos=at)
        self.see()

    def double_click(self, name, column=0):
        """On its name, or another column."""
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        rect = self.view.visualRect(self.index(name, column))
        at = QPoint(min(rect.left() + 60, rect.right() - 4), rect.center().y())
        QTest.mouseClick(self.view.viewport(), Qt.MouseButton.LeftButton, pos=at)
        QTest.mouseDClick(self.view.viewport(), Qt.MouseButton.LeftButton, pos=at)
        self.see()

    def key(self, key):
        from PySide6.QtTest import QTest

        QTest.keyClick(self.view, key)
        self.see()

    def search(self, text):
        self.window.bar.search.setText(text)
        wait(self.app, lambda: not self.window.bar._typed.isActive())

    def text(self, name, column):
        from PySide6.QtCore import Qt

        return self.index(name, self.model.columns.index(column)).data(Qt.ItemDataRole.DisplayRole)

    def ticked(self, name):
        from PySide6.QtCore import Qt

        return {Qt.CheckState.Checked: 1, Qt.CheckState.PartiallyChecked: 0.5, Qt.CheckState.Unchecked: 0}[
            self.index(name).data(Qt.ItemDataRole.CheckStateRole)]

    @property
    def names(self):
        """The rows from the top down, whether they are open or not."""
        def walk(rows):
            for r in rows:
                yield r.name
                yield from walk(r.rows)

        return list(walk(self.model.rows))


@pytest.fixture
def window(app, listed):
    from hz441.gui import preview
    from hz441.gui.jobs import JobRunner
    from hz441.gui.library_window import LibraryWindow
    from hz441.gui.player import Player
    from hz441.gui.state import AppState

    state = AppState(listed)
    player, jobs = Player(state), JobRunner(listed)
    w = LibraryWindow(state, player, jobs)
    w.resize(1000, 600)
    w.show()
    w.hands = Hands(app, w)
    w.player, w.sounds, w.jobs = player, preview, jobs
    w.hands.see()
    yield w
    w.draft.undo()
    w.close()
    w.shutdown()
    shiboken6.delete(w)
    jobs.shutdown()
    player.shutdown()


# --- the tree -----------------------------------------------------------------------------------

class TestWhatItShows:
    def test_folders(self, window):
        h = window.hands
        assert window.view.isExpanded(window.model.index(0, 0))         # the only music folder is open
        assert "5 songs, 2 in the library" in window.title.text() and h.names[0].endswith("/m") and h.names[1:] == [
            "Pixies", "Bossa", "Rock.flac", "Doolittle", "1 Debaser.flac", "2 Tame.flac", "Tatum", "Solo.flac", "odd.flac"]
        assert [h.text(n, "library") for n in ("Pixies", "Doolittle", "Tatum", "Rock.flac")] == ["2 of 3", "2", "– of 1", ""]
        assert [h.ticked(n) for n in ("Pixies", "Doolittle", "Tatum", "1 Debaser.flac")] == [0.5, 1, 0, 1]
        assert [h.text(n, "length") for n in ("Pixies", "1 Debaser.flac", "Tatum")] == ["7:47", "2:52", "60 min"]
        assert [h.text(n, "new") for n in ("Pixies", "Doolittle", "1 Debaser.flac")] == ["", "join in automatically", ""]

    def test_a_folder_without_songs(self, window, listed, tmp_path):
        """Its tick is what new files get. It is not listed among what was searched for."""
        (tmp_path / "empty").mkdir()
        listed.add_source(tmp_path / "empty", chosen=False)
        window.read()
        h = window.hands
        name = next(n for n in h.names if n.endswith("empty"))
        assert h.ticked(name) == 0
        h.click(name)
        assert h.ticked(name) == 1 and h.text(name, "new") == "join in automatically"
        h.search("solo")
        assert name not in h.names

    def test_a_search_opens_the_groups_unless_it_finds_a_lot(self, window, monkeypatch):
        from hz441.gui import library_window

        def opened():
            return [window.view.isExpanded(window.model.index(i, 0)) for i in range(len(window.model.rows))]

        pick(window.bar.view, "artist")
        window.hands.search("flac")
        assert opened() == [True] * 3
        window.hands.search("")
        window.view.collapseAll()
        monkeypatch.setattr(library_window, "OPEN", 4)
        window.hands.search("flac")
        assert opened() == [False] * 3

    def test_where_it_was_scrolled_to(self, window):
        """It stays when the songs are read again, and a new search begins at the top."""
        window.resize(700, 260)
        window.view.expandAll()
        window.hands.see()
        bar = window.view.verticalScrollBar()
        bar.setValue(3)
        window.read()
        assert bar.value() == 3
        window.hands.search("flac")
        assert bar.maximum() > 3 and bar.value() == 0

    def test_what_is_remembered(self, app, window):
        from hz441.gui.library_window import LibraryWindow

        pick(window.bar.view, "genre")
        window.resize(780, 440)
        window.hands.see()
        window.close()
        again = LibraryWindow(window.state, window.player, window.jobs)
        assert again.bar.view.currentData() == "genre" and (again.width(), again.height()) == (780, 440)
        again.shutdown()
        shiboken6.delete(again)

    def test_views_and_lists(self, window):
        h, bar = window.hands, window.bar
        pick(bar.view, "artist")
        assert h.names == ["Art Tatum", "Tatum  (1940)", "Solo", "Pixies", "Doolittle  (1989)", "Debaser", "Tame", "Bossa  (1990)", "Rock",
                           "Unknown artist", "Unknown album", "odd"]
        assert "new" not in window.model.columns and window.view.model().columnCount() == 6
        pick(bar.show_box, "outside")
        assert h.names == ["Art Tatum", "Tatum  (1940)", "Solo", "Pixies", "Bossa  (1990)", "Rock", "Unknown artist", "Unknown album", "odd"]
        assert "Not in the library  (3)" in [bar.show_box.itemText(i) for i in range(bar.show_box.count())]
        pick(bar.show_box, "lost")
        assert h.names == [] and window.view.nothing
        window.show_songs("all")
        h.search("pixies 1990")
        assert h.names == ["Pixies", "Bossa  (1990)", "Rock"] and window.view.isExpanded(window.model.index(0, 0))

    def test_what_is_open_stays_open(self, window):
        h = window.hands
        pick(window.bar.view, "artist")
        window.view.setExpanded(window.model.index(1, 0), True)
        h.search("doolittle"), h.search("")
        assert [window.view.isExpanded(window.model.index(i, 0)) for i in range(3)] == [False, True, False]
        window.read()
        assert window.view.isExpanded(window.model.index(1, 0))

    def test_work(self, window, listed, monkeypatch):
        """A circle for each kind, with the percentage where it is not all or nothing."""
        ids, real = listed.id, listed.collection

        def collection():
            c = real()
            c.work, c.worked = {"analysed": {ids["Debaser"], ids["Tame"]}, "chords": {ids["Tame"]}, "parts": set()}, {ids["Tame"], ids["Debaser"]}
            return c

        monkeypatch.setattr(listed, "collection", collection)
        window.read()
        h = window.hands
        assert [h.text("Pixies", w) for w in ("analysed", "chords", "parts")] == ["", "50 %", ""]
        assert window.model.count(h.row("Pixies")).done == {"analysed": 1.0, "chords": 0.5, "parts": 0.0}
        assert "1 of the 2" in window.model._tip(h.row("Pixies"), CHORDS)
        assert window.model.count(h.row("Tatum")).done[CHORDS] is None
        h.click("Rock.flac")                                    # a tick that waits changes nothing here
        assert "1 of the 2" in window.model._tip(h.row("Pixies"), CHORDS)

    def test_percentages(self):
        from hz441.gui.collection_view import percent

        assert [percent(x) for x in (0, 0.0001, 0.5, 0.9999, 1)] == [0, 1, 50, 99, 100]

    def test_the_circles_are_drawn(self, app, window, listed, monkeypatch):
        """In their columns: more of the colour, the more is done; and the percentage beside it."""
        real, ids = listed.collection, listed.id

        def collection():
            c = real()
            c.work, c.worked = {"analysed": {ids["Debaser"], ids["Tame"]}, "chords": {ids["Tame"]}, "parts": set()}, {ids["Tame"], ids["Debaser"]}
            return c

        monkeypatch.setattr(listed, "collection", collection)
        window.read()
        h = window.hands

        def colors(name, column):
            rect = window.view.visualRect(h.index(name, window.model.columns.index(column)))
            image = window.view.viewport().grab(rect).toImage()
            return [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height())]

        blue = [sum(c.blue() > c.red() + 100 for c in colors("Pixies", w)) for w in ("analysed", "chords", "parts")]
        assert blue[0] > 1.3 * blue[1] > 0.7 * blue[0] and blue[2] == 0             # full, half full, and a faint ring
        assert len({c.name() for c in colors("Tatum", CHORDS)}) == 1            # nothing, as none of it is in the library

    def test_what_the_circles_replace(self, window):
        """The percentage is written once, beside the circle, and what is not found is dimmed."""
        from PySide6.QtGui import QPalette
        from PySide6.QtWidgets import QStyleOptionViewItem

        h, delegate = window.hands, window.view.itemDelegate()
        window.model._counts.clear()
        window.draft.collection.work[CHORDS] = {window.state.project.id["Tame"]}
        window.draft.collection.songs[window.state.project.id["Rock"]].found = False
        option = QStyleOptionViewItem()
        delegate.initStyleOption(option, h.index("Pixies", window.model.columns.index(CHORDS)))
        assert h.text("Pixies", CHORDS) == "50 %" and option.text == ""
        ink = []
        for name in ("Rock.flac", "Solo.flac"):
            option = QStyleOptionViewItem()
            option.palette = window.view.palette()
            delegate.initStyleOption(option, h.index(name))
            ink.append(option.palette.color(QPalette.ColorRole.Text).name())
        assert ink[0] != ink[1] and option.text == "Solo.flac"

    def test_boxes_on_a_dark_background(self, window):
        """The style draws them in the colour of the background: they get an outline."""
        from PySide6.QtGui import QColor, QPalette

        dark = QPalette()
        for role, color in (("Base", "#1e1e1e"), ("AlternateBase", "#242424"), ("Window", "#1e1e1e"), ("Text", "#e0e0e0"),
                            ("Button", "#1e1e1e")):
            dark.setColor(QPalette.ColorRole[role], QColor(color))
        window.view.setPalette(dark)
        h = window.hands
        at = h.box("Solo.flac")
        image = window.view.viewport().grab().toImage()
        edge = [image.pixelColor(at.x() + dx, at.y()).lightness() for dx in range(-12, 1)]
        assert max(edge) > min(edge) + 60

    def test_what_it_says_when_nothing_is_listed(self, window):
        window.hands.search("zzz")
        image = window.view.viewport().grab().toImage()
        assert len({image.pixelColor(x, y).name() for x in range(image.width()) for y in range(0, image.height(), 2)}) > 3

    def test_songs_that_are_not_found(self, window, listed):
        with listed.library.db as db:
            db.execute("UPDATE tracks SET found = 0 WHERE id = ?", (listed.id["Tame"],))
        window.read()
        assert window.model.status(window.hands.row("Solo.flac")) == ""
        assert window.model.status(window.hands.row("2 Tame.flac")) == "not found"
        assert "not there" in window.model._tip(window.hands.row("2 Tame.flac"), "name")

    def test_it_follows_the_library(self, app, window, listed):
        """At once if it is in sight, and otherwise when it is."""
        read = []
        window.read = lambda read_=window.read: (read.append(1), read_())
        listed.choose([listed.id["Solo"]])
        window.state.libraryChanged.emit(), window.state.libraryChanged.emit()
        window.hands.see()
        assert len(read) == 1 and "3 in the library" in window.title.text()
        window.state.chordsHeard.emit()
        window.hands.see()
        assert len(read) == 2
        read.clear(), read.append(1)
        window.hide()
        window.state.libraryChanged.emit()
        window.hands.see()
        assert len(read) == 1
        window.show()
        window.hands.see()
        assert len(read) == 2


@pytest.fixture
def read(window):
    """Counts how often the catalogue is read."""
    times, real = [], window.read
    window.read = lambda: (times.append(1), real())
    return times


class TestWhenItReads:
    """A large collection takes a second to read, so it is read only when it is not listed as it is."""

    def test_the_window_is_there_before_the_songs(self, app, listed, window):
        from hz441.gui.library_window import LibraryWindow

        w = LibraryWindow(window.state, window.player, window.jobs)
        w.show()
        assert w.view.nothing == "Reading your collection…" and w.model.rows == []
        wait(app, lambda: w.model.rows)
        assert "5 songs" in w.title.text()
        w.close(), w.shutdown(), shiboken6.delete(w)

    def test_unless_it_is_opened_for_some_songs(self, listed, window):
        from hz441.gui.library_window import LibraryWindow

        w = LibraryWindow(window.state, window.player, window.jobs)
        w.show()
        w.go_to([listed.id["Solo"]])
        assert {row.name for row in w.view.selected_rows()} == {"Tatum"}
        w.close(), w.shutdown(), shiboken6.delete(w)

    def test_opened_again(self, window, read):
        window.view.setExpanded(window.hands.index("Pixies"), True)
        window.close()
        window.show()
        window.hands.see()
        assert read == [] and window.view.isExpanded(window.hands.index("Pixies")) and "5 songs" in window.title.text()

    def test_what_changed_meanwhile_without_a_word(self, window, listed, read, tmp_path):
        """Here, or by a job, which has a connection of its own."""
        window.close()
        listed.library.choose([listed.id["Solo"]])
        window.show()
        assert read == [1] and "3 in the library" in window.title.text()
        window.close()
        other = Library(listed.data_dir)
        other.choose([listed.id["Solo"]], False)
        other.close()
        window.show()
        assert read == [1, 1] and "2 in the library" in window.title.text()
        window.close(), window.show()
        assert read == [1, 1]

    @pytest.mark.parametrize("signal", ["libraryChanged", "chordsHeard", "partsChanged"])
    def test_what_it_is_told_of(self, window, read, signal):
        """Chords and parts are files of their own, of which the catalogue does not know. (`partsChanged` comes as `libraryChanged` too.)"""
        getattr(window.state, signal).emit()
        window.hands.see()
        assert read == [1]
        window.close()
        getattr(window.state, signal).emit()
        window.hands.see()
        assert read == [1]
        window.show()
        assert read == [1, 1]

    def test_other_songs_are_checked(self, window, listed, read):
        """In the Songs panel: only which they are is new."""
        window.state.shown = [listed.id["Solo"]]
        window.state.shownChanged.emit(window.state.shown)
        window.hands.see()
        window.show_songs("checked")
        assert window.hands.names[1:] == ["Tatum", "Solo.flac"]
        window.state.shown = [listed.id["odd"], listed.id["Solo"]]
        window.state.shownChanged.emit(window.state.shown)
        window.hands.see()
        assert window.hands.names[1:] == ["Tatum", "Solo.flac", "odd.flac"] and "Checked in Songs  (2)" in window.bar.show_box.currentText()
        assert read == []

    def test_a_list_that_goes_as_the_window_is_closed(self, window, listed, read):
        """What was found or dropped is said once."""
        window.show_news([listed.id["Solo"]])
        assert window.hands.names[1:] == ["Tatum", "Solo.flac"]
        window.close()
        window.show()
        assert window.bar.show_box.currentData() == "all" and len(window._songs) == 5 and read == []

    def test_only_rows_that_are_seen_are_made(self, window):
        """But for those of a search, which are all open."""
        h = window.hands
        pixies = next(row for row in window.model.rows[0].rows if row.name == "Pixies")
        assert not pixies.made and h.text("Pixies", "library") == "2 of 3"       # (`text` looks for it among all)
        window.read()
        pixies = next(row for row in window.model.rows[0].rows if row.name == "Pixies")
        window.view.open_keys(), window.view.select_these({("/none", None)})
        assert not pixies.made
        window.view.open_these({pixies.rows[0].key})
        assert not pixies.rows[1].made and window.view.isExpanded(window.model.at(pixies.rows[0]))
        assert not window.view.isExpanded(window.model.at(pixies))          # (it was closed around an open one)

    def test_the_order_of_the_songs(self, window, listed, monkeypatch):
        """That of the collection, for work too, and not that of their numbers or of the clicks."""
        order = [t.id for t in listed.library.collection()]
        assert order != sorted(order) and window._songs == order
        given = []
        monkeypatch.setattr(window.work, "show_songs", lambda collection, songs, picked: given.append((songs, picked)))
        window.view.selectAll()
        window._show_work()
        assert given[-1] == (order, True)


# --- ticks ---------------------------------------------------------------------------------------

class TestTicks:
    def test_a_song(self, window):
        h, painted = window.hands, said(window.model.looksChanged)
        h.click("Solo.flac")
        assert painted
        assert h.ticked("Solo.flac") == 1 and window.draft.added == [window.state.project.id["Solo"]]
        assert window.model.status(h.row("Solo.flac")) == "to add" and h.text("Tatum", "library") == "1"
        assert window.draft.rules == {}                         # the song, and not its folder
        h.click("1 Debaser.flac")
        assert window.model.status(h.row("1 Debaser.flac")) == "to set aside" and h.text("Pixies", "library") == "1 of 3"
        assert window.state.project.library.stats("x")["tracks"] == 2           # nothing has happened yet

    def test_only_a_click_on_the_box(self, window):
        """Not one at the same place of another column."""
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        h = window.hands
        inset = h.box("odd.flac").x() - window.view.visualRect(h.index("odd.flac")).left()
        for column in range(1, len(window.model.columns)):
            rect = window.view.visualRect(h.index("odd.flac", column))
            for x in (4, 8, 12, inset):
                QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(rect.left() + x, rect.center().y()))
                assert not window.draft.waiting

    def test_a_folder_takes_new_files_too(self, window):
        h = window.hands
        h.click("Pixies")                                       # which was ticked in part
        assert h.ticked("Pixies") == 1 and h.text("Pixies", "new") == h.text("Bossa", "new") == "join in automatically"
        h.click("Pixies")
        assert h.ticked("Pixies") == 0 and h.text("Doolittle", "new") == "" and len(window.draft.aside) == 2

    def test_an_artist_does_not(self, window):
        pick(window.bar.view, "artist")
        window.hands.click("Pixies")
        assert len(window.draft.added) == 1 and window.draft.rules == {}

    def test_only_what_is_listed(self, window):
        """With a search, a folder's tick is for the songs in sight."""
        h = window.hands
        h.search("solo")
        h.click(h.names[0])
        assert window.draft.added == [window.state.project.id["Solo"]] and window.draft.rules == {}
        h.search("")
        pick(window.bar.show_box, "library")
        h.click("Doolittle")
        assert len(window.draft.aside) == 2 and window.draft.rules == {}
        assert h.ticked("Doolittle") == 0 and "1 Debaser.flac" in h.names                # still listed, to be ticked again

    def test_several_rows_at_once(self, window):
        from PySide6.QtCore import QItemSelectionModel, Qt

        h, select = window.hands, QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for name in ("Rock.flac", "Solo.flac"):
            window.view.selectionModel().select(h.index(name), select)
        h.click("odd.flac")                                     # not one of them
        assert len(window.draft.added) == 1
        h.click("Solo.flac")
        assert len(window.draft.added) == 3
        window.view.setCurrentIndex(h.index("2 Tame.flac"))
        h.key(Qt.Key.Key_Return)
        assert len(window.draft.aside) == 1

    def test_a_double_click_is_two_clicks(self, window):
        window.hands.click("Solo.flac", double=True)
        assert not window.draft.waiting

    def test_undo(self, window):
        h = window.hands
        h.click("Solo.flac"), h.click("Pixies")
        window.line.undo.click()
        assert not window.draft.waiting and h.ticked("Solo.flac") == 0 and not window.line.undo.isEnabled()

    def test_apply(self, window, listed):
        h, applied = window.hands, said(window.applied)
        h.click("Bossa"), h.click("1 Debaser.flac")
        window.line.apply.click()
        ids = listed.id
        assert set(listed.tracks()) == {ids["Tame"], ids["Rock"]} and listed.library.chosen_in(Path(listed.sources()[0]) / "Pixies/Bossa")
        assert applied == [True] and not window.draft.waiting and "2 in the library" in window.title.text()

    def test_ticks_wait_while_the_library_changes(self, window, listed):
        """After a job, say."""
        window.hands.click("Solo.flac")
        listed.choose([listed.id["odd"]])
        window.state.libraryChanged.emit()
        window.hands.see()
        assert "3 in the library" in window.title.text() and window.draft.added == [listed.id["Solo"]]

    @pytest.mark.parametrize("answer, there, open_", [("Apply", True, False), ("Discard", False, False), ("Cancel", False, True)])
    def test_closing_asks_about_them(self, window, answers, listed, answer, there, open_):
        from PySide6.QtWidgets import QMessageBox

        answers.give = QMessageBox.StandardButton[answer]
        window.hands.click("Solo.flac")
        window.close()
        assert "1 song to add" in answers.asked[0] and (listed.id["Solo"] in listed.tracks()) == there
        assert window.isVisible() == open_ and window.draft.waiting == open_

    def test_closing_without_any(self, window, answers):
        window.close()
        assert not answers.asked and not window.isVisible()


# --- the line --------------------------------------------------------------------------------------

class TestTheLine:
    @staticmethod
    def draft(*, analysed=(), lost=(), **more) -> Draft:
        songs = {i: Track(i, f"/m/{i}.flac", str(i), None, None, duration=300.0, chosen=i == 1, found=i not in lost) for i in range(1, 7)}
        return Draft(Collection(songs, {i: [t.path] for i, t in songs.items()}, ["/m"],
                                work={"analysed": set(analysed), "chords": set(), "parts": set()}, **more))

    def text(self, draft, free=1e12):
        from hz441.gui.draft_line import describe

        return describe(draft, free)

    @pytest.fixture(autouse=True)
    def four_workers(self, app, monkeypatch):
        from PySide6.QtCore import QSettings

        from hz441.gui import draft_line

        monkeypatch.setattr(draft_line, "_workers", lambda: 4)
        QSettings().setValue(draft_line.SPEED_KEY, 10.0)

    def test_nothing(self):
        assert self.text(self.draft()) == ("Tick what you want in your library. Nothing happens until you press Apply.", False)

    def test_songs_to_add(self):
        d = self.draft(analysed=(1,))
        d.choose([2, 3, 4, 5, 6], True)
        text, can = self.text(d)
        assert "<b>5 songs to add</b> (25 min of music)." in text and can
        assert "Analysis: about 38 s, and then they are placed in the spaces. About 10 MB on the disk, which has 1000.0 GB free." in text
        text, can = self.text(d, free=1e8)
        assert "Not enough room" in text and "10 MB" in text and not can

    def test_the_very_first_songs(self):
        """There are no spaces yet to place them in."""
        d = self.draft()
        d.choose([2, 3], True)
        assert "Analysis: about 30 s, and then the spaces are fitted. About" in self.text(d)[0]

    def test_songs_analysed_before(self):
        d = self.draft(analysed=(2, 3))
        d.choose([2, 3], True)
        text, can = self.text(d)
        assert "back at once" in text and "Analysis" not in text and can
        d.choose([4], True)
        assert "Analysis of 1 of them: about 30 s" in self.text(d)[0]

    def test_a_song_that_is_not_there(self):
        """It can be put in the library, and that is all."""
        d = self.draft(lost=(2,))
        d.choose([2], True)
        assert self.text(d) == ("<b>1 song to add</b> (5 min of music).", True)

    def test_songs_to_set_aside(self):
        d = self.draft()
        d.choose([1], False)
        assert self.text(d) == ("<b>1 song to set aside</b>. What is set aside keeps all its work.", True)
        d.choose([2], True)
        assert self.text(d)[0].startswith("<b>1 song to add</b> (5 min of music), <b>1 to set aside</b>. What is")

    def test_only_a_rule(self):
        d = self.draft()
        d.choose([1, 2, 3, 4, 5, 6], True), d.apply(SimpleNamespace(choose=lambda *_: 0))
        for t in d.collection.songs.values():
            t.chosen = True
        d.start(d.collection)
        d.choose_folder("/m", True)
        assert self.text(d) == ("New files in “m” will join your library automatically.", True)
        d.undo()
        d.choose_folder("/m/a", True), d.choose_folder("/m/b", True)
        assert self.text(d)[0] == "New files in 2 folders will join your library automatically."
        d.collection.choices.update(d.choices), d.undo()
        d.choose_folder("/m/a", False)
        assert self.text(d)[0] == "New files in “a” will no longer join your library."
        d.choose_folder("/m/c", True)
        assert self.text(d)[0] == "New files in 2 folders will be treated as you ticked them."

    def test_songs_of_unknown_length(self):
        """Count as five minutes, not as none."""
        from hz441.gui.draft_line import UNKNOWN_LENGTH, analysis_text

        d = self.draft()
        for i, length in ((2, None), (3, 0.0), (4, UNKNOWN_LENGTH)):
            d.collection.songs[i].duration = length
        assert analysis_text(d.collection.songs, [2]) == analysis_text(d.collection.songs, [3]) == analysis_text(d.collection.songs, [4])

    def test_its_buttons(self, app, tmp_path, monkeypatch):
        """Apply only when there is something to do, and room for it; Undo always when a tick waits."""
        from hz441.gui import draft_line

        free = SimpleNamespace(free=1e12)
        monkeypatch.setattr(draft_line.shutil, "disk_usage", lambda _: free)
        line, d = draft_line.DraftLine(tmp_path), self.draft()
        states = []
        line.show_draft(d), states.append((line.apply.isEnabled(), line.undo.isEnabled()))
        d.choose([2], True)
        line.show_draft(d), states.append((line.apply.isEnabled(), line.undo.isEnabled()))
        free.free = 1e6
        line.show_draft(d), states.append((line.apply.isEnabled(), line.undo.isEnabled()))
        assert states == [(False, False), (True, True), (False, True)]
        shiboken6.delete(line)

    def test_how_fast_it_was(self):
        from hz441.gui import draft_line

        draft_line.remember_analysis([100.0] * 7, 50)           # too few to tell
        assert draft_line.saved_speed(draft_line.SPEED_KEY) == 10
        draft_line.remember_analysis([100.0] * 8, 50)
        assert draft_line.saved_speed(draft_line.SPEED_KEY) == 4            # 200 s of music for each worker, in 50 s


# --- hearing songs ---------------------------------------------------------------------------------

class TestHearing:
    @pytest.fixture
    def heard(self, window, listed, stand_ins, monkeypatch):
        """Files for the songs, and a sound that makes none."""
        from hz441.gui import player, preview

        monkeypatch.setattr(preview, "FileSound", player.FileSound)
        for t in listed.library.collection():
            Path(t.path).parent.mkdir(parents=True, exist_ok=True)
            Path(t.path).touch()
        return window

    def test_a_song_that_is_not_in_the_library(self, heard, listed):
        from PySide6.QtCore import Qt

        h, preview = heard.hands, heard.preview
        others = said(heard.state.soundStarted)
        h.double_click("Solo.flac")
        assert preview.playing and preview._sound.what.endswith("Tatum/Solo.flac") and others == ["preview"]
        assert h.text("Solo.flac", "name") == "▶ Solo.flac" and h.index("Solo.flac").data(Qt.ItemDataRole.FontRole).bold()
        assert heard.state.focus < 0 and heard.state.current_track < 0 and not heard.draft.waiting
        h.double_click("odd.flac", column=2)                    # on any column
        assert preview.song == listed.id["odd"]
        h.key(Qt.Key.Key_Space)
        assert not preview.playing and preview._sound.what is None and h.text("odd.flac", "name") == "odd.flac"

    def test_a_group_opens_and_closes(self, heard):
        h = heard.hands
        assert not heard.view.isExpanded(h.index("Tatum"))
        h.double_click("Tatum")
        assert heard.view.isExpanded(h.index("Tatum")) and not heard.preview.playing

    def test_one_sound_at_a_time(self, heard):
        heard.hands.double_click("Solo.flac")
        heard.state.soundStarted.emit("player")
        assert not heard.preview.playing
        heard.hands.double_click("Solo.flac")
        heard.player.toggle()                                   # Space in the main window
        assert not heard.preview.playing and not heard.player.playing

    def test_it_ends(self, app, heard):
        heard.hands.double_click("Solo.flac")
        heard.preview._sound.ended.emit()
        heard.hands.see()
        assert not heard.preview.playing
        heard.hands.double_click("Solo.flac")
        heard.close()
        assert not heard.preview.playing

    def test_volume(self, heard):
        heard.player.set_volume(0.3)
        heard.hands.double_click("Solo.flac")
        assert heard.preview._sound.volume == 0.3
        heard.player.set_volume(0.6)
        assert heard.preview._sound.volume == 0.6

    def test_a_file_that_is_not_there(self, heard, listed):
        why = said(heard.preview.unplayable)
        Path(listed.library.collection()[0].path).unlink()
        heard.preview.toggle(listed.library.collection()[0])
        assert not heard.preview.playing and "not there" in why[0]


# --- the music folders --------------------------------------------------------------------------------

class TestMusicFolders:
    @pytest.fixture
    def dialog(self, app, listed):
        from hz441.gui.music_folders import MusicFoldersDialog

        d = MusicFoldersDialog(listed)
        yield d
        shiboken6.delete(d)

    @staticmethod
    def choose(monkeypatch, folder):
        from PySide6.QtWidgets import QFileDialog

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(folder))

    def test_add(self, dialog, listed, tmp_path, monkeypatch, answers):
        self.choose(monkeypatch, "")
        dialog.folders.add.click()
        assert not dialog.changed
        self.choose(monkeypatch, tmp_path / "m" / "Pixies")
        dialog.folders.add.click()
        assert not dialog.changed and "is already there, inside" in answers.told[0]
        (tmp_path / "more").mkdir()
        self.choose(monkeypatch, tmp_path / "more")
        dialog.folders.add.click()
        assert dialog.changed and dialog.folders.list.count() == 2 and listed.sources()[-1].endswith("more")
        assert not listed.library.chosen_in(tmp_path / "more")          # to choose from

    def test_remove(self, dialog, listed, answers):
        from PySide6.QtWidgets import QMessageBox

        assert not dialog.folders.remove.isEnabled()
        dialog.folders.list.setCurrentRow(0)
        dialog.folders.remove.click()
        assert "and its 2 songs?" in answers.asked[0] and not dialog.changed            # the others were only listed
        answers.give = QMessageBox.StandardButton.Yes
        dialog.folders.remove.click()
        assert dialog.changed and listed.sources() == [] and listed.library.collection() == [] and dialog.folders.list.count() == 0

    def test_the_window_asks_for_a_look(self, window, monkeypatch):
        from hz441.gui import library_window

        looks = said(window.lookAsked)
        for changed in (False, True):
            monkeypatch.setattr(library_window, "MusicFoldersDialog",
                                lambda *_, changed=changed: SimpleNamespace(exec=lambda: 0, deleteLater=lambda: 0, changed=changed))
            window.choose_folders()
        assert len(looks) == 1


# --- the first start -------------------------------------------------------------------------------------

class TestFirstStart:
    @pytest.fixture
    def music(self, tmp_path):
        for i, name in enumerate(("a/one", "a/two", "b/three")):
            tag(write(tmp_path / "music" / f"{name}.flac", i, 1.0), title=name[2:])
        return tmp_path / "music"

    @pytest.fixture
    def start(self, app, tmp_path, music, monkeypatch):
        from hz441.gui import first_start
        from hz441.gui.jobs import JobRunner

        monkeypatch.setattr(first_start, "usual_folder", lambda: music)
        project = Project(tmp_path / "data")
        jobs = JobRunner(project)
        made = []

        def make():
            made.append(first_start.FirstStart(project, jobs))
            made[-1].show()
            app.processEvents()
            return made[-1]

        make.project, make.jobs = project, jobs
        yield make
        for d in made:
            shiboken6.delete(d)
        jobs.shutdown()
        project.close()

    def test_everything(self, app, start, music):
        d = start()
        assert d.usual.isVisible() and d.usual.text().endswith("music") and not d.answers.isVisible() and d.other.text() == "Choose a folder…"
        d.usual.click()
        assert d.looking and "Looking for songs" in d.found.text() and not d.answers.isVisible()
        wait(app, lambda: not d.looking)
        assert "3 songs" in d.found.text() and d.answers.isVisible() and not d.usual.isVisible() and d.other.text() == "Add another folder…"
        assert "The analysis takes about 1 s, and 21 KB" in d.everything.cost.text() and start.project.tracks() == {}
        d.everything.button.click()
        assert d.answer == "everything" and d.result() == 1 and len(start.project.tracks()) == 3
        assert start.project.library.chosen_in(music / "new.flac")

    def test_let_me_choose(self, app, start):
        d = start()
        d.usual.click()
        wait(app, lambda: not d.looking)
        d.choose.button.click()
        assert d.answer == "choose" and start.project.tracks() == {} and len(start.project.collection().songs) == 3

    def test_folders_come_and_go(self, app, start, music, tmp_path, monkeypatch, answers):
        from PySide6.QtWidgets import QMessageBox

        d = start()
        TestMusicFolders.choose(monkeypatch, music / "a")
        d.other.click()
        wait(app, lambda: not d.looking)
        assert "2 songs" in d.found.text() and list(d.rows.buttons) == [str(music / "a")]
        (tmp_path / "empty").mkdir()
        TestMusicFolders.choose(monkeypatch, tmp_path / "empty")
        d.other.click()
        assert not d.answers.isVisible() and not any(b.isEnabled() for b in d.rows.buttons.values())           # until it has looked
        wait(app, lambda: not d.looking)
        answers.give = QMessageBox.StandardButton.Yes
        d.rows.buttons[str(music / "a")].click()
        assert "no songs in it" in d.found.text() and not d.answers.isVisible() and len(d.rows.buttons) == 1
        d.rows.buttons[str(tmp_path / "empty")].click()
        assert d.usual.isVisible() and d.found.text() == ""

    def test_closed_before_it_was_answered(self, app, start):
        """The look ends too, and the next time it goes on from there."""
        real, cancelled = Project.scan, said(start.jobs.cancelled)

        def long(_project, progress):
            for i in range(500):
                progress("Looking", i, 0), time.sleep(0.01)

        with pytest.MonkeyPatch.context() as slow:
            slow.setattr(Project, "scan", long)
            d = start()
            d.usual.click()
            d.reject()
            wait(app, lambda: not start.jobs.busy, 3)
        assert d.answer == "" and len(cancelled) == 1 and Project.scan is real
        again = start()
        assert again.looking
        wait(app, lambda: not again.looking)
        assert "3 songs" in again.found.text() and again.answers.isVisible()

    def test_a_look_that_fails(self, app, start, monkeypatch, gone_wrong):
        monkeypatch.setattr(Project, "scan", lambda *_: 1 / 0)
        d = start()
        d.usual.click()
        wait(app, lambda: not d.looking)
        assert d.other.isEnabled() and "no songs" in d.found.text()
        assert [type(exc) for exc in gone_wrong] == [ZeroDivisionError]
        gone_wrong.clear()


# --- in the program ------------------------------------------------------------------------------------------

class TestInTheProgram:
    @pytest.fixture
    def main(self, app):
        """The main window of a project."""
        from hz441.gui.app import MainWindow

        made = []

        def make(project):
            made.append(MainWindow(project))
            made[-1].resize(1200, 800)
            made[-1].show()
            self.see(app, made[-1])
            return made[-1]

        yield make
        for w in made:
            w.close()
            shiboken6.delete(w)

    @staticmethod
    def see(app, w):
        for _ in range(8):
            app.processEvents()
            time.sleep(0.002)
        wait(app, lambda: not w.jobs.busy, 50)
        for _ in range(4):              # (a window lists its songs again a round after the job has ended)
            app.processEvents()

    def library(self, app, w):
        w.show_library()
        self.see(app, w)
        return Hands(app, w.library_window)

    @pytest.mark.slow("the whole window")
    def test_set_aside_and_back(self, app, main, own, answers):
        """Without working anything out: the space knows the song."""
        w = main(own)
        h, jobs = self.library(app, w), said(w.jobs.started)
        low = next(t for t, track in own.tracks().items() if track.path.endswith("low.wav"))
        h.click("low.wav")
        assert "1 song to set aside" in w.library_window.line.text.text() and low in w.state.embedding
        w.library_window.line.apply.click()
        self.see(app, w)
        assert low not in w.state.embedding and "4 tracks" in w.summary.text() and h.ticked("low.wav") == 0
        assert w.library_window.model.status(h.row("low.wav")) == "set aside"
        h.click("low.wav")
        assert "back at once" in w.library_window.line.text.text()
        w.library_window.line.apply.click()
        self.see(app, w)
        assert low in w.state.embedding and jobs == []

    @pytest.mark.slow("the whole window, and a song analysed")
    def test_a_new_song(self, app, main, own, answers):
        """It is analysed, and has its place in the spaces."""
        music = Path(own.sources()[0])
        own.library.choose_folder(music, False), own.choose(sorted(t.id for t in own.library.collection()))        # each by itself
        from helpers import SR, tone_song
        import soundfile as sf

        sf.write(music / "new.wav", tone_song([330, 440], seconds_each=5.0, seed=9), SR)
        own.scan()
        w = main(own)
        h = self.library(app, w)
        assert h.text(h.names[0], "library") == "5 of 6"
        h.click("new.wav")
        assert "1 song to add" in w.library_window.line.text.text()
        w.library_window.line.apply.click()
        self.see(app, w)
        h.see()
        new = next(t for t, track in own.tracks().items() if track.path.endswith("new.wav"))
        assert new in w.state.embedding and "6 tracks · 6 analysed" in w.summary.text()
        assert w.library_window.model.count(h.row("new.wav")).done["analysed"] == 1

    def test_ticks_that_wait_when_the_program_is_closed(self, app, main, own, answers):
        from PySide6.QtWidgets import QMessageBox

        w = main(own)
        self.library(app, w).click("low.wav")
        answers.give = QMessageBox.StandardButton.Cancel
        w.close()
        assert w.isVisible() and w.library_window.draft.waiting and not w._quitting
        answers.give = QMessageBox.StandardButton.Apply
        w.close()
        assert not w.isVisible() and len(own.library.tracks()) == 4 and len(answers.asked) == 2

    @pytest.mark.slow("the whole window")
    def test_songs_that_are_added_when_the_program_is_closed(self, app, main, own, answers, monkeypatch):
        """Are analysed another time."""
        from PySide6.QtWidgets import QMessageBox

        monkeypatch.setattr(Project, "wait_for_update", lambda *_: True)
        w = main(own)
        self.library(app, w).click("low.wav")
        updated = []
        monkeypatch.setattr(type(w), "update_library", lambda _: updated.append(1))
        w.library_window.line.apply.click()
        assert updated == [1]
        Hands(app, w.library_window).click("low.wav")
        answers.give = QMessageBox.StandardButton.Apply
        w.close()
        assert updated == [1] and len(own.library.tracks()) == 5

    def test_it_is_opened_once(self, app, main, own):
        """And says in the main window what it cannot play."""
        w = main(own)
        self.library(app, w)
        window = w.library_window
        w.show_library()
        assert w.library_window is window
        window.preview.unplayable.emit("its file is not there")
        assert w.statusBar().currentMessage() == "its file is not there"

    @pytest.mark.slow("the whole window")
    def test_other_music_folders_are_looked_at(self, app, main, own, tmp_path):
        write(tmp_path / "more" / "x.flac", 1, 1.0)
        w = main(own)
        h = self.library(app, w)
        own.add_source(tmp_path / "more", chosen=False)
        w.library_window.lookAsked.emit()
        self.see(app, w)
        assert "6 songs, 5 in the library" in w.library_window.title.text() and "x.flac" in h.names

    @pytest.mark.parametrize("answer", ["everything", "choose", ""])
    def test_the_first_start(self, app, main, tmp_path, monkeypatch, answer):
        from hz441.gui import app as program

        asked, did = [], []

        def start(project, _jobs, _parent):
            asked.append(project)
            return SimpleNamespace(exec=lambda: 0, deleteLater=lambda: 0, answer=answer)

        monkeypatch.setattr(program, "FirstStart", start)
        monkeypatch.setattr(program.MainWindow, "update_library", lambda _: did.append("everything"))
        monkeypatch.setattr(program.MainWindow, "show_library", lambda _: did.append("choose"))
        p = Project(tmp_path / "data")
        w = main(p)
        assert asked == [p] and did == [answer] * bool(answer) and "Library…" in w.info.text()

    def test_no_first_start_with_a_library(self, app, main, own, monkeypatch):
        from hz441.gui import app as program

        monkeypatch.setattr(program, "FirstStart", None)
        main(own)

    def test_the_menu_opens_it(self, app, main, own):
        w = main(own)
        action = next(a for m in w.menuBar().actions() for a in m.menu().actions() if a.text() == "&Library…")
        action.trigger()
        assert w.library_window.isVisible() and action.shortcut().toString() == "Ctrl+L"
