"""The window when songs of the library are set aside, and folders of the collection to tick. The rules: `test_collection.py`."""

import time
from types import SimpleNamespace

import pytest
import shiboken6

from helpers import ids_by_label, said, wait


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


# --- the window -------------------------------------------------------------------------------

class TestTheWindow:
    @pytest.fixture
    def window(self, app, own):
        from hz441.gui.app import MainWindow

        w = MainWindow(own)
        w.resize(1300, 900)
        w.show()
        w.ids = ids_by_label(own, own.load_embedding("all"))
        w.songs = w.docking.docks["library"].widget()
        self.see(app, w)
        yield w
        w.close()
        shiboken6.delete(w)

    @staticmethod
    def see(app, w, *panels):
        """Let the window do what it has to, with these panels in sight."""
        for name in panels or ("library",):
            w.docking.docks[name].toggleView(True)
            w.docking.docks[name].setAsCurrentTab()
            for _ in range(8):
                app.processEvents()
                time.sleep(0.002)
        wait(app, lambda: not w.jobs.busy)

    def choose(self, app, w, names, chosen):
        w.project.choose([w.ids[n] for n in names], chosen)
        w._after_change()
        self.see(app, w)

    def test_they_leave_every_list_and_come_back(self, app, window):
        state, ids = window.state, window.ids
        state.set_shown([ids["low"], ids["high"]])
        state.set_focus(ids["low"])
        self.see(app, window, "side", "map", "across", "states", "view1")
        self.choose(app, window, ["low"], False)
        assert ids["low"] not in state.embedding and state.shown == [ids["high"]] and state.focused_song() == ids["high"]
        assert set(window.songs._items) == set(ids.values()) - {ids["low"]} and "4 tracks · 4 analysed" in window.summary.text()
        side = window.docking.docks["side"].widget()
        self.see(app, window, "side", "map", "across", "states", "view1")
        assert side.songs == [ids["high"]]
        self.choose(app, window, ["low"], True)
        assert ids["low"] in state.embedding and ids["low"] in window.songs._items and "5 tracks" in window.summary.text()

    def test_side_by_side_does_not_ask_for_a_song_that_has_left(self, app, window):
        """The songs are told first, and only then the panels."""
        window.state.set_shown([window.ids["low"], window.ids["high"]])
        self.see(app, window, "side")
        window.project.forget([window.ids["low"]])
        window._after_change()
        assert window.docking.docks["side"].widget().songs == [window.ids["high"]]

    def test_the_song_that_plays_plays_on(self, app, window):
        window.state.request_seek(window.ids["low"], 1.0)
        wait(app, lambda: window.state.current_track == window.ids["low"])
        self.choose(app, window, ["low"], False)
        assert window.state.current_track == window.ids["low"] and window.player._loaded_track == window.ids["low"]
        window.player.pause()
        self.choose(app, window, ["low"], True)

    @pytest.mark.slow("the whole window")
    def test_all_of_them(self, app, window):
        window.state.set_shown(list(window.ids.values()))
        window.state.set_focus(window.ids["low"])
        self.see(app, window, "side", "view1")
        self.choose(app, window, ["low"], False)                # another song is made ready, and *low* again when all are back
        self.choose(app, window, window.ids, False)
        self.see(app, window, "side", "map", "across", "states", "song", "timelines", "components", "stats", "view1")
        assert window.state.embedding.n_segments == 0 and window.state.shown == [] and window.songs._items == {}
        assert "0 tracks · 0 analysed" in window.summary.text() and window.project.stale_spaces() == ["all"]
        passages = window.docking.docks["across"].widget().passages
        wait(app, lambda: "Indexing" not in passages.caption.text())
        assert passages.caption.text() == "Could not index passages: no song of this space has any"
        self.choose(app, window, window.ids, True)
        assert len(window.state.embedding.track_ids) == 5 and window.project.stale_spaces() == []


# --- folders to tick ----------------------------------------------------------------------------

class TestTheFolderTree:
    FOLDERS = {"/m": (6, 4), "/m/a": (3, 3), "/m/a/one": (2, 2), "/m/a/two": (1, 1), "/m/b": (3, 1), "/other": (1, 0)}

    @pytest.fixture
    def tree(self, app):
        from hz441.gui.folder_tree import FolderTree

        made = []

        def make(ticked=()):
            made.append(FolderTree(self.FOLDERS, ticked))
            made[-1].resize(500, 300)
            made[-1].show()
            app.processEvents()
            return made[-1]

        yield make
        for tree in made:
            shiboken6.delete(tree)

    @staticmethod
    def click(tree, path):
        """With the mouse, on its box."""
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QStyle, QStyleOptionViewItem

        option = QStyleOptionViewItem()
        tree.itemDelegate().initStyleOption(option, tree.indexFromItem(tree._rows[path]))
        option.rect, option.widget = tree.visualItemRect(tree._rows[path]), tree
        option.rect.setLeft(tree.visualRect(tree.indexFromItem(tree._rows[path])).left())
        box = tree.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, tree)
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(box.center()))

    def test_what_it_shows(self, tree):
        tree = tree()
        rows = {path: (row.text(0), row.text(1)) for path, row in tree._rows.items()}
        assert rows == {"/m": ("/m", "4 of 6"), "/m/a": ("a", "3"), "/m/a/one": ("one", "2"), "/m/a/two": ("two", "1"),
                        "/m/b": ("b", "1 of 3"), "/other": ("/other", "0 of 1")}
        assert tree.topLevelItemCount() == 2 and tree.ticked() == [] and "4 in the library" in tree._rows["/m"].toolTip(1)

    def test_a_tick_takes_what_is_inside(self, tree):
        tree = tree()
        changed = said(tree.changed)
        tree._rows["/m"].setExpanded(True), tree._rows["/m/a"].setExpanded(True)
        self.click(tree, "/m/a/one")
        assert tree.ticked() == ["/m/a/one"] and len(changed) == 1
        self.click(tree, "/m/a")
        assert tree.ticked() == ["/m/a"] and len(changed) == 2
        self.click(tree, "/m/a/two")                            # given by the folder around it
        assert tree.ticked() == ["/m/a"] and len(changed) == 2
        self.click(tree, "/m/a")
        assert tree.ticked() == [] and len(changed) == 3
        self.click(tree, "/m/a/two"), self.click(tree, "/m/b")
        assert tree.ticked() == ["/m/a/two", "/m/b"]

    def test_what_was_ticked_is_seen(self, tree):
        """Also a folder that is no longer there."""
        tree = tree(["/m/a/one", "/gone"])
        assert tree.ticked() == ["/m/a/one", "/gone"] and tree._rows["/m"].isExpanded() and tree._rows["/m/a"].isExpanded()
        assert "no song" in tree._rows["/gone"].toolTip(0)
        self.click(tree, "/gone")
        assert tree.ticked() == ["/m/a/one"]


class TestTheDialogs:
    def test_a_selection_of_any_folder(self, app, own):
        from hz441.gui.dialogs import SelectionDialog

        source = own.sources()[0]
        dialog = SelectionDialog(own, kind="folders")
        assert dialog.count.text() == "0 songs match (0 analysed)" and list(dialog.folders._rows) == [source]
        TestTheFolderTree.click(dialog.folders, source)
        assert dialog.count.text() == "5 songs match (5 analysed)" and dialog.definition() == {"folders": [source]}
        shiboken6.delete(dialog)

    def test_removing_a_folder_counts_what_would_be_lost(self, app, own, monkeypatch):
        """Not the songs that were only listed."""
        from PySide6.QtWidgets import QMessageBox

        from hz441.gui.music_folders import MusicFoldersDialog

        ids = sorted(own.tracks())
        own.library.choose_folder(own.sources()[0], False)
        own.choose(ids[:2])
        with own.library.db as db:
            db.execute("DELETE FROM features WHERE track_id IN (?, ?)", ids[-2:])        # so: 2 in the library, 1 aside, 2 listed
        asked = SimpleNamespace(texts=[])
        monkeypatch.setattr(QMessageBox, "question",
                            lambda _p, _t, text, *_: (asked.texts.append(text), QMessageBox.StandardButton.No)[1])
        dialog = MusicFoldersDialog(own)
        dialog.folders.list.setCurrentRow(0)
        dialog.folders.remove.click()
        assert "and its 3 songs?" in asked.texts[0]
        shiboken6.delete(dialog)
