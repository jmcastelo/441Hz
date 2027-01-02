"""What can be done with the songs of the Library window: the buttons, what they ask, the jobs they start, and what is deleted. The
two large ones, hearing chords and separating, are in `test_chords.py` and `test_parts.py`."""

import time
from pathlib import Path

import numpy as np
import pytest
import shiboken6

from helpers import every_row, pick, said, wait
from kept import save_parts
from hz441.collection import AGAIN, ANALYSED, CHORDS, DELETE, FORGET, HEAR, MARKED, PARTS, READ, SEPARATE, SHOW, Collection
from hz441.library import Track
from hz441.old_analyses import size_text
from hz441.parts.voices import SINGERS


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
def worked(own):
    """The test library, in which songs 0, 1 and 2 have their chords, the first two by both networks, and 0 and 3 parts."""
    ids = own.analysed_ids()
    x = np.random.default_rng(0).normal(0, 0.1, (2, 4000))
    for t in (ids[0], ids[3]):
        save_parts(own.parts, t, np.stack([x] * 4), 4 * x)
    for t in ids[:3]:
        own.heard.save(t, "btc", np.zeros((3, 121)), 0.0, 10.0)
    for t in ids[:2]:
        own.heard.save(t, "tsumugi", np.zeros((3, 121)), 0.0, 10.0)
    own.ids = ids
    return own


@pytest.fixture
def networks(worked):
    """Of both kinds, made up."""
    from hz441.chords.models import BTC
    from hz441.parts.models import MEGA53

    worked.model_dir.mkdir(exist_ok=True)
    (worked.model_dir / MEGA53.name).write_bytes(b"x" * 3000)
    (worked.model_dir / BTC.name).write_bytes(b"x" * 2000)
    return worked


# --- on the disk ------------------------------------------------------------------------------------

class TestWhatIsDeleted:
    def test_what_there_is(self, worked):
        """The analysis only of songs that are set aside."""
        ids = worked.ids
        have = worked.work_on_disk(ids)
        assert {k: songs for k, (songs, _) in have.items()} == {PARTS: [ids[0], ids[3]], CHORDS: ids[:3]}
        assert have[PARTS][1] == sum(f.stat().st_size for f in worked.parts.root.rglob("*") if f.is_file())
        assert have[CHORDS][1] == sum(f.stat().st_size for f in worked.heard.root.rglob("*.npz"))
        worked.choose([ids[3], ids[4]], False)
        have = worked.work_on_disk(ids[3:])
        assert {k: songs for k, (songs, _) in have.items()} == {PARTS: [ids[3]], ANALYSED: ids[3:]}
        assert have[ANALYSED][1] == sum(worked.store.path(t).stat().st_size for t in ids[3:])
        assert worked.work_on_disk([]) == {}

    def test_chords_that_only_the_second_network_heard(self, worked):
        song = worked.ids[4]
        worked.heard.save(song, "tsumugi", np.zeros((3, 121)), 0.0, 10.0)
        assert worked.work_on_disk([song])[CHORDS][0] == [song]
        worked.delete_work([song], [CHORDS])
        assert song not in worked.heard.ids("tsumugi")

    def test_only_what_is_asked_for(self, worked):
        ids = worked.ids
        worked.delete_work(ids[:2], [CHORDS])
        assert worked.heard.ids("btc") == {ids[2]} and worked.heard.ids("tsumugi") == set() and worked.parts.ids() == {ids[0], ids[3]}
        worked.delete_work(ids, [PARTS, ANALYSED])
        assert worked.parts.ids() == set() and worked.analysed_ids() == ids and all(worked.store.exists(t) for t in ids)

    def test_the_analysis_of_a_song_set_aside(self, worked):
        """It is analysed again if it comes back."""
        song, *others = worked.ids
        worked.song_profiles()
        worked.choose([song], False)
        worked.delete_work(worked.ids, [ANALYSED])
        assert not worked.store.exists(song) and worked.analysed_ids() == others and worked.library.pending(worked.cfg.key) == []
        assert song not in worked.profile_store._ids and others[0] in worked.profile_store._ids
        worked.choose([song])
        assert [t.id for t in worked.library.pending(worked.cfg.key)] == [song] and worked.wait_for_update([song])

    def test_networks(self, networks):
        assert networks.networks() == {PARTS: 3000, CHORDS: 2000}
        networks.delete_networks(PARTS)
        assert networks.networks() == {CHORDS: 2000} and networks.parts.ids()


class TestTheDeleteDialog:
    @pytest.fixture
    def make(self, app):
        from hz441.gui.delete_work import DeleteWorkDialog

        made = []

        def make(work, networks):
            made.append(DeleteWorkDialog(work, networks))
            return made[-1]

        yield make
        for d in made:
            shiboken6.delete(d)

    def test_nothing_is_ticked_at_first(self, make):
        d = make({PARTS: ([1, 2], 5_000_000), CHORDS: ([3], 40_000)}, {PARTS: 1_000_000_000})
        assert [b.text() for b in d.boxes.values()] == ["The separated parts of 2 songs, with their notes", "The chords heard of 1 song",
                                                        "The networks that separate songs and read their notes"]
        assert d.kinds == d.networks == [] and d.freed == 0 and not d.start.isEnabled()

    def test_what_was_asked_for(self, make):
        d = make({PARTS: ([1, 2], 5_000_000), CHORDS: ([3], 40_000), ANALYSED: ([4], 1)}, {PARTS: 1_000_000_000, CHORDS: 7})
        d.boxes["work", PARTS].click(), d.boxes["network", CHORDS].click()
        assert d.kinds == [PARTS] and d.networks == [CHORDS] and d.freed == 5_000_007 and "5 MB" in d.total.text()
        assert d.start.isEnabled() and "undone" in d.total.text()
        d.start.click()
        assert d.result() == 1
        d.boxes["work", PARTS].click(), d.boxes["network", CHORDS].click()
        assert not d.start.isEnabled()


# --- the line with the buttons ----------------------------------------------------------------------

class TestTheButtons:
    @pytest.fixture
    def bar(self, app, own):
        from hz441.gui.jobs import JobRunner
        from hz441.gui.work_bar import WorkBar

        jobs = JobRunner(own)
        w = WorkBar(jobs)
        w.resize(900, 40)
        w.show()
        yield w
        jobs.shutdown()
        w.close()
        shiboken6.delete(w)

    @staticmethod
    def collection(chosen=(1, 2, 3), lost=(), **more) -> Collection:
        songs = {i: Track(i, f"/m/{i}.flac", str(i), None, None, duration=60.0, chosen=i in chosen, found=i not in lost) for i in range(1, 6)}
        return Collection(songs, {i: [t.path] for i, t in songs.items()}, ["/m"],
                          **{"work": {"analysed": {1, 2, 3}, "chords": {1}, "parts": set()}, **more})

    @staticmethod
    def there(bar) -> list:
        return [kind for kind, button in bar.buttons.items() if button.isVisible()]

    def test_only_those_with_something_to_do(self, bar):
        bar.show_songs(self.collection(), [1, 2, 3], False)
        assert self.there(bar) == [HEAR, SEPARATE, DELETE]
        bar.show_songs(self.collection(lost=(2, 4), failed={3: "damaged"}), [2, 3, 4], False)
        assert self.there(bar) == [HEAR, SEPARATE, AGAIN, FORGET]
        bar.show_songs(self.collection(), [4, 5], True)
        assert self.there(bar) == []

    def test_reading_the_notes_needs_parts_and_a_card(self, bar):
        from PySide6.QtCore import QSettings

        separated = self.collection(work={"analysed": set(), "chords": set(), "parts": {1, 2}}, notes={1})
        bar.show_songs(separated, [1, 2, 3], False)
        asked = said(bar.asked)
        bar.buttons[READ].click()
        assert READ in self.there(bar) and asked == [(READ, [2])] and "1 song with separated parts" in bar.buttons[READ].toolTip()
        QSettings().setValue("parts/runner", "processor")           # what the last songs were separated on
        bar.show_songs(separated, [1, 2, 3], False)
        assert READ not in self.there(bar)

    def test_each_is_for_the_songs_it_can_be_done_with(self, bar):
        asked = said(bar.asked)
        bar.show_songs(self.collection(better={1}), [1, 2, 3, 4], True)
        for kind in self.there(bar):
            bar.buttons[kind].click()
        assert asked == [(HEAR, [2, 3]), (SEPARATE, [1, 2, 3]), (DELETE, [1])]
        assert "2 songs whose chords" in bar.buttons[HEAR].toolTip() and "1 song:" in bar.buttons[DELETE].toolTip()

    @pytest.mark.parametrize("songs, picked, text", [
        ([1, 2], True, "<b>2 songs selected</b> (2 min)"), ([1, 2, 4], True, "<b>3 songs selected</b>, 2 in the library"),
        ([4], True, "<b>1 song selected</b>, not in the library"), ([1, 2, 3], False, "3 songs in the list (3 min)"), ([], False, "")])
    def test_which_songs_are_meant(self, bar, songs, picked, text):
        bar.show_songs(self.collection(), songs, picked)
        assert bar.text.text() == text

    def test_a_job_takes_their_place(self, app, bar):
        go = []
        bar.show_songs(self.collection(), [1], True)
        height = bar.height()
        bar.jobs.submit("Long", lambda _project, progress: [(progress("Working", 1, 3), time.sleep(0.01)) for _ in range(500) if not go])
        app.processEvents()
        assert self.there(bar) == [] and bar.progress.isVisible() and bar.progress.stage.text() in ("Long…", "Working")
        assert bar.height() == height
        go.append(1)
        wait(app, lambda: not bar.jobs.busy)
        assert self.there(bar) == [HEAR, SEPARATE, DELETE] and not bar.progress.isVisible()

    def test_made_while_a_job_runs(self, app, own):
        from hz441.gui.jobs import JobRunner
        from hz441.gui.work_bar import WorkBar

        jobs, go = JobRunner(own), []
        jobs.submit("Long", lambda *_: [time.sleep(0.01) for _ in range(500) if not go])
        w = WorkBar(jobs)
        w.show()
        assert w.progress.isVisible() and w.progress.stage.text() == "Long…" and not w.line.isVisible()
        go.append(1)
        wait(app, lambda: not jobs.busy)
        assert w.line.isVisible() and jobs.title == ""
        jobs.shutdown(), w.close(), shiboken6.delete(w)


# --- in the window ------------------------------------------------------------------------------------

@pytest.fixture
def window(app, worked, monkeypatch):
    """The Library window of the program. `window.main` is the program, `window.asked` what was asked, `window.give` the answer."""
    from PySide6.QtWidgets import QMessageBox

    from hz441.gui import song_work
    from hz441.gui.app import MainWindow
    from hz441.gui.library_panel import LibraryPanel

    main = MainWindow(worked)
    main.show()
    main.show_library()
    w = main.library_window
    w.main, w.asked, w.give, w.dialogs = main, [], QMessageBox.StandardButton.Yes, []
    w.songs_panel = main.findChild(LibraryPanel)
    monkeypatch.setattr(QMessageBox, "question", lambda over, _title, text, *_: (w.asked.append((over, text)), w.give)[1])
    monkeypatch.setattr(song_work, "ask", lambda dialog: w.dialogs.append(dialog))

    def see():
        for _ in range(6):
            app.processEvents()
        wait(app, lambda: not main.jobs.busy, 50)
        for _ in range(6):
            app.processEvents()

    w.see = see
    pick(w.bar.view, "folder")
    see()
    yield w
    main.close()
    shiboken6.delete(main)


def app_of(_window):
    from PySide6.QtWidgets import QApplication

    return QApplication.instance()


def rows_of(window, *songs):
    """The rows of these songs."""
    return [row for row in every_row(window.model.rows) if row.song in songs]


class TestTheSelection:
    def test_all_that_is_listed_without_one(self, window, worked):
        assert window.work.text.text().startswith("5 songs in the list") and window.work._can[SEPARATE] == worked.ids
        window.show_songs("no chords")
        window.see()
        assert window.work._can[HEAR] == worked.ids[3:] and "2 songs in the list" in window.work.text.text()

    def test_a_click_on_a_row(self, app, window, worked):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        row = rows_of(window, worked.ids[2])[0]
        window.view.expandAll()
        rect = window.view.visualRect(window.model.at(row).siblingAtColumn(1))
        QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        window.see()
        assert "1 song selected" in window.work.text.text() and window.work._can[HEAR] == [worked.ids[2]] and not window.draft.waiting

    def test_a_group_and_a_song_in_it_count_once(self, window, worked):
        window.view._select([window.model.rows[0], *rows_of(window, worked.ids[0])])
        window.see()
        assert "5 songs selected" in window.work.text.text() and len(window.work._can[SEPARATE]) == 5

    def test_it_stays_when_the_songs_are_read_again(self, window, worked):
        """Otherwise the next button would be for all of them."""
        picked = rows_of(window, *worked.ids[1:3])
        window.view._select(picked)
        window.main.state.libraryChanged.emit()
        window.see()
        assert {r.song for r in window.view.selected_rows()} == set(worked.ids[1:3]) and "2 songs selected" in window.work.text.text()
        worked.choose([worked.ids[1]], False)               # it is no longer in the list
        window.show_songs("library")
        window.main.state.libraryChanged.emit()
        window.see()
        assert [r.song for r in window.view.selected_rows()] == [worked.ids[2]]

    def test_songs_with_one_name(self, app, window):
        """Are told apart by their number."""
        from hz441.collection import Row, placed

        a, b = Row("Intro", song=1), Row("Intro", song=2)
        window.model.set_rows(placed([a, b]), False)
        window.view.select_these({("/Intro", 2)})
        assert [r.song for r in window.view.selected_rows()] == [2]


class TestShownFromTheSongsPanel:
    @staticmethod
    def offered(monkeypatch, panel, index) -> dict:
        from hz441.gui import library_panel

        out = {}

        class Menu(library_panel.QMenu):
            def exec(self, *_):
                out.update({a.text(): a for a in self.actions()})

        monkeypatch.setattr(library_panel, "QMenu", Menu)
        panel._menu(panel.view.visualRect(index).center())
        return out

    def test_a_song(self, app, window, worked, monkeypatch):
        """Also when the window was searching for something else."""
        panel, song = window.songs_panel, worked.ids[3]
        window.bar.search.setText("nothing like it")
        window._list()
        pick(panel.group_box, "list")
        window.main.raise_()
        self.offered(monkeypatch, panel, panel.proxy.mapFromSource(panel._items[song][0].index()))["Show in the Library window"].trigger()
        window.see()
        assert [r.song for r in window.view.selected_rows()] == [song] and not window.narrowed
        wait(app, lambda: not window.bar._typed.isActive())
        window.see()
        assert [r.song for r in window.view.selected_rows()] == [song]

    def test_a_group(self, window, worked, monkeypatch):
        panel = window.songs_panel
        pick(panel.group_box, "decade")
        self.offered(monkeypatch, panel, panel.proxy.index(0, 0))["Show them in the Library window"].trigger()
        window.see()
        assert {s for r in window.view.selected_rows() for s in r.songs} == set(panel._songs_under(panel.proxy.index(0, 0)))

    def test_the_rows_that_hold_them_and_no_others(self, window, worked):
        window.go_to(worked.ids)
        assert window.view.selected_rows() == [window.model.rows[0]]
        window.go_to(worked.ids[1:3])
        assert {r.song for r in window.view.selected_rows()} == set(worked.ids[1:3])

    def test_songs_in_several_groups(self, app):
        """Every group that holds one is opened, and the first is in sight."""
        from hz441.collection import Draft, rows
        from hz441.gui.collection_view import CollectionModel, CollectionView

        songs = {i: Track(i, f"/m/{i // 10}/{i % 10}.flac", f"Song {i}", None, None, duration=60.0) for i in range(10, 100)}
        collection = Collection(songs, {i: [t.path] for i, t in songs.items()}, ["/m"])
        model = CollectionModel(Draft(collection))
        view = CollectionView(model)
        view.resize(700, 300)
        view.show()
        model.set_rows(rows("folder", collection, list(songs)), True)
        view.go_to({73, 84, 85, 87})
        app.processEvents()
        folders = model.rows[0].rows
        assert [f.name for f in folders if view.isExpanded(model.at(f))] == ["7", "8"] and view.isExpanded(model.at(model.rows[0]))
        assert {r.song for r in view.selected_rows()} == {73, 84, 85, 87}
        assert view.viewport().rect().contains(view.visualRect(model.at(folders[6].rows[3])))
        view.close()
        shiboken6.delete(view), shiboken6.delete(model)

    def test_what_the_main_window_marks(self, window, worked):
        """The songs checked in Songs, and those of the selection, are lists of their own."""
        shown = [window.bar.show_box.itemData(i) for i in range(window.bar.show_box.count())]
        window.main.state.set_shown([])
        window.see()
        assert shown == [key for key in SHOW if key not in MARKED] and window.bar.show_box.findData("checked") < 0
        window.main.state.set_shown(worked.ids[:2])
        window.see()
        pick(window.bar.show_box, "checked")
        window.see()
        assert window._songs == worked.ids[:2] and "Checked in Songs  (2)" == window.bar.show_box.currentText()
        window.main.state.set_shown(worked.ids[:3])
        window.see()
        assert window._songs == worked.ids[:3]
        window.main.state.set_shown([])
        window.see()
        assert window.bar.show_box.currentData() == "all" and len(window._songs) == 5

    def test_the_current_selection(self, window, worked):
        sel = worked.library.add_selection("mine", "manual")
        worked.library.add_to_selection(sel, worked.ids[1:3])
        window.main.state.set_selection(sel)
        window.see()
        pick(window.bar.show_box, "selection")
        assert set(window._songs) == set(worked.ids[1:3])


class TestWhatIsSaid:
    def test_of_a_song(self, window, worked):
        tip = window.model._tip
        rows = [rows_of(window, t)[0] for t in worked.ids]
        assert [tip(r, CHORDS)[:20] for r in rows[:3]] == ["Heard by BTC and Tsu"] * 2 + ["Heard the quick way,"]
        assert tip(rows[0], PARTS) == "Drums, bass, voice and the rest" and tip(rows[1], PARTS) == tip(rows[1], "name")
        assert tip(rows[0], ANALYSED) == "Analysed"

    def test_of_a_song_with_instruments(self, window, worked, monkeypatch):
        window.draft.collection.instruments.add(worked.ids[0])
        window.draft.collection.voices.add(worked.ids[0])
        monkeypatch.setattr(window.model, "_instruments", lambda song: ("piano", "electric guitar") if song == worked.ids[0] else ())
        assert window.model._tip(rows_of(window, worked.ids[0])[0], PARTS).endswith("and of the rest: piano, electric guitar")
        monkeypatch.setattr(window.model, "_voices", lambda song: SINGERS)
        assert window.model._tip(rows_of(window, worked.ids[0])[0], PARTS).endswith("electric guitar. It has backing voices")
        window.draft.collection.voices.clear()
        assert window.model._tip(rows_of(window, worked.ids[0])[0], PARTS).endswith("guitar. Backing voices have not been looked for yet")

    def test_of_a_group(self, window, worked):
        top, tip = window.model.rows[0], window.model._tip
        assert tip(top, CHORDS) == "3 of the 5 in the library, 2 heard by both networks" and tip(top, PARTS) == "2 of the 5 in the library"
        window.draft.collection.instruments.update((worked.ids[0], worked.ids[3]))
        assert tip(top, PARTS) == "2 of the 5 in the library, all into instruments too"

    def test_whose_notes_have_been_read(self, window, worked):
        tip, (first, other), top = window.model._tip, [rows_of(window, worked.ids[i])[0] for i in (0, 3)], window.model.rows[0]
        window.draft.collection.notes.add(worked.ids[0])
        assert "notes" in tip(first, PARTS) and "notes" not in tip(other, PARTS) and "1 " in tip(top, PARTS)
        window.draft.collection.notes.add(worked.ids[3])
        assert tip(top, PARTS).startswith("2 of the 5 in the library") and "all" in tip(top, PARTS)

    def test_a_song_that_cannot_be_analysed(self, window, worked):
        song = worked.ids[1]
        worked.library.record_features(song, worked.cfg.key, status="error", error="the file is damaged")
        window.read()
        row = rows_of(window, song)[0]
        assert window.model.status(row) == "cannot be analysed" and "the file is damaged" in window.model._tip(row, ANALYSED)
        assert window.work._can[AGAIN] == [song]
        window.draft.choose([song], False)
        window.apply()
        assert window.model.status(rows_of(window, song)[0]) == "set aside"      # nobody asks for it now

    def test_a_song_that_another_version_analysed(self, window, worked):
        window.draft.collection.older.add(worked.ids[0])
        tips = [window.model._tip(rows_of(window, t)[0], ANALYSED) for t in worked.ids[:2]]
        assert tips == ["Analysed, with another version of librosa than the songs since", "Analysed"]


class TestTheJobs:
    def test_analysing_again(self, window, worked, monkeypatch):
        """Asks first, and says how long it takes; then the songs that were given, and no others."""
        from PySide6.QtWidgets import QMessageBox

        done = []
        monkeypatch.setattr(type(worked), "extract", lambda _p, again=False, progress=None: (done.append(again), (1, 0))[1])
        window.give = QMessageBox.StandardButton.No
        window.main.work.do(AGAIN, worked.ids[:1], window)
        window.see()
        assert not done and window.asked[0][0] is window and "Analyse this song again? It takes about 1 s" in window.asked[0][1]
        window.give = QMessageBox.StandardButton.Yes
        window.main.work.do(AGAIN, worked.ids[:2], window)
        window.see()
        assert done == [worked.ids[:2]] and "these 2 songs" in window.asked[1][1] and "1 analysed" in window.main.statusBar().currentMessage()

    def test_deleting(self, window, networks, monkeypatch):
        from hz441.gui import song_work

        p = networks
        changed = [said(s) for s in (window.main.state.partsChanged, window.main.state.chordsHeard, window.main.work.changed)]

        def answer(dialog):
            window.dialogs.append(dialog)
            if window.asked:
                dialog.boxes["work", PARTS].click(), dialog.boxes["network", CHORDS].click()
                return 1
            return 0

        monkeypatch.setattr(song_work, "ask", answer)
        window.view._select(rows_of(window, p.ids[0], p.ids[1]))
        window.see()
        window.work.buttons[DELETE].click()
        assert not window.main.jobs.busy and window.dialogs[0].parent() is window
        window.asked.append(1)
        window.work.buttons[DELETE].click()
        window.see()
        assert p.parts.ids() == {p.ids[3]} and p.heard.ids("btc") == set(p.ids[:3]) and p.networks() == {PARTS: 3000}
        freed = window.dialogs[-1].freed
        assert freed > 1000 and window.main.statusBar().currentMessage() == f"Deleted: {size_text(freed)} freed" and [len(c) for c in changed] == [1, 0, 0]
        assert window.model.count(rows_of(window, p.ids[0])[0]).done[PARTS] == 0          # and the window shows it

    def test_reading_the_notes(self, window, worked, monkeypatch):
        """From the button to the notes, what could not be read said, and the window without what has been done."""
        from hz441.gui import notes_dialog, song_work
        from hz441.parts.run import Outcome, Runner

        good, bad = worked.ids[0], worked.ids[3]
        card, told, given, speeds = Runner("card", "A card"), said(window.main.state.notesHeard), [], []
        monkeypatch.setattr(notes_dialog, "remember_speed", lambda runner, music, seconds: speeds.append((runner, music, seconds)))
        monkeypatch.setattr("hz441.gui.runners.look_for_runners", lambda python, what: ([card], ""))

        def hear(project, songs, runner, progress):
            given.append((songs, runner))
            if good in songs:
                project.parts.save_played(good, {})
            return Outcome(done=[t for t in songs if t == good], failed=[(t, "no sound") for t in songs if t == bad])

        def answer(dialog):
            window.dialogs.append(dialog)
            if len(window.dialogs) == 1 or not isinstance(dialog, notes_dialog.NotesDialog):
                return 0
            wait(app_of(window), dialog.start.isEnabled)
            dialog.start.click()
            return 1

        monkeypatch.setattr(type(worked), "hear_notes", hear)
        monkeypatch.setattr(song_work, "ask", answer)
        window.work.buttons[READ].click()
        assert not window.main.jobs.busy and window.dialogs[0].parent() is window           # (it was not accepted)
        window.work.buttons[READ].click()
        window.see()
        assert given == [([good, bad], card)] and len(told) == 1 and window.work._can[READ] == [bad]
        assert "Notes read in the parts of 1 song; 1 could not be" in window.main.statusBar().currentMessage()
        assert window.dialogs[-1].windowTitle() == "Files that could not be read (1)"
        (runner, music, seconds), = speeds
        assert runner == card and music == pytest.approx(worked.tracks()[good].duration) and 0 < seconds < 60
        window.work.buttons[READ].click()                                                   # now only the one that fails
        window.see()
        assert given[1:] == [([bad], card)] and len(told) == 1

    def test_forgetting(self, window, worked):
        """Only what is not found, whatever is selected."""
        song = worked.ids[4]
        Path(worked.tracks()[song].path).unlink()
        worked.scan()
        window.main._after_change()
        window.see()
        assert window.work._can[FORGET] == [song]
        window.work.buttons[FORGET].click()
        window.see()
        assert "Forget 1 song?" in window.asked[0][1] and song not in worked.tracks() and len(worked.library.collection()) == 4
        assert not window.work.buttons[FORGET].isVisible()

    def test_one_thing_at_a_time(self, window, worked, monkeypatch):
        with monkeypatch.context() as busy:
            busy.setattr(type(window.main.jobs), "busy", property(lambda _jobs: True))
            window.main.work.do(DELETE, worked.ids, window)
        assert not window.dialogs and "once the work" in window.main.statusBar().currentMessage()
        window.main.work.do(DELETE, [], window)
        assert not window.dialogs

    def test_the_old_entries_of_the_menu_are_gone(self, window):
        texts = [a.text().replace("&", "") for m in window.main.menuBar().actions() for a in m.menu().actions()]
        assert "Library…" in texts and not any("parts" in t or "chords" in t for t in texts)


@pytest.mark.reads_notes
class TestTheNotesOfTheParts:
    """They are read by themselves, for the songs whose parts lack them."""

    @pytest.fixture
    def work(self, app, own, monkeypatch):
        """`lacking` are the songs that lack them, `result` is what reading them gives, `told` counts how often pictures were told."""
        from PySide6.QtWidgets import QWidget

        from hz441 import Project
        from hz441.gui.jobs import JobRunner
        from hz441.gui.song_work import SongWork
        from hz441.gui.state import AppState

        window = QWidget()
        state = AppState(own)
        work = SongWork(state, JobRunner(own, window), window)
        work.lacking, work.result, work.told = [1, 2], ([1, 2], []), []
        monkeypatch.setattr(Project, "parts_unread", lambda _self: work.lacking)
        monkeypatch.setattr(Project, "read_parts", lambda _self, _progress: work.result)
        state.partNotesRead.connect(lambda: work.told.append(True))
        work.read = lambda: (work.read_parts(), wait(app, lambda: not work.jobs.busy))
        yield work
        shiboken6.delete(window)

    @pytest.mark.parametrize("result, told, words", [
        (([1, 2], []), 1, "Notes read from the parts of 2 songs"),
        (([1], [(2, "no sound")]), 1, "Notes read from the parts of 1 song; 1 could not be: no sound"),
        (([], [(1, "no sound"), (2, "too short")]), 0, "Notes read from the parts of 0 songs; 2 could not be: no sound")])
    def test_what_is_said(self, work, result, told, words):
        heard = []
        work.said.connect(heard.append)
        work.result = result
        work.read()
        assert heard == [words] and len(work.told) == told

    def test_nothing_to_read(self, work):
        work.lacking = []
        work.read_parts()
        assert not work.jobs.busy and work.told == []


@pytest.mark.reads_notes
def test_when_the_notes_are_read(app, own, monkeypatch):
    """When 441Hz opens, and after an update, which may have analysed songs again."""
    from hz441.gui.app import MainWindow
    from hz441.gui.song_work import SongWork

    asked = []
    monkeypatch.setattr(SongWork, "read_parts", lambda self: asked.append(self))
    main = MainWindow(own)
    try:
        wait(app, lambda: asked and not main.jobs.busy)
        assert asked == [main.work]
        main._library_updated({"new": [], "fitted": []})
        assert asked == [main.work] * 2
    finally:
        main.close()
        shiboken6.delete(main)
