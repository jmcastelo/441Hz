"""Refit after every update, on or off: what the program does with new songs, what it says, and the button for a new fit."""

import sys

import pytest
import shiboken6

from helpers import wait
from hz441.collection import CHORDS, PARTS, Collection, Draft
from hz441.library import Track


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
def short(own):
    """The space *all* was fitted without `short.out`, a song that is back in the library since."""
    with own.library.db as db:
        db.execute("UPDATE selections SET standard = 'all'")
    own.out = own.analysed_ids()[2]
    own.choose([own.out], False)
    own.update_spaces()
    own.choose([own.out])
    for work in (CHORDS, PARTS):
        own.library.seen_to(work, own.tracks())
    return own


@pytest.fixture
def program(app, short, monkeypatch):
    """The window with *Refit after every update* on, which is not how it is at first."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox

    from hz441.gui import library_window
    from hz441.gui.app import MainWindow

    errors = []
    monkeypatch.setattr(library_window, "ask", lambda _dialog: 0)
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Discard)
    monkeypatch.setattr(sys, "excepthook", lambda _kind, exc, _trace: errors.append(repr(exc)))
    QSettings().setValue("library/look", False)
    QSettings().setValue("spaces/refit", True)
    w = MainWindow(short)

    def see():
        for _ in range(4):
            app.processEvents()
        wait(app, lambda: not w.jobs.busy, 50)
        for _ in range(4):
            app.processEvents()

    w.see = see
    w.show()
    see()
    yield w
    w.close()
    shiboken6.delete(w)
    assert not errors, errors


def placed(project) -> list:
    emb = project.load_embedding("all", whole=True)
    return [] if emb.placed is None else emb.track_ids[emb.placed].tolist()


class TestAfterAnalysis:
    def test_on(self, app, short):
        from hz441.gui.refits import bring_up_to_date, set_refits

        set_refits(True)
        assert bring_up_to_date(short) == {"fitted": ["All music/all"], "placed": 0} and placed(short) == []

    def test_off_as_at_first(self, app, short):
        from hz441.gui.refits import bring_up_to_date, refits

        assert not refits() and bring_up_to_date(short) == {"fitted": [], "placed": 1} and placed(short) == [short.out]
        assert bring_up_to_date(short) == {"fitted": [], "placed": 0}

    @pytest.mark.parametrize("on", [True, False])
    def test_one_selection(self, app, short, on):
        """It may be asked for one selection only: the others still wait."""
        from hz441.gui.refits import bring_up_to_date, set_refits

        set_refits(on)
        sel = short.library.add_selection("Two", "manual", track_ids=short.analysed_ids()[:2], standard="all")
        assert bring_up_to_date(short, sel=sel) == {"fitted": ["Two/all"], "placed": 0}
        assert short.dues()["all"].place == (short.out,)


class TestWhatItSays:
    @pytest.mark.parametrize("on,one,more", [(True, "the spaces are fitted again", "the spaces are fitted again"),
                                             (False, "it is placed in the spaces", "they are placed in the spaces")])
    def test_what_follows(self, app, tmp_path, on, one, more):
        from hz441.gui.draft_line import describe
        from hz441.gui.refits import set_refits, what_follows

        set_refits(on)
        assert (what_follows(1), what_follows(3), what_follows()) == (one, more, more)
        songs = {i: Track(i, f"/m/{i}.flac", None, None, str(i), None, 200.0, 44100, chosen=False) for i in (1, 2, 3)}
        for tick, words in (([1], one), ([1, 2], more)):
            draft = Draft(Collection(songs, ["/m"], {}, {}, work={"analysed": {3}, "chords": set(), "parts": set()}))
            draft.choose(tick, True)
            assert f"and then {words}." in describe(draft, 1e12)[0]

    def test_an_update(self):
        from hz441.gui.app import update_text

        assert update_text({"analysed": 3, "fitted": [], "placed": 3}) == "Library updated: 3 analysed, 3 placed in the spaces as they are"
        assert update_text({"analysed": 3, "fitted": ["a"], "placed": 0}) == "Library updated: 3 analysed, fitted a"

    def test_analysed_again(self, program, monkeypatch):
        from PySide6.QtWidgets import QMessageBox

        program.refits_action.trigger()
        asked = []
        monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a[2]) or QMessageBox.StandardButton.No)
        program.work.analyse_again([1], program)
        program.work.analyse_again([1, 2], program)
        assert "and then it is placed in the spaces." in asked[0] and "and then they are placed in the spaces." in asked[1]


class TestTheMenu:
    def test_it_is_kept(self, program):
        from hz441.gui.refits import refits

        assert program.refits_action.isChecked() and program.refits_action.isCheckable()
        for on in (False, True):
            program.refits_action.trigger()
            assert refits() == on == program.refits_action.isChecked()

    def test_what_is_due(self, program):
        """The status bar says what Update library would do."""
        assert " · to fit: all (Ctrl+U to update)" in program.summary.text()
        program.refits_action.trigger()
        assert " · to place songs in: all (Ctrl+U to update)" in program.summary.text()

    def test_both(self, program, short):
        """A space to fit, and one to place songs in; four of each are named."""
        with short.library.db as db:
            db.execute("UPDATE selections SET standard = 'five' WHERE id = 1")
        program.refits_action.trigger()
        assert (" analysed · to fit: harmony, timbre, spectrum, pitch and 3 more · to place songs in: all (Ctrl+U to update)"
                in program.summary.text())

    def test_the_library_window_says_the_same(self, program, short):
        with short.library.db as db:
            db.execute("DELETE FROM features WHERE track_id = ?", (short.out,))
        short.choose([short.out], False)
        program.show_library()
        program.see()
        window = program.library_window
        window.draft.choose([short.out], True)
        window.show_draft()
        assert "and then the spaces are fitted again." in window.line.text.text()
        program.refits_action.trigger()
        assert "and then it is placed in the spaces." in window.line.text.text()

    def test_an_update_places(self, program, short):
        program.refits_action.trigger()
        program.update_library()
        program.see()
        assert placed(short) == [short.out] and "1 placed in the spaces as they are" in program.statusBar().currentMessage()
        assert "Ctrl+U" not in program.summary.text() and len(program.state.embedding.track_ids) == 5      # and it is shown

    def test_an_update_refits(self, program, short):
        program.update_library()
        program.see()
        assert placed(short) == [] and "fitted All music/all" in program.statusBar().currentMessage()


class TestTheButton:
    def test_only_when_it_is_worth_it(self, program):
        button = program.refit_button
        assert button.isHidden()                                            # an update refits by itself
        program.refits_action.trigger()
        assert button.isVisible() and button.text() == "A refit is worth it" and " of All music" not in button.toolTip()
        program.update_library()
        program.see()
        assert button.isVisible()                                           # they are placed; it is still worth it
        program.refits_action.trigger()
        assert button.isHidden()

    def test_a_click_refits(self, program, short, monkeypatch):
        """And the states go on from those there were."""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        from hz441 import project

        monkeypatch.setattr(project, "fit_states", lambda *_a, **_k: pytest.fail("fitted from nothing"))
        program.refits_action.trigger()
        program.update_library()
        program.see()
        QTest.mouseClick(program.refit_button, Qt.MouseButton.LeftButton)
        assert program.jobs.busy and not program.refit_button.isEnabled()
        program.see()
        after = short.load_embedding("all", whole=True)
        assert program.refit_button.isHidden() and after.placed is None and len(after.track_ids) == 5

    def test_only_the_selections_that_need_it(self, program, short):
        """With several, it names them."""
        ids = short.analysed_ids()
        same = short.library.add_selection("Same", "manual", track_ids=ids[:2], standard="all")
        short.update_spaces(sel=same)
        program.refits_action.trigger()
        assert "the spaces of All music were fitted" in program.refit_button.toolTip()
        asked = []
        program.refit_button.asked.disconnect()
        program.refit_button.asked.connect(asked.append)
        program.refit_button.click()
        assert asked == [[1]]
