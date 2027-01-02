"""Songs that are new: the look when 441Hz opens and what it says, what songs get when they join the library, and what is dropped on a
window. Which songs a drop means is in `test_dropped.py`."""

import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import shiboken6

from helpers import every_row, SR, pick, said, tone_song, wait
from hz441.collection import CHORDS, INSTRUMENTS, NOTES, PARTS, Collection
from hz441.library import Track
from hz441.look import ScanResult
from hz441.parts import engines
from hz441.parts.run import Outcome, Runner
from kept import save_parts
from music_folder import write

CARD, CPU = Runner(engines.CARD, "A card", "/there/python"), Runner("processor", "This one", sys.executable)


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


def networks(project, instruments=True) -> None:
    """All of them are there, as far as their size says."""
    from hz441.chords.models import BTC, TSUMUGI
    from hz441.notes.models import DETTATO

    project.model_dir.mkdir(exist_ok=True)
    for file in {BTC, TSUMUGI, DETTATO, *engines.files(CARD.kind, instruments), *engines.files(CPU.kind, False)}:
        with open(project.model_dir / file.name, "wb") as f:
            f.truncate(file.size)


def chosen_before(chords="better", runner=CARD) -> None:
    """The dialogs were answered so the last time."""
    from PySide6.QtCore import QSettings

    from hz441.gui import chords_dialog, notes_dialog, parts_dialog

    s = QSettings()
    s.setValue(chords_dialog.LEVEL_KEY, chords)
    for key in (chords_dialog.RUNNER_KEY, parts_dialog.RUNNER_KEY, notes_dialog.RUNNER_KEY):
        for part, value in (("", runner.kind), ("-label", runner.label), ("-python", runner.python)):
            s.setValue(key + part, value)


# --- who has joined ----------------------------------------------------------------------------------

class TestJoining:
    @staticmethod
    def waiting(p) -> tuple:
        return p.library.joined(CHORDS), p.library.joined(PARTS)

    def test_new_songs_wait(self, own, tmp_path):
        """Those that a ticked folder puts in the library, until they are seen to."""
        for work in (CHORDS, PARTS):
            own.library.seen_to(work, own.tracks())
        assert self.waiting(own) == ([], [])
        write(tmp_path / "music" / "new.flac", 1)
        song, = own.scan().new
        assert self.waiting(own) == ([song], [song]) and own.joined(CHORDS) == []           # (not analysed yet)
        own.library.record_features(song, own.cfg.key, status="ok")
        assert own.joined(CHORDS) == [song]
        own.library.seen_to(CHORDS, [song])
        assert self.waiting(own) == ([], [song])
        Path(own.tracks()[song].path).unlink()
        own.scan()
        assert own.joined(PARTS) == []

    def test_songs_that_come_by_a_tick(self, own):
        a, b, *_ = own.analysed_ids()
        own.library.seen_to(PARTS, own.tracks()), own.library.seen_to(CHORDS, own.tracks())
        own.choose([a, b])                                      # they are in it already
        assert self.waiting(own) == ([], [])
        own.choose([a, b], False)
        own.choose([a])
        assert self.waiting(own) == ([a], [a])
        own.choose([a], False)
        assert self.waiting(own) == ([], [])
        own.choose_folder(own.sources()[0])
        assert self.waiting(own) == ([a, b], [a, b])
        own.forget([a])
        assert self.waiting(own) == ([b], [b])

    def test_what_a_look_calls_new(self, own, tmp_path):
        """Also what is only listed; not what has moved, nor a song that nobody will miss."""
        own.choose_folder(own.sources()[0], False)
        write(tmp_path / "music" / "x" / "listed.flac", 1)
        shutil.move(own.tracks()[own.analysed_ids()[0]].path if own.analysed_ids() else tmp_path / "music" / "low.wav",
                    tmp_path / "music" / "moved.wav")
        look = own.scan()
        assert [t.path for t in own.library.collection() if t.id in look.new] == [str(tmp_path / "music" / "x" / "listed.flac")]
        assert own.scan().new == []


class TestWhatMostOfTheLibraryHas:
    def test_half_of_it(self, own):
        ids = own.analysed_ids()
        for work in (CHORDS, PARTS):
            own.library.seen_to(work, ids)
        assert own.usual_work() == set()
        for t in ids[:3]:
            own.heard.save(t, "btc", np.zeros((3, 121)), 0.0, 10.0)
        x = np.zeros((2, 4000))
        for t in ids[:2]:
            save_parts(own.parts, t, np.stack([x] * 4), x)
        assert own.usual_work() == {CHORDS}

    def test_songs_that_have_just_joined_do_not_count(self, own):
        ids = own.analysed_ids()
        own.library.seen_to(CHORDS, ids)
        own.heard.save(ids[0], "btc", np.zeros((3, 121)), 0.0, 10.0)
        own.choose(ids[1:], False), own.choose(ids[1:])
        assert own.usual_work() == {CHORDS}

    def test_an_empty_library(self, own):
        own.choose(own.analysed_ids(), False)
        assert own.usual_work() == set()


# --- the ticks -----------------------------------------------------------------------------------------

class TestTheTicks:
    @pytest.fixture
    def ticks(self, app, own):
        from hz441.gui.new_songs import NewSongs

        w = NewSongs()
        w.project = own
        w.read(own)
        w.show()
        yield w
        w.close()
        shiboken6.delete(w)

    @staticmethod
    def shown(w) -> dict:
        return {kind: box.isChecked() for kind, box in w.boxes.items() if box.isVisible()}

    def test_at_first(self, ticks, own, monkeypatch):
        """Nothing; or, if the rest of the library has it, that."""
        assert self.shown(ticks) == {CHORDS: False, PARTS: False} and ticks.kinds == set() and not ticks.alone.isChecked()
        monkeypatch.setattr(type(own), "usual_work", lambda _: {CHORDS, PARTS, INSTRUMENTS})
        told = said(ticks.changed)
        ticks.read(own)
        assert self.shown(ticks) == {CHORDS: True, PARTS: True, INSTRUMENTS: True, NOTES: False} and ticks.kinds == {CHORDS, PARTS, INSTRUMENTS}
        monkeypatch.setattr(type(own), "usual_work", lambda _: set())
        ticks.read(own)
        assert ticks.kinds == set() and told == []          # (it was shown so, and not chosen)

    def test_starting_by_itself_needs_the_look(self, ticks, own):
        from PySide6.QtCore import QSettings

        assert ticks.alone.isVisible()
        QSettings().setValue("library/look", False)
        ticks.read(own)
        assert not ticks.alone.isVisible()

    def test_what_is_ticked_is_kept(self, ticks, own, monkeypatch):
        from hz441.gui.new_songs import NewSongs, starts_alone, wanted

        told = said(ticks.changed)
        ticks.boxes[PARTS].click(), ticks.alone.click()
        assert len(told) == 1 and wanted(own) == {PARTS} and starts_alone()
        monkeypatch.setattr(type(own), "usual_work", lambda _: {CHORDS, PARTS})
        ticks.boxes[PARTS].click()
        assert wanted(own) == {CHORDS}                      # one that has never been touched goes by the library
        other = NewSongs()
        other.read(own)
        assert other.kinds == {CHORDS} and other.alone.isChecked()
        shiboken6.delete(other)

    @pytest.mark.parametrize("kind", [INSTRUMENTS, NOTES])
    def test_what_is_part_of_the_parts(self, ticks, own, kind):
        """Hidden without them, and then it does nothing."""
        from hz441.gui.new_songs import wanted

        ticks.boxes[PARTS].click()
        assert self.shown(ticks) == {CHORDS: False, PARTS: True, INSTRUMENTS: False, NOTES: False}
        ticks.boxes[kind].click()
        assert ticks.kinds == wanted(own) == {PARTS, kind}
        ticks.boxes[PARTS].click()
        assert self.shown(ticks) == {CHORDS: False, PARTS: False} and ticks.kinds == wanted(own) == set()
        ticks.boxes[PARTS].click()
        assert ticks.kinds == {PARTS, kind}

    def test_only_the_parts_on_a_processor(self, ticks, own):
        from hz441.gui.new_songs import wanted

        ticks.boxes[PARTS].click(), ticks.boxes[INSTRUMENTS].click(), ticks.boxes[NOTES].click()
        chosen_before(runner=CPU)
        ticks.read(own)
        assert self.shown(ticks) == {CHORDS: False, PARTS: True} and ticks.kinds == wanted(own) == {PARTS}

    # --- what they cost ---

    @staticmethod
    def collection() -> Collection:
        """Songs 1 to 4, of 100 s each. 2 has been heard quickly, 3 by both, 3 has parts, and 4 is not found."""
        songs = {i: Track(i, f"/m/{i}", "", None, None, duration=100.0, found=i != 4) for i in range(1, 5)}
        return Collection(songs, {}, work={"analysed": set(), "chords": {2, 3}, "parts": {3}}, better={3})

    def test_nothing(self, ticks, own):
        assert ticks.cost(self.collection(), [1, 2], own.model_dir) == ("", 0)
        ticks.boxes[CHORDS].click()
        assert ticks.cost(self.collection(), [3, 4], own.model_dir) == ("", 0) and ticks.cost(self.collection(), [], own.model_dir) == ("", 0)
        ticks.boxes[PARTS].click()                  # (without instruments, the four parts are all that a song needs)
        assert ticks.cost(self.collection(), [3, 4], own.model_dir) == ("", 0)

    def test_before_anything_was_chosen(self, ticks, own):
        ticks.boxes[CHORDS].click(), ticks.boxes[PARTS].click()
        text, size = ticks.cost(self.collection(), [1, 2, 3, 4], own.model_dir)
        assert text == "chords (how long that takes is not known yet) and their parts (how long that takes is not known yet)" and size > 1e6

    def test_as_the_last_time(self, ticks, own):
        from PySide6.QtCore import QSettings

        from hz441.gui import chords_dialog, parts_dialog, runners

        networks(own)
        chosen_before()
        ticks.boxes[CHORDS].click(), ticks.boxes[PARTS].click()
        s = QSettings()
        s.setValue("chords/speed/btc", 10.0), s.setValue(runners.runner_key(chords_dialog.SPEED_KEY, CARD), 5.0)
        s.setValue(runners.runner_key(parts_dialog.SPEED_KEY, CARD), 2.0)
        s.setValue(runners.runner_key(parts_dialog.INSTRUMENTS_SPEED_KEY, CARD), 1.0)
        text, size = ticks.cost(self.collection(), [1, 2, 3, 4], own.model_dir)
        assert text == "chords (about 50 s) and their parts (about 2 min)"          # BTC for 1; Tsumugi for 1 and 2; parts for both
        ticks.boxes[INSTRUMENTS].click()
        more, larger = ticks.cost(self.collection(), [1, 2, 3, 4], own.model_dir)
        assert more == "chords (about 50 s) and their parts and instruments (about 5 min)" and larger > size
        chosen_before(chords="quick")
        assert ticks.cost(self.collection(), [1, 2], own.model_dir)[0].startswith("chords (about 10 s)")


    def test_their_notes(self, ticks, own):
        """Also of the song that has parts already; not of the one in which they have been read."""
        from PySide6.QtCore import QSettings

        from hz441.gui import notes_dialog, runners

        ticks.boxes[PARTS].click(), ticks.boxes[NOTES].click()
        collection = self.collection()
        collection.notes.add(1)
        text, size = ticks.cost(collection, [1, 3], own.model_dir)
        assert text.endswith(" and their notes (how long that takes is not known yet)") and size > 1e6
        networks(own), chosen_before()
        QSettings().setValue(runners.runner_key(notes_dialog.SPEED_KEY, CARD), 5.0)
        collection.work["parts"].add(1)
        assert ticks.cost(collection, [1, 3], own.model_dir)[0].endswith("notes (about 20 s)")


# --- what they get -----------------------------------------------------------------------------------------

@pytest.fixture
def program(app, own, monkeypatch):
    """The window of the program, without the look when it opens; `w.jobs_done` has (network or "parts", songs, …) of what ran, and
    `w.dialogs` what was asked."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox

    from hz441 import Project
    from hz441.gui import library_window, song_work
    from hz441.gui.app import MainWindow

    ran = []

    def outcome(kind, ids, *more):
        ran.append((kind, list(ids), *more))
        return Outcome(done=list(ids))

    monkeypatch.setattr(Project, "hear_btc", lambda self, ids, progress: outcome("btc", ids))
    monkeypatch.setattr(Project, "hear_tsumugi", lambda self, ids, runner, progress: outcome("tsumugi", ids, runner))
    monkeypatch.setattr(Project, "separate", lambda self, ids, runner, progress, instruments: outcome("parts", ids, runner, instruments))
    monkeypatch.setattr(Project, "hear_notes", lambda self, ids, runner, progress: outcome("notes", ids, runner))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    for work in (CHORDS, PARTS, NOTES):
        own.library.seen_to(work, own.tracks())
    QSettings().setValue("library/look", False)
    w = MainWindow(own)
    w.jobs_done, w.dialogs, w.answer = ran, [], 0
    for module in (song_work, library_window):
        monkeypatch.setattr(module, "ask", lambda dialog: (w.dialogs.append(dialog), w.answer)[1])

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


def tick(*kinds) -> None:
    from PySide6.QtCore import QSettings

    from hz441.gui.new_songs import KEYS

    for kind, key in KEYS.items():
        QSettings().setValue(key, kind in kinds)


class TestGiving:
    def test_as_the_last_time_without_asking(self, program, own):
        networks(own), chosen_before(), tick(CHORDS, PARTS, INSTRUMENTS)
        a, b, *_ = own.analysed_ids()
        own.heard.save(a, "btc", np.zeros((3, 121)), 0.0, 10.0)
        own.choose([a, b], False), own.choose([a, b])
        program.work.give()
        program.see()
        assert program.jobs_done == [("btc", [a, b]), ("tsumugi", [a, b], CARD), ("parts", [a, b], CARD, True)] and not program.dialogs
        assert own.library.joined(CHORDS) == own.library.joined(PARTS) == []
        program.work.give()                                                     # once
        program.see()
        assert len(program.jobs_done) == 3

    def test_only_what_is_ticked(self, program, own):
        networks(own), chosen_before("quick"), tick(CHORDS)
        a, *_ = own.analysed_ids()
        own.choose([a], False), own.choose([a])
        program.work.give()
        program.see()
        assert program.jobs_done == [("btc", [a])] and own.library.joined(PARTS) == []      # it does not get them later either

    def test_only_what_they_lack(self, program, own):
        networks(own), chosen_before("quick", CPU), tick(CHORDS, PARTS)
        a, b, *_ = own.analysed_ids()
        own.heard.save(a, "btc", np.zeros((3, 121)), 0.0, 10.0)
        x = np.zeros((2, 4000))
        save_parts(own.parts, b, np.stack([x] * 4), x)
        own.choose([a, b], False), own.choose([a, b])
        program.work.give()
        program.see()
        assert program.jobs_done == [("btc", [b]), ("parts", [a], CPU, False)]

    def test_what_was_cancelled_goes_on(self, program, own, monkeypatch):
        networks(own), chosen_before("quick"), tick(CHORDS, PARTS)
        a, *_ = own.analysed_ids()
        own.choose([a], False), own.choose([a])
        with monkeypatch.context() as slow:
            slow.setattr(type(own), "hear_btc", lambda self, ids, progress: [(progress("Hearing", 0, 0), time.sleep(0.01)) for _ in range(900)])
            program.work.give()
            program.jobs.cancel()
            program.see()
        assert program.jobs_done == [] and own.library.joined(CHORDS) == own.library.joined(PARTS) == [a]
        program.work.give()
        program.see()
        assert program.jobs_done == [("btc", [a]), ("parts", [a], CARD, False)]

    def test_it_is_asked_the_first_time(self, program, own):
        """How, and whether the networks may be downloaded. No is an answer too."""
        tick(CHORDS, PARTS, INSTRUMENTS)
        a, *_ = own.analysed_ids()
        own.choose([a], False), own.choose([a])
        program.work.give()
        program.see()
        chords, parts = program.dialogs
        assert "new songs" in chords.windowTitle() and "new songs" in parts.windowTitle() and parts._wanted
        assert program.jobs_done == [] and own.library.joined(CHORDS) == own.library.joined(PARTS) == []

    @pytest.mark.parametrize("lacks", ["networks", "what they ran on"])
    def test_it_is_asked_again(self, program, own, lacks):
        """If something has to be downloaded, or it is not known what they ran on."""
        from PySide6.QtCore import QSettings

        chosen_before(), tick(CHORDS, PARTS)
        if lacks == "what they ran on":
            networks(own)
            for key in ("chords/runner", "parts/runner"):
                QSettings().remove(key + "-label")
        a, *_ = own.analysed_ids()
        own.choose([a], False), own.choose([a])
        program.work.give()
        program.see()
        assert len(program.dialogs) == 2 and program.jobs_done == []

    def test_songs_that_could_not_be_done_are_not_tried_for_ever(self, program, own, monkeypatch):
        networks(own), chosen_before("quick"), tick(CHORDS, PARTS)
        a, *_ = own.analysed_ids()
        own.choose([a], False), own.choose([a])
        for name in ("hear_btc", "separate"):
            monkeypatch.setattr(type(own), name, lambda self, ids, *_: Outcome(failed=[(t, "no sound") for t in ids]))
        program.work.give()
        program.see()
        assert own.library.joined(CHORDS) == own.library.joined(PARTS) == [] and len(program.dialogs) == 2       # what failed is said

    def test_no_room(self, program, own, monkeypatch):
        """Nothing is started, and they go on waiting."""
        from types import SimpleNamespace

        from hz441.gui import song_work

        networks(own), chosen_before("quick"), tick(CHORDS, PARTS)
        a, *_ = own.analysed_ids()
        own.choose([a], False), own.choose([a])
        monkeypatch.setattr(song_work.shutil, "disk_usage", lambda _: SimpleNamespace(free=1000))
        told = said(program.work.said)
        program.work.give()
        assert not program.jobs.busy and len(told) == 2 and all("No room" in t for t in told) and own.library.joined(CHORDS) == [a]

    # --- the notes, which are read in the parts ---

    @pytest.fixture
    def separated(self, own):
        """Separates songs, as `Project.separate` would: at once."""
        def separate(*songs):
            x = np.zeros((2, 4000))
            for t in songs:
                save_parts(own.parts, t, np.stack([x] * 4), x)

        return separate

    @pytest.fixture
    def joined(self, own):
        """Two songs that have just joined the library."""
        a, b, *_ = own.analysed_ids()
        own.choose([a, b], False), own.choose([a, b])
        return a, b

    def test_their_notes_after_their_parts(self, program, own, joined, separated, monkeypatch):
        a, b = joined
        networks(own), chosen_before(), tick(PARTS, NOTES)
        separated(b)                                                            # (it has them already)
        ran = program.jobs_done
        monkeypatch.setattr(type(own), "separate", lambda self, ids, *_: (separated(*ids), ran.append(("parts", ids)), Outcome(done=ids))[2])
        program.work.give()
        assert own.library.joined(NOTES) == [a, b]
        program.see()
        assert ran == [("parts", [a]), ("notes", [a, b], CARD)] and not program.dialogs and own.library.joined(NOTES) == []

    def test_not_before_all_that_is_separated_is_there(self, program, own, joined, separated, monkeypatch):
        """The notes of a song that gets its instruments now would be lost with its old parts."""
        a, b = joined
        networks(own), chosen_before(), tick(PARTS, INSTRUMENTS, NOTES)
        separated(a, b)
        program.work.give()
        assert program.jobs.title == "Separating into parts"
        program.see()
        assert [(kind, ids) for kind, ids, *_ in program.jobs_done] == [("parts", [a, b]), ("notes", [a, b])]

    def test_notes_that_nobody_ticked(self, program, own, joined, separated):
        """They do not get them later either."""
        networks(own), chosen_before(), tick(CHORDS)
        separated(*joined)
        program.work.give()
        program.see()
        assert "notes" not in [kind for kind, *_ in program.jobs_done] and own.library.joined(NOTES) == []

    @pytest.mark.parametrize("answer, waiting", [(0, 0), (1, 2)])
    def test_the_first_time_it_is_asked_how_notes_are_read(self, program, own, joined, separated, monkeypatch, answer, waiting):
        """No is an answer too."""
        started = []
        tick(PARTS, NOTES)
        separated(*joined)
        own.library.seen_to(PARTS, joined)
        monkeypatch.setattr(type(program.work), "_read_notes", lambda _self, ids, runner: started.append(ids))
        program.answer = answer
        program.work.give()
        dialog, = program.dialogs
        assert dialog.windowTitle() == "Read the notes of the new songs" and dialog.track_ids == list(joined)
        assert started == [list(joined)] * answer and len(own.library.joined(NOTES)) == waiting

    def test_songs_whose_parts_cannot_be_had(self, program, own, joined, monkeypatch):
        """Nor do they wait for ever for their notes."""
        networks(own), chosen_before(), tick(PARTS, NOTES)
        monkeypatch.setattr(type(own), "separate", lambda self, ids, *_: Outcome(failed=[(t, "no sound") for t in ids]))
        program.work.give()
        program.see()
        assert own.library.joined(PARTS) == own.library.joined(NOTES) == [] and program.jobs_done == []

    def test_notes_that_could_not_be_read_are_not_tried_for_ever(self, program, own, joined, separated, monkeypatch):
        networks(own), chosen_before(), tick(PARTS, NOTES)
        separated(*joined)
        own.library.seen_to(PARTS, joined)
        monkeypatch.setattr(type(own), "hear_notes", lambda self, ids, *_: Outcome(failed=[(t, "no sound") for t in ids]))
        program.work.give()
        program.see()
        assert own.library.joined(NOTES) == [] and len(program.dialogs) == 1       # what failed is said

    def test_no_room_for_the_notes(self, program, own, joined, separated, monkeypatch):
        from types import SimpleNamespace

        from hz441.gui import song_work

        networks(own), chosen_before(), tick(PARTS, NOTES)
        separated(*joined)
        own.library.seen_to(PARTS, joined)
        monkeypatch.setattr(song_work.shutil, "disk_usage", lambda _: SimpleNamespace(free=1000))
        told = said(program.work.said)
        program.work.give()
        assert not program.jobs.busy and "No room for their notes" in told[0] and own.library.joined(NOTES) == list(joined)

    def test_after_ticks_are_applied(self, program, own):
        """Also when nothing has to be analysed; and the line says before what they will get."""
        networks(own), chosen_before("quick")
        a, b, *_ = own.analysed_ids()
        own.choose([a, b], False)
        program.show_library()
        w = program.library_window
        program.see()
        w.tick([r for r in every_row(w.model.rows) if r.song == a], True)
        assert "their" not in w.line.text.text()
        w.new.boxes[CHORDS].click()
        assert "back at once. After that, their chords (about 1 s)." in w.line.text.text()
        w.line.apply.click()
        program.see()
        assert program.jobs_done == [("btc", [a])]

    @pytest.mark.slow("the whole window")
    def test_after_an_update(self, program, own, tmp_path):
        import soundfile as sf

        networks(own), chosen_before("quick"), tick(PARTS)
        sf.write(tmp_path / "music" / "new.wav", tone_song([200, 300], seconds_each=4.0, seed=9), SR)
        program.update_library()
        program.see()
        new = max(own.tracks())
        assert program.jobs_done == [("parts", [new], CARD, False)] and program.news.text() == "1 new song"

    def test_the_songs_not_analysed_yet(self, program, own, tmp_path, monkeypatch):
        """The Library window has a button for them."""
        write(tmp_path / "music" / "new.wav", 1)
        song, = own.scan().new
        program._after_change()
        program.show_library()
        program.see()
        done = []
        monkeypatch.setattr(type(own), "extract", lambda _p, again=False, progress=None: (done.append(again), (1, 0))[1])
        program.library_window.work.buttons["analyse"].click()
        program.see()
        assert done == [[song]]


# --- the look when 441Hz opens ------------------------------------------------------------------------------

class TestNews:
    @pytest.fixture
    def news(self, app):
        from hz441.gui.news import News

        w = News()
        yield w
        shiboken6.delete(w)

    @staticmethod
    def songs(chosen=(), lost=()):
        return [Track(i, f"/m/{'x' if i > 5 else 'y'}/{i}", "", None, None, chosen=i in chosen, found=i not in lost) for i in range(1, 9)]

    def test_nothing(self, news):
        news.tell(ScanResult(), self.songs())
        assert news.isHidden()

    def test_what_was_found(self, news):
        news.tell(ScanResult(new=[1], lost=[2, 3, 4]), self.songs(lost=[2, 3, 4]))
        assert news.text() == "1 new song, 3 not found" and not news.isHidden() and "not in your library" in news.toolTip()
        news.tell(ScanResult(new=[5, 6, 7], lost=[]), self.songs(chosen=[5, 6], lost=[4]))       # two are there again
        assert news.text() == "4 new songs, 1 not found"
        assert "2 songs joined your library" in news.toolTip() and "2 songs only listed" in news.toolTip()
        news.tell(ScanResult(), self.songs(chosen=[1, 5, 6, 7])[:6])                            # one has been forgotten
        assert news.text() == "3 new songs" and "only listed" not in news.toolTip()

    def test_a_folder_that_is_away_is_said_once(self, news):
        news.tell(ScanResult(lost=[1, 6, 7, 8], away=["/m/x"]), self.songs(lost=[1, 6, 7, 8]))
        assert news.text() == "/m/x is not there, 1 not found" and "wait for it" in news.toolTip()

    def test_read(self, news):
        asked = said(news.asked)
        news.tell(ScanResult(new=[3, 1], lost=[2]), self.songs(lost=[2]))
        news.click()
        assert asked == [[1, 2, 3]] and news.isHidden()
        news.tell(ScanResult(), self.songs())
        assert news.isHidden()


class TestWhenItOpens:
    @pytest.fixture
    def opened(self, app, own, tmp_path, monkeypatch):
        """Opens the program with a new song in its ticked folder and one that is gone."""
        from PySide6.QtCore import QSettings

        from hz441.gui.app import MainWindow

        write(tmp_path / "music" / "new.wav", 1)
        os.unlink(tmp_path / "music" / "high.wav")
        made, updated = [], []
        monkeypatch.setattr(MainWindow, "update_library", lambda _w: updated.append(1))

        def opened(alone=False, look=True):
            QSettings().setValue("new/alone", alone), QSettings().setValue("library/look", look)
            w = MainWindow(own)
            made.append(w)
            w.updated = updated
            for _ in range(4):
                app.processEvents()
            wait(app, lambda: not w.jobs.busy)
            app.processEvents()
            return w

        yield opened
        for w in made:
            w.close()
            shiboken6.delete(w)

    @pytest.mark.slow("the whole window")
    def test_it_says_what_is_new(self, app, opened, own):
        w = opened()
        assert w.news.text() == "1 new song, 1 not found" and w.updated == [] and "1 to analyse" in w.summary.text()
        w.news.click()
        app.processEvents()
        window = w.library_window
        assert window.bar.show_box.currentData() == "news" and {Path(own.tracks()[t].path).stem for t in window._songs} == {"new", "high"}
        window.close()
        window.show()
        app.processEvents()
        assert window.bar.show_box.currentData() == "all" and window.bar.show_box.findData("news") < 0

    @pytest.mark.slow("the whole window")
    def test_it_starts_by_itself_if_asked_to(self, opened):
        assert opened(alone=True).updated == [1]

    @pytest.mark.slow("the whole window")
    def test_only_if_something_waits(self, opened, own):
        own.scan()
        own.choose([max(own.tracks())], False)
        for work in (CHORDS, PARTS):
            own.library.seen_to(work, own.tracks())
        assert opened(alone=True).updated == []
        tick(CHORDS)
        song = next(t for t in own.analysed_ids() if own.tracks()[t].found)
        own.choose([song], False), own.choose([song])                # analysed, but without its chords
        assert opened(alone=True).updated == [1]

    def test_it_does_not_look_if_not_asked_to(self, opened):
        w = opened(look=False)
        assert w.news.isHidden() and "to analyse" not in w.summary.text()

    def test_the_tick_for_it(self, app, own):
        from hz441.gui.music_folders import MusicFoldersDialog, looks_alone

        d = MusicFoldersDialog(own)
        assert looks_alone() and d.look.isChecked()
        d.look.click()
        assert not looks_alone()
        shiboken6.delete(d)

    def test_quitting_while_it_looks(self, app, own, monkeypatch):
        """Is not asked about."""
        from PySide6.QtWidgets import QMessageBox

        from hz441.gui.app import MainWindow

        asked = []
        monkeypatch.setattr(QMessageBox, "question", lambda *a: (asked.append(a), QMessageBox.StandardButton.No)[1])
        monkeypatch.setattr(type(own), "scan", lambda _p, progress: [(progress("Scanning", 0, 0), time.sleep(0.01)) for _ in range(900)])
        w = MainWindow(own)
        app.processEvents()
        assert w.jobs.busy
        assert w.close() and not asked
        shiboken6.delete(w)


# --- dropping -----------------------------------------------------------------------------------------------

def drop(widget, *paths) -> bool:
    """As from a file manager. Whether it was taken."""
    from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent
    from PySide6.QtWidgets import QApplication

    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(p)) if "://" not in str(p) else QUrl(p) for p in paths])
    action, button, key = Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    enter = QDragEnterEvent(QPoint(9, 9), action, data, button, key)
    enter.ignore()
    QApplication.sendEvent(widget, enter)
    if enter.isAccepted():
        QApplication.sendEvent(widget, QDropEvent(QPointF(9, 9), action, data, button, key))
    return enter.isAccepted()


class TestDrops:
    def test_the_whole_window_takes_them(self, app):
        from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

        from hz441.gui.drops import Drops

        w = QWidget()
        QVBoxLayout(w).addWidget(QLabel("inside"))
        got = said(Drops(w).dropped)
        assert drop(w, "/m/a b.mp3", "/m/c") and got == []          # (not while the other program waits)
        app.processEvents()
        assert got == [["/m/a b.mp3", "/m/c"]]
        assert not drop(w, "http://radio.org/live.mp3") and w.acceptDrops()
        shiboken6.delete(w)


class TestDroppedOnTheProgram:
    @pytest.fixture
    def music(self, program, own, tmp_path):
        """None of the songs is in the library but `low`; the folder `more` is new in it, and `away` is elsewhere."""
        own.choose_folder(own.sources()[0], False)
        own.choose([t.id for t in own.library.collection() if t.path.endswith("low.wav")])
        write(tmp_path / "music" / "more" / "x.flac", 1), write(tmp_path / "music" / "more" / "y.flac", 2)
        write(tmp_path / "away" / "z.flac", 3), write(tmp_path / "away" / "w.flac", 4)
        program._after_change()
        return Path(os.path.realpath(tmp_path))

    @staticmethod
    def names(program, songs) -> set:
        collection = program.library_window.draft.collection
        return {Path(collection.songs[t].path).stem for t in songs}

    def test_a_song_that_is_known(self, program, own, music):
        assert drop(program, music / "music" / "high.wav")
        program.see()
        w = program.library_window
        assert w.isVisible() and w.bar.show_box.currentData() == "dropped" and self.names(program, w._songs) == {"high"}
        assert self.names(program, w.draft.added) == {"high"} and w.line.apply.isEnabled() and not program.dialogs

    def test_a_folder(self, program, own, music):
        """With files that came since the last look. It is as ticked by hand: new files in it will join."""
        program.show_library()
        assert drop(program.library_window, music / "music" / "more")
        program.see()
        w = program.library_window
        assert self.names(program, w.draft.added) == self.names(program, w._songs) == {"x", "y"} and not program.dialogs
        assert w.draft.joins(str(music / "music" / "more")) and not w.draft.joins(str(music / "music"))
        w.line.undo.click()
        w.lookAsked.emit()                              # another look has nothing to do with it
        program.see()
        assert not w.draft.waiting

    def test_a_playlist(self, program, own, music):
        (music / "list.m3u").write_text(f"music/low.wav\n/other/computer/music/high.wav\nmusic/more/x.flac\ngone.mp3\n{music}/away/z.flac\n")
        self.answer(program, "Cancel")
        assert drop(program, music / "list.m3u")
        program.see()
        assert program.asked == ["1 file is in"] and not program.library_window.draft.waiting
        self.answer(program, "Add only the files")
        drop(program, music / "list.m3u")
        program.see()
        w = program.library_window
        assert self.names(program, w._songs) == {"low", "high", "x", "z"} and self.names(program, w.draft.added) == {"high", "x", "z"}
        assert own.sources() == sorted([str(music / "music"), str(music / "away" / "z.flac")])
        assert program.dialogs[-1].windowTitle() == "Files that could not be found (1)"

    def answer(self, program, name: str) -> None:
        """What is chosen where a dialog asks for the folders to add."""
        from hz441.gui import drops

        program.asked = []

        def ask(box):
            program.asked.append(box.text().split(" /")[0].split(" ~")[0])
            next(b for b in box.buttons() if b.text().replace("&", "") == name).click()

        drops.ask = ask

    @pytest.fixture(autouse=True)
    def _ask(self, monkeypatch):
        from hz441.gui import drops

        monkeypatch.setattr(drops, "ask", drops.ask)

    def test_a_folder_from_elsewhere(self, program, own, music):
        self.answer(program, "Add the folder")
        drop(program, music / "away")
        program.see()
        w = program.library_window
        assert program.asked == ["“away” is not in your music folders.<br><br>441Hz lists the songs of your music folders. What you dropped is "
                                 "ticked, and nothing else in them; and nothing is analysed until you press Apply."]
        assert own.sources() == [str(music / "away"), str(music / "music")] and self.names(program, w.draft.added) == {"w", "z"}
        assert w.draft.joins(str(music / "away")) and own.library.choices() == {}

    def test_a_file_from_elsewhere_with_its_folder(self, program, own, music):
        """Only the file is ticked."""
        self.answer(program, "Add the folder")
        drop(program, music / "away" / "z.flac")
        program.see()
        w = program.library_window
        assert own.sources() == [str(music / "away"), str(music / "music")]
        assert self.names(program, w.draft.added) == {"z"} == self.names(program, w._songs) and not w.draft.joins(str(music / "away"))

    def test_what_is_no_music(self, program, own, music):
        (music / "text.txt").touch()
        drop(program, music / "text.txt")
        program.see()
        assert program.dialogs[-1].windowTitle() == "Files that could not be found (1)" and not program.library_window.draft.waiting
        assert program.library_window.bar.show_box.currentData() == "all"

    def test_while_something_long_is_at_work(self, app, program, own, music):
        """What is known is listed at once. For the rest the folders have to be looked at, and that is said."""
        go = []
        program.jobs.submit("Long", lambda *_: [time.sleep(0.01) for _ in range(3000) if not go])
        drop(program, music / "music" / "high.wav")
        app.processEvents(), app.processEvents()
        w = program.library_window
        assert self.names(program, w._songs) == {"high"} and "listed as soon" not in program.statusBar().currentMessage()
        drop(program, music / "music" / "more")
        app.processEvents(), app.processEvents()
        assert self.names(program, w._songs) == {"high"} and "listed as soon" in program.statusBar().currentMessage()
        go.append(1)
        program.see()
        assert self.names(program, w._songs) == {"x", "y"}

    def test_the_line_below_does_not_jump(self, program, own, music):
        program.show_library()
        program.see()
        w = program.library_window
        two = w.line.text.minimumHeight()
        w.new.boxes[CHORDS].click()
        assert w.line.text.minimumHeight() > 1.4 * two
        w.new.boxes[CHORDS].click()
        assert w.line.text.minimumHeight() == two

    def test_ticks_that_wait_go_on_waiting(self, program, own, music):
        program.show_library()
        program.see()
        w = program.library_window
        w.tick([r for r in every_row(w.model.rows) if self.names(program, r.songs) == {"mixed"}], True)
        drop(w, music / "music" / "high.wav")
        program.see()
        assert self.names(program, w.draft.added) == {"mixed", "high"}
        w.bar.search.setText("something else")
        pick(w.bar.show_box, "library")
        drop(w, music / "music" / "quiet_intro.wav")
        program.see()
        assert self.names(program, w._songs) == {"quiet_intro"} and w.bar.text == ""


def test_folders_dropped_on_the_welcome(app, own, tmp_path, monkeypatch):
    from hz441.gui.first_start import FirstStart
    from hz441.gui.jobs import JobRunner

    write(tmp_path / "other" / "a.flac", 1)
    own.remove_source(own.sources()[0])
    jobs = JobRunner(own)
    d = FirstStart(own, jobs)
    assert drop(d, tmp_path / "other")
    app.processEvents()
    wait(app, lambda: not jobs.busy)
    app.processEvents()
    assert own.sources() == [os.path.realpath(tmp_path / "other")] and "1 song" in d.found.text()
    jobs.shutdown()
    shiboken6.delete(d)
