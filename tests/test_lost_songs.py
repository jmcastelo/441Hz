"""Songs that are not found, in the window: what can still be done with them, what says why the rest cannot, and forgetting them.
How they come to be lost and found: `test_look.py`."""

import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import shiboken6

from helpers import ids_by_label, said, songs_in
from hz441 import Project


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


def wait(app, until, seconds=20.0):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "did not happen"
        app.processEvents()
        time.sleep(0.002)


@pytest.fixture
def own(project, tmp_path):
    """The test library, copied with its music, so that files can be taken away. (`own.lose` does.)"""
    old = project.data_dir.parent
    for name in ("music", "data"):
        shutil.copytree(old / name, tmp_path / name)
    p = Project(tmp_path / "data")
    with p.library.db as db:
        for table in ("tracks", "files", "sources"):
            db.execute(f"UPDATE {table} SET path = replace(path, ?, ?)", (str(old.resolve()), str(tmp_path.resolve())))

    def lose(*names):
        """Songs by name. Returns their numbers."""
        lost = [t for t, track in p.tracks().items() if Path(track.path).stem in names]
        for t in lost:
            Path(p.tracks()[t].path).unlink()
        assert p.scan().lost == lost and len(lost) == len(names)
        return lost

    p.lose = lose
    yield p
    p.close()


# --- the player -------------------------------------------------------------------------------

class TestThePlayer:
    """Songs 1, 2 and 3, of which 2 is not there."""

    @pytest.fixture
    def player(self, app, stand_ins, tmp_path, monkeypatch):
        from hz441.gui.player import Player
        from hz441.gui.state import AppState

        monkeypatch.chdir(tmp_path)
        tracks = songs_in(tmp_path, 1, 2, 3)
        (tmp_path / "2.wav").unlink()
        parts = SimpleNamespace(ids=lambda: {2}, has=lambda tid, part: tid == 2, sound=lambda tid, part: f"{tid}-{part}.ogg")
        player = Player(AppState(SimpleNamespace(tracks=lambda: tracks, parts=parts)))
        player.why = said(player.unplayable)
        yield player
        player.shutdown()

    def test_says_why_and_plays_on(self, player):
        player.play_at(1, 5.0)
        player.play_at(2, 7.0)
        assert player.why == ["Song 2: its file is not there (2.wav)"]
        assert player.playing and player.loaded_track == 1 and player.file.what == "1.wav" and player.file.position == 5.0
        assert player.state.focus == 2                          # to look at
        player.play_at(3, 0.0)
        assert player.loaded_track == 3 and len(player.why) == 1

    def test_a_part_of_it_has_a_file_of_its_own(self, player):
        player.set_part("voice")
        player.play_at(2, 7.0)
        assert player.file.what == "2-voice.ogg" and player.playing and not player.why
        player.set_part("")
        assert not player.playing and len(player.why) == 1

    def test_it_is_not_made_ready(self, player, monkeypatch):
        monkeypatch.setattr(type(player.state), "focused_song", lambda state: state.focus)
        player.state.set_focus(2)
        assert player.loaded_track == -1 and not player.why     # (nobody has asked to hear it)
        player.state.set_focus(3)
        assert player.loaded_track == 3

    def test_a_tour_passes_it_by(self, player):
        told = said(player.state.tourChanged)
        player.play_excerpts([(1, 0.0, 1.0), (2, 0.0, 1.0), (3, 4.0, 5.0)], "tour")
        player.play_excerpts([], "tour")                        # (again: on to the next)
        assert player.loaded_track == 3 and player.file.position == 4.0 and not player.why
        assert told[-1] == ("tour", 2, 3, (3, 4.0, 5.0))

    def test_a_tour_of_nothing_else_says_why(self, player):
        player.play_excerpts([(2, 0.0, 1.0), (2, 3.0, 4.0)], "tour")
        assert not player.playing and len(player.why) == 1 and player._tour is None

    def test_a_file_that_is_back_plays_before_any_look(self, player):
        player.state.project.tracks()[2].found = False
        Path("2.wav").touch()
        player.play_at(2, 0.0)
        assert player.loaded_track == 2 and not player.why


# --- what is to be heard leaves them out --------------------------------------------------------------

class TestWhatIsHeard:
    @pytest.fixture
    def state(self, app, own):
        from hz441.gui.state import AppState

        state = AppState(own)
        state.load_embedding("all")
        state.ids = ids_by_label(own, state.embedding)
        yield state
        state.frames.shutdown()

    def test_the_songs_of_walks_and_shadows(self, state, own):
        from hz441.gui.space_pool import SpacePool

        chooser = SpacePool(state, "test", "a walk")
        assert chooser.playable_ids() is None                   # all of them
        own.lose("low")
        rest = [t for t in state.embedding.track_ids if t != state.ids["low"]]
        assert chooser.playable_ids() == rest and chooser.pool_ids() is None
        state.set_shown([state.ids["low"], state.ids["high"]])
        chooser.pool.setCurrentIndex(chooser.pool.findData("checked"))
        assert chooser.pool_ids() == [state.ids["low"], state.ids["high"]] and chooser.playable_ids() == [state.ids["high"]]

    def test_a_deck_says_why(self, state, own):
        from hz441.audition import DeckSpec
        from hz441.gui.audition_panel import AuditionPanel
        from hz441.gui.player import Player

        own.lose("low")
        player = Player(state)
        board = AuditionPanel(state, player)
        board.add_specs([DeckSpec(state.ids["low"], 1.0)])
        assert board.mixer.decks[0].error == "its file is not there"
        board.shutdown(), player.shutdown()

    def test_the_analysis_a_frame_at_a_time(self, app, state, own):
        """Says why, and tries again once the library has changed."""
        [low] = own.lose("low")
        failed = said(state.frames.failed)
        state.frames.get(low)
        wait(app, lambda: failed)
        assert failed == [(low, "its file is not there")] and state.frames.error(low)
        shutil.copy(own.tracks()[state.ids["high"]].path, own.tracks()[low].path)
        state.libraryChanged.emit()
        ready = said(state.frames.ready)
        state.frames.get(low)
        wait(app, lambda: ready)
        assert state.frames.error(low) is None

    def test_a_mix_needs_the_song_itself(self, state, own):
        import numpy as np

        from hz441.gui.mixer import Mixer
        from hz441.gui.player import Player
        from hz441.mix import SR

        low, x = state.ids["low"], np.random.default_rng(0).normal(0, 0.1, (2, SR))
        own.parts.save(low, [np.stack([x] * 4)], 4 * x, {})
        player = Player(state)
        mixer = Mixer(state, player)
        assert mixer.recipe(low) is not None
        own.lose("low")
        assert mixer.recipe(low) is None
        mixer.shutdown(), player.shutdown()


def test_a_recipe_finds_its_songs_by_their_sound():
    from hz441.walk import finder, song_data

    def track(path, sound):
        return SimpleNamespace(path=path, sound=sound, label=path)

    here = {1: track("/m/a.flac", "aa"), 2: track("/m/b.flac", None)}
    there = {1: track("/other/x.flac", "xx"), 2: track("/other/b.flac", "bb"), 7: track("/other/a.flac", "aa")}
    assert song_data(1, here) == {"track_id": 1, "path": "/m/a.flac", "sound": "aa", "label": "/m/a.flac"}
    find = finder(there)
    assert find(song_data(1, here)) == 7                        # under another number, in another place
    assert find(song_data(2, here)) == -1
    assert finder(here)(song_data(2, here)) == 2                # without a fingerprint: by its place


# --- in the window ----------------------------------------------------------------------------------------

@pytest.fixture
def window(app, own, monkeypatch):
    """The window on a library in which *low* is not found."""
    from hz441.gui.app import MainWindow

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda _kind, exc, _trace: errors.append(str(exc)))
    [low] = own.lose("low")
    w = MainWindow(own)
    w.show()
    for _ in range(20):
        app.processEvents()
    wait(app, lambda: not w.jobs.busy)
    w.low, w.songs = low, w.docking.docks["library"].widget()
    yield w
    w.close()
    shiboken6.delete(w)
    assert not errors, errors


@pytest.fixture
def asked(monkeypatch):
    """The questions asked, and the answer to give."""
    from PySide6.QtWidgets import QMessageBox

    asked = SimpleNamespace(texts=[], answer=QMessageBox.StandardButton.No)
    monkeypatch.setattr(QMessageBox, "question", lambda _parent, _title, text, *_: (asked.texts.append(text), asked.answer)[1])
    return asked


class TestTheSongsPanel:
    def menu(self, monkeypatch, panel, tid) -> dict:
        """What a right click on a song offers."""
        from hz441.gui import library_panel

        offered = {}

        class Menu(library_panel.QMenu):
            def exec(self, *_):
                offered.update({a.text(): a for a in self.actions()})

        monkeypatch.setattr(library_panel, "QMenu", Menu)
        panel.group_box.setCurrentIndex(panel.group_box.findData("list"))
        index = panel.proxy.mapFromSource(panel._items[tid][0].index())
        panel._menu(panel.view.visualRect(index).center())
        return offered

    def test_they_are_dimmed_and_say_why(self, window):
        lost, there = window.songs._items[window.low][0], next(i[0] for t, i in window.songs._items.items() if t != window.low)
        assert "Not found" in lost.toolTip() and "Not found" not in there.toolTip()
        assert lost.foreground().color() != there.foreground().color()
        assert lost.foreground().color() == window.songs.palette().color(window.songs.palette().ColorGroup.Disabled,
                                                                         window.songs.palette().ColorRole.Text)

    def test_their_menu(self, window, monkeypatch, asked):
        wanted = said(window.songs.forgetRequested)
        offered = self.menu(monkeypatch, window.songs, window.low)
        assert "Forget this song…" in offered and not any(text.startswith("Send to a deck") for text in offered)
        offered["Forget this song…"].trigger()
        assert wanted == [[window.low]] and len(asked.texts) == 1
        other = next(t for t in window.songs._items if t != window.low)
        offered = self.menu(monkeypatch, window.songs, other)
        assert "Forget this song…" not in offered and any(text.startswith("Send to a deck") for text in offered)
        offered["Forget every song that is not found (1)…"].trigger()
        assert wanted == [[window.low]] * 2 and window.low in window.project.tracks()

    def test_no_such_menu_when_all_are_found(self, app, project, monkeypatch):
        from hz441.gui.library_panel import LibraryPanel
        from hz441.gui.state import AppState

        state = AppState(project)
        panel = LibraryPanel(state)
        state.load_embedding("all")
        panel.show()
        app.processEvents()
        offered = self.menu(monkeypatch, panel, next(iter(panel._items)))
        assert offered and not any(text.startswith("Forget") for text in offered)
        panel.close()
        shiboken6.delete(panel)


class TestForgetting:
    def test_only_if_it_is_meant(self, app, window, asked):
        from PySide6.QtWidgets import QMessageBox

        p = window.project
        window.songs.forgetRequested.emit([window.low])
        assert asked.texts == ["Forget 1 song?\n\nIts analysis and chords will be deleted."] and not window.jobs.busy
        assert p.store.exists(window.low)
        asked.answer = QMessageBox.StandardButton.Yes
        window.songs.forgetRequested.emit([window.low])
        wait(app, lambda: not window.jobs.busy)
        assert window.low not in p.tracks() and not p.store.exists(window.low) and "not found" not in window.summary.text()
        assert window.low not in window.songs._items and "1 song forgotten" in window.statusBar().currentMessage()

    def test_not_while_something_else_is_at_work(self, window, asked, monkeypatch):
        with monkeypatch.context() as busy:                     # until here: a window at work does not close
            busy.setattr(type(window.jobs), "busy", property(lambda _jobs: True))
            window.songs.forgetRequested.emit([window.low])
        assert not asked.texts and "once the work" in window.statusBar().currentMessage()

    def test_the_question_names_the_parts(self, own):
        import numpy as np

        from hz441.gui.dialogs import forgetting

        ids = own.analysed_ids()
        x = np.random.default_rng(0).normal(0, 0.1, (2, 4000))
        own.parts.save(ids[0], [np.stack([x] * 4)], 4 * x, {})
        assert "the separated parts of 1 will be deleted. Separating" in forgetting(own, ids[:3])
        assert "Its analysis and chords, and the separated parts will be deleted" in forgetting(own, ids[:1])
        assert "separated" not in forgetting(own, ids[1:3])

    def test_removing_a_music_folder_asks_too(self, app, own, asked):
        from hz441.gui.dialogs import SourcesDialog

        dialog = SourcesDialog(own)
        dialog.list.setCurrentRow(0)
        dialog.remove.click()
        folder = own.sources()[0]
        assert asked.texts[0].startswith(f"Forget {folder} and its 5 songs?") and "not touched" in asked.texts[0]
        assert own.sources() == [folder] and len(own.tracks()) == 5
        dialog.close()
        shiboken6.delete(dialog)


class TestWhatIsSaid:
    def test_below(self, window):
        assert "5 tracks · 5 analysed · 1 not found" in window.summary.text() and "to analyse" not in window.summary.text()

    def test_when_a_song_is_asked_for(self, app, window):
        window.state.request_seek(window.low, 3.0)
        assert window.statusBar().currentMessage().startswith("low: its file is not there (")
        window.player.pause()

    def test_a_walk_does_not_start_there(self, app, window):
        walks = window.docking.docks["walks"].widget()
        walks.new_walk(start=(window.low, 2.0))
        assert "its file is not there" in walks.status.text() and not walks._planning

    def test_a_walk_that_was_saved_leaves_it_out(self, app, window, tmp_path):
        import json

        from hz441.walk import Walker, WalkOptions, to_recipe

        project, walks = window.project, window.docking.docks["walks"].widget()
        emb, tracks, o = project.load_embedding("all"), project.tracks(), WalkOptions(piece=2.0, plan_ahead=0)
        walk = Walker(emb, tracks, project.walk_blocks(emb)).start(emb.rows(window.low).start, o)
        walk.more(30.0)
        songs = {p.track_id for p in walk.plan.pieces}
        assert window.low in songs and len(songs) > 1
        (tmp_path / "walk.json").write_text(json.dumps(to_recipe(walk.plan, o, tracks, space="all", pool="all")))
        walks.load_recipe(tmp_path / "walk.json")
        assert "left out, not found: low" in walks.status.text()
        wait(app, lambda: walks.walk is not None)
        assert {p.track_id for p in walks.walk.plan.pieces} == songs - {window.low}

    def test_after_an_update(self, app, window):
        """The whole folder is away, and then back."""
        folder = Path(window.project.sources()[0])
        folder.rename(folder.with_name("away"))
        window.update_library()
        wait(app, lambda: not window.jobs.busy)
        message = window.statusBar().currentMessage()
        assert f"the folder {folder} is not there" in message and "4 not found" in message
        assert "5 not found" in window.summary.text() and len(window.project.analysed_ids()) == 5
        folder.with_name("away").rename(folder)
        window.update_library()
        wait(app, lambda: not window.jobs.busy)
        assert "4 found again" in window.statusBar().currentMessage() and "1 not found" in window.summary.text()

    def test_the_words(self):
        from hz441.gui.app import update_text

        assert update_text({"fitted": []}) == "Library updated: nothing changed"
        assert update_text({"added": 2, "moved": 1, "lost": 3, "retagged": 1, "guessed": 2, "fitted": ["All music/all"]}) == (
            "Library updated: 2 added, 1 in another place, 3 not found, 1 with other tags, 2 tagged from file names, "
            "fitted All music/all")
