"""The player's mixer (M53, step 3): the slider, the rows, *My mix* and what is kept of it, the panel, and all of it in the window.
The sound itself: `test_mix.py`."""

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hz441.mix import HIGHEST, SR, Sliders
from hz441.parts.store import PartsStore


@pytest.fixture
def app():
    """The application, with fresh settings."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    yield app
    QSettings().clear()


def said(signal) -> list:
    out = []
    signal.connect(lambda *args: out.append(args[0] if len(args) == 1 else args))
    return out


def drag(fader, *values, release=True):
    """The knob, taken with the mouse and moved over these places."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    y, left = fader.height() // 2, Qt.MouseButton.LeftButton
    QTest.mousePress(fader, left, pos=QPoint(round(fader.x_of(fader.value())), y))
    for value in values:
        QTest.mouseMove(fader, QPoint(round(fader.x_of(value)), y))
    if release:
        QTest.mouseRelease(fader, left, pos=QPoint(round(fader.x_of(values[-1])), y))


def click(widget):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)


class TestASlider:
    @pytest.fixture
    def fader(self, app):
        from PySide6.QtGui import QColor

        from hz441.gui.fader import Fader

        fader = Fader(QColor("#ff0000"))
        fader.resize(2 * 126 + 15, 26)              # two pixels a value
        fader.show()
        yield fader
        fader.close()

    def test_its_values_and_the_gains(self, fader):
        from hz441.gui.fader import FULL, TOP, to_gain, to_value

        assert to_gain(0) == 0 and to_gain(FULL) == 1 and to_gain(TOP) == HIGHEST
        gains = [to_gain(value) for value in range(TOP + 1)]
        assert (np.diff(gains) > 0).all() and [to_value(g) for g in gains] == list(range(TOP + 1))
        assert to_value(9.0) == TOP and to_value(-1.0) == 0 and fader.gain == 1

    def test_dragged(self, fader):
        moved = said(fader.moved)
        drag(fader, 90, 50, 110)
        assert moved == pytest.approx([0.9 ** 3, 0.5 ** 3, 1.1 ** 3]) and fader.value() == 110

    def test_taken_a_little_beside_its_middle_it_does_not_jump(self, fader):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        moved, knob = said(fader.moved), round(fader.x_of(100))
        QTest.mousePress(fader, Qt.MouseButton.LeftButton, pos=QPoint(knob + 6, 12))
        assert not moved
        QTest.mouseMove(fader, QPoint(knob + 6 - 40, 12))
        assert fader.value() == 80
        QTest.mouseRelease(fader, Qt.MouseButton.LeftButton, pos=QPoint(knob - 34, 12))
        assert not fader.isSliderDown()             # let go
        QTest.mouseMove(fader, QPoint(knob, 12))
        assert fader.value() == 80

    @pytest.mark.parametrize("place, held", [(98, 100), (102, 100), (97, 97), (2, 0), (3, 3), (0, 0), (126, 126), (140, 126)])
    def test_the_mark_and_off_hold_it(self, fader, place, held):
        drag(fader, 60, place)
        assert fader.value() == held

    def test_a_click_beside_the_knob_brings_it_there(self, fader):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        QTest.mouseClick(fader, Qt.MouseButton.RightButton, pos=QPoint(round(fader.x_of(40)), 12))
        assert fader.value() == 100
        QTest.mouseClick(fader, Qt.MouseButton.LeftButton, pos=QPoint(round(fader.x_of(40)), 12))
        assert fader.value() == 40
        QTest.mouseDClick(fader, Qt.MouseButton.LeftButton, pos=QPoint(round(fader.x_of(40)), 12))
        assert fader.value() == 100

    def test_the_wheel_only_after_a_click(self, app, fader):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent

        def turn():
            event = QWheelEvent(QPointF(9, 9), QPointF(9, 9), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
                                Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
            app.sendEvent(fader, event)
            return event.isAccepted()

        fader.clearFocus()
        assert not turn() and fader.value() == 100
        fader.activateWindow()
        fader.setFocus()
        app.processEvents()
        assert fader.hasFocus() and turn() and fader.value() < 100

    def test_set_by_the_program_nobody_is_told(self, fader):
        moved = said(fader.moved)
        fader.show_gain(0.125, pale=True)
        assert fader.value() == 50 and fader.pale and not moved

    def test_how_it_looks(self, app, fader):
        """The bar below as long as the part is loud; the way to the knob in its colour, or pale; the mark at full."""
        from hz441.gui.fader import LOUDNESS

        low, high = LOUDNESS

        def seen():
            app.processEvents()
            return fader.grab().toImage()

        def red(image, value, y):
            c = image.pixelColor(round(fader.x_of(value)), y)
            return c.red() - c.green()

        bar, way = fader.height() - 4, fader.height() // 2 - 2
        fader.show_gain(0.512, pale=False)                                      # at 80
        fader.show_level(low + 0.5 * (high - low))
        image = seen()
        assert fader.level == 0.5
        assert red(image, 60, bar) > 100 and red(image, 66, bar) == 0           # half of 126 is 63
        strong = red(image, 40, way)
        assert strong > 200 and red(image, 95, way) == 0
        fader.show_gain(0.512, pale=True)
        assert 0 < red(seen(), 40, way) < 0.5 * strong
        fader.show_level(None)
        assert red(seen(), 5, bar) == 0 and fader.level == 0
        fader.show_level(99.0)
        assert fader.level == 1 and red(seen(), 125, bar) > 100

    @pytest.mark.parametrize("gain, words", [(0, "off"), (1, "full"), (2, "+6.0 dB"), (0.5, "−6.0 dB"), (0.1, "−20 dB"), (0.001, "−60 dB"),
                                             (0.99 ** 3, "−0.3 dB"), (0.318, "−10 dB")])
    def test_in_words(self, gain, words):
        from hz441.gui.mixer_rows import in_words

        assert in_words(gain) == words


SONG = ("voice", "rest", "piano", "left", "bass", "drums")


class TestTheRows:
    @pytest.fixture
    def rows(self, app):
        from hz441.gui.mixer_rows import MixerRows

        rows = MixerRows()
        rows.show_rows(SONG)
        rows.resize(500, 300)
        rows.show()
        app.processEvents()
        yield rows
        rows.close()

    def test_from_top_to_bottom(self, app, rows):
        from PySide6.QtWidgets import QLabel

        def seen(rows):
            at = {name: row.fader.y() for name, row in rows.rows.items() if row.fader.isVisible()}
            return sorted(at, key=at.get)

        def text(name):
            return rows.rows[name].name.findChildren(QLabel)[1]

        assert seen(rows) == list(SONG)
        x = {name: text(name).mapTo(rows, text(name).rect().topLeft()).x() for name in SONG}
        assert x["piano"] == x["left"] > x["rest"] == x["voice"] == x["drums"]
        assert text("left").text() == "What is left" and len({rows.rows[name].fader.x() for name in SONG}) == 1
        # Another song: its own rows, in its own order; those of before are there again when they are wanted.
        voice = rows.rows["voice"]
        rows.show_rows(("rest", "organ", "piano", "drums"))
        app.processEvents()
        assert seen(rows) == ["rest", "organ", "piano", "drums"] and not voice.off.isVisible() and not voice.value.isVisible()
        rows.show_rows(SONG)
        app.processEvents()
        assert seen(rows) == list(SONG) and rows.rows["voice"] is voice

    def test_what_is_done_by_hand_is_said(self, rows):
        moved, off, alone = said(rows.moved), said(rows.offClicked), said(rows.aloneClicked)
        drag(rows.rows["piano"].fader, 50)
        assert len(moved) == 1 and moved[0][0] == "piano" and moved[0][1] == pytest.approx(0.125, abs=0.01)
        click(rows.rows["bass"].off)
        click(rows.rows["drums"].alone)
        click(rows.rows["bass"].off)
        assert off == [("bass", True), ("bass", False)] and alone == [("drums", True)] and len(moved) == 1

    @pytest.mark.parametrize("sliders, words, pale", [
        (Sliders(), "full full full full full full", ""),
        (Sliders().moved("voice", 0.5).moved("piano", 0), "−6.0 dB full off full full full", ""),
        (Sliders().turned_off("voice").moved("voice", 0.5), "off full full full full full", "voice"),
        (Sliders().turned_off("rest"), "full off off off full full", "rest piano left"),
        (Sliders().turned_off("piano").turned_off("left"), "full off off off full full", "rest piano left"),
        (Sliders().left_alone("piano"), "off full full off off off", "voice left bass drums"),
        (Sliders().left_alone("organ").turned_off("trumpet"), "full full full full full full", ""),      # not in this song
    ])
    def test_what_is_set_is_shown(self, rows, sliders, words, pale):
        moved = said(rows.moved)
        rows.show_sliders(sliders, heard=True)
        shown = [rows.rows[name].value.text() for name in SONG]
        assert " ".join(shown) == words
        assert [name for name in SONG if rows.rows[name].fader.pale] == pale.split()
        assert {name for name in SONG if rows.rows[name].off.isChecked()} == sliders.off & set(SONG)
        assert {name for name in SONG if rows.rows[name].alone.isChecked()} == sliders.alone & set(SONG)
        assert not moved

    def test_a_slider_that_is_off_stays_where_it_was(self, rows):
        rows.show_sliders(Sliders().moved("voice", 0.125).turned_off("voice"), heard=True)
        assert rows.rows["voice"].fader.value() == 50

    def test_pale_while_something_else_is_heard(self, rows):
        rows.show_sliders(Sliders().moved("voice", 0.5), heard=False)
        assert all(rows.rows[name].fader.pale for name in SONG) and rows.rows["voice"].value.text() == "−6.0 dB"
        assert "gray" in rows.rows["bass"].value.styleSheet()
        rows.show_sliders(Sliders().moved("voice", 0.5), heard=True)
        assert not any(rows.rows[name].fader.pale or rows.rows[name].value.styleSheet() for name in SONG)

    def test_a_rest_without_instruments(self, rows):
        rows.show_rows(("voice", "rest"))
        rows.show_sliders(Sliders().turned_off("rest"), heard=True)
        assert rows.rows["rest"].fader.pale and not rows.rows["voice"].fader.pale

    def test_how_loud_each_is(self, rows):
        rows.show_levels(dict.fromkeys(SONG, 0.0))
        assert all(rows.rows[name].fader.level > 0.5 for name in SONG)
        rows.show_levels({"voice": -60.0, "piano": -10.0})
        assert [name for name in SONG if rows.rows[name].fader.level] == ["piano"]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """Song 1 has a piano, 2 only the four parts, 3 has not been separated. In 1 the voice begins after two of four seconds."""
    store = PartsStore(tmp_path_factory.mktemp("mixer"))
    x = np.random.default_rng(1).normal(0, 0.05, (2, 4 * SR)).astype(np.float32)
    voice = x * (np.arange(4 * SR) >= 2 * SR)
    store.save(1, [np.stack([x, x, 2 * x, voice, x, x])], 4 * x + voice, {}, ["piano", "left"])
    store.save(2, [np.stack([x, x, x, x])], 4 * x, {})
    return store


@pytest.fixture
def state(app, store):
    from hz441.gui.state import AppState

    tracks = {i: SimpleNamespace(id=i, path=f"{i}.wav") for i in (1, 2, 3)}
    return AppState(SimpleNamespace(tracks=lambda: tracks, parts=store))


@pytest.fixture
def player(state, stand_ins):
    from hz441.gui.player import Player

    player = Player(state)
    yield player
    player.shutdown()


@pytest.fixture
def mixer(state, player):
    from hz441.gui.mixer import Mixer

    return Mixer(state, player)


class TestMyMix:
    def test_the_player_begins_with_the_whole_song(self, mixer, player):
        assert player.part == "" and mixer.sliders == Sliders()
        player.play_at(1, 1.0)
        assert player.sound is player.file and player.file.what == "1.wav"

    @pytest.mark.parametrize("do", [lambda m: m.move("voice", 0.5, SONG), lambda m: m.turn_off("voice", True), lambda m: m.leave_alone("voice", True)])
    def test_doing_anything_to_it_chooses_it(self, mixer, player, do):
        player.play_at(1, 1.0)
        changed, before = said(mixer.changed), mixer.sliders
        do(mixer)
        assert player.part == "mix" and player.sound is player.stream and player.playing and player.stream.position == 1.0
        assert mixer.sliders != before and len(changed) == 1 and player.stream.what.desk is mixer.desk

    def test_what_is_done(self, mixer):
        mixer.move("voice", 0.5, SONG)
        mixer.turn_off("bass", True)
        assert mixer.sliders == Sliders().moved("voice", 0.5).turned_off("bass")
        mixer.turn_off("bass", False)
        mixer.leave_alone("piano", True)
        mixer.leave_alone("drums", True)
        mixer.leave_alone("piano", False)
        assert mixer.sliders == Sliders().moved("voice", 0.5).left_alone("drums")

    def test_a_slider_is_always_heard(self, mixer):
        mixer.turn_off("voice", True)
        mixer.move("voice", 0.5, SONG)
        assert mixer.sliders == Sliders().moved("voice", 0.5)
        mixer.leave_alone("voice", True)
        mixer.move("piano", 0.8, SONG)
        assert mixer.sliders.alone == {"voice", "piano"}

    def test_as_recorded_leaves_the_choice_to_the_bar(self, mixer, player):
        mixer.turn_off("voice", True)
        player.set_part("")
        mixer.as_recorded()
        assert mixer.sliders == Sliders() and player.part == ""
        mixer.turn_off("voice", True)
        mixer.as_recorded()
        assert mixer.sliders == Sliders() and player.part == "mix"

    def test_kept_between_sessions(self, state, player, mixer):
        from hz441.gui.mixer import Mixer

        mixer.move("voice", 0.5, SONG)
        mixer.turn_off("bass", True)
        assert Mixer(state, player).sliders == mixer.sliders
        mixer.as_recorded()
        assert Mixer(state, player).sliders == Sliders()

    def test_songs_that_cannot_be_mixed_play_whole(self, mixer, player, store):
        mixer.turn_off("voice", True)
        assert [player.heard_part(i) for i in (1, 2, 3, 99)] == ["mix", "mix", "", ""]
        player.play_at(3, 0.0)
        assert player.sound is player.file and player.file.what == "3.wav" and player.part == "mix"
        file = store.sound(1, "piano")
        file.rename(file.with_suffix(".away"))
        try:
            assert mixer.recipe(1) is None
            player.play_at(1, 0.0)
            assert player.sound is player.file and player.file.what == "1.wav"
        finally:
            file.with_suffix(".away").rename(file)
        player._reload()
        assert player.sound is player.stream

    def test_how_much_is_heard_of_each(self, mixer):
        names = ("drums", "bass", "voice", "piano", "left")
        mixer.move("rest", 0.5, SONG)
        mixer.turn_off("voice", True)
        assert mixer.gains("mix", names, SONG) == [1, 1, 0, 0.5, 0.5]
        assert mixer.gains("", names, SONG) == [1] * 5
        assert mixer.gains("rest", names, SONG) == [0, 0, 0, 1, 1]
        assert mixer.gains("piano", names, SONG) == [0, 0, 0, 1, 0]
        mixer.leave_alone("organ", True)                            # in another song
        assert mixer.gains("mix", names, SONG) == [1, 1, 0, 0.5, 0.5]


class TestThePanel:
    @pytest.fixture
    def panel(self, app, mixer):
        from hz441.gui.mixer_panel import MixerPanel

        panel = MixerPanel(mixer)
        panel.resize(480, 400)
        panel.show()
        app.processEvents()
        yield panel
        panel.close()

    def test_the_song_that_play_acts_on(self, app, panel, player, state):
        assert panel.note.text() == "No song" and panel.rows.isHidden() and panel.recorded.isHidden()
        state.set_focus(1)
        assert panel.track == 1 and panel.rows.names == SONG and not panel.rows.isHidden() and not panel.recorded.isHidden()
        player.play_at(2, 0.0)
        assert panel.track == 2 and panel.rows.names == ("voice", "rest", "bass", "drums")
        state.set_focus(1)
        assert panel.track == 2                                     # that one plays
        player.pause()
        assert panel.track == 1

    def test_as_wide_as_it_asks_for_it_shows_everything(self, app, panel, state):
        from PySide6.QtWidgets import QScrollArea

        assert panel.sizeHint().width() == 360                      # nothing but words
        state.set_focus(1)
        app.processEvents()
        bar = panel.findChild(QScrollArea).horizontalScrollBar()
        panel.resize(panel.sizeHint())
        app.processEvents()
        assert bar.maximum() == 0 and panel.rows.sizeHint().width() <= panel.rows.width() <= panel.rows.sizeHint().width() + 40
        panel.resize(200, 400)
        app.processEvents()
        assert bar.maximum() > 0

    def test_a_song_that_has_not_been_separated(self, panel, player, state, store, monkeypatch):
        state.set_focus(3)
        assert "This song has not been separated" in panel.note.text() and panel.rows.isHidden()
        monkeypatch.setattr(store, "ids", set)
        state.libraryChanged.emit()
        assert "Separate into parts" in panel.note.text() and "No song has been" in panel.note.text()

    def test_moving_a_slider_is_heard(self, panel, player):
        """While the song plays whole, with a real mouse: the mix takes its place, from the first move on."""
        player.play_at(1, 1.0)
        fader = panel.rows.rows["voice"].fader
        assert fader.pale and "the whole song" in panel.note.text() and player.sound is player.file
        drag(fader, 90, 50)
        assert player.sound is player.stream and player.playing and player.part == "mix"
        assert panel.mixer.sliders == Sliders({"voice": 0.125}) and fader.value() == 50
        assert not fader.pale and not panel.note.text() and panel.rows.rows["voice"].value.text() == "−18 dB"
        click(panel.rows.rows["bass"].alone)
        assert fader.pale and panel.rows.rows["bass"].alone.isChecked() and panel.mixer.sliders.alone == {"bass"}
        click(panel.rows.rows["bass"].off)
        assert not panel.rows.rows["bass"].alone.isChecked() and panel.mixer.sliders.off == {"bass"} and not fader.pale
        click(panel.recorded)
        assert panel.mixer.sliders == Sliders() and fader.value() == 100 and player.sound is player.stream
        player.set_part("piano")
        assert fader.pale and "piano" in panel.note.text() and player.file.what.endswith("piano.ogg")

    def test_how_loud_each_is_where_the_playhead_is(self, panel, player, state):
        def bars():
            return [name for name in panel.rows.names if panel.rows.rows[name].fader.level]

        state.set_focus(1)
        assert bars() == []                                         # the playhead is in no song yet
        player.play_at(1, 1.0)
        assert bars() == ["rest", "piano", "left", "bass", "drums"]
        player.seek(3.0)
        assert bars() == list(SONG)
        before = panel.rows.rows["rest"].fader.level
        panel.mixer.move("piano", 0.0, SONG)
        assert "piano" not in bars() and 0 < panel.rows.rows["rest"].fader.level < before
        player.set_part("voice")
        assert bars() == ["voice"]
        player.pause()
        state.set_focus(2)
        assert bars() == []                                         # that is another song

    def test_nothing_is_read_while_it_is_hidden(self, app, panel, player, state, monkeypatch):
        from hz441.gui import mixer_panel

        read = []
        levels = mixer_panel.player_levels
        monkeypatch.setattr(mixer_panel, "player_levels", lambda store, tid: (read.append(tid), levels(store, tid))[1])
        panel.hide()
        state.set_focus(1)
        player.play_at(2, 0.0)
        state.set_position(1.0)
        panel.mixer.turn_off("bass", True)
        assert not read
        panel.show()
        assert read == [2] and panel.rows.names == ("voice", "rest", "bass", "drums") and panel.rows.rows["bass"].off.isChecked()
        state.set_position(2.0)
        assert read == [2]

    def test_parts_that_are_removed(self, panel, player, state, store, monkeypatch):
        player.play_at(1, 1.0)
        panel.mixer.turn_off("voice", True)
        monkeypatch.setattr(store, "exists", lambda _tid: False)
        monkeypatch.setattr(store, "ids", set)
        state.partsChanged.emit()
        assert player.part == "" and player.sound is player.file and panel.rows.isHidden() and "No song has been" in panel.note.text()


def test_in_an_arrangement_from_before_it_was_there(app):
    """Pinned to the right edge, as it is by default, and beside the 3D view when it is asked for, as wide as it wants to be."""
    import PySide6QtAds as ads
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

    from hz441.gui.layout import LAYOUTS, Docking

    class Panel(QLabel):
        def sizeHint(self):  # noqa: N802
            return QSize(300, 200)

    def window(*keys):
        body = QWidget()
        docking = Docking(body)
        QVBoxLayout(body).addWidget(docking.manager)
        docking.add_view("view1", "3D", QLabel("3D"))
        for key in keys:
            docking.add(key, key, Panel(key))
        body.resize(1500, 800)
        body.show()
        docking.restore()
        for _ in range(10):
            app.processEvents()
        return body, docking

    every = [key for key in LAYOUTS["Everything"][1] if key != "mixer"]
    body, docking = window(*every)
    docking.save()
    body.close()
    body, docking = window(*every, "mixer")
    try:
        dock, view = docking.docks["mixer"], docking.docks["view1"]
        assert dock.isAutoHide() and dock.autoHideLocation() == ads.SideBarRight
        docking.show_beside_views("mixer", fitted=True)
        for _ in range(10):
            app.processEvents()
        assert not dock.isAutoHide() and dock.dockAreaWidget().width() == 300
        assert dock.mapTo(body, dock.rect().topLeft()).x() > view.mapTo(body, view.rect().topRight()).x()
        dock.dockAreaWidget().parentWidget().setSizes([1, 1, 1])
        docking.show_beside_views("mixer", fitted=True)             # it is there: left as it is
        for _ in range(10):
            app.processEvents()
        assert dock.dockAreaWidget().width() != 300
    finally:
        body.close()


def test_in_the_window(app, project, monkeypatch, tmp_path):
    """*My mix* in the bar opens the panel beside the 3D views, wide enough; a real drag is heard; the window closes cleanly."""
    import shiboken6

    from helpers import ids_by_label
    from hz441.audio import load_audio
    from hz441.gui.app import MainWindow
    from hz441.gui.layout import LAYOUTS
    from test_parts import save_with_instruments

    def wait(until, seconds=15.0):
        end = time.monotonic() + seconds
        while not until():
            assert time.monotonic() < end, "did not happen"
            app.processEvents()
            time.sleep(0.002)

    assert all("mixer" in spec for _tip, spec in LAYOUTS.values())
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    w = MainWindow(project)
    w.resize(1600, 900)
    w.show()
    try:
        wait(lambda: not w.jobs.busy)
        player, chooser, dock = w.player, w.transport.part, w.docking.docks["mixer"]
        tid, other = (ids_by_label(project, w.state.embedding)[name] for name in ("mixed", "high"))
        x = load_audio(project.tracks()[tid].path, SR, stereo=True)
        save_with_instruments(project.parts, tid, x)
        w.state.partsChanged.emit()
        w.state.request_seek(tid, 2.0)
        wait(lambda: player.playing and player.sound.settled)
        assert dock.isAutoHide() and chooser.currentData() == ""

        def choose(part):
            chooser.setCurrentIndex(chooser.findData(part))
            chooser.activated.emit(chooser.currentIndex())

        choose("mix")
        for _ in range(10):
            app.processEvents()
        panel = dock.widget()
        assert not dock.isAutoHide() and panel.isVisible() and chooser.currentText() == "My mix"
        room = w.docking.docks["view1"].dockAreaWidget().width() + dock.dockAreaWidget().width()
        assert dock.dockAreaWidget().width() == pytest.approx(min(panel.sizeHint().width(), room // 2), abs=8)
        assert panel.rows.names == ("voice", "rest", "saxophone", "piano", "left", "bass", "drums")
        assert player.sound is player.stream and player.playing and w.state.position >= 2.0
        drag(panel.rows.rows["voice"].fader, 60)
        assert w.mixer.sliders.level["voice"] == pytest.approx(0.216, abs=0.02)
        here = w.state.position
        wait(lambda: w.state.position > here + 0.2)                     # it goes on
        assert player.stream.source.desk.sliders is w.mixer.sliders

        choose("")
        assert player.sound is player.file and panel.rows.rows["voice"].fader.pale
        dock.toggleView(False)
        mine = w.mixer.sliders
        choose("mix")
        app.processEvents()
        assert panel.isVisible() and w.mixer.sliders is mine       # closed, it opens again
        w.state.request_seek(other, 1.0)                                # not separated: whole
        assert player.sound is player.file and not chooser.isEnabled() and chooser.currentData() == "" and panel.rows.isHidden()
        w.state.request_seek(tid, 1.0)
        assert player.sound is player.stream and chooser.currentData() == "mix"
        wait(lambda: not w.jobs.busy)
    finally:
        w.close()
        shiboken6.delete(w)
