"""The player's mixer (M53): the slider, the rows, whoever leads, the list of mixes, *My mix* and what is kept of it, the panel,
saving a mix, and all of it in the window.
The sound itself: `test_mix.py`."""

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hz441 import mix as M
from hz441.mix import HIGHEST, LEAD, MIXES, RECORDED, SR, Leading, Sliders, SongMix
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


class TestTheRowOfWhoeverLeads:
    LED = (LEAD, *SONG)

    @pytest.fixture
    def rows(self, app):
        from hz441.gui.mixer_rows import MixerRows

        rows = MixerRows()
        rows.show_rows(self.LED)
        rows.resize(500, 300)
        rows.show()
        app.processEvents()
        yield rows
        rows.close()

    def test_above_the_others_and_a_line_between(self, app, rows):
        at = [rows.rows[name].fader.y() for name in self.LED]
        assert at == sorted(at) and at[0] < rows.line.y() < at[1] and rows.line.isVisible() and rows.line.width() > 450
        rows.show_rows(SONG)
        app.processEvents()
        assert not rows.rows[LEAD].fader.isVisible() and not rows.line.isVisible() and rows.rows["voice"].fader.y() < at[1]
        rows.show_leader("voice", True)                             # (nothing to say it in)
        rows.show_rows(self.LED)
        app.processEvents()
        assert [rows.rows[name].fader.y() for name in self.LED] == at and rows.line.isVisible()

    def test_it_says_who_and_wears_their_colour(self, app, rows):
        from hz441.gui.part_colours import COLOURS

        def look():
            shown = row.icon.pixmap().toImage()
            return row.now.text(), row.fader.colour.name(), shown.pixelColor(shown.rect().center()).name()

        row = rows.rows[LEAD]
        nobody = look()[1]
        assert row.text.text() == "Whoever leads" and look() == (" ", nobody, nobody)
        where = row.fader.geometry()
        for who in ("piano", "acoustic guitar", "drums"):
            rows.show_leader(who, True)
            app.processEvents()
            assert look() == (f"{who} now", COLOURS[who].name(), COLOURS[who].name()) and row.fader.geometry() == where
        rows.show_leader(None, True)
        assert look() == ("nobody now", nobody, nobody)
        rows.show_leader(None, False)                               # the playhead is elsewhere
        app.processEvents()
        assert look() == (" ", nobody, nobody) and row.fader.geometry() == where

    def test_its_slider_and_buttons(self, rows):
        moved, off, alone = said(rows.moved), said(rows.offClicked), said(rows.aloneClicked)
        drag(rows.rows[LEAD].fader, 110)
        click(rows.rows[LEAD].off)
        click(rows.rows[LEAD].alone)
        assert [name for name, _gain in moved] == [LEAD] and off == [(LEAD, True)] and alone == [(LEAD, True)]

    @pytest.mark.parametrize("sliders, words, pale", [
        (Sliders().turned_off(LEAD), "off full full full full full full", "lead"),
        (Sliders().moved(LEAD, 2.0), "+6.0 dB full full full full full full", ""),
        (Sliders().left_alone(LEAD), "full off off off off off off", "voice rest piano left bass drums"),
        (Sliders().left_alone("bass").left_alone("drums"), "off off off off off full full", "lead voice rest piano left"),
        (Sliders().turned_off("voice").turned_off("rest"), "off off off off off full full", "lead voice rest piano left"),
    ])
    def test_what_is_set_is_shown(self, rows, sliders, words, pale):
        rows.show_sliders(sliders, heard=True)
        assert " ".join(rows.rows[name].value.text() for name in self.LED) == words
        assert [name for name in self.LED if rows.rows[name].fader.pale] == pale.split()


class TestTheListOfMixes:
    FULL = (LEAD, *SONG)

    @pytest.fixture
    def choice(self, app):
        from hz441.gui.mix_choice import MixChoice

        choice = MixChoice()
        choice.show()
        yield choice
        choice.close()

    def grey(self, choice):
        return [choice.itemText(i) for i in range(choice.count()) if not choice.model().item(i).isEnabled()]

    def tip(self, choice, mix):
        from PySide6.QtCore import Qt

        return choice.itemData(choice.findText(mix), Qt.ItemDataRole.ToolTipRole)

    def test_all_of_them_and_ones_own_last(self, choice):
        assert [choice.itemText(i) for i in range(choice.count())] == [*MIXES, "My own"]

    def test_the_one_in_force(self, choice):
        chosen = said(choice.chosen)
        choice.show_mix("Sing along", Sliders(), self.FULL)
        assert choice.currentText() == "Sing along" and not chosen

    def test_what_would_change_nothing_is_grey_and_says_why(self, choice):
        own = Sliders().turned_off("organ")
        choice.show_mix(RECORDED, own, self.FULL)
        assert self.grey(choice) == ["My own"] and "this song does not have" in self.tip(choice, "My own")
        choice.show_mix(RECORDED, Sliders(), self.FULL)
        assert self.grey(choice) == ["My own"] and "not set one yet" in self.tip(choice, "My own")
        choice.show_mix(RECORDED, Sliders().turned_off("voice"), ("rest", "piano", "left", "drums"))
        assert self.grey(choice) == ["Sing along", "Without the bass", "Take the solos", "Soloist forward", "My own"]
        assert "nobody sings" in self.tip(choice, "Sing along") and "no bass" in self.tip(choice, "Without the bass")
        assert "who leads" in self.tip(choice, "Take the solos") and self.tip(choice, "Without the drums") == "Everybody but the drums"
        choice.show_mix(RECORDED, own, (*self.FULL, "organ"))
        assert self.grey(choice) == [] and "nothing" not in self.tip(choice, "Sing along")

    def test_chosen_with_the_mouse(self, app, choice):
        """In the list that opens; a grey one cannot be."""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        def pick(mix):
            choice.showPopup()
            app.processEvents()
            view = choice.view()
            at = view.visualRect(choice.model().index(choice.findText(mix), 0)).center()
            QTest.qWait(QApplication.doubleClickInterval() + 20)            # (Qt ignores a release soon after it opened)
            QTest.mouseMove(view.viewport(), at)
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=at)
            choice.hidePopup()
            app.processEvents()

        from PySide6.QtWidgets import QApplication

        choice.show_mix(RECORDED, Sliders(), self.FULL)
        chosen = said(choice.chosen)
        pick("Without the bass")
        assert chosen == ["Without the bass"]
        pick("My own")                      # (Qt takes a click on a grey one for the one in force)
        assert set(chosen) == {"Without the bass"} and choice.currentText() == "Without the bass"

    def test_the_wheel_changes_nothing(self, app, choice):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent

        choice.show_mix(RECORDED, Sliders(), self.FULL)
        chosen = said(choice.chosen)
        at = QPointF(5, 5)
        event = QWheelEvent(at, choice.mapToGlobal(at), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        app.sendEvent(choice, event)
        assert choice.currentText() == RECORDED and not chosen and not event.isAccepted()


def played():
    """What everybody plays, but the voice, and that, in song 1: (2, samples) each."""
    x = np.random.default_rng(1).normal(0, 0.05, (2, 4 * SR)).astype(np.float32)
    return x, x * (np.arange(4 * SR) >= 2 * SR)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """Song 1 has a piano, 2 only the four parts, 3 has not been separated. In 1 the voice begins after two of four seconds."""
    store = PartsStore(tmp_path_factory.mktemp("mixer"))
    x, voice = played()
    store.save(1, [np.stack([x, x, 2 * x, voice, x, x])], 4 * x + voice, {}, ["piano", "left"])
    store.save(2, [np.stack([x, x, x, x])], 4 * x, {})
    return store


@pytest.fixture
def state(app, store):
    from hz441.gui.state import AppState

    tracks = {i: SimpleNamespace(id=i, path=f"{i}.wav") for i in (1, 2, 3)}
    features = SimpleNamespace(cfg=SimpleNamespace(key="test"), load=lambda *_, **__: (_ for _ in ()).throw(KeyError()))      # not analysed
    return AppState(SimpleNamespace(tracks=lambda: tracks, parts=store, store=features, label=lambda i: f"Song {i}"))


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

    @pytest.mark.parametrize("do", [lambda m: m.move("voice", 0.5, SONG), lambda m: m.turn_off("voice", True, SONG), lambda m: m.leave_alone("voice", True, SONG)])
    def test_doing_anything_to_it_chooses_it(self, mixer, player, do):
        player.play_at(1, 1.0)
        changed, before = said(mixer.changed), mixer.sliders
        do(mixer)
        assert player.part == "mix" and player.sound is player.stream and player.playing and player.stream.position == 1.0
        assert mixer.sliders != before and len(changed) == 1 and player.stream.what.desk is mixer.desk

    def test_what_is_done(self, mixer):
        mixer.move("voice", 0.5, SONG)
        mixer.turn_off("bass", True, SONG)
        assert mixer.sliders == Sliders().moved("voice", 0.5).turned_off("bass")
        mixer.turn_off("bass", False, SONG)
        mixer.leave_alone("piano", True, SONG)
        mixer.leave_alone("drums", True, SONG)
        mixer.leave_alone("piano", False, SONG)
        assert mixer.sliders == Sliders().moved("voice", 0.5).left_alone("drums")

    def test_a_slider_is_always_heard(self, mixer):
        mixer.turn_off("voice", True, SONG)
        mixer.move("voice", 0.5, SONG)
        assert mixer.sliders == Sliders().moved("voice", 0.5)
        mixer.leave_alone("voice", True, SONG)
        mixer.move("piano", 0.8, SONG)
        assert mixer.sliders.alone == {"voice", "piano"}

    def test_as_recorded_leaves_the_choice_to_the_bar(self, mixer, player):
        mixer.turn_off("voice", True, SONG)
        player.set_part("")
        mixer.choose(RECORDED)
        assert mixer.sliders == Sliders() and player.part == ""
        mixer.turn_off("voice", True, SONG)
        mixer.choose(RECORDED)
        assert mixer.sliders == Sliders() and player.part == "mix"

    def test_kept_between_sessions(self, state, player, mixer):
        from hz441.gui.mixer import Mixer

        mixer.move("voice", 0.5, SONG)
        mixer.turn_off("bass", True, SONG)
        assert Mixer(state, player).sliders == mixer.sliders
        mixer.choose(RECORDED)
        assert Mixer(state, player).sliders == Sliders()

    def test_a_ready_made_one(self, mixer, player):
        """It is heard at once; *As recorded* leaves that to the bar."""
        player.play_at(1, 1.0)
        changed = said(mixer.changed)
        mixer.choose("Sing along")
        assert mixer.mix == "Sing along" and mixer.sliders == MIXES["Sing along"] and player.part == "mix" and len(changed) == 1
        player.set_part("")
        mixer.choose(RECORDED)
        assert mixer.mix == RECORDED and player.part == ""

    def test_moving_a_slider_of_it_makes_it_ones_own(self, mixer):
        mixer.choose("Sing along")
        mixer.move("bass", 0.5, SONG)
        assert mixer.mix == "My own" and mixer.sliders == mixer.own == Sliders({"bass": 0.5}, off=frozenset({"voice"}))
        mixer.choose("Without the drums")
        mixer.choose(RECORDED)
        assert mixer.own == Sliders({"bass": 0.5}, off=frozenset({"voice"}))            # it waits
        mixer.choose("My own")
        assert mixer.sliders == mixer.own and MIXES["Sing along"] == Sliders(off=frozenset({"voice"}))
        mixer.choose(RECORDED)
        mixer.leave_alone("bass", True, SONG)
        assert mixer.own == Sliders(alone=frozenset({"bass"}))                          # the last one set by hand

    def test_the_soloist_forward_made_ones_own(self, mixer):
        """In a song of which it is known who leads, from there on; in another, where it does nothing, from nothing."""
        for do in (lambda rows: mixer.move("bass", 0.5, rows), lambda rows: mixer.turn_off("bass", True, rows),
                   lambda rows: mixer.leave_alone("bass", True, rows)):
            for rows, more in (((LEAD, *SONG), True), (SONG, False)):
                mixer.choose("Soloist forward")
                do(rows)
                assert mixer.own.only_with is None and (mixer.own.level.get(LEAD) == HIGHEST) == more
                assert (mixer.own.level.get("drums", 1) < 1) == more

    def test_which_mix_is_kept_between_sessions(self, state, player, mixer):
        from hz441.gui.mixer import Mixer

        def again():
            other = Mixer(state, player)
            return other.mix, other.sliders

        assert again() == (RECORDED, Sliders())
        mixer.move("voice", 0.5, SONG)
        assert again() == ("My own", mixer.own)
        mixer.choose("Take the solos")
        assert again() == ("Take the solos", MIXES["Take the solos"])
        mixer.choose(RECORDED)
        assert again() == (RECORDED, Sliders()) and Mixer(state, player).own == mixer.own

    def test_a_mix_that_is_there_no_more(self, app, state, player, mixer):
        """In the settings of another version: one's own, if there is one."""
        from PySide6.QtCore import QSettings

        from hz441.gui.mixer import Mixer

        QSettings().setValue("mixer/mix", "Louder")
        assert Mixer(state, player).mix == RECORDED
        mixer.move("voice", 0.5, SONG)
        QSettings().remove("mixer/mix")
        assert Mixer(state, player).mix == "My own" and Mixer(state, player).sliders == mixer.own

    def test_once_its_notes_are_read_the_song_is_begun_anew(self, mixer, player, state, store):
        """As it is known then who leads."""
        player.play_at(1, 1.0)
        mixer.choose("Sing along")
        first = player.stream.what
        state.partNotesRead.emit()
        assert player.stream.what is first                          # not of this one
        store.save_notes(1, "test", {"song_leader1": np.zeros(8, np.uint8)})
        try:
            state.partNotesRead.emit()
            assert player.stream.what != first and player.playing and player.stream.position == 1.0
        finally:
            store._notes(1, "test").unlink()

    def test_songs_that_cannot_be_mixed_play_whole(self, mixer, player, store):
        mixer.turn_off("voice", True, SONG)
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
        mixer.turn_off("voice", True, SONG)

        def both(*gains):
            """Whoever leads or not."""
            return [*gains], [*gains]

        assert mixer.gains("mix", names, SONG) == both(1, 1, 0, 0.5, 0.5)
        assert mixer.gains("", names, SONG) == both(1, 1, 1, 1, 1)
        assert mixer.gains("rest", names, SONG) == both(0, 0, 0, 1, 1)
        assert mixer.gains("piano", names, SONG) == both(0, 0, 0, 1, 0)
        mixer.leave_alone("organ", True, SONG)                      # in another song
        assert mixer.gains("mix", names, SONG) == both(1, 1, 0, 0.5, 0.5)
        mixer.choose("Take the solos")
        assert mixer.gains("mix", names, (LEAD, *SONG)) == ([1] * 5, [0] * 5) and mixer.gains("mix", names, SONG) == both(1, 1, 1, 1, 1)
        assert mixer.gains("", names, (LEAD, *SONG)) == both(1, 1, 1, 1, 1)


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
        those = (panel.choice, panel.recorded, panel.save, panel.rows)
        assert panel.note.text() == "No song" and all(widget.isHidden() for widget in those)
        state.set_focus(1)
        assert panel.track == 1 and panel.rows.names == SONG and not any(widget.isHidden() for widget in those)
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
        read = []
        players = SongMix.players
        monkeypatch.setattr(SongMix, "players", lambda mix: (read.append(mix.track_id), players(mix))[1])
        panel.hide()
        state.set_focus(1)
        player.play_at(2, 0.0)
        state.set_position(1.0)
        panel.mixer.turn_off("bass", True, SONG)
        assert not read
        panel.show()
        assert read == [2] and panel.rows.names == ("voice", "rest", "bass", "drums") and panel.rows.rows["bass"].off.isChecked()
        state.set_position(2.0)
        assert read == [2]

    def test_parts_that_are_removed(self, panel, player, state, store, monkeypatch):
        player.play_at(1, 1.0)
        panel.mixer.turn_off("voice", True, SONG)
        monkeypatch.setattr(store, "exists", lambda _tid: False)
        monkeypatch.setattr(store, "ids", set)
        state.partsChanged.emit()
        assert player.part == "" and player.sound is player.file and panel.rows.isHidden() and "No song has been" in panel.note.text()


    def test_a_mix_from_the_list(self, panel, player):
        player.play_at(1, 1.0)
        assert panel.choice.currentText() == RECORDED and "Choose a mix" in panel.note.text()
        panel.choice.setCurrentText("Sing along")
        panel.choice.activated.emit(panel.choice.currentIndex())
        assert player.part == "mix" and panel.rows.rows["voice"].off.isChecked() and not panel.note.text()
        drag(panel.rows.rows["bass"].fader, 60)
        assert panel.choice.currentText() == "My own" and panel.rows.rows["voice"].off.isChecked()
        click(panel.recorded)
        assert panel.choice.currentText() == RECORDED and not panel.rows.rows["voice"].off.isChecked() and panel.rows.rows["bass"].fader.value() == 100

    def test_a_mix_that_changes_nothing_in_this_song_says_so(self, panel, player):
        player.play_at(1, 1.0)
        panel.mixer.choose("Take the solos")
        assert panel.note.text() == "Take the solos changes nothing here: it is not known who leads in this song"
        panel.mixer.choose("Sing along")
        assert not panel.note.text()

    def test_whoever_leads(self, app, panel, player, state, monkeypatch):
        """Who it is, where the playhead is; and off, the voice only while it leads."""
        def bars():
            return [name for name in panel.rows.names if panel.rows.rows[name].fader.level]

        beats = np.arange(8) * 0.5
        monkeypatch.setattr(M, "leading", lambda store, features, tid, names, frames: Leading(
            names, [(0, 4, "piano"), (4, 6, "voice")], beats, np.full(8, 0.5), frames) if tid == 1 else None)
        now = lambda: panel.rows.rows[LEAD].now.text()  # noqa: E731
        state.set_focus(1)
        assert panel.rows.names == (LEAD, *SONG) and now() == " "
        player.play_at(1, 0.2)
        assert now() == "piano now" and bars() == [LEAD, "rest", "piano", "left", "bass", "drums"]
        player.seek(2.5)
        assert now() == "voice now" and bars() == [LEAD, *SONG]
        player.seek(3.8)
        assert now() == "nobody now" and bars() == list(SONG)
        click(panel.rows.rows[LEAD].off)
        assert panel.mixer.sliders == Sliders().turned_off(LEAD) and bars() == list(SONG)
        player.seek(2.5)
        assert bars() == ["rest", "piano", "left", "bass", "drums"] and now() == "voice now"
        player.play_at(2, 1.0)
        assert LEAD not in panel.rows.names

    def test_anything_done_by_hand_is_told_the_rows(self, panel, player):
        """*Soloist forward* does nothing in this song: so what is done by hand goes on from nothing."""
        player.play_at(1, 1.0)
        for button in ("off", "alone"):
            panel.mixer.choose("Soloist forward")
            click(getattr(panel.rows.rows["bass"], button))
            assert not panel.mixer.own.level and "bass" in getattr(panel.mixer.own, button)


class TestSavingAMix:
    """*Save WAV…*: into a file, in the background, and never over a song."""

    @pytest.fixture
    def panel(self, app, mixer, state, store, tmp_path, monkeypatch):
        import soundfile as sf

        from hz441.gui.mixer_panel import MixerPanel

        song = tmp_path / "music" / "song.wav"
        song.parent.mkdir()
        x, voice = played()
        sf.write(song, (4 * x + voice).T, SR, subtype="FLOAT")
        state.project.tracks()[1].path = str(song)
        panel = MixerPanel(mixer)
        panel.resize(480, 400)
        panel.show()
        state.set_focus(1)
        yield panel
        mixer.shutdown()
        panel.close()

    def wait(self, app, until):
        end = time.monotonic() + 10
        while not until():
            assert time.monotonic() < end, "did not happen"
            app.processEvents()
            time.sleep(0.002)

    def ask(self, monkeypatch, answer):
        """Answers the dialogue; returns the names it suggests."""
        from hz441.gui import mixer_panel

        asked = []
        monkeypatch.setattr(mixer_panel.QFileDialog, "getSaveFileName", lambda _parent, _title, name, _kinds: (asked.append(name), (str(answer), ""))[1])
        return asked

    def test_the_whole_song_as_mixed(self, app, panel, tmp_path, monkeypatch):
        import soundfile as sf
        from pathlib import Path

        panel.mixer.choose("Bass and drums")
        asked = self.ask(monkeypatch, tmp_path / "out" / "mix")
        (tmp_path / "out").mkdir()
        click(panel.save)
        assert asked == [str(Path.home() / "Song 1 (Bass and drums).wav")]
        assert not panel.save.isEnabled() and "Saving mix" in panel.saved.text()
        panel.mixer.choose(RECORDED)                                # (what is done meanwhile does not count)
        self.wait(app, panel.save.isEnabled)
        path = tmp_path / "out" / "mix.wav"
        assert panel.saved.text() == f"Saved {path}" and list(path.parent.iterdir()) == [path]
        out, rate = sf.read(path)
        assert out.shape == (4 * SR, 2) and rate == SR and np.std(out) == pytest.approx(0.1, rel=0.1)      # the two, alike
        panel.mixer.move("bass", 0.5, SONG)
        asked = self.ask(monkeypatch, "")
        click(panel.save)
        assert asked == [str(path.parent / "Song 1 (my mix).wav")] and panel.save.isEnabled()              # cancelled
        self.ask(monkeypatch, path.with_name("again.wav"))
        click(panel.save)
        self.wait(app, panel.save.isEnabled)
        assert "Saved" in panel.saved.text() and sf.info(path.with_name("again.wav")).frames == 4 * SR
        panel.state.set_focus(2)
        assert not panel.saved.text()                               # that was of the other song

    def test_as_the_sliders_are_when_it_is_asked_for(self, app, panel, tmp_path):
        """And not when its turn comes. One at a time."""
        import threading

        import soundfile as sf

        go, writer = threading.Event(), panel.mixer.writer
        writer._thread.submit(go.wait, 10)
        panel.mixer.choose("Bass and drums")
        writer.write(tmp_path / "a.wav", panel.mixer.recipe(1))
        writer.write(tmp_path / "b.wav", panel.mixer.recipe(1))
        assert writer.busy
        panel.mixer.choose(RECORDED)
        go.set()
        self.wait(app, lambda: not writer.busy)
        assert np.std(sf.read(tmp_path / "a.wav")[0]) == pytest.approx(0.1, rel=0.1) and not (tmp_path / "b.wav").exists()

    def test_never_over_a_song_nor_among_the_parts(self, app, panel, store, tmp_path, monkeypatch):
        song = tmp_path / "music" / "song.wav"
        before = song.read_bytes()
        (tmp_path / "link").symlink_to(tmp_path / "music")
        for answer in (song, tmp_path / "music" / "song", tmp_path / "link" / "song.wav", tmp_path / "music" / ".." / "music" / "song.wav"):
            self.ask(monkeypatch, answer)
            click(panel.save)
            assert "is a song of your library" in panel.saved.text() and panel.save.isEnabled()
        self.ask(monkeypatch, store.path(1) / "mix.wav")
        click(panel.save)
        assert "separated parts" in panel.saved.text() and not panel.mixer.writer.busy and not (store.path(1) / "mix.wav").exists()
        assert song.read_bytes() == before

    def test_what_goes_wrong_is_said(self, app, panel, tmp_path, monkeypatch):
        self.ask(monkeypatch, tmp_path / "nowhere" / "mix.wav")
        click(panel.save)
        self.wait(app, panel.save.isEnabled)
        assert panel.saved.text().startswith("Could not save: ")
        self.ask(monkeypatch, tmp_path / "mix.wav")
        monkeypatch.setattr(panel.mixer, "recipe", lambda _tid: None)
        click(panel.save)
        assert "cannot be mixed" in panel.saved.text()

    def test_at_quit_it_stops(self, app, panel, tmp_path, monkeypatch):
        import threading

        render, begun, go = M.MixSource.render, threading.Event(), threading.Event()
        monkeypatch.setattr(M.MixSource, "render", lambda source, n, wait=False: (begun.set(), go.wait(10), render(source, n, wait))[2])
        self.ask(monkeypatch, tmp_path / "mix.wav")
        click(panel.save)
        assert begun.wait(10)
        threading.Timer(0.1, go.set).start()
        panel.mixer.shutdown()
        assert not list(tmp_path.glob("mix*"))
        panel.mixer.writer.write(tmp_path / "mix.wav", panel.mixer.recipe(1))       # too late: nothing, and no error
        assert not list(tmp_path.glob("mix*"))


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
