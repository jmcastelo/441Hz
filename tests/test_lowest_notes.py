"""The note under a chord, C/E, in the band of the Timelines: its names, what is said under the mouse, and the option. (How it is told: test_chords.)"""

import numpy as np
import pytest

import test_score
from helpers import click, pick
from hz441.analysis.harmony import NONE
from hz441.chords import CLASSES, KINDS, NOTES
from hz441.chords.store import ChordStore
from hz441.gui import chord_band as C

app, state = test_score.app, test_score.state

SEVENTH, NO = KINDS.index("7"), -1


def beats(*rows):
    """The values of a series of chords, one a second: (chord, note under it) or (chord, note, kind)."""
    rows = [(*row, NO)[:3] for row in rows]
    return np.float32([[chord, 0.9, kind, 0.8, note, 0.7 if note >= 0 else 0] for chord, note, kind in rows])


@pytest.fixture
def drawn(app):
    """drawn(values, from, to, pixels, **how): the band seen between two beats, so many pixels to a beat, once it is drawn."""
    import pyqtgraph as pg

    views = []

    def drawn(values, start, end, pixels=100, **how):
        view = pg.PlotWidget()
        views.append(view)
        view.hideAxis("left")
        view.hideAxis("bottom")
        view.resize(round(pixels * (end - start)) + 2, 150)
        band = C.ChordBand(np.arange(float(len(values))), values, float(len(values)), **how)
        view.addItem(band)
        view.setYRange(0, 1, padding=0)
        view.setXRange(start, end, padding=0)
        view.show()
        app.processEvents()
        view.grab()
        return band

    yield drawn
    for view in views:
        view.close()


def names_of(band, pixels=100):
    """[(name, the beat in sight at which it begins)]"""
    return [(name, round(x / pixels, 1)) for name, x in band.names]


FALLING = beats((0, NO), (0, NO), (0, 11), (0, 10), (0, NO), (21, 4))


def test_a_bass_that_falls_under_a_chord(drawn):
    """The chord once, then only what lies under it, back to its root; another chord starts with its own name."""
    assert names_of(drawn(FALLING, 0, 6)) == [("C", 0), ("/B", 2), ("/B♭", 3), ("/C", 4), ("Am/E", 5)]
    assert names_of(drawn(FALLING, 0, 6, lowest=False)) == [("C", 0), ("Am", 5)]


def test_the_first_name_in_sight(drawn):
    """Of a chord that began before, with the note under it at that place."""
    assert names_of(drawn(FALLING, 3, 6)) == [("C/B♭", 0), ("/C", 1), ("Am/E", 2)]


def test_a_note_under_a_later_chord(drawn):
    """C lies under A minor, the second chord, which is seen from its second beat on."""
    values = beats((7, NO), (7, NO), (21, NO), (21, 0), (21, 0), (21, NO))
    assert names_of(drawn(values, 0, 6)) == [("G", 0), ("Am", 2), ("/C", 3), ("/A", 5)]
    assert names_of(drawn(values, 3, 6)) == [("Am/C", 0), ("/A", 2)]


def test_the_names_are_painted(drawn):
    """Each at its place, along the foot of the band."""
    from PySide6.QtGui import QImage

    def ink(**how):
        """The columns that a name darkens, in a band all of one chord."""
        image = drawn(beats((0, NO), (0, NO), (0, 11), (0, 11)), 0, 4, **how).getViewWidget().grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
        x = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1, 4)[:, 2:398, :3].astype(int)
        return 2 + np.flatnonzero((np.abs(x - np.median(x, axis=1, keepdims=True)).sum(-1) > 150).any(0))

    with_notes, without = ink(), ink(lowest=False)
    assert len(without) and without.max() < 100
    more = np.setdiff1d(with_notes, without)
    assert len(more) > 5 and 200 <= more.min() < 210 and more.max() < 240


def test_a_seventh_over_another_note(drawn):
    band = drawn(beats((7, 11, SEVENTH), (7, NO, SEVENTH)), 0, 2)
    assert names_of(band) == [("G7/B", 0), ("/G", 1)] and not band.marks


def test_where_there_is_little_room(drawn):
    """The note goes first, then the seventh, which leaves its mark."""
    values, said = beats((7, 11, SEVENTH), *[(NONE, NO)] * 19), []
    for pixels in range(8, 60, 4):
        band = drawn(values, 0, 20, pixels)
        now = ([name for name, _ in band.names], len(band.marks))
        if not said or now != said[-1]:
            said.append(now)
    assert said == [([], 1), (["G"], 1), (["G7"], 0), (["G7/B"], 0)]


def test_notes_do_not_lie_on_each_other(drawn):
    """A note that changes with every beat is written as often as there is room for, and never past its chord."""
    values = beats(*[(0, NO), (0, 4)] * 20)
    places = [x for _, x in drawn(values, 0, 40, 10).names]
    assert 5 < len(places) < 30 and np.diff(places).min() >= 20 and places[-1] < 400 - 15
    assert len(drawn(values, 0, 40, 60).names) == 40


def test_what_is_said_of_it():
    times, values = np.arange(3.0), beats((0, 4), (7, 11, SEVENTH), (0, NO))
    assert C.describe(times, values, 0.5) == "C/E: C major over E, 63 % sure (C major, 90 %)"
    assert C.describe(times, values, 1.5) == "G7/B: G major with a minor seventh over B, 50 % sure (G major, 90 %)"
    assert C.describe(times, values, 2.5) == "C major, 90 % sure"
    assert C.describe(times, values, 0.5, lowest=False) == "C major, 90 % sure"
    assert C.describe(times, values, 1.5, lowest=False) == "G7: G major with a minor seventh, 72 % sure (G major, 90 %)"


# --- the option --------------------------------------------------------------------------------


@pytest.fixture
def songs(state, monkeypatch, tmp_path):
    """Three songs: C major over E, heard in full; F major, before the lowest notes were asked for; and one not heard."""
    monkeypatch.setattr(state.project, "heard", ChordStore(tmp_path / "heard"))         # (the test library is everybody's)
    tids = sorted(state.project.tracks())[:3]

    def sure(k, among):
        return np.log(np.eye(among)[[k] * 40] * 0.9 + 0.001)

    for tid, chord in zip(tids, (0, 5)):
        for network in ("btc", "tsumugi"):
            state.project.heard.save(tid, network, sure(chord, CLASSES), 0.0, 1.0)
    state.project.heard.save(tids[0], "lowest", sure(4, NOTES), 0.0, 1.0)
    return tids


@pytest.fixture
def panel(app, state, songs):
    import shiboken6
    from PySide6.QtCore import QSettings

    from hz441.gui.timelines_panel import TimelinesPanel

    QSettings().remove("timelines")

    def make():
        panel = TimelinesPanel(state)
        panel.resize(1000, 500)
        panel._on_embedding(state.embedding)
        panel._set_tracks(["chords"])
        panel._draw()
        panel.show()
        app.processEvents()
        panels.append(panel)
        return panel

    panels = []
    state.set_focus(songs[0])
    first = make()
    first.make = make
    yield first
    for p in panels:
        p.close()
        shiboken6.delete(p)
    QSettings().remove("timelines")


def names(app, panel):
    app.processEvents()
    panel.glw.grab()
    band = next(item for item in panel.plots[0].items if isinstance(item, C.ChordBand))
    return {name for name, _ in band.names}


def test_the_option_writes_them_or_not(app, songs, panel):
    """And it is remembered."""
    assert not panel.lowest.isHidden() and panel.lowest.isChecked() and names(app, panel) == {"C/E"}
    assert "over E" in panel._chord_text(songs[0], 5.0)
    click(panel.lowest)
    assert names(app, panel) == {"C"} and "over" not in panel._chord_text(songs[0], 5.0)
    assert not panel.lowest.isHidden()                      # to tick it again
    assert not panel.make().lowest.isChecked()
    click(panel.lowest)
    assert names(app, panel) == {"C/E"} and panel.make().lowest.isChecked()


def test_the_option_is_there_only_where_it_does_something(app, state, songs, panel):
    for song, there in ((1, False), (0, True), (2, False), (0, True)):
        state.set_focus(songs[song])
        assert panel.lowest.isHidden() != there, song
    panel._set_tracks(["states"])
    panel._draw()
    assert panel.lowest.isHidden()
    pick(panel.mode, "songs")
    pick(panel.source, "chords")
    state.set_shown(songs[1:])
    assert panel.lowest.isHidden()
    state.set_shown(songs)
    assert not panel.lowest.isHidden() and "over E" in panel._chord_text(songs[0], 5.0) and "over" not in panel._chord_text(songs[1], 5.0)
