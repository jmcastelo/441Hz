"""A few seconds of a song, as an example (`gui.preview`, M57): it begins at a moment, falls silent and stops at another. Whole songs of the
collection: `test_library_window.py`; what is played as an example: `test_chord_examples.py`."""

import pytest
from PySide6.QtCore import QObject, Signal

from helpers import said, wait
from hz441.gui import preview
from test_mixer import app  # noqa: F401 - fixture


class Sound(QObject):
    """In place of a file's sound: what it was asked to do, and as far as the test says."""
    ended = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.volume, self.position, self.settled, self.what = 1.0, 0.0, True, None

    def set_volume(self, volume):
        self.volume = volume

    def load(self, path, start, play):
        self.what, self.position = path, start

    def release(self):
        self.what = None

    shutdown = release


class Player(QObject):
    volumeChanged = Signal(float)

    def __init__(self):
        super().__init__()
        self.volume, self.others = 0.8, []


class State(QObject):
    soundStarted = Signal(str)


@pytest.fixture
def example(app, monkeypatch):  # noqa: F811
    monkeypatch.setattr(preview, "FileSound", Sound)
    made = preview.Preview(State(), Player(), name="example")
    made.told = said(made.state.soundStarted)
    yield made
    made.shutdown()


def at(example, t: float) -> float:
    """How loud it is once it has got there."""
    example._sound.position = t
    example._look()
    return example._sound.volume


def test_it_stops_at_its_end(example):
    """Falling silent over the last 0.3 s; as loud as the player's songs before."""
    example.play(7, "a.ogg", 30.0, 38.0)
    assert (example._sound.what, example._sound.position, example.song, example.told) == ("a.ogg", 30.0, 7, ["example"])
    assert [at(example, t) for t in (31.0, 37.7, 37.85)] == pytest.approx([0.8, 0.8, 0.4]) and example.playing
    changed = said(example.changed)
    assert at(example, 38.01) == 0 and not example.playing and example._sound.what is None and len(changed) == 1


def test_it_is_watched_while_it_plays(app, example):  # noqa: F811
    example.play(7, "a.ogg", 30.0, 38.0)
    example._sound.position = 38.2
    assert example._watch.isActive() and 10 <= example._watch.interval() < 100
    wait(app, lambda: not example.playing)
    assert not example._watch.isActive()


def test_the_next_one_is_as_loud(example):
    """Though the last one was falling silent."""
    example.play(7, "a.ogg", 30.0, 38.0)
    at(example, 37.9)
    example.play(8, "b.ogg", 5.0, 9.0)
    assert example._sound.volume == 0.8 and example.song == 8


def test_not_before_it_is_there(example):
    """While the file is being read, its moment is not known."""
    example.play(7, "a.ogg", 30.0, 38.0)
    example._sound.settled = False
    assert at(example, 60.0) == 0.8 and example.playing


def test_a_whole_song_is_not_watched(example):
    example.play(7, "a.ogg", 30.0, 38.0)
    example.play(8, "b.ogg")
    assert not example._watch.isActive() and at(example, 300.0) == 0.8 and example.playing


def test_two_of_them_are_not_one(example):
    """Each has its own name, or neither would stop for the other."""
    example.play(7, "a.ogg", 30.0, 38.0)
    example.state.soundStarted.emit("example")
    assert example.playing
    example.state.soundStarted.emit("preview")
    assert not example.playing


def test_at_quit(example):
    example.play(7, "a.ogg", 30.0, 38.0)
    changed = said(example.changed)
    example.shutdown()
    assert not example._watch.isActive() and example._sound.what is None and not example.playing and not changed
