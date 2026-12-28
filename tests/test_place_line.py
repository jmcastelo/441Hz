"""The line that says how much there is, and where (`gui/place_line.py`)."""

import pytest
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import QApplication, QHBoxLayout, QPushButton, QWidget

from hz441.gui.place_line import PlaceLine

LONG = "in /media/disk/" + "/".join(f"a folder with a long name {n}" for n in range(9)) + "/Music"


@pytest.fixture
def line():
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    row = QHBoxLayout(window)
    line = PlaceLine()
    row.addWidget(line, 1)
    row.addWidget(QPushButton("Folders…"))
    window.show()

    def read(width):
        window.resize(width, 60)
        app.processEvents()
        doc = QTextDocument()
        doc.setHtml(line.text())
        assert window.width() == width and doc.idealWidth() <= line.width() + 8         # (its margins)
        return doc.toPlainText().replace("\xa0", " ")

    line.read = read
    yield line
    window.close()


def test_a_long_place_gets_shorter_and_the_window_no_wider(line):
    line.say("5 songs, 2 in the library", LONG)
    text = line.read(600)
    assert text.startswith("5 songs, 2 in the library   in /media") and text.endswith("Music") and "…" in text
    assert len(line.read(400)) < len(text) < len(line.read(900))


def test_how_much_there_is_can_always_be_read(line):
    line.say("5 songs, 2 in the library", LONG)
    least = line.window().minimumSizeHint().width()
    text = line.read(least)
    assert text.startswith("5 songs, 2 in the library   in ") and "…" in text and least < 500


def test_a_place_with_room_is_whole(line):
    line.say("5 songs", "in ~/Music <old> & new")
    assert line.read(700) == "5 songs   in ~/Music <old> & new"


def test_another_place(line):
    line.say("5 songs", LONG)
    line.read(500)
    line.say("6 songs", "in 2 music folders")
    assert line.read(500) == "6 songs   in 2 music folders"


def test_no_place(line):
    line.say("0 songs", "")
    assert line.read(300).strip() == "0 songs"
