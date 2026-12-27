"""Timelines in a file (*Save image…*): the chart as one drawing with its title (`chart_image`), the file itself (`image_file`), and the
button of the panel."""

import re

import numpy as np
import pytest

import test_score
import test_song_rows
from helpers import click, pick

app, state, ids, separate, read = (getattr(test_score, name) for name in ("app", "state", "ids", "separate", "read"))
panel, two = test_song_rows.panel, test_song_rows.two

RED, GREEN = "#ff0000", "#00ff00"


def pixels(image):
    """(high, wide, 3) red, green and blue."""
    from PySide6.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_RGB888)
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())[:, :3 * image.width()].reshape(image.height(), -1, 3).astype(int)


def rows_of(seen, colour):
    """The rows of an image with much of a colour in them."""
    rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    return np.flatnonzero((np.abs(seen - rgb).sum(2) < 60).mean(1) > 0.3)


# --- a chart as a drawing ------------------------------------------------------------------------


@pytest.fixture
def chart(app):
    """A green line 3 pixels thick along the middle, and a red one down the chart."""
    import pyqtgraph as pg
    import shiboken6
    from PySide6.QtCore import Qt

    view = pg.GraphicsLayoutWidget()
    view.setBackground("#101010")
    view.resize(400, 300)
    plot = view.addPlot(row=0, col=0)
    view.curve = plot.plot([0, 1], [0.5, 0.5], pen=pg.mkPen(GREEN, width=3))
    plot.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)
    view.line = pg.InfiniteLine(0.5, pen=pg.mkPen(RED, width=8, style=Qt.PenStyle.SolidLine))
    plot.addItem(view.line)
    view.show()
    for _ in range(3):              # (its axes find their width)
        app.processEvents()
        view.grab()
    yield view
    view.close()
    shiboken6.delete(view)


def saved(chart, path, *args, **kw):
    from PySide6.QtGui import QImage

    from hz441.gui.chart_image import ChartImage

    drawing = ChartImage(chart, *args, **kw)
    drawing.save(str(path))
    return drawing, pixels(QImage(str(path)))


def test_twice_as_fine_and_alike(app, chart, tmp_path):
    """The chart under the title, with twice the pixels and its lines as thick; on the screen it stays as it was."""
    drawing, seen = saved(chart, tmp_path / "a.png", "A title")
    assert (drawing.width, drawing.height) == (400, 300 + drawing.head) and seen.shape[:2] == (2 * drawing.height, 800)
    on_screen = pixels(chart.grab().toImage())
    thin, thick = rows_of(on_screen, GREEN), rows_of(seen, GREEN)
    assert len(thin) == 3 and abs(len(thick) - 6) <= 1
    assert thick.mean() == pytest.approx(2 * (drawing.head + thin.mean()), abs=2)
    app.processEvents()
    assert np.array_equal(pixels(chart.grab().toImage()), on_screen) and chart.curve.opts["pen"].widthF() == 3


def test_what_is_left_out(app, chart, tmp_path):
    """It is on the screen again afterwards, unless it was hidden."""
    is_red = lambda seen: bool((np.abs(seen - [255, 0, 0]).sum(2) < 60).any())
    assert is_red(saved(chart, tmp_path / "a.png", "A title")[1])
    assert not is_red(saved(chart, tmp_path / "b.png", "A title", unseen=[chart.line])[1]) and is_red(pixels(chart.grab().toImage()))
    chart.line.setVisible(False)
    saved(chart, tmp_path / "c.png", "A title", unseen=[chart.line])
    assert not is_red(pixels(chart.grab().toImage()))


def test_what_is_said_beside_the_title(chart, tmp_path):
    """Under it, if both do not fit on a line."""
    beside, seen = saved(chart, tmp_path / "a.png", "A title", "4 songs")
    under, lower = saved(chart, tmp_path / "b.png", "A title", "a long story " * 8)
    alone, _ = saved(chart, tmp_path / "c.png", "A title " * 30)
    assert beside.beside and not under.beside and beside.head == alone.head and under.head == beside.head + beside.line == int(under.head)

    def written(seen, top, bottom, left, right):
        return bool((seen[2 * int(top):2 * int(bottom), 2 * left:2 * right].sum(2) > 200).any())

    line = beside.line
    assert written(seen, 10, 10 + line, 0, 60) and not written(seen, 10, 10 + line, 150, 250) and written(seen, 10, 10 + line, 340, 400)
    assert written(lower, 10 + line, 10 + 2 * line, 0, 60) and not written(lower, 10, 10 + line, 340, 400)


def test_as_a_drawing_like_the_image(app, chart, tmp_path):
    """Seen from afar the SVG and the PNG are the same: also the numbers of the axes stand where they should."""
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    drawing, seen = saved(chart, tmp_path / "a.png", "A title", "4 songs", unseen=[chart.line])
    drawing.save(str(tmp_path / "a.svg"))
    image = QImage(800, int(2 * drawing.height), QImage.Format.Format_ARGB32)
    p = QPainter(image)
    QSvgRenderer(str(tmp_path / "a.svg")).render(p)
    p.end()

    def afar(seen):
        """The brightness of squares of 20 pixels."""
        h, w = (n // 20 * 20 for n in seen.shape[:2])
        return seen[:h, :w].mean(2).reshape(h // 20, 20, w // 20, 20).mean((1, 3))

    a, b = afar(seen), afar(pixels(image))
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.95 and np.abs(a - b).mean() < 2
    assert "A title" in (tmp_path / "a.svg").read_text()


# --- the file ------------------------------------------------------------------------------------


def test_letters_as_large_as_on_the_screen(app, tmp_path):
    """In a drawing too: a font has its size in points, and a file its own idea of how many pixels a point has."""
    from PySide6.QtGui import QFont, QFontInfo

    from hz441.gui.image_file import write

    font = QFont()
    font.setPointSizeF(12)

    def paint(p):
        p.setFont(font)
        p.drawText(10, 30, "Words")

    write(str(tmp_path / "a.svg"), 100, 50, paint)
    size, = re.findall(r'<text[^>]*font-size="([\d.]+)"', (tmp_path / "a.svg").read_text())
    assert float(size) == pytest.approx(QFontInfo(font).pixelSize(), abs=0.6)


@pytest.mark.parametrize("title, name", [("John Coltrane – Naima (take 5)", "John Coltrane – Naima (take 5)"), ("AC/DC: Who? <live>", "AC_DC_ Who_ _live_"),
                                         ("…And", "…And"), (".hidden.", "hidden"), ("a\nb\\c", "a_b_c")])
def test_a_song_as_the_name_of_a_file(title, name):
    from hz441.gui.image_file import file_name

    assert file_name(title) == name


# --- the button ----------------------------------------------------------------------------------


@pytest.fixture
def save(app, panel, tmp_path, monkeypatch):
    """Click *Save image…* and say where; what was asked, and the pixels of the file."""
    from PySide6.QtGui import QImage

    from hz441.gui import image_file, timelines_panel

    monkeypatch.setattr(timelines_panel.QMessageBox, "warning", lambda *said: pytest.fail(said[-1]))
    asked = []

    def save(name="a.png"):
        path = tmp_path / name
        monkeypatch.setattr(image_file.QFileDialog, "getSaveFileName", lambda _parent, _what, start, _kinds: (asked.append(start), (str(path), ""))[1])
        app.processEvents()
        click(panel.save)
        return asked[-1].rpartition("/")[2], pixels(QImage(str(path)))

    return save


def test_a_song_in_a_file(app, state, two, panel, save):
    """Under the name of the song, without the playhead and the line of the mouse; on the screen nothing changes."""
    pick(panel.mode, "song")
    panel._set_tracks(["spectrogram", "river", "measure:loudness"])
    panel._tracks_changed()
    state.set_current_track(two[0], 6.0)
    panel._move_playhead(6.0)
    for _ in range(3):              # (drawn, as on a screen: a curve finds its margins as it is painted)
        app.processEvents()
        panel.glw.grab()
    name, before = save()
    assert name == f"{state.label(two[0])} timelines.png" and before.shape[1] == 2 * panel.glw.width() and before.shape[0] > 2 * panel.glw.height()
    panel._move_playhead(15.0)
    screen, scale = pixels(panel.glw.grab().toImage()), panel.plots[2].vb.viewRange()
    panel._hover(panel.plots[1].sceneBoundingRect().center())
    assert np.array_equal(save()[1], before)
    panel._hide_cursor()                            # (as when the mouse goes to the button)
    assert np.array_equal(pixels(panel.glw.grab().toImage()), screen) and panel.plots[2].vb.viewRange() == scale
    panel._move_playhead(-1.0)
    assert not np.array_equal(pixels(panel.glw.grab().toImage()), screen)           # (it was there)


@pytest.mark.parametrize("key, called", [("river", "River of 2 songs.png"), ("spectrogram", "Spectrogram of 2 songs.png"),
                                         ("measure:loudness", "Loudness (dB) of 2 songs.png"), ("states", "Sound states of 2 songs.png")])
def test_several_songs_in_a_file(two, panel, save, key, called):
    """Each kind of picture, and it shows something."""
    pick(panel.source, key)
    name, seen = save()
    assert name == called and seen[2 * 60:, 400:].std() > 5


def test_the_stretch_in_sight(two, panel, save):
    """What is zoomed in on the screen is so in the file."""
    pick(panel.source, "spectrogram")
    whole = save()[1]
    panel.plots[0].setXRange(2, 4, padding=0)
    near = save()[1]
    assert near.shape == whole.shape and not np.array_equal(near, whole)


def test_a_drawing_of_the_timelines(two, panel, save, tmp_path):
    pick(panel.source, "river")
    save("a.svg")
    text = (tmp_path / "a.svg").read_text()
    assert "Saxophone" in text and f"viewBox=\"0 0 {panel.glw.width()} " in text and "River · 2 songs" in text


def test_nothing_to_save(state, two, panel):
    """No button to press without songs, or without a space."""
    from hz441.gui.timelines_panel import TimelinesPanel

    new = TimelinesPanel(state)
    assert not new.save.isEnabled()
    new.close()
    pick(panel.source, "river")
    assert panel.save.isEnabled()
    state.set_shown([])
    assert not panel.save.isEnabled()
    pick(panel.mode, "walk")
    assert not panel.save.isEnabled() and panel._image_name() == "walk timelines"
    pick(panel.mode, "song")
    assert panel.save.isEnabled()
    state.embedding = None
    panel._draw()
    assert not panel.save.isEnabled()


def test_a_file_that_cannot_be_written(two, panel, tmp_path, monkeypatch):
    """It is said; giving up saves nothing."""
    from hz441.gui import image_file, timelines_panel

    said, where = [], [str(tmp_path / "nowhere" / "a.png")]
    monkeypatch.setattr(timelines_panel.QMessageBox, "warning", lambda _parent, _title, text: said.append(text))
    monkeypatch.setattr(image_file.QFileDialog, "getSaveFileName", lambda *_a: (where[0], ""))
    pick(panel.source, "river")
    click(panel.save)
    assert len(said) == 1 and "nowhere" in said[0]
    where[0] = ""
    click(panel.save)
    assert len(said) == 1 and not list(tmp_path.glob("**/*.png"))
