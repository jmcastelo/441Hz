"""What the colours of a picture stand for, in little room: beside its name where songs stand side by side (`gui/side_names.py`).

A `Key` says it, for the songs that are shown: bars of colours, patches with a name, notes; and what may be compared from song to
song, and what may not. A picture makes its own (`pictures.Picture.key`). `lay` places it, `paint_key` draws it, on the screen
(`KeyView`) or in a saved image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QLinearGradient, QPainter
from PySide6.QtWidgets import QWidget

from ..analysis import keys as K
from .portrait_view import DIM, TEXT
from .rhythm_view import inferno

SIZE = 8.5              # points, as in the legends of the large pictures
STRIP = 8.0             # the height of a bar
PATCH = 0.7             # of the letters' height
BESIDE, APART = 4.0, 10.0       # pixels: from a patch to its name, from there to the next patch
STOPS = 16              # colours a gradient goes through


@dataclass(frozen=True)
class Bar:
    """A strip of colours, one flowing into the next from `low` to `high`; or, with `marks`, places side by side, each with its
    name under it ("": none)."""
    colours: tuple[QColor, ...]
    low: str = ""
    high: str = ""
    marks: tuple[str, ...] = ()


@dataclass(frozen=True)
class Key:
    bars: tuple[tuple[str, Bar], ...] = ()          # (what it is, the colours)
    patches: tuple[tuple[str, QColor], ...] = ()    # (whose, its colour)
    notes: tuple[str, ...] = ()
    same: tuple[str, ...] = ()                      # what means the same in every song …
    own: tuple[str, ...] = ()                       # … and what does in each song alone


def strength(low: str, high: str, start: float = 0.0) -> Bar:
    """The inferno colour map, from `start` (0–1) up."""
    return Bar(tuple(inferno(start + (1 - start) * i / STOPS) for i in range(STOPS + 1)), low, high)


def hues() -> Bar:
    """The twelve keys in their hues, by fifths; every other one is named."""
    return Bar(tuple(QColor.fromHslF(k / K.PLACES, 0.95, 0.53) for k in range(K.PLACES)),
               marks=tuple(name if k % 2 == 0 else "" for k, name in enumerate(K.TONICS)))


# --- where it goes -------------------------------------------------------------------------------


class Piece(NamedTuple):
    what: str | QColor | Bar        # a line, a patch, a strip
    at: QRectF
    dim: bool = False


def key_font(font: QFont) -> QFont:
    font = QFont(font)
    font.setPointSizeF(SIZE)
    return font


def _words(text: str, fm: QFontMetricsF, width: float) -> list[str]:
    """On as many lines as it takes."""
    lines: list[str] = []
    for word in text.split():
        if lines and fm.horizontalAdvance(f"{lines[-1]} {word}") <= width:
            lines[-1] += f" {word}"
        else:
            lines.append(word)
    return lines


def _in_rows(names: list[str], fm: QFontMetricsF, width: float) -> list[tuple[int, float]]:
    """(row, left) of each patch, laid as words are."""
    out, row, x = [], 0, 0.0
    for name in names:
        long = PATCH * fm.ascent() + BESIDE + fm.horizontalAdvance(name)
        if x and x + long > width:
            row, x = row + 1, 0.0
        out.append((row, x))
        x += long + APART
    return out


def lay(key: Key, fm: QFontMetricsF, width: float, height: float) -> list[Piece]:
    """Its pieces from (0, 0) down: bars, patches, notes. What finds no room is left out; of the patches it says how many."""
    line, side, out, y = fm.height(), PATCH * fm.ascent(), [], 0.0

    def write(text: str, x: float = 0.0, dim: bool = False, middle: bool = False) -> None:
        long = fm.horizontalAdvance(text)
        out.append(Piece(text, QRectF(min(max(0.0, x - long / 2), width - long) if middle else x, y, long, line), dim))

    for what, bar in key.bars:
        if y + 2 * line + (STRIP if bar.marks else 0) > height:
            return out
        write(what)
        y += line
        left = fm.horizontalAdvance(bar.low) + BESIDE if bar.low else 0.0
        right = fm.horizontalAdvance(bar.high) + BESIDE if bar.high else 0.0
        if bar.marks:
            out.append(Piece(bar, QRectF(0, y, width, STRIP)))
            y += STRIP
            for i, name in enumerate(bar.marks):
                if name:
                    write(name, (i + 0.5) * width / len(bar.marks), dim=True, middle=True)
        else:
            write(bar.low, dim=True)
            out.append(Piece(bar, QRectF(left, y + (line - STRIP) / 2, max(0.0, width - left - right), STRIP)))
            write(bar.high, width - right + BESIDE, dim=True)
        y += line
    rows, names = int((height - y) // line), [name for name, _ in key.patches]
    for shown in range(len(names), -1, -1):
        rest = [f"+{len(names) - shown}"] if shown < len(names) else []
        places = _in_rows(names[:shown] + rest, fm, width)
        if not places or places[-1][0] < rows:
            break
    top = y
    for (row, x), (name, colour) in zip(places, key.patches[:shown]):
        y = top + row * line
        out.append(Piece(colour, QRectF(x, y + fm.ascent() - side, side, side)))
        write(name, x + side + BESIDE)
    if places:
        y = top + places[-1][0] * line
        if rest and rows > 0:
            write(rest[0], places[-1][1], dim=True)
        y += line
    for note in key.notes:
        for text in _words(note, fm, width):
            if y + line > height:
                return out
            write(text, dim=True)
            y += line
    return out


# --- drawing it ----------------------------------------------------------------------------------


def paint_key(p: QPainter, key: Key, x: float, y: float, width: float, height: float) -> None:
    p.save()
    p.translate(x, y)
    p.setFont(key_font(p.font()))
    fm = QFontMetricsF(p.font())
    for what, at, dim in lay(key, fm, width, height):
        if isinstance(what, QColor):
            p.fillRect(at, what)
        elif isinstance(what, Bar) and what.marks:
            step = at.width() / len(what.colours)
            for i, colour in enumerate(what.colours):
                p.fillRect(QRectF(at.x() + i * step, at.y(), step, at.height()), colour)
        elif isinstance(what, Bar):
            shade = QLinearGradient(at.topLeft(), at.topRight())
            for i, colour in enumerate(what.colours):
                shade.setColorAt(i / (len(what.colours) - 1), colour)
            p.fillRect(at, shade)
        else:
            p.setPen(DIM if dim else TEXT)
            p.drawText(QPointF(at.x(), at.y() + fm.ascent()), what)
    p.restore()


class KeyView(QWidget):
    """A key on the screen."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.key = Key()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)      # (its place has a tooltip of its own)

    def set_key(self, key: Key) -> None:
        if key != self.key:
            self.key = key
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        paint_key(p, self.key, 0, 0, self.width(), self.height())
        p.end()
