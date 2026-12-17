"""Meters: the measures of the playing song at the playing instant, like an amplifier's VU meters.

- Levels: the ten scalar measures as percentiles of the selection (50 % = typical), with real
  values on the scale; fast rise, slow fall, peak-hold marks.
- Spectrum: 64 mel bands in dB.
- Harmony: 12 pitch-class bars, a wheel on the circle of fifths, or pitch over octaves (C1–B7) as a
  grid (pitch class × octave) or a spiral, showing energy or notes, with the register and the bass.
- Space: centre-zero meters for the first components of the current space (0 = the selection's
  average sound) and a lamp with the current sound state. The components come from the per-frame
  values placed in the space by its model; a context space has no model (its coordinates come from
  the states around each beat, not from the sound), so its meters read the playing beat's stored
  coordinates instead, moving once a beat.

Values come from the per-frame analysis of the song (shared with Timelines; about a second after a
song starts). The panel only animates while it is visible and something moves.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QSpinBox,
                               QVBoxLayout, QWidget)

from ..analysis.meters import (FIFTHS, SPECTRUM_DB, Ballistics, LibraryScale, SongMeters, chroma_vector,
                               format_value, short_label, spectrum_level)
from ..analysis.timeline import PITCH_CLASSES
from ..embedding.measures import SCALARS
from ..features.pitch import MIDI_LOW, N_NOTES, N_OCTAVES, note_name
from .frames import beat_seconds
from .space_view import state_palette
from .state import AppState

COMPONENT_RANGE = 3.0     # centre-zero meters span ± this many times the selection's spread
LEVEL_COLOR = QColor("#5fd068")
NEG_COLOR, POS_COLOR = QColor("#4e9cf5"), QColor("#f5a623")


def _dim(widget: QWidget) -> QColor:
    c = QColor(widget.palette().color(QPalette.ColorRole.WindowText))
    c.setAlphaF(0.55)
    return c


def _track_bg(widget: QWidget) -> QColor:
    c = QColor(widget.palette().color(QPalette.ColorRole.WindowText))
    c.setAlphaF(0.10)
    return c


def _small_font(widget: QWidget, scale: float = 0.8) -> QFont:
    f = QFont(widget.font())
    f.setPointSizeF(max(6.0, f.pointSizeF() * scale))
    return f


def _label_width(widget: QWidget, labels: list[str], width: float) -> float:
    """Room for the longest label (at most 45 % of the width; longer ones are elided)."""
    fm = widget.fontMetrics()
    return min(max((fm.horizontalAdvance(t) for t in labels), default=0) + 10.0, width * 0.45)


def _fifths_color(i: int) -> QColor:
    """Colour of the i-th step on the circle of fifths (neighbouring keys get neighbouring hues)."""
    return QColor.fromHsvF((i / 12.0) % 1.0, 0.55, 0.95)


class _Meter(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, False)


class LevelsMeter(_Meter):
    """Horizontal bars, one per scalar measure, scaled as percentiles of the selection."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ball = Ballistics(len(SCALARS))
        self.raw = np.full(len(SCALARS), np.nan)
        self.scale: LibraryScale | None = None
        self.setMinimumHeight(len(SCALARS) * 22)
        self.setToolTip("Each bar is a percentile of the selection: 50 % is a typical moment, 90 % "
                        "higher than nine moments in ten.\nTicks mark 10, 50 and 90 %, labelled with "
                        "real values; the thin mark is the recent peak.")

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, n = self.width(), len(SCALARS)
        row = self.height() / n
        label_w, value_w = _label_width(self, [short_label(m) for m in SCALARS], w), 78.0
        x0, x1 = label_w, max(label_w + 20.0, w - value_w - 6)
        bar_h = min(14.0, row * 0.48)
        small, text, dim = _small_font(self), self.palette().color(QPalette.ColorRole.WindowText), _dim(self)
        show_ticks = row >= 30
        for i, name in enumerate(SCALARS):
            y = i * row + (row * 0.12 if show_ticks else (row - bar_h) / 2)
            bar = QRectF(x0, y, x1 - x0, bar_h)
            p.setPen(text)
            p.setFont(self.font())
            p.drawText(QRectF(0, y - 4, label_w - 8, bar_h + 8),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       self.fontMetrics().elidedText(short_label(name), Qt.TextElideMode.ElideRight,
                                                     int(label_w - 8)))
            p.fillRect(bar, _track_bg(self))
            v = float(np.clip(self.ball.value[i], 0, 1))
            p.fillRect(QRectF(x0, y, bar.width() * v, bar_h), LEVEL_COLOR)
            pk = float(np.clip(self.ball.peak[i], 0, 1))
            p.setPen(QPen(text, 2))
            p.drawLine(QPointF(x0 + bar.width() * pk, y - 1), QPointF(x0 + bar.width() * pk, y + bar_h + 1))
            p.setPen(QPen(dim, 1))
            for q in (0.1, 0.5, 0.9):
                x = x0 + bar.width() * q
                p.drawLine(QPointF(x, y + bar_h), QPointF(x, y + bar_h + 3))
                if show_ticks and self.scale is not None:
                    p.setFont(small)
                    p.drawText(QRectF(x - 40, y + bar_h + 2, 80, row - bar_h - 2),
                               Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                               format_value(name, self.scale.value_at(name, q)))
            p.setPen(text)
            p.setFont(self.font())
            p.drawText(QRectF(x1 + 6, y - 4, value_w, bar_h + 8),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, format_value(name, self.raw[i]))
        p.end()


class SpectrumMeter(_Meter):
    """Bars per mel band on a fixed dB scale, with peak marks."""

    def __init__(self, n_bands: int, fmin: float, fmax: float, parent=None):
        super().__init__(parent)
        import librosa

        self.ball = Ballistics(n_bands)
        self.centres = librosa.mel_frequencies(n_bands + 2, fmin=fmin, fmax=fmax)[1:-1]
        self.setMinimumHeight(110)
        self.setToolTip(f"Level per mel band, {SPECTRUM_DB[0]:.0f} to +{SPECTRUM_DB[1]:.0f} dB on the "
                        "program's fixed scale (so songs compare); thin marks are recent peaks.")

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        small, dim = _small_font(self), _dim(self)
        p.setFont(small)
        left, bottom = 30.0, 14.0
        area = QRectF(left, 4, max(10.0, self.width() - left - 4), max(10.0, self.height() - bottom - 6))
        lo, hi = SPECTRUM_DB
        p.setPen(QPen(dim, 1, Qt.PenStyle.DotLine))
        for db in range(int(lo), int(hi) + 1, 30):
            y = area.bottom() - area.height() * (db - lo) / (hi - lo)
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            p.drawText(QRectF(0, min(max(0.0, y - 8), self.height() - 16), left - 4, 16),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{db:+d}" if db else "0")
        grad = QLinearGradient(0, area.bottom(), 0, area.top())
        grad.setColorAt(0.0, QColor("#2e9d4a"))
        grad.setColorAt(0.6, QColor("#c9d43a"))
        grad.setColorAt(0.85, QColor("#f5a623"))
        grad.setColorAt(1.0, QColor("#f25f5c"))
        n = len(self.ball.value)
        bw = area.width() / n
        gap = 1.0 if bw > 3 else 0.0
        text = self.palette().color(QPalette.ColorRole.WindowText)
        for i in range(n):
            v = float(np.clip(self.ball.value[i], 0, 1))
            x = area.left() + i * bw
            p.fillRect(QRectF(x, area.bottom() - area.height() * v, bw - gap, area.height() * v), grad)
            pk = float(np.clip(self.ball.peak[i], 0, 1))
            if pk > 0.01:
                y = area.bottom() - area.height() * pk
                p.fillRect(QRectF(x, y - 1, bw - gap, 2), text)
        p.setPen(dim)
        logc = np.log(self.centres)
        for f, label in ((100, "100"), (300, "300"), (1000, "1k"), (3000, "3k"), (10000, "10k")):
            if not self.centres[0] <= f <= self.centres[-1]:
                continue
            i = float(np.interp(np.log(f), logc, np.arange(n)))
            x = area.left() + (i + 0.5) * bw
            p.drawText(QRectF(x - 20, area.bottom() + 1, 40, bottom), Qt.AlignmentFlag.AlignCenter, label)
        p.end()


class HarmonyMeter(_Meter):
    """Pitch, in one of four modes:
    - "bars": the 12 pitch classes, C to B;
    - "wheel": the 12 on the circle of fifths, with an arrow at the tonal centre of what sounds
      (short when every pitch class sounds alike);
    - "grid": the 84 semitones C1–B7, pitch classes across and octaves up;
    - "spiral": the 84 on a chromatic spiral, C at the top, clockwise, the low octaves inside.
    The octave modes show energy or notes (whichever the panel feeds), and mark the register (a line
    across the grid, a diamond on the spiral) and the bass, the lowest strong note (outlined)."""

    TIPS = {
        "bars": "Strength of each pitch class (chroma, 1 = the strongest at this moment).",
        "wheel": "Pitch classes on the circle of fifths (C at the top, clockwise G, D, …); the arrow "
                 "points at the tonal centre of what sounds and grows the clearer it is.",
        "grid": "Every semitone from C1 to B7: pitch classes across, octaves up (scaled to the song). "
                "The dashed line is the register (mean pitch of the notes); the outlined cell is the "
                "bass (the lowest strong note).",
        "spiral": "Every semitone from C1 to B7 on a spiral: C at the top, clockwise C♯, D, …, one turn "
                  "per octave, the low octaves inside (scaled to the song). The diamond is the "
                  "register (mean pitch of the notes); the ring is the bass (the lowest strong note).",
    }
    HEIGHTS = {"bars": 110, "wheel": 190, "grid": 170, "spiral": 230}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ball = Ballistics(12, fall=0.25, hold=0.6)
        self.mode = "bars"
        self.register = float("nan")      # MIDI, for the octave modes
        self.bass = -1
        self.set_mode("bars")

    @property
    def wheel(self) -> bool:
        return self.mode == "wheel"

    def set_wheel(self, on: bool) -> None:
        self.set_mode("wheel" if on else "bars")

    def set_mode(self, mode: str) -> None:
        self.mode = mode if mode in self.TIPS else "bars"
        self.setMinimumHeight(self.HEIGHTS[self.mode])
        self.setToolTip(self.TIPS[self.mode])
        self.update()

    @property
    def octaves(self) -> bool:
        return self.mode in ("grid", "spiral")

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.octaves and len(self.ball.value) != N_NOTES:
            p.end()             # the first reading has not arrived yet
            return
        {"bars": self._paint_bars, "wheel": self._paint_wheel, "grid": self._paint_grid,
         "spiral": self._paint_spiral}[self.mode](p)
        p.end()

    def _note_color(self, k: int, v: float) -> QColor:
        """The note's pitch-class colour (as on the circle of fifths), stronger and more saturated the
        louder it is, so that a few strong notes stand out from many faint ones on any background."""
        v = float(np.clip(v, 0, 1))
        hue = (FIFTHS.index((MIDI_LOW + k) % 12) / 12.0) % 1.0
        c = QColor.fromHsvF(hue, 0.3 + 0.65 * v, 0.95 - 0.15 * v)
        c.setAlphaF(0.05 + 0.95 * v ** 0.8)
        return c

    def _paint_grid(self, p: QPainter) -> None:
        text = self.palette().color(QPalette.ColorRole.WindowText)
        small = _small_font(self, 0.85)
        p.setFont(small)
        left, bottom, right = 26.0, 16.0, 34.0
        area = QRectF(left, 4, max(10.0, self.width() - left - right), max(10.0, self.height() - bottom - 6))
        cw, ch = area.width() / 12, area.height() / N_OCTAVES
        values = np.clip(self.ball.value, 0, 1)
        for k in range(N_NOTES):
            o, pc = divmod(k, 12)
            cell = QRectF(area.left() + pc * cw + 1, area.bottom() - (o + 1) * ch + 1, cw - 2, ch - 2)
            p.fillRect(cell, _track_bg(self))
            p.fillRect(cell, self._note_color(k, float(values[k])))
        p.setPen(text)
        for pc in range(12):
            p.drawText(QRectF(area.left() + pc * cw, area.bottom() + 2, cw, bottom), Qt.AlignmentFlag.AlignCenter,
                       PITCH_CLASSES[pc])
        for o in range(N_OCTAVES):
            p.drawText(QRectF(0, area.bottom() - (o + 1) * ch, left - 4, ch),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"C{o + 1}")
        if self.bass >= 0:
            o, pc = divmod(self.bass - MIDI_LOW, 12)
            p.setPen(QPen(text, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(area.left() + pc * cw + 1, area.bottom() - (o + 1) * ch + 1, cw - 2, ch - 2))
        if np.isfinite(self.register):
            y = area.bottom() - (self.register - MIDI_LOW + 0.5) / 12 * ch
            if area.top() <= y <= area.bottom():
                pen = QPen(text, 1.5, Qt.PenStyle.DashLine)
                p.setPen(pen)
                p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
                p.setPen(text)
                p.drawText(QRectF(area.right() + 3, y - 8, right - 3, 16),
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, note_name(self.register))

    def _paint_spiral(self, p: QPainter) -> None:
        text = self.palette().color(QPalette.ColorRole.WindowText)
        p.setFont(_small_font(self, 0.85))
        cx, cy = self.width() / 2, self.height() / 2
        outer = max(20.0, min(self.width(), self.height()) / 2 - 18)
        inner = outer * 0.16

        def at(k: float, r_shift: float = 0.0) -> QPointF:
            """Position of semitone k (0 = C1, fractional allowed) on the spiral."""
            a = math.radians(-90 + 30 * k)
            r = inner + (outer - inner) * k / (N_NOTES - 1) + r_shift
            return QPointF(cx + r * math.cos(a), cy + r * math.sin(a))

        path = QPolygonF([at(k / 4) for k in range(4 * (N_NOTES - 1) + 1)])
        p.setPen(QPen(_track_bg(self), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(path)
        values = np.clip(self.ball.value, 0, 1)
        gap = (outer - inner) / N_OCTAVES          # distance between turns
        for k in range(N_NOTES):
            v = float(values[k])
            size = gap * (0.12 + 0.36 * v)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self._note_color(k, v))
            p.drawEllipse(at(k), size, size)
        p.setPen(text)
        for pc in range(12):
            a = math.radians(-90 + 30 * pc)
            c = QPointF(cx + (outer + 11) * math.cos(a), cy + (outer + 11) * math.sin(a))
            p.drawText(QRectF(c.x() - 14, c.y() - 8, 28, 16), Qt.AlignmentFlag.AlignCenter, PITCH_CLASSES[pc])
        dim = _dim(self)
        p.setPen(dim)
        for o in (1, 3, 5):                       # C2, C4, C6 just inside their dots, on the C ray
            c = at(12 * o, -gap * 0.5)
            p.drawText(QRectF(c.x() + 3, c.y() - 8, 26, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       f"C{o + 1}")
        if self.bass >= 0:
            p.setPen(QPen(text, 1.8))
            p.setBrush(Qt.BrushStyle.NoBrush)
            r = gap * 0.5
            p.drawEllipse(at(self.bass - MIDI_LOW), r, r)
        if np.isfinite(self.register):
            c = at(float(np.clip(self.register - MIDI_LOW, 0, N_NOTES - 1)))
            d = 5.0
            p.setPen(QPen(QColor("#121216"), 1))
            p.setBrush(text)
            p.drawPolygon(QPolygonF([QPointF(c.x(), c.y() - d), QPointF(c.x() + d, c.y()),
                                     QPointF(c.x(), c.y() + d), QPointF(c.x() - d, c.y())]))

    def _paint_bars(self, p: QPainter) -> None:
        small = _small_font(self, 0.9)
        p.setFont(small)
        bottom = 16.0
        area = QRectF(4, 4, self.width() - 8, max(10.0, self.height() - bottom - 6))
        bw = area.width() / 12
        text = self.palette().color(QPalette.ColorRole.WindowText)
        for pc in range(12):
            x = area.left() + pc * bw
            p.fillRect(QRectF(x + 2, area.top(), bw - 4, area.height()), _track_bg(self))
            v = float(np.clip(self.ball.value[pc], 0, 1))
            p.fillRect(QRectF(x + 2, area.bottom() - area.height() * v, bw - 4, area.height() * v),
                       _fifths_color(FIFTHS.index(pc)))
            pk = float(np.clip(self.ball.peak[pc], 0, 1))
            p.fillRect(QRectF(x + 2, area.bottom() - area.height() * pk - 1, bw - 4, 2), text)
            p.setPen(text)
            p.drawText(QRectF(x, area.bottom() + 2, bw, bottom), Qt.AlignmentFlag.AlignCenter, PITCH_CLASSES[pc])

    def _paint_wheel(self, p: QPainter) -> None:
        text = self.palette().color(QPalette.ColorRole.WindowText)
        p.setFont(_small_font(self, 0.9))
        cx, cy = self.width() / 2, self.height() / 2
        radius = max(10.0, min(self.width(), self.height()) / 2 - 18)
        inner = radius * 0.18

        def point(r: float, steps: float) -> QPointF:
            a = math.radians(-90 + 30 * steps)
            return QPointF(cx + r * math.cos(a), cy + r * math.sin(a))

        p.setPen(QPen(_track_bg(self), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), radius, radius)
        for i, pc in enumerate(FIFTHS):
            v = float(np.clip(self.ball.value[pc], 0, 1))
            outer = inner + (radius - inner) * v
            arc = [point(inner, i - 0.45 + 0.9 * j / 6) for j in range(7)]
            arc += [point(outer, i + 0.45 - 0.9 * j / 6) for j in range(7)]
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_fifths_color(i))
            p.drawPolygon(QPolygonF(arc))
            pk = float(np.clip(self.ball.peak[pc], 0, 1))
            p.setPen(QPen(text, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            r = inner + (radius - inner) * pk
            p.drawLine(point(r, i - 0.4), point(r, i + 0.4))
            p.setPen(text)
            c = point(radius + 10, i)
            p.drawText(QRectF(c.x() - 14, c.y() - 8, 28, 16), Qt.AlignmentFlag.AlignCenter, PITCH_CLASSES[pc])
        steps, strength = chroma_vector(self.ball.value)
        if strength > 0.02:
            pen = QPen(text, 2.5)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            tip = point(radius * min(1.0, strength * 2.0), steps)
            p.drawLine(QPointF(cx, cy), tip)
            p.setBrush(text)
            p.drawEllipse(tip, 3, 3)


class SpaceMeter(_Meter):
    """A lamp for the sound state, and centre-zero meters for the first components of the space."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ball = Ballistics(4, rise=0.05, fall=0.15, hold=0.0)
        self.raw = np.zeros(4)
        self.labels: list[str] = []
        self.lamp: tuple[QColor, str, str] | None = None     # colour, first line, second line
        self.lamp_note = ""
        self.setMinimumHeight(40 + 4 * 22)
        self.setToolTip("Where the sound is in the current space: 0 is the selection's average sound; the "
                        "scale is in units of the selection's spread along each component (ticks at ±1, ±2).")

    def set_components(self, labels: list[str]) -> None:
        if len(labels) != len(self.ball.value):
            self.ball = Ballistics(len(labels), rise=0.05, fall=0.15, hold=0.0)
            self.raw = np.zeros(len(labels))
        self.labels = labels
        self.setMinimumHeight(40 + max(1, len(labels)) * 22)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        text, dim = self.palette().color(QPalette.ColorRole.WindowText), _dim(self)
        w = self.width()
        # --- the state lamp ---
        lamp_h = 40.0
        if self.lamp is None:
            p.setPen(QPen(dim, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(18, lamp_h / 2), 11, 11)
            p.setPen(dim)
            p.drawText(QRectF(38, 0, w - 40, lamp_h), Qt.AlignmentFlag.AlignVCenter, self.lamp_note)
        else:
            color, line1, line2 = self.lamp
            p.setPen(QPen(text, 1))
            p.setBrush(color)
            p.drawEllipse(QPointF(18, lamp_h / 2), 11, 11)
            p.setPen(text)
            p.drawText(QRectF(38, 2, w - 40, lamp_h / 2), Qt.AlignmentFlag.AlignVCenter, line1)
            p.setPen(dim)
            p.setFont(_small_font(self, 0.9))
            p.drawText(QRectF(38, lamp_h / 2, w - 40, lamp_h / 2 - 2), Qt.AlignmentFlag.AlignVCenter, line2)
            p.setFont(self.font())
        # --- centre-zero meters ---
        n = len(self.labels)
        if not n:
            p.end()
            return
        row = (self.height() - lamp_h) / n
        label_w, value_w = _label_width(self, self.labels, w), 48.0
        x0, x1 = label_w, max(label_w + 20.0, w - value_w - 6)
        mid, half = (x0 + x1) / 2, (x1 - x0) / 2
        bar_h = min(14.0, row * 0.55)
        for k in range(n):
            y = lamp_h + k * row + (row - bar_h) / 2
            p.setPen(text)
            p.drawText(QRectF(0, y - 4, label_w - 8, bar_h + 8),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       self.fontMetrics().elidedText(self.labels[k], Qt.TextElideMode.ElideRight, int(label_w - 8)))
            p.fillRect(QRectF(x0, y, x1 - x0, bar_h), _track_bg(self))
            v = float(np.clip(self.ball.value[k], -1, 1))
            if v >= 0:
                p.fillRect(QRectF(mid, y, half * v, bar_h), POS_COLOR)
            else:
                p.fillRect(QRectF(mid + half * v, y, -half * v, bar_h), NEG_COLOR)
            p.setPen(QPen(dim, 1))
            for s in (-2, -1, 1, 2):
                x = mid + half * s / COMPONENT_RANGE
                p.drawLine(QPointF(x, y + bar_h), QPointF(x, y + bar_h + 3))
            p.setPen(QPen(text, 1))
            p.drawLine(QPointF(mid, y - 2), QPointF(mid, y + bar_h + 2))
            p.drawText(QRectF(x1 + 6, y - 4, value_w, bar_h + 8),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{self.raw[k]:+.1f}")
        p.end()


def _section(title: str, widget: QWidget, *controls: QWidget) -> QWidget:
    """A meter under a bold title, with its own controls on the title's line."""
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(2, 2, 2, 6)
    lay.setSpacing(2)
    head = QHBoxLayout()
    label = QLabel(title)
    font = label.font()
    font.setBold(True)
    label.setFont(font)
    head.addWidget(label, 1)
    for c in controls:
        head.addWidget(c)
    lay.addLayout(head)
    lay.addWidget(widget, 1)
    return box


class MetersPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._meters: SongMeters | None = None
        self._meters_key: tuple | None = None
        self._scale: LibraryScale | None = None
        self._last_pos: float | None = None
        self._clock = QElapsedTimer()
        self._palette: list[QColor] = []
        settings = QSettings()

        self.title = QLabel()
        self.title.setWordWrap(True)
        self.harmony_mode = QComboBox()
        self.harmony_mode.addItem("Bars", "bars")
        self.harmony_mode.addItem("Circle of fifths", "wheel")
        self.harmony_mode.addItem("Octaves: grid", "grid")
        self.harmony_mode.addItem("Octaves: spiral", "spiral")
        self.harmony_mode.setToolTip("How the Harmony meter shows pitch: the 12 pitch classes as bars or on the "
                                     "circle of fifths, or every semitone from C1 to B7 as a grid or a spiral")
        self.pitch_source = QComboBox()
        self.pitch_source.addItem("Energy", "energy")
        self.pitch_source.addItem("Notes", "notes")
        self.pitch_source.setToolTip("Energy: the level of each semitone, overtones included.\n"
                                     "Notes: the notes estimated from it (overtones explained away).")
        self.pitch_source.setCurrentIndex(max(0, self.pitch_source.findData(
            settings.value("meters/pitch_source", "notes"))))
        self.n_comp = QSpinBox(minimum=1, maximum=8, prefix="PC1–", suffix="")
        self.n_comp.setToolTip("Components of the current space shown")
        self.n_comp.setValue(int(settings.value("meters/components", 4)))
        mode = settings.value("meters/harmony", "bars")
        self.harmony_mode.setCurrentIndex(max(0, self.harmony_mode.findData(mode)))

        cfg = state.project.cfg
        self.levels = LevelsMeter()
        self.spectrum = SpectrumMeter(cfg.n_mels, cfg.fmin, cfg.fmax)
        self.harmony = HarmonyMeter()
        self.harmony.set_mode(mode)
        self.pitch_source.setVisible(self.harmony.octaves)
        self.space = SpaceMeter()
        self._sections = [_section("Levels", self.levels), _section("Spectrum", self.spectrum),
                          _section("Harmony", self.harmony, self.pitch_source, self.harmony_mode),
                          _section("Space", self.space, self.n_comp)]
        self._columns = 0

        body = QWidget()
        self.grid = QGridLayout(body)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidget(body)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.title)
        layout.addWidget(self.scroll, 1)
        self._arrange()

        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

        self.harmony_mode.currentIndexChanged.connect(self._on_harmony_mode)
        self.pitch_source.currentIndexChanged.connect(self._on_pitch_source)
        self.n_comp.valueChanged.connect(self._on_n_comp)
        state.currentTrackChanged.connect(self._refresh)
        state.embeddingChanged.connect(self._on_embedding)
        state.positionChanged.connect(self._wake)
        state.frames.ready.connect(self._on_frames)
        state.frames.failed.connect(self._on_frames)
        self._refresh()

    # --- layout -----------------------------------------------------------------------

    def _arrange(self) -> None:
        columns = 2 if self.width() > 720 and self.width() > 1.1 * self.height() else 1
        if columns == self._columns:
            return
        self._columns = columns
        for s in self._sections:
            self.grid.removeWidget(s)
        for i in range(4):
            self.grid.setRowStretch(i, 0)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, 1 if columns == 2 else 0)
        stretch = [3, 2, 2, 2]
        for i, s in enumerate(self._sections):
            row, col = (i // 2, i % 2) if columns == 2 else (i, 0)
            self.grid.addWidget(s, row, col)
            self.grid.setRowStretch(row, max(self.grid.rowStretch(row), stretch[i]))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._arrange()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.state.frames.follow("meters", True)
        self._refresh()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self.state.frames.follow("meters", False)   # nothing shown: no song kept or prefetched for us
        self.state.frames.want("meters", [])

    # --- controls ---------------------------------------------------------------------

    def _on_harmony_mode(self) -> None:
        mode = self.harmony_mode.currentData()
        QSettings().setValue("meters/harmony", mode)
        self.harmony.set_mode(mode)
        self.pitch_source.setVisible(self.harmony.octaves)
        self._wake()

    def _on_pitch_source(self) -> None:
        QSettings().setValue("meters/pitch_source", self.pitch_source.currentData())
        self._wake()

    def _on_n_comp(self, n: int) -> None:
        QSettings().setValue("meters/components", n)
        self._update_components()
        self._wake()

    def _on_embedding(self, _emb) -> None:
        self._scale = None
        self._meters = None
        self._meters_key = None
        self._refresh()

    def _on_frames(self, track_id: int, *_):
        if track_id == self.state.current_track:
            self._refresh()

    # --- data -------------------------------------------------------------------------

    def _refresh(self, *_) -> None:
        """Make sure the playing song's analysis is there (or asked for), then redraw."""
        tid, emb = self.state.current_track, self.state.embedding
        if not self.isVisible():
            return
        if emb is not None and (self._scale is None or self._scale.name != emb.name):
            self._scale = LibraryScale(emb)
            self.levels.scale = self._scale
            self._update_components()
        frames = self.state.frames
        frames.want("meters", [tid] if tid >= 0 else [])
        if tid < 0:
            self._meters = None
            self.title.setText("Play a song: its measures show here as it plays.")
            self._set_lamp_note("")
            self._wake()
            return
        # The whole song's analysis, or the excerpt a walk asked for that covers the playing moment.
        pos = self.state.position
        ff = frames.at(tid, pos)
        if ff is None and not frames.pending_at(tid, pos):
            ff = frames.get(tid, beat_seconds(emb, tid))
        key = (tid, id(ff), emb.name if emb is not None else None)
        if self._meters is None or self._meters_key != key:
            self._meters = None
            if ff is None:
                err = frames.error(tid)
                self.title.setText(f"Could not analyse {self.state.label(tid)}: {err}" if err else
                                   f"Analysing {self.state.label(tid)} frame by frame…")
                return
            model = None
            if emb is not None:
                try:
                    model = self.state.get_model(emb.name)
                except Exception:  # noqa: BLE001 - components are then not shown
                    model = None
            self._meters = SongMeters(ff, model)
            self._meters_key = key
        self.title.setText(self.state.label(tid))
        self._wake()

    def _update_components(self) -> None:
        emb = self.state.embedding
        if emb is None:
            self.space.set_components([])
            return
        n = min(self.n_comp.value(), emb.coords.shape[1])
        self.space.set_components([f"PC{k + 1} {emb.component_label(k)}" for k in range(n)])

    def _set_lamp_note(self, note: str) -> None:
        self.space.lamp = None
        self.space.lamp_note = note

    # --- animation --------------------------------------------------------------------

    def _wake(self, *_) -> None:
        if self.isVisible() and not self.timer.isActive():
            self._clock.restart()
            self.timer.start()
            self._tick()

    def _tick(self) -> None:
        if not self.isVisible():
            self.timer.stop()
            return
        dt = min(0.1, max(0.001, self._clock.restart() / 1000.0))
        pos = self.state.position
        if self._meters is not None and not self._meters.frames.covers(pos):
            self._refresh()                        # past an excerpt (a walk's next piece of the song)
        targets = self._targets(pos)
        meters = [(self.levels, targets[0]), (self.spectrum, targets[1]), (self.harmony, targets[2]),
                  (self.space, targets[3])]
        for widget, target in meters:
            widget.ball.update(target, dt)
            widget.update()
        moved = self._last_pos is None or abs(pos - self._last_pos) > 1e-6
        self._last_pos = pos
        if not moved and all(w.ball.settled(t) for w, t in meters):
            self.timer.stop()

    def _targets(self, t: float) -> tuple[np.ndarray, ...]:
        n_comp = len(self.space.labels)
        if self._meters is None:
            self.levels.raw[:] = np.nan
            self.space.raw = np.zeros(n_comp)
            self.harmony.register, self.harmony.bass = float("nan"), -1
            return (np.zeros(len(SCALARS)), np.zeros(len(self.spectrum.ball.value)),
                    np.zeros(N_NOTES if self.harmony.octaves else 12), np.zeros(n_comp))
        r = self._meters.at(t)
        self.levels.raw = r.scalars
        scale = self._scale
        levels = np.array([scale.percentile(s, r.scalars[j]) for j, s in enumerate(SCALARS)]) \
            if scale is not None else np.full(len(SCALARS), np.nan)
        comps = np.zeros(n_comp)
        coords = r.coords if r.coords is not None else self._beat_coords(t)
        if coords is not None and scale is not None and n_comp:
            z = scale.standardise(coords)[:n_comp]
            self.space.raw = np.pad(z, (0, n_comp - len(z)))
            comps = np.clip(self.space.raw / COMPONENT_RANGE, -1, 1)
        else:
            self.space.raw = np.zeros(n_comp)
        self._update_lamp(t)
        pitch = np.clip(r.chroma, 0, 1)
        self.harmony.register, self.harmony.bass = float("nan"), -1
        if self.harmony.octaves:
            octave_values = r.notes if self.pitch_source.currentData() == "notes" else r.energy
            if octave_values is not None:
                pitch = octave_values
                self.harmony.register, self.harmony.bass = r.register, r.bass
            else:
                pitch = np.zeros(N_NOTES)
        return np.nan_to_num(levels), spectrum_level(r.spectrum), pitch, comps

    def _beat_coords(self, t: float) -> np.ndarray | None:
        """The playing beat's coordinates as stored in the space (a space without a model: a context
        space), or None when the song is not in it."""
        tid, emb = self.state.current_track, self.state.embedding
        if emb is None or tid < 0 or tid not in emb:
            return None
        return emb.coords[emb.segment_at(tid, t)]

    def _update_lamp(self, t: float) -> None:
        tid, emb = self.state.current_track, self.state.embedding
        if emb is None or emb.states is None:
            self._set_lamp_note("This space has no sound states.")
            return
        if tid not in emb:
            self._set_lamp_note("The song is not in this selection.")
            return
        row = emb.segment_at(tid, t)
        s = int(emb.states[row])
        if s < 0:
            self._set_lamp_note("Silence")
            return
        info = self.state.state_info(emb)
        if len(self._palette) != emb.n_states:
            self._palette = [QColor.fromRgbF(*c) for c in state_palette(emb.n_states)]
        color = self._palette[s]
        sure = f"sure {emb.state_confidence[row]:.0%} · " if emb.state_confidence is not None else ""
        share = f"{info.shares[s]:.1%} of the selection's time" if info is not None else ""
        words = info.words(s) if info is not None else ""
        self.space.lamp = (color, f"State {s}: {words}", sure + share)
        self.space.lamp_note = ""
