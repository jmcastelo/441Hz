"""Meters: the measures of the playing song at the playing instant, like an amplifier's VU meters.

- Levels: the ten scalar measures as percentiles of the selection (50 % = typical), with real
  values on the scale; fast rise, slow fall, peak-hold marks.
- Spectrum: 64 mel bands in dB.
- Harmony: 12 pitch-class bars, a wheel on the circle of fifths or on the chromatic circle (with the
  chord's shape), or pitch over octaves (C1–B7) as a grid (pitch class × octave) or a spiral,
  showing energy or notes, with the register and the bass.
- Bass: the bass's 12 pitch classes (notes below C3, as shares of all the notes), as bars or on
  either circle.
- Timbre: the spectral outline the MFCCs encode, of the whole sound (filled) and of its percussive
  part (a line), centre-zero on a fixed dB scale.
- Groove: the song's rhythm wheel for the last group of beats, filled in as the playhead goes round,
  over the song's mean groove.
- Modulation: the modulation spectrum, 6 bands up and 5 rates across, as a heat grid.
- Space: centre-zero meters for the first components of the current space (0 = the selection's
  average sound) and a lamp with the current sound state. The components come from the per-frame
  values placed in the space by its model; a context space has no model (its coordinates come from
  the states around each beat, not from the sound), so its meters read the playing beat's stored
  coordinates instead, moving once a beat.

Values come from the per-frame analysis of the song (shared with Timelines; about a second after a
song starts). The panel only animates while it is visible and something moves; the meters shown are chosen in its
*Show* menu.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QMenu, QScrollArea,
                               QSpinBox, QToolButton, QVBoxLayout, QWidget)

from ..analysis.meters import (BASS_FULL, CHORD_LEVEL, FIFTHS, MOD_RANGE, SPECTRUM_DB, TIMBRE_DB, Ballistics,
                               LibraryScale, SongMeters, bass_level, chord_shape, chroma_vector, format_value,
                               groove_targets, modulation_level, short_label, spectrum_level, timbre_level)
from ..analysis.rhythm_wheel import STEPS, rhythm_scales, rhythm_wheel
from ..features.extract import MOD_BANDS, MOD_RATES
from ..analysis.timeline import PITCH_CLASSES
from ..embedding.measures import SCALARS
from ..features.pitch import MIDI_LOW, N_NOTES, N_OCTAVES, note_name
from .frames import beat_seconds
from .state import AppState

COMPONENT_RANGE = 3.0     # centre-zero meters span ± this many times the selection's spread
LEVEL_COLOR = QColor("#5fd068")
NEG_COLOR, POS_COLOR = QColor("#4e9cf5"), QColor("#f5a623")
CHORD_FLOOR = 0.15        # the chromatic circle draws the chord when its strongest pitch class is this full
HEAT = ((0.0, "#1d2a44"), (0.35, "#2e9d4a"), (0.65, "#c9d43a"), (0.85, "#f5a623"), (1.0, "#f25f5c"))
SECTIONS = ("Levels", "Spectrum", "Harmony", "Bass", "Timbre", "Groove", "Modulation", "Space")
STRETCH = {"Levels": 3, "Spectrum": 2, "Harmony": 2, "Bass": 2, "Timbre": 2, "Groove": 2, "Modulation": 2,
           "Space": 2}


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


def _heat(v: float) -> QColor:
    """A colour from dark blue (0) through green and yellow to red (1)."""
    v = float(np.clip(v, 0, 1))
    for (a, ca), (b, cb) in zip(HEAT[:-1], HEAT[1:]):
        if v <= b:
            f = (v - a) / max(b - a, 1e-9)
            c0, c1 = QColor(ca), QColor(cb)
            return QColor.fromRgbF(c0.redF() + f * (c1.redF() - c0.redF()), c0.greenF() + f * (c1.greenF() - c0.greenF()),
                                   c0.blueF() + f * (c1.blueF() - c0.blueF()))
    return QColor(HEAT[-1][1])


def _mel_centres(n_bands: int, fmin: float, fmax: float) -> np.ndarray:
    import librosa

    return librosa.mel_frequencies(n_bands + 2, fmin=fmin, fmax=fmax)[1:-1]


def _frequency_labels(p: QPainter, area: QRectF, centres: np.ndarray, height: float) -> None:
    """100 Hz, 300 Hz, 1k, 3k, 10k under bands laid out evenly across `area`."""
    n, logc = len(centres), np.log(centres)
    bw = area.width() / n
    for f, label in ((100, "100"), (300, "300"), (1000, "1k"), (3000, "3k"), (10000, "10k")):
        if not centres[0] <= f <= centres[-1]:
            continue
        i = float(np.interp(np.log(f), logc, np.arange(n)))
        x = area.left() + (i + 0.5) * bw
        p.drawText(QRectF(x - 20, area.bottom() + 1, 40, height), Qt.AlignmentFlag.AlignCenter, label)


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
        self.ball = Ballistics(n_bands)
        self.centres = _mel_centres(n_bands, fmin, fmax)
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
        _frequency_labels(p, area, self.centres, bottom)
        p.end()


class HarmonyMeter(_Meter):
    """Pitch, in one of five modes:
    - "bars": the 12 pitch classes, C to B;
    - "wheel": the 12 on the circle of fifths, with an arrow at the tonal centre of what sounds
      (short when every pitch class sounds alike);
    - "chromatic": the 12 in order of pitch, C to B clockwise, the strong ones joined by a polygon:
      the chord's shape;
    - "grid": the 84 semitones C1–B7, pitch classes across and octaves up;
    - "spiral": the 84 on a chromatic spiral, C at the top, clockwise, the low octaves inside.
    The octave modes show energy or notes (whichever the panel feeds), and mark the register (a line
    across the grid, a diamond on the spiral) and the bass, the lowest strong note (outlined)."""

    TIPS = {
        "bars": "Strength of each pitch class (chroma, 1 = the strongest at this moment).",
        "wheel": "Pitch classes on the circle of fifths (C at the top, clockwise G, D, …); the arrow "
                 "points at the tonal centre of what sounds and grows the clearer it is.",
        "chromatic": "Pitch classes in order of pitch (C at the top, clockwise C♯, D, … B), coloured as on the "
                     f"circle of fifths. The polygon on the rim joins those at least {CHORD_LEVEL:.0%} as strong "
                     "as the strongest: the shape of the chord, the same for every chord of a kind, only turned "
                     "(a major triad is always the same triangle).",
        "grid": "Every semitone from C1 to B7: pitch classes across, octaves up (scaled to the song). "
                "The dashed line is the register (mean pitch of the notes); the outlined cell is the "
                "bass (the lowest strong note).",
        "spiral": "Every semitone from C1 to B7 on a spiral: C at the top, clockwise C♯, D, …, one turn "
                  "per octave, the low octaves inside (scaled to the song). The diamond is the "
                  "register (mean pitch of the notes); the ring is the bass (the lowest strong note).",
    }
    HEIGHTS = {"bars": 110, "wheel": 190, "chromatic": 190, "grid": 170, "spiral": 230}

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
        {"bars": self._paint_bars, "wheel": self._paint_wheel, "chromatic": self._paint_chromatic,
         "grid": self._paint_grid, "spiral": self._paint_spiral}[self.mode](p)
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

    def _paint_chromatic(self, p: QPainter) -> None:
        self._paint_wheel(p, order=list(range(12)))

    def _paint_wheel(self, p: QPainter, order: list[int] = FIFTHS) -> None:
        """The 12 pitch classes as wedges round a circle in `order` (the circle of fifths: with the
        arrow; in order of pitch: with the chord's polygon)."""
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
        if order is not FIFTHS and float(np.max(self.ball.value[:12])) >= CHORD_FLOOR:
            corners = chord_shape(self.ball.value[:12])
            if len(corners) >= 2:                   # the chord's shape, on the rim, behind the wedges
                pen = QPen(_dim(self), 1.5)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.setPen(pen)
                fill = QColor(text)
                fill.setAlphaF(0.07)
                p.setBrush(fill)
                p.drawPolygon(QPolygonF([point(radius, order.index(pc)) for pc in corners]))
        for i, pc in enumerate(order):
            v = float(np.clip(self.ball.value[pc], 0, 1))
            outer = inner + (radius - inner) * v
            arc = [point(inner, i - 0.45 + 0.9 * j / 6) for j in range(7)]
            arc += [point(outer, i + 0.45 - 0.9 * j / 6) for j in range(7)]
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_fifths_color(FIFTHS.index(pc)))
            p.drawPolygon(QPolygonF(arc))
            pk = float(np.clip(self.ball.peak[pc], 0, 1))
            p.setPen(QPen(text, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            r = inner + (radius - inner) * pk
            p.drawLine(point(r, i - 0.4), point(r, i + 0.4))
            p.setPen(text)
            c = point(radius + 10, i)
            p.drawText(QRectF(c.x() - 14, c.y() - 8, 28, 16), Qt.AlignmentFlag.AlignCenter, PITCH_CLASSES[pc])
        if order is not FIFTHS:
            return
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


class BassMeter(HarmonyMeter):
    """The bass's 12 pitch classes (the notes below C3 folded into one octave, as shares of all the
    notes), as bars or on either circle; full at `BASS_FULL` of the notes in one pitch class."""

    TIPS = {
        "bars": f"The bass's pitch classes: the notes below C3 folded into one octave, as shares of all the notes "
                f"sounding (full at {BASS_FULL:.0%}). Tall bars: a strong bass on that note; none: no bass.",
        "wheel": "The bass's pitch classes on the circle of fifths (C at the top, clockwise G, D, …), as shares "
                 f"of all the notes (full at {BASS_FULL:.0%}); the arrow points at the bass's tonal centre.",
        "chromatic": "The bass's pitch classes in order of pitch (C at the top, clockwise C♯, D, … B), as shares "
                     f"of all the notes (full at {BASS_FULL:.0%}); the polygon joins the strong ones.",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.share = float("nan")        # the bass's share of all the notes

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if np.isfinite(self.share):
            p = QPainter(self)
            p.setPen(_dim(self))
            p.setFont(_small_font(self, 0.85))
            p.drawText(QRectF(4, 0, self.width() - 8, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                       f"bass {self.share:.0%} of the notes")
            p.end()


class TimbreMeter(_Meter):
    """The spectral outline the MFCCs encode, per mel band, centre-zero on ±`TIMBRE_DB`: the whole
    sound filled, its percussive part as a line."""

    def __init__(self, n_bands: int, fmin: float, fmax: float, parent=None):
        super().__init__(parent)
        self.n = n_bands
        self.ball = Ballistics(2 * n_bands, rise=0.03, fall=0.2, hold=0.0)
        self.centres = _mel_centres(n_bands, fmin, fmax)
        self.setMinimumHeight(120)
        self.setToolTip("Timbre: the outline of the spectrum that the timbre measures (MFCCs) encode, its level "
                        f"removed, from −{TIMBRE_DB:.0f} to +{TIMBRE_DB:.0f} dB about the sound's mean level. "
                        "Filled: the whole sound (bright sounds rise to the right, dark ones fall; humps are "
                        "formants and resonances). Line: the percussive part, the drums' own colour (kick "
                        "low, hi-hats and cymbals high).")

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        small, dim, text = _small_font(self), _dim(self), self.palette().color(QPalette.ColorRole.WindowText)
        p.setFont(small)
        left, bottom = 30.0, 14.0
        area = QRectF(left, 4, max(10.0, self.width() - left - 4), max(10.0, self.height() - bottom - 6))
        mid, half = area.center().y(), area.height() / 2
        p.setPen(QPen(dim, 1, Qt.PenStyle.DotLine))
        for db in (-TIMBRE_DB / 2, TIMBRE_DB / 2):
            y = mid - half * db / TIMBRE_DB
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
        for db in (-TIMBRE_DB, 0.0, TIMBRE_DB):
            y = mid - half * db / TIMBRE_DB
            p.drawText(QRectF(0, min(max(0.0, y - 8), self.height() - 16), left - 4, 16),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{db:+.0f}" if db else "0")
        p.setPen(QPen(text, 1))
        p.drawLine(QPointF(area.left(), mid), QPointF(area.right(), mid))
        bw = area.width() / self.n
        xs = [area.left() + (i + 0.5) * bw for i in range(self.n)]
        sound = np.clip(self.ball.value[:self.n], -1, 1)
        drums = np.clip(self.ball.value[self.n:], -1, 1)
        fill = QColor(LEVEL_COLOR)
        fill.setAlphaF(0.55)
        poly = [QPointF(xs[0], mid)] + [QPointF(x, mid - half * v) for x, v in zip(xs, sound)] + [QPointF(xs[-1], mid)]
        p.setPen(QPen(LEVEL_COLOR, 1.5))
        p.setBrush(fill)
        p.drawPolygon(QPolygonF(poly))
        if np.any(drums):
            p.setPen(QPen(POS_COLOR, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolyline(QPolygonF([QPointF(x, mid - half * v) for x, v in zip(xs, drums)]))
        p.setPen(dim)
        _frequency_labels(p, area, self.centres, bottom)
        p.setPen(LEVEL_COLOR)
        p.drawText(QRectF(area.right() - 90, area.top(), 86, 14), Qt.AlignmentFlag.AlignRight, "sound")
        p.setPen(POS_COLOR)
        p.drawText(QRectF(area.right() - 90, area.top() + 13, 86, 14), Qt.AlignmentFlag.AlignRight, "percussion")
        p.end()


class GrooveMeter(_Meter):
    """The song's rhythm wheel for one group of beats (`analysis.rhythm_wheel`): 8 places a beat round a
    circle, each as strong as the drums hit there, the places the playhead has passed from this group
    and the others from the group before; a hand at the playing moment, and the song's mean groove as
    a faint outline."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ball = Ballistics(4 * STEPS, rise=0.02, fall=0.25, hold=0.0)
        self.hand: float | None = None
        self.signature: np.ndarray | None = None
        self.caption = ""
        self.note = ""
        self.setMinimumHeight(190)
        self.setToolTip("Groove: the rhythm inside the beats of one bar-like group (4 beats, or 3), 8 places a "
                        "beat clockwise from twelve o'clock, each as long as the drums hit there (the song's "
                        "rhythm wheel, as in Portraits). The places behind the hand are this group's, those "
                        "ahead the group before's; the faint outline is the song's mean groove. Where a group "
                        "starts is a guess: the beat with the strongest hits is put at the top.")

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        text, dim = self.palette().color(QPalette.ColorRole.WindowText), _dim(self)
        p.setFont(_small_font(self, 0.9))
        cx, cy = self.width() / 2, self.height() / 2
        radius = max(10.0, min(self.width(), self.height()) / 2 - 18)
        inner = radius * 0.22
        n = len(self.ball.value)
        group = max(1, n // STEPS)

        def point(r: float, a: float) -> QPointF:          # a: share of the turn, clockwise from the top
            ang = 2 * math.pi * a - math.pi / 2
            return QPointF(cx + r * math.cos(ang), cy + r * math.sin(ang))

        p.setPen(QPen(_track_bg(self), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), radius, radius)
        p.drawEllipse(QPointF(cx, cy), inner, inner)
        if self.note:
            p.setPen(dim)
            p.drawText(QRectF(0, 0, self.width(), self.height()), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self.note)
            p.end()
            return
        for i in range(n):
            v = float(np.clip(self.ball.value[i], 0, 1))
            if v <= 0.005:
                continue
            a0, a1 = (i + 0.08) / n, (i + 0.92) / n
            outer = inner + (radius - inner) * v
            wedge = [point(inner, a0 + (a1 - a0) * j / 3) for j in range(4)]
            wedge += [point(outer, a1 - (a1 - a0) * j / 3) for j in range(4)]
            c = QColor(POS_COLOR if (i // STEPS) % 2 == 0 else QColor("#f7c46c"))
            c.setAlphaF(0.35 + 0.65 * v)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
            p.drawPolygon(QPolygonF(wedge))
        if self.signature is not None and len(self.signature) == n and self.signature.max() > 0:
            p.setPen(QPen(dim, 1.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            sig = np.clip(self.signature, 0, 1)
            p.drawPolygon(QPolygonF([point(inner + (radius - inner) * float(sig[i]), (i + 0.5) / n) for i in range(n)]))
        p.setPen(QPen(dim, 1))
        for q in range(group):
            p.drawLine(point(inner, q / group), point(radius, q / group))
            c = point(radius + 10, (q + 0.5 / STEPS) / group)
            p.drawText(QRectF(c.x() - 10, c.y() - 8, 20, 16), Qt.AlignmentFlag.AlignCenter, str(q + 1))
        if self.hand is not None:
            pen = QPen(text, 2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            a = self.hand / (2 * math.pi)
            p.drawLine(point(inner * 0.6, a), point(radius + 3, a))
        if self.caption:
            p.setPen(dim)
            p.drawText(QRectF(4, 0, self.width() - 8, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                       self.caption)
        p.end()


class ModulationMeter(_Meter):
    """The modulation spectrum as a heat grid: 6 frequency bands up, 5 rates of modulation across."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.bands, self.rates = len(MOD_BANDS) - 1, len(MOD_RATES) - 1
        self.ball = Ballistics(self.bands * self.rates, rise=0.05, fall=0.3, hold=0.0)
        self.setMinimumHeight(150)
        lo, hi = MOD_RANGE
        self.setToolTip("Modulation: how much each band of the sound flickers (rows, low to high) at each rate "
                        "(columns, slow to fast, in Hz): a tremolo or a Leslie lights the 3–12 Hz columns, "
                        "speech and chant the 3–6 Hz ones in the middle bands, rolls and cymbals the fast "
                        f"ones high up. Dark: no modulation; red: strong (log₁₀ power {lo:g} to {hi:g}).")

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        text = self.palette().color(QPalette.ColorRole.WindowText)
        p.setFont(_small_font(self, 0.85))
        left, bottom = 64.0, 30.0
        area = QRectF(left, 4, max(10.0, self.width() - left - 6), max(10.0, self.height() - bottom - 6))
        cw, ch = area.width() / self.rates, area.height() / self.bands
        values = np.clip(self.ball.value, 0, 1)

        def hz(f: float) -> str:
            return f"{f / 1000:g}k" if f >= 1000 else f"{f:g}"

        for b in range(self.bands):
            for r in range(self.rates):
                cell = QRectF(area.left() + r * cw + 1, area.bottom() - (b + 1) * ch + 1, cw - 2, ch - 2)
                p.fillRect(cell, _heat(float(values[b * self.rates + r])))
            p.setPen(text)
            p.drawText(QRectF(0, area.bottom() - (b + 1) * ch, left - 4, ch),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{hz(MOD_BANDS[b])}–{hz(MOD_BANDS[b + 1])}")
        for r in range(self.rates):
            p.drawText(QRectF(area.left() + r * cw, area.bottom() + 1, cw, 14), Qt.AlignmentFlag.AlignCenter,
                       f"{MOD_RATES[r]:g}–{MOD_RATES[r + 1]:g}")
        p.setPen(_dim(self))
        p.drawText(QRectF(area.left(), area.bottom() + 14, area.width(), 14), Qt.AlignmentFlag.AlignCenter,
                   "rate (Hz)")
        p.drawText(QRectF(0, area.bottom() + 14, left - 4, 14), Qt.AlignmentFlag.AlignRight, "band (Hz)")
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
        settings = QSettings()

        self.title = QLabel()
        self.title.setWordWrap(True)
        self.harmony_mode = QComboBox()
        self.harmony_mode.addItem("Bars", "bars")
        self.harmony_mode.addItem("Circle of fifths", "wheel")
        self.harmony_mode.addItem("Chromatic circle", "chromatic")
        self.harmony_mode.addItem("Octaves: grid", "grid")
        self.harmony_mode.addItem("Octaves: spiral", "spiral")
        self.harmony_mode.setToolTip("How the Harmony meter shows pitch: the 12 pitch classes as bars, on the "
                                     "circle of fifths or on the chromatic circle (in order of pitch, with the "
                                     "chord's shape), or every semitone from C1 to B7 as a grid or a spiral")
        self.bass_mode = QComboBox()
        self.bass_mode.addItem("Bars", "bars")
        self.bass_mode.addItem("Circle of fifths", "wheel")
        self.bass_mode.addItem("Chromatic circle", "chromatic")
        self.bass_mode.setToolTip("How the Bass meter shows the bass's pitch classes")
        self.bass_mode.setCurrentIndex(max(0, self.bass_mode.findData(settings.value("meters/bass", "bars"))))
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
        self.bass = BassMeter()
        self.bass.set_mode(self.bass_mode.currentData())
        self.timbre = TimbreMeter(cfg.n_mels, cfg.fmin, cfg.fmax)
        self.groove = GrooveMeter()
        self.modulation = ModulationMeter()
        self.space = SpaceMeter()
        self._wheel_key: tuple | None = None
        self._wheel = None                          # the playing song's rhythm wheel (`rhythm_wheel.Wheel`)
        self._rhythm_scales: tuple | None = None    # (id(emb), RhythmScales or None)
        self.meters = {"Levels": self.levels, "Spectrum": self.spectrum, "Harmony": self.harmony,
                       "Bass": self.bass, "Timbre": self.timbre, "Groove": self.groove,
                       "Modulation": self.modulation, "Space": self.space}
        controls = {"Harmony": (self.pitch_source, self.harmony_mode), "Bass": (self.bass_mode,),
                    "Space": (self.n_comp,)}
        self.sections = {name: _section(name, self.meters[name], *controls.get(name, ())) for name in SECTIONS}
        hidden = settings.value("meters/hidden", [])
        hidden = [hidden] if isinstance(hidden, str) else list(hidden or [])
        self.show_button = QToolButton(text="Show", popupMode=QToolButton.ToolButtonPopupMode.InstantPopup)
        self.show_button.setToolTip("Which meters the panel shows")
        menu = QMenu(self.show_button)
        self.show_actions = {}
        for name in SECTIONS:
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(name not in hidden)
            action.toggled.connect(self._on_shown)
            self.show_actions[name] = action
        self.show_button.setMenu(menu)
        self._columns = 0
        self._placed: tuple = ()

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
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(self.show_button, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)
        layout.addWidget(self.scroll, 1)
        self._arrange()

        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

        self.harmony_mode.currentIndexChanged.connect(self._on_harmony_mode)
        self.bass_mode.currentIndexChanged.connect(self._on_bass_mode)
        self.pitch_source.currentIndexChanged.connect(self._on_pitch_source)
        self.n_comp.valueChanged.connect(self._on_n_comp)
        state.currentTrackChanged.connect(self._refresh)
        state.embeddingChanged.connect(self._on_embedding)
        state.positionChanged.connect(self._wake)
        state.frames.ready.connect(self._on_frames)
        state.frames.failed.connect(self._on_frames)
        self._refresh()

    # --- layout -----------------------------------------------------------------------

    def shown(self) -> list[str]:
        """The meters shown, in order."""
        return [name for name in SECTIONS if self.show_actions[name].isChecked()]

    def _arrange(self) -> None:
        columns = 2 if self.width() > 720 and self.width() > 1.1 * self.height() else 1
        shown = tuple(self.shown())
        if columns == self._columns and shown == self._placed:
            return
        self._columns, self._placed = columns, shown
        for name, s in self.sections.items():
            self.grid.removeWidget(s)
            s.setVisible(name in shown)
        for i in range(len(SECTIONS)):
            self.grid.setRowStretch(i, 0)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, 1 if columns == 2 else 0)
        for i, name in enumerate(shown):
            row, col = (i // 2, i % 2) if columns == 2 else (i, 0)
            self.grid.addWidget(self.sections[name], row, col)
            self.grid.setRowStretch(row, max(self.grid.rowStretch(row), STRETCH[name]))

    def _on_shown(self, _on: bool = False) -> None:
        QSettings().setValue("meters/hidden", [n for n in SECTIONS if n not in self.shown()])
        self._arrange()
        self._wake()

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

    def _on_bass_mode(self) -> None:
        QSettings().setValue("meters/bass", self.bass_mode.currentData())
        self.bass.set_mode(self.bass_mode.currentData())
        self._wake()

    def _on_pitch_source(self) -> None:
        QSettings().setValue("meters/pitch_source", self.pitch_source.currentData())
        self._wake()

    def _on_n_comp(self, n: int) -> None:
        QSettings().setValue("meters/components", n)
        self._update_components()
        self._wake()

    def _on_embedding(self, _emb) -> None:
        self._wheel, self._wheel_key, self._rhythm_scales = None, None, None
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
        shown = self.shown()
        meters = [(self.meters[name], targets[name]) for name in shown]
        for widget, target in meters:
            widget.ball.update(target, dt)
            widget.update()
        moved = self._last_pos is None or abs(pos - self._last_pos) > 1e-6
        self._last_pos = pos
        if not moved and all(w.ball.settled(t) for w, t in meters):
            self.timer.stop()

    def _targets(self, t: float) -> dict[str, np.ndarray]:
        """Each meter's target values at song time `t` (by section name)."""
        n_comp = len(self.space.labels)
        groove = self._groove_target(t)
        if self._meters is None:
            self.levels.raw[:] = np.nan
            self.space.raw = np.zeros(n_comp)
            self.harmony.register, self.harmony.bass = float("nan"), -1
            self.bass.share = float("nan")
            return {"Levels": np.zeros(len(SCALARS)), "Spectrum": np.zeros(len(self.spectrum.ball.value)),
                    "Harmony": np.zeros(N_NOTES if self.harmony.octaves else 12), "Bass": np.zeros(12),
                    "Timbre": np.zeros(len(self.timbre.ball.value)), "Groove": groove,
                    "Modulation": np.zeros(len(self.modulation.ball.value)), "Space": np.zeros(n_comp)}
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
        n_mels = self.timbre.n
        timbre = np.zeros(2 * n_mels)
        if r.timbre is not None and len(r.timbre) == n_mels:
            timbre[:n_mels] = timbre_level(r.timbre)
        if r.perc_timbre is not None and len(r.perc_timbre) == n_mels:
            timbre[n_mels:] = timbre_level(r.perc_timbre)
        bass = np.zeros(12)
        self.bass.share = float("nan")
        if r.bass_classes is not None:
            bass = bass_level(r.bass_classes)
            self.bass.share = float(np.sum(r.bass_classes))
        mod = np.zeros(len(self.modulation.ball.value))
        if r.modulation is not None and len(r.modulation) == len(mod):
            mod = modulation_level(r.modulation)
        return {"Levels": np.nan_to_num(levels), "Spectrum": spectrum_level(r.spectrum), "Harmony": pitch,
                "Bass": bass, "Timbre": timbre, "Groove": groove, "Modulation": mod, "Space": comps}

    def _groove_target(self, t: float) -> np.ndarray:
        """The groove meter's values at song time `t`, from the playing song's rhythm wheel in the
        current space (its hand, caption and outline set too); empty, with a note, without one."""
        g = self.groove
        g.hand, g.caption = None, ""
        tid, emb = self.state.current_track, self.state.embedding
        empty = np.zeros(len(g.ball.value))
        if emb is None or tid < 0:
            g.note, g.signature = "", None
            return empty
        if self._rhythm_scales is None or self._rhythm_scales[0] is not emb:
            self._rhythm_scales = (emb, rhythm_scales(emb))
        scales = self._rhythm_scales[1]
        if scales is None:
            g.note, g.signature = "This space was saved without the percussive measures.", None
            return empty
        if tid not in emb:
            g.note, g.signature = "The song is not in this selection.", None
            return empty
        key = (id(emb), tid)
        if self._wheel_key != key:
            self._wheel, self._wheel_key = rhythm_wheel(emb, tid, scales), key
        wheel = self._wheel
        values, hand = groove_targets(wheel, t)
        g.note, g.hand, g.signature = "", hand, wheel.signature
        g.caption = f"{wheel.group} beats" + (f" · {wheel.tempo:.0f} BPM" if wheel.tempo > 0 else "")
        return values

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
        color = QColor.fromRgbF(*self.state.state_palette(emb)[s])
        sure = f"sure {emb.state_confidence[row]:.0%} · " if emb.state_confidence is not None else ""
        share = f"{info.shares[s]:.1%} of the selection's time" if info is not None else ""
        words = info.words(s) if info is not None else ""
        self.space.lamp = (color, f"State {s}: {words}", sure + share)
        self.space.lamp_note = ""
