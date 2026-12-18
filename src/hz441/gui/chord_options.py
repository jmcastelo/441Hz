"""The portrait's chord options (`analysis.chords.ChordOptions`) as a small form, opened from a button.

`ChordForm` holds one control an option, each remembered under `portraits/chord/…`, and a **Reset**
that restores the defaults; `changed` fires on every edit. `ChordsButton` shows the form as a popup
under itself, so that the portrait can be watched while the options change. The older on/off setting
(`portraits/chords`, a check box until M32) becomes **Show** the first time.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSettings, Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFormLayout, QFrame, QPushButton, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from ..analysis import chords as C
from .persist import remember

SHOW = {"off": "Off", "all": "All repeats", "next": "Each repeat to the next"}
HELD = {"blocks": "Drop blocks", "stays": "Drop stays", "keep": "Keep all"}
KEY = "portraits/chord/"
OLD_KEY = "portraits/chords"          # the check box's setting, before M32


def _carry_over_old_setting() -> None:
    """The check box's on/off as Show, once."""
    s = QSettings()
    old = s.value(OLD_KEY)
    if old is None:
        return
    if s.value(KEY + "show") is None:
        s.setValue(KEY + "show", "all" if old in (True, "true") else "off")
    s.remove(OLD_KEY)


class ChordForm(QFrame):
    """One control a chord option, with the defaults' Reset; `options()` reads them, in range."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        _carry_over_old_setting()
        d = C.ChordOptions()
        lim = C.LIMITS

        def spin(lo, hi, value, suffix="", prefix=""):
            box = QSpinBox()
            box.setRange(lo, hi)
            box.setValue(value)
            box.setPrefix(prefix)
            box.setSuffix(suffix)
            if suffix == " beats":                  # "1 beat", "2 beats"
                def count(v, box=box):
                    box.setSuffix(" beat" if v == 1 else " beats")
                box.valueChanged.connect(count)
                count(value)
            return box

        def combo(items, value):
            box = QComboBox()
            for k, label in items.items():
                box.addItem(label, k)
            box.setCurrentIndex(box.findData(value))
            return box

        self.show_box = combo(SHOW, d.show)
        self.show_box.setToolTip("All repeats: every passage that returns. Each repeat to the next: only those "
                                 "one lag apart (the repeat period, or a lag you choose), a song's period "
                                 "drawn as a chain. Off: the ribbon alone")
        self.rate = spin(round(lim["rate"][0] * 100), round(lim["rate"][1] * 100), round(d.rate * 100), " %")
        self.rate.setToolTip("How near two beats must be to recur: the share of all pairs of beats that do. "
                             "Higher finds more, and passages that differ more; at 10 % with 1-beat gaps, "
                             "about 13 % of a song's beats are joined even when its beats are shuffled")
        self.held = combo(HELD, d.held)
        self.held.setToolTip("Drop stays (default): leave out only a sound held on from one beat into the next. "
                             "Drop blocks: also a held passage that comes back (the rule before M32; "
                             "finds a seventh as much). Keep all: even sounds held on")
        self.gap = spin(*lim["gap"], d.gap, " beats")
        self.gap.setToolTip("Gaps this long inside a returning passage are bridged, so that one beat placed off "
                            "or changed does not end it. 1 invents nothing in shuffled songs; 2 invents a "
                            "sixth of a song; 4 is noise")
        self.line = spin(*lim["line"], d.line, " beats")
        self.line.setToolTip("The shortest run of recurring beats counted as a passage")
        self.shortest = spin(*lim["shortest"], d.shortest, " beats")
        self.shortest.setToolTip("The shortest repeat drawn as a chord")
        self.lag = spin(*lim["lag"], d.lag, " beats")
        self.lag.setSpecialValueText("Repeat period")
        self.lag.setToolTip("Each repeat to the next: how far apart, in beats (the song's repeat period by default)")
        self.tolerance = spin(*lim["tolerance"], d.tolerance, " beats", "± ")
        self.tolerance.setToolTip("Each repeat to the next: lags this near the chosen one count too")
        self.most = spin(*lim["most"], d.most)
        self.most.setToolTip("The longest chords kept, after overlapping ones are merged")
        self.lighten = spin(0, 100, round(d.lighten * 100), " %")
        self.lighten.setToolTip("The chords' colours lifted this far towards light, so that a dark song's show")
        self.opacity = spin(round(lim["opacity"][0] * 100), 100, round(d.opacity * 100), " %")
        self.opacity.setToolTip("How opaque the chords are")
        self.reset_button = QPushButton("Reset")
        self.reset_button.setToolTip("Every chord option back to its default")

        self.controls = {"show": self.show_box, "rate": self.rate, "held": self.held, "gap": self.gap,
                         "line": self.line, "shortest": self.shortest, "lag": self.lag,
                         "tolerance": self.tolerance, "most": self.most, "lighten": self.lighten,
                         "opacity": self.opacity}
        for name, w in self.controls.items():
            remember(w, KEY + name)
        self._lag_was = self.lag.value()

        form = QFormLayout()
        for label, w in (("Show:", self.show_box), ("Threshold:", self.rate), ("Held sounds:", self.held),
                         ("Bridge gaps:", self.gap), ("Shortest line:", self.line),
                         ("Shortest chord:", self.shortest), ("Lag:", self.lag), ("Lag tolerance:", self.tolerance),
                         ("Most:", self.most), ("Lighten:", self.lighten), ("Opacity:", self.opacity)):
            form.addRow(label, w)
        box = QVBoxLayout(self)
        box.addLayout(form)
        box.addWidget(self.reset_button)

        for w in self.controls.values():
            signal = w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged
            signal.connect(self._edited)
        self.lag.valueChanged.connect(self._skip_short_lags)
        self.reset_button.clicked.connect(self.reset)
        self._enable()

    def options(self) -> C.ChordOptions:
        return C.ChordOptions(
            show=self.show_box.currentData(), rate=self.rate.value() / 100, held=self.held.currentData(),
            gap=self.gap.value(), line=self.line.value(), shortest=self.shortest.value(), lag=self.lag.value(),
            tolerance=self.tolerance.value(), most=self.most.value(), lighten=self.lighten.value() / 100,
            opacity=self.opacity.value() / 100).valid()

    def set_options(self, o: C.ChordOptions) -> None:
        """Every control to `o` (each saved), then one `changed`."""
        o = o.valid()
        for name, w in self.controls.items():
            w.blockSignals(True)
            v = getattr(o, name)
            if isinstance(w, QComboBox):
                w.setCurrentIndex(w.findData(v))
                QSettings().setValue(KEY + name, v)
            else:
                v = round(v * 100) if name in ("rate", "lighten", "opacity") else v
                w.setValue(v)
                QSettings().setValue(KEY + name, v)
            w.blockSignals(False)
        self._lag_was = self.lag.value()
        self._enable()
        self.changed.emit()

    def reset(self) -> None:
        self.set_options(C.ChordOptions())

    def _skip_short_lags(self, v: int) -> None:
        """Lags of 1–3 beats are no lag: from the repeat period up to 4, from 4 down to the period."""
        if 0 < v < 4:
            self.lag.setValue(4 if self._lag_was == 0 else 0)
            return
        self._lag_was = v

    def _enable(self) -> None:
        nxt = self.show_box.currentData() == "next"
        self.lag.setEnabled(nxt)
        self.tolerance.setEnabled(nxt)

    def _edited(self, *_a) -> None:
        self._enable()
        self.changed.emit()


class ChordsButton(QToolButton):
    """'Chords: …' (what is shown); a click opens the form under it as a popup."""

    def __init__(self, form: ChordForm, parent: QWidget | None = None):
        super().__init__(parent)
        self.form = form
        form.setParent(self, Qt.WindowType.Popup)
        self.setToolTip("How chords are found and drawn: what to show, the threshold, held sounds, gaps, "
                        "lengths, the lag between repeats, how many, their colour")
        self.clicked.connect(self.open)
        form.changed.connect(self._caption)
        self._caption()

    def _caption(self) -> None:
        self.setText(f"Chords: {SHOW[self.form.show_box.currentData()]} ▾")

    def open(self) -> None:
        self.form.adjustSize()
        self.form.move(self.mapToGlobal(QPoint(0, self.height())))
        self.form.show()
