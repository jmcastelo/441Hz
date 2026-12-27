"""Dialogs: music folders, selections, fitting a space, failed files, old analyses."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from shiboken6 import isValid
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QSpinBox, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import NAME
from ..config import FeatureConfig
from ..embedding.context import WINDOW, WINDOW_RANGE, context_name, fit_context, is_context
from ..embedding.layout_quality import describe as quality_text
from ..embedding.layouts import LAYOUTS, TSNE_DOF, TSNE_EXAGGERATION, estimate_seconds
from ..embedding.measures import DYNAMICS, MEASURES, MODULATION, PERCUSSIVE, STANDARD_SPACES, measure_width
from ..embedding.model import DEFAULT_SILENCE_DB, suggest_n_states
from ..library import ALL_MUSIC, RULE_FIELDS, RULE_OPS, Selection
from ..old_analyses import Analysis, size_text
from ..project import Project, space_measures
from .jobs import JobRunner


class SourcesDialog(QDialog):
    """Add and remove music folders. Changes apply at once; scanning happens afterwards."""

    def __init__(self, project: Project, first_run: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Music folders")
        self.project = project
        self.changed = False

        intro = QLabel(
            f"<b>Welcome to {NAME}.</b><br>Add the folders that hold your music. They are "
            "scanned for audio files, every song is analysed (using all CPU cores), and the shared "
            "sound spaces are fitted. This runs in the background; you can cancel at any time and "
            "continue later." if first_run else
            "Folders scanned for audio files. Removing a folder forgets its songs and what was worked out about them (the "
            "files on disk are not touched).")
        intro.setWordWrap(True)

        self.list = QListWidget()
        self.list.addItems(project.sources())
        add = QPushButton("Add folder…")
        add.clicked.connect(self._add)
        self.remove = QPushButton("Remove")
        self.remove.clicked.connect(self._remove)
        self.remove.setEnabled(False)
        self.list.itemSelectionChanged.connect(lambda: self.remove.setEnabled(bool(self.list.selectedItems())))

        buttons_col = QVBoxLayout()
        buttons_col.addWidget(add)
        buttons_col.addWidget(self.remove)
        buttons_col.addStretch(1)
        row = QHBoxLayout()
        row.addWidget(self.list, 1)
        row.addLayout(buttons_col)

        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.button(QDialogButtonBox.StandardButton.Ok).setText("Update library")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(row, 1)
        layout.addWidget(box)
        self.resize(560, 340)
        if first_run:
            add.setDefault(True)

    def _add(self) -> None:
        start = str(Path.home() / "Music") if (Path.home() / "Music").is_dir() else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Add music folder", start)
        if folder:
            path = self.project.add_source(folder)
            if not self.list.findItems(path, Qt.MatchFlag.MatchExactly):
                self.list.addItem(path)
                self.changed = True

    def _remove(self) -> None:
        for item in self.list.selectedItems():
            path = item.text()
            songs = self.project.library.only_in(path)
            work = f" and its {forgetting(self.project, songs)}" if songs else ""
            answer = QMessageBox.question(self, "Remove folder", f"Forget {path}{work}\nThe files on disk are not touched."
                                          if songs else f"Forget {path}?", QMessageBox.StandardButton.Yes
                                          | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer == QMessageBox.StandardButton.Yes:
                self.project.remove_source(path)
                self.list.takeItem(self.list.row(item))
                self.changed = True


def forgetting(project: Project, songs: list[int]) -> str:
    """How to ask whether to forget songs, and what goes with them: "3 songs? Their analysis …" """
    apart = len(project.parts.ids() & set(songs))
    one = len(songs) == 1
    parts = "" if not apart else ", and the separated parts" + (f" of {apart:,}" if apart < len(songs) else "")
    return (f"{len(songs):,} song{'s' * (not one)}?\n\n{'Its' if one else 'Their'} analysis and chords{parts} will be deleted."
            + (" Separating them again would take as long as the first time." if apart else ""))


def _duration(seconds: float) -> str:
    return f"about {max(1, round(seconds))} s" if seconds < 90 else f"about {round(seconds / 60)} min"


class LayoutChoice(QWidget):
    """Which 3D layouts to fit (each with a rough time) and t-SNE's two settings."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.size: tuple[int, int] | None = None   # (segments, audible) of the space, for estimates
        self.checks: dict[str, QCheckBox] = {}
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()                      # the layouts and t-SNE's settings on one line
        for kind in LAYOUTS.values():
            cb = QCheckBox(kind.label)
            cb.setToolTip(kind.about.capitalize() + ".")
            cb.toggled.connect(self._update)
            self.checks[kind.name] = cb
            row.addWidget(cb)
        self.exaggeration = QDoubleSpinBox(minimum=TSNE_EXAGGERATION[0], maximum=TSNE_EXAGGERATION[1], value=1.0,
                                           decimals=1, singleStep=0.5)
        self.exaggeration.setToolTip("Pulls each segment's neighbours closer: above 1 clusters pack tighter and "
                                     "lie further apart (about 4 looks like UMAP). 1: plain t-SNE.")
        self.dof = QDoubleSpinBox(minimum=TSNE_DOF[0], maximum=TSNE_DOF[1], value=1.0, decimals=1, singleStep=0.1)
        self.dof.setToolTip("Degrees of freedom of t-SNE's heavy tail: below 1 clusters split into finer "
                            "islands; above 1 they merge towards one crowded ball.\n"
                            "1 has a fast path: any other value takes about twice as long.")
        self.dof.valueChanged.connect(self._update)
        row.addSpacing(12)
        row.addWidget(QLabel("t-SNE exaggeration"))
        row.addWidget(self.exaggeration)
        row.addWidget(QLabel("dof"))
        row.addWidget(self.dof)
        row.addStretch(1)
        v.addLayout(row)
        self.estimate = QLabel()
        self.estimate.setStyleSheet("color: gray;")
        self.estimate.setWordWrap(True)
        v.addWidget(self.estimate)
        self._update()

    def set_size(self, size: tuple[int, int] | None) -> None:
        self.size = size
        self._update()

    def set_measures(self, measures: dict) -> None:
        """Mark the layouts already fitted, their measures in the tooltip."""
        for name, cb in self.checks.items():
            kind = LAYOUTS[name]
            fitted = name in measures
            cb.setText(f"{kind.label} (fitted)" if fitted else kind.label)
            tip = kind.about.capitalize() + "."
            if isinstance(measures.get(name), dict):
                tip += "\nNow: " + quality_text(measures[name])
            cb.setToolTip(tip)

    def set_values(self, names, exaggeration: float = 1.0, dof: float = 1.0) -> None:
        for name, cb in self.checks.items():
            cb.setChecked(name in names)
        self.exaggeration.setValue(exaggeration)
        self.dof.setValue(dof)
        self._update()

    def names(self) -> list[str]:
        return [n for n, cb in self.checks.items() if cb.isChecked()]

    def _update(self, *_) -> None:
        tsne = self.checks["tsne"].isChecked()
        self.exaggeration.setEnabled(tsne)
        self.dof.setEnabled(tsne)
        names = self.names()
        if not names:
            self.estimate.setText("No layout: the 3D view shows the space's components.")
        elif self.size is None:
            self.estimate.setText("Display only: their axes have no meaning. The first run of each compiles "
                                  "code for about a minute.")
        else:
            threads = os.cpu_count() or 1
            seconds = estimate_seconds(names, *self.size, tsne_dof=self.dof.value(), threads=threads)
            self.estimate.setText(f"Display only: their axes have no meaning. {_duration(seconds).capitalize()} "
                                  f"on this computer's {threads} processor threads, if each is as fast as a "
                                  "2020 desktop processor's (the first run of each compiles code for about a "
                                  "minute longer).")


def _space_size(project: Project, name: str, sel: int) -> tuple[int, int] | None:
    """(segments, audible segments) of a saved space, or of the selection's 'all' space."""
    for n in (name, "all"):
        info = project.space_info(n, sel)
        if "segments" in info:
            return int(info["segments"]), int(info["segments"]) - int(info.get("silent_segments", 0))
    return None


class LayoutsDialog(QDialog):
    """Fit (again) 3D layouts of a saved space, leaving the space and its other layouts as they are."""

    def __init__(self, project: Project, name: str, sel: int = ALL_MUSIC, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Layouts of '{name}'")
        info = project.space_info(name, sel)
        settings = info.get("settings", {})
        self.choice = LayoutChoice()
        self.choice.set_measures(info.get("layouts", {}))
        self.choice.set_values([], settings.get("tsne_exaggeration", 1.0), settings.get("tsne_dof", 1.0))
        self.choice.set_size(_space_size(project, name, sel))
        intro = QLabel("Tick the layouts to fit; a layout fitted already is fitted again. The space, its "
                       "states and the other layouts stay as they are.")
        intro.setWordWrap(True)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = box.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText("Fit")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        for cb in self.choice.checks.values():
            cb.toggled.connect(lambda _c: self.ok.setEnabled(bool(self.choice.names())))
        self.ok.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(self.choice)
        layout.addWidget(box)

    def spec(self) -> dict:
        return {"names": self.choice.names(), "tsne_exaggeration": self.choice.exaggeration.value(),
                "tsne_dof": self.choice.dof.value()}


# The Fit dialog's groups of measures, by what they describe: (title, measures, how they weigh).
MEASURE_GROUPS = (
    ("Spectrum and timbre", ("spectrum", "timbre"),
     "The spectrum's shape and the tone colour: each a block of its own."),
    ("Pitch and harmony", ("harmony", "harmonic_change", "pitch", "bass", "register", "pitch_spread"),
     "Harmony, pitch and bass are blocks of their own; harmonic change shares harmony's weight; register "
     "and pitch spread share one."),
    ("Dynamics", DYNAMICS, "Loudness, brightness, noisiness, rhythmic activity and how each varies within "
                           "the beat: one shared weight for the eight."),
    ("Percussion", PERCUSSIVE, "The percussive part of the sound: one shared weight for the five."),
    ("Modulation", MODULATION, "How the sound flickers: one shared weight for the three."),
)


# Short names for the Fit dialog's grid of measures (the full name and its numbers in the tooltip).
SHORT_NAMES = {"spectrum": "Spectral shape", "timbre": "Timbre", "harmony": "Harmony", "pitch": "Pitch",
               "bass": "Bass", "register": "Register", "pitch_spread": "Pitch spread", "loudness": "Loudness",
               "groove": "Groove", "perc_timbre": "Percussive timbre", "perc_loudness": "Percussive loudness",
               "modulation": "Modulation", "mod_depth": "Depth", "mod_rate": "Rate"}
# Where each group sits in the grid: (row, column); the two columns hold about as many lines.
GROUP_PLACES = {"Pitch and harmony": (0, 0), "Dynamics": (1, 0), "Spectrum and timbre": (0, 1),
                "Percussion": (1, 1), "Modulation": (2, 1)}


def _gray(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("color: gray;")
    return label


class FitDialog(QDialog):
    """Choose measures and settings for a space, new or existing."""

    def __init__(self, project: Project, runner: JobRunner, name: str = "all", sel: int = ALL_MUSIC,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fit a space")
        self.project, self.runner, self.sel = project, runner, sel

        self.name = QComboBox()
        self.name.setEditable(True)
        names = list(dict.fromkeys(list(STANDARD_SPACES) + project.embeddings(sel)))
        self.name.addItems(names)
        self.name.setToolTip("Pick an existing space to refit it, or type a new name")
        self.kind = QComboBox()
        self.kind.addItem("Sound: the measures of each beat", "sound")
        self.kind.addItem("Context: the states around each beat", "context")
        self.kind.setToolTip("Sound: a space of the chosen measures. Context: each beat described by the share of "
                             "each state of another space among the beats around it, so its place says what "
                             "passage it is in: smooth paths, sections as places.")
        self.source = QComboBox()
        self.source.setToolTip("The space whose states describe each beat's surroundings")
        for n in project.embeddings(sel):
            if project.space_info(n, sel).get("n_states_used", 1):
                self.source.addItem(n)
        self.window = QSpinBox(minimum=WINDOW_RANGE[0], maximum=WINDOW_RANGE[1], value=WINDOW,
                               suffix=" beats each side")
        self.window.setToolTip("How far around each beat its context reaches. 4–8: passages, songs still mixed; "
                               "16 and more: each passage its own strand.")
        self._auto_name = ""

        # The measures, every one in sight: a group per kind, headed by a box that ticks or unticks the
        # group and counts those ticked; above, the total of the space.
        self.checks: dict[str, QCheckBox] = {}
        self.widths = {m: measure_width(m, project.cfg) for m in MEASURES}
        self.group_checks: dict[str, QCheckBox] = {}
        self._groups: list[tuple[str, tuple[str, ...]]] = []
        self.total = _gray("")
        self.measures_box = QGroupBox("Measures")
        outer = QVBoxLayout(self.measures_box)
        outer.addWidget(self.total)
        groups = QGridLayout()
        groups.setHorizontalSpacing(24)
        groups.setVerticalSpacing(6)
        outer.addLayout(groups)
        columns: dict[int, QVBoxLayout] = {}
        for title, names_, note in MEASURE_GROUPS:
            head = QCheckBox(title)
            head.setTristate(True)
            head.setToolTip(f"Tick or untick all of {title.lower()}.\n{note}")
            head.setStyleSheet("font-weight: bold;")
            head.clicked.connect(lambda _c, names_=names_: self._tick_group(names_))
            self.group_checks[title] = head
            self._groups.append((title, names_))
            grid = QGridLayout()
            grid.setContentsMargins(18, 0, 0, 0)
            grid.setVerticalSpacing(2)
            per_column = (len(names_) + 1) // 2 if len(names_) > 2 else len(names_)
            for i, m in enumerate(names_):
                width = self.widths[m]
                cb = QCheckBox(SHORT_NAMES.get(m, MEASURES[m].label) + (f" · {width}" if width > 1 else ""))
                tip = f"{MEASURES[m].label}: {width} number{'s' if width != 1 else ''} a beat"
                if m == "harmonic_change":
                    tip += " (it shares harmony's weight)"
                cb.setToolTip(tip)
                cb.toggled.connect(lambda _on: self._count_ticked())
                self.checks[m] = cb
                grid.addWidget(cb, i % per_column, i // per_column)
            row, col = GROUP_PLACES[title]
            column = columns.setdefault(col, QVBoxLayout())
            column.addWidget(head)
            column.addLayout(grid)
            column.addSpacing(6)
        for col, column in sorted(columns.items()):
            column.addStretch(1)
            groups.addLayout(column, 0, col)

        self.components = QSpinBox(minimum=2, maximum=64, value=16)
        self.state_model = QComboBox()
        self.state_model.addItem("k-means (fast)", "kmeans")
        self.state_model.addItem("Gaussian mixture (soft, slower)", "gmm")
        self.state_model.addItem("Hidden Markov model (smooth timelines)", "hmm")
        self.n_states = QSpinBox(minimum=2, maximum=512, value=64)
        self.suggest = QPushButton("Suggest…")
        self.suggest.setToolTip("Compare Gaussian mixtures of several sizes on this space (BIC), as "
                                "set above: the saved space if it matches, else the space is built "
                                "first (without saving it)")
        self.suggest.clicked.connect(self._suggest)
        self.suggestion = QLabel()
        self.suggestion.setStyleSheet("color: gray;")
        states_row = QHBoxLayout()
        states_row.addWidget(self.n_states)
        states_row.addWidget(self.suggest)
        states_row.addWidget(self.suggestion, 1)
        self.p_stay = QDoubleSpinBox(minimum=0.5, maximum=0.999, value=0.9, decimals=3, singleStep=0.01)
        self.p_stay.setToolTip("Hidden Markov model only: probability that the next beat stays in the same "
                               "state. Higher = smoother timelines.")
        self.state_model.currentIndexChanged.connect(
            lambda _i: self.p_stay.setEnabled(self.state_model.currentData() == "hmm"))
        self.layouts = LayoutChoice()
        self.silence = QDoubleSpinBox(minimum=-100, maximum=-10, value=DEFAULT_SILENCE_DB, suffix=" dB",
                                      decimals=0, singleStep=5)
        self.silence.setToolTip("Segments quieter than this are treated as silence: left out of the "
                                "fit, the states and passage search. Music typically sits around -20 dB.")

        # Space and kind on one line; a context space's source and window in place of the measures;
        # the settings two to a line; the 3D layouts on one.
        top = QHBoxLayout()
        top.addWidget(QLabel("Space"))
        top.addWidget(self.name, 1)
        top.addSpacing(12)
        top.addWidget(QLabel("Kind"))
        top.addWidget(self.kind, 1)
        self.context_box = QWidget()
        ctx = QHBoxLayout(self.context_box)
        ctx.setContentsMargins(0, 0, 0, 0)
        ctx.addWidget(QLabel("States of"))
        ctx.addWidget(self.source, 1)
        ctx.addSpacing(12)
        ctx.addWidget(QLabel("Window"))
        ctx.addWidget(self.window)
        ctx.addStretch(1)
        self.settings = QGroupBox("Components and states")
        grid = QGridLayout(self.settings)
        grid.addWidget(QLabel("Components"), 0, 0)
        grid.addWidget(self.components, 0, 1, alignment=Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(QLabel("States"), 0, 2)
        grid.addLayout(states_row, 0, 3)
        grid.addWidget(QLabel("State model"), 1, 0)
        grid.addWidget(self.state_model, 1, 1)
        grid.addWidget(QLabel("Stay probability"), 1, 2)
        grid.addWidget(self.p_stay, 1, 3, alignment=Qt.AlignmentFlag.AlignLeft)
        self.silence_label = QLabel("Silence below")
        grid.addWidget(self.silence_label, 2, 0)
        grid.addWidget(self.silence, 2, 1, alignment=Qt.AlignmentFlag.AlignLeft)
        grid.setColumnStretch(3, 1)
        grid.setHorizontalSpacing(10)
        layouts_box = QGroupBox("3D layouts")
        QVBoxLayout(layouts_box).addWidget(self.layouts)

        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.button(QDialogButtonBox.StandardButton.Ok).setText("Fit")
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.context_box)
        layout.addWidget(self.measures_box)
        layout.addWidget(self.settings)
        layout.addWidget(layouts_box)
        layout.addWidget(box)
        self._count_ticked()

        self.name.currentTextChanged.connect(self._load)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.source.currentTextChanged.connect(self._suggest_name)
        self.window.valueChanged.connect(self._suggest_name)
        self.name.setCurrentText(name)
        self._load(name)
        self._show_kind()

    def is_context(self) -> bool:
        return self.kind.currentData() == "context"

    def _count_ticked(self) -> None:
        """Each group's box with how many of its measures are ticked, e.g. "Percussion 5/5" (ticked,
        partly ticked or not), and the numbers a beat of the space."""
        for title, names_ in self._groups:
            ticked = sum(self.checks[m].isChecked() for m in names_)
            head = self.group_checks[title]
            head.setText(f"{title} {ticked}/{len(names_)}")
            head.setCheckState(Qt.CheckState.Checked if ticked == len(names_) else
                               Qt.CheckState.PartiallyChecked if ticked else Qt.CheckState.Unchecked)
        chosen = [m for m, cb in self.checks.items() if cb.isChecked()]
        self.total.setText(f"{len(chosen)} measures, {sum(self.widths[m] for m in chosen)} numbers a beat "
                           "(before the components condense them)")

    def _tick_group(self, names_: tuple[str, ...]) -> None:
        """A group's box clicked: tick all its measures, or untick them all if all were ticked."""
        on = not all(self.checks[m].isChecked() for m in names_)
        for m in names_:
            self.checks[m].setChecked(on)
        self._count_ticked()

    def _show_kind(self) -> None:
        context = self.is_context()
        self.measures_box.setVisible(not context)
        self.silence.setVisible(not context)
        self.silence_label.setVisible(not context)
        self.context_box.setVisible(context)
        self.adjustSize()

    def _kind_changed(self, _i: int) -> None:
        self._show_kind()
        if self.is_context():
            self._suggest_name()

    def _suggest_name(self, *_) -> None:
        """A context space's name follows its source and window until the user types another."""
        if not self.is_context() or not self.source.currentText():
            return
        current = self.name.currentText().strip()
        info = self.project.space_info(current, self.sel)
        typed = current not in self.project.embeddings(self.sel) and current not in STANDARD_SPACES
        if current and current != self._auto_name and (is_context(info) or typed):
            return
        self._auto_name = context_name(self.source.currentText(), self.window.value())
        self.name.blockSignals(True)
        self.name.setCurrentText(self._auto_name)
        self.name.blockSignals(False)

    def _load(self, name: str) -> None:
        """Fill the form from a saved space, or from the standard definition."""
        self.suggestion.clear()
        self.suggestion.setToolTip("")
        info = self.project.space_info(name, self.sel)
        self.layouts.set_size(_space_size(self.project, name, self.sel))
        self.layouts.set_measures(info.get("layouts", {}))
        settings = info.get("settings", {})
        if is_context(info):
            self.kind.setCurrentIndex(1)
            self.source.setCurrentText(settings.get("source", info["context"].get("source", "")))
            self.window.setValue(settings.get("window", WINDOW))
            self._auto_name = name if name == context_name(self.source.currentText(), self.window.value()) else ""
        elif info or name in STANDARD_SPACES:
            self.kind.setCurrentIndex(0)
        if is_context(info):
            measures = info.get("measures")
        elif info or name in STANDARD_SPACES:
            measures = space_measures(name, info)      # a standard space: its definition as it is now
        else:
            measures = None
        if not measures:
            return  # a new name: keep whatever is ticked
        for m, cb in self.checks.items():
            cb.setChecked(m in measures)
        self.components.setValue(settings.get("n_components", 16))
        self.state_model.setCurrentIndex(max(0, self.state_model.findData(settings.get("state_model", "kmeans"))))
        self.n_states.setValue(settings.get("n_states", 64))
        self.p_stay.setValue(settings.get("p_stay", 0.9))
        self.p_stay.setEnabled(self.state_model.currentData() == "hmm")
        self.layouts.set_values(settings.get("layouts", []), settings.get("tsne_exaggeration", 1.0),
                                settings.get("tsne_dof", 1.0))
        self.silence.setValue(settings.get("silence_db", DEFAULT_SILENCE_DB))

    def _saved_matches(self, spec: dict) -> bool:
        """Whether the saved space of this name is the one the form describes (same measures,
        components and silence), so its coordinates can be used as they are."""
        if spec["name"] not in self.project.embeddings(self.sel):
            return False
        info = self.project.space_info(spec["name"], self.sel)
        settings = info.get("settings", {})
        if spec["kind"] == "context":
            return (is_context(info) and settings.get("source") == spec["source"]
                    and settings.get("window") == spec["window"]
                    and settings.get("n_components", 16) == spec["n_components"]
                    and spec["name"] not in self.project.stale_spaces(self.sel))
        if is_context(info):
            return False
        return (sorted(info.get("measures") or []) == sorted(spec["measures"])
                and settings.get("n_components", 16) == spec["n_components"]
                and settings.get("silence_db", DEFAULT_SILENCE_DB) == spec["silence_db"])

    def _suggest(self) -> None:
        spec = self.spec()
        if spec["kind"] == "sound" and not spec["measures"]:
            QMessageBox.warning(self, "Fit a space", "Tick at least one measure.")
            return
        if spec["kind"] == "context" and not spec["source"]:
            QMessageBox.warning(self, "Fit a space", "No space with states to take the context from.")
            return
        name, sel = spec["name"] or "new space", self.sel
        saved = self._saved_matches(spec)
        self.suggest.setEnabled(False)
        self.suggestion.setText("computing…" if saved else "building the space, then computing…")

        def job(project, progress):
            if saved:
                emb = project.load_embedding(name, sel)
            elif spec["kind"] == "context":
                emb = fit_context(project.load_embedding(spec["source"], sel), spec["window"], spec["n_components"],
                                  name=name)
            else:
                _, emb = project.preview_space(spec["measures"], n_components=spec["n_components"],
                                               silence_db=spec["silence_db"], sel=sel, name=name,
                                               progress=progress)
            return suggest_n_states(emb, progress=progress)

        title = f"Suggesting states for '{name}'"

        def ended(text: str) -> bool:
            """The button back and the outcome shown; False if the dialog has gone meanwhile."""
            self.runner.failed.disconnect(failed)
            self.runner.cancelled.disconnect(cancelled)
            if not isValid(self.suggestion):
                return False
            self.suggest.setEnabled(True)
            self.suggestion.setText(text)
            return True

        def failed(t: str, error: str) -> None:
            if t == title and ended("failed"):
                self.suggestion.setToolTip(error)

        def cancelled(t: str) -> None:
            if t == title:
                ended("cancelled")

        def done(scores):
            if not scores:
                ended("not enough segments")
                return
            best = min(scores, key=lambda s: s[1])[0]
            if ended(f"lowest BIC at {best} states"):
                self.suggestion.setToolTip("\n".join(f"{n:>4} states: BIC {b:,.0f}" for n, b in scores))
                self.n_states.setValue(best)

        self.runner.failed.connect(failed)
        self.runner.cancelled.connect(cancelled)
        self.runner.submit(title, job, done)

    def _accept(self) -> None:
        spec = self.spec()
        if spec["kind"] == "sound" and not spec["measures"]:
            QMessageBox.warning(self, "Fit a space", "Tick at least one measure.")
            return
        if spec["kind"] == "context" and not spec["source"]:
            QMessageBox.warning(self, "Fit a space", "No space with states to take the context from.")
            return
        if spec["kind"] == "context" and spec["name"] == spec["source"]:
            QMessageBox.warning(self, "Fit a space", "A context space needs a name of its own.")
            return
        if not spec["name"].strip():
            QMessageBox.warning(self, "Fit a space", "Give the space a name.")
            return
        self.accept()

    def spec(self) -> dict:
        """The settings for `Project.fit` (kind 'sound') or `Project.fit_context_space` ('context')."""
        if self.is_context():
            return {
                "kind": "context",
                "name": self.name.currentText().strip(),
                "source": self.source.currentText(),
                "window": self.window.value(),
                "n_components": self.components.value(),
                "n_states": self.n_states.value(),
                "state_model": self.state_model.currentData(),
                "p_stay": self.p_stay.value(),
                "layouts": self.layouts.names(),
                "tsne_exaggeration": self.layouts.exaggeration.value(),
                "tsne_dof": self.layouts.dof.value(),
            }
        return {
            "kind": "sound",
            "name": self.name.currentText().strip(),
            "measures": [m for m, cb in self.checks.items() if cb.isChecked()],
            "n_components": self.components.value(),
            "n_states": self.n_states.value(),
            "state_model": self.state_model.currentData(),
            "p_stay": self.p_stay.value(),
            "layouts": self.layouts.names(),
            "tsne_exaggeration": self.layouts.exaggeration.value(),
            "tsne_dof": self.layouts.dof.value(),
            "silence_db": self.silence.value(),
        }


class SelectionDialog(QDialog):
    """Create or edit a selection: by music folders, by rules on the tags, or by hand."""

    KINDS = [("folders", "Music folders"), ("rules", "Rules on the tags"), ("manual", "By hand")]

    def __init__(self, project: Project, selection: Selection | None = None, shown: list[int] = (),
                 kind: str | None = None, parent=None):
        super().__init__(parent)
        self.project = project
        self.selection = selection
        self.shown = list(shown)
        self.setWindowTitle("Edit selection" if selection else "New selection")
        self.resize(620, 480)

        self.name = QLineEdit(selection.name if selection else "")
        self.name.setPlaceholderText("e.g. Pixies, 1980s, Ambient")
        self.kind = QComboBox()
        for key, label in self.KINDS:
            self.kind.addItem(label, key)
        if selection is not None:
            self.kind.setCurrentIndex(self.kind.findData(selection.kind))
            self.kind.setEnabled(False)          # a selection keeps its kind
        elif kind is not None:
            self.kind.setCurrentIndex(self.kind.findData(kind))
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.count = QLabel()                    # live count of matching songs
        self.count.setStyleSheet("color: gray;")

        # Folders
        self.folders = QListWidget()
        chosen = set(selection.definition.get("folders", [])) if selection and selection.kind == "folders" else set()
        for f in project.sources():
            item = QListWidgetItem(f)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if f in chosen else Qt.CheckState.Unchecked)
            self.folders.addItem(item)
        self.folders.itemChanged.connect(lambda _i: self._count())

        # Rules
        rules_box = QWidget()
        rules_layout = QVBoxLayout(rules_box)
        rules_layout.setContentsMargins(0, 0, 0, 0)
        self.match = QComboBox()
        self.match.addItem("Songs matching all of these rules", "all")
        self.match.addItem("Songs matching any of these rules", "any")
        self.match.currentIndexChanged.connect(lambda _i: self._count())
        self.rules_grid = QVBoxLayout()
        add = QPushButton("Add rule")
        add.clicked.connect(lambda: self._add_rule())
        rules_layout.addWidget(self.match)
        rules_layout.addLayout(self.rules_grid)
        rules_layout.addWidget(add, alignment=Qt.AlignmentFlag.AlignLeft)
        rules_layout.addStretch(1)
        self.rule_rows: list[tuple[QWidget, QComboBox, QComboBox, QLineEdit, QLineEdit]] = []
        if selection is not None and selection.kind == "rules":
            self.match.setCurrentIndex(self.match.findData(selection.definition.get("match", "all")))
            for r in selection.definition.get("rules", []):
                self._add_rule(r)
        else:
            self._add_rule()

        # By hand
        self.manual_note = QLabel()
        self.manual_note.setWordWrap(True)

        self.pages = QStackedWidget()
        self.pages.addWidget(self.folders)
        self.pages.addWidget(rules_box)
        self.pages.addWidget(self.manual_note)

        self.standard = QComboBox()
        self.standard.addItem(f"All {len(STANDARD_SPACES)} standard spaces", "five")
        self.standard.addItem("Only the 'all' space (faster for large selections)", "all")
        self.standard.setToolTip("Spaces fitted automatically for this selection. 'all' comes first, so the "
                                 "selection opens as soon as it is ready; the others follow in the background.")
        if selection is not None:
            self.standard.setCurrentIndex(self.standard.findData(selection.standard))
        form = QFormLayout()
        form.addRow("Name:", self.name)
        form.addRow("Songs:", self.kind)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.count)
        form2 = QFormLayout()
        form2.addRow("Fit automatically:", self.standard)
        layout.addLayout(form2)
        layout.addWidget(buttons)
        self._kind_changed()

    # --- rules ------------------------------------------------------------------------

    def _add_rule(self, rule: dict | None = None) -> None:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        field, op = QComboBox(), QComboBox()
        for k, v in RULE_FIELDS.items():
            field.addItem(v, k)
        for k, v in RULE_OPS.items():
            op.addItem(v, k)
        value, value2 = QLineEdit(), QLineEdit()
        value2.setPlaceholderText("to")
        remove = QPushButton("✕")
        remove.setFixedWidth(28)
        for w in (field, op, value, value2, remove):
            h.addWidget(w)
        if rule:
            field.setCurrentIndex(field.findData(rule["field"]))
            op.setCurrentIndex(op.findData(rule["op"]))
            v = rule.get("value")
            if isinstance(v, list):
                value.setText(str(v[0]))
                value2.setText(str(v[1]))
            else:
                value.setText(str(v or ""))
        elif self.rule_rows == []:
            op.setCurrentIndex(op.findData("contains"))
        entry = (row, field, op, value, value2)
        self.rule_rows.append(entry)
        self.rules_grid.addWidget(row)

        def update():
            between = op.currentData() == "between"
            value2.setVisible(between)
            value.setPlaceholderText("from" if between else "text")
            self._count()

        def drop():
            self.rule_rows.remove(entry)
            row.deleteLater()
            self._count()

        for w in (field, op):
            w.currentIndexChanged.connect(lambda _i: update())
        for w in (value, value2):
            w.textChanged.connect(lambda _t: self._count())
        remove.clicked.connect(drop)
        update()

    # --- result -----------------------------------------------------------------------

    def _kind_changed(self, *_):
        kind = self.kind.currentData()
        self.pages.setCurrentIndex([k for k, _ in self.KINDS].index(kind))
        if kind == "manual":
            n = len(self.project.library.selection_track_ids(self.selection)) if self.selection else len(self.shown)
            self.manual_note.setText(
                f"<p>{n} songs.</p><p>{'Starts with the songs checked in the song list. ' if not self.selection else ''}"
                "Add or remove songs later with <b>Selections → Add checked songs to</b> and "
                "<b>Remove checked songs from the current selection</b>.</p>")
        self._count()

    def definition(self) -> dict:
        kind = self.kind.currentData()
        if kind == "folders":
            return {"folders": [self.folders.item(i).text() for i in range(self.folders.count())
                                if self.folders.item(i).checkState() == Qt.CheckState.Checked]}
        if kind == "rules":
            rules = []
            for _row, field, op, value, value2 in self.rule_rows:
                if op.currentData() == "between":
                    v = [value.text().strip(), value2.text().strip()]
                    if not any(v):
                        continue
                else:
                    v = value.text().strip()
                    if not v and op.currentData() in ("contains", "not_contains"):
                        continue
                rules.append({"field": field.currentData(), "op": op.currentData(), "value": v})
            return {"match": self.match.currentData(), "rules": rules}
        return {}

    def _count(self) -> None:
        kind = self.kind.currentData()
        if kind == "manual":
            self.count.setText("")
            return
        probe = Selection(0, "", kind, self.definition())
        ids = set(self.project.library.selection_track_ids(probe, list(self.project.tracks().values())))
        analysed = sum(1 for t in self.project.analysed_ids() if t in ids)
        self.count.setText(f"{len(ids)} songs match ({analysed} analysed)")

    def _accept(self) -> None:
        name = self.name.text().strip()
        if not name:
            QMessageBox.information(self, self.windowTitle(), "Give the selection a name.")
            return
        others = {s.name.lower() for s in self.project.selections()
                  if self.selection is None or s.id != self.selection.id}
        if name.lower() in others:
            QMessageBox.information(self, self.windowTitle(), f"There is already a selection named '{name}'.")
            return
        if self.kind.currentData() == "manual" and self.selection is None and not self.shown:
            QMessageBox.information(self, self.windowTitle(),
                                    "Check some songs in the song list first: a hand-made selection starts "
                                    "with them.")
            return
        self.accept()

    def result_spec(self) -> dict:
        return {"name": self.name.text().strip(), "kind": self.kind.currentData(),
                "definition": self.definition(), "standard": self.standard.currentData()}


class OldAnalysesDialog(QDialog):
    """The analyses other versions of the program left (`old_analyses`), to tick and delete. Nothing is
    ticked at first, and nothing is deleted here: `chosen` says what was asked for."""

    HEADERS = ("Analysis", "Songs", "Spaces", "Last written", "Size")

    def __init__(self, found: list[Analysis], cfg: FeatureConfig, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Old analyses")
        self.found = found
        self.chosen: list[Analysis] = []
        intro = QLabel("Features and spaces left by other versions of the analysis. This version of "
                       f"{NAME} does not use them; an earlier one would, and without them would have to analyse "
                       "the songs again. Your music files, the current analysis and its spaces are not touched.")
        intro.setWordWrap(True)
        self.table = QTableWidget(len(found), len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(list(self.HEADERS))
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        for i, a in enumerate(found):
            songs = f"{a.songs:,}" + ("" if a.catalogued else " (not in the catalog)")
            when = datetime.fromtimestamp(a.newest).strftime("%Y-%m-%d") if a.newest else "–"
            cells = (a.describe(cfg).capitalize(), songs, str(len(a.spaces)), when, size_text(a.size))
            tip = f"Folder name: {a.key}" + ("\nSpaces (by selection): " + ", ".join(a.spaces) if a.spaces else "")
            if not a.catalogued and a.songs:
                tip += "\nNo song of the catalog is recorded with this analysis."
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                if j == 0:
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Unchecked)
                elif j != 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        self.total = QLabel()
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.delete_button = box.addButton("Delete…", QDialogButtonBox.ButtonRole.DestructiveRole)
        self.delete_button.setAutoDefault(False)
        self.delete_button.clicked.connect(self._delete)
        box.rejected.connect(self.reject)
        self.table.itemChanged.connect(self._on_ticked)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(self.table)
        layout.addWidget(self.total)
        layout.addWidget(box)
        self.resize(720, 360)
        self._on_ticked()

    def ticked(self) -> list[Analysis]:
        return [a for i, a in enumerate(self.found) if self.table.item(i, 0).checkState() == Qt.CheckState.Checked]

    def _on_ticked(self, *_) -> None:
        ticked = self.ticked()
        self.delete_button.setEnabled(bool(ticked))
        self.total.setText(f"{size_text(sum(a.size for a in ticked))} ticked of "
                           f"{size_text(sum(a.size for a in self.found))}")

    def _delete(self) -> None:
        ticked = self.ticked()
        n = len(ticked)
        if QMessageBox.question(
                self, "Delete old analyses",
                f"Delete {'this analysis' if n == 1 else f'these {n} analyses'} and "
                f"{'its' if n == 1 else 'their'} spaces ({size_text(sum(a.size for a in ticked))})?\n"
                "This cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self.chosen = ticked
            self.accept()


class FailedFilesDialog(QDialog):
    def __init__(self, errors: list[tuple[str, str]], parent=None, what: str = "analysed"):
        super().__init__(parent)
        self.setWindowTitle(f"Files that could not be {what} ({len(errors)})")
        table = QTableWidget(len(errors), 2)
        table.setHorizontalHeaderLabels(["File", "Error"])
        for i, (path, err) in enumerate(errors):
            table.setItem(i, 0, QTableWidgetItem(path))
            table.setItem(i, 1, QTableWidgetItem(err or ""))
        table.resizeColumnsToContents()
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(table)
        layout.addWidget(box)
        self.resize(900, 400)
