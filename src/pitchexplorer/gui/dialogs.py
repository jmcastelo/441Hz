"""Dialogs: music folders, fitting a space, failed files."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget,
                               QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..embedding.measures import MEASURES, SCALARS, STANDARD_SPACES, VECTORS
from ..embedding.model import DEFAULT_SILENCE_DB, suggest_n_states
from ..project import Project
from .jobs import JobRunner


class SourcesDialog(QDialog):
    """Add and remove music folders. Changes apply at once; scanning happens afterwards."""

    def __init__(self, project: Project, first_run: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Music folders")
        self.project = project
        self.changed = False

        intro = QLabel(
            "<b>Welcome to Pitch Explorer.</b><br>Add the folders that hold your music. They are "
            "scanned for audio files, every song is analysed (using all CPU cores), and the shared "
            "sound spaces are fitted. This runs in the background; you can cancel at any time and "
            "continue later." if first_run else
            "Folders scanned for audio files. Removing a folder forgets its tracks (the files on "
            "disk are not touched).")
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
            answer = QMessageBox.question(
                self, "Remove folder",
                f"Forget {path} and the tracks in it?\nThe files on disk are not touched.")
            if answer == QMessageBox.StandardButton.Yes:
                self.project.remove_source(path)
                self.list.takeItem(self.list.row(item))
                self.changed = True


class FitDialog(QDialog):
    """Choose measures and settings for a space, new or existing."""

    def __init__(self, project: Project, runner: JobRunner, name: str = "all", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fit a space")
        self.project, self.runner = project, runner

        self.name = QComboBox()
        self.name.setEditable(True)
        names = list(dict.fromkeys(list(STANDARD_SPACES) + project.embeddings()))
        self.name.addItems(names)
        self.name.setToolTip("Pick an existing space to refit it, or type a new name")

        self.checks: dict[str, QCheckBox] = {}
        measures_box = QWidget()
        grid = QGridLayout(measures_box)
        grid.setContentsMargins(0, 0, 0, 0)
        for col, (title, names_) in enumerate((("Vector measures", VECTORS),
                                               ("Dynamics and texture (one shared weight)", SCALARS))):
            group = QGroupBox(title)
            v = QVBoxLayout(group)
            for m in names_:
                cb = QCheckBox(MEASURES[m].label)
                self.checks[m] = cb
                v.addWidget(cb)
            v.addStretch(1)
            grid.addWidget(group, 0, col)

        self.components = QSpinBox(minimum=2, maximum=64, value=16)
        self.state_model = QComboBox()
        self.state_model.addItem("k-means (fast)", "kmeans")
        self.state_model.addItem("Gaussian mixture (soft, slower)", "gmm")
        self.state_model.addItem("Hidden Markov model (smooth timelines)", "hmm")
        self.n_states = QSpinBox(minimum=2, maximum=512, value=64)
        self.suggest = QPushButton("Suggest…")
        self.suggest.setToolTip("Compare Gaussian mixtures of several sizes on this space (BIC); "
                                "the space must already exist")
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
        self.umap = QCheckBox("Also compute a 3D UMAP projection (display only; slower)")
        self.umap.setToolTip("Groups similar passages into clearer clumps, but its axes have no meaning "
                             "and only nearby distances are reliable.\nThe very first UMAP run compiles "
                             "code and takes about a minute longer.")
        self.silence = QDoubleSpinBox(minimum=-100, maximum=-10, value=DEFAULT_SILENCE_DB, suffix=" dB",
                                      decimals=0, singleStep=5)
        self.silence.setToolTip("Segments quieter than this are treated as silence: left out of the "
                                "fit, the states and passage search. Music typically sits around -20 dB.")

        form = QFormLayout()
        form.addRow("Space", self.name)
        form.addRow("Measures", measures_box)
        form.addRow("Components", self.components)
        form.addRow("State model", self.state_model)
        form.addRow("Number of states", states_row)
        form.addRow("Stay probability", self.p_stay)
        form.addRow("", self.umap)
        form.addRow("Silence below", self.silence)

        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.button(QDialogButtonBox.StandardButton.Ok).setText("Fit")
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(box)

        self.name.currentTextChanged.connect(self._load)
        self.name.setCurrentText(name)
        self._load(name)

    def _load(self, name: str) -> None:
        """Fill the form from a saved space, or from the standard definition."""
        info = self.project.space_info(name)
        measures = info.get("measures") or STANDARD_SPACES.get(name)
        if measures is None:
            return  # a new name: keep whatever is ticked
        settings = info.get("settings", {})
        for m, cb in self.checks.items():
            cb.setChecked(m in measures)
        self.components.setValue(settings.get("n_components", 16))
        self.state_model.setCurrentIndex(max(0, self.state_model.findData(settings.get("state_model", "kmeans"))))
        self.n_states.setValue(settings.get("n_states", 64))
        self.p_stay.setValue(settings.get("p_stay", 0.9))
        self.p_stay.setEnabled(self.state_model.currentData() == "hmm")
        self.umap.setChecked(settings.get("umap", False))
        self.silence.setValue(settings.get("silence_db", DEFAULT_SILENCE_DB))
        self.suggest.setEnabled(name in self.project.embeddings())
        self.suggestion.clear()

    def _suggest(self) -> None:
        name = self.name.currentText()
        self.suggest.setEnabled(False)
        self.suggestion.setText("computing…")

        def job(project, progress):
            return suggest_n_states(project.load_embedding(name), progress=progress)

        def done(scores):
            self.suggest.setEnabled(True)
            if not scores:
                self.suggestion.setText("not enough segments")
                return
            best = min(scores, key=lambda s: s[1])[0]
            self.suggestion.setText(f"lowest BIC at {best} states")
            self.suggestion.setToolTip("\n".join(f"{n:>4} states: BIC {b:,.0f}" for n, b in scores))
            self.n_states.setValue(best)

        self.runner.submit(f"Suggesting states for '{name}'", job, done)

    def _accept(self) -> None:
        if not self.spec()["measures"]:
            QMessageBox.warning(self, "Fit a space", "Tick at least one measure.")
            return
        if not self.spec()["name"].strip():
            QMessageBox.warning(self, "Fit a space", "Give the space a name.")
            return
        self.accept()

    def spec(self) -> dict:
        return {
            "name": self.name.currentText().strip(),
            "measures": [m for m, cb in self.checks.items() if cb.isChecked()],
            "n_components": self.components.value(),
            "n_states": self.n_states.value(),
            "state_model": self.state_model.currentData(),
            "p_stay": self.p_stay.value(),
            "umap": self.umap.isChecked(),
            "silence_db": self.silence.value(),
        }


class FailedFilesDialog(QDialog):
    def __init__(self, errors: list[tuple[str, str]], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Files that could not be analysed ({len(errors)})")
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
