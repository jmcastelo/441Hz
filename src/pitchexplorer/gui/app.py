"""Main window: docks the panels around the 3D view; menus drive the analysis pipeline."""

from __future__ import annotations

import sys

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (QApplication, QComboBox, QDockWidget, QFileDialog, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QToolBar)

from ..config import FeatureConfig
from ..embedding.measures import MEASURES
from ..project import Project
from .components_panel import ComponentsPanel
from .dialogs import FailedFilesDialog, FitDialog, SourcesDialog
from .job_bar import JobBar
from .jobs import JobRunner
from .library_panel import LibraryPanel
from .player import Player
from .across_panel import AcrossPanel
from .song_panel import SongPanel
from .states_panel import StatesPanel
from .space_view import SpaceView
from .state import AppState
from .transport import Transport


def _update_library(project: Project, progress) -> dict:
    """Scan all folders, analyse new files, (re)fit the spaces that need it."""
    scan = project.scan(progress=progress)
    ok, err = project.extract(progress=progress)
    fitted = project.update_spaces(progress=progress)
    return {"added": scan.added, "updated": scan.updated, "removed": scan.removed,
            "analysed": ok, "failed": err, "fitted": fitted}


class MainWindow(QMainWindow):
    def __init__(self, project: Project):
        super().__init__()
        self.setWindowTitle("Pitch Explorer")
        self.project = project
        self.state = AppState(project)
        self.player = Player(self.state, self)
        self.jobs = JobRunner(project, self)

        self.space = SpaceView(self.state)
        self.setCentralWidget(self.space)

        library = QDockWidget("Library", self)
        library.setObjectName("library")
        library.setWidget(LibraryPanel(self.state))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, library)

        components = QDockWidget("Components", self)
        components.setObjectName("components")
        components.setWidget(ComponentsPanel(self.state))
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, components)

        across = QDockWidget("Across songs", self)
        across.setObjectName("across")
        across.setWidget(AcrossPanel(self.state))
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, across)
        self.tabifyDockWidget(components, across)
        across.raise_()

        song = QDockWidget("Song", self)
        song.setObjectName("song")
        song.setWidget(SongPanel(self.state))
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, song)

        states = QDockWidget("States", self)
        states.setObjectName("states")
        states.setWidget(StatesPanel(self.state))
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, states)
        self.tabifyDockWidget(song, states)
        song.raise_()

        transport = QDockWidget("Player", self)
        transport.setObjectName("transport")
        transport.setWidget(Transport(self.state, self.player))
        transport.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, transport)
        self.splitDockWidget(song, transport, Qt.Orientation.Vertical)  # player full width, under the song

        toolbar = QToolBar("Space")
        toolbar.setObjectName("space-toolbar")
        toolbar.addWidget(QLabel(" Space: "))
        self.spaces = QComboBox()
        self.spaces.setMinimumWidth(140)
        toolbar.addWidget(self.spaces)
        self.info = QLabel()
        toolbar.addWidget(self.info)
        self.addToolBar(toolbar)

        # --- status bar: library summary, job progress, failed files ---
        self.summary = QLabel()
        self.failed_button = QPushButton()
        self.failed_button.setFlat(True)
        self.failed_button.setStyleSheet("color: #d9822b;")
        self.failed_button.clicked.connect(self._show_failed)
        self.statusBar().addWidget(self.summary)
        self.statusBar().addWidget(self.failed_button)
        self.statusBar().addPermanentWidget(JobBar(self.jobs))

        # --- menus ---
        lib_menu = self.menuBar().addMenu("&Library")
        lib_menu.addAction("Music &folders…", self._edit_sources)
        self.update_action = lib_menu.addAction("&Update library", self.update_library)
        self.update_action.setShortcut(QKeySequence("Ctrl+U"))
        self.update_action.setToolTip("Scan folders, analyse new files, refit out-of-date spaces")
        self.retry_action = lib_menu.addAction("&Retry failed files", self._retry_failed)
        lib_menu.addSeparator()
        lib_menu.addAction("&Quit", self.close, QKeySequence.StandardKey.Quit)

        space_menu = self.menuBar().addMenu("&Spaces")
        self.fit_action = space_menu.addAction("&Fit a space…", self._fit_dialog)
        self.refit_action = space_menu.addAction("&Refit all spaces", self._refit_all)
        self.delete_action = space_menu.addAction("&Delete current space", self._delete_space)

        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(library.toggleViewAction())
        view_menu.addAction(components.toggleViewAction())
        view_menu.addAction(across.toggleViewAction())
        view_menu.addAction(song.toggleViewAction())
        view_menu.addAction(states.toggleViewAction())
        view_menu.addAction(transport.toggleViewAction())
        view_menu.addSeparator()
        view_menu.addAction("Reset camera", self.space.home)
        view_menu.addAction("Save 3D view as image…", self._save_image, QKeySequence("Ctrl+Shift+S"))
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction("About", self._about)

        self.spaces.currentTextChanged.connect(self._load_space)
        self.jobs.busyChanged.connect(self._on_busy)
        self.jobs.failed.connect(lambda title, err: QMessageBox.warning(self, title, err))
        self.jobs.cancelled.connect(lambda title: self.statusBar().showMessage(
            f"{title}: cancelled. Finished work is kept; Update library continues from there.", 8000))
        self._restore()
        self._list_spaces()
        self._refresh_summary()
        if not project.sources():
            QTimer.singleShot(0, lambda: self._edit_sources(first_run=True))

    # --- library pipeline -------------------------------------------------------------

    def _edit_sources(self, first_run: bool = False) -> None:
        dialog = SourcesDialog(self.project, first_run=first_run, parent=self)
        accepted = dialog.exec()
        if dialog.changed:
            self.project.refresh()
            self._refresh_summary()
        if accepted and self.project.sources():
            self.update_library()

    def update_library(self) -> None:
        self.jobs.submit("Updating library", _update_library, self._library_updated)

    def _library_updated(self, r: dict) -> None:
        parts = [f"{r[k]} {k}" for k in ("added", "updated", "removed", "analysed", "failed") if r[k]]
        if r["fitted"]:
            parts.append("fitted " + ", ".join(r["fitted"]))
        self.statusBar().showMessage("Library updated: " + (", ".join(parts) or "nothing changed"), 10000)
        self._after_change()

    def _retry_failed(self) -> None:
        def job(project, progress):
            ok, err = project.extract(retry_errors=True, progress=progress)
            return {"added": 0, "updated": 0, "removed": 0, "analysed": ok, "failed": err,
                    "fitted": project.update_spaces(progress=progress)}

        self.jobs.submit("Retrying failed files", job, self._library_updated)

    def _show_failed(self) -> None:
        FailedFilesDialog(self.project.library.errors(self.project.cfg.key), self).exec()

    # --- spaces -----------------------------------------------------------------------

    def _fit_dialog(self) -> None:
        current = self.spaces.currentText() or "all"
        dialog = FitDialog(self.project, self.jobs, name=current, parent=self)
        if not dialog.exec():
            return
        spec = dialog.spec()
        name = spec.pop("name")

        def job(project, progress):
            project.fit(name, progress=progress, **spec)
            return name

        def done(fitted):
            self.statusBar().showMessage(f"Space '{fitted}' fitted", 8000)
            self._after_change(select=fitted)

        self.jobs.submit(f"Fitting '{name}'", job, done)

    def _refit_all(self) -> None:
        self.jobs.submit("Refitting all spaces", lambda p, progress: p.update_spaces(progress, force=True),
                         lambda names: self._after_change())

    def _delete_space(self) -> None:
        name = self.spaces.currentText()
        if not name:
            return
        if QMessageBox.question(self, "Delete space", f"Delete the space '{name}'?") \
                == QMessageBox.StandardButton.Yes:
            self.project.delete_space(name)
            self.state.embedding_name = None
            self._after_change()

    def _list_spaces(self, select: str | None = None) -> None:
        names = self.project.embeddings()
        self.spaces.blockSignals(True)
        self.spaces.clear()
        for n in names:
            self.spaces.addItem(n)
            measures = self.project.space_info(n).get("measures", [])
            self.spaces.setItemData(self.spaces.count() - 1,
                                    "Measures: " + ", ".join(MEASURES[m].label for m in measures if m in MEASURES),
                                    Qt.ItemDataRole.ToolTipRole)
        self.spaces.blockSignals(False)
        if not names:
            self.info.setText("  no spaces yet: Library → Update library")
            return
        wanted = select or self.state.embedding_name or QSettings().value("space", "all")
        self.spaces.setCurrentText(wanted if wanted in names else names[0])
        self._load_space(self.spaces.currentText())

    def _load_space(self, name: str) -> None:
        if not name:
            return
        self.state.load_embedding(name)
        emb = self.state.embedding
        silent = int(emb.silent.sum())
        self.info.setText(f"  {len(emb.track_ids)} tracks · {emb.n_segments:,} segments"
                          f" ({silent:,} silent) · {emb.n_states} states"
                          f" ({emb.settings.get('state_model', '?')})")
        QSettings().setValue("space", name)

    def _after_change(self, select: str | None = None) -> None:
        """Reload everything that a job may have changed."""
        self.project.refresh()
        self.state.invalidate()
        self._list_spaces(select)
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        s = self.project.status()
        text = f"{s['tracks']:,} tracks · {s['ok']:,} analysed"
        if s["pending"]:
            text += f" · {s['pending']:,} to analyse"
        stale = self.project.stale_spaces()
        if stale:
            text += f" · out of date: {', '.join(stale)}"
        if s["pending"] or stale:
            text += " (Ctrl+U to update)"
        self.summary.setText(text)
        self.failed_button.setText(f"{s['error']} failed…")
        self.failed_button.setVisible(s["error"] > 0)
        self.retry_action.setEnabled(s["error"] > 0 and not self.jobs.busy)

    def _on_busy(self, busy: bool) -> None:
        for action in (self.update_action, self.fit_action, self.refit_action, self.delete_action):
            action.setEnabled(not busy)
        self._refresh_summary()

    # --- window -----------------------------------------------------------------------

    def _save_image(self) -> None:
        name = f"pitchexplorer {self.state.embedding_name or ''}.png".replace("  ", " ")
        path, _ = QFileDialog.getSaveFileName(self, "Save 3D view", name, "Images (*.png *.jpg)")
        if path and not self.space.save_image(path):
            QMessageBox.warning(self, "Save 3D view", f"Could not write {path}")

    def _about(self) -> None:
        QMessageBox.about(self, "About Pitch Explorer",
                          "<b>Pitch Explorer</b><br>Explore how songs sound in a shared feature space."
                          "<br><br>Data: " + str(self.project.data_dir))

    def _restore(self) -> None:
        s = QSettings()
        if s.value("geometry"):
            self.restoreGeometry(s.value("geometry"))
            self.restoreState(s.value("windowState"))
        else:
            self.resize(1400, 850)

    def closeEvent(self, event) -> None:
        if self.jobs.busy:
            answer = QMessageBox.question(self, "Quit", "A job is running. Cancel it and quit?\n"
                                          "Finished work is kept; the rest continues next time.")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.jobs.cancel()
        s = QSettings()
        s.setValue("geometry", self.saveGeometry())
        s.setValue("windowState", self.saveState())
        super().closeEvent(event)


def main() -> None:
    """Entry point. Data directory: $PITCHEXPLORER_DATA or ~/.local/share/pitchexplorer."""
    run()


def run(data_dir=None, segmentation: str = "beats") -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setOrganizationName("pitchexplorer")
    app.setApplicationName("Pitch Explorer")
    app.setStyle("Fusion")
    window = MainWindow(Project(data_dir, FeatureConfig(segmentation=segmentation)))
    window.show()
    sys.exit(app.exec())
