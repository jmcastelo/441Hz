"""Main window: docks the panels around the 3D view."""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QApplication, QComboBox, QDockWidget, QLabel, QMainWindow, QMessageBox,
                               QToolBar)

from ..config import FeatureConfig
from ..project import Project
from .library_panel import LibraryPanel
from .player import Player
from .state import AppState
from .transport import Transport


class MainWindow(QMainWindow):
    def __init__(self, project: Project):
        super().__init__()
        self.setWindowTitle("Pitch Explorer")
        self.state = AppState(project)
        self.player = Player(self.state, self)

        # 3D engine under evaluation: PITCHEXPLORER_3D=gl for the pyqtgraph view, default pygfx.
        if os.environ.get("PITCHEXPLORER_3D", "gfx") == "gl":
            from .space_view import SpaceView
        else:
            from .space_view_gfx import SpaceViewGfx as SpaceView
        self.space = SpaceView(self.state)
        self.setCentralWidget(self.space)

        library = QDockWidget("Library", self)
        library.setObjectName("library")
        library.setWidget(LibraryPanel(self.state))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, library)

        transport = QDockWidget("Player", self)
        transport.setObjectName("transport")
        transport.setWidget(Transport(self.state, self.player))
        transport.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, transport)

        toolbar = QToolBar("Embedding")
        toolbar.setObjectName("embedding-toolbar")
        toolbar.addWidget(QLabel(" Embedding: "))
        self.embeddings = QComboBox()
        self.embeddings.setMinimumWidth(140)
        toolbar.addWidget(self.embeddings)
        self.info = QLabel()
        toolbar.addWidget(self.info)
        self.addToolBar(toolbar)

        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(library.toggleViewAction())
        view_menu.addAction(transport.toggleViewAction())
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction("About", self._about)

        self.embeddings.currentTextChanged.connect(self._load_embedding)
        self._restore()
        self._list_embeddings()

    def _list_embeddings(self) -> None:
        names = self.state.project.embeddings()
        if not names:
            self.statusBar().showMessage(
                "No embeddings yet.")
            return
        last = QSettings().value("embedding", "all")
        self.embeddings.addItems(names)
        self.embeddings.setCurrentText(last if last in names else names[0])
        if self.state.embedding is None:  # setCurrentText didn't change the index
            self._load_embedding(self.embeddings.currentText())

    def _load_embedding(self, name: str) -> None:
        if not name:
            return
        self.state.load_embedding(name)
        emb = self.state.embedding
        self.info.setText(f"  {len(emb.track_ids)} tracks · {emb.n_segments:,} segments · view '{emb.view}'")
        QSettings().setValue("embedding", name)

    def _about(self) -> None:
        QMessageBox.about(self, "About Pitch Explorer",
                          "<b>Pitch Explorer</b><br>Explore how songs sound in a shared feature space."
                          "<br><br>Data: " + str(self.state.project.data_dir))

    def _restore(self) -> None:
        s = QSettings()
        if s.value("geometry"):
            self.restoreGeometry(s.value("geometry"))
            self.restoreState(s.value("windowState"))
        else:
            self.resize(1400, 850)

    def closeEvent(self, event) -> None:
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
