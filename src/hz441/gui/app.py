"""Main window: panels docked around the 3D views (see layout.py), the player underneath; the
toolbar picks the selection of songs and its space; menus drive the analysis pipeline."""

from __future__ import annotations

import sys
import time

import shiboken6
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

# pygfx canvases schedule their draws through rendercanvas's Qt loop. By default it times delayed
# calls in a helper thread, which can fire into Qt objects already deleted when the app quits
# ("Error in CallLaterThread callback: Signal source has been deleted"). Qt's own timers avoid that
# (rendercanvas only prefers the thread for timing accuracy on Windows).
from rendercanvas.qt import loop as _canvas_loop  # noqa: E402

from .. import NAME, SLUG, SUBTITLE
from ..analysis.state_colors import PALETTES
from ..config import FeatureConfig

_canvas_loop._use_call_later_via_thread = False
from ..embedding.measures import MEASURES
from ..library import ALL_MUSIC
from ..old_analyses import size_text
from ..project import Project
from ..versions import WATCHED, installed
from .across_panel import AcrossPanel
from .audition_panel import AuditionPanel
from .chords_dialog import ChordsDialog
from .chords_dialog import remember_speed as remember_hearing_speed
from .components_panel import ComponentsPanel
from .dialogs import FailedFilesDialog, FitDialog, LayoutsDialog, OldAnalysesDialog, SelectionDialog, forgetting
from .draft_line import remember_analysis
from .first_start import CHOOSE, EVERYTHING, LOOKING, FirstStart
from .job_bar import JobBar
from .jobs import JobRunner
from .layout import Docking
from .library_panel import LibraryPanel
from .library_window import LibraryWindow
from .map_panel import MapPanel
from .meters_panel import METER_KEYS, METER_TITLES, Meters
from .lanes_panel import LanesPanel
from .mixer import Mixer
from .mixer_dock import MixerDock
from .mixer_panel import MixerPanel
from .parts_dialog import PartsDialog, remember_speed
from .player import Player
from .portraits_panel import PortraitsPanel
from .scene3d import ROTATIONS, rotation, set_rotation
from .shadow_panel import ShadowPanel
from .side_by_side import SideBySidePanel
from .song_panel import SongPanel
from .space_view import SpaceView
from .spectrogram3d import SpectrogramSurface
from .state import AppState
from .states_panel import StatesPanel
from .stats_panel import StatsPanel
from .style import install as install_style
from .timelines_panel import TimelinesPanel
from .transport import Transport
from .walks_panel import WalksPanel


SEPARATING = "Separating into parts"      # the job's title
READING = "Reading the notes of the parts"
HEARING = "Hearing chords"


def _ask(dialog) -> int:
    """Run a modal dialog and have it deleted once control is back in the event loop (its answers can
    still be read until then). A dialog given the window as parent otherwise lives on, hidden, as the
    window's child, and the ones left at exit were destroyed by PySide in no particular order: a crash."""
    try:
        return dialog.exec()
    finally:
        dialog.deleteLater()


def _update_library(project: Project, progress) -> dict:
    """Scan all folders, analyse new files, (re)fit the spaces that need it, in every selection."""
    scan = project.scan(progress=progress)
    before, start = set(project.analysed_ids()), time.monotonic()
    ok, err = project.extract(progress=progress)
    seconds = time.monotonic() - start
    fitted = project.update_spaces(progress=progress)
    return {"added": scan.added, "listed": scan.listed, "moved": scan.moved, "back": scan.back, "lost": len(scan.lost),
            "retagged": scan.retagged, "waiting": scan.waiting, "away": scan.away, "guessed": scan.guessed, "analysed": ok,
            "failed": err, "fitted": fitted, "new": [t for t in project.analysed_ids() if t not in before], "seconds": seconds}


# What a look and its work found, in songs.
FOUND = {"added": "added", "listed": "new in the music folders but not in the library", "moved": "in another place",
         "back": "found again", "lost": "not found", "retagged": "with other tags", "waiting": "still being written",
         "analysed": "analysed", "failed": "failed"}


def update_text(r: dict) -> str:
    """What an update of the library did."""
    parts = [f"the folder {folder} is not there, so its songs wait for it" for folder in r.get("away", [])]
    parts += [f"{r[key]:,} {text}" for key, text in FOUND.items() if r.get(key)]
    if r.get("guessed"):
        parts.append(f"{r['guessed']} tagged from file names")
    if r["fitted"]:
        parts.append("fitted " + ", ".join(r["fitted"]))
    return "Library updated: " + (", ".join(parts) or "nothing changed")


class MainWindow(QMainWindow):
    def __init__(self, project: Project):
        super().__init__()
        self.setWindowTitle(f"{NAME} — {SUBTITLE}")
        self.project = project
        self.state = AppState(project)
        self.player = Player(self.state, self)
        self.player.unplayable.connect(lambda why: self.statusBar().showMessage(why, 10000))
        self.jobs = JobRunner(project, self)
        self.library_window: LibraryWindow | None = None        # made when it is first asked for
        self._quitting = False

        # Docking area (QtAds): 3D views and panels, with the player as a fixed bar underneath.
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        self.docking = Docking(body)
        self.views: dict[str, SpaceView] = {}
        self.active_view: SpaceView | None = None
        for key in dict.fromkeys(["view1", *Docking.saved_views()]):
            self._new_view(key, beside=False)
        songs = LibraryPanel(self.state)
        songs.forgetRequested.connect(self._forget)
        self.docking.add("library", "Songs", songs)
        self.docking.add("across", "Across songs", AcrossPanel(self.state))
        self.docking.add("components", "Components", ComponentsPanel(self.state))
        self.docking.add("song", "Song", SongPanel(self.state))
        timelines = TimelinesPanel(self.state)
        self.docking.add("timelines", "Timelines", timelines)
        self.docking.add("states", "States", StatesPanel(self.state))
        self.meters = Meters(self.state, self)
        for name, panel in self.meters.panels.items():
            self.docking.add(METER_KEYS[name], METER_TITLES[name], panel)
        self.audition = AuditionPanel(self.state, self.player)
        self.docking.add("audition", "Audition", self.audition)
        self.shadow = ShadowPanel(self.state, self.player)
        self.docking.add("shadow", "Shadow", self.shadow)
        self.walks = WalksPanel(self.state, self.player)
        self.docking.add("walks", "Walks", self.walks)
        self.state.walkRequested.connect(lambda *_: self.docking.show_beside_views("walks", below=True))
        self.map_panel = MapPanel(self.state, self.jobs)
        self.docking.add("map", "Map", self.map_panel)
        self.maps: dict[str, MapPanel] = {"map": self.map_panel}
        self.stats_panel = StatsPanel(self.state, self.jobs)
        self.docking.add("stats", "Statistics", self.stats_panel)
        self.portraits = PortraitsPanel(self.state, self.jobs)
        self.docking.add("portraits", "Portraits", self.portraits)
        self.side_by_side = SideBySidePanel(self.state, self.portraits.data)
        self.docking.add("side", "Side by side", self.side_by_side)
        self.mixer = Mixer(self.state, self.player, self)
        self.mixers = MixerDock(MixerPanel(self.mixer), LanesPanel(self.walks.mixer), lambda: self.walks.playing)
        self.docking.add("mixer", "Mixer", self.mixers)
        self.walks.mixerAsked.connect(lambda: self._show_mixer(self.mixers.show_lanes))
        self.state.mapAxesRequested.connect(self._show_map_axes)
        for key in Docking.saved_extras():
            if key.startswith("map") and key[3:].isdigit():
                self._new_map(key)
        self.state.deckRequested.connect(lambda *_: self.docking.show_beside_views("audition", below=True))
        self.state.newSelectionRequested.connect(lambda: self._new_selection(kind="manual"))
        surface = SpectrogramSurface()
        surface_dock = self.docking.add("surface", "3D surface", surface)
        timelines.attach_surface(surface, lambda: self.docking.show_beside_views("surface"))
        surface_dock.visibilityChanged.connect(lambda visible: visible and timelines.feed_surface())
        self.docking.manager.focusedDockWidgetChanged.connect(self._on_focus)
        self.state.axisRequested.connect(lambda axis, key: self.active_view and self.active_view.set_axis(axis, key))
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        body_layout.addWidget(self.docking.manager, 1)
        body_layout.addWidget(line)
        self.transport = transport = Transport(self.state, self.player)
        transport.add_toggle(self.shadow.action)
        transport.mixChosen.connect(lambda: self._show_mixer(self.mixers.show_song))
        body_layout.addWidget(transport)
        self.setCentralWidget(body)

        toolbar = QToolBar("Space")
        toolbar.setObjectName("space-toolbar")
        toolbar.addWidget(QLabel(" Selection: "))
        self.sel_box = QComboBox()
        self.sel_box.setToolTip("The songs being explored. Selections → New selection… makes another one.")
        toolbar.addWidget(self.sel_box)
        toolbar.addWidget(QLabel("  Space: "))
        self.spaces = QComboBox()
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
        self.versions_button = QPushButton()       # songs analysed with another librosa
        self.versions_button.setFlat(True)
        self.versions_button.setStyleSheet("color: #d9822b;")
        self.versions_button.clicked.connect(self._ask_analyse_again)
        self.statusBar().addWidget(self.versions_button)
        self.job_bar = JobBar(self.jobs)
        self.statusBar().addPermanentWidget(self.job_bar, 1)     # its widgets in the middle (job_bar)
        self.statusBar().messageChanged.connect(self.job_bar.make_room)

        # --- menus ---
        music_menu = self.menuBar().addMenu("&Music")
        music_menu.addAction("&Library…", self.show_library, QKeySequence("Ctrl+L"))
        self.update_action = music_menu.addAction("&Update library", self.update_library)
        self.update_action.setShortcut(QKeySequence("Ctrl+U"))
        self.update_action.setToolTip("Scan folders, analyse new files, fit missing and out-of-date spaces")
        self.retry_action = music_menu.addAction("&Retry failed files", self._retry_failed)
        self.old_action = music_menu.addAction("Remove &old analyses…", self._remove_old_analyses)
        self.old_action.setToolTip("See what other versions of the analysis left in the data folder, and delete it")
        music_menu.addSeparator()
        self.parts_action = music_menu.addAction("&Separate into parts…", self._separate)
        self.parts_action.setToolTip("Drums, bass, voice and the rest of each song apart (optional)")
        self.remove_parts_action = music_menu.addAction("Remove separated &parts…", self._remove_parts)
        self.hear_action = music_menu.addAction("&Hear the chords…", lambda: self._hear_chords())
        self.hear_action.setToolTip("The chords of each song, sevenths among them, by two small networks (optional)")
        self.remove_heard_action = music_menu.addAction("Remove the &chords heard…", self._remove_heard)
        music_menu.addSeparator()
        music_menu.addAction("&Quit", self.close, QKeySequence.StandardKey.Quit)

        sel_menu = self.menuBar().addMenu("S&elections")
        sel_menu.addAction("&New selection…", self._new_selection)
        sel_menu.addAction("New selection from &checked songs…", lambda: self._new_selection(kind="manual"))
        self.edit_sel_action = sel_menu.addAction("&Edit current selection…", lambda: self._edit_selection())
        self.delete_sel_action = sel_menu.addAction("&Delete current selection", self._delete_selection)
        sel_menu.addSeparator()
        self.add_to_menu = sel_menu.addMenu("&Add checked songs to")
        self.add_to_menu.aboutToShow.connect(self._fill_add_to)
        self.remove_shown_action = sel_menu.addAction("&Remove checked songs from the current selection",
                                                      self._remove_shown)
        sel_menu.addSeparator()
        self.undo_shown_action = sel_menu.addAction("&Undo checked songs", self.state.undo_shown)
        self.redo_shown_action = sel_menu.addAction("Red&o checked songs", self.state.redo_shown)
        self.undo_shown_action.setEnabled(False)
        self.redo_shown_action.setEnabled(False)
        self.state.shownChanged.connect(self._update_undo_actions)
        sel_menu.aboutToShow.connect(self._update_selection_actions)

        space_menu = self.menuBar().addMenu("&Spaces")
        self.fit_action = space_menu.addAction("&Fit a space…", self._fit_dialog)
        self.refit_action = space_menu.addAction("&Refit all spaces", self._refit_all)
        self.layouts_action = space_menu.addAction("Compute &layouts of current space…", self._compute_layouts)
        self.layouts_action.setToolTip("Fit 3D layouts of the current space (UMAP, densMAP, PaCMAP, t-SNE), or fit "
                                       "them again, without refitting the space: its components, states and "
                                       "other layouts stay as they are")
        self.delete_action = space_menu.addAction("&Delete current space", self._delete_space)

        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction("&New 3D view", self._new_view, QKeySequence("Ctrl+N"))
        view_menu.addAction("New &map", self._new_map)
        panels = view_menu.addMenu("&Panels")
        panels.addAction(self.docking.docks["view1"].toggleViewAction())
        meter_keys = list(METER_KEYS.values())
        for action in self.docking.toggle_actions([k for k in self.docking.order if k not in meter_keys]):
            panels.addAction(action)
        self._meters_menu(panels.addMenu("&Meters"), meter_keys)
        layouts = view_menu.addMenu("&Layouts")
        self.addActions(list(self.docking.builtin.values()))
        layouts.aboutToShow.connect(lambda: self.docking.fill_menu(layouts, self))
        view_menu.addSeparator()
        view_menu.addAction("Reset camera", lambda: self.active_view and self.active_view.home())
        rotation_menu = view_menu.addMenu("3D &rotation")
        rotation_menu.setToolTipsVisible(True)
        group = QActionGroup(self)
        self.rotation_actions = {}
        for mode, label in ROTATIONS.items():
            action = rotation_menu.addAction(label, lambda m=mode: set_rotation(m))
            action.setCheckable(True)
            action.setChecked(mode == rotation())
            group.addAction(action)
            self.rotation_actions[mode] = action
        self.rotation_actions["trackball"].setToolTip("Left-drag turns the 3D scenes about the screen's axes, "
                                                      "so they can be rolled over and seen from any side")
        self.rotation_actions["orbit"].setToolTip("Left-drag turns the 3D scenes about the up axis and tilts "
                                                  "them, short of the poles; Z stays up")
        colors_menu = view_menu.addMenu("State &colours")
        colors_menu.setToolTipsVisible(True)
        colors_group = QActionGroup(self)
        self.state_color_actions = {}
        for name, label in PALETTES.items():
            action = colors_menu.addAction(label, lambda n=name: self.state.set_state_colors(n))
            action.setCheckable(True)
            action.setChecked(name == self.state.state_colors)
            colors_group.addAction(action)
            self.state_color_actions[name] = action
        self.state_color_actions["sound"].setToolTip("States that sound alike get similar colours (their place "
                                                     "in the space as a colour): families of shades show regions")
        self.state_color_actions["distinct"].setToolTip("Every state its own hue, unrelated to how it sounds: "
                                                        "exact repeats of one state stand out")
        view_menu.addAction("Save 3D view as image…", self._save_image, QKeySequence("Ctrl+Shift+S"))
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction("About", self._about)

        self.spaces.currentTextChanged.connect(self._load_space)
        self.sel_box.activated.connect(self._on_selection_chosen)
        self.jobs.busyChanged.connect(self._on_busy)
        self.jobs.failed.connect(lambda title, err: QMessageBox.warning(self, title, err))
        self.jobs.cancelled.connect(lambda title: self.statusBar().showMessage(
            f"{title}: cancelled. Finished work is kept; "
            + {SEPARATING: "separating again", READING: "the next start", HEARING: "hearing them again"}.get(title, "Update library")
            + " continues from there.", 8000))
        self._restore()
        saved = int(QSettings().value("selection", ALL_MUSIC))
        self.state.set_selection(saved if self.project.selection(saved) is not None else ALL_MUSIC)
        self._list_selections()
        self._list_spaces()
        self._refresh_summary()
        if not project.tracks():
            QTimer.singleShot(0, self, self._first_start)
        else:
            QTimer.singleShot(0, self, self._add_missing_forms)
            QTimer.singleShot(0, self, self._read_parts)

    # --- library pipeline -------------------------------------------------------------

    def _show_mixer(self, page) -> None:
        """The Mixer panel, beside the 3D views, with this page of its two."""
        page()
        self.docking.show_beside_views("mixer", fitted=True)

    def _first_start(self) -> None:
        """There is no library yet: ask where the music is, and which of it is wanted."""
        dialog = FirstStart(self.project, self.jobs, self)
        _ask(dialog)
        self._after_change()
        if dialog.answer == EVERYTHING:
            self.update_library()
        elif dialog.answer == CHOOSE:
            self.show_library()

    def show_library(self) -> None:
        if self.library_window is None:
            self.library_window = LibraryWindow(self.state, self.player, self)
            self.library_window.applied.connect(self._library_chosen)
            self.library_window.lookAsked.connect(self._look_at_folders)
            self.library_window.preview.unplayable.connect(lambda why: self.statusBar().showMessage(why, 10000))
        self.library_window.show()
        self.library_window.raise_()
        self.library_window.activateWindow()

    def _library_chosen(self, waiting: bool) -> None:
        """Ticks were applied; `waiting`: songs of the library wait to be analysed, or for their place in the spaces."""
        self._after_change()
        if waiting and not self._quitting:
            self.update_library()

    def _look_at_folders(self) -> None:
        """List what is in the music folders, without working anything out."""
        self._after_change()                # (songs may have gone with a folder)
        self.jobs.submit(LOOKING, lambda project, progress: project.scan(progress), lambda _: self._after_change())

    def update_library(self) -> None:
        self.jobs.submit("Updating library", _update_library, self._library_updated)

    def _library_updated(self, r: dict) -> None:
        self.statusBar().showMessage(update_text(r), 10000)
        self._after_change()
        tracks = self.project.tracks()
        remember_analysis([tracks[t].duration or 0 for t in r.get("new", ()) if t in tracks], r.get("seconds", 0))
        self._read_parts()                  # of songs analysed again
        if r.get("new") and self.project.heard.ids("btc"):      # the others have their chords
            self._hear_chords([("New songs", r["new"])])

    def _forget(self, songs: list[int]) -> None:
        """Songs that are not found leave the library, if the user means it."""
        if self.jobs.busy:
            self.statusBar().showMessage("Songs can be forgotten once the work in the background is done", 8000)
            return
        if QMessageBox.question(self, "Forget songs", f"Forget {forgetting(self.project, songs)}",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return

        def job(project, progress):
            progress("Forgetting songs", 0, 0)
            project.forget(songs)
            return project.update_spaces(progress=progress)

        def done(fitted):
            self.statusBar().showMessage(f"{len(songs):,} song{'s' * (len(songs) != 1)} forgotten"
                                         + (f"; fitted {', '.join(fitted)}" if fitted else ""), 10000)
            self._after_change()

        self.jobs.submit("Forgetting songs", job, done)

    def _retry_failed(self) -> None:
        def job(project, progress):
            ok, err = project.extract(retry_errors=True, progress=progress)
            return {"analysed": ok, "failed": err, "fitted": project.update_spaces(progress=progress)}

        self.jobs.submit("Retrying failed files", job, self._library_updated)

    def _ask_analyse_again(self) -> None:
        """Songs analysed with another version of librosa: what that means, and an offer to redo them."""
        other = self.project.other_versions()
        n = sum(other.values())
        if not n or self.jobs.busy:
            return
        used = "\n".join(f"  {k} song{'s' * (k != 1)}: librosa {v or '(unknown version)'}"
                         for v, k in sorted(other.items()))
        box = QMessageBox(QMessageBox.Icon.Information, "Songs analysed with another librosa",
                          f"librosa {installed().get(WATCHED, '?')}, installed now, did not analyse these songs:\n\n"
                          f"{used}\n\nVersions of librosa can place beats and measure sound a little differently, "
                          "so songs analysed with different ones are not strictly comparable.\n\n"
                          "Analysing them again takes as long as their first analysis, and their spaces are then "
                          "fitted again. If you cancel it, it goes on from there next time.", parent=self)
        again = box.addButton("Analyse again", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Close)
        _ask(box)
        if box.clickedButton() is again:
            self._analyse_again()

    def _analyse_again(self) -> None:
        def job(project, progress):
            ok, err = project.extract(again=True, progress=progress)
            return {"analysed": ok, "failed": err, "fitted": project.update_spaces(progress=progress)}

        self.jobs.submit("Analysing songs again", job, self._library_updated)

    def _remove_old_analyses(self) -> None:
        found = self.project.old_analyses()
        if not found:
            self.statusBar().showMessage("No old analyses: the data folder holds only the current one", 8000)
            return
        dialog = OldAnalysesDialog(found, self.project.cfg, self)
        _ask(dialog)
        chosen = dialog.chosen
        if not chosen:
            return

        def job(project, progress):
            for i, a in enumerate(chosen):
                progress("Deleting old analyses", i, len(chosen))
                project.delete_old_analysis(a.key)
            return sum(a.size for a in chosen)

        self.jobs.submit("Deleting old analyses", job, lambda n: self.statusBar().showMessage(
            f"Old analyses deleted: {size_text(n)} freed", 10000))

    def _song_choices(self) -> list[tuple[str, list[int]]]:
        """The sets of songs that a network can be given: the selection, everything, the checked ones."""
        choices = [("All music", self.project.analysed_ids())]
        if self.state.sel != ALL_MUSIC:
            choices.insert(0, (self._sel_name(self.state.sel), self.project.selection_ids(self.state.sel)))
        if self.state.shown:
            choices.append(("Checked songs", list(self.state.shown)))
        return choices

    def _separate(self) -> None:
        dialog = PartsDialog(self.project, self._song_choices(), self)
        if not _ask(dialog):
            return
        ids, runner, instruments = dialog.track_ids, dialog.runner, dialog.instruments

        def job(project, progress):
            start = time.monotonic()
            outcome = project.separate(ids, runner, progress, instruments)
            return outcome, time.monotonic() - start

        self.jobs.submit(SEPARATING, job, lambda result: self._separated(runner, *result, instruments))

    def _separated(self, runner, outcome, seconds: float, instruments: bool = False) -> None:
        tracks = self.project.tracks()
        remember_speed(runner, sum(tracks[t].duration or 0 for t in outcome.done if t in tracks), seconds, instruments)
        if outcome.done:
            self.state.partsChanged.emit()
        n, bad = len(outcome.done), len(outcome.failed)
        self.statusBar().showMessage(f"{n:,} song{'s' * (n != 1)} separated into parts"
                                     + (f", {bad:,} could not be" if bad else ""), 10000)
        if bad:
            _ask(FailedFilesDialog([(tracks[t].path if t in tracks else f"#{t}", why) for t, why in outcome.failed],
                                   self, "separated"))
        self._read_parts()

    def _read_parts(self) -> None:
        """The notes of the separated parts that lack them, in the background: after a separation, after an analysis that
        changed the beats, and at the start for what was left."""
        if not self.project.parts_unread():
            return

        def done(result):
            read, failed = result
            n = len(read)
            if n:
                self.state.partNotesRead.emit()
            self.statusBar().showMessage(f"Notes read from the parts of {n:,} song{'s' * (n != 1)}"
                                         + (f"; {len(failed):,} could not be: {failed[0][1]}" if failed else ""), 10000)

        self.jobs.submit(READING, lambda project, progress: project.read_parts(progress), done)

    def _remove_parts(self) -> None:
        size = self.project.parts.size()
        if not size:
            self.statusBar().showMessage("No song has been separated into parts", 8000)
            return
        n = len(self.project.parts.ids())
        if QMessageBox.question(
                self, "Remove separated parts",
                f"Delete the separated parts of {n:,} song{'s' * (n != 1)} ({size_text(size)})?\nYour music files and the "
                "analysis are not touched. Separating the songs again would take as long as the first time.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return

        def job(project, progress):
            progress("Removing separated parts", 0, 0)
            project.remove_parts()

        def done(_):
            self.state.partsChanged.emit()
            self.statusBar().showMessage(f"Separated parts deleted: {size_text(size)} freed", 10000)

        self.jobs.submit("Removing separated parts", job, done)

    def _hear_chords(self, choices: list[tuple[str, list[int]]] | None = None) -> None:
        dialog = ChordsDialog(self.project, choices or self._song_choices(), self)
        if not _ask(dialog):
            return
        ids, runner = dialog.track_ids, dialog.runner

        def job(project, progress):
            """[(network, what it did, seconds)]: Tsumugi goes over the songs that BTC could hear."""
            start = time.monotonic()
            runs = [("btc", project.hear_btc(ids, progress), time.monotonic() - start)]
            if runner is not None:
                bad, start = {t for t, _ in runs[0][1].failed}, time.monotonic()
                runs.append(("tsumugi", project.hear_tsumugi([t for t in ids if t not in bad], runner, progress),
                             time.monotonic() - start))
            return runs

        self.jobs.submit(HEARING, job, lambda runs: self._chords_heard(runner, runs))

    def _chords_heard(self, runner, runs) -> None:
        tracks = self.project.tracks()
        done, failed = set(), {}
        for network, outcome, seconds in runs:
            remember_hearing_speed(network, runner, sum(tracks[t].duration or 0 for t in outcome.done if t in tracks), seconds)
            done |= set(outcome.done)
            failed |= dict(outcome.failed)
        if done:
            self.state.chordsHeard.emit()
        n, bad = len(done - set(failed)), len(failed)
        self.statusBar().showMessage(f"Chords heard in {n:,} song{'s' * (n != 1)}"
                                     + (f"; {bad:,} could not be" if bad else ""), 10000)
        if bad:
            _ask(FailedFilesDialog([(tracks[t].path if t in tracks else f"#{t}", why) for t, why in failed.items()], self, "heard"))

    def _remove_heard(self) -> None:
        size = self.project.heard.size()
        if not size:
            self.statusBar().showMessage("No song has had its chords heard", 8000)
            return
        n = len(self.project.heard.ids("btc") | self.project.heard.ids("tsumugi"))
        if QMessageBox.question(
                self, "Remove the chords heard",
                f"Delete what the networks heard in {n:,} song{'s' * (n != 1)} ({size_text(size)}), and the networks?\nYour "
                "music files, the analysis and the separated parts are not touched.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        def removed(_):
            self.state.chordsHeard.emit()
            self.statusBar().showMessage(f"Chords heard deleted: {size_text(size)} freed", 10000)

        self.jobs.submit("Removing the chords heard", lambda project, progress: project.remove_heard(), removed)

    def _show_failed(self) -> None:
        _ask(FailedFilesDialog(self.project.library.errors(self.project.cfg.key), self))

    # --- selections -------------------------------------------------------------------

    def _sel_name(self, sel: int) -> str:
        s = self.project.selection(sel)
        return s.name if s is not None else f"#{sel}"

    def _list_selections(self) -> None:
        self.sel_box.blockSignals(True)
        self.sel_box.clear()
        for s in self.project.selections():
            self.sel_box.addItem(s.name, s.id)
            self.sel_box.setItemData(self.sel_box.count() - 1, s.describe().capitalize(), Qt.ItemDataRole.ToolTipRole)
        self.sel_box.setCurrentIndex(max(self.sel_box.findData(self.state.sel), 0))
        self.sel_box.blockSignals(False)

    def _spaces_to_fit(self) -> list[str]:
        """'Selection/space' for every space that Update library would fit."""
        selections = self.project.selections()
        todo = []
        for s in selections:
            prefix = f"{s.name}/" if len(selections) > 1 else ""
            todo += [prefix + n for n in self.project.spaces_to_fit(s.id)]
        return todo

    def _add_missing_forms(self) -> None:
        """Spaces fitted before song forms (M23) get them in the background: every song's labelled
        parts and form measures (Update library would add them too). Until then the Song panel and
        Timelines label the songs they show as they show them."""
        todo = [(s.id, n) for s in self.project.selections() for n in self.project.spaces_without_forms(s.id)]
        if not todo:
            return

        def job(project, progress):
            for sel, name in todo:
                project.add_forms(name, sel, progress)
            return len(todo)

        def done(n):
            self.statusBar().showMessage(f"Song forms added to {n} space{'s' * (n != 1)}", 8000)
            self._after_change(self.state.embedding_name)

        self.jobs.submit("Song forms", job, done)

    def _on_selection_chosen(self, i: int) -> None:
        sel = self.sel_box.itemData(i)
        if sel is None or sel == self.state.sel:
            return
        if self.project.embeddings(sel):
            self._switch_selection(sel)
        else:
            self.sel_box.setCurrentIndex(max(self.sel_box.findData(self.state.sel), 0))  # until it is ready
            self._prepare_selection(sel)

    def _switch_selection(self, sel: int, select: str | None = None) -> None:
        self.state.set_selection(sel)
        QSettings().setValue("selection", sel)
        self._list_selections()
        self._list_spaces(select or "all")
        self._refresh_summary()

    def _prepare_selection(self, sel: int) -> None:
        """Fit a selection's spaces: 'all' first, then switch to it; the others follow in a second job."""
        name = self._sel_name(sel)
        if not self.project.selection_ids(sel):
            self._empty_selection(sel)
            return
        self.statusBar().showMessage(f"Preparing '{name}': fitting its 'all' space first", 8000)

        def first(project, progress):
            return project.update_spaces(progress, sel=sel, only=["all"])

        def first_done(_fitted):
            self.project.refresh()
            if self.project.selection(sel) is not None and self.project.embeddings(sel):
                self.state.invalidate()
                self._switch_selection(sel, "all")

        self.jobs.submit(f"Preparing '{name}'", first, first_done)
        if len(self.project.standard_spaces(sel)) > 1:
            self.jobs.submit(f"Fitting the other spaces of '{name}'",
                             lambda project, progress: project.update_spaces(progress, sel=sel),
                             lambda _fitted: self._after_change())

    def _empty_selection(self, sel: int) -> None:
        """A selection without analysed songs cannot become the current one (it has no spaces), so it
        is edited or deleted from here (e.g. after its music folder was removed from the disk)."""
        name = self._sel_name(sel)
        box = QMessageBox(QMessageBox.Icon.Information, "Selection",
                          f"'{name}' has no analysed songs. Edit it, delete it, or add music folders and "
                          "update the library.", parent=self)
        edit = box.addButton("Edit…", QMessageBox.ButtonRole.ActionRole)
        delete = box.addButton("Delete selection", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Close)
        delete.setEnabled(not self.jobs.busy)
        _ask(box)
        if box.clickedButton() is edit:
            self._edit_selection(sel)
        elif box.clickedButton() is delete and not self.jobs.busy:
            self.project.delete_selection(sel)
            self._after_change()

    def _new_selection(self, kind: str | None = None) -> None:
        dialog = SelectionDialog(self.project, shown=self.state.shown, kind=kind, parent=self)
        if not _ask(dialog):
            return
        spec = dialog.result_spec()
        manual = spec["kind"] == "manual"
        sel = self.project.library.add_selection(spec["name"], spec["kind"], spec["definition"], spec["standard"],
                                                 track_ids=self.state.shown if manual else ())
        self._list_selections()
        self._prepare_selection(sel)

    def _edit_selection(self, sel: int | None = None) -> None:
        current = self.project.selection(self.state.sel if sel is None else sel)
        if current is None or current.builtin:
            return
        dialog = SelectionDialog(self.project, selection=current, parent=self)
        if not _ask(dialog):
            return
        spec = dialog.result_spec()
        self.project.library.update_selection(current.id, name=spec["name"],
                                              definition=None if current.kind == "manual" else spec["definition"],
                                              standard=spec["standard"])
        self._list_selections()
        self._update_selection_spaces(current.id)

    def _update_selection_spaces(self, sel: int) -> None:
        """Refit what a change of songs made out of date (and fit standard spaces now wanted)."""
        if self.project.spaces_to_fit(sel):
            self.jobs.submit(f"Updating the spaces of '{self._sel_name(sel)}'",
                             lambda project, progress: project.update_spaces(progress, sel=sel),
                             lambda _fitted: self._after_change())
        else:
            self._refresh_summary()

    def _delete_selection(self) -> None:
        current = self.project.selection(self.state.sel)
        if current is None or current.builtin:
            return
        if QMessageBox.question(self, "Delete selection", f"Delete the selection '{current.name}' and its spaces?"
                                "\nThe songs themselves are not touched.") != QMessageBox.StandardButton.Yes:
            return
        self._switch_selection(ALL_MUSIC)
        self.project.delete_selection(current.id)
        self._after_change()

    def _update_undo_actions(self, *_args) -> None:
        """Undo and Redo of the checked songs, enabled when there is a step to take."""
        self.undo_shown_action.setEnabled(self.state.can_undo_shown())
        self.redo_shown_action.setEnabled(self.state.can_redo_shown())

    def _update_selection_actions(self) -> None:
        current = self.project.selection(self.state.sel)
        own = current is not None and not current.builtin
        self.edit_sel_action.setEnabled(own)
        self.delete_sel_action.setEnabled(own and not self.jobs.busy)
        self.remove_shown_action.setEnabled(own and current.kind == "manual" and bool(self.state.shown))
        self.add_to_menu.setEnabled(bool(self.state.shown))

    def _fill_add_to(self) -> None:
        self.add_to_menu.clear()
        manual = [s for s in self.project.selections() if s.kind == "manual"]
        for s in manual:
            self.add_to_menu.addAction(s.name, lambda sel=s.id: self._add_shown(sel))
        if manual:
            self.add_to_menu.addSeparator()
        self.add_to_menu.addAction("New selection…", lambda: self._new_selection(kind="manual"))

    def _add_shown(self, sel: int) -> None:
        ids = list(self.state.shown)
        self.project.library.add_to_selection(sel, ids)
        self.statusBar().showMessage(f"Added {len(ids)} songs to '{self._sel_name(sel)}'", 6000)
        if self.project.embeddings(sel):
            self._update_selection_spaces(sel)

    def _remove_shown(self) -> None:
        sel, ids = self.state.sel, list(self.state.shown)
        self.project.library.remove_from_selection(sel, ids)
        self.statusBar().showMessage(f"Removed {len(ids)} songs from '{self._sel_name(sel)}'", 6000)
        self._update_selection_spaces(sel)

    # --- spaces -----------------------------------------------------------------------

    def _fit_dialog(self) -> None:
        current = self.spaces.currentText() or "all"
        sel = self.state.sel
        dialog = FitDialog(self.project, self.jobs, name=current, sel=sel, parent=self)
        if not _ask(dialog):
            return
        spec = dialog.spec()
        name, kind = spec.pop("name"), spec.pop("kind")

        def job(project, progress):
            fit = project.fit_context_space if kind == "context" else project.fit
            fit(name, sel=sel, progress=progress, **spec)
            return name

        def done(fitted):
            self.statusBar().showMessage(f"Space '{fitted}' fitted", 8000)
            if self.state.sel == sel:
                self._after_change(select=fitted)
            else:
                self._after_change()

        self.jobs.submit(f"Fitting '{name}'", job, done)

    def _refit_all(self) -> None:
        sel = self.state.sel
        self.jobs.submit(f"Refitting the spaces of '{self._sel_name(sel)}'",
                         lambda p, progress: p.update_spaces(progress, force=True, sel=sel),
                         lambda names: self._after_change())

    def _compute_layouts(self) -> None:
        name, sel = self.spaces.currentText(), self.state.sel
        if not name:
            return
        dialog = LayoutsDialog(self.project, name, sel=sel, parent=self)
        if not _ask(dialog):
            return
        spec = dialog.spec()

        def job(project, progress):
            project.compute_layouts(name, spec["names"], sel=sel, tsne_exaggeration=spec["tsne_exaggeration"],
                                    tsne_dof=spec["tsne_dof"], progress=progress)
            return name

        def done(fitted):
            self.statusBar().showMessage(f"Layouts of '{fitted}' computed", 8000)
            self._after_change(select=fitted if self.state.sel == sel else None)

        self.jobs.submit(f"Layouts of '{name}'", job, done)

    def _delete_space(self) -> None:
        name = self.spaces.currentText()
        if not name:
            return
        if QMessageBox.question(self, "Delete space", f"Delete the space '{name}'?") \
                == QMessageBox.StandardButton.Yes:
            self.project.delete_space(name, self.state.sel)
            self.state.embedding_name = None
            self._after_change()

    def _list_spaces(self, select: str | None = None) -> None:
        names = self.state.space_names()
        self.spaces.blockSignals(True)
        self.spaces.clear()
        for n in names:
            self.spaces.addItem(n)
            measures = self.project.space_info(n, self.state.sel).get("measures", [])
            self.spaces.setItemData(self.spaces.count() - 1,
                                    "Measures: " + ", ".join(MEASURES[m].label for m in measures if m in MEASURES),
                                    Qt.ItemDataRole.ToolTipRole)
        self.spaces.blockSignals(False)
        if not names:
            self.info.setText("  no spaces yet: Music → Library…" if not self.project.tracks() else
                              "  no spaces yet: Music → Update library")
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
        if self.project.selection(self.state.sel) is None:      # deleted meanwhile
            self.state.set_selection(ALL_MUSIC)
        self.state.library_changed()
        self._list_selections()
        self._list_spaces(select)
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        s = self.project.status()
        text = f"{s['tracks']:,} tracks · {s['ok']:,} analysed"
        if s["pending"]:
            text += f" · {s['pending']:,} to analyse"
        if s["lost"]:
            text += f" · {s['lost']:,} not found"
        todo = self._spaces_to_fit()
        if todo:
            text += f" · to fit: {', '.join(todo[:4])}" + (f" and {len(todo) - 4} more" if len(todo) > 4 else "")
        if s["pending"] or todo:
            text += " (Ctrl+U to update)"
        self.summary.setText(text)
        self.failed_button.setText(f"{s['error']} failed…")
        self.failed_button.setVisible(s["error"] > 0)
        self.retry_action.setEnabled(s["error"] > 0 and not self.jobs.busy)
        other = sum(s["other_versions"].values())
        self.versions_button.setText(f"{other:,} analysed with another librosa…")
        self.versions_button.setVisible(other > 0)
        self.versions_button.setEnabled(not self.jobs.busy)

    def _on_busy(self, busy: bool) -> None:
        for action in (self.update_action, self.old_action, self.parts_action, self.remove_parts_action, self.hear_action,
                       self.remove_heard_action, self.fit_action, self.refit_action, self.layouts_action,
                       self.delete_action, self.delete_sel_action):
            action.setEnabled(not busy)
        self._refresh_summary()

    # --- window -----------------------------------------------------------------------

    def _meters_menu(self, menu, keys: list[str]) -> None:
        """One check per meter panel (shown beside the 3D views when it was closed or pinned) and all
        of them as a grid there."""
        for key in keys:
            d = self.docking.docks[key]
            action = menu.addAction(d.windowTitle())
            action.setCheckable(True)
            action.setChecked(not d.isClosed())
            action.toggled.connect(lambda on, key=key: self._toggle_meter(key, on))
            d.viewToggled.connect(action.setChecked)
        menu.addSeparator()
        menu.addAction("&All meters beside the 3D view", lambda: self.docking.show_grid(keys)).setToolTip(
            "Every meter docked as a grid to the right of the 3D views")
        menu.setToolTipsVisible(True)

    def _toggle_meter(self, key: str, on: bool) -> None:
        d = self.docking.docks[key]
        if on and d.isClosed():
            self.docking.show_beside_views(key)
        elif not on and not d.isClosed():
            d.toggleView(False)

    # --- 3D views ---------------------------------------------------------------------

    def _new_view(self, key: str | None = None, beside: bool = True) -> SpaceView:
        """Open a 3D view (View → New 3D view); `key` recreates one from the last session."""
        if key is None:
            n = 2
            while f"view{n}" in self.views:
                n += 1
            key = f"view{n}"
        view = SpaceView(self.state, key=key)
        title = "3D view" if key == "view1" else f"3D view {key[4:]}"
        dock = self.docking.add_view(key, title, view, beside=beside)
        self.views[key] = view
        view.activated.connect(lambda view=view: self._set_active(view))
        if key != "view1":
            dock.closed.connect(lambda key=key: self._view_closed(key))
        if self.active_view is None or beside:
            self._set_active(view)
        if self.state.embedding is not None:
            view._on_toolbar_space(self.state.embedding)
        return view

    def _show_map_axes(self, x: str, y: str) -> None:
        """Statistics: Show in the Map: the first Map, its songs placed by the two statistics."""
        self.docking.show_beside_views("map")
        self.map_panel.show_axes(x, y)

    def _new_map(self, key: str | None = None) -> MapPanel:
        """Another Map panel (View → New map), with its own settings; `key` recreates one from the last
        session. Extra maps are deleted when closed."""
        if key is None:
            n = 2
            while f"map{n}" in self.maps:
                n += 1
            key = f"map{n}"
        panel = MapPanel(self.state, self.jobs, key=key)
        dock = self.docking.add_extra(key, f"Map {key[3:]}", panel, beside="map")
        self.maps[key] = panel
        dock.closed.connect(lambda key=key: self._map_closed(key))
        dock.toggleView(True)
        return panel

    def _map_closed(self, key: str) -> None:
        panel = self.maps.pop(key, None)
        if panel is not None:
            panel.shutdown()      # stop a 3D canvas's draw scheduler before Qt deletes the widget

    def _view_closed(self, key: str) -> None:
        view = self.views.pop(key, None)
        if view is not None:
            view.canvas.close()   # stop its draw scheduler before Qt deletes the widget
        if view is self.active_view:
            self._set_active(self.views.get("view1"))

    def _set_active(self, view: SpaceView | None) -> None:
        """The 3D view that menu actions and "show on axis" apply to (the one used last)."""
        self.active_view = view

    def _on_focus(self, _old, now) -> None:
        if now is not None and isinstance(now.widget(), SpaceView):
            self._set_active(now.widget())

    def _save_image(self) -> None:
        name = f"{SLUG} {self.state.embedding_name or ''}.png".replace("  ", " ")
        path, _ = QFileDialog.getSaveFileName(self, "Save 3D view", name, "Images (*.png *.jpg)")
        if path and self.active_view is not None and not self.active_view.save_image(path):
            QMessageBox.warning(self, "Save 3D view", f"Could not write {path}")

    def _about(self) -> None:
        QMessageBox.about(self, f"About {NAME}",
                          f"<b>{NAME}</b> · {SUBTITLE}<br>Explore how the songs of a music library sound: "
                          "every moment placed in shared spaces of sound, to look at, listen to and walk "
                          "through.<br><br>Data: " + str(self.project.data_dir))

    def _restore(self) -> None:
        s = QSettings()
        if s.value("geometry"):
            self.restoreGeometry(s.value("geometry"))
            self.restoreState(s.value("windowState"))   # toolbar position
        else:
            self.resize(1400, 850)
        self.docking.restore()

    def closeEvent(self, event) -> None:
        self._quitting = True
        if self.library_window is not None and not self.library_window.close():        # (it asks about ticks that wait)
            self._quitting = False
            event.ignore()
            return
        if self.jobs.busy:
            answer = QMessageBox.question(self, "Quit", "A job is running. Cancel it and quit?\n"
                                          "Finished work is kept; the rest continues next time.")
            if answer != QMessageBox.StandardButton.Yes:
                self._quitting = False
                event.ignore()
                return
        self.jobs.shutdown()
        if self.library_window is not None:
            self.library_window.shutdown()
        self.audition.shutdown()
        self.shadow.shutdown()
        self.walks.shutdown()
        self.mixer.shutdown()
        self.meters.shutdown()
        self.state.frames.shutdown()
        self.state.heard.shutdown()
        self.state.chords.shutdown()
        self.docking.save()
        s = QSettings()
        s.setValue("geometry", self.saveGeometry())
        s.setValue("windowState", self.saveState())
        self.player.shutdown()
        for view in self.views.values():
            view.canvas.close()
        for panel in self.maps.values():
            panel.shutdown()
        self.maps.clear()
        # Let Qt tear the docks down now, in order, rather than Python's garbage collector at exit:
        # the panels are owned both by Python and by QtAds, and an unordered teardown can crash
        # ("shared QObject was deleted directly"). QtAds's own Python examples do the same.
        self.views.clear()
        self.active_view = None
        self.docking.manager.deleteLater()
        super().closeEvent(event)


def main() -> None:
    """Entry point. Data directory: $HZ441_DATA or ~/.local/share/441hz."""
    import faulthandler

    faulthandler.enable()   # a crash in Qt code then still prints the Python traceback
    run()


def run(data_dir=None, segmentation: str = "beats") -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setOrganizationName(SLUG)
    app.setApplicationName(NAME)
    install_style(app)
    window = MainWindow(Project(data_dir, FeatureConfig(segmentation=segmentation)))
    window.show()
    code = app.exec()
    # Destroy the window, and with it every widget, while the QApplication still exists. `del window`
    # is not enough: reference cycles (slots that capture panels) keep its wrapper alive, and PySide's
    # sweep at exit would then delete what Python owns in no particular order, which can crash.
    shiboken6.delete(window)
    del window
    sys.exit(code)
