"""The work that songs are given when it is asked for: their chords heard, separated into parts, analysed again; and what is deleted.

The Library window and the Songs panel ask for it. Each asks its user once more, runs as a job (`jobs`) and says how it went.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QMessageBox, QWidget

from ..collection import AGAIN, ANALYSED, CHORDS, DELETE, FORGET, HEAR, PARTS, SEPARATE
from ..old_analyses import size_text
from ..parts.run import Outcome, Runner
from .chords_dialog import ChordsDialog
from .chords_dialog import remember_speed as remember_hearing_speed
from .delete_work import DeleteWorkDialog
from .dialogs import FailedFilesDialog, ask, forgetting
from .draft_line import analysis_text
from .jobs import JobRunner
from .parts_dialog import PartsDialog, remember_speed
from .state import AppState

SEPARATING = "Separating into parts"      # the jobs' titles
READING = "Reading the notes of the parts"
HEARING = "Hearing chords"


def _songs(n: int) -> str:
    return f"{n:,} song{'s' * (n != 1)}"


class SongWork(QObject):
    said = Signal(str)              # how it went, for the status bar
    changed = Signal()              # the catalogue is another one
    analysed = Signal(object)       # songs were analysed again: {"analysed": how many, "failed": how many, "fitted": the spaces}

    def __init__(self, state: AppState, jobs: JobRunner, window: QWidget):
        super().__init__(window)
        self.state, self.jobs, self.window = state, jobs, window
        self.project = state.project
        self._kinds = {HEAR: self.hear, SEPARATE: self.separate, AGAIN: self.analyse_again, DELETE: self.delete, FORGET: self.forget}

    def do(self, kind: str, songs: Sequence[int], over: QWidget | None = None) -> None:
        """One of the things that can be done with songs (`collection.Collection.can`). `over`: the window that asks."""
        if self.jobs.busy:
            self.said.emit("This can only be done once the work in the background has ended")
        elif songs:
            self._kinds[kind](list(songs), over or self.window)

    # --- chords ---

    def hear(self, songs: Sequence[int], over: QWidget, new: bool = False) -> None:
        dialog = ChordsDialog(self.project, songs, over, new)
        if not ask(dialog):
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

        self.jobs.submit(HEARING, job, lambda runs: self._heard(runner, runs))

    def _heard(self, runner: Runner | None, runs: list[tuple[str, Outcome, float]]) -> None:
        done, failed = set(), {}
        for network, outcome, seconds in runs:
            remember_hearing_speed(network, runner, self._music(outcome.done), seconds)
            done |= set(outcome.done)
            failed |= dict(outcome.failed)
        if done:
            self.state.chordsHeard.emit()
        self.said.emit(f"Chords heard in {_songs(len(done - set(failed)))}" + (f"; {len(failed):,} could not be" if failed else ""))
        self._say_failed(list(failed.items()), "heard")

    # --- parts ---

    def separate(self, songs: Sequence[int], over: QWidget) -> None:
        dialog = PartsDialog(self.project, songs, over)
        if not ask(dialog):
            return
        ids, runner, instruments = dialog.track_ids, dialog.runner, dialog.instruments

        def job(project, progress):
            start = time.monotonic()
            outcome = project.separate(ids, runner, progress, instruments)
            return outcome, time.monotonic() - start

        self.jobs.submit(SEPARATING, job, lambda result: self.separated(runner, *result, instruments))

    def separated(self, runner: Runner, outcome: Outcome, seconds: float, instruments: bool = False) -> None:
        remember_speed(runner, self._music(outcome.done), seconds, instruments)
        if outcome.done:
            self.state.partsChanged.emit()
        bad = len(outcome.failed)
        self.said.emit(f"{_songs(len(outcome.done))} separated into parts" + (f", {bad:,} could not be" if bad else ""))
        self._say_failed(outcome.failed, "separated")
        self.read_parts()

    def read_parts(self) -> None:
        """The notes of the separated parts that lack them, in the background: after a separation, after an analysis that
        changed the beats, and at the start for what was left."""
        if not self.project.parts_unread():
            return

        def done(result):
            read, failed = result
            if read:
                self.state.partNotesRead.emit()
            self.said.emit(f"Notes read from the parts of {_songs(len(read))}"
                           + (f"; {len(failed):,} could not be: {failed[0][1]}" if failed else ""))

        self.jobs.submit(READING, lambda project, progress: project.read_parts(progress), done)

    # --- the analysis ---

    def analyse_again(self, songs: Sequence[int], over: QWidget) -> None:
        """Songs that could not be analysed, or were with another version of librosa."""
        time_, _size = analysis_text(self.project.tracks(), songs)
        one = len(songs) == 1
        text = (f"Analyse {'this song' if one else f'these {len(songs):,} songs'} again? It takes {time_}, and then the spaces are fitted "
                f"again. {'It keeps its' if one else 'Each keeps its'} present analysis, if it has one, until the new one is ready.")
        if QMessageBox.question(over, "Analyse again", text) == QMessageBox.StandardButton.Yes:
            self.analyse(songs)

    def analyse(self, songs: bool | Sequence[int]) -> None:
        """Again, these songs, or (True) all that another version of librosa analysed."""
        def job(project, progress):
            ok, err = project.extract(again=songs, progress=progress)
            return {"analysed": ok, "failed": err, "fitted": project.update_spaces(progress=progress)}

        self.jobs.submit("Analysing songs again", job, self.analysed.emit)

    # --- what is deleted ---

    def delete(self, songs: Sequence[int], over: QWidget) -> None:
        """Some of the songs' work. The songs stay."""
        dialog = DeleteWorkDialog(self.project.work_on_disk(songs), self.project.networks(), over)
        if not ask(dialog):
            return
        kinds, networks, size = dialog.kinds, dialog.networks, dialog.size

        def job(project, progress):
            progress("Deleting", 0, 0)
            project.delete_work(songs, kinds)
            for kind in networks:
                project.delete_networks(kind)

        def done(_):
            for kind, signal in ((PARTS, self.state.partsChanged), (CHORDS, self.state.chordsHeard), (ANALYSED, self.changed)):
                if kind in kinds:
                    signal.emit()
            self.said.emit(f"Deleted: {size_text(size)} freed")

        self.jobs.submit("Deleting", job, done)

    def forget(self, songs: Sequence[int], over: QWidget) -> None:
        """Songs that are not found leave the catalogue, with all their work."""
        if QMessageBox.question(over, "Forget songs", f"Forget {forgetting(self.project, list(songs))}",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return

        def job(project, progress):
            progress("Forgetting songs", 0, 0)
            project.forget(songs)
            return project.update_spaces(progress=progress)

        def done(fitted):
            self.said.emit(f"{_songs(len(songs))} forgotten" + (f"; fitted {', '.join(fitted)}" if fitted else ""))
            self.changed.emit()

        self.jobs.submit("Forgetting songs", job, done)

    # --- the rest ---

    def _music(self, songs: Sequence[int]) -> float:
        tracks = self.project.tracks()
        return sum(tracks[t].duration or 0 for t in songs if t in tracks)

    def _say_failed(self, failed: Sequence[tuple[int, str]], what: str) -> None:
        if failed:
            tracks = self.project.tracks()
            ask(FailedFilesDialog([(tracks[t].path if t in tracks else f"#{t}", why) for t, why in failed], self.window, what))


__all__ = ["HEARING", "READING", "SEPARATING", "SongWork"]
