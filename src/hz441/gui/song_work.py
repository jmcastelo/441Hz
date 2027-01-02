"""The work that songs are given when it is asked for: their chords heard, separated into parts, the notes of these read, analysed again;
and what is deleted.

The Library window and the Songs panel ask for it. Each asks its user once more, runs as a job (`jobs`) and says how it went.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Iterable, Sequence

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QMessageBox, QWidget

from ..collection import AGAIN, ANALYSE, ANALYSED, CHORDS, DELETE, FORGET, HEAR, INSTRUMENTS, NOTES, PARTS, READ, SEPARATE
from ..old_analyses import size_text
from ..parts.run import ROOM, Outcome, Runner
from . import chords_dialog, notes_dialog, parts_dialog
from .chords_dialog import ChordsDialog
from .chords_dialog import remember_speed as remember_hearing_speed
from .delete_work import DeleteWorkDialog
from .dialogs import FailedFilesDialog, ask, forgetting
from .draft_line import analysis_text
from .jobs import JobRunner
from .new_songs import wanted
from .notes_dialog import NotesDialog
from .parts_dialog import Load, PartsDialog, remember_speed
from .refits import bring_up_to_date, what_follows
from .runners import music_of
from .state import AppState

SEPARATING = "Separating into parts"      # the jobs' titles
READING = "Reading the notes of the parts"
HEARING = "Hearing chords"
HEARING_NOTES = "Hearing the notes of the parts"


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
        self._kinds = {ANALYSE: lambda songs, _over: self.analyse(songs, "Analysing songs"), HEAR: self.hear, SEPARATE: self.separate,
                       READ: self.read_notes, AGAIN: self.analyse_again, DELETE: self.delete, FORGET: self.forget}

    def do(self, kind: str, songs: Sequence[int], over: QWidget | None = None) -> None:
        """One of the things that can be done with songs (`collection.Collection.can`). `over`: the window that asks."""
        if self.jobs.busy:
            self.said.emit("This can only be done once the work in the background has ended")
        elif songs:
            self._kinds[kind](list(songs), over or self.window)

    # --- songs that have joined the library ---

    def give(self) -> None:
        """The songs that joined the library and have been analysed get what is ticked for them (`new_songs`), as was chosen the last
        time; it is asked only if nothing has been chosen yet. What is cancelled goes on after the next update."""
        kinds = wanted(self.project)
        for kind, give in ((CHORDS, self._give_chords), (PARTS, lambda songs: self._give_parts(songs, INSTRUMENTS in kinds))):
            songs = self.project.joined(kind)
            todo = give(songs) if songs and kind in kinds else []
            self.project.library.seen_to(kind, set(songs) - set(todo))
        self._give_notes()

    def _give_notes(self) -> None:
        """The same for the notes of their parts, once all that are to be separated have been."""
        songs, ticked = self.project.joined(NOTES), NOTES in wanted(self.project)
        if not songs or (ticked and self.project.joined(PARTS)):
            return
        todo = self.project.notes_unheard(songs) if ticked else []
        runner = notes_dialog.last_choice(self.project.model_dir)
        if todo and runner is None and not self.read_notes(todo, self.window, new=True):
            todo = []
        elif todo and runner is not None and self._fits(notes_dialog.cost(notes_dialog.work(self.project.tracks(), todo, self.project.parts.with_played()), runner)[1], "for their notes", todo):
            self._read_notes(todo, runner)
        self.project.library.seen_to(NOTES, set(songs) - set(todo))

    def _give_chords(self, songs: list[int]) -> list[int]:
        """The songs that go on waiting for it."""
        choice = chords_dialog.last_choice(self.project.model_dir)
        if choice is None:
            todo = self.project.unheard(songs, "btc")
            return todo if todo and self.hear(todo, self.window, new=True) else []
        networks, runner = choice
        lack = {n: self.project.unheard(songs, n) for n in networks}
        todo = [t for t in songs if any(t in ids for ids in lack.values())]
        size = chords_dialog.cost({n: self._length(ids) for n, ids in lack.items()}, runner, len(todo))[1]
        if todo and self._fits(size, "to hear their chords", todo):
            self._hear(todo, runner)
        return todo

    def _give_parts(self, songs: list[int], instruments: bool) -> list[int]:
        todo = self.project.to_separate(songs, instruments)
        runner = parts_dialog.last_choice(self.project.model_dir, instruments)
        if not todo:
            return []
        if runner is None:
            return todo if self.separate(todo, self.window, new=instruments) else []
        size = parts_dialog.cost(self._load(todo), runner, len(todo), instruments)[1]
        if self._fits(size, "for their parts", todo):
            self._separate(todo, runner, instruments)
        return todo

    def _load(self, songs: Sequence[int]) -> Load:
        return Load.of(self.project.tracks(), songs, self.project.parts.ids(), self.project.parts.with_instruments())

    def _length(self, songs: Iterable[int]) -> float:
        return music_of(self.project.tracks(), list(songs))

    def _fits(self, size: float, what: str, songs: Sequence[int]) -> bool:
        free = shutil.disk_usage(self.project.data_dir).free
        if size + ROOM < free:
            return True
        self.said.emit(f"No room {what}: {_songs(len(songs))} would take {size_text(size)} on the disk, which has {size_text(free)} free")
        return False

    # --- chords ---

    def hear(self, songs: Sequence[int], over: QWidget, new: bool = False) -> bool:
        """Whether it was accepted."""
        dialog = ChordsDialog(self.project, songs, over, new)
        if not ask(dialog):
            return False
        self._hear(dialog.track_ids, dialog.runner)
        return True

    def _hear(self, ids: Sequence[int], runner: Runner | None) -> None:
        """`runner`: of Tsumugi; None for BTC alone."""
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
        self.project.library.seen_to(CHORDS, done | failed.keys())
        if done:
            self.state.chordsHeard.emit()
        self.said.emit(f"Chords heard in {_songs(len(done - set(failed)))}" + (f"; {len(failed):,} could not be" if failed else ""))
        self._say_failed(list(failed.items()), "heard")

    # --- parts ---

    def separate(self, songs: Sequence[int], over: QWidget, new: bool | None = None) -> bool:
        """Whether it was accepted. `new`: they have just joined, and this says whether their instruments are wanted."""
        dialog = PartsDialog(self.project, songs, over, new)
        if not ask(dialog):
            return False
        self._separate(dialog.track_ids, dialog.runner, dialog.instruments)
        return True

    def _separate(self, ids: Sequence[int], runner: Runner, instruments: bool) -> None:
        def job(project, progress):
            start = time.monotonic()
            had = project.parts.ids(), project.parts.with_instruments()
            outcome = project.separate(ids, runner, progress, instruments)
            return outcome, time.monotonic() - start, Load.of(project.tracks(), outcome.done, *had).work

        self.jobs.submit(SEPARATING, job, lambda result: self.separated(runner, *result, instruments))

    def separated(self, runner: Runner, outcome: Outcome, seconds: float, work: float, instruments: bool = False) -> None:
        """`work`: `Load.work` of what was done."""
        remember_speed(runner, work, seconds, instruments)
        self.project.library.seen_to(PARTS, [*outcome.done, *(t for t, _ in outcome.failed)])
        if outcome.done:
            self.state.partsChanged.emit()
        bad = len(outcome.failed)
        self.said.emit(f"{_songs(len(outcome.done))} separated into parts" + (f", {bad:,} could not be" if bad else ""))
        self._say_failed(outcome.failed, "separated")
        self.read_parts()
        self._give_notes()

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

    def read_notes(self, songs: Sequence[int], over: QWidget, new: bool = False) -> bool:
        """The notes of the separated parts by a network, which is another thing. Whether it was accepted."""
        dialog = NotesDialog(self.project, songs, over, new)
        if not ask(dialog):
            return False
        self._read_notes(dialog.track_ids, dialog.runner)
        return True

    def _read_notes(self, ids: Sequence[int], runner: Runner) -> None:
        def job(project, progress):
            start = time.monotonic()
            had = project.parts.with_played()
            outcome = project.hear_notes(ids, runner, progress)
            return outcome, time.monotonic() - start, notes_dialog.work(project.tracks(), outcome.done, had)

        self.jobs.submit(HEARING_NOTES, job, lambda result: self._notes_heard(runner, *result))

    def _notes_heard(self, runner: Runner, outcome: Outcome, seconds: float, work: float) -> None:
        """`work`: as `notes_dialog.work` says of what was done."""
        notes_dialog.remember_speed(runner, work, seconds)
        self.project.library.seen_to(NOTES, [*outcome.done, *(t for t, _ in outcome.failed)])
        if outcome.done:
            self.state.notesHeard.emit()
        bad = len(outcome.failed)
        self.said.emit(f"Notes read in the parts of {_songs(len(outcome.done))}" + (f"; {bad:,} could not be" if bad else ""))
        self._say_failed(outcome.failed, "read")

    # --- the analysis ---

    def analyse_again(self, songs: Sequence[int], over: QWidget) -> None:
        """Songs that could not be analysed, or were with another version of librosa."""
        time_, _size = analysis_text(self.project.tracks(), songs)
        one = len(songs) == 1
        text = (f"Analyse {'this song' if one else f'these {len(songs):,} songs'} again? It takes {time_}, and then {what_follows(len(songs))}. "
                f"{'It keeps its' if one else 'Each keeps its'} present analysis, if it has one, until the new one is ready.")
        if QMessageBox.question(over, "Analyse again", text) == QMessageBox.StandardButton.Yes:
            self.analyse(songs)

    def analyse(self, songs: bool | Sequence[int], title: str = "Analysing songs again") -> None:
        """These songs, or (True) again all that another version of librosa analysed."""
        def job(project, progress):
            ok, err = project.extract(again=songs, progress=progress)
            return {"analysed": ok, "failed": err, **bring_up_to_date(project, progress)}

        self.jobs.submit(title, job, self.analysed.emit)

    # --- what is deleted ---

    def delete(self, songs: Sequence[int], over: QWidget) -> None:
        """Some of the songs' work. The songs stay."""
        dialog = DeleteWorkDialog(self.project.work_on_disk(songs), self.project.networks(), over)
        if not ask(dialog):
            return
        kinds, networks, size = dialog.kinds, dialog.networks, dialog.freed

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
            return bring_up_to_date(project, progress)["fitted"]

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


__all__ = ["HEARING", "HEARING_NOTES", "READING", "SEPARATING", "SongWork"]
