"""Networks over many songs, in processes of their own: cancelling is immediate, the memory is given back, and a card's
driver that fails does not take the program with it. `separate_songs` here; `chords.run` hears chords, and `notes.run` notes, the
same way."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..progress import Progress, report
from . import engines
from .store import PartsStore

WORKER = Path(__file__).with_name("worker.py")
MEMORY_PER_SONG = 4.0       # GB each process needs on the processor (3.5 measured, and the song itself)
CARD_WORKERS = 2            # one separates while the other reads or writes its song
ROOM = 200_000_000          # bytes kept free on the disk
MAX_FAILURES = 3            # songs failing, with none separated, before giving up
STAGE = "Separating into parts"


class SeparationError(RuntimeError):
    """The separation, or another network, cannot run at all (as against one song failing)."""


@dataclass(frozen=True)
class Runner:
    """An engine, and the Python that has it."""
    kind: str               # engines.CARD or PROCESSOR
    label: str
    python: str = sys.executable


@dataclass
class Outcome:
    done: list[int] = field(default_factory=list)
    failed: list[tuple[int, str]] = field(default_factory=list)


def _environment(python: str) -> dict:
    env = dict(os.environ)
    if python != sys.executable:        # another Python must not look into this one's packages
        for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(name, None)
    return env


def probe(python: str = sys.executable, timeout: float = 90.0, what: str = "engines") -> list[Runner]:
    """What a Python can run the separation on, the fastest first, or (`what` = "chords") Tsumugi, or ("notes") Dettato. (Takes a few
    seconds if it has PyTorch.) Raises SeparationError if it is not a Python that works."""
    try:
        out = subprocess.run([python, str(WORKER), "probe"], capture_output=True, text=True, timeout=timeout,
                             env=_environment(python), stdin=subprocess.DEVNULL)
        found = json.loads(out.stdout)[what] if out.returncode == 0 else None
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        raise SeparationError(f"{python} could not be used: {exc}") from exc
    if found is None:
        raise SeparationError(f"{python} could not be used: {_last_line(out.stderr)}")
    return [Runner(kind, label, python) for kind, label in found]


def _last_line(text: str) -> str:
    lines = [x for x in text.strip().splitlines() if x.strip()]
    return lines[-1].strip() if lines else "it stopped without saying why"


def free_memory() -> float:
    """GB that programs can still take; 8 where the system does not say."""
    try:
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:")) / 1e6
    except (OSError, StopIteration, ValueError, IndexError):
        return 8.0


def share_out(kind: str, songs: int, cores: int | None = None, memory: float | None = None) -> tuple[int, int]:
    """(processes, threads of each). On the processor about 60 % of its threads are put to work (more gain nothing), a song
    on each as far as the memory allows."""
    if kind == engines.CARD:
        return min(CARD_WORKERS, max(songs, 1)), 1
    busy = max(1, round(0.6 * (cores or os.cpu_count() or 2)))
    memory = free_memory() if memory is None else memory
    workers = max(1, min(busy, songs, int(memory / MEMORY_PER_SONG)))
    return workers, busy // workers


class _Worker:
    """A running process; what it says arrives in `inbox` as (worker, message), and (worker, None) when it ends."""

    def __init__(self, command: list[str], env: dict, inbox: queue.SimpleQueue):
        self.song: int | None = None
        self.ready = False
        self._errors = tempfile.TemporaryFile()
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errors,
                                         text=True, encoding="utf-8", env=env)
        self._reader = threading.Thread(target=self._read, args=(inbox,), daemon=True)
        self._reader.start()

    def _read(self, inbox: queue.SimpleQueue) -> None:
        for line in self._process.stdout:
            try:
                message = json.loads(line)
            except ValueError:          # cut short: the process was stopped while it spoke
                continue
            inbox.put((self, message))
        inbox.put((self, None))

    def give(self, song: int, path: str, more: Mapping[str, object]) -> None:
        self.song = song
        try:
            self._process.stdin.write(json.dumps({"id": song, "path": path, **more}) + "\n")
            self._process.stdin.flush()
        except OSError:
            pass                        # it has just ended: (worker, None) follows

    def why(self) -> str:
        self._errors.seek(0)
        return _last_line(self._errors.read().decode(errors="replace"))

    def stop(self) -> None:
        self._process.kill()
        self._process.wait()
        self._reader.join(5)
        for f in (self._process.stdin, self._process.stdout, self._errors):
            try:
                f.close()
            except OSError:
                pass


def separate_songs(songs: Sequence[tuple[int, str]], data_dir: str | Path, runner: Runner, model_dir: str | Path,
                   progress: Progress | None = None, workers: int | None = None, worker: Path = WORKER,
                   on_done: Callable[[int], None] | None = None, instruments: bool = False) -> Outcome:
    """Separate `songs`, (track id, path), into the parts store of `data_dir`, the networks' files being there already; with
    their `instruments`, on a card. As `in_processes`. (`worker`: tests give a made-up one.)"""
    if not songs:
        return Outcome()
    store = PartsStore(data_dir)
    store.root.mkdir(parents=True, exist_ok=True)
    store.clean()
    count, threads = share_out(runner.kind, len(songs))
    command = [str(worker), "instruments" if instruments else "separate", runner.kind, str(model_dir), str(data_dir), str(threads)]
    try:
        return in_processes(songs, runner, command, workers or count, store.root, "the separation", STAGE, progress, on_done)
    finally:
        store.clean()


def in_processes(songs: Sequence[tuple[int, str]], runner: Runner, command: Sequence[str], count: int, folder: Path,
                 what: str, stage: str, progress: Progress | None = None, on_done: Callable[[int], None] | None = None,
                 more: Mapping[int, Mapping[str, object]] | None = None) -> Outcome:
    """Give `songs`, (track id, path), to `count` processes of `command`, run by the runner's Python, which write into
    `folder`. `what` they do, for messages, and the `stage` for the progress. `more`: what else they are told of a song.

    A song that fails, or crashes its process, is noted and the others go on. `progress` may raise to stop: the songs
    finished are kept."""
    outcome, todo, total = Outcome(), deque(song for song, _ in songs), len(songs)
    command, env = [runner.python, *command], _environment(runner.python)
    paths, inbox = dict(songs), queue.SimpleQueue()
    team: set[_Worker] = set()

    def start() -> None:
        team.add(_Worker(command, env, inbox))

    def finished(w: _Worker, error: str | None = None) -> None:
        song, w.song = w.song, None
        if error is None:
            outcome.done.append(song)
            if on_done is not None:
                on_done(song)
        else:
            outcome.failed.append((song, error))
            if not outcome.done and len(outcome.failed) >= MAX_FAILURES and (todo or any(x.song is not None for x in team)):
                raise SeparationError(f"the first {len(outcome.failed)} songs all failed. The last one: {error}")

    def dismiss(w: _Worker) -> None:
        team.discard(w)
        w.stop()

    def next_song(w: _Worker) -> None:
        if not todo:
            dismiss(w)
            return
        if shutil.disk_usage(folder).free < ROOM:
            raise SeparationError("the disk is full")
        song = todo.popleft()
        w.give(song, paths[song], (more or {}).get(song, {}))

    report(progress, stage, 0, total)
    try:
        for _ in range(min(count, total)):
            start()
        while team:
            try:
                w, message = inbox.get(timeout=0.2)
            except queue.Empty:
                report(progress, stage, len(outcome.done) + len(outcome.failed), total)     # may stop it
                continue
            if w not in team:
                continue
            if message is None:                     # it ended by itself
                why, song = w.why(), w.song
                if not w.ready:
                    raise SeparationError(f"{what} could not start on {runner.label}: {why}")
                if song is not None:
                    finished(w, f"{what} stopped at this song: {why}")
                dismiss(w)
                if todo:
                    start()
            elif "ready" in message:
                w.ready = True
                next_song(w)
            elif "done" in message:
                finished(w)
                next_song(w)
            elif "failed" in message:
                finished(w, message["error"])
                next_song(w)
            elif "piece" in message and total == 1:
                report(progress, stage + " (pieces)", *message["piece"])
                continue
            report(progress, stage, len(outcome.done) + len(outcome.failed), total)
    finally:
        for w in list(team):
            dismiss(w)
    return outcome
