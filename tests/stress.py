"""Closes the window again and again, at a bad moment. By hand, before a milestone ends:

    .venv/bin/python tests/stress.py                      a minute
    .venv/bin/python tests/stress.py --seconds 300 --seed 7
    .venv/bin/python tests/stress.py --python-collects    without `gui/rubbish.py`, to see that the run finds what it is for

Several processes open the window over the test library. Each lets something play or load, switches songs and panels, closes the window after
a random moment, some while it still opens, lets Qt delete everything, and begins again. Meanwhile widgets are let go, threads make rubbish,
and more processes are busy than there are processors, so that what depends on time comes out in another order each time. The test is
that the process lives, does not hang, that no handler fails, and that nothing goes on running. What it did last is printed if it fails.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
PLAYING = ("nothing", "song", "part", "mix", "tour", "walk", "shadow")
PANELS = ("song", "portraits", "timelines", "side", "map", "states", "stats", "across", "components")
HANGS = 40              # seconds for one window
MEMORY = 1.5            # GB for each process
STARTS = 12             # seconds until a process has opened its first window, on a busy computer
CROWD = 3               # more busy processes than processors


# --- one process: windows one after the other ----------------------------------------------------------------

def windows(folder: Path, seed: int, seconds: float, python_collects: bool) -> int:
    """Prints a line of JSON for each window: what is done with it, before it is done, and what was wrong."""
    import faulthandler

    import conftest             # noqa: F401 - the settings of the tests: no screen, no sound, nothing of the user's
    import shiboken6
    import watch
    from helpers import ids_by_label
    from hz441 import Project
    from hz441.gui import app as A
    from hz441.gui.rubbish import Rubbish
    from hz441.gui.song_work import SongWork
    from PySide6.QtCore import QSettings, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    app = QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    app.setQuitOnLastWindowClosed(False)
    QMessageBox.question = lambda *_a, **_k: QMessageBox.StandardButton.Yes
    SongWork.read_parts = lambda self: None                 # (it would start more processes, for each window)
    if not python_collects:
        Rubbish(app)
    errors, foreign = [], [0]
    sys.excepthook = lambda _kind, exc, _trace: errors.append(watch.told(exc))
    import gc
    main = threading.current_thread()
    gc.callbacks.append(lambda phase, _info: foreign.__setitem__(0, foreign[0] + (phase == "start" and threading.current_thread() is not main)))

    class LetGo(QWidget):
        """A widget with a timer that nobody deletes, and that only the collector finds."""

        def __init__(self):
            super().__init__()
            self.me, self.timer = self, QTimer(self, interval=3)
            self.timer.timeout.connect(self.update)
            self.timer.start()

    def make_rubbish():
        while True:
            for _ in range(500):
                ring = {}
                ring["me"] = ring
            time.sleep(0.002)

    for _ in range(2):
        threading.Thread(target=make_rubbish, daemon=True).start()
    letting_go = QTimer(interval=15)
    letting_go.timeout.connect(LetGo)
    letting_go.start()
    before = watch.threads()
    rng, end = random.Random(seed), time.monotonic() + seconds
    while time.monotonic() < end:
        faulthandler.dump_traceback_later(HANGS, exit=True)
        story = {"plays": rng.choice(PLAYING), "panels": rng.sample(PANELS, rng.randint(0, 3)), "songs": rng.randint(0, 3),
                 "closes after": rng.choice([0, 0, rng.randint(1, 60), rng.randint(60, 900)]), "breathes": rng.choice([0, 2, 20])}
        print(json.dumps(story), flush=True)
        QSettings().clear()
        project = Project(folder)
        w = A.MainWindow(project)
        w.show()
        for _ in range(story["breathes"]):
            app.processEvents()
        ids = list(ids_by_label(project, project.load_embedding("all")).values())
        use(w, story, ids, rng)
        QTimer.singleShot(story["closes after"], w.close)
        QTimer.singleShot(story["closes after"] + 450, app.quit)            # (a tour's pause lasts 0.4 s)
        app.exec()
        if w.isVisible():
            errors.append("The window did not close.")
            w.close()
        shiboken6.delete(w)
        del w
        project.close()
        until = time.monotonic() + 10
        while (on := watch.threads() - before) and time.monotonic() < until:
            app.processEvents()
            time.sleep(0.005)
        errors += [f"Still running: thread {watch.doing(t)}" for t in on]
        errors += [f"Still running: {what}" for what in watch.of_qt() if "Rubbish" not in what]
        print(json.dumps({"errors": errors, "foreign": foreign[0]}), flush=True)
        errors.clear()
        foreign[0] = 0
        before |= watch.threads()
    sys.stdout.flush()
    shutil.rmtree(conftest._CONFIG, ignore_errors=True)
    os._exit(0)


def use(w, story: dict, ids: list[int], rng: random.Random) -> None:
    """Let the window do this, without waiting for any of it."""
    from hz441.gui.player import MIX

    if w.state.embedding is None:
        w.state.load_embedding("all")
    for name in story["panels"]:
        w.docking.docks[name].toggleView(True)
        w.docking.docks[name].setAsCurrentTab()
    song = rng.choice(ids)
    match story["plays"]:
        case "song" | "part" | "mix" | "shadow":
            w.player.set_part({"part": "bass", "mix": MIX}.get(story["plays"], ""))
            if story["plays"] == "shadow":
                w.shadow.action.setChecked(True)
            w.state.request_seek(song, rng.uniform(0, 8))
        case "tour":
            w.player.play_excerpts([(song, 0.5, 0.7), (rng.choice(ids), 1.0, 6.0)], key="k")
        case "walk":
            w.walks.new_walk()
            w.walks.play()
    for k in range(story["songs"]):
        w.state.set_focus(ids[k])


# --- all of them -----------------------------------------------------------------------------------------------

def busy() -> None:
    """Keeps a processor busy, as long as the program that started it lives."""
    parent = os.getppid()
    while os.getppid() == parent:
        for _ in range(1_000_000):
            pass


def library(folder: Path) -> None:
    """The test library, its songs in parts."""
    import conftest
    import kept
    from hz441 import Project
    from hz441.audio import load_audio
    from hz441.mix import SR
    from test_parts import save_with_instruments

    kept.library(folder, conftest.make_library)
    project = Project(folder / "data")
    for tid, track in project.tracks().items():
        save_with_instruments(project.parts, tid, load_audio(track.path, SR, stereo=True))
    project.close()
    shutil.rmtree(conftest._CONFIG, ignore_errors=True)


def read(out: Path) -> tuple[int, list[str], int, str]:
    """Of a process: how many windows it closed, what was wrong, the collections in other threads, and what it did last."""
    closed, wrong, foreign, last = 0, [], 0, ""
    for line in out.read_text().splitlines():
        if line.startswith('{"errors"'):
            said = json.loads(line)
            closed, foreign = closed + 1, foreign + said["foreign"]
            wrong += [f"{e.strip()}\n    after {last}" for e in said["errors"]]
        elif line.startswith("{"):
            last = line
    return closed, wrong, foreign, last


def main() -> int:
    parser = argparse.ArgumentParser(description="Close the window again and again, at a bad moment.")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--python-collects", action="store_true", help="without the program's own way of collecting rubbish")
    parser.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.child:
        folder, seed, seconds = options.child
        return windows(Path(folder), int(seed), float(seconds), options.python_collects)

    for end_it in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(end_it, lambda *_: sys.exit(2))       # so that what was started is stopped, and the folder removed
    root = Path(tempfile.mkdtemp(prefix="441hz-stress-"))
    processors = os.cpu_count() or 2
    free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    n = int(max(1, min(processors * 0.6, free / 2 / MEMORY)))
    print(f"{n} processes with windows, {processors + CROWD - n} that only keep the processors busy; seed {options.seed}.", flush=True)
    env = os.environ | {"MALLOC_PERTURB_": "165", "PYTHONFAULTHANDLER": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
    crowd, running, wrong, counts = [], {}, [], Counter()
    try:
        library(root / "library")
        for k in range(n):
            shutil.copytree(root / "library" / "data", root / f"data{k}")
        crowd = [subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(HERE.parent)!r}); import stress; stress.busy()"],
                                  preexec_fn=lambda: os.nice(5)) for _ in range(processors + CROWD - n)]
        end, seed = time.monotonic() + options.seconds, options.seed * 10_000

        def start(k):
            nonlocal seed
            seed += 1
            out, err = root / f"out{seed}", root / f"err{seed}"
            command = [sys.executable, str(HERE), "--child", str(root / f"data{k}"), str(seed), str(end - time.monotonic())]
            with open(out, "w") as o, open(err, "w") as e:
                running[k] = (subprocess.Popen(command + ["--python-collects"] * options.python_collects, stdout=o, stderr=e, env=env,
                                               preexec_fn=lambda: os.nice(5)), out, err, seed)

        for k in range(n):
            start(k)
        while running:
            time.sleep(0.1)
            for k, (process, out, err, its) in list(running.items()):
                if process.poll() is None:
                    if time.monotonic() > end + HANGS + 20:
                        process.kill()
                    continue
                del running[k]
                closed, errors, foreign, last = read(out)
                counts.update(windows=closed, errors=len(errors), foreign=foreign)
                wrong += errors
                if process.returncode:
                    hung = "Timeout (" in err.read_text()
                    counts["hung" if hung else "crashed"] += 1
                    wrong.append(f"{'HUNG' if hung else 'CRASHED'} ({process.returncode}), seed {its}, window {closed + 1}: {last}\n"
                                 + "\n".join(line for line in err.read_text().splitlines()[-400:] if line.startswith((" ", "Fatal", "Thread", "Current", "Timeout")))[:2500])
                    if time.monotonic() < end - STARTS:
                        start(k)
    finally:
        for process in [*crowd, *(p for p, *_ in running.values())]:
            process.kill()
            process.wait()
        shutil.rmtree(root, ignore_errors=True)
    for text, times in Counter(wrong).most_common(12):
        print(f"\n{f'{times} times: ' if times > 1 else ''}{text}")
    print(f"\n{counts['windows']} windows closed, {counts['crashed']} crashes, {counts['hung']} hangs, {counts['errors']} errors; "
          f"{counts['foreign']} collections in another thread than the window's.")
    return 1 if wrong or not counts["windows"] else 0


if __name__ == "__main__":
    sys.exit(main())
