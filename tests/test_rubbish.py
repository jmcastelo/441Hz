"""Rubbish is collected in the window's thread alone, and the large collections wait for the sound (`gui/rubbish.py`)."""

import gc
import json
import os
import subprocess
import sys
import textwrap
import threading

import pytest

import kept
from conftest import make_library
from helpers import wait


class Ring:
    """Rubbish: it refers to itself, so that only the collector finds it."""

    def __init__(self):
        self.me = self


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def seen():
    """[(generation, how many it found, the thread)] of every collection."""
    out = []

    def note(phase, info):
        if phase == "stop":
            out.append((info["generation"], info["collected"], threading.current_thread()))

    gc.callbacks.append(note)
    yield out
    gc.callbacks.remove(note)


@pytest.fixture
def rubbish(app, monkeypatch, seen):
    """With small numbers, and looked at by hand; `rubbish.sounds` says whether something plays."""
    from hz441.gui import rubbish as R

    for name, value in (("YOUNG", 300), ("TURNS", 2), ("MANY", 5_000), ("TOO_MUCH", 40_000)):
        monkeypatch.setattr(R, name, value)
    r = R.Rubbish(app, lambda: r.sounds)
    r.sounds = False
    assert r.timer.isActive()
    r.timer.stop()
    r.all = 100_000                     # (however many there are: 25 000 more are then a quarter)
    gc.collect()
    seen.clear()
    was = gc.get_freeze_count()
    yield r
    r.end()
    assert gc.isenabled() and gc.get_freeze_count() == 0 <= was
    r.setParent(None)


def rings(n):
    for _ in range(n):
        Ring()


def lasting(n):
    return [Ring() for _ in range(n)]


def turns(seen):
    return [generation for generation, _, _ in seen]


class TestWhenItLooks:
    def test_python_does_not_collect_by_itself(self, rubbish, seen):
        assert not gc.isenabled()
        rings(20_000)
        assert not seen

    def test_a_few_new_objects_are_not_worth_it(self, rubbish, seen):
        rings(20)
        rubbish.look()
        assert not seen

    def test_the_new_ones(self, rubbish, seen):
        rings(1000)
        rubbish.look()
        assert turns(seen) == [0] and seen[0][1] >= 1000

    def test_many_at_once(self, rubbish, seen):
        rings(8000)
        rubbish.look()
        assert turns(seen) == [0] and seen[0][1] >= 8000 and not rubbish.waits
        assert rubbish.more < 1000                                          # they are gone, and there are no more than before

    def test_now_and_then_those_that_lasted_too(self, rubbish, seen):
        for _ in range(7):
            rings(400)
            rubbish.look()
        assert turns(seen) == [0, 0, 1, 0, 0, 1, 0]

    def test_everything_once_there_are_a_quarter_more(self, rubbish, seen):
        kept_alive = lasting(10_000)
        rubbish.look()
        assert 2 not in turns(seen)
        kept_alive += lasting(20_000)
        rubbish.look()
        assert turns(seen)[-1] == 2
        assert rubbish.more == 0 and rubbish.all > 30_000                   # and it starts to count again
        assert gc.get_freeze_count() == 0                                   # nothing stays set aside
        rings(400)
        rubbish.look()
        assert turns(seen)[-1] == 0

    def test_by_itself_in_a_while(self, app, rubbish, seen):
        rubbish.timer.start()
        wait(app, lambda: rings(100) or seen, 10)        # (it counts what is made less what is freed, so what others leave would weigh in)


class TestWhileItSounds:
    def test_the_new_ones_go_on(self, rubbish, seen):
        rubbish.sounds = True
        rings(1000)
        rubbish.look()
        assert turns(seen) == [0] and not rubbish.waits

    def test_many_at_once_wait(self, rubbish, seen):
        rubbish.sounds = True
        rings(6000)
        rubbish.look()
        assert not seen and rubbish.waits
        rings(1000)                                                         # the next ones are few again
        rubbish.look()
        assert turns(seen) == [0] and 1000 <= seen[0][1] < 6000
        rubbish.sounds = False
        rubbish.look()                                                      # it need not be worth it by itself
        assert turns(seen) == [0, 2] and seen[1][1] >= 6000 and not rubbish.waits

    def test_so_do_those_that_lasted_together(self, rubbish, seen):
        """Each time a few, but the third time all of them would be looked through."""
        rubbish.sounds = True
        alive = []
        for _ in range(3):
            alive += lasting(1900)
            rubbish.look()
        assert turns(seen) == [0, 0] and rubbish.waits
        for _ in range(3):
            alive += lasting(400)
            rubbish.look()
        assert turns(seen) == [0, 0, 0, 0, 1]                               # what was set aside is not among them any more

    def test_everything_waits(self, rubbish, seen):
        rubbish.sounds, rubbish.all = True, 10_000
        alive = lasting(4000)
        rubbish.look()
        assert turns(seen) == [0] and rubbish.waits
        rubbish.sounds = False
        rubbish.look()
        assert turns(seen) == [0, 2] and alive

    def test_but_not_for_ever(self, rubbish, seen):
        rubbish.sounds = True
        alive = lasting(25_000)
        rubbish.look()
        assert not seen
        alive += lasting(25_000)
        rubbish.look()
        assert turns(seen) == [2] and not rubbish.waits


def test_what_counts_as_a_sound(app, monkeypatch):
    """A device that asks for its blocks, and nothing for a while after the last one."""
    from hz441.gui import audio_engine as AE

    now = [100.0]
    monkeypatch.setattr(AE, "time", type("Clock", (), {"monotonic": staticmethod(lambda: now[0])}))
    monkeypatch.setattr(AE, "_asked", -1e9)
    assert not AE.playing()
    device = AE._Device(type("Mixer", (), {"render": staticmethod(lambda n: AE.np.zeros((n, 2), AE.np.float32))}))
    device.readData(800)
    now[0] += 0.4
    assert AE.playing()
    now[0] += 0.2
    assert not AE.playing()


RUN = """
    import gc, json, sys, threading, time
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QWidget
    from hz441.gui import app as A

    main, threads, freed, stop = threading.current_thread(), [], [], threading.Event()

    class Widget(QWidget):
        def __init__(self):
            super().__init__()
            self.me = self

        def __del__(self):
            freed.append(threading.current_thread() is main)

    def busy():
        while not stop.is_set():
            for _ in range(3000):
                a = {}
                a["me"] = a
            time.sleep(0.004)

    def execute(app):
        gc.callbacks.append(lambda phase, _info: phase == "start" and threads.append(threading.current_thread() is main))
        workers = [threading.Thread(target=busy, daemon=True) for _ in range(3)]
        for t in workers:
            t.start()
        make = QTimer(interval=20)
        make.timeout.connect(Widget)
        make.start()
        until = time.monotonic() + 25
        enough = QTimer(interval=50)
        enough.timeout.connect(lambda: (len(freed) > 20 and len(threads) > 2 or time.monotonic() > until) and app.quit())
        enough.start()
        code = kept()
        stop.set()
        for t in workers:
            t.join()
        window = next(w for w in app.topLevelWidgets() if isinstance(w, A.MainWindow))
        window.close()
        return code

    kept, QApplication.exec = QApplication.exec, execute
    A.MainWindow._look_when_opened = lambda self: None
    try:
        A.run(sys.argv[1])
    finally:
        print(json.dumps({"collections": threads, "widgets": freed}))
"""


@pytest.mark.slow("the whole program, for a while")
def test_the_program_as_it_starts(tmp_path):
    """With other threads that make most of the rubbish: none of it is collected there."""
    kept.library(tmp_path, make_library)
    env = os.environ | {"XDG_CONFIG_HOME": str(tmp_path / "config")}
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(RUN), str(tmp_path / "data")], env=env, capture_output=True, text=True, timeout=40)
    assert done.returncode == 0, done.stderr[-3000:]
    said = json.loads(done.stdout.splitlines()[-1])
    assert len(said["collections"]) > 2 and all(said["collections"])
    assert len(said["widgets"]) > 20 and all(said["widgets"])
