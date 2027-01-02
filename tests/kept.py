"""What the tests make once and keep on the disk for the next run: the test library, and the coded sounds of made-up parts.

Each state of the program has a folder of its own, named after everything these depend on: all of the program but its window, the
helpers that make them, and the versions of the libraries used. So a change there makes them anew, and an old copy can never hide
a new fault. The last few states are kept. They lie in `.pytest_cache/441hz`, which can be deleted at any time.
"""

import fcntl
import functools
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Callable
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

import numpy as np

import hz441

FOLDER = Path(__file__).resolve().parents[1] / ".pytest_cache" / "441hz"
STATES = 3              # of the program, the last ones used
LIBRARIES = ("numpy", "scipy", "librosa", "numba", "scikit-learn", "soundfile")
PATHS = (("tracks", "path"), ("files", "path"), ("sources", "path"), ("choices", "folder"))     # in a catalogue


def name_of(program: Path, helpers: list[Path], versions: list[str]) -> str:
    """A name for this state of the program."""
    h = hashlib.sha256("\n".join(versions).encode())
    for file in [*sorted(p for p in program.rglob("*.py") if p.relative_to(program).parts[0] != "gui"), *helpers]:
        h.update(f"\0{file.name} {file.parent.name}\0".encode() + file.read_bytes())
    return h.hexdigest()[:16]


@functools.cache
def state() -> Path:
    """The folder of the present state, made if need be; the oldest ones go."""
    here = Path(__file__).parent
    versions = [sys.version, *(f"{name} {metadata.version(name)}" for name in LIBRARIES)]
    folder = FOLDER / "states" / name_of(Path(hz441.__file__).parent, [here / "helpers.py", here / "conftest.py", Path(__file__)], versions)
    folder.mkdir(parents=True, exist_ok=True)
    os.utime(folder)
    forget_old(folder.parent, STATES)
    return folder


def forget_old(states: Path, keep: int) -> None:
    def used(folder: Path) -> float:
        try:
            return folder.stat().st_mtime
        except OSError:                     # (another process was faster)
            return 0.0

    for old in sorted(states.iterdir(), key=used, reverse=True)[keep:]:
        shutil.rmtree(old, ignore_errors=True)


@contextmanager
def _alone(target: Path):
    """One process at a time makes `target`; the others wait for it."""
    with open(f"{target}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def folder(name: str, make: Callable[[Path], None]) -> Path:
    """The folder that `make(folder)` fills, from the disk if it is there. It appears whole or not at all."""
    there = state() / name
    if not there.exists():
        with _alone(there):
            if not there.exists():
                part = there.with_name(f"{name}.part")
                shutil.rmtree(part, ignore_errors=True)
                make(part)
                part.rename(there)
    return there


def moved(root: Path, old: Path) -> None:
    """The library copied to `root` from `old`, or made there: its songs are looked for where they lie now."""
    db = sqlite3.connect(root / "data" / "library.sqlite")
    with db:
        for table, column in PATHS:
            db.execute(f"UPDATE {table} SET {column} = replace({column}, ?, ?)", (str(old.resolve()), str(root.resolve())))
    db.close()


def library(root: Path, make: Callable[[Path], None]) -> None:
    """Put a copy of the library that `make(folder)` makes into `root`."""
    there = folder("library", make)
    shutil.copytree(there, root, dirs_exist_ok=True)
    moved(root, there.with_name("library.part"))        # (where it was made)


def save_parts(store, track_id: int, sounds: np.ndarray, mix: np.ndarray, info: dict | None = None, instruments=(), backing=False) -> None:
    """As `PartsStore.save`, but the same sounds are coded once and then copied: coding is what takes long."""
    info, instruments = info or {}, list(instruments)
    h = hashlib.sha256(json.dumps([info, instruments, backing, sounds.shape, str(sounds.dtype), mix.shape, str(mix.dtype)]).encode())
    for x in (sounds, mix):
        h.update(np.ascontiguousarray(x).tobytes())

    def make(part: Path) -> None:
        type(store)(part).save(0, [sounds], mix, info, instruments, backing)

    there = folder(f"parts-{h.hexdigest()[:20]}", make)
    path = store.path(track_id)
    shutil.rmtree(path, ignore_errors=True)
    shutil.copytree(type(store)(there).path(0), path)
