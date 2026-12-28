"""What the tests keep on the disk (`kept.py`): it must never hide a change of the program."""

import os
import re

import numpy as np
import pytest

import kept
from hz441 import Project
from hz441.parts import PARTS
from hz441.parts.store import PartsStore


@pytest.fixture
def program(tmp_path):
    root = tmp_path / "hz441"
    for name in ("walk.py", "analysis/tune.py", "gui/app.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x = 1")
    (tmp_path / "helpers.py").write_text("y = 1")
    return tmp_path


def name(program, versions=("numpy 2",)):
    return kept.name_of(program / "hz441", [program / "helpers.py"], list(versions))


@pytest.mark.parametrize("file", ["hz441/walk.py", "hz441/analysis/tune.py", "helpers.py"])
def test_a_change_makes_everything_anew(program, file):
    before = name(program)
    (program / file).write_text("x = 2")
    assert name(program) != before


def test_another_file_or_library_makes_everything_anew(program):
    names = [name(program), name(program, ["numpy 3"])]
    (program / "hz441/new.py").write_text("")
    names.append(name(program))
    (program / "hz441/new.py").rename(program / "hz441/other.py")
    names.append(name(program))
    assert len(set(names)) == 4


def test_the_window_changes_nothing_kept(program):
    before = name(program)
    (program / "hz441/gui/app.py").write_text("x = 2")
    assert name(program) == before


def test_the_last_states_stay(tmp_path):
    for age, state in enumerate("abcde"):
        (tmp_path / state).mkdir()
        os.utime(tmp_path / state, (1000 - age, 1000 - age))
    kept.forget_old(tmp_path, 3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b", "c"]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty place to keep things in."""
    monkeypatch.setattr(kept, "state", lambda: tmp_path / "state")
    (tmp_path / "state").mkdir()
    return tmp_path


def test_made_once_and_whole(folder):
    made = []

    def make(part):
        part.mkdir()
        (part / "one").write_text("1")
        made.append(part)
        if len(made) == 1:
            raise OSError("the disk is full")

    with pytest.raises(OSError, match="full"):
        kept.folder("thing", make)
    assert not (folder / "state/thing").exists()
    for _ in range(2):
        assert (kept.folder("thing", make) / "one").read_text() == "1"
    assert len(made) == 2


def test_parts_are_as_the_store_writes_them(folder):
    x = np.random.default_rng(0).uniform(-0.2, 0.2, (2, 5000)).astype(np.float32)
    sounds = np.stack([x, x / 2, x / 3, x / 4, x / 5, x / 6])
    here, there = PartsStore(folder / "here"), PartsStore(folder / "there")
    here.save(7, [sounds], x, {"engine": "e"}, ["piano", "left"])
    for song in (1207, 8):                      # made, and copied
        kept.save_parts(there, song, sounds, x, {"engine": "e"}, ["piano", "left"])
        assert there.info(song) == here.info(7) and there.instruments(song) == ("piano", "left")
        assert (there.levels(song) == here.levels(7)).all() and (there.instrument_levels(song) == here.instrument_levels(7)).all()
        for part in (*PARTS, "piano", "left"):  # (but for the number that Ogg gives to each stream)
            assert there.sound(song, part).stat().st_size == here.sound(7, part).stat().st_size
    assert len(list((folder / "state").glob("parts-*[!k]"))) == 1


def test_other_sounds_are_other_parts(folder):
    x = np.zeros((2, 5000), np.float32)
    store = PartsStore(folder)
    kept.save_parts(store, 1, np.stack([x] * 4), x)
    for sounds, mix, more in ((np.stack([x, x, x, x + 0.1]), x, {}), (np.stack([x] * 4), x + 0.1, {}), (np.stack([x] * 4), x, {"info": {"engine": "e"}}),
                              (np.stack([x] * 6), x, {"instruments": ["piano", "left"]}), (np.stack([x] * 6), x, {"instruments": ["guitar", "left"]})):
        kept.save_parts(store, 1, sounds, mix, **more)
    assert len(list((folder / "state").glob("parts-*[!k]"))) == 6
    assert store.instruments(1) == ("guitar", "left")


def test_the_library_lies_where_it_was_copied(project):
    """Each process has a copy of its own, whose songs are its own too."""
    root = project.data_dir.parent
    songs = project.tracks().values()
    assert len(songs) == 5 and all(str(root.resolve()) in t.path and os.path.exists(t.path) for t in songs)
    assert not project.scan().changed and not re.search("states|part", project.library.sources()[0].replace(str(root), ""))


def test_the_kept_library_is_not_the_copy(project):
    """What a test does to its library is not there in the next run."""
    there = kept.state() / "library"
    assert (there / "data/library.sqlite").is_file() and not os.path.samefile(there / "data/library.sqlite", project.data_dir / "library.sqlite")
    assert isinstance(project, Project)
