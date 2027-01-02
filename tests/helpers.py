"""Helpers shared by the test files: synthetic songs, the test library's files, markers."""

import os
import threading
import time

import numpy as np
import pytest
import soundfile as sf


SR = 22050


def write_sound(path, sound, rate: int = 44100):
    """A sound as a WAV file that appears whole: a walk is rendered by several threads, and one may look for it while another writes it."""
    partial = path.with_name(f"{threading.get_ident()}-{path.name}")
    sf.write(partial, sound, rate)
    os.replace(partial, path)
    return path


def tone_song(freqs, seconds_each=8.0, bpm=120.0, seed=0):
    """A test 'song': sections of different pitches with a click on every beat."""
    rng = np.random.default_rng(seed)
    parts = []
    for f in freqs:
        t = np.arange(int(seconds_each * SR)) / SR
        parts.append(0.3 * np.sin(2 * np.pi * f * t) + 0.15 * np.sin(2 * np.pi * 2 * f * t))
    x = np.concatenate(parts)
    beat = int(SR * 60 / bpm)
    click = np.exp(-np.arange(400) / 60.0) * rng.standard_normal(400)
    for start in range(0, len(x) - 400, beat):
        x[start:start + 400] += 0.8 * click
    return (x + 0.005 * rng.standard_normal(len(x))).astype(np.float32)


def every_row(rows):
    """The rows of a tree of songs (`collection.rows`) from the top down, however deep."""
    for row in rows:
        yield row
        yield from every_row(row.rows)


def pick(box, data) -> None:
    """Choose the item of a combo box that has this data, as by hand; a list without it is an error."""
    at = box.findData(data)
    assert at >= 0, f"{data!r} is not in the list: {[box.itemData(i) for i in range(box.count())]}"
    box.setCurrentIndex(at)


def song_files(music):
    songs = {
        "low.wav": tone_song([110, 165, 220], seed=1),
        "high.wav": tone_song([880, 1320, 990], seed=2),
        "mixed.wav": tone_song([220, 880, 330], seed=3),
        # 4 s of silence, then music: the intro must be marked silent.
        "quiet_intro.wav": np.concatenate([np.zeros(4 * SR, np.float32), tone_song([440, 660], seed=4)]),
    }
    for name, x in songs.items():
        sf.write(music / name, x, SR)
    sf.write(music / "low_copy.flac", songs["low.wav"], SR)
    (music / "notes.txt").write_text("not audio")
    return len(songs) + 1


# The tests that fit layouts run on one worker when the tests run in parallel (pytest-xdist, `--dist loadgroup`): UMAP keeps
# its compiled code on the disk, and several processes that fill an empty store at once can spoil it.
LAYOUTS = pytest.mark.xdist_group("layouts")


def ids_by_label(project, emb):
    return {project.label(t): int(t) for t in emb.track_ids}


def leaky_energy(notes):
    """The energy (dB) of made-up notes (n, 84), which leaks to the semitones beside each as in a real analysis."""
    leak = 0.2 * (np.pad(notes, ((0, 0), (1, 0)))[:, :-1] + np.pad(notes, ((0, 0), (0, 1)))[:, 1:])
    return 20 * np.log10(np.maximum(notes + leak, 1e-2))


def songs_in(folder, *ids):
    """Stand-ins for songs, {id: track}, whose files, "1.wav" and so on, are there (empty) in this folder, made the current one."""
    from types import SimpleNamespace

    for i in ids:
        (folder / f"{i}.wav").touch()
    return {i: SimpleNamespace(id=i, path=f"{i}.wav", label=f"Song {i}", found=True) for i in ids}


def click_track(panel, row: int, seconds: float, height: float = 0.5) -> None:
    """A real click of the left button on a track of Timelines, at a moment and a height (0–1 of what the track shows)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest

    box = panel.plots[row].vb
    low, high = box.viewRange()[1]
    at = panel.glw.mapFromScene(box.mapViewToScene(QPointF(seconds, low + height * (high - low))))
    QTest.mouseClick(panel.glw.viewport(), Qt.MouseButton.LeftButton, pos=at)


def said(signal) -> list:
    out = []
    signal.connect(lambda *args: out.append(args[0] if len(args) == 1 else args))
    return out


def drag(fader, *values, release=True):
    """The knob, taken with the mouse and moved over these places."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    y, left = fader.height() // 2, Qt.MouseButton.LeftButton
    QTest.mousePress(fader, left, pos=QPoint(round(fader.x_of(fader.value())), y))
    for value in values:
        QTest.mouseMove(fader, QPoint(round(fader.x_of(value)), y))
    if release:
        QTest.mouseRelease(fader, left, pos=QPoint(round(fader.x_of(values[-1])), y))


def click(widget):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)


def wait(app, until, seconds=20.0):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "did not happen"
        app.processEvents()
        time.sleep(0.002)
