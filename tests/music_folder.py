"""Small music folders made up for tests of the catalogue: files whose sound, tags and places a test changes."""

from pathlib import Path

import mutagen
import numpy as np
import soundfile as sf

from hz441 import Project

from kept import save_parts

RATE = 22050


def sound(seed: int, seconds: float = 2.0) -> np.ndarray:
    return (0.2 * np.random.default_rng(seed).standard_normal(int(seconds * RATE))).astype(np.float32)


def write(path: Path, seed: int, seconds: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, sound(seed, seconds), RATE)
    return path


def tag(path: Path, **tags) -> None:
    file = mutagen.File(path, easy=True)
    if file.tags is None:
        file.add_tags()
    if path.suffix == ".wav":
        from mutagen.id3 import TIT2

        file.tags.add(TIT2(encoding=3, text=tags["title"]))
    else:
        file.update(tags)
    file.save()


class Music:
    """A music folder with songs a, b and c, each with an analysis on record, parts and chords."""

    def __init__(self, folder: Path):
        self.folder, self.data = folder / "music", folder / "data"
        for i, name in enumerate("abc"):
            write(self.folder / f"{name}.flac", i)
            tag(self.folder / f"{name}.flac", title=f"Song {name}")
        self.project = Project(self.data)
        self.project.add_source(self.folder)
        self.project.scan()
        self.a, self.b, self.c = (self.song(f"{name}.flac") for name in "abc")
        for t in (self.a, self.b, self.c):
            self.work(t)

    def work(self, track_id: int) -> None:
        p = self.project
        p.library.record_features(track_id, p.cfg.key, status="ok")
        p.store.path(track_id).parent.mkdir(parents=True, exist_ok=True)
        p.store.path(track_id).write_bytes(b"features")
        x = np.stack([sound(1)] * 2)
        save_parts(p.parts, track_id, 0.25 * np.stack([x] * 4), x)
        p.heard.save(track_id, "btc", np.zeros((3, 170)), 0.0, 10.0)

    def song(self, name: str) -> int:
        return next(t.id for t in self.project.tracks().values() if Path(t.path) == self.folder / name)

    def song_listed(self, name: str) -> int:
        """One of the collection, by its title."""
        return next(t.id for t in self.project.library.collection() if t.title == f"Song {name}")

    def all_there(self, *track_ids: int) -> bool:
        p = self.project
        return all(p.store.exists(t) and p.parts.exists(t) and t in p.heard.ids("btc") for t in track_ids)

    @property
    def tracks(self):
        return self.project.tracks()
