"""The separated parts on the disk: a folder a song, apart from the features and with a version of its own.

    parts/v1/0000/123/  drums.ogg  bass.ogg  rest.ogg  voice.ogg    the sound, in Vorbis
                        levels.npy                                  how loud each part is, every 0.1 s
                        info.json                                   what separated it, and the song's length
                        saxophone.ogg  piano.ogg  left.ogg          its instruments and what is left of the rest, if they
                        instruments.npy                             were asked for (`pair`), and how loud they are
                        notes-4342b02043.npz                        the notes of the pitched parts, and of the instruments,
                                                                    at each beat and its quarters, where they start, and
                                                                    the hits of the drums
                        played-1.npz                                the notes that Dettato heard in them, if it was asked

The levels are on a grid of time, not of beats, so that they outlive a change in the beats. The notes
(`features.part_notes`) follow the beats of one analysis, the one named; the program reads them again for another. Those that
Dettato heard (`notes`) follow the clock too, and stay.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import zipfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import PARTS, SAMPLE_RATE

VERSION = 1                 # of what is stored: another one separates the songs again
STEP = SAMPLE_RATE // 10    # samples a level covers
COMPRESSION = 0.8           # libsndfile's scale: about 340 kbit/s for the four parts, which changes no measure
BYTES_PER_SECOND = 42_000   # what a second of music takes on the disk, about
INSTRUMENTS_BYTES_PER_SECOND = 25_000       # and its instruments, with what is left, besides
PLAYED = 1                  # version of the notes heard: another one hears them again
HUNDREDTHS = 100            # they are kept in these: of a second, and of being sure
PLAYED_BYTES_PER_SECOND = 160               # what the notes of a second of music, with its instruments, take on the disk, about
_BLOCK = 1 << 16            # frames handed to the encoder at once: a long block can overflow libvorbis's stack
_VERSION_FOLDER = re.compile(r"v\d+")


class Energies:
    """The mean square of a stereo signal over each `STEP` samples, gathered block by block."""

    def __init__(self, samples: int, rows: int):
        self.at = 0
        self.sums = np.zeros((rows, -(-samples // STEP)), np.float64)
        self.counts = np.minimum(STEP, samples - np.arange(self.sums.shape[1]) * STEP)

    def add(self, block: np.ndarray) -> None:
        """(rows, 2, samples): the next samples."""
        n = block.shape[2]
        power = np.square(block, dtype=np.float32).mean(axis=1)
        cells = np.arange(self.at // STEP, (self.at + n - 1) // STEP + 1)
        self.sums[:, cells] += np.add.reduceat(power, np.maximum(cells * STEP - self.at, 0), axis=1, dtype=np.float64)
        self.at += n

    def result(self) -> np.ndarray:
        return (self.sums / self.counts).astype(np.float32)


class PartsStore:
    def __init__(self, data_dir: str | Path):
        self.folder = Path(data_dir).expanduser() / "parts"
        self.root = self.folder / f"v{VERSION}"

    def path(self, track_id: int) -> Path:
        return self.root / f"{track_id // 1000:04d}" / str(int(track_id))

    def exists(self, track_id: int) -> bool:
        return (self.path(track_id) / "info.json").is_file()

    def ids(self) -> set[int]:
        """The songs that have been separated."""
        return {int(f.parent.name) for f in self.root.glob("[0-9]*/[0-9]*/info.json") if f.parent.name.isdigit()}

    def with_instruments(self) -> set[int]:
        """Those whose instruments were separated too."""
        return {int(f.parent.name) for f in self.root.glob("[0-9]*/[0-9]*/instruments.npy") if f.parent.name.isdigit()}

    def instruments(self, track_id: int) -> tuple[str, ...]:
        """The song's instruments and, last, what is left of the rest (`pair.LEFT`); empty if it has only the four parts."""
        return tuple(self.info(track_id).get("instruments", ()))

    def instrument_levels(self, track_id: int) -> np.ndarray:
        """(instruments, steps): as `levels`, of what `instruments` names."""
        return np.load(self.path(track_id) / "instruments.npy")

    def has(self, track_id: int, part: str) -> bool:
        """Whether the song has the sound of this part or instrument."""
        return self.sound(track_id, part).is_file()

    def sound(self, track_id: int, part: str) -> Path:
        """The file of one of the `PARTS`, or of one of the song's `instruments`."""
        return self.path(track_id) / f"{part}.ogg"

    def info(self, track_id: int) -> dict:
        return json.loads((self.path(track_id) / "info.json").read_text())

    def levels(self, track_id: int) -> np.ndarray:
        """(5, steps): the mean square of drums, bass, rest, voice and the whole mix in every 0.1 s."""
        return np.load(self.path(track_id) / "levels.npy")

    def _notes(self, track_id: int, key: str) -> Path:
        return self.path(track_id) / f"notes-{key}.npz"

    def notes_written(self, track_id: int, key: str) -> int | None:
        """When the notes for the analysis `key` were written (ns), if they were."""
        try:
            return self._notes(track_id, key).stat().st_mtime_ns
        except OSError:
            return None

    def notes_names(self, track_id: int, key: str) -> set[str]:
        """The names `save_notes` was given for the analysis `key`; empty if there are none, or they cannot be read."""
        try:
            with np.load(self._notes(track_id, key)) as data:
                return set(data.files)
        except (OSError, ValueError, zipfile.BadZipFile):
            return set()

    def notes(self, track_id: int, key: str, names: Iterable[str] | None = None) -> dict[str, np.ndarray] | None:
        """{name: one row a beat} as `save_notes` was given them, all or these `names`; None if some are not there, or they
        cannot be read."""
        try:
            with np.load(self._notes(track_id, key)) as data:
                found = {name: data[name] for name in (data.files if names is None else names)}
                return {name: v if v.dtype == np.uint8 else v.astype(np.float32) for name, v in found.items()}
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            return None

    def save_notes(self, track_id: int, key: str, values: dict[str, np.ndarray]) -> None:
        """Keep a separated song's notes and hits, in place of those for any other analysis. Bytes as they are, the others in half
        precision: to 0.1 % of a note's strength and 0.06 dB."""
        path = self._notes(track_id, key)           # (its folder has to be there: a song removed meanwhile stays so)
        partial = path.with_name("notes.tmp.npz")
        try:
            np.savez_compressed(partial, **{name: v if v.dtype == np.uint8 else v.astype(np.float16) for name, v in values.items()})
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
        for old in path.parent.glob("notes-*.npz"):
            if old != path:
                old.unlink(missing_ok=True)

    def _played(self, track_id: int) -> Path:
        return self.path(track_id) / f"played-{PLAYED}.npz"

    def with_played(self) -> set[int]:
        """The songs in whose parts Dettato has heard the notes."""
        return {int(f.parent.name) for f in self.root.glob(f"[0-9]*/[0-9]*/played-{PLAYED}.npz") if f.parent.name.isdigit()}

    def has_played(self, track_id: int) -> bool:
        """Whether Dettato has heard the notes of this song."""
        return self._played(track_id).is_file()

    def save_played(self, track_id: int, notes: Mapping[str, np.ndarray]) -> None:
        """Keep the notes that were heard in a separated song: {part or instrument: rows of start and end (s), pitch (MIDI) and how sure
        (0–1)}, in the order of their starts."""
        path = self._played(track_id)               # (its folder has to be there, as for `save_notes`)
        partial = path.with_name("played.tmp.npz")
        try:
            np.savez_compressed(partial, **{part: _packed(rows) for part, rows in notes.items()})
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)

    def played(self, track_id: int, part: str) -> np.ndarray | None:
        """What `save_played` was given of a part; None if its notes have not been heard, or cannot be read."""
        return self.all_played(track_id, (part,)).get(part)

    def all_played(self, track_id: int, parts: Iterable[str]) -> dict[str, np.ndarray]:
        """{part: what `save_played` was given of it} of those of these `parts` whose notes have been heard and can be read."""
        out = {}
        try:
            with np.load(self._played(track_id)) as data:
                for part in parts:
                    if part in data:
                        rows = data[part].astype(np.float64)
                        rows[0] = np.cumsum(rows[0])
                        rows[1] += rows[0]
                        out[part] = rows.T / (HUNDREDTHS, HUNDREDTHS, 1, HUNDREDTHS)
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass
        return out

    def save(self, track_id: int, blocks: Iterable[np.ndarray], mix: np.ndarray, info: dict,
             instruments: Sequence[str] = ()) -> None:
        """Write a song's parts as they come, `blocks` of (4, 2, samples) adding up to the stereo `mix`'s length, or of more
        rows, for the `instruments` named. They appear whole or not at all; until then the song keeps those it had."""
        import soundfile as sf

        path, samples = self.path(track_id), mix.shape[1]
        partial = path.with_name(f"{path.name}.part")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        names = (*PARTS, *instruments)
        files, energies = [], Energies(samples, len(names) + 1)
        try:
            files += [sf.SoundFile(partial / f"{p}.ogg", "w", SAMPLE_RATE, 2, format="OGG", subtype="VORBIS",
                                   compression_level=COMPRESSION) for p in names]
            # Encoding takes as long as separating on a card: each block is encoded while the next is separated.
            with ThreadPoolExecutor(len(names)) as pool:
                writing = iter(())
                for block in blocks:
                    if len(block) != len(names):
                        raise ValueError(f"{len(block)} sounds separated instead of {len(names)}")
                    list(writing)       # the block before, wholly written (or its error raised)
                    writing = pool.map(_write, files, block)
                    at = energies.at
                    energies.add(np.concatenate([block, mix[None, :, at:at + block.shape[2]]]))
                list(writing)
            for f in files:
                f.close()
            if energies.at != samples:
                raise ValueError(f"{energies.at} samples separated of {samples}")
            levels, n = energies.result(), len(PARTS)
            np.save(partial / "levels.npy", np.concatenate([levels[:n], levels[-1:]]))
            info = info | {"duration": samples / SAMPLE_RATE}
            if instruments:
                np.save(partial / "instruments.npy", levels[n:-1])
                info["instruments"] = list(instruments)
            (partial / "info.json").write_text(json.dumps(info, indent=2))
            shutil.rmtree(path, ignore_errors=True)
            os.replace(partial, path)
        finally:
            for f in files:
                f.close()
            shutil.rmtree(partial, ignore_errors=True)

    def _of(self, track_id: int) -> Iterator[Path]:
        """Where a song's parts are, of every version."""
        yield from (d / self.path(track_id).relative_to(self.root) for d in self._versions())

    def delete(self, track_id: int) -> None:
        for d in list(self._of(track_id)):
            shutil.rmtree(d, ignore_errors=True)

    def clean(self) -> None:
        """Drop what a run that was stopped half-way left."""
        for d in self.root.glob("[0-9]*/[0-9]*.part"):
            shutil.rmtree(d, ignore_errors=True)

    def _versions(self) -> Iterator[Path]:
        if self.folder.is_dir():
            yield from (d for d in self.folder.iterdir()
                        if _VERSION_FOLDER.fullmatch(d.name) and d.is_dir() and not d.is_symlink())

    def size(self, track_id: int) -> int:
        """Bytes on the disk."""
        return sum(f.stat().st_size for d in self._of(track_id) for f in d.glob("*") if f.is_file() and not f.is_symlink())


def _packed(notes: np.ndarray) -> np.ndarray:
    """(4, notes) whole numbers, which pack well: the time since the start of the one before, how long it lasts, its pitch, how sure."""
    start, end = np.round(notes[:, :2].T * HUNDREDTHS).astype(np.int32)
    return np.stack((np.diff(start, prepend=0), end - start, notes[:, 2].astype(np.int32),
                     np.round(notes[:, 3] * HUNDREDTHS).astype(np.int32)))


def _write(file, sound: np.ndarray) -> None:
    sound = np.clip(sound.T, -1.0, 1.0)
    for i in range(0, len(sound), _BLOCK):
        file.write(sound[i:i + _BLOCK])
