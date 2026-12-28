"""What the networks heard, on the disk: a file a song and network, apart from the features and with a version of its own.

    chords/v1/0000/123-btc.npz, 123-tsumugi.npz      the logarithms of the chances of the 121 chords, against time
    chords/v1/0000/123-lowest.npz                    the same of the 12 notes, and none, that may lie under the chord: Tsumugi's

They are kept in steps of `STEP`, which leaves 99.8 % of the beats with the same chord, and each moment as what changed
since the one before, which packs better. They follow the clock, not the beats: another analysis of the beats does not
touch them.
"""

from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path

import numpy as np

from . import CLASSES, NOTES

VERSION = 1                 # of what is stored: another one hears the songs again
NETWORKS = ("btc", "tsumugi")
LOWEST = "lowest"           # what Tsumugi says besides; songs that it heard before 2026-12-28 lack it
ANSWERS = {"btc": CLASSES, "tsumugi": CLASSES, LOWEST: NOTES}       # what is kept of a song, and how many chances each holds
STEP, LEAST = 1 / 8, -15.0
BYTES_PER_SECOND = {"btc": 550, "tsumugi": 840}     # what a second of music takes on the disk, about (90 of Tsumugi's, the lowest notes)
_VERSION_FOLDER = re.compile(r"v\d+")


def halved(logp: np.ndarray) -> np.ndarray:
    """Half as many answers, each the mean of two (the last one alone if there is no other)."""
    pairs = len(logp) // 2
    return np.concatenate([logp[:2 * pairs].reshape(pairs, 2, -1).mean(axis=1), logp[2 * pairs:]])


class ChordStore:
    def __init__(self, data_dir: str | Path):
        self.folder = Path(data_dir).expanduser() / "chords"
        self.root = self.folder / f"v{VERSION}"

    def path(self, track_id: int, network: str) -> Path:
        return self.root / f"{track_id // 1000:04d}" / f"{int(track_id)}-{network}.npz"

    def ids(self, network: str) -> set[int]:
        """The songs that a network has heard (or of which its `LOWEST` notes are kept)."""
        end = f"-{network}.npz"
        names = (f.name.removesuffix(end) for f in self.root.glob(f"[0-9]*/*{end}"))
        return {int(n) for n in names if n.isdigit()}

    def complete(self, network: str) -> set[int]:
        """The songs of which all that a network says is kept."""
        return self.ids(network) if network != "tsumugi" else self.ids(network) & self.ids(LOWEST)

    def written(self, track_id: int, network: str) -> int | None:
        """When a network's answers were written (ns), if they were."""
        try:
            return self.path(track_id, network).stat().st_mtime_ns
        except OSError:
            return None

    def save(self, track_id: int, network: str, logp: np.ndarray, first: float, rate: float) -> None:
        """Keep what a network heard: (answers, chords) logarithms of chances, the k-th about the time from `first` + k / `rate`
        (s) to the next. `network` may be `LOWEST` too: (answers, notes)."""
        path = self.path(track_id, network)
        path.parent.mkdir(parents=True, exist_ok=True)
        steps = np.clip(np.round(logp / -STEP), 0, -LEAST / STEP).astype(np.uint8).T
        changes = np.diff(steps, axis=1, prepend=np.uint8(0))           # (wraps round, and so does undoing it)
        partial = path.with_name(f"{path.stem}.{os.getpid()}.part.npz")
        try:
            np.savez_compressed(partial, changes=changes, first=first, rate=rate)
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)

    def load(self, track_id: int, network: str) -> tuple[np.ndarray, float, float] | None:
        """(the answers, `first`, `rate`) as `save` was given them; None if there are none, or they cannot be read."""
        try:
            with np.load(self.path(track_id, network)) as data:
                changes, first, rate = data["changes"], float(data["first"]), float(data["rate"])
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None
        if changes.ndim != 2 or len(changes) != ANSWERS[network] or not changes.shape[1]:
            return None
        return np.cumsum(changes, axis=1, dtype=np.uint8).T * np.float32(-STEP), first, rate

    def _of(self, track_id: int) -> list[Path]:
        """What was heard of a song, by every network, of every version."""
        return [d / self.path(track_id, network).relative_to(self.root) for d in self._versions() for network in ANSWERS]

    def delete(self, track_id: int) -> None:
        for f in self._of(track_id):
            f.unlink(missing_ok=True)

    def _versions(self) -> list[Path]:
        if not self.folder.is_dir():
            return []
        return [d for d in self.folder.iterdir() if _VERSION_FOLDER.fullmatch(d.name) and d.is_dir() and not d.is_symlink()]

    def size(self, track_id: int) -> int:
        """Bytes on the disk."""
        return sum(f.stat().st_size for f in self._of(track_id) if f.is_file())

    def clean(self) -> None:
        """Drop what a run that was stopped half-way left."""
        for f in self.root.glob("[0-9]*/*.part.npz"):
            f.unlink(missing_ok=True)
