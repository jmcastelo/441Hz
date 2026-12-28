"""The notes of many songs' parts, by Dettato in processes that have PyTorch, as the separation. (This module belongs to the program, not
to that Python.)"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ..parts.run import CARD_WORKERS, WORKER, Outcome, Runner, in_processes
from ..parts.store import PartsStore
from ..progress import Progress

STAGE = "Hearing the notes of the parts"


def hear_notes(songs: Sequence[tuple[int, str]], data_dir: str | Path, runner: Runner, model_dir: str | Path,
               tunings: Mapping[int, float] | None = None, progress: Progress | None = None, workers: int | None = None,
               worker: Path = WORKER, on_done: Callable[[int], None] | None = None) -> Outcome:
    """Dettato on the parts of `songs`, (track id, path), its file being there already. `tunings`: how many cents off A 440 they are, of those
    of which it is known. As `parts.run.in_processes`."""
    if not songs:
        return Outcome()
    root = PartsStore(data_dir).root
    command = [str(worker), "notes", runner.kind, str(model_dir), str(data_dir), "1"]
    return in_processes(songs, runner, command, workers or min(CARD_WORKERS, len(songs)), root, "the network", STAGE, progress, on_done,
                        {song: {"tuning": cents} for song, cents in (tunings or {}).items()})
