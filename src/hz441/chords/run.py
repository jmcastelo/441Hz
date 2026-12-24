"""The chords of many songs: BTC in this Python's processes, as the analysis; Tsumugi in processes that have PyTorch, as the
separation. (This module belongs to the program, not to that Python.)"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from functools import lru_cache, partial
from pathlib import Path

from ..audio import load_audio
from ..config import FeatureConfig
from ..features.batch import ExtractOutcome, Task, run_songs
from ..features.store import FeatureStore
from ..library import Track
from ..parts import engines
from ..parts.models import checked
from ..parts.run import CARD_WORKERS, WORKER, Outcome, Runner, free_memory, in_processes
from ..progress import Progress, report
from . import btc
from .models import BTC
from .store import ChordStore

BTC_STAGE, TSUMUGI_STAGE = "Hearing chords (BTC)", "Hearing chords (Tsumugi)"
MEMORY_PER_SONG = 2.5       # GB each process of Tsumugi's needs on the processor (1.9 measured, and room)
THREADS = 4                 # of each of them: several songs side by side go faster than one with all the threads


@lru_cache(1)
def _network(folder: str) -> btc.Btc:
    return btc.Btc(checked(BTC, folder))        # once in each process


def hear_one(track_id: int, path: str, data_dir: str, cfg: FeatureConfig, models: str) -> ExtractOutcome:
    """BTC on one song, in the tuning its analysis found (a `batch.Task`, once `models` is given)."""
    try:
        network = _network(models)
        song = FeatureStore(data_dir, cfg).load(track_id, groups=()).frame_song
        signal = load_audio(path, btc.SAMPLE_RATE)
        heard = network.chances(btc.spectrum(signal, float(song.get("tuning") or 0.0)))
        ChordStore(data_dir).save(track_id, "btc", heard, btc.FIRST, btc.RATE)
        return ExtractOutcome(track_id, True)
    except Exception as exc:
        return ExtractOutcome(track_id, False, error=f"{type(exc).__name__}: {exc}")


def hear_btc(tracks: Sequence[Track], data_dir: str | Path, cfg: FeatureConfig, model_dir: str | Path,
             progress: Progress | None = None, workers: int | None = None, task: Task | None = None) -> Outcome:
    """BTC on these songs, analysed already, its file being there. `progress` may raise to stop: what is finished is kept."""
    outcome = Outcome()

    def record(out: ExtractOutcome) -> None:
        if out.ok:
            outcome.done.append(out.track_id)
        else:
            outcome.failed.append((out.track_id, out.error or "unknown error"))
        report(progress, BTC_STAGE, len(outcome.done) + len(outcome.failed), len(tracks))

    if tracks:
        ChordStore(data_dir).clean()
        report(progress, BTC_STAGE, 0, len(tracks))
        run_songs(list(tracks), str(data_dir), cfg, task or partial(hear_one, models=str(model_dir)), record, workers, nice=10)
    return outcome


def share_out(kind: str, songs: int, cores: int | None = None, memory: float | None = None) -> tuple[int, int]:
    """(processes, threads of each) for Tsumugi. On the processor, about 60 % of its threads are put to work, as for the
    separation."""
    if kind == engines.CARD:
        return min(CARD_WORKERS, max(songs, 1)), 1
    busy = max(1, round(0.6 * (cores or os.cpu_count() or 2)))
    memory = free_memory() if memory is None else memory
    workers = max(1, min(busy // THREADS, songs, int(memory / MEMORY_PER_SONG)))
    return workers, busy // workers


def hear_tsumugi(songs: Sequence[tuple[int, str]], data_dir: str | Path, runner: Runner, model_dir: str | Path,
                 progress: Progress | None = None, workers: int | None = None, worker: Path = WORKER,
                 on_done: Callable[[int], None] | None = None) -> Outcome:
    """Tsumugi on `songs`, (track id, path), its file being there already. As `parts.run.in_processes`."""
    if not songs:
        return Outcome()
    store = ChordStore(data_dir)
    store.root.mkdir(parents=True, exist_ok=True)
    store.clean()
    count, threads = share_out(runner.kind, len(songs))
    command = [str(worker), "chords", runner.kind, str(model_dir), str(data_dir), str(threads)]
    try:
        return in_processes(songs, runner, command, workers or count, store.root, "the network", TSUMUGI_STAGE, progress, on_done)
    finally:
        store.clean()
