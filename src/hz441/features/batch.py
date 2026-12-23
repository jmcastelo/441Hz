"""Parallel feature extraction over the whole library."""

from __future__ import annotations

import os
from collections.abc import Callable
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

from ..audio import load_audio
from ..config import FeatureConfig
from ..library import Library, Track
from ..progress import Cancelled
from ..versions import installed
from .extract import extract_features
from .store import FeatureStore


@dataclass
class ExtractOutcome:
    track_id: int
    ok: bool
    error: str | None = None
    duration: float | None = None
    tempo: float | None = None
    segmentation: str | None = None
    n_segments: int | None = None


def _init_worker(nice: int = 0) -> None:
    # One BLAS/FFT thread per process: parallelism comes from running many processes.
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    if nice and hasattr(os, "nice"):
        os.nice(nice)


# librosa compiles parts of its code with numba (`cache=True`) the first time they run and keeps the
# machine code on disk. numba's cache is not safe for several processes writing it at once: workers
# starting together on a cold cache (first run after installing or upgrading librosa/numba) leave
# index and code files that disagree, and every later run that loads them segfaults (a null pointer
# in librosa's beat tracker), which the pool reports as BrokenProcessPool. So the first songs are
# analysed by a single process, which compiles and writes the cache alone; the workers then only
# read it.
#
# A song can also crash a worker by itself (a decoder or library bug, memory). A broken pool fails
# every song in flight, so those are rerun one at a time to find the culprit, which is recorded as
# failed, and a new pool carries on with the rest.

MAX_CRASHES = 3     # songs crashing the first process (after clearing the cache) before giving up
CRASHED = "the analysis process crashed on this file"

Task = Callable[[int, str, str, FeatureConfig], ExtractOutcome]


def _numba_cache_files() -> list[Path]:
    """numba's cached machine code for librosa (next to its sources, or under NUMBA_CACHE_DIR)."""
    import librosa
    import numba

    roots = [Path(librosa.__file__).parent]
    if numba.config.CACHE_DIR:
        roots.append(Path(numba.config.CACHE_DIR))
    return [f for root in roots for pattern in ("*.nbi", "*.nbc") for f in root.rglob(pattern)
            if "librosa" in f.as_posix()]


def _one_at_a_time(tracks: list[Track], data_dir: str, cfg: FeatureConfig, task: Task,
                   record: Callable[[ExtractOutcome], None], first: bool = False, nice: int = 0) -> int:
    """Analyse `tracks` in order in a single worker process, `record`ing each outcome; a song that
    crashes the process is recorded as failed. Returns how many songs were handled.

    `first`: the start of a run, where numba's cache is written. Stops after the first success (the
    cache is then complete); the first crash is taken for a corrupt cache, which is cleared and the
    song retried; MAX_CRASHES crashed songs before any success mean a broken installation.
    """
    i, cleared, crashes = 0, not first, 0
    pool = None
    try:
        while i < len(tracks):
            if pool is None:
                pool = ProcessPoolExecutor(max_workers=1, initializer=_init_worker, initargs=(nice,))
            t = tracks[i]
            try:
                out = pool.submit(task, t.id, t.path, data_dir, cfg).result()
            except BrokenProcessPool as err:
                pool.shutdown(wait=True)
                pool = None
                if not cleared:
                    cleared = True
                    for f in _numba_cache_files():
                        f.unlink(missing_ok=True)
                    continue                    # the same song again, on a fresh cache
                crashes += 1
                if first and crashes >= MAX_CRASHES:
                    raise RuntimeError(f"{crashes} songs crashed the analysis process, even after "
                                       "clearing numba's cache; check the librosa and numba installation") from err
                out = ExtractOutcome(t.id, False, error=CRASHED)
            i += 1
            record(out)
            if first and out.ok:
                break
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return i


def process_track(track_id: int, path: str, data_dir: str, cfg: FeatureConfig) -> ExtractOutcome:
    try:
        signal = load_audio(path, cfg.sample_rate)
        if len(signal) < cfg.n_fft * 4:
            raise ValueError("audio too short")
        feats = extract_features(signal, cfg)
        FeatureStore(data_dir, cfg).save(track_id, feats)
        return ExtractOutcome(track_id, True, duration=feats.duration, tempo=feats.tempo,
                              segmentation=feats.segmentation, n_segments=feats.n_segments)
    except Exception as exc:
        return ExtractOutcome(track_id, False, error=f"{type(exc).__name__}: {exc}")


def extract_library(
    library: Library,
    cfg: FeatureConfig,
    workers: int | None = None,
    limit: int | None = None,
    retry_errors: bool = False,
    tracks: list[Track] | None = None,
    progress: Callable[[int, int, Track, ExtractOutcome], None] | None = None,
    task: Task = process_track,
) -> tuple[int, int]:
    """Extract features for every track that lacks them. Returns (n_ok, n_errors).

    Safe to interrupt: finished tracks are recorded immediately, so a re-run resumes.
    `progress` may raise `Cancelled`: queued tracks are dropped, the few in flight finish
    (their results are discarded and they are redone next time), and Cancelled propagates.
    A song that crashes its worker process is recorded as failed and the run goes on.
    `task` analyses one song (tests substitute one that crashes).
    """
    todo = tracks if tracks is not None else library.pending(cfg.key, retry_errors=retry_errors)
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        return 0, 0
    data_dir = str(library.data_dir)
    by_id = {t.id: t for t in todo}
    n_ok = n_err = done = 0

    def record(out: ExtractOutcome) -> None:
        nonlocal n_ok, n_err, done
        if out.ok:
            n_ok += 1
            library.record_features(out.track_id, cfg.key, status="ok", duration=out.duration,
                                    tempo=out.tempo, segmentation=out.segmentation,
                                    n_segments=out.n_segments, versions=installed())
        else:
            n_err += 1
            library.record_features(out.track_id, cfg.key, status="error", error=out.error)
        done += 1
        if progress:
            progress(done, len(todo), by_id[out.track_id], out)

    run_songs(todo, data_dir, cfg, task, record, workers)
    return n_ok, n_err


def run_songs(todo: list[Track], data_dir: str, cfg: FeatureConfig, task: Task,
              record: Callable[[ExtractOutcome], None], workers: int | None = None, nice: int = 0) -> None:
    """`task` on every song, in parallel, `record`ing each outcome in this process; one that crashes its process is
    recorded as failed and the others go on. `nice`: how far the processes give way to other programs."""
    pending = deque(todo[_one_at_a_time(todo, data_dir, cfg, task, record, first=True, nice=nice):])
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    while pending:
        suspects = _run_pool(pending, min(workers, len(pending)), data_dir, cfg, task, record, nice)
        _one_at_a_time(suspects, data_dir, cfg, task, record, nice=nice)


def _run_pool(pending: deque[Track], workers: int, data_dir: str, cfg: FeatureConfig, task: Task,
              record: Callable[[ExtractOutcome], None], nice: int = 0) -> list[Track]:
    """Analyse songs from `pending` in parallel until it is empty or a worker crashes. Returns the songs
    that were in flight when the pool broke (one of them crashed it), to be rerun one at a time.

    Only workers + 1 songs are handed to the pool at a time, so the suspects of a crash are few.
    """
    running: dict[Future, Track] = {}
    suspects: list[Track] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(nice,)) as pool:
        try:
            broken = False
            while not broken and (pending or running):
                while pending and len(running) <= workers:
                    t = pending.popleft()
                    running[pool.submit(task, t.id, t.path, data_dir, cfg)] = t
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                if any(isinstance(f.exception(), BrokenProcessPool) for f in finished):
                    broken = True
                    finished, _ = wait(running)     # a broken pool fails all the others at once
                for f in finished:
                    t = running.pop(f)
                    if isinstance(f.exception(), BrokenProcessPool):
                        suspects.append(t)
                    else:
                        record(f.result())
        except (KeyboardInterrupt, Cancelled):
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return suspects


__all__ = ["extract_library", "process_track", "run_songs", "ExtractOutcome"]
