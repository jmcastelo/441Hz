"""Parallel feature extraction over the whole library."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

from ..audio import load_audio
from ..config import FeatureConfig
from ..library import Library, Track
from ..progress import Cancelled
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


def _init_worker() -> None:
    # One BLAS/FFT thread per process: parallelism comes from running many processes.
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


# librosa compiles parts of its code with numba (`cache=True`) the first time they run and keeps the
# machine code on disk. numba's cache is not safe for several processes writing it at once: workers
# starting together on a cold cache (first run after installing or upgrading librosa/numba) leave
# index and code files that disagree, and every later run that loads them segfaults (a null pointer
# in librosa's beat tracker), which the pool reports as BrokenProcessPool. So the first songs are
# analysed by a single process, which compiles and writes the cache alone; the workers then only
# read it.

MAX_CRASHES = 3     # songs crashing the single process (after clearing the cache) before giving up


def _numba_cache_files() -> list[Path]:
    """numba's cached machine code for librosa (next to its sources, or under NUMBA_CACHE_DIR)."""
    import librosa
    import numba

    roots = [Path(librosa.__file__).parent]
    if numba.config.CACHE_DIR:
        roots.append(Path(numba.config.CACHE_DIR))
    return [f for root in roots for pattern in ("*.nbi", "*.nbc") for f in root.rglob(pattern)
            if "librosa" in f.as_posix()]


def _first_in_one_process(todo: list[Track], data_dir: str, cfg: FeatureConfig,
                          record: Callable[[ExtractOutcome], None]) -> int:
    """Analyse songs of `todo` in order in a single worker until one succeeds (which compiles and caches
    everything extraction uses); `record` each outcome. Returns how many songs were handled.

    A crash means a corrupt numba cache the first time (it is cleared and the song retried), and a
    song that crashes the analysis afterwards (it is recorded as failed).
    """
    i, cleared, crashes = 0, False, 0
    pool = None
    try:
        while i < len(todo):
            if pool is None:
                pool = ProcessPoolExecutor(max_workers=1, initializer=_init_worker)
            t = todo[i]
            try:
                out = pool.submit(process_track, t.id, t.path, data_dir, cfg).result()
            except BrokenProcessPool:
                pool.shutdown(wait=True)
                pool = None
                if not cleared:
                    cleared = True
                    for f in _numba_cache_files():
                        f.unlink(missing_ok=True)
                    continue                    # the same song again, on a fresh cache
                crashes += 1
                if crashes >= MAX_CRASHES:
                    raise RuntimeError(f"{crashes} songs crashed the analysis process, even after "
                                       "clearing numba's cache; check the librosa and numba installation")
                out = ExtractOutcome(t.id, False, error="the analysis process crashed on this file")
            i += 1
            record(out)
            if out.ok:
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
) -> tuple[int, int]:
    """Extract features for every track that lacks them. Returns (n_ok, n_errors).

    Safe to interrupt: finished tracks are recorded immediately, so a re-run resumes.
    `progress` may raise `Cancelled`: queued tracks are dropped, the few in flight finish
    (their results are discarded and they are redone next time), and Cancelled propagates.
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
                                    n_segments=out.n_segments)
        else:
            n_err += 1
            library.record_features(out.track_id, cfg.key, status="error", error=out.error)
        done += 1
        if progress:
            progress(done, len(todo), by_id[out.track_id], out)

    rest = todo[_first_in_one_process(todo, data_dir, cfg, record):]
    if not rest:
        return n_ok, n_err
    workers = min(workers or max(1, (os.cpu_count() or 2) - 1), len(rest))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futures = [pool.submit(process_track, t.id, t.path, data_dir, cfg) for t in rest]
        try:
            for fut in as_completed(futures):
                record(fut.result())
        except (KeyboardInterrupt, Cancelled):
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return n_ok, n_err


__all__ = ["extract_library", "process_track", "ExtractOutcome"]
