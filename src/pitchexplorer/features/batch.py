"""Parallel feature extraction over the whole library."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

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
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    data_dir = str(library.data_dir)
    by_id = {t.id: t for t in todo}
    n_ok = n_err = 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futures = [pool.submit(process_track, t.id, t.path, data_dir, cfg) for t in todo]
        try:
            for done, fut in enumerate(as_completed(futures), 1):
                out = fut.result()
                if out.ok:
                    n_ok += 1
                    library.record_features(out.track_id, cfg.key, status="ok", duration=out.duration,
                                            tempo=out.tempo, segmentation=out.segmentation,
                                            n_segments=out.n_segments)
                else:
                    n_err += 1
                    library.record_features(out.track_id, cfg.key, status="error", error=out.error)
                if progress:
                    progress(done, len(todo), by_id[out.track_id], out)
        except (KeyboardInterrupt, Cancelled):
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return n_ok, n_err


__all__ = ["extract_library", "process_track", "ExtractOutcome"]
