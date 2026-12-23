"""Song summaries: each song as one vector of statistics, for the song map (M13).

A summary is computed from the song's stored per-beat features, each beat weighted by its duration,
silent beats left out (the spaces' silence rule; a song that is all silence keeps every beat):

- the scalar measures (the eight of dynamics and texture, register, pitch spread and harmonic
  change): 10th percentile, median and 90th percentile, in the measure's units;
- spectral shape: mean mel spectrum with each beat's average level removed (as in the spaces);
- timbre: mean and spread of the MFCCs (c0, the loudness, left out as in the spaces);
- harmony: the mean chroma (normalised to sum 1); the same rotated so its strongest pitch class
  comes first (key-free); tonal clarity, the strength of the chroma average on the circle of
  fifths (as the Meters wheel); the song's mean position on the circle of fifths (the Tonnetz's
  first two dimensions, over the beats with notes), which orders songs by key around the circle;
- pitch: the share of the notes in each octave (C1–B1 … C7–B7);
- bass: how much of the notes are bass notes (below C3), and the share of the bass on each pitch
  class;
- the short-scale DFA exponents of ten frame series (`features.fluctuation`: loudness, brightness
  and the others, how each moves within a bar or two), from the feature file's metadata;
- the pulse jitter (`analysis.timing`: how far the beats fall from where their neighbours say they
  were due), from the beats' times and clear hits;
- the tune (`analysis.tune`: the line of a voice or a lead): its median pitch;
- tempo (BPM) and duration (s).

Every column is a `Stat` with a label and a formatter. Summaries for the whole catalog are kept in
one file next to the features (`ProfileStore`); a song is (re)computed when it is missing or its
feature file changed, which is cheap (about 2 ms a song), so no separate step is needed.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import librosa
import numpy as np

from ..config import FeatureConfig
from ..embedding.measures import MEASURES, SCALARS, loudness_db, measure_values
from ..embedding.model import DEFAULT_SILENCE_DB
from ..features.extract import TrackFeatures, modulation_rows
from ..features.fluctuation import SCALING_LABELS, SCALING_SERIES
from ..features.pitch import N_OCTAVES, bass_classes, has_notes, tonnetz
from ..features.store import FeatureStore
from ..progress import Progress, report
from .meters import FIFTHS, format_value
from .timing import jitter
from .tune import tune, tune_pitch

QUANTILES = (0.1, 0.5, 0.9)
Q_NAMES = ("p10", "median", "p90")
Q_LABELS = ("10th percentile", "median", "90th percentile")
PITCHES = ("C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")
INTERVALS = ("unison", "minor second", "major second", "minor third", "major third", "fourth", "tritone", "fifth",
             "minor sixth", "major sixth", "minor seventh", "major seventh")
VERSION = 7      # bump when the summary changes: stored summaries are then recomputed (4: modulation;
                 # 5: scaling exponents; 6: jitter; 7: tune)


def _fmt_num(v: float) -> str:
    return f"{v:.3g}" if np.isfinite(v) else "–"


def _fmt_share(v: float) -> str:
    return f"{100 * v:.1f} %" if np.isfinite(v) else "–"


def _fmt_bpm(v: float) -> str:
    return f"{v:.0f} BPM" if np.isfinite(v) and v > 0 else "–"


def _fmt_ms(v: float) -> str:
    return f"{v:.1f} ms" if np.isfinite(v) else "–"


def _fmt_depth(v: float) -> str:
    """A modulation power (log10) as the rms depth it amounts to."""
    return f"{100 * np.sqrt(10 ** v):.1f} %" if np.isfinite(v) else "–"


def _fmt_duration(v: float) -> str:
    return f"{int(v) // 60}:{int(v) % 60:02d}" if np.isfinite(v) else "–"


@dataclass(frozen=True)
class Stat:
    key: str                     # e.g. "brightness.median", "spectrum.12", "tempo"
    label: str                   # e.g. "Brightness, median"
    measure: str                 # perspective item it belongs to: a measure name, "key", "tempo", "duration"
    fmt: Callable[[float], str]  # value in its unit, e.g. "1250 Hz"


def stat_columns(cfg: FeatureConfig) -> list[Stat]:
    """The columns of a summary, in order."""
    stats: list[Stat] = []
    for s in SCALARS:
        name = MEASURES[s].label.split(" (")[0]
        for q, ql in zip(Q_NAMES, Q_LABELS):
            stats.append(Stat(f"{s}.{q}", f"{name}, {ql}", s, lambda v, s=s: format_value(s, v)))
    centres = librosa.mel_frequencies(n_mels=cfg.n_mels + 2, fmin=cfg.fmin, fmax=cfg.fmax)[1:-1]
    for i, f in enumerate(centres):
        stats.append(Stat(f"spectrum.{i}", f"Spectral shape at {f:.0f} Hz", "spectrum",
                          lambda v: f"{v:+.1f} dB" if np.isfinite(v) else "–"))
    for part, what in (("mean", "mean"), ("spread", "spread")):
        for c in range(1, cfg.n_mfcc):
            stats.append(Stat(f"timbre.{part}.{c}", f"Timbre, MFCC {c} {what}", "timbre", _fmt_num))
    for p in range(12):
        stats.append(Stat(f"key.{p}", f"Pitch class {PITCHES[p]}", "key", _fmt_share))
    stats.append(Stat("harmony.0", "Harmony, strongest pitch class", "harmony", _fmt_share))
    for p in range(1, 12):
        stats.append(Stat(f"harmony.{p}", f"Harmony, {INTERVALS[p]} above the strongest", "harmony", _fmt_share))
    stats.append(Stat("harmony.clarity", "Tonal clarity", "harmony", lambda v: f"{v:.2f}" if np.isfinite(v) else "–"))
    stats.append(Stat("fifths.x", "Circle of fifths, towards C (against F♯)", "fifths", _fmt_num))
    stats.append(Stat("fifths.y", "Circle of fifths, towards A (against E♭)", "fifths", _fmt_num))
    for o in range(N_OCTAVES):
        stats.append(Stat(f"pitch.octave.{o}", f"Pitch, notes in C{o + 1}–B{o + 1}", "pitch", _fmt_share))
    stats.append(Stat("bass.amount", "Bass, share of the notes", "bass", _fmt_share))
    for p in range(12):
        stats.append(Stat(f"bass.{p}", f"Bass on {PITCHES[p]}", "bass", _fmt_share))
    for i, row in enumerate(modulation_rows()):
        stats.append(Stat(f"modulation.{i}", f"Modulation, {row}", "modulation", _fmt_depth))
    for s in SCALING_SERIES:
        stats.append(Stat(f"scaling.{s}", f"Scaling exponent of {SCALING_LABELS[s]} (0.37–2 s)", "scaling",
                          lambda v: f"{v:.2f}" if np.isfinite(v) else "–"))
    stats.append(Stat("jitter", "Pulse jitter", "jitter", _fmt_ms))
    stats.append(Stat("tune.pitch", "Tune, median pitch", "tune", lambda v: format_value("register", v)))
    stats.append(Stat("tempo", "Tempo", "tempo", _fmt_bpm))
    stats.append(Stat("duration", "Duration", "duration", _fmt_duration))
    return stats


SUMMARY_GROUPS = tuple(sorted({MEASURES[m].source for m in MEASURES} | {"rms", "pitch"}))


def weighted_quantiles(v: np.ndarray, w: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    """Quantiles of `v` with weights `w` (piecewise linear between weighted midpoints)."""
    ok = np.isfinite(v)
    v, w = v[ok], w[ok]
    if not len(v):
        return np.full(len(qs), np.nan)
    order = np.argsort(v)
    v, w = v[order], w[order]
    total = w.sum()
    if total <= 0:
        w, total = np.ones_like(w), float(len(w))
    c = (np.cumsum(w) - 0.5 * w) / total
    return np.interp(qs, c, v)


def tonal_clarity(chroma: np.ndarray) -> float:
    """Length (0..1) of the chroma's mean direction on the circle of fifths."""
    w = np.asarray(chroma, dtype=float)[FIFTHS]
    z = (w * np.exp(2j * np.pi * np.arange(12) / 12)).sum() / max(w.sum(), 1e-12)
    return float(abs(z))


def summarise(feats: TrackFeatures, silence_db: float = DEFAULT_SILENCE_DB) -> np.ndarray:
    """One song's summary, in `stat_columns` order (float32)."""
    keep = loudness_db(feats) >= silence_db
    if not keep.any():
        keep = np.ones(feats.n_segments, bool)
    w_all = np.maximum(feats.durations.astype(np.float64), 1e-6)
    w = w_all[keep]
    W = w.sum()

    def mean(a: np.ndarray) -> np.ndarray:
        return (a[keep].astype(np.float64) * w[:, None]).sum(0) / W

    parts = [weighted_quantiles(measure_values(feats, s)[keep, 0].astype(np.float64), w, QUANTILES)
             for s in SCALARS]
    parts.append(mean(measure_values(feats, "spectrum")))
    t = measure_values(feats, "timbre")
    m = mean(t)
    parts += [m, np.sqrt(np.maximum(mean(t.astype(np.float64) ** 2) - m ** 2, 0.0))]
    c = mean(feats["chroma"])
    c = c / max(c.sum(), 1e-12)
    parts += [c, np.roll(c, -int(np.argmax(c))), [tonal_clarity(c)]]
    notes = feats["notes"]
    rows = keep & has_notes(notes)
    if rows.any():
        nw = w_all[rows]
        parts.append((tonnetz(notes)[rows, :2].astype(np.float64) * nw[:, None]).sum(0) / nw.sum())
    else:
        parts.append([np.nan, np.nan])
    if rows.any():
        nw = w_all[rows]
        share = notes[rows].astype(np.float64)
        share = share / share.sum(axis=1, keepdims=True)
        octaves = (share.reshape(len(share), N_OCTAVES, 12).sum(axis=2) * nw[:, None]).sum(0) / nw.sum()
        bass = (bass_classes(notes[rows]).astype(np.float64) * nw[:, None]).sum(0) / nw.sum()
        amount = bass.sum()
        parts += [octaves, [amount], bass / amount if amount > 0 else np.full(12, np.nan)]
    else:
        parts += [np.full(N_OCTAVES, np.nan), [np.nan], np.full(12, np.nan)]
    parts.append(mean(measure_values(feats, "modulation")))
    parts.append([feats.scaling.get(s, np.nan) for s in SCALING_SERIES])
    parts.append([jitter(feats.times, feats.hits, feats.ends)])
    parts.append([tune_pitch(tune(notes, feats["pitch"]), keep)])
    parts.append([feats.tempo if feats.tempo > 0 else np.nan, feats.duration])
    return np.concatenate([np.asarray(p, dtype=np.float64) for p in parts]).astype(np.float32)


class Profiles:
    """Summaries of a set of songs: `values[i]` is the summary of `track_ids[i]`."""

    def __init__(self, track_ids: np.ndarray, values: np.ndarray, stats: list[Stat]):
        self.track_ids = np.asarray(track_ids, dtype=np.int64)
        self.values = np.asarray(values, dtype=np.float32).reshape(len(self.track_ids), len(stats))
        self.stats = stats
        self._row = {int(t): i for i, t in enumerate(self.track_ids)}
        self._col = {s.key: j for j, s in enumerate(stats)}

    def __len__(self) -> int:
        return len(self.track_ids)

    def __contains__(self, track_id: int) -> bool:
        return int(track_id) in self._row

    def stat(self, key: str) -> Stat:
        return self.stats[self._col[key]]

    def column(self, key: str) -> np.ndarray:
        return self.values[:, self._col[key]]

    def columns_of(self, measure: str) -> np.ndarray:
        """Column indices belonging to a perspective item (a measure name, "key", "tempo"…)."""
        return np.array([j for j, s in enumerate(self.stats) if s.measure == measure], dtype=int)

    def row(self, track_id: int) -> np.ndarray:
        return self.values[self._row[int(track_id)]]

    def subset(self, track_ids: Sequence[int]) -> Profiles:
        ids = [int(t) for t in track_ids if int(t) in self._row]
        return Profiles(np.array(ids, dtype=np.int64), self.values[[self._row[t] for t in ids]], self.stats)


class ProfileStore:
    """Summaries of the whole catalog in one file (`features/<config>/profiles.npz`), each song
    stamped with its feature file's modification time, so changed songs are recomputed."""

    def __init__(self, store: FeatureStore, silence_db: float = DEFAULT_SILENCE_DB):
        self.store = store
        self.silence_db = silence_db
        self.stats = stat_columns(store.cfg)
        self.path = store.root / "profiles.npz"
        self._ids = np.zeros(0, np.int64)
        self._stamps = np.zeros(0, np.float64)
        self._values = np.zeros((0, len(self.stats)), np.float32)
        self._lock = threading.Lock()      # the GUI computes summaries in a job thread
        self._read()

    def _signature(self) -> str:
        return json.dumps({"version": VERSION, "silence_db": self.silence_db,
                           "columns": [s.key for s in self.stats]})

    def _file_stamp(self) -> float:
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return -1

    def _read(self) -> None:
        self._read_stamp = self._file_stamp()
        if not self.path.exists():
            return
        try:
            with np.load(self.path) as d:
                if str(d["signature"]) != self._signature():
                    return              # another summary layout: recompute everything
                self._ids, self._stamps, self._values = d["track_ids"], d["stamps"], d["values"]
        except Exception:               # unreadable file: recompute
            return

    def _write(self) -> None:
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, signature=np.array(self._signature()), track_ids=self._ids, stamps=self._stamps,
                 values=self._values)
        tmp.replace(self.path)
        self._read_stamp = self._file_stamp()

    def _stamp(self, track_id: int) -> float:
        try:
            return self.store.path(track_id).stat().st_mtime
        except OSError:
            return float("nan")

    def _reload_if_changed(self) -> None:
        """Another `ProfileStore` (a background job's) may have written the file since."""
        if self._file_stamp() != self._read_stamp:
            self._read()

    def stale(self, track_ids: Sequence[int]) -> list[int]:
        """Songs whose summary is missing or older than their features."""
        self._reload_if_changed()
        have = {int(t): s for t, s in zip(self._ids, self._stamps)}
        return [int(t) for t in track_ids if have.get(int(t)) != self._stamp(int(t))]

    def get(self, track_ids: Sequence[int], progress: Progress | None = None) -> Profiles:
        """Summaries of `track_ids` (songs without features are left out), computing what is stale.
        `progress` may raise `Cancelled`: summaries computed so far are kept."""
        with self._lock:
            return self._get(track_ids, progress)

    def _get(self, track_ids: Sequence[int], progress: Progress | None) -> Profiles:
        self._reload_if_changed()
        todo = [t for t in self.stale(track_ids) if self.store.exists(t)]
        if todo:
            new_ids, new_stamps, new_values = [], [], []
            try:
                for i, tid in enumerate(todo):
                    stamp = self._stamp(tid)
                    new_values.append(summarise(self.store.load(tid, SUMMARY_GROUPS), self.silence_db))
                    new_ids.append(tid)
                    new_stamps.append(stamp)
                    report(progress, "Summarising songs", i + 1, len(todo))
            finally:
                if new_ids:
                    self._merge(new_ids, new_stamps, new_values)
        rows = {int(t): i for i, t in enumerate(self._ids)}
        ids = [int(t) for t in track_ids if int(t) in rows]
        return Profiles(np.array(ids, np.int64), self._values[[rows[t] for t in ids]].reshape(-1, len(self.stats)),
                        self.stats)

    def _merge(self, ids: list[int], stamps: list[float], values: list[np.ndarray]) -> None:
        drop = np.isin(self._ids, ids)
        self._ids = np.concatenate([self._ids[~drop], np.array(ids, np.int64)])
        self._stamps = np.concatenate([self._stamps[~drop], np.array(stamps, np.float64)])
        self._values = np.vstack([self._values[~drop], np.array(values, np.float32)])
        self._write()

    def forget(self, track_ids: Sequence[int]) -> None:
        """Drop summaries of songs removed from the catalog."""
        with self._lock:
            drop = np.isin(self._ids, [int(t) for t in track_ids])
            if drop.any():
                self._ids, self._stamps, self._values = self._ids[~drop], self._stamps[~drop], self._values[~drop]
                self._write()


__all__ = ["Profiles", "ProfileStore", "Stat", "stat_columns", "summarise", "tonal_clarity", "weighted_quantiles"]
