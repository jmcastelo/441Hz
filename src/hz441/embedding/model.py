"""Shared low-dimensional spaces for every segment of every song.

A space is defined by a set of measures (see `measures.py`). Fitting is out-of-core so it scales
to large libraries: a sample of non-silent segments from each track is streamed through a
StandardScaler and an IncrementalPCA. All segments are then projected and stored as one
`Embedding`, together with which segments are silent, what each component is made of, sound
states (`states.py`), every song's labelled parts and form measures (`analysis.structure`,
`analysis.form`) and optionally 3D layouts for display (`layouts.py`). Songs that come later can be
placed in a space as it is (`placing.py`).
"""

from __future__ import annotations

import dataclasses
import json
import pickle
import warnings
from collections.abc import Container, Iterator, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler

from ..features import pitch
from ..features.store import FeatureStore
from ..progress import Progress, report
from .measures import (MEASURES, PERCUSSIVE_GROUPS, SCALARS, check, column_measures, loudness_db, measure_values,
                       percussive_block, required_groups, space_matrix, space_weights)

MODEL_SUFFIX = ".model"     # a space's model: a NumPy archive (not .npz: those are the spaces)
DEFAULT_SILENCE_DB = -50.0  # segments quieter than this are silence (music sits around -20 dB)
CONSTANT = 1e-6             # a column that varies less than this beside the one of its measure that varies most is constant
FARTHEST = 100.0            # standard deviations from the mean, at most (in a library of 680 songs, none lies farther than 56)


@dataclass
class EmbeddingModel:
    """What places material in a space: standardise its input columns, weight them, rotate them onto the
    components. Plain arrays (no scikit-learn objects), so a saved model opens with any version of it."""

    measures: tuple[str, ...]
    columns: np.ndarray     # (d,) measure index (into `measures`) of every input column
    mean: np.ndarray        # (d,) the columns' mean and standard deviation (1 where constant)
    scale: np.ndarray
    weights: np.ndarray     # (d,) the block weights
    center: np.ndarray      # (d,) mean of the weighted columns
    components: np.ndarray  # (k, d) the principal axes
    explained_variance_ratio: np.ndarray    # (k,)

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = np.clip((np.asarray(x, np.float64) - self.mean) / self.scale, -FARTHEST, FARTHEST) * self.weights
        return ((z - self.center) @ self.components.T).astype(np.float32)

    def standardised(self, coords: np.ndarray) -> np.ndarray:
        """Coordinates mapped back to standardised input columns (what the kept components hold of them)."""
        return (coords @ self.components + self.center) / self.weights

    def composition(self) -> np.ndarray:
        """(k, n_measures): share of each component's squared loadings per measure (rows sum to 1)."""
        sq = self.components ** 2
        out = np.zeros((sq.shape[0], len(self.measures)))
        for i in range(len(self.measures)):
            out[:, i] = sq[:, self.columns == i].sum(axis=1)
        return (out / out.sum(axis=1, keepdims=True)).astype(np.float32)


@dataclass
class Embedding:
    """Coordinates of all segments of all embedded tracks in one space, concatenated.

    Segments of track `track_ids[i]` are rows `offsets[i]:offsets[i+1]`.
    """

    name: str
    measures: tuple[str, ...]
    coords: np.ndarray            # (N, k) float32
    track_ids: np.ndarray         # (T,) int64
    offsets: np.ndarray           # (T + 1,) int64
    times: np.ndarray             # (N,) segment start times (s)
    durations: np.ndarray         # (N,) segment durations (s)
    explained_variance_ratio: np.ndarray
    silent: np.ndarray            # (N,) bool: excluded from fitting, states and passage search
    composition: np.ndarray       # (k, len(measures)) share of each component per measure
    scalar_corr: np.ndarray       # (k, len(SCALARS)) correlation of each component with each scalar
    settings: dict = field(default_factory=dict)
    states: np.ndarray | None = None            # (N,) int32 state per segment, -1 for silent
    state_centers: np.ndarray | None = None     # (n_states, k)
    state_confidence: np.ndarray | None = None  # (N,) GMM/HMM probability of the assigned state
    state_transitions: np.ndarray | None = None  # (n_states, n_states) learnt by the HMM
    state_weights: np.ndarray | None = None      # (n_states,) and (n_states, k, k): the rest of the mixture
    state_covariances: np.ndarray | None = None  # (GMM/HMM), for beats that come later (`states.assign_states`)
    layouts: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (N, 3) 3D layout (embedding.layouts)
    scalars: np.ndarray | None = None           # (N, len(SCALARS)) scalar measure values per segment
    tonnetz: np.ndarray | None = None           # (N, 6) pitch classes on the circles of fifths and thirds
    pitch_classes: np.ndarray | None = None     # (N, 12) float16 shares of each pitch class (C first; 0: no notes)
    percussive: np.ndarray | None = None        # (N, 23) the percussive measures (`measures.percussive_block`)
    pulse: np.ndarray | None = None             # (N,) bool: a beat on clear onsets; False for the lead-in and
                                                # the beats of a fade or held ending (`TrackFeatures.ends`)
    parts: np.ndarray | None = None             # (N,) int8 each beat's part letter in its song's form (A = 0;
                                                # `analysis.structure.label_songs`)
    phrases: np.ndarray | None = None           # (N,) int16 the number of each beat's phrase in its song (from 0)
    form: np.ndarray | None = None              # (T, 3) each song's form measures (`analysis.form`)
    placed: np.ndarray | None = None            # (T,) bool: songs that the space was not fitted on, but that were placed
                                                # in it since (`placing.py`); None if there are none
    _index: dict[int, int] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.measures = tuple(self.measures)
        self._index = {int(t): i for i, t in enumerate(self.track_ids)}

    @property
    def n_segments(self) -> int:
        return len(self.coords)

    @property
    def n_states(self) -> int:
        return 0 if self.state_centers is None else len(self.state_centers)

    def __contains__(self, track_id: int) -> bool:
        return int(track_id) in self._index

    def rows(self, track_id: int) -> slice:
        i = self._index[int(track_id)]
        return slice(int(self.offsets[i]), int(self.offsets[i + 1]))

    def is_placed(self, track_id: int) -> bool:
        return self.placed is not None and bool(self.placed[self._index[int(track_id)]])

    def track(self, track_id: int) -> np.ndarray:
        return self.coords[self.rows(track_id)]

    def track_times(self, track_id: int) -> np.ndarray:
        return self.times[self.rows(track_id)]

    def track_states(self, track_id: int) -> np.ndarray:
        if self.states is None:
            raise ValueError("embedding has no states; run fit_states()")
        return self.states[self.rows(track_id)]

    def segment_owner(self, rows: np.ndarray) -> np.ndarray:
        """Track id owning each global row index."""
        return self.track_ids[np.searchsorted(self.offsets, rows, side="right") - 1]

    def segment_at(self, track_id: int, time: float) -> int:
        """Global row index of the segment playing at `time` seconds."""
        sl = self.rows(track_id)
        local = np.searchsorted(self.times[sl], time, side="right") - 1
        return sl.start + int(np.clip(local, 0, sl.stop - sl.start - 1))

    def component_label(self, k: int) -> str:
        """Short description of component k, e.g. 'loudness' or 'harmony + timbre' (a context space:
        its strongest states, e.g. 'states 12, 40')."""
        context = self.settings.get("context")
        if isinstance(context, dict) and k < len(context.get("components", [])):
            return context["components"][k]
        corr = self.scalar_corr[k]
        j = int(np.argmax(np.abs(corr)))
        if abs(corr[j]) >= 0.6:
            return MEASURES[SCALARS[j]].label.split(" (")[0].lower()
        shares = self.composition[k]
        order = np.argsort(-shares)
        top = [self.measures[i] for i in order[:2] if shares[i] >= 0.25]
        return " + ".join(top) if top else "mixed"

    # --- persistence ------------------------------------------------------------------

    _OPTIONAL = ("states", "state_centers", "state_confidence", "state_transitions", "state_weights", "state_covariances",
                 "scalars", "tonnetz", "pitch_classes", "percussive", "pulse", "parts", "phrases", "form", "placed")
    _OF_ROWS = ("coords", "times", "durations", "silent", "states", "state_confidence", "scalars", "tonnetz", "pitch_classes",
                "percussive", "pulse", "parts", "phrases")             # one value (or row of them) a segment; the layouts too
    _OF_SONGS = ("form", "placed")

    def on_pulse(self, sl: slice) -> np.ndarray:
        """Which of a song's segments (its rows) are beats on clear onsets, whose length and place in the
        bar can be trusted (without `pulse`: all but the first and the last)."""
        if self.pulse is not None:
            return np.asarray(self.pulse[sl], bool)
        n = sl.stop - sl.start
        return (np.arange(n) > 0) & (np.arange(n) < n - 1)

    def scalar(self, name: str) -> np.ndarray:
        """Values (N,) of one scalar measure (loudness, brightness, ...) for every segment."""
        if self.scalars is None:
            raise ValueError("embedding has no scalar values (fitted before they were stored)")
        return self.scalars[:, SCALARS.index(name)]

    def aligned_with(self, other: Embedding) -> bool:
        """Same tracks with the same segments in the same order, so rows correspond one to one."""
        return (self.n_segments == other.n_segments and np.array_equal(self.track_ids, other.track_ids)
                and np.array_equal(self.offsets, other.offsets))

    def only(self, track_ids: Container[int]) -> Embedding:
        """The same space with only those of these songs that are in it (itself, if they all are). The places, the states and the
        layouts stay as they were fitted."""
        kept = np.array([int(t) in track_ids for t in self.track_ids], bool)
        if kept.all():
            return self
        lengths = np.diff(self.offsets)
        rows = np.repeat(kept, lengths)
        of_rows = {k: getattr(self, k)[rows] for k in self._OF_ROWS if getattr(self, k) is not None}
        of_songs = {k: getattr(self, k)[kept] for k in self._OF_SONGS if getattr(self, k) is not None}
        return dataclasses.replace(self, track_ids=self.track_ids[kept], offsets=np.concatenate([[0], np.cumsum(lengths[kept])]),
                                   layouts={name: y[rows] for name, y in self.layouts.items()}, **of_rows, **of_songs)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {k: getattr(self, k) for k in self._OPTIONAL if getattr(self, k) is not None}
        extra.update({f"layout_{name}": y for name, y in self.layouts.items()})
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, name=np.array(self.name), measures=np.array(json.dumps(self.measures)),
                 settings=np.array(json.dumps(self.settings)), coords=self.coords,
                 track_ids=self.track_ids, offsets=self.offsets, times=self.times,
                 durations=self.durations, explained_variance_ratio=self.explained_variance_ratio,
                 silent=self.silent, composition=self.composition, scalar_corr=self.scalar_corr,
                 **extra)
        tmp.replace(path)

    @staticmethod
    def songs_in(path: str | Path) -> dict[int, bool]:
        """The songs of a saved space, and whether each was placed in it after it was fitted; without loading the rest of it."""
        with np.load(path) as d:
            ids = d["track_ids"].tolist()
            return dict(zip(ids, d["placed"].tolist() if "placed" in d.files else [False] * len(ids)))

    @classmethod
    def load(cls, path: str | Path) -> Embedding:
        with np.load(path) as d:
            settings = json.loads(str(d["settings"]))
            layouts = {k[len("layout_"):]: d[k] for k in d.files if k.startswith("layout_")}
            return cls(
                name=str(d["name"]), measures=tuple(json.loads(str(d["measures"]))),
                settings=settings, coords=d["coords"],
                track_ids=d["track_ids"], offsets=d["offsets"], times=d["times"],
                durations=d["durations"], explained_variance_ratio=d["explained_variance_ratio"],
                silent=d["silent"], composition=d["composition"], scalar_corr=d["scalar_corr"],
                layouts=layouts, **{k: d[k] for k in cls._OPTIONAL if k in d.files},
            )


# --- fitting the space ------------------------------------------------------------------

def _sample_rows(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    return np.arange(n) if n <= k else np.sort(rng.choice(n, size=k, replace=False))


def _batches(store: FeatureStore, track_ids: Sequence[int], measures: tuple[str, ...], per_track: int,
             batch_rows: int, silence_db: float, rng: np.random.Generator, progress: Progress | None,
             stage: str) -> Iterator[np.ndarray]:
    """Samples of non-silent, finite rows, `per_track` per track, in batches of ~`batch_rows`."""
    groups = required_groups(measures)
    buf, size = [], 0
    for i, tid in enumerate(track_ids):
        feats = store.load(tid, groups)
        x = space_matrix(feats, measures)
        x = x[(loudness_db(feats) >= silence_db) & np.isfinite(x).all(axis=1)]
        x = x[_sample_rows(len(x), per_track, rng)]
        buf.append(x)
        size += len(x)
        if size >= batch_rows:
            yield np.vstack(buf)
            buf, size = [], 0
        report(progress, stage, i + 1, len(track_ids))
    if size:
        yield np.vstack(buf)


def fit_model(store: FeatureStore, track_ids: Sequence[int], measures: Sequence[str],
              n_components: int = 16, per_track: int = 300, batch_rows: int = 50_000,
              silence_db: float = DEFAULT_SILENCE_DB, seed: int = 0,
              progress: Progress | None = None) -> EmbeddingModel:
    measures = check(measures)
    if not track_ids:
        raise ValueError("no tracks to fit")

    probe = store.load(track_ids[0], required_groups(measures))
    weights = space_weights(probe, measures)
    columns = column_measures(probe, measures)
    n_components = min(n_components, len(weights))

    scaler = StandardScaler()
    for batch in _batches(store, track_ids, measures, per_track, batch_rows, silence_db,
                          np.random.default_rng(seed), progress, "Fitting: scaling"):
        scaler.partial_fit(batch)
    if not hasattr(scaler, "mean_"):
        raise ValueError("no non-silent segments to fit")
    scaler.scale_ = _spread(scaler.scale_, columns)

    pca = IncrementalPCA(n_components=n_components)
    pending = None  # IncrementalPCA needs batches of at least n_components rows
    for batch in _batches(store, track_ids, measures, per_track, batch_rows, silence_db,
                          np.random.default_rng(seed), progress, "Fitting: PCA"):
        z = scaler.transform(batch) * weights
        pending = z if pending is None else np.vstack([pending, z])
        if len(pending) >= max(n_components, 1000):
            pca.partial_fit(pending)
            pending = None
    if pending is not None and len(pending) >= n_components:
        pca.partial_fit(pending)
    if not hasattr(pca, "components_"):
        raise ValueError("not enough segments to fit the model")

    return _model(measures, columns, weights, scaler, pca)


def _spread(scale: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """The columns' standard deviations, 1 for those that are constant, so that they stay about 0: also but for rounding, as a note
    that never sounds in any of the songs. Else its noise would count as much as a note that does, and a later song that plays it
    would be thrown out of the space."""
    most = np.zeros(columns.max() + 1)
    np.maximum.at(most, columns, scale)
    return np.where(scale > CONSTANT * most[columns], scale, 1.0)


def _model(measures, columns, weights, scaler: StandardScaler, pca: IncrementalPCA) -> EmbeddingModel:
    return EmbeddingModel(measures=tuple(measures), columns=np.asarray(columns), mean=scaler.mean_,
                          scale=scaler.scale_, weights=np.asarray(weights), center=pca.mean_,
                          components=pca.components_, explained_variance_ratio=pca.explained_variance_ratio_)


def embed_tracks(model: EmbeddingModel, store: FeatureStore, track_ids: Sequence[int], name: str,
                 silence_db: float = DEFAULT_SILENCE_DB, progress: Progress | None = None) -> Embedding:
    """Project every segment; mark silence; correlate components with the scalar measures."""
    groups = tuple(set(required_groups(model.measures)) | {MEASURES[s].source for s in SCALARS} | {"notes"}
                   | set(PERCUSSIVE_GROUPS))
    k = len(model.components)
    coords, times, durations, silent, scalars, tonnetz, offsets, kept = [], [], [], [], [], [], [0], []
    percussive, classes, pulse = [], [], []
    # Running sums for Pearson correlations between components (k) and scalars (S), non-silent rows.
    n, sx, sxx = 0, np.zeros(k), np.zeros(k)
    sy, syy, sxy = np.zeros(len(SCALARS)), np.zeros(len(SCALARS)), np.zeros((k, len(SCALARS)))
    for i, tid in enumerate(track_ids):
        feats = store.load(tid, groups)
        x = np.nan_to_num(space_matrix(feats, model.measures))
        if len(x):
            c = model.transform(x)
            quiet = loudness_db(feats) < silence_db
            coords.append(c)
            times.append(feats.times)
            durations.append(feats.durations)
            silent.append(quiet)
            place = np.arange(len(x))
            pulse.append((place >= feats.ends[0]) & (place < len(x) - feats.ends[1]))
            offsets.append(offsets[-1] + len(x))
            kept.append(tid)
            values = np.nan_to_num(np.column_stack([measure_values(feats, s)[:, 0] for s in SCALARS]))
            scalars.append(values.astype(np.float32))
            tonnetz.append(pitch.tonnetz(feats["notes"]))
            classes.append(pitch.pitch_classes(feats["notes"]).astype(np.float16))
            percussive.append(np.nan_to_num(percussive_block(feats)))
            a = c[~quiet].astype(np.float64)
            y = values[~quiet].astype(np.float64)
            n += len(a)
            sx += a.sum(0)
            sxx += (a ** 2).sum(0)
            sy += y.sum(0)
            syy += (y ** 2).sum(0)
            sxy += a.T @ y
        report(progress, "Embedding", i + 1, len(track_ids))
    if not coords:
        raise ValueError("no segments to embed")

    n = max(n, 1)
    cov = sxy / n - np.outer(sx / n, sy / n)
    sd = np.outer(np.sqrt(np.maximum(sxx / n - (sx / n) ** 2, 1e-12)),
                  np.sqrt(np.maximum(syy / n - (sy / n) ** 2, 1e-12)))
    return Embedding(
        name=name,
        measures=model.measures,
        coords=np.vstack(coords),
        track_ids=np.asarray(kept, dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.int64),
        times=np.concatenate(times).astype(np.float32),
        durations=np.concatenate(durations).astype(np.float32),
        explained_variance_ratio=model.explained_variance_ratio.astype(np.float32),
        silent=np.concatenate(silent),
        composition=model.composition(),
        scalar_corr=np.clip(cov / sd, -1, 1).astype(np.float32),
        settings={"silence_db": silence_db},
        scalars=np.vstack(scalars),
        tonnetz=np.vstack(tonnetz),
        pitch_classes=np.vstack(classes),
        percussive=np.vstack(percussive),
        pulse=np.concatenate(pulse),
    )


# --- on-disk layout ---------------------------------------------------------------------

def embedding_dir(data_dir: str | Path, config_key: str) -> Path:
    return Path(data_dir).expanduser() / "embeddings" / config_key


def save_model(model: EmbeddingModel, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:             # a file object: savez would add .npz to a name
        np.savez(fh, **{f.name: np.asarray(getattr(model, f.name)) for f in fields(EmbeddingModel)})
    tmp.replace(path)


def load_model(path: str | Path) -> EmbeddingModel:
    with np.load(path) as data:             # arrays only: nothing in the file can run
        values = {f.name: data[f.name] for f in fields(EmbeddingModel)}
    values["measures"] = tuple(str(m) for m in values["measures"])
    return EmbeddingModel(**values)


def convert_pickled_model(path: Path) -> bool:
    """A model saved as a pickle of scikit-learn objects (`<space>.model.pkl`, until December 2026) saved
    again as arrays, and the pickle removed. False if it no longer opens: the space is then due to be
    fitted again."""
    try:
        with warnings.catch_warnings(), open(path, "rb") as fh:
            warnings.simplefilter("ignore")     # scikit-learn's, about its version
            old = vars(pickle.load(fh))
        save_model(_model(old["measures"], old["columns"], old["weights"], old["scaler"], old["pca"]),
                   path.with_name(path.name.removesuffix(".model.pkl") + MODEL_SUFFIX))
    except Exception:  # noqa: BLE001 - a pickle can fail in any way
        return False
    path.unlink()
    return True


def list_embeddings(data_dir: str | Path, config_key: str) -> list[str]:
    d = embedding_dir(data_dir, config_key)
    return sorted(p.stem for p in d.glob("*.npz") if not p.name.endswith(".tmp.npz"))


def write_info(path: Path, info: dict) -> None:
    path.write_text(json.dumps(info, indent=2))
