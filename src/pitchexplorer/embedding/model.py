"""A shared low-dimensional space for every segment of every song.

Fitting is out-of-core so it scales to large libraries: a sample of segments from each
track is streamed in batches through a StandardScaler and an IncrementalPCA. All segments
are then projected and stored as one `Embedding`, which is what analyses and plots use.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler

from ..features.store import FeatureStore
from .views import VIEWS, required_groups, view_matrix, view_weights

Progress = Callable[[str, int, int], None]  # (stage, done, total)


@dataclass
class EmbeddingModel:
    view: str
    scaler: StandardScaler
    weights: np.ndarray
    pca: IncrementalPCA

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(x) * self.weights).astype(np.float32)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        return self.pca.explained_variance_ratio_


@dataclass
class Embedding:
    """Coordinates of all segments of all embedded tracks, concatenated.

    Segments of track `track_ids[i]` are rows `offsets[i]:offsets[i+1]`.
    """

    view: str
    coords: np.ndarray            # (N, k) float32
    track_ids: np.ndarray         # (T,) int64
    offsets: np.ndarray           # (T + 1,) int64
    times: np.ndarray             # (N,) segment start times (s)
    durations: np.ndarray         # (N,) segment durations (s)
    explained_variance_ratio: np.ndarray
    states: np.ndarray | None = None       # (N,) cluster label per segment
    state_centers: np.ndarray | None = None
    _index: dict[int, int] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._index = {int(t): i for i, t in enumerate(self.track_ids)}

    @property
    def n_segments(self) -> int:
        return len(self.coords)

    def __contains__(self, track_id: int) -> bool:
        return int(track_id) in self._index

    def rows(self, track_id: int) -> slice:
        i = self._index[int(track_id)]
        return slice(int(self.offsets[i]), int(self.offsets[i + 1]))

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

    # --- persistence ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {}
        if self.states is not None:
            extra = {"states": self.states, "state_centers": self.state_centers}
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, view=np.array(self.view), coords=self.coords, track_ids=self.track_ids,
                 offsets=self.offsets, times=self.times, durations=self.durations,
                 explained_variance_ratio=self.explained_variance_ratio, **extra)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> Embedding:
        with np.load(path) as d:
            return cls(
                view=str(d["view"]), coords=d["coords"], track_ids=d["track_ids"],
                offsets=d["offsets"], times=d["times"], durations=d["durations"],
                explained_variance_ratio=d["explained_variance_ratio"],
                states=d["states"] if "states" in d.files else None,
                state_centers=d["state_centers"] if "state_centers" in d.files else None,
            )


def _sample_rows(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    return np.arange(n) if n <= k else np.sort(rng.choice(n, size=k, replace=False))


def _batches(store: FeatureStore, track_ids: Sequence[int], view: str, per_track: int,
             batch_rows: int, rng: np.random.Generator):
    groups = required_groups(view)
    buf, size = [], 0
    for tid in track_ids:
        x = view_matrix(store.load(tid, groups), view)
        x = x[_sample_rows(len(x), per_track, rng)]
        x = x[np.isfinite(x).all(axis=1)]
        buf.append(x)
        size += len(x)
        if size >= batch_rows:
            yield np.vstack(buf)
            buf, size = [], 0
    if buf:
        yield np.vstack(buf)


def fit_model(store: FeatureStore, track_ids: Sequence[int], view: str = "all",
              n_components: int = 16, per_track: int = 300, batch_rows: int = 50_000,
              seed: int = 0, progress: Progress | None = None) -> EmbeddingModel:
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; choose from {sorted(VIEWS)}")
    if not track_ids:
        raise ValueError("no tracks to fit")

    first = store.load(track_ids[0], required_groups(view))
    weights = view_weights(first, view)
    n_components = min(n_components, len(weights))

    scaler = StandardScaler()
    for i, batch in enumerate(_batches(store, track_ids, view, per_track, batch_rows,
                                       np.random.default_rng(seed))):
        scaler.partial_fit(batch)
        if progress:
            progress("scale", i + 1, 0)

    pca = IncrementalPCA(n_components=n_components)
    pending = None  # IncrementalPCA needs batches of at least n_components rows
    for i, batch in enumerate(_batches(store, track_ids, view, per_track, batch_rows,
                                       np.random.default_rng(seed))):
        z = scaler.transform(batch) * weights
        pending = z if pending is None else np.vstack([pending, z])
        if len(pending) >= max(n_components, 1000):
            pca.partial_fit(pending)
            pending = None
        if progress:
            progress("pca", i + 1, 0)
    if pending is not None:
        if not hasattr(pca, "components_") and len(pending) < n_components:
            raise ValueError("not enough segments to fit the model")
        if len(pending) >= n_components:
            pca.partial_fit(pending)

    return EmbeddingModel(view=view, scaler=scaler, weights=weights, pca=pca)


def embed_tracks(model: EmbeddingModel, store: FeatureStore, track_ids: Sequence[int],
                 progress: Progress | None = None) -> Embedding:
    groups = tuple(set(required_groups(model.view)))
    coords, times, durations, offsets, kept = [], [], [], [0], []
    for i, tid in enumerate(track_ids):
        feats = store.load(tid, groups)
        x = view_matrix(feats, model.view)
        if len(x) == 0 or not np.isfinite(x).all():
            x = np.nan_to_num(x)
        if len(x) == 0:
            continue
        coords.append(model.transform(x))
        times.append(feats.times)
        durations.append(feats.durations)
        offsets.append(offsets[-1] + len(x))
        kept.append(tid)
        if progress and (i + 1) % 50 == 0:
            progress("embed", i + 1, len(track_ids))
    return Embedding(
        view=model.view,
        coords=np.vstack(coords),
        track_ids=np.asarray(kept, dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.int64),
        times=np.concatenate(times).astype(np.float32),
        durations=np.concatenate(durations).astype(np.float32),
        explained_variance_ratio=model.explained_variance_ratio.astype(np.float32),
    )


def fit_states(emb: Embedding, n_states: int = 64, n_dims: int | None = None,
               seed: int = 0) -> Embedding:
    """Cluster all segments into a shared vocabulary of sound "states" (in place)."""
    x = emb.coords if n_dims is None else emb.coords[:, :n_dims]
    km = MiniBatchKMeans(n_clusters=n_states, random_state=seed, batch_size=4096,
                         n_init=3, max_no_improvement=20)
    labels = km.fit_predict(x)
    # Relabel by decreasing population, so state 0 is the most common sound.
    order = np.argsort(-np.bincount(labels, minlength=n_states))
    remap = np.empty_like(order)
    remap[order] = np.arange(n_states)
    emb.states = remap[labels].astype(np.int32)
    emb.state_centers = km.cluster_centers_[order].astype(np.float32)
    return emb


# --- on-disk layout ---------------------------------------------------------------------

def embedding_dir(data_dir: str | Path, config_key: str) -> Path:
    return Path(data_dir).expanduser() / "embeddings" / config_key


def save_model(model: EmbeddingModel, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(model, fh)


def load_model(path: str | Path) -> EmbeddingModel:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def list_embeddings(data_dir: str | Path, config_key: str) -> list[str]:
    d = embedding_dir(data_dir, config_key)
    return sorted(p.stem for p in d.glob("*.npz") if not p.name.endswith(".tmp.npz"))


def write_info(path: Path, info: dict) -> None:
    path.write_text(json.dumps(info, indent=2))
