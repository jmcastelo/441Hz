"""Shared low-dimensional spaces for every segment of every song.

A space is defined by a set of measures (see `measures.py`). Fitting is out-of-core so it scales
to large libraries: a sample of non-silent segments from each track is streamed through a
StandardScaler and an IncrementalPCA. All segments are then projected and stored as one
`Embedding`, together with which segments are silent, what each component is made of, sound
states (k-means or GMM) and optionally a 3D UMAP projection for display.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import IncrementalPCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ..features.store import FeatureStore
from ..progress import Progress, report
from .measures import (MEASURES, SCALARS, check, column_measures, loudness_db, measure_values,
                       required_groups, space_matrix, space_weights)

DEFAULT_SILENCE_DB = -50.0  # segments quieter than this are silence (music sits around -20 dB)


@dataclass
class EmbeddingModel:
    measures: tuple[str, ...]
    scaler: StandardScaler
    weights: np.ndarray
    pca: IncrementalPCA
    columns: np.ndarray  # measure index (into `measures`) of every input column

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(x) * self.weights).astype(np.float32)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        return self.pca.explained_variance_ratio_

    def composition(self) -> np.ndarray:
        """(k, n_measures): share of each component's squared loadings per measure (rows sum to 1)."""
        sq = self.pca.components_ ** 2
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
    umap: np.ndarray | None = None              # (N, 3) display projection
    scalars: np.ndarray | None = None           # (N, len(SCALARS)) scalar measure values per segment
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
        """Short description of component k, e.g. 'loudness' or 'harmony + timbre'."""
        corr = self.scalar_corr[k]
        j = int(np.argmax(np.abs(corr)))
        if abs(corr[j]) >= 0.6:
            return MEASURES[SCALARS[j]].label.split(" (")[0].lower()
        shares = self.composition[k]
        order = np.argsort(-shares)
        top = [self.measures[i] for i in order[:2] if shares[i] >= 0.25]
        return " + ".join(top) if top else "mixed"

    # --- persistence ------------------------------------------------------------------

    _OPTIONAL = ("states", "state_centers", "state_confidence", "state_transitions", "umap", "scalars")

    def scalar(self, name: str) -> np.ndarray:
        """Values (N,) of one scalar measure (loudness, brightness, ...) for every segment."""
        if self.scalars is None:
            raise ValueError("embedding has no scalar values (fitted before they were stored)")
        return self.scalars[:, SCALARS.index(name)]

    def aligned_with(self, other: Embedding) -> bool:
        """Same tracks with the same segments in the same order, so rows correspond one to one."""
        return (self.n_segments == other.n_segments and np.array_equal(self.track_ids, other.track_ids)
                and np.array_equal(self.offsets, other.offsets))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {k: getattr(self, k) for k in self._OPTIONAL if getattr(self, k) is not None}
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, name=np.array(self.name), measures=np.array(json.dumps(self.measures)),
                 settings=np.array(json.dumps(self.settings)), coords=self.coords,
                 track_ids=self.track_ids, offsets=self.offsets, times=self.times,
                 durations=self.durations, explained_variance_ratio=self.explained_variance_ratio,
                 silent=self.silent, composition=self.composition, scalar_corr=self.scalar_corr,
                 **extra)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> Embedding:
        with np.load(path) as d:
            return cls(
                name=str(d["name"]), measures=tuple(json.loads(str(d["measures"]))),
                settings=json.loads(str(d["settings"])), coords=d["coords"],
                track_ids=d["track_ids"], offsets=d["offsets"], times=d["times"],
                durations=d["durations"], explained_variance_ratio=d["explained_variance_ratio"],
                silent=d["silent"], composition=d["composition"], scalar_corr=d["scalar_corr"],
                **{k: d[k] for k in cls._OPTIONAL if k in d.files},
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
    scaler.scale_ = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)  # constant columns stay 0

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

    return EmbeddingModel(measures=measures, scaler=scaler, weights=weights, pca=pca, columns=columns)


def embed_tracks(model: EmbeddingModel, store: FeatureStore, track_ids: Sequence[int], name: str,
                 silence_db: float = DEFAULT_SILENCE_DB, progress: Progress | None = None) -> Embedding:
    """Project every segment; mark silence; correlate components with the scalar measures."""
    groups = tuple(set(required_groups(model.measures)) | {MEASURES[s].source for s in SCALARS})
    k = model.pca.n_components_
    coords, times, durations, silent, scalars, offsets, kept = [], [], [], [], [], [0], []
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
            offsets.append(offsets[-1] + len(x))
            kept.append(tid)
            values = np.nan_to_num(np.column_stack([measure_values(feats, s)[:, 0] for s in SCALARS]))
            scalars.append(values.astype(np.float32))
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
    )


# --- sound states -----------------------------------------------------------------------

def _relabel_by_population(labels: np.ndarray, centers: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """State 0 becomes the most common sound. Returns new labels, centres and the old index order."""
    n = len(centers)
    order = np.argsort(-np.bincount(labels, minlength=n))
    remap = np.empty_like(order)
    remap[order] = np.arange(n)
    return remap[labels], centers[order], order


def _runs(emb: Embedding, active: np.ndarray) -> np.ndarray:
    """Lengths of the runs of consecutive non-silent segments within tracks (they partition `active`)."""
    start = np.ones(len(active), dtype=bool)
    start[1:] = np.diff(active) != 1
    start |= np.isin(active, emb.offsets[:-1])
    return np.diff(np.append(np.flatnonzero(start), len(active)))


def _sticky_decode(loglik: np.ndarray, p_stay: float) -> tuple[np.ndarray, np.ndarray]:
    """Most likely state path and its posterior probabilities under a sticky Markov chain.

    Transitions: stay with probability `p_stay`, else move to any other state uniformly. With
    that structure every step costs O(K) instead of O(K²) (numba-compiled, see _sticky_kernels).
    """
    from ._sticky import decode

    k = loglik.shape[1]
    log_stay = np.log(p_stay)
    log_move = np.log((1 - p_stay) / max(k - 1, 1))
    return decode(np.ascontiguousarray(loglik, dtype=np.float64), log_stay, log_move)


def _fit_hmm(emb: Embedding, active: np.ndarray, n_states: int, sample: int, seed: int, p_stay: float,
             progress: Progress | None):
    """Sticky HMM: GMM emissions + fixed sticky transitions. (labels, confidence, means, transitions)."""
    x = emb.coords[active]
    rng = np.random.default_rng(seed)
    report(progress, "States (hmm): fitting emissions", 0, 0)
    gmm = GaussianMixture(n_components=n_states, covariance_type="full", reg_covar=1e-4, max_iter=200,
                          random_state=seed).fit(x[_sample_rows(len(x), sample, rng)])
    lengths = _runs(emb, active)
    labels = np.empty(len(x), dtype=np.int64)
    conf = np.empty(len(x), dtype=np.float32)
    a = 0
    for i, n in enumerate(lengths):
        ll = gmm._estimate_weighted_log_prob(x[a:a + n])  # (n, K) log p(x, state)
        labels[a:a + n], conf[a:a + n] = _sticky_decode(ll, p_stay)
        a += n
        if i % 20 == 0:
            report(progress, "States (hmm): decoding", a, len(x))
    # Transition probabilities between different states, counted from the decoded timelines.
    counts = np.zeros((n_states, n_states))
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    within = np.ones(len(x) - 1, dtype=bool) if len(x) > 1 else np.zeros(0, dtype=bool)
    within[starts[1:] - 1] = False  # no transitions across runs
    np.add.at(counts, (labels[:-1][within], labels[1:][within]), 1)
    np.fill_diagonal(counts, 0)
    transitions = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    return labels, conf, gmm.means_, transitions


def fit_states(emb: Embedding, n_states: int = 64, method: str = "kmeans", sample: int = 200_000,
               seed: int = 0, p_stay: float = 0.9, progress: Progress | None = None) -> Embedding:
    """Cluster the non-silent segments into a shared vocabulary of sound states (in place).

    kmeans: fast, hard assignments. gmm: full-covariance Gaussian mixture fitted on a sample;
    every segment also gets the probability of its state (`state_confidence`).
    hmm: "sticky" hidden Markov model: GMM emissions, and each beat stays in the same state with
    probability `p_stay` (else moves to any other). Decoded with Viterbi per run of non-silent
    segments, so timelines don't flicker beat to beat; `state_transitions` holds how often each
    state was followed by each other one.
    """
    active = np.flatnonzero(~emb.silent)
    x = emb.coords[active]
    n_states = max(1, min(n_states, len(x)))
    states = np.full(emb.n_segments, -1, dtype=np.int32)
    confidence = transitions = None
    report(progress, f"States ({method})", 0, 0)
    if method == "kmeans":
        km = MiniBatchKMeans(n_clusters=n_states, random_state=seed, batch_size=4096, n_init=3,
                             max_no_improvement=20)
        labels = km.fit_predict(x)
        centers = km.cluster_centers_
    elif method == "gmm":
        rng = np.random.default_rng(seed)
        fit_rows = x[_sample_rows(len(x), sample, rng)]
        gmm = GaussianMixture(n_components=n_states, covariance_type="full", reg_covar=1e-4,
                              max_iter=200, random_state=seed).fit(fit_rows)
        labels = np.empty(len(x), dtype=np.int64)
        conf = np.empty(len(x), dtype=np.float32)
        step = 100_000
        for start in range(0, len(x), step):
            p = gmm.predict_proba(x[start:start + step])
            labels[start:start + step] = p.argmax(axis=1)
            conf[start:start + step] = p.max(axis=1)
            report(progress, "States (gmm): assigning", min(start + step, len(x)), len(x))
        centers = gmm.means_
        confidence = np.zeros(emb.n_segments, dtype=np.float32)
        confidence[active] = conf
    elif method == "hmm":
        labels, conf, centers, transitions = _fit_hmm(emb, active, n_states, sample, seed, p_stay, progress)
        confidence = np.zeros(emb.n_segments, dtype=np.float32)
        confidence[active] = conf
    else:
        raise ValueError(f"unknown state model {method!r}; use 'kmeans', 'gmm' or 'hmm'")
    labels, centers, order = _relabel_by_population(labels, centers)
    states[active] = labels
    emb.states, emb.state_centers, emb.state_confidence = states, centers.astype(np.float32), confidence
    emb.state_transitions = transitions[np.ix_(order, order)].astype(np.float32) if transitions is not None \
        else None
    emb.settings.update(state_model=method, n_states=int(n_states))
    if method == "hmm":
        emb.settings.update(p_stay=float(p_stay))
    return emb


def suggest_n_states(emb: Embedding, candidates: Sequence[int] = (8, 16, 24, 32, 48, 64, 96, 128),
                     sample: int = 30_000, seed: int = 0,
                     progress: Progress | None = None) -> list[tuple[int, float]]:
    """BIC of a full-covariance GMM for each candidate number of states (lower is better)."""
    x = emb.coords[~emb.silent]
    x = x[_sample_rows(len(x), sample, np.random.default_rng(seed))]
    out = []
    usable = [c for c in candidates if c < len(x) // 10]
    for i, n in enumerate(usable):
        gmm = GaussianMixture(n_components=n, covariance_type="full", reg_covar=1e-4, max_iter=100,
                              random_state=seed).fit(x)
        out.append((n, float(gmm.bic(x))))
        report(progress, "Suggesting states (BIC)", i + 1, len(usable))
    return out


# --- display projection -----------------------------------------------------------------

UMAP_PLACE_NEIGHBOURS = 8   # beats not fitted: placed from this many nearest fitted beats


def _pca_start(x: np.ndarray, seed: int) -> np.ndarray:
    """UMAP's starting layout: the first three components, scaled to ±10 (UMAP's usual range).
    A space of two components gets a third axis of small noise."""
    start = np.zeros((len(x), 3))
    d = min(3, x.shape[1])
    start[:, :d] = x[:, :d]
    peak = np.abs(start[:, :d]).max()
    start *= 10.0 / peak if peak > 0 else 1.0
    if d < 3:
        start[:, d:] = np.random.default_rng(seed).normal(0.0, 0.01, (len(x), 3 - d))
    return start


def fit_umap(emb: Embedding, n_dims: int = 16, sample: int = 50_000, n_neighbors: int = 30,
             min_dist: float = 0.1, density: bool = True, seed: int = 0,
             progress: Progress | None = None) -> Embedding:
    """3D UMAP of the top `n_dims` components, fitted on a sample of non-silent segments (in place).

    It starts from the first three components (faster than UMAP's own starts, and as good or
    better). With `density` it is a densMAP, which keeps each region's local density and with it
    distances far better, laid out by umap-learn's 0.5 pipeline (`compatibility_layout`), which kept
    distances best with densMAP; plain UMAP uses the 0.6 pipeline, better for it (How it works §10).
    Every segment outside the sample is placed at the inverse-distance-weighted mean of its nearest
    sampled segments in the full coordinates (densMAP cannot `transform`; for plain UMAP this keeps
    more neighbours than `transform`, and is faster).

    For display: its axes have no meaning, and distances hold only as far as its measures say
    (`layout_quality`).
    """
    import umap  # imported lazily: pulls in numba and compiles on first use

    x = np.ascontiguousarray(emb.coords[:, :min(n_dims, emb.coords.shape[1])], dtype=np.float32)
    active = np.flatnonzero(~emb.silent)
    rows = active[_sample_rows(len(active), sample, np.random.default_rng(seed))]
    report(progress, "UMAP: fitting", 0, 0)
    # No random_state: fixing it forces UMAP single-threaded, and layouts needn't be reproducible.
    reducer = umap.UMAP(n_components=3, n_neighbors=min(n_neighbors, len(rows) - 1), min_dist=min_dist,
                        init=_pca_start(x[rows], seed), densmap=density, compatibility_layout=bool(density),
                        n_jobs=-1)
    fitted = reducer.fit(x[rows]).embedding_.astype(np.float32)
    out = np.empty((len(x), 3), dtype=np.float32)
    out[rows] = fitted
    rest = np.setdiff1d(np.arange(len(x)), rows)
    if len(rest):
        nn = NearestNeighbors(n_neighbors=min(UMAP_PLACE_NEIGHBOURS, len(rows)), n_jobs=-1).fit(x[rows])
        step = 50_000
        for start in range(0, len(rest), step):
            chunk = rest[start:start + step]
            dist, idx = nn.kneighbors(x[chunk])
            w = 1.0 / np.maximum(dist, 1e-6)
            out[chunk] = (fitted[idx] * w[..., None]).sum(axis=1) / w.sum(axis=1, keepdims=True)
            report(progress, "UMAP: placing", min(start + step, len(rest)), len(rest))
    emb.umap = out - np.median(out[active], axis=0)
    emb.settings.update(umap={"n_dims": int(x.shape[1]), "n_neighbors": n_neighbors, "min_dist": min_dist,
                              "init": "pca", "density": bool(density), "layout": "0.5" if density else "0.6",
                              "sample": int(len(rows))})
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
