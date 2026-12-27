"""Context spaces: every segment described by the sound states around it.

A context space has the same segments as its *source* space, in the same order (aligned, see
`Embedding.aligned_with`). Each segment is described by the share of each of the source's states
among the audible segments within `window` segments before and after it in the same song, each
weighted by its duration, square-rooted, so that Euclidean distance between two descriptions is the
Hellinger distance (as for the Map's song summaries). A PCA of these shares gives the coordinates.

A segment's place then says what passage it is in, not only how it sounds: paths are smooth and
structural (How it works, Context spaces; New ideas §10, with the spike that chose hard shares over soft ones
and over a moving mean of the sound).

No Qt here.
"""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.decomposition import PCA

from .model import Embedding, EmbeddingModel

WINDOW = 8            # segments each side (default)
WINDOW_RANGE = (2, 32)
PCA_SAMPLE = 200_000  # audible segments the PCA is fitted on


def states_signature(emb: Embedding) -> str:
    """Fingerprint of a space's states, to tell whether a context space built on them is out of date."""
    if emb.states is None:
        return ""
    return hashlib.sha1(np.ascontiguousarray(emb.states, dtype=np.int32).tobytes()).hexdigest()[:16]


def state_shares(emb: Embedding, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """(N, K) square-rooted, duration-weighted shares of each state among the audible segments within
    ±`window` segments of each segment in its song, and (N,) whether that window holds any audible
    segment (rows without one are all zero)."""
    if emb.states is None or emb.n_states == 0:
        raise ValueError(f"space '{emb.name}' has no states")
    k, window = emb.n_states, max(int(window), 0)
    out = np.zeros((emb.n_segments, k), np.float32)
    weight = np.where(emb.states >= 0, emb.durations, 0.0).astype(np.float32)
    for i in range(len(emb.track_ids)):
        a, b = int(emb.offsets[i]), int(emb.offsets[i + 1])
        if b <= a:
            continue
        s, w = emb.states[a:b], weight[a:b]
        onehot = np.zeros((b - a + 1, k), np.float32)
        keep = s >= 0
        onehot[1:][np.flatnonzero(keep), s[keep]] = w[keep]
        cum = np.cumsum(onehot, axis=0)
        j = np.arange(b - a)
        out[a:b] = cum[np.minimum(j + window + 1, b - a)] - cum[np.maximum(j - window, 0)]
    total = out.sum(axis=1)
    valid = total > 0
    out[valid] /= total[valid, None]
    return np.sqrt(np.maximum(out, 0.0)), valid


def _component_labels(pca: PCA, n: int = 2) -> list[str]:
    """Each component by its strongest states (loadings), e.g. 'states 12, 40'."""
    labels = []
    for row in pca.components_:
        top = np.argsort(-np.abs(row))[:n]
        labels.append("states " + ", ".join(str(int(t)) for t in sorted(top)))
    return labels


def fit_context(source: Embedding, window: int = WINDOW, n_components: int = 16, name: str | None = None,
                seed: int = 0) -> tuple[EmbeddingModel, Embedding]:
    """A context space of `source` (which must have states): aligned with it, without states or
    layouts of its own yet. And its model, which places the beats of songs that come later."""
    window = int(np.clip(window, *WINDOW_RANGE))
    shares, valid = state_shares(source, window)
    fit_rows = np.flatnonzero(valid & ~source.silent)
    if len(fit_rows) < 3:
        raise ValueError("too few audible segments for a context space")
    if len(fit_rows) > PCA_SAMPLE:
        fit_rows = np.sort(np.random.default_rng(seed).choice(fit_rows, PCA_SAMPLE, replace=False))
    k = shares.shape[1]
    n = int(min(n_components, k, len(fit_rows) - 1))
    with np.errstate(invalid="ignore", divide="ignore"):    # every window alike: no variance to share
        pca = PCA(n_components=n, random_state=seed).fit(shares[fit_rows])
    model = EmbeddingModel(measures=("context",), columns=np.zeros(k, np.int64), mean=np.zeros(k), scale=np.ones(k), weights=np.ones(k),
                           center=pca.mean_, components=pca.components_,
                           explained_variance_ratio=np.nan_to_num(pca.explained_variance_ratio_))
    emb = embed_context(source, model, window, name or context_name(source.name, window))
    emb.settings["context"] = {"source": source.name, "window": window, "states": source.n_states,
                               "states_signature": states_signature(source), "components": _component_labels(pca)}
    return model, emb


def embed_context(source: Embedding, model: EmbeddingModel, window: int, name: str) -> Embedding:
    """The beats of `source` placed by a context space's model."""
    shares, valid = state_shares(source, window)
    coords = model.transform(shares)
    coords[~valid] = 0.0          # no audible segment around: the space's centre
    active, n = ~source.silent, coords.shape[1]
    corr = np.zeros((n, 0 if source.scalars is None else source.scalars.shape[1]), np.float32)
    if source.scalars is not None and active.sum() > 1:
        a = coords[active].astype(np.float64)
        y = source.scalars[active].astype(np.float64)
        a, y = a - a.mean(0), y - y.mean(0)
        sd = np.outer(np.sqrt((a ** 2).sum(0)), np.sqrt((y ** 2).sum(0)))
        corr = np.clip((a.T @ y) / np.maximum(sd, 1e-12), -1, 1).astype(np.float32)
    return Embedding(
        name=name,
        measures=("context",),
        coords=coords,
        track_ids=source.track_ids.copy(),
        offsets=source.offsets.copy(),
        times=source.times.copy(),
        durations=source.durations.copy(),
        explained_variance_ratio=model.explained_variance_ratio.astype(np.float32),
        silent=source.silent.copy(),
        composition=np.ones((n, 1), np.float32),
        scalar_corr=corr,
        settings={"silence_db": source.settings.get("silence_db")},
        scalars=None if source.scalars is None else source.scalars.copy(),
        tonnetz=None if source.tonnetz is None else source.tonnetz.copy(),
        pitch_classes=None if source.pitch_classes is None else source.pitch_classes.copy(),
        percussive=None if source.percussive is None else source.percussive.copy(),
        pulse=None if source.pulse is None else source.pulse.copy(),
    )


def context_name(source: str, window: int = WINDOW) -> str:
    return f"{source} context ±{int(window)}"


def is_context(emb_or_info) -> bool:
    """Whether a space (an Embedding, or its description) is a context space."""
    if isinstance(emb_or_info, Embedding):
        return "context" in emb_or_info.settings
    return isinstance(emb_or_info, dict) and isinstance(emb_or_info.get("context"), dict)
