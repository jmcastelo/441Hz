"""One entry point tying together the catalog, feature cache and spaces (used by the GUI).

    p = Project()                       # ~/.local/share/pitchexplorer by default
    p.add_source("~/Music")
    p.scan(); p.extract(); p.fit_standard()
    emb = p.load_embedding("all")

Every long operation takes a `progress(stage, done, total)` callback that may raise
`progress.Cancelled` to stop it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .config import FeatureConfig, default_data_dir
from .embedding.measures import MEASURES, SCALARS, STANDARD_SPACES, check, measure_values
from .embedding.model import (DEFAULT_SILENCE_DB, Embedding, embed_tracks, embedding_dir, fit_model, fit_states,
                              fit_umap, list_embeddings, load_model, save_model, write_info)
from .features.batch import extract_library
from .features.store import FeatureStore
from .library import Library, ScanResult, Track
from .progress import Progress


def _signature(track_ids) -> str:
    """Fingerprint of a set of tracks, to tell whether a space is out of date."""
    return hashlib.sha1(",".join(map(str, sorted(int(t) for t in track_ids))).encode()).hexdigest()[:16]


def _prefixed(progress: Progress | None, prefix: str) -> Progress | None:
    if progress is None:
        return None
    return lambda stage, done, total: progress(f"{prefix}{stage}", done, total)


class Project:
    def __init__(self, data_dir: str | Path | None = None, cfg: FeatureConfig | None = None):
        self.data_dir = Path(data_dir).expanduser() if data_dir else default_data_dir()
        self.cfg = cfg or FeatureConfig()
        self.library = Library(self.data_dir)
        self.store = FeatureStore(self.data_dir, self.cfg)
        self._tracks: dict[int, Track] | None = None

    def close(self) -> None:
        self.library.close()

    # --- tracks -----------------------------------------------------------------------

    def tracks(self) -> dict[int, Track]:
        if self._tracks is None:
            self._tracks = {t.id: t for t in self.library.tracks()}
        return self._tracks

    def label(self, track_id: int) -> str:
        t = self.tracks().get(int(track_id))
        return t.label if t else f"#{track_id}"

    def find(self, text: str) -> list[Track]:
        return self.library.search(text)

    # --- music folders ----------------------------------------------------------------

    def sources(self) -> list[str]:
        return self.library.sources()

    def add_source(self, path: str | Path) -> str:
        return self.library.add_source(path)

    def remove_source(self, path: str | Path) -> int:
        """Forget a folder and its tracks (and their cached features). Returns tracks removed."""
        removed = self.library.remove_source(path)
        for tid in removed:
            self.store.delete(tid)
        self._tracks = None
        return len(removed)

    # --- pipeline ---------------------------------------------------------------------

    def scan(self, progress: Progress | None = None) -> ScanResult:
        """Rescan all music folders; drop cached features of removed or changed files."""
        result = self.library.scan_sources(progress=progress)
        for tid in result.removed_ids + result.changed_ids:
            self.store.delete(tid)
        self._tracks = None
        return result

    def extract(self, workers: int | None = None, retry_errors: bool = False,
                progress: Progress | None = None) -> tuple[int, int]:
        """Features for every track lacking them, on all cores. Returns (n_ok, n_errors)."""
        def on_track(done, total, _track, _outcome):
            if progress:
                progress("Extracting features", done, total)

        return extract_library(self.library, self.cfg, workers=workers, retry_errors=retry_errors,
                               progress=on_track)

    def analysed_ids(self) -> list[int]:
        return [t.id for t in self.library.analysed(self.cfg.key)]

    def fit(self, name: str, measures: Sequence[str], n_components: int = 16, n_states: int = 64,
            state_model: str = "kmeans", umap: bool = False, silence_db: float = DEFAULT_SILENCE_DB,
            per_track: int = 300, p_stay: float = 0.9, progress: Progress | None = None) -> Embedding:
        """Fit a space on every analysed track, embed them all, find states (and UMAP), save."""
        measures = check(measures)
        progress = _prefixed(progress, f"[{name}] ")
        ids = self.analysed_ids()
        model = fit_model(self.store, ids, measures, n_components=n_components, per_track=per_track,
                          silence_db=silence_db, progress=progress)
        emb = embed_tracks(model, self.store, ids, name, silence_db=silence_db, progress=progress)
        if n_states > 0:
            fit_states(emb, n_states=n_states, method=state_model, p_stay=p_stay, progress=progress)
        if umap:
            fit_umap(emb, progress=progress)
        out = embedding_dir(self.data_dir, self.cfg.key)
        emb.save(out / f"{name}.npz")
        save_model(model, out / f"{name}.model.pkl")
        write_info(out / f"{name}.json", {
            "name": name,
            "measures": list(measures),
            "standard": STANDARD_SPACES.get(name) == measures,
            "tracks": len(emb.track_ids),
            "tracks_signature": _signature(emb.track_ids),
            "segments": emb.n_segments,
            "silent_segments": int(emb.silent.sum()),
            "n_components": int(emb.coords.shape[1]),
            "explained_variance_ratio": [round(float(v), 4) for v in emb.explained_variance_ratio],
            "components": [emb.component_label(k) for k in range(emb.coords.shape[1])],
            "settings": {"n_components": n_components, "n_states": n_states, "state_model": state_model,
                         "umap": umap, "silence_db": silence_db, "per_track": per_track, "p_stay": p_stay},
        })
        return emb

    def update_spaces(self, progress: Progress | None = None, force: bool = False) -> list[str]:
        """Fit missing standard spaces and refit out-of-date ones with their own saved settings.

        Returns the names of the spaces (re)fitted.
        """
        if not self.analysed_ids():
            return []
        existing = set(self.embeddings())
        todo = [n for n in STANDARD_SPACES if n not in existing]
        todo += [n for n in self.embeddings() if force or n in self.stale_spaces()]
        for name in dict.fromkeys(todo):
            info = self.space_info(name)
            measures = info.get("measures") or STANDARD_SPACES[name]
            settings = {k: v for k, v in info.get("settings", {}).items()
                        if k in ("n_components", "n_states", "state_model", "umap", "silence_db", "per_track", "p_stay")}
            self.fit(name, measures, progress=progress, **settings)
        return list(dict.fromkeys(todo))

    def refresh(self) -> None:
        """Forget cached catalog data (after another connection changed it)."""
        self._tracks = None

    def fit_standard(self, progress: Progress | None = None, **settings) -> list[str]:
        """(Re)fit the standard spaces: all measures, one per vector measure, and dynamics."""
        for name, measures in STANDARD_SPACES.items():
            self.fit(name, measures, progress=progress, **settings)
        return list(STANDARD_SPACES)

    # --- results ----------------------------------------------------------------------

    def embeddings(self) -> list[str]:
        """Saved spaces, standard ones first."""
        names = list_embeddings(self.data_dir, self.cfg.key)
        return [n for n in STANDARD_SPACES if n in names] + [n for n in names if n not in STANDARD_SPACES]

    def space_info(self, name: str) -> dict:
        path = embedding_dir(self.data_dir, self.cfg.key) / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def stale_spaces(self) -> list[str]:
        """Spaces fitted on a different set of tracks than the ones analysed now."""
        sig = _signature(self.analysed_ids())
        return [n for n in self.embeddings() if self.space_info(n).get("tracks_signature") != sig]

    def delete_space(self, name: str) -> None:
        d = embedding_dir(self.data_dir, self.cfg.key)
        for suffix in (".npz", ".model.pkl", ".json"):
            (d / f"{name}{suffix}").unlink(missing_ok=True)

    def load_embedding(self, name: str = "all") -> Embedding:
        emb = Embedding.load(embedding_dir(self.data_dir, self.cfg.key) / f"{name}.npz")
        if emb.scalars is None:  # fitted before scalar values were stored: read them from the cache
            groups = tuple({MEASURES[s].source for s in SCALARS})
            emb.scalars = np.vstack([
                np.column_stack([measure_values(self.store.load(int(t), groups), s)[:, 0] for s in SCALARS])
                for t in emb.track_ids]).astype(np.float32)
        return emb

    def load_model(self, name: str = "all"):
        return load_model(embedding_dir(self.data_dir, self.cfg.key) / f"{name}.model.pkl")

    def status(self) -> dict:
        s = self.library.stats(self.cfg.key)
        s["sources"] = len(self.sources())
        s["spaces"] = len(self.embeddings())
        return s
