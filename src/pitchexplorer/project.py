"""One entry point tying together the library, feature cache and embeddings.

    from pitchexplorer import Project
    p = Project()                       # ~/.local/share/pitchexplorer by default
    p.library.scan(["~/Music"])
    p.extract()
    emb = p.fit("all")
    emb = p.load_embedding("all")
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .config import FeatureConfig, default_data_dir
from .embedding.model import (Embedding, Progress, embed_tracks, embedding_dir, fit_model, fit_states,
                              list_embeddings, load_model, save_model, write_info)
from .features.batch import extract_library
from .features.store import FeatureStore
from .library import Library, Track


class Project:
    def __init__(self, data_dir: str | Path | None = None, cfg: FeatureConfig | None = None):
        self.data_dir = Path(data_dir).expanduser() if data_dir else default_data_dir()
        self.cfg = cfg or FeatureConfig()
        self.library = Library(self.data_dir)
        self.store = FeatureStore(self.data_dir, self.cfg)
        self._tracks: dict[int, Track] | None = None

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

    # --- pipeline ---------------------------------------------------------------------

    def scan(self, roots, prune: bool = False):
        result = self.library.scan(roots, prune=prune)
        self._tracks = None
        return result

    def extract(self, workers: int | None = None, limit: int | None = None, retry_errors: bool = False,
                progress: Callable | None = None) -> tuple[int, int]:
        return extract_library(self.library, self.cfg, workers=workers, limit=limit,
                               retry_errors=retry_errors, progress=progress)

    def fit(self, view: str = "all", name: str | None = None, n_components: int = 16,
            n_states: int = 64, per_track: int = 300, progress: Progress | None = None) -> Embedding:
        """Fit a shared space on every analysed track, embed them all, cluster states, save."""
        name = name or view
        ids = [t.id for t in self.library.analysed(self.cfg.key)]
        model = fit_model(self.store, ids, view=view, n_components=n_components,
                          per_track=per_track, progress=progress)
        emb = embed_tracks(model, self.store, ids, progress=progress)
        if n_states > 0:
            fit_states(emb, n_states=min(n_states, emb.n_segments))
        out = embedding_dir(self.data_dir, self.cfg.key)
        emb.save(out / f"{name}.npz")
        save_model(model, out / f"{name}.model.pkl")
        write_info(out / f"{name}.json", {
            "view": view, "tracks": len(emb.track_ids), "segments": emb.n_segments,
            "n_components": int(emb.coords.shape[1]), "n_states": n_states,
            "explained_variance_ratio": [round(float(v), 4) for v in emb.explained_variance_ratio],
        })
        return emb

    # --- results ----------------------------------------------------------------------

    def embeddings(self) -> list[str]:
        return list_embeddings(self.data_dir, self.cfg.key)

    def load_embedding(self, name: str = "all") -> Embedding:
        return Embedding.load(embedding_dir(self.data_dir, self.cfg.key) / f"{name}.npz")

    def load_model(self, name: str = "all"):
        return load_model(embedding_dir(self.data_dir, self.cfg.key) / f"{name}.model.pkl")
