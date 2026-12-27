"""On-disk cache of per-track features: one compressed .npz per track and configuration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import FeatureConfig
from .extract import TrackFeatures


class FeatureStore:
    def __init__(self, data_dir: str | Path, cfg: FeatureConfig):
        self.cfg = cfg
        self.root = Path(data_dir).expanduser() / "features" / cfg.key
        self.root.mkdir(parents=True, exist_ok=True)
        cfg_file = self.root / "config.json"
        if not cfg_file.exists():
            cfg_file.write_text(json.dumps(cfg.to_dict(), indent=2))

    def path(self, track_id: int) -> Path:
        # Shard into sub-directories so no single directory holds tens of thousands of files.
        return self.root / f"{track_id // 1000:04d}" / f"{track_id}.npz"

    def exists(self, track_id: int) -> bool:
        return self.path(track_id).exists()

    def newest(self, track_ids) -> int:
        """The date (ns) of the newest of these songs' files (0 if none)."""
        out = 0
        for t in track_ids:
            try:
                out = max(out, self.path(int(t)).stat().st_mtime_ns)
            except OSError:
                continue
        return out

    def size(self, track_id: int) -> int:
        """Bytes on the disk."""
        return self.path(track_id).stat().st_size if self.exists(track_id) else 0

    def delete(self, track_id: int) -> None:
        self.path(track_id).unlink(missing_ok=True)

    def save(self, track_id: int, feats: TrackFeatures) -> None:
        path = self.path(track_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            times=feats.times,
            durations=feats.durations,
            hits=feats.hits,
            meta=np.array(json.dumps({"duration": feats.duration, "tempo": feats.tempo,
                                      "segmentation": feats.segmentation, "ends": feats.ends,
                                      "frame_song": feats.frame_song, "scaling": feats.scaling})),
            **{f"g_{name}": value for name, value in feats.groups.items()},
        )
        tmp.replace(path)  # atomic: a crash never leaves a half-written file

    def frame_song(self, track_id: int) -> dict:
        """The song-wide values its per-frame analysis depends on ({} if not stored)."""
        try:
            with np.load(self.path(track_id)) as data:
                return dict(json.loads(str(data["meta"])).get("frame_song", {}))
        except (OSError, KeyError, ValueError):
            return {}

    def load(self, track_id: int, groups: tuple[str, ...] | None = None) -> TrackFeatures:
        with np.load(self.path(track_id)) as data:
            meta = json.loads(str(data["meta"]))
            meta["ends"] = tuple(meta.get("ends", (0, 0)))
            names = [k[2:] for k in data.files if k.startswith("g_")]
            if groups is not None:
                names = [n for n in names if n in groups]
            return TrackFeatures(
                times=data["times"],
                durations=data["durations"],
                hits=data["hits"] if "hits" in data.files else np.zeros(0, bool),
                groups={n: data[f"g_{n}"] for n in names},
                **meta,
            )
