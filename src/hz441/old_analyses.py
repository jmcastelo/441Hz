"""Analyses left behind: what other feature versions or parameters stored, to look over and delete.

Every set of extraction parameters has a cache of its own (`config.FeatureConfig.key`): a folder of
features, a folder of spaces fitted on them, and rows in the catalog. When the parameters change (a new
feature version, mostly) the library is analysed anew beside the old cache, which this version of the
program no longer reads. `find` lists those caches and `remove` deletes one. The cache in use is never
listed nor deleted, and only folders named like a key are looked at. No Qt here.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import FeatureConfig
from .library import Library

FOLDERS = ("features", "embeddings")
_KEY = re.compile(r"[0-9a-f]{10}")


@dataclass
class Analysis:
    key: str
    settings: dict = field(default_factory=dict)            # its parameters ({} if not recorded)
    songs: int = 0                                          # songs with features on the disk
    catalogued: int = 0                                     # songs the catalog has as analysed so
    spaces: list[str] = field(default_factory=list)         # "s<selection>/<name>"
    size: int = 0                                           # bytes
    newest: float = 0.0                                     # when its newest file was written

    def describe(self, current: FeatureConfig) -> str:
        """What tells it from the analysis in use: its version, and any other parameter that differs."""
        if not self.settings:
            return "unknown version"
        now = asdict(current)
        other = [f"{k} {v}" for k, v in self.settings.items() if k != "version" and now.get(k) != v]
        return ", ".join([f"version {self.settings.get('version', '?')}", *other])


def _folders(data_dir: Path, key: str) -> list[Path]:
    return [d for top in FOLDERS if (d := data_dir / top / key).is_dir() and not d.is_symlink()]


def measure(data_dir: str | Path, library: Library, key: str) -> Analysis:
    """One analysis: its parameters, songs, spaces and size."""
    data_dir = Path(data_dir)
    out = Analysis(key, catalogued=library.count_analysed(key))
    try:
        out.settings = dict(json.loads((data_dir / "features" / key / "config.json").read_text()))
    except (OSError, ValueError, TypeError):
        pass
    for folder in _folders(data_dir, key):
        for f in folder.rglob("*"):
            if f.is_symlink() or not f.is_file():
                continue
            info = f.stat()
            out.size += info.st_size
            out.newest = max(out.newest, info.st_mtime)
            if f.suffix == ".npz" and not f.name.endswith(".tmp.npz"):
                if folder.parent.name == "embeddings":
                    out.spaces.append(f.relative_to(folder).with_suffix("").as_posix())
                elif f.stem.isdigit():
                    out.songs += 1
    out.spaces.sort()
    return out


def find(data_dir: str | Path, library: Library, current: str) -> list[Analysis]:
    """Every analysis but the one in use, the latest written first."""
    data_dir = Path(data_dir)
    keys = {d.name for top in FOLDERS if (data_dir / top).is_dir() for d in (data_dir / top).iterdir()
            if d.is_dir() and not d.is_symlink()}
    keys |= set(library.analysis_keys())
    found = [measure(data_dir, library, k) for k in keys if _KEY.fullmatch(k) and k != current]
    return sorted(found, key=lambda a: (-a.newest, a.key))


def remove(data_dir: str | Path, library: Library, key: str, current: str) -> None:
    """Delete an analysis: its features, its spaces and its rows in the catalog (last, so that one
    interrupted half-way is still listed)."""
    if key == current or not _KEY.fullmatch(key):
        raise ValueError(f"not an old analysis: {key!r}")
    for folder in _folders(Path(data_dir), key):
        shutil.rmtree(folder)
    library.forget_analysis(key)


def size_text(n: float) -> str:
    """Bytes for people: "93 MB", "2.4 GB"."""
    for unit in ("bytes", "KB", "MB"):
        if n < 999.5:
            return f"{n:.0f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"
