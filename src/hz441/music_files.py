"""Audio files on the disk: finding them, and their tags, read from the file or guessed from its folders and name. No Qt here."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from .config import AUDIO_EXTENSIONS


def iter_audio_files(roots: Iterable[str | Path]) -> Iterator[Path]:
    """The audio files under `roots`, in name order: the disk's own order differs from one computer to
    another, and new songs are numbered in the order they are found."""
    for root in roots:
        root = Path(root).expanduser()
        if root.is_file():
            if root.suffix.lower() in AUDIO_EXTENSIONS:
                yield root.resolve()
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()                 # in place: os.walk then follows this order
            for name in sorted(filenames):
                if Path(name).suffix.lower() in AUDIO_EXTENSIONS:
                    yield (Path(dirpath) / name).resolve()


def under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def root_of(path: Path, roots: list[Path]) -> Path | None:
    """The music folder `path` was found in (the deepest one, if nested)."""
    best = None
    for r in roots:
        base = r.parent if r.suffix and not r.is_dir() else r
        if (path == base or base in path.parents) and (best is None or len(base.parts) > len(best.parts)):
            best = base
    return best


def _leading_int(text: str | None) -> int | None:
    m = re.match(r"\s*(\d+)", text or "")
    return int(m.group(1)) if m else None


def read_tags(path: Path) -> dict:
    """title, artist, album, genre, year, tracknumber (None when missing) and duration (s)."""
    tags = dict.fromkeys(("title", "artist", "album", "genre", "year", "tracknumber", "duration"))
    try:
        import mutagen

        meta = mutagen.File(str(path), easy=True)
    except Exception:
        return tags
    if meta is None:
        return tags
    info = getattr(meta, "info", None)
    if info is not None and getattr(info, "length", None):
        tags["duration"] = float(info.length)
    if meta.tags is None:
        return tags

    def first(key: str) -> str | None:
        try:
            values = meta.tags.get(key)
        except Exception:  # some formats raise for keys they do not support
            return None
        return str(values[0]).strip() or None if values else None

    tags.update(title=first("title"), artist=first("artist"), album=first("album"), genre=first("genre"))
    year = re.match(r"\s*(\d{4})", first("date") or "")   # "1989", "1989-04-17", "20190112"
    tags["year"] = int(year.group(1)) if year else None
    tags["tracknumber"] = _leading_int(first("tracknumber"))   # "3/12" -> 3
    return tags


# --- tags from the path ------------------------------------------------------------

GUESSABLE = ("title", "artist", "album", "year", "tracknumber")
_DISC = re.compile(r"(?:cd|disc|disk)\s*\d+", re.IGNORECASE)          # "CD 2", "Disc1": not an album
_YEAR = re.compile(r"(?:1[89]|20)\d\d")
_TRACK = re.compile(r"(?:\d{1,2}[-.])?(\d{1,3})(?:\s*[-._)]\s*|\s+)(?=\S)")   # "04 - ", "05 ", "1-04 "
_YEAR_AROUND = re.compile(r"^[(\[]((?:1[89]|20)\d\d)[)\]]\s*|\s*[(\[]((?:1[89]|20)\d\d)[)\]]$")  # "(2009) X", "X (2018)"
_TRAILING_TRACK = re.compile(r"\s+-\s+(\d{1,3})$")                   # "Carmina Burana - 02"


# Tags that only stand in for a missing one: "Track 5", "Pista 05", "Unknown artist", "Untitled".
_PLACEHOLDER = re.compile(r"(?:(?:audio\s*)?track|pista|piste|titel|traccia|faixa|title|t[ií]tulo)\s*\d*"
                          r"|(?:unknown|desconocid[oa]|inconnu|unbekannt|untitled|sin t[ií]tulo)"
                          r"(?:\s+(?:artist|album|title|artista|[aá]lbum))?", re.IGNORECASE)


def _missing(value) -> bool:
    return value is None or (isinstance(value, str) and _PLACEHOLDER.fullmatch(value.strip()) is not None)


def _drop_prefix(text: str, prefix: str | None) -> str:
    """'Pixies - Debaser' without 'Pixies - ' (case-insensitive), else unchanged."""
    if prefix and text.lower().startswith(prefix.lower() + " - "):
        return text[len(prefix) + 3:].strip()
    return text


def path_tags(path: str | Path, root: str | Path | None = None) -> dict:
    """Tags read from a file's folders and name, for files that lack them. Only the folders below
    `root` (the music folder) are read; without it, the two folders above the file. Understood:

    - folders: `Artist/Album`, `Artist/Artist - Album`, `Artist/Artist - 1979 - Album`,
      `Artist/1979 - Album`, a disc folder (`CD 2`, `Disc 1`) below the album, or a single folder
      `Artist - Album` (or just `Artist`);
    - file names: `04 - Title`, `04 Title`, `1-04 Title`, `Artist - Title` (when the folders do not
      name the artist), `Artist - Album - 02`, each without what the folders already gave.

    Returns the tags found among title, artist, album, year and tracknumber."""
    path = Path(path)
    if root is not None and Path(root) in path.parents:
        folders = list(path.parent.relative_to(root).parts)
    else:
        folders = [p.name for p in (path.parent.parent, path.parent) if p.name]
    if folders and _DISC.fullmatch(folders[-1].strip()):
        folders = folders[:-1]
    out: dict = {}
    artist_dir = folders[-2].strip() if len(folders) >= 2 else None
    if folders:
        album_dir = folders[-1].strip()
        parts = [p.strip() for p in album_dir.split(" - ")]
        if len(parts) >= 3 and _YEAR.fullmatch(parts[1]):
            out.update(artist=parts[0], year=int(parts[1]), album=" - ".join(parts[2:]))
        elif len(parts) >= 2 and _YEAR.fullmatch(parts[0]):
            out.update(year=int(parts[0]), album=" - ".join(parts[1:]))
        elif len(parts) >= 2 and (artist_dir is None or parts[0].lower() == artist_dir.lower()):
            out.update(artist=parts[0], album=" - ".join(parts[1:]))
        elif artist_dir is None:
            out["artist"] = album_dir                 # a single folder: the artist's
        else:
            out["album"] = album_dir
        if "year" not in out and out.get("album") and (m := _YEAR_AROUND.search(out["album"])):
            out["year"] = int(m.group(1) or m.group(2))
            out["album"] = (out["album"][:m.start()] + out["album"][m.end():]).strip() or out["album"]
        if artist_dir and "artist" not in out:
            out["artist"] = artist_dir

    stem = path.stem.strip()
    if re.fullmatch(r"\d{1,3}", stem):
        return out | {"tracknumber": int(stem)}
    m = _TRACK.match(stem)
    if m:
        out["tracknumber"], stem = int(m.group(1)), stem[m.end():]
    if out.get("artist"):
        stem = _drop_prefix(stem, out["artist"])
    elif " - " in stem:
        artist, stem = (p.strip() for p in stem.split(" - ", 1))
        out["artist"] = artist
    rest = _drop_prefix(stem, out.get("album"))
    if re.fullmatch(r"\d{1,3}", rest):                 # "Album - 02": the title keeps the album
        out.setdefault("tracknumber", int(rest))
    else:
        stem = rest
    if "tracknumber" not in out:
        m = _TRACK.match(stem)
        if m:
            out["tracknumber"], stem = int(m.group(1)), stem[m.end():]
        elif m := _TRAILING_TRACK.search(stem):
            out["tracknumber"] = int(m.group(1))     # the title keeps it: "Carmina Burana - 02"
    stem = stem.strip(" -_.")
    if stem:
        out["title"] = stem
    return out


def fill_from_path(tags: dict, path: str | Path, root: str | Path | None = None) -> dict:
    """`tags` with its missing title, artist, album, year and track number (or placeholders such as
    "Track 5" and "Unknown artist") guessed from the path,
    and `guessed` naming those guessed ("" if none)."""
    found = path_tags(path, root)
    guessed = [k for k in GUESSABLE if _missing(tags.get(k)) and found.get(k) is not None]
    return tags | {k: found[k] for k in guessed} | {"guessed": ",".join(guessed)}


__all__ = ["fill_from_path", "iter_audio_files", "path_tags", "read_tags", "root_of", "under"]
