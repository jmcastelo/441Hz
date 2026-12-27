"""A song's fingerprint: its coded sound, without its tags. By it a file is known again after it was moved, renamed or given
other tags (`look.py`).

ffmpeg hands over the file's sound packet by packet as it is stored, without decoding it, with a hash of each. The fingerprint
is a hash of these hashes, **without that of the last packet**: some MP3s have lyrics after the sound, which ffmpeg takes for a
last packet, and the tags that follow would change it. (Seen in 9 of 321 MP3s.)

It tells the same file from another, not the same music: another coding of one recording has another fingerprint. Another
version of ffmpeg might cut the sound into other packets, so whoever keeps a fingerprint keeps its `maker` too. No Qt here.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

from .versions import installed

AT_ONCE = min(8, os.cpu_count() or 1)
BATCH = 64              # files whose fingerprints are given together
PATIENCE = 600          # seconds for one file, on the slowest of disks
HASH = 5                # the packet's hash among the fields of its line. Not the last one: a volume note stored beside the
                        # sound adds more fields after it, with a hash of its own
_MD5 = re.compile(r"[0-9a-f]{32}")


def maker() -> str:
    """What makes the fingerprints here: ffmpeg's version, "" if there is none."""
    return installed().get("ffmpeg", "")


def packets(path: str | Path) -> list[str]:
    """The hash of each packet of a file's sound, in order; none if it cannot be read."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-c", "copy", "-f", "framemd5", "-"]
    try:
        out = subprocess.run(command, capture_output=True, timeout=PATIENCE).stdout.decode("ascii", "replace")
    except (OSError, subprocess.SubprocessError):
        return []
    lines = [line.split(",") for line in out.splitlines() if line and not line.startswith("#")]
    found = [fields[HASH].strip() for fields in lines if len(fields) > HASH]
    return found if all(_MD5.fullmatch(h) for h in found) else []


def of_packets(hashes: Sequence[str]) -> str:
    """The fingerprint of a file with these packets, "" if there are none."""
    return hashlib.sha256("".join(hashes[:-1] or hashes).encode()).hexdigest() if hashes else ""


def fingerprint(path: str | Path) -> str:
    """A file's fingerprint, or "" if it has no sound that ffmpeg can read."""
    return of_packets(packets(path))


def fingerprints(paths: Iterable[str]) -> Iterator[list[tuple[str, str]]]:
    """(path, fingerprint) of each file, a batch at a time and in their order. Several files are read at once."""
    pool = ThreadPoolExecutor(AT_ONCE, thread_name_prefix="fingerprint")
    try:
        for batch in batched(paths, BATCH):
            yield list(zip(batch, pool.map(fingerprint, batch)))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


__all__ = ["fingerprint", "fingerprints", "maker", "of_packets", "packets"]
