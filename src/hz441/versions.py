"""The versions of the libraries that analyse the songs, recorded with each analysis.

The feature cache's key covers our own parameters, not the libraries that compute them. Another
librosa can place a song's beats elsewhere or measure its sound a little differently, so songs
analysed with different ones are not strictly comparable. Every song's analysis therefore records what
it was made with (`library.features.versions`), and the window says when they differ from what is
installed (`Project.other_versions`), leaving it to the user to analyse those songs again.

Only librosa's version is compared (`WATCHED`): it holds the algorithms (beat tracking, onsets,
tuning, the transforms and their defaults). The others do its arithmetic or decode the audio; they are
recorded so that a difference can be traced, but their frequent releases raise no notice. No Qt here.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from importlib import metadata

WATCHED = "librosa"
PACKAGES = (WATCHED, "numba", "numpy", "scipy", "soundfile", "soxr")


@lru_cache(maxsize=1)
def installed() -> dict[str, str]:
    """{library: version} of what analyses songs here, with ffmpeg when it is the decoder."""
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    try:
        first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10).stdout.split()
        out["ffmpeg"] = first[first.index("version") + 1]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return out


@lru_cache(maxsize=1)
def installation_times() -> dict[str, float]:
    """{library: when its installed version was put here}, for those that can tell."""
    out = {}
    for name in PACKAGES:
        try:
            dist = metadata.distribution(name)
            record = next(f for f in dist.files or () if f.name == "METADATA")
            # ctime, not mtime: installers may keep a file's own date, or link it from their cache.
            out[name] = dist.locate_file(record).stat().st_ctime
        except (metadata.PackageNotFoundError, StopIteration, OSError):
            continue
    return out


def installed_before(when: float) -> dict[str, str]:
    """The versions an analysis made at `when` must have used: of the libraries not installed anew since."""
    times = installation_times()
    return {name: v for name, v in installed().items() if times.get(name, float("inf")) < when}
