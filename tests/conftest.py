"""Test session set-up: settings kept apart from the user's, and from other test processes.

The tests store their settings under the organisation `441hz-tests` and clear them freely. Pointing
`XDG_CONFIG_HOME` at a fresh temporary folder before Qt reads it gives every test process (each
pytest-xdist worker runs one) a settings store of its own, so parallel workers do not clear each
other's settings, and nothing is written under the user's ~/.config.
"""

import os
import shutil
import tempfile

_CONFIG = tempfile.mkdtemp(prefix="441hz-tests-config-")
os.environ["XDG_CONFIG_HOME"] = _CONFIG
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Run in parallel (pytest-xdist), each worker keeps to a couple of threads for its numerical libraries
# (BLAS, OpenMP, Numba: UMAP and the layouts would otherwise each start one a processor thread, and the
# workers would fight over the cores). Set before the libraries are imported.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "2")


# Workers for `-n auto`: about one a physical core (half the logical processors), at most 8. More gain
# nothing: the layout tests run together on one worker (about 20 s with their set-up), and every worker
# first builds its own test library (about 4.5 s). Measured on an i5-14600K (20 logical processors):
# 4 workers 34 s, 8 28 s, 12 27 s, 16 and 20 32 s.
MAX_WORKERS = 8


def pytest_xdist_auto_num_workers(config):
    return max(1, min(MAX_WORKERS, (os.cpu_count() or 2) // 2))


def pytest_unconfigure(config):
    shutil.rmtree(_CONFIG, ignore_errors=True)


# The test library (five synthetic songs, analysed, the space "all" fitted), built once per process: the
# test files share it (with pytest-xdist, once per worker). Imported here, after the settings above.
import pytest  # noqa: E402

from hz441 import Project  # noqa: E402
from hz441.embedding import STANDARD_SPACES  # noqa: E402

from helpers import song_files  # noqa: E402


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("lib")
    music = root / "music"
    music.mkdir()
    n = song_files(music)

    p = Project(root / "data")
    p.add_source(music)
    result = p.scan()
    assert result.added == n
    ok, err = p.extract(workers=2)
    assert (ok, err) == (n, 0)
    p.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=6, per_track=100)
    return p
