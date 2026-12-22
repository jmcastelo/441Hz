# Installing 441Hz

## Requirements

- **Python 3.12 or newer** (as librosa, numpy, scipy and scikit-learn require).
- **ffmpeg** on the `PATH`, to decode audio. Any format ffmpeg reads works: MP3, FLAC, WAV, Ogg,
  Opus, M4A/AAC, WMA, AIFF. Without ffmpeg, only the formats libsndfile reads (WAV, FLAC, Ogg,
  AIFF) can be analysed.
- **A GPU with Vulkan, Metal or Direct3D 12**, for the 3D view (it uses wgpu through pygfx). Any
  graphics card from the last ten years will do, including integrated ones. Without a Vulkan
  driver, wgpu falls back to OpenGL, which also works.
- Disk space for the analysis: roughly 0.4 MB per song (see [Where data is kept](#where-data-is-kept)).

It has been developed and tested on Linux (KDE Plasma, Wayland). Nothing in it is Linux-specific,
but other systems are untested.

Install ffmpeg with your system's package manager, for example:

```bash
sudo pacman -S ffmpeg        # Arch
sudo apt install ffmpeg      # Debian, Ubuntu
brew install ffmpeg          # macOS
```

## Install

From the project folder:

```bash
python -m venv .venv
.venv/bin/pip install -e .
```

This installs everything else: numpy, scipy, scikit-learn, threadpoolctl, librosa and numba
(audio analysis), soundfile and mutagen (audio files and tags), PySide6 (Qt), PySide6-QtAds
(docking panels), pyqtgraph (2D plots), pygfx and rendercanvas (3D), umap-learn, pacmap (with
faiss-cpu, about 70 MB) and openTSNE (3D layouts). PySide6 and
PySide6-QtAds are pinned to exact versions (see [Troubleshooting](#troubleshooting)), pygfx to
0.18.x (its API still changes).

This takes the newest versions of those libraries. To install exactly the ones 441Hz was last tested
with, listed in `constraints.txt` (if a new release breaks something, or for the same results on two
computers), add them as constraints:

```bash
.venv/bin/pip install -e . -c constraints.txt
```

For running the tests, install the development extra and run pytest:

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

The tests run in parallel, one process for about every physical core (at most 8), and each test is
stopped after 60 seconds (`HZ441_TEST_TIMEOUT` sets another limit). One file or one test can be run
alone, as `.venv/bin/python -m pytest tests/test_analysis.py` or
`.venv/bin/python -m pytest tests/test_analysis.py::test_key_paths`, and `-n 0` runs them in one
process.

The development extra also installs Ruff, a linter, which checks the code for undefined names,
unused imports and variables, and bug-prone patterns (its rules are in `pyproject.toml`; it does not
reformat):

```bash
.venv/bin/ruff check src tests
```

GitHub runs both every Monday on a clean machine, with Python 3.12 and 3.14 and the versions in
`constraints.txt` (`.github/workflows/tests.yml`); the badge at the top of the README shows the last
result. *Actions → Tests → Run workflow* runs them at once, with the newest libraries if asked, which
tells whether it is safe to upgrade. After upgrading, run the tests and write the new versions in
`constraints.txt`.

## Run

```bash
.venv/bin/441hz
```

(or `.venv/bin/python -m hz441`). On the first start you are asked for your music
folders; then continue with the [user guide](user-guide/getting-started.md#first-start).

## Where data is kept

Everything 441Hz computes is stored in one folder, by default
`~/.local/share/441hz` (or `$XDG_DATA_HOME/441hz`). To use another folder, set `HZ441_DATA`:

```bash
HZ441_DATA=/big/disk/441hz .venv/bin/441hz
```

The folder holds:

| Path | What |
|---|---|
| `library.sqlite` | the catalog: music folders, files, tags, analysis status |
| `features/<config>/` | one file of features per song (about 0.15 MB for a 4-minute song), in sub-folders of a thousand; `profiles.npz`, the song summaries of the Map |
| `embeddings/<config>/s<id>/` | the fitted spaces of each selection: coordinates of every segment, states, model (about 0.05 MB per song and space) |

There is one `<config>` for each version of the analysis that has been used; *Music → Remove old
analyses…* deletes the ones no longer in use.

Your music files are only read, never modified. Deleting the data folder resets 441Hz
completely; everything is recomputed on the next *Update library*. Window layout and other
preferences are kept separately by Qt (on Linux in `~/.config/441hz/441Hz.conf`).

## Troubleshooting

**Floating panels or drag-and-drop docking misbehave on Wayland.** The docking library has only
partial Wayland support. Run through XWayland instead:

```bash
QT_QPA_PLATFORM=xcb .venv/bin/441hz
```

**The first fit with a 3D layout takes a minute or more longer.** UMAP and PaCMAP compile their
code on first use (numba); the compiled code is cached, and later fits are much faster.

**"No audio decoded" or decode errors for some files.** These files are listed under the orange
*N failed…* button in the status bar, with the error. Check that ffmpeg can play them
(`ffplay file`); *Music → Retry failed files* tries again. A file that crashes the analysis
outright is listed the same way ("the analysis process crashed on this file"), and the other songs
are analysed as usual.

**Analysis starts with one song at a time.** librosa compiles parts of its code (numba) the first
time it runs and caches it on disk, next to librosa's files. Several processes writing that cache
at once can corrupt it, so songs are analysed one at a time until the first succeeds; then all
cores but one join in. If that first song crashes the analysis, the cache is assumed corrupt,
deleted and rebuilt (this needs write access to librosa's folder, as in a virtual environment).
If three songs crash before any succeeds, the update stops with "check the librosa and numba
installation": reinstall them (`.venv/bin/pip install --force-reinstall librosa numba`).

**Upgrading PySide6.** PySide6-QtAds is built against one exact PySide6 version, so both are
pinned together in `pyproject.toml`. Upgrade them together, to a pair published by
PySide6-QtAds.
