# Installing 441Hz

## Requirements

- **Python 3.12 or newer** (as librosa, numpy, scipy and scikit-learn require).
- **ffmpeg** on the `PATH`, to decode audio. Any format ffmpeg reads works: MP3, FLAC, WAV, Ogg,
  Opus, M4A/AAC, WMA, AIFF. Without ffmpeg, only the formats libsndfile reads (WAV, FLAC, Ogg,
  AIFF) can be analysed.
- **A GPU with Vulkan, Metal or Direct3D 12**, for the 3D view (it uses wgpu through pygfx). Any
  graphics card from the last ten years will do, including integrated ones. Without a Vulkan
  driver, wgpu falls back to OpenGL, which also works.
- Disk space for the analysis: roughly 2 MB per song (see [Where data is kept](#where-data-is-kept)).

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

### Separating songs into parts (optional)

441Hz can [separate songs](user-guide/parts.md) into drums, bass, voice and the rest and, with a graphics card, the rest into its [instruments](user-guide/parts.md#the-instruments). That needs one more library, and nothing asks for it until you use it. There are two ways, and the dialog of **Separate into parts…**, in *Music →
Library…*, finds what is there.

**On the processor**, ONNX Runtime (some 10 times faster than the music on a recent desktop computer, with 3.5 GB of memory for each song at once):

```bash
.venv/bin/pip install -e ".[parts]"
```

**On a graphics card**, PyTorch (some 100 times faster than the music; 30 times with the instruments, which ask for about 6 GB of the card's memory). It takes several gigabytes, and the build must be the one for your card: NVIDIA's cards use CUDA, AMD's use
ROCm, and [pytorch.org](https://pytorch.org/get-started/locally/) gives the command for each. It has been tried on an AMD card only (RX 9070 XT). It can go in 441Hz's own environment or, to keep that small, in another one, which needs
NumPy and soundfile too:

```bash
python -m venv ~/torch-env
~/torch-env/bin/pip install numpy soundfile
~/torch-env/bin/pip install torch            # with the options that pytorch.org gives for your card
```

Then, in the dialog, choose **Another Python…** and give it `~/torch-env/bin/python`.

The instruments need nothing else installed. Their network, MVSep Mega 53, is a file of 1.4 GB that the dialog downloads when you ask for them; its author offers it under the MIT licence, and does not say what it learnt from.

### Hearing chords (optional)

441Hz can [hear the chords](user-guide/chords.md) of your songs with one or two small networks, which **Hear the chords…**, in *Music → Library…*, downloads when you ask for them. The songs need not be separated.

- **Quick**, with BTC alone: nothing to install.
- **Better**, with Tsumugi too: PyTorch, installed as above for a graphics card, in 441Hz's own environment or in another one. If you separate songs on a card you have it already. Without a card, PyTorch's ordinary build runs it on the processor, some 20 times slower. The authors of Tsumugi allow its numbers to be used for
  non-commercial purposes only.

### Tests and linter

For running the tests, install the development extra and run pytest:

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

The tests run in parallel, one process for about every physical core (at most 16), and each test is
stopped after 60 seconds (`HZ441_TEST_TIMEOUT` sets another limit). Some of them play songs, at their real
speed, but nothing is heard: the tests set the environment variable `HZ441_SILENT`, which mutes the program
(`HZ441_SILENT= .venv/bin/python -m pytest` lets them be heard). One file or one test can be run alone, as
`.venv/bin/python -m pytest tests/test_analysis.py` or
`.venv/bin/python -m pytest tests/test_analysis.py::test_key_paths`, and `-n 0` runs them in one
process.

What the tests make once is kept in `.pytest_cache/441hz` for the next run: a small library of made-up songs, analysed, and the
sounds of made-up parts. It is made anew when the program changes, other than in its windows. The folder can be deleted at any time.

A test also fails for what would otherwise only be printed, or not be seen at all: an error in what a button, a signal or a timer calls, in a
job or in another thread; a warning of Qt; and a timer or a thread that still runs when the test has ended. A test that causes an error on
purpose takes the fixture `gone_wrong`, and one that makes Qt complain is marked `@pytest.mark.qt_warns("part of its words")`. A test that
takes longer than a second is marked `@pytest.mark.slow("why")`; the end of a run names those that are not. The rules are in `tests/watch.py`.

After a change, there is no need to wait for all of them (about a minute on a fast computer). This command tests what has changed since
the tests last passed, mostly in 3 to 10 seconds:

```bash
.venv/bin/python tests/changed.py
```

Each full run notes which lines of the program every test runs. For each changed line, the command runs the five tests that ran it and are
the most to the point: they run little else, and are quick. Tests that failed the last time come first, and changed tests run
themselves. In the end it says which of the changed lines no test runs. It also runs Ruff, and shows what ty, which checks names and
types, has to say that it did not say at the last commit. `--commit` tests everything that has changed since the last commit, `--list` only says which
tests it would run, and `--all-failures` goes on after a failure. As a few tests can miss what all of them would notice, a full run is still
needed before a commit.

Whether the tests would notice a mistake is seen by making some:

```bash
.venv/bin/python tests/plant.py
```

This plants small mistakes in the lines changed since the last commit, such as `<` for `<=` or a call left out, one at a time and only in
memory. For each one it runs the tests that run that line until one fails: first those written since the last commit, then the most to the point. It lists the mistakes that no test
noticed, which show where a test is missing. Many can be left: some change nothing, others are a matter of taste, such as the width of a line.
A file or one of its functions can be named (`tests/plant.py src/hz441/walk.py::Walk.stop`); `-n` says how many to try (60 if not given),
`--seed` tries others, `--no-numbers` leaves the numbers as they are, and `--by-hand` takes mistakes from a file of your own. It does not
work on Windows.

Closing the window is where the program has crashed most often, and only now and then. Before a milestone ends, this command opens and closes
it again and again for a minute (`--seconds`), at random moments, while something plays or loads and the computer has more to do than it
can:

```bash
.venv/bin/python tests/stress.py
```

It says what each crash, hang or error came after; `--seed` tries other moments. It makes the computer slow while it runs, and does not work on Windows.

The development extra also installs Ruff, a linter, which checks the code for undefined names,
unused imports and variables, and bug-prone patterns (its rules are in `pyproject.toml`; it does not
reformat):

```bash
.venv/bin/ruff check src tests
```

GitHub runs the tests and Ruff every Monday on a clean machine, with Python 3.12 and 3.14 and the versions in
`constraints.txt` (`.github/workflows/tests.yml`); the badge at the top of the README shows the last
result. *Actions → Tests → Run workflow* runs them at once, with the newest libraries if asked, which
tells whether it is safe to upgrade. After upgrading, run the tests and write the new versions in
`constraints.txt`.

## Run

```bash
.venv/bin/441hz
```

(or `.venv/bin/python -m hz441`). On the first start it asks where your music is
and which of it you want to explore. Continue with the [user guide](user-guide/getting-started.md#first-start).

## Where data is kept

Everything 441Hz computes is stored in one folder, by default
`~/.local/share/441hz` (or `$XDG_DATA_HOME/441hz`). To use another folder, set `HZ441_DATA`:

```bash
HZ441_DATA=/big/disk/441hz .venv/bin/441hz
```

The folder holds:

| Path | What |
|---|---|
| `library.sqlite` | the catalog: music folders, songs, their files and tags, analysis status |
| `library-before-sounds.sqlite` | only if you used 441Hz before December 2026: the catalog as it was before songs were known by their sound. You can delete it once your songs are all there |
| `features/<config>/` | one file of features per song (about 0.6 MB for a 4-minute song), in sub-folders of a thousand; `profiles.npz`, the song summaries of the Map |
| `embeddings/<config>/s<id>/` | the fitted spaces of each selection: coordinates of every segment, states, model (about 1.1 MB for a 4-minute song in the eight standard spaces) |
| `parts/v1/` | only for songs separated into parts: their sound and levels (about 10 MB for a 4-minute song, 15 MB with its instruments) |
| `chords/v1/` | only for songs whose chords have been heard: what the networks heard (about 0.3 MB for a 4-minute song) |
| `models/` | the networks, once downloaded: the one that separates (43 MB), the one for the instruments (1.4 GB), the two that hear chords (36 and 68 MB) |

There is one `<config>` for each version of the analysis that has been used; *Music → Remove old
analyses…* deletes the ones no longer in use. [Delete work…](user-guide/library.md#deleting-work), in *Music →
Library…*, deletes the parts or the chords of the songs you choose, the analysis of songs set aside, and the networks.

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
