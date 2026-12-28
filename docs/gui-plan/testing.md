[Development notes (GUI plan)](index.md) › Testing

# Testing

This page is for whoever changes 441Hz. It says how to run the tests, what makes one fail, and which kind to write for what.

The tests are there to notice mistakes, and to say where they are. Most take a few hundredths of a second, so that the ones that matter can be run after every change. How they came to be as they are, with the measurements, is told in [M55](m55.md).

For running them, install the development extra once:

```bash
.venv/bin/pip install -e ".[dev]"
```

## Three rings

| When | Command | Takes |
|---|---|---|
| After each change | `.venv/bin/python tests/changed.py` | 3 to 10 s |
| When a piece of work is done | `.venv/bin/python tests/plant.py` | about a minute |
| Before a commit | `.venv/bin/python -m pytest` and `.venv/bin/ruff check src tests` | about a minute |

Two more are for what goes wrong only now and then:

| When | Command | Takes |
|---|---|---|
| After a change in what the [rules](#rules-tried-on-many-examples) are about, and every week on GitHub | `HZ441_RULES=10 .venv/bin/python -m pytest -m rule` | half a minute |
| Before a milestone ends | `.venv/bin/python tests/stress.py` | a minute |

The times are those of a computer with 14 cores.

### What has changed

`tests/changed.py` tests what has changed since the tests last passed. Each full run notes which lines of the program every test runs. For each changed line, the command runs the five tests that ran it and are the most to the point: they run little else, and are quick. Tests that failed the last time come first, and changed tests run themselves.

In the end it says which of the changed lines no test runs. It also runs Ruff, a linter, and shows what ty, which checks names and types, has to say that it did not say at the last commit.

- `--commit` tests everything that has changed since the last commit;
- `--list` only says which tests it would run;
- `--all-failures` goes on after a failure.

Five tests notice about nine in ten of the mistakes that all of them would. The full run is for the rest.

### Planted mistakes

A test that passes may still notice nothing. `tests/plant.py` finds out: it plants small mistakes in the lines changed since the last commit, such as `<` for `<=` or a call left out, one at a time and only in memory. For each one it runs the tests that run that line until one fails: first those written since the last commit, then the most to the point. It lists the mistakes that no test noticed.

Many of those can be left. Some change nothing, others are a matter of taste, such as the width of a line. The others show where a test is missing.

- A file, or a function in it, can be named: `tests/plant.py src/hz441/walk.py::Walk.stop`;
- `-n` says how many to try (60 if not given), and `--seed` tries others;
- `--no-numbers` leaves the numbers as they are;
- `--by-hand` takes mistakes from a file of your own.

It gives each mistake only 8 s of tests, so one that is "not noticed" may still be noticed by a slower test. It does not work on Windows.

### Everything

The tests run in parallel, one process for about every physical core (at most 16). One file or one test can be run alone, as `.venv/bin/python -m pytest tests/test_analysis.py` or `.venv/bin/python -m pytest tests/test_analysis.py::test_key_paths`, and `-n 0` runs them in one process.

Some tests play songs, at their real speed, but nothing is heard: they set the environment variable `HZ441_SILENT`, which mutes the program (`HZ441_SILENT= .venv/bin/python -m pytest` lets them be heard).

What the tests make once is kept in `.pytest_cache/441hz` for the next run: a small library of made-up songs, analysed, and the sounds of made-up parts. It is made anew when the program changes, other than in its windows. The folder can be deleted at any time.

### Closing the window

This is where the program has crashed most often, and only now and then. `tests/stress.py` opens and closes the window again and again for a minute (`--seconds`), at random moments, while something plays or loads and the computer has more to do than it can. It says what each crash, hang or error came after; `--seed` tries other moments. It makes the computer slow while it runs, and does not work on Windows.

### Every week

GitHub runs all the tests, Ruff and a long run of the rules every Monday on a clean machine, with Python 3.12 and 3.14 and the versions in `constraints.txt` (`.github/workflows/tests.yml`). The badge at the top of the README shows the last result. *Actions → Tests → Run workflow* runs them at once, with the newest libraries if asked, which tells whether it is safe to upgrade. After upgrading, run the tests and write the new versions in `constraints.txt`.

## What makes a test fail

Apart from what it checks itself, a test fails for what would otherwise only be printed, or not be seen at all (`tests/watch.py`):

- an error in what a button, a signal or a timer calls, in a job or in another thread. A test that causes one on purpose takes the fixture `gone_wrong`, looks at the errors in it and clears them;
- a warning of Qt. A test that makes Qt complain is marked `@pytest.mark.qt_warns("part of its words")`;
- a timer or a thread that still runs when the test has ended. A test that makes an `AppState` ends with its `shutdown()`;
- 60 seconds without an end. `HZ441_TEST_TIMEOUT` sets another limit.

A test that takes longer than a second is marked `@pytest.mark.slow("why")`. One that is not still passes, but the end of the run names it.

Python deletes nothing that is left in circles while a test runs, and everything after it, in the main thread. The program goes by a like rule (`gui/rubbish.py`), as an object of Qt that is deleted in another thread can crash it.

## Which kind of test for what

| What it is about | Kind | For example |
|---|---|---|
| One case that matters, and every fault that was ever found | told by hand, with names that say what happens | `test_look.py` |
| Logic without a window that has many cases | a rule, tried on many examples | `test_look_rules.py` |
| A fast way to work something out | the same beside a slow and plain way | `test_line_rules.py` |
| A search for the best | all there could be, in a small made-up world | `test_routes.py` |
| A group of controls | that widget alone, without the window around it | `test_walk_controls.py` |
| Anything that can be clicked in a picture | a real click of the mouse (`click_track` in `helpers.py`) | `test_song_rows.py` |
| A picture | painted twice with one thing changed, and what differs must lie where it should | `test_harmony_meter.py` |
| Closing, threads and processes | the whole program, in a process of its own | `test_rubbish.py`, `test_closing.py` |

Some habits have proved their worth:

- **An expected value never comes from the program's own output.** It is worked out by hand, by a slower and plainer way, or from a rule that must hold.
- **One subject for each test**, so that a failure says where the mistake is.
- **A test of a fault is first seen to fail**, with the program as it was.
- **Every measurement includes a run without a mistake.** Twice, results with planted mistakes were wrong, and only such a run showed it.
- **Songs are made up, short, and kept** (`helpers.py`, `kept.py`, `music_folder.py`). A window takes half a second to open, so what can be tested without one is.
- **No test tells whether a feature is what was wanted.** Only showing it early does.

## Rules, tried on many examples

Some logic has more cases than anybody would write down. The look at the music folders is the clearest one: files are moved, copied, exchanged, retagged and deleted, folders and songs are ticked, and all of it can happen between two looks. For such logic a test can state a **rule**, something that must hold whatever happened, and [Hypothesis](https://hypothesis.readthedocs.io/) makes up the examples. When one breaks the rule, it looks for the simplest that does, and shows that.

```python
@rules.tried(100)
@given(beats_of(st.booleans(), 24))
def test_pauses_are_filled_and_what_is_short_goes(on):
    ...
```

`rules.tried(100)` (`tests/rules.py`) says how many examples the rule has in a normal run. They are always the same ones, so a test never fails for what nobody has changed. With `HZ441_RULES=10`, each rule is tried on a hundred times as many, new ones each time, in ten parts that run at the same time.

| File | What must hold |
|---|---|
| `test_look_rules.py` | after any story of files and ticks, every song of the library is known by its sound and there only once, none with work is lost, none joins or leaves for no reason, and a second look finds nothing to do |
| `test_tick_rules.py` | the ticks of songs and folders, and those that wait in the Library window, do what they would if every folder and song simply had a tick of its own |
| `test_tree_rules.py` | the tree of the Library window, whose rows are made only when they are looked at, holds each song where its file or its tags say |
| `test_line_rules.py` | who leads, the solos and what comes back are the same as in a slow and plain way to work them out |

**What a long run finds is written down as a test by hand.** The few examples of a normal run would most likely miss it: of the six faults in the look that the rules found, a normal run showed none.

A rule has to be tried on examples that matter. Beats that are on or off at random hardly ever stay on for sixteen, which is the shortest solo; so the examples are made of stretches, and not of beats. Whether they matter is seen by planting mistakes.

Sources: Hypothesis (MacIver et al. 2019); tests judged by planted mistakes (DeMillo, Lipton & Sayward 1978).

---

← [Stack and architecture](stack-and-architecture.md) · [Contents](index.md) · [M1 – Explore the space (done)](m01.md) →
