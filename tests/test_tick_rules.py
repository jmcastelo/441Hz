"""The ticks of songs and folders (`library.py`), and those that wait in the Library window (`collection.Draft`), after any number of
clicks. They keep only the folders whose tick is not that of the folder around them. Here they are compared with a plain way to say
the same: every folder has a tick, every song has one, and a click on a folder sets all of those in it.

With files that come and go as well: `test_look_rules.py`. One case at a time: `test_collection.py` and `test_draft.py`.
"""

import tempfile
from pathlib import Path

import hypothesis.strategies as st
from hypothesis import given

import rules
from hz441.collection import Collection, Draft
from hz441.library import Library
from hz441.music_files import under

FOLDERS = ("/m", "/m/x", "/m/x/deep", "/m/x/deep/er", "/m/xy", "/m/y")          # (one has a name that begins like another's)
SONGS = range(1, 6)
songs = st.lists(st.sets(st.sampled_from(FOLDERS), min_size=1, max_size=2), min_size=len(SONGS), max_size=len(SONGS))    # their folders
clicks = st.lists(st.tuples(st.sampled_from(FOLDERS) | st.sets(st.sampled_from(SONGS), min_size=1, max_size=3), st.booleans()), max_size=8)


class Plain:
    """Every folder and every song has its tick."""

    def __init__(self, places: dict[int, list[str]]):
        self.places = places
        self.folders, self.songs = dict.fromkeys(FOLDERS, False), dict.fromkeys(places, False)

    def click(self, what, on: bool) -> None:
        if isinstance(what, str):
            self.folders |= {f: on for f in FOLDERS if under(f, what)}
            what = [n for n, files in self.places.items() if any(under(p, what) for p in files)]
        self.songs |= {n: on for n in what}

    @property
    def inside(self) -> set[int]:
        return {n for n, on in self.songs.items() if on}


def library_of(folder: str, places: dict[int, list[str]]) -> Library:
    lib = Library(folder)
    with lib.db as db:
        db.execute("INSERT INTO sources (path, added) VALUES ('/m', 0)")
        for n, files in places.items():
            assert lib.add_song(files[0], {"title": str(n), "duration": 1.0}, chosen=False) == n
            db.executemany("INSERT INTO files (path, size, mtime, song, here) VALUES (?, 0, 0, ?, 1)", [(p, n) for p in files])
    return lib


def click(of, what, on: bool) -> None:
    if isinstance(what, str):
        of.choose_folder(what, on)
    else:
        of.choose(what, on)


def check(lib: Library, plain: Plain) -> None:
    assert {t.id for t in lib.tracks()} == plain.inside
    assert {f: lib.chosen_in(f) for f in FOLDERS} == plain.folders == {f: lib.chosen_in(f"{f}/new.flac") for f in FOLDERS}
    # only what differs from the folder around it is kept
    assert lib.choices() == {f: on for f, on in plain.folders.items() if on != plain.folders.get(str(Path(f).parent), False)}


def read(lib: Library) -> Collection:
    return Collection({t.id: t for t in lib.collection()}, lib.places(), lib.sources(), lib.choices())


@rules.tried(60)
@given(songs, clicks, clicks)
def test_any_clicks(where, before, waiting):
    places = {n: [f"{f}/{n}.flac" for f in sorted(folders)] for n, folders in zip(SONGS, where)}
    with tempfile.TemporaryDirectory(prefix="441hz-rules-") as folder:
        lib, plain, now = library_of(folder, places), Plain(places), Plain(places)
        for what, on in before:
            click(lib, what, on), plain.click(what, on), now.click(what, on)
            check(lib, plain)

        # Ticks that wait say what would come of them …
        draft = Draft(read(lib))
        for i, (what, on) in enumerate(waiting):
            click(draft, what, on), plain.click(what, on)
            if i % 3 == 2:
                draft.start(read(lib))                          # (the window reads the catalogue again now and then)
            assert draft.wanted == plain.inside and {f: draft.joins(f) for f in FOLDERS} == plain.folders
            assert draft.added == sorted(plain.inside - now.inside) and draft.aside == sorted(now.inside - plain.inside)
            differ = {f for f in FOLDERS if plain.folders[f] != now.folders[f]}
            assert draft.rules.items() <= plain.folders.items() and draft.rules.keys() <= differ and bool(draft.rules) == bool(differ)
            assert draft.waiting == (plain.inside != now.inside or bool(differ))
        check(lib, now)                                         # … and change nothing until they are applied.

        draft.apply(lib)
        check(lib, plain)
        draft.start(read(lib))
        assert not draft.waiting and draft.wanted == plain.inside
        lib.close()


@rules.tried(30)
@given(songs, clicks, clicks)
def test_clicks_taken_back(where, before, waiting):
    places = {n: [f"{f}/{n}.flac" for f in sorted(folders)] for n, folders in zip(SONGS, where)}
    with tempfile.TemporaryDirectory(prefix="441hz-rules-") as folder:
        lib, plain = library_of(folder, places), Plain(places)
        for what, on in before:
            click(lib, what, on), plain.click(what, on)
        draft = Draft(read(lib))
        for what, on in waiting:
            click(draft, what, on)
        draft.undo()
        assert not draft.waiting and draft.wanted == plain.inside
        draft.apply(lib)
        check(lib, plain)
        lib.close()
