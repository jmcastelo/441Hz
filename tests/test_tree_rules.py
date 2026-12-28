"""The tree of the Library window (`collection.rows`), whose rows are made as they are asked for, beside a plain way to say what is in
it. One tree at a time: `test_draft.py`."""

import re

import hypothesis.strategies as st
from hypothesis import given

import rules
from hz441.collection import Collection, on_the_way, rows
from hz441.library import Track
from hz441.music_files import under

names = st.sampled_from(["a", "B", "2 x", "10 x"])
files = st.lists(names, min_size=1, max_size=4).map(lambda parts: "/" + "/".join(parts) + ".mp3") | st.just("/one.mp3")
sources = st.lists(st.sampled_from(["/a", "/a/B", "/B", "/2 x/a", "/one.mp3"]), min_size=1, max_size=4, unique=True)


def every(rows_, around=""):
    """(key, row), from the top down."""
    for i, row in enumerate(rows_):
        assert row.at == i and row.key == f"{around}/{row.name}"
        yield row.key, row
        assert all(inside.around is row for inside in row.rows)
        yield from every(row.rows, row.key)


def natural(name: str) -> list:
    """2 before 10, and numbers before letters."""
    return [(0, int(x), "") if x.isdigit() else (1, 0, x.casefold()) for x in re.findall(r"\d+|\D+", name)]


@rules.tried(80)
@given(st.lists(st.sets(files, min_size=1, max_size=2), max_size=8), sources, st.booleans())
def test_by_folder(where, music, empty):
    """Each file is under its music folder, in the folders between them; one that is in none is nowhere. A music folder in another is
    a folder like any."""
    places, taken = {}, set()
    for n, those in enumerate(where, 1):
        places[n] = sorted(those - taken)               # (a file is of one song)
        taken |= those
    tree = rows("folder", Collection({n: Track(n, "", "", None, None) for n in places}, places, sources=music), places, empty)
    tops = [s for s in music if not any(s != o and under(s, o) for o in music)]
    listed = [(n, f) for n, those in places.items() for f in those if any(under(f, s) for s in tops)]

    found = [(row.song, key) for key, row in every(tree) if row.song is not None]
    assert sorted(found) == sorted((n, "/" + (f if f not in music else f[1:])) for n, f in listed)
    for _, row in every(tree):
        if row.song is None:
            inside = {n for n, f in listed if under(f, row.folder)}
            assert set(row.songs) == inside and len(row.songs) == len(inside) and (inside or (empty and row in tree))
            order = [(r.song is not None, natural(r.name)) for r in row.rows]
            assert order == sorted(order)
    assert [row.folder for row in tree if row.song is None] == \
        [s for s in tops if s not in taken and (empty or any(under(f, s) for _, f in listed))]


tags = st.tuples(st.sampled_from(["X", "The Y", None]), st.sampled_from(["One", "Two", None]), st.sampled_from(["Rock", "Rock; Pop", None]),
                 st.sampled_from([1985, 1999, None]))


@rules.tried(40)
@given(st.lists(tags, max_size=8), st.sampled_from(["artist", "album", "genre", "decade"]))
def test_by_tags(songs, view):
    tracks = {n: Track(n, f"/m/{n}", str(n), artist, album, genre, year) for n, (artist, album, genre, year) in enumerate(songs, 1)}
    tree = rows(view, Collection(tracks, {}), tracks)
    for _, row in every(tree):
        if row.song is None:                            # what a group says of its songs is what is found by opening it
            assert row.songs and set(row.songs) == {n for r in row.rows for n in r.songs} and len(set(row.songs)) == len(row.songs)
    assert {n for row in tree for n in row.songs} == set(tracks)


@rules.tried(40)
@given(st.lists(files, max_size=5))
def test_the_rows_around(keys):
    assert on_the_way(keys) == {"/".join(k.split("/")[:i]) for k in keys for i in range(1, k.count("/") + 2)}
