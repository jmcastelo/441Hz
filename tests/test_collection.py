"""The collection, which is every song in the music folders, and the library, which is what was ticked of it (`library.py`,
`look.py`). What happens to the files of songs that are in the library: `test_look.py`."""

import dataclasses
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from hz441 import Project, fingerprint, look
from hz441.library import Library
from music_folder import Music, tag, write


class Collection:
    """A music folder with songs in the folders `x` (a, b), `x/deep` (c) and `y` (d), only listed."""

    def __init__(self, folder: Path, chosen: bool = False):
        self.folder = folder / "music"
        for i, name in enumerate(("x/a", "x/b", "x/deep/c", "y/d")):
            tag(write(self.folder / f"{name}.flac", i, 1.0 + 0.2 * i), title=f"Song {name[-1]}")
        self.library = Library(folder / "data")
        self.library.add_source(self.folder, chosen=chosen)
        self.look()

    def look(self):
        return self.library.scan_sources()

    def ids(self, *names: str) -> list[int]:
        """By title."""
        songs = {t.title.removeprefix("Song "): t.id for t in self.library.collection()}
        return [songs[n] for n in names]

    @property
    def inside(self) -> str:
        """The titles of what is in the library, as "ab"."""
        return "".join(sorted(t.title.removeprefix("Song ") for t in self.library.tracks()))

    def move(self, a: str, b: str) -> None:
        (self.folder / b).parent.mkdir(parents=True, exist_ok=True)
        (self.folder / a).rename(self.folder / b)


@pytest.fixture
def some(tmp_path):
    c = Collection(tmp_path)
    yield c
    c.library.close()


@pytest.fixture
def every(tmp_path):
    """The same, all of it ticked at its music folder."""
    c = Collection(tmp_path, chosen=True)
    yield c
    c.library.close()


@pytest.fixture
def made(monkeypatch):
    """The files that fingerprints are made of."""
    made, real = [], fingerprint.fingerprint
    monkeypatch.setattr(fingerprint, "fingerprint", lambda path: (made.append(Path(path).name), real(path))[1])
    return made


class TestListing:
    def test_a_collection_is_listed_without_its_sound(self, tmp_path, made):
        c = Collection(tmp_path)
        assert c.inside == "" and not made and c.library.pending("key") == []
        assert [(t.title, t.found, t.chosen, t.sound) for t in c.library.collection()] == [(f"Song {n}", True, False, None) for n in "abcd"]
        assert c.library.stats("key") == {"tracks": 0, "ok": 0, "error": 0, "pending": 0, "lost": 0}
        write(c.folder / "x" / "new.flac", 9)
        result = c.look()
        assert (result.listed, result.added, result.unchanged) == (1, 0, 4) and result.changed and not made
        c.library.close()

    def test_new_tags(self, some, made):
        tag(some.folder / "x" / "a.flac", title="Song z")
        before = some.ids("a")
        result = some.look()
        assert some.ids("z") == before and not made and result.retagged == 0 and result.listed == 0

    def test_moved(self, some, made):
        """Known by its size and date."""
        before = some.ids("a")
        some.move("x/a.flac", "y/other.flac")
        assert some.look().listed == 0 and some.ids("a") == before and len(some.library.collection()) == 4 and not made


class TestTicks:
    def test_of_songs(self, some, made):
        some.library.choose(some.ids("a", "d"))
        assert some.inside == "ad" and [t.title for t in some.library.pending("key")] == ["Song a", "Song d"]
        some.look()
        assert sorted(made) == ["a.flac", "d.flac"]             # and only now
        some.look()
        assert len(made) == 2 and all(t.sound for t in some.library.tracks())
        some.library.choose(some.ids("a"), False)
        assert some.inside == "d" and len(some.library.collection()) == 4

    def test_of_a_folder(self, some):
        """All that is in it, and what comes to it."""
        some.library.choose_folder(some.folder / "x")
        assert some.inside == "abc" and some.library.choices() == {str(some.folder / "x"): True}
        tag(write(some.folder / "x" / "deep" / "e.flac", 9), title="Song e")
        tag(write(some.folder / "y" / "f.flac", 10), title="Song f")
        result = some.look()
        assert some.inside == "abce" and (result.added, result.listed) == (1, 1)

    def test_the_inner_one_counts(self, every):
        lib, x = every.library, every.folder / "x"
        lib.choose_folder(x, False)
        lib.choose_folder(x / "deep")
        assert every.inside == "cd"
        for i, place in enumerate((".", "x", "x/deep", "x/deep/er", "z")):
            tag(write(every.folder / place / f"{i}.flac", 10 + i), title=f"Song {i}")
        every.look()
        assert every.inside == "0234cd"
        lib.choose_folder(x, False)                             # the outer one again: what it says goes for all inside
        assert every.inside == "04d" and lib.choices() == {str(every.folder): True, str(x): False}
        lib.choose_folder(every.folder)
        assert every.inside == "01234abcd" and lib.choices() == {str(every.folder): True}

    def test_a_folder_that_says_what_the_one_around_it_does(self, every):
        every.library.choose_folder(every.folder / "x")
        every.library.choose_folder(every.folder / "y" / "nothing here")
        assert every.library.choices() == {str(every.folder): True}

    def test_a_name_that_begins_like_another(self, some):
        write(some.folder / "x and more" / "e.flac", 9)
        some.look()
        some.library.choose_folder(some.folder / "x")
        assert some.inside == "abc"


class TestTickedAndMovedBeforeTheLook:
    def test_it_has_its_fingerprint_at_once(self, some):
        """In a folder that has no tick, where files are only listed."""
        some.library.choose(a := some.ids("a"))
        some.move("x/a.flac", "y/z.flac")
        some.look()
        assert [(t.id, t.path, bool(t.sound)) for t in some.library.tracks()] == [(a[0], str(some.folder / "y" / "z.flac"), True)]

    def test_or_when_it_has_been_written(self, some, monkeypatch):
        """A file that is still being written has the sound of nothing."""
        some.library.choose(a := some.ids("a"))
        file = some.folder / "x" / "a.flac"
        whole = file.read_bytes()
        file.write_bytes(whole[:20000])
        with monkeypatch.context() as m:
            real, n = look._stamp, iter(range(10**6))
            m.setattr(look, "_stamp", lambda p: (next(n), 0.0) if str(p) == str(file) else real(p))
            assert some.look().waiting == 1
        assert some.library.tracks()[0].sound is None
        file.write_bytes(whole)
        some.look()
        assert [(t.id, t.title, t.sound) for t in some.library.tracks()] == [(a[0], "Song a", fingerprint.fingerprint(file))]

    def test_over_another_that_was_only_listed(self, some):
        some.library.choose(a := some.ids("a"))
        (some.folder / "x" / "a.flac").replace(some.folder / "x" / "b.flac")
        some.look()
        assert [(t.id, t.title, t.found) for t in some.library.tracks()] == [(a[0], "Song a", True)]
        assert [t.title for t in some.library.collection() if t.found] == ["Song a", "Song c", "Song d"]

    def test_another_song_in_its_place_is_not_it(self, some):
        """What was ticked is not found, and does not become the other one at the next look."""
        some.library.choose(some.ids("a"))
        some.move("x/a.flac", "../away.flac")
        tag(write(some.folder / "x" / "a.flac", 9, 3.0), title="Another")
        for _ in range(2):
            some.look()
            assert [(t.title, t.found) for t in some.library.tracks()] == [("Another", True), ("Song a", False)]


class TestTheDiskNeverChangesAChoice:
    @pytest.mark.parametrize("to", ["x/again.flac", "y/again.flac", "new/again.flac"])
    def test_of_a_song_in_the_library(self, some, to):
        some.library.choose(a := some.ids("a"))
        some.look()
        some.move("x/a.flac", to)
        result = some.look()
        assert result.moved == 1 and (result.added, result.listed, result.lost) == (0, 0, []) and some.inside == "a"
        assert some.ids("a") == a and len(some.library.collection()) == 4

    @pytest.mark.parametrize("to", ["x/again.flac", "y/again.flac"])
    def test_of_a_song_set_aside(self, every, to):
        every.library.choose(a := every.ids("a"), False)
        every.move("x/a.flac", to)
        result = every.look()
        assert every.inside == "bcd" and every.ids("a") == a and result.added == 0

    def test_of_two_songs_set_aside_one_in_the_place_of_the_other(self, some):
        both = some.ids("a", "b")
        some.library.choose(both), some.look(), some.library.choose(both, False)
        (some.folder / "x" / "b.flac").replace(some.folder / "x" / "a.flac")
        result = some.look()
        assert some.inside == "" and result.added == 0
        assert [t.path for t in some.library.collection() if t.id == both[1]] == [str(some.folder / "x" / "a.flac")]

    @pytest.mark.parametrize("known", [False, True])
    def test_but_a_song_that_was_only_listed_joins_in_a_folder_that_is_ticked(self, some, known):
        some.library.choose_folder(some.folder / "y")
        if known:                                               # whether it has a fingerprint or not
            some.library.choose(some.ids("a")), some.look(), some.library.choose(some.ids("a"), False)
        some.move("x/a.flac", "y/a.flac")
        result = some.look()
        assert some.inside == "ad" and result.added == 1 and len(some.library.collection()) == 4

    def test_of_two_that_take_the_place_of_songs_in_one_look(self, every):
        """The second goes by what the first one's was before, and not by the tick that it has just got."""
        every.library.choose_folder(every.folder / "y", False)
        shutil.copy2(every.folder / "y" / "d.flac", every.folder / "x" / "a.flac")
        tag(write(every.folder / "y" / "d.flac", 9, 3.0), title="Song e")
        every.look()
        assert every.inside == "abcd" and [t.title for t in every.library.lost()] == ["Song a"]

    @pytest.mark.parametrize("chosen", [False, True])
    def test_what_takes_the_place_of_a_song_is_chosen_as_that_was(self, tmp_path, chosen):
        c = Collection(tmp_path, chosen=not chosen)             # against what the folder says
        c.library.choose(c.ids("a", "b"))
        c.look()
        c.library.choose(c.ids("a"), chosen)
        old = c.ids("a")
        tag(write(c.folder / "x" / "a.flac", 9), title="Song n")
        result = c.look()
        assert ("n" in c.inside) == chosen and result.added == chosen and result.listed == (not chosen)
        assert not next(t for t in c.library.collection() if t.id == old[0]).found
        c.library.close()


class TestCopies:
    """Of which one is in the library and the other was only listed."""

    def test_serves_when_the_song_is_gone(self, some, made):
        lib = some.library
        lib.choose(a := some.ids("a"))
        some.look()
        shutil.copy2(some.folder / "x" / "a.flac", some.folder / "y" / "copy.flac")
        assert some.look().listed == 1 and made == ["a.flac"]
        (some.folder / "x" / "a.flac").unlink()
        result = some.look()
        assert made == ["a.flac", "copy.flac"]                  # it alone is as long, and has its title
        assert result.moved == 1 and result.lost == [] and some.ids("a") == a and some.inside == "a"
        assert lib.tracks()[0].path == str(some.folder / "y" / "copy.flac") and len(lib.collection()) == 4

    def test_a_file_as_long_with_another_sound(self, some, made):
        lib = some.library
        tag(write(some.folder / "y" / "e.flac", 11, 1.0), title="SONG A")
        tag(write(some.folder / "y" / "f.flac", 12, 1.0), title="Song f")       # as long, and called otherwise: not asked
        tag(write(some.folder / "y" / "g.flac", 13, 2.0), title="Song a")       # longer: not asked
        tag(write(some.folder / "z" / "a.flac", 14, 1.0), title="Song h")       # of the same file name
        a = next(t.id for t in lib.collection() if t.path.endswith("x/a.flac"))
        lib.choose([a])
        some.look()
        (some.folder / "x" / "a.flac").unlink()
        assert some.look().lost == [lib.tracks()[0].id] and made == ["a.flac", "e.flac", "a.flac"]
        some.look()
        assert len(made) == 3 and len(lib.collection()) == 8    # asked once

    def test_a_file_that_was_renamed_is_asked_first(self, some, made):
        """It has the size and the date it had."""
        for i in range(3):
            tag(write(some.folder / "y" / f"as long {i}.flac", 11 + i, 1.0), title="Song a")
        some.library.choose(some.ids("a"))
        some.look()
        some.move("x/a.flac", "y/z.flac")
        assert some.look().moved == 1 and made == ["a.flac", "z.flac"]

    def test_ticked_it_is_the_same_song(self, some):
        lib = some.library
        lib.choose(a := some.ids("a"))
        some.look()
        shutil.copy2(some.folder / "x" / "a.flac", some.folder / "y" / "copy.flac")
        some.look()
        lib.choose_folder(some.folder / "y")
        hand = lib.add_selection("by hand", "manual", track_ids=[t.id for t in lib.tracks() if t.path.endswith("copy.flac")])
        assert len(lib.tracks()) == 3
        assert not some.look().changed and some.inside == "ad" and lib.selection_track_ids(hand) == a
        assert len(lib.collection()) == 4 and {str(some.folder / p) for p in ("x/a.flac", "y/copy.flac")} <= lib.paths()

    def test_ticked_and_changed_before_the_look(self, some):
        """Both were ticked, and one got other tags."""
        lib = some.library
        shutil.copy2(some.folder / "x" / "a.flac", some.folder / "y" / "copy.flac")
        some.look()
        a, copy = [t.id for t in lib.collection() if t.title == "Song a"]
        lib.choose([a, copy])
        tag(some.folder / "x" / "a.flac", title="Better")
        some.look()
        assert len(lib.tracks()) == 1 and len(lib.places()[lib.tracks()[0].id]) == 2 and len(lib.collection()) == 4
        tag(some.folder / "x" / "a.flac", title="Better still"), tag(some.folder / "y" / "copy.flac", title="Better still")
        assert some.look().retagged == 1 and [t.title for t in lib.tracks()] == ["Better still"]

    def test_the_one_with_work_stays(self, some):
        lib = some.library
        shutil.copy2(some.folder / "x" / "a.flac", some.folder / "y" / "copy.flac")
        some.look()
        one, copy = sorted(t.id for t in lib.collection() if t.title == "Song a")
        lib.record_features(copy, "key", status="ok")
        lib.choose([one, copy])
        some.look()
        assert [t.id for t in lib.tracks()] == [copy]

    def test_two_that_both_have_work_stay_two(self, some):
        """From before songs were known by their sound."""
        lib = some.library
        shutil.copy2(some.folder / "x" / "a.flac", some.folder / "y" / "copy.flac")
        some.look()
        both = [t.id for t in lib.collection() if t.title == "Song a"]
        for t in both:
            lib.record_features(t, "key", status="ok")
        lib.choose(both)
        some.look()
        assert len(both) == 2 and sorted(t.id for t in lib.tracks()) == sorted(both)

    def test_a_copy_of_a_song_set_aside_brings_it_back(self, some):
        """When the copy is ticked."""
        lib = some.library
        lib.choose(a := some.ids("a")), some.look(), lib.record_features(a[0], "key", status="ok"), lib.choose(a, False)
        shutil.copy2(some.folder / "x" / "a.flac", some.folder / "y" / "copy.flac")
        some.look()
        lib.choose([t.id for t in lib.collection() if t.path.endswith("copy.flac")])
        some.look()
        assert [t.id for t in lib.tracks()] == a and [t.id for t in lib.analysed("key")] == a


class TestWhatIsForgotten:
    """Only what has nothing to lose, neither work nor a tick of its own."""

    @pytest.fixture
    def music(self, tmp_path):
        m = Music(tmp_path)
        for name in "def":
            tag(write(m.folder / f"{name}.flac", ord(name), 1.0), title=f"Song {name}")
        m.project.library.choose_folder(m.folder, False)
        m.project.choose([m.a, m.b, m.c])
        m.project.scan()
        yield m
        m.project.close()

    @staticmethod
    def collection(music) -> str:
        return "".join(t.title.removeprefix("Song ") for t in music.project.library.collection())

    def test_a_listed_song_whose_file_goes(self, music):
        assert self.collection(music) == "abcdef"
        (music.folder / "d.flac").unlink()
        result = music.project.scan()
        assert self.collection(music) == "abcef" and result.lost == [] and not result.changed

    def test_not_one_that_was_ticked(self, music):
        music.project.choose([music.song_listed("d")])
        (music.folder / "d.flac").unlink()
        result = music.project.scan()
        assert self.collection(music) == "abcdef" and result.lost == music.project.lost() == [music.song_listed("d")]

    def test_not_one_with_work_that_was_set_aside(self, music):
        music.project.choose([music.a], False)
        (music.folder / "a.flac").unlink()
        result = music.project.scan()
        assert self.collection(music) == "abcdef" and result.lost == [] and music.all_there(music.a)
        write(music.folder / "a.flac", 0)
        music.project.scan()
        music.project.choose([music.a])
        assert music.a in music.project.analysed_ids() and music.project.lost() == []

    def test_not_when_the_whole_folder_is_away(self, music):
        music.folder.rename(music.data / "elsewhere")
        result = music.project.scan()
        assert result.away == [str(music.folder)] and result.lost == [music.a, music.b, music.c]
        assert self.collection(music) == "abcdef" and not music.project.scan().changed
        (music.data / "elsewhere" / "e.flac").unlink()
        (music.data / "elsewhere").rename(music.folder)
        result = music.project.scan()
        assert self.collection(music) == "abcdf" and result.back == 3 and result.listed == 0


class TestMusicFolders:
    def test_a_catalogue_from_before_the_ticks(self, tmp_path):
        """All its songs are in the library, and new ones join them, as it was."""
        c = Collection(tmp_path, chosen=True)
        with c.library.db as db:
            for trigger in ("joins_new", "joins_later", "joins_new_notes", "joins_later_notes", "leaves"):
                db.execute(f"DROP TRIGGER {trigger}")
            db.execute("DROP TABLE choices"), db.execute("ALTER TABLE tracks DROP COLUMN chosen")
        c.library.close()
        c.library = Library(tmp_path / "data")
        assert c.inside == "abcd" and c.library.choices() == {str(c.folder): True}
        write(c.folder / "y" / "e.flac", 9)
        assert c.look().added == 1
        c.library.choose_folder(c.folder, False)
        c.library.close()
        c.library = Library(tmp_path / "data")                  # (only once)
        assert c.inside == "" and c.library.choices() == {}
        c.library.close()

    def test_one_around_those_there_are(self, tmp_path):
        """The way from a few folders to one: what was chosen stays."""
        c = Collection(tmp_path)
        other = Library(tmp_path / "other")
        other.add_source(c.folder / "x")
        other.scan_sources()
        other.choose([t.id for t in other.tracks() if t.title == "Song b"], False)
        other.add_source(c.folder, chosen=False)
        assert other.scan_sources().listed == 1
        assert [t.title for t in other.tracks()] == ["Song a", "Song c"] and len(other.collection()) == 4
        write(c.folder / "x" / "e.flac", 9), write(c.folder / "y" / "f.flac", 10)
        result = other.scan_sources()
        assert (result.added, result.listed) == (1, 1)
        other.remove_source(c.folder / "x")                     # no longer one of its own, and still there
        assert len(other.tracks()) == 3 and other.choices() == {str(c.folder / "x"): True}
        other.close(), c.library.close()

    def test_one_around_that_is_ticked_as_well(self, tmp_path):
        """What was set aside inside it stays so."""
        c = Collection(tmp_path)
        other = Library(tmp_path / "other")
        other.add_source(c.folder / "x")
        other.scan_sources()
        other.choose([t.id for t in other.tracks() if t.title == "Song b"], False)
        other.add_source(c.folder)
        assert other.scan_sources().added == 1 and [t.title for t in other.tracks()] == ["Song a", "Song c", "Song d"]
        other.close(), c.library.close()

    def test_one_inside_another(self, some):
        some.library.add_source(some.folder / "y")
        assert some.inside == "d"
        some.library.add_source(some.folder / "x", chosen=False)
        assert some.inside == "d"

    def test_removed_with_its_ticks(self, some, tmp_path):
        some.library.choose_folder(some.folder / "x")
        assert len(some.library.remove_source(some.folder)) == 4
        assert some.library.choices() == {} and some.library.collection() == []

    def test_folders_and_their_songs(self, some):
        some.library.choose(some.ids("a", "c"))
        x, y = some.folder / "x", some.folder / "y"
        assert some.library.folders() == {str(some.folder): (4, 2), str(x): (3, 2), str(x / "deep"): (1, 1), str(y): (1, 0)}
        shutil.copy2(x / "a.flac", y / "copy.flac")             # one song, in both
        some.look()
        some.library.choose_folder(y)
        some.look()
        assert some.library.folders()[str(some.folder)] == (4, 3) and some.library.folders()[str(y)] == (2, 2)


class TestSelections:
    def test_any_folder(self, some):
        lib = some.library
        deep = lib.add_selection("deep", "folders", {"folders": [str(some.folder / "x" / "deep"), str(some.folder / "y")]})
        assert lib.selection_track_ids(deep) == []
        lib.choose_folder(some.folder)
        assert lib.selection_track_ids(deep) == sorted(some.ids("c", "d"))

    def test_by_hand_they_have_their_songs_back(self, every):
        lib = every.library
        hand = lib.add_selection("hand", "manual", track_ids=every.ids("a", "b"))
        lib.choose(every.ids("a"), False)
        assert lib.selection_track_ids(hand) == every.ids("b") and lib.search("Song a") == []
        lib.choose(every.ids("a"))
        assert lib.selection_track_ids(hand) == sorted(every.ids("a", "b"))

    def test_the_numbers_are_of_the_library(self, every):
        lib = every.library
        for name, status in (("a", "ok"), ("b", "error"), ("c", "ok")):
            lib.record_features(every.ids(name)[0], "key", status=status, error="why")
        assert lib.stats("key") == {"tracks": 4, "ok": 2, "error": 1, "pending": 1, "lost": 0}
        lib.choose(every.ids("a", "b", "d"), False)
        assert lib.stats("key") == {"tracks": 1, "ok": 1, "error": 0, "pending": 0, "lost": 0}
        assert lib.errors("key") == [] and [t.id for t in lib.analysed("key")] == every.ids("c") and lib.pending("key", True) == []


# --- songs set aside in the spaces --------------------------------------------------------------

class TestSpaces:
    def test_a_space_without_some_songs(self, project):
        """Every value of every beat and every song, those of the ones left."""
        emb = project.load_embedding("all")
        kept = [int(t) for t in emb.track_ids[[0, 2, 3]]]
        some = emb.only(kept)
        rows = np.concatenate([np.arange(emb.n_segments)[emb.rows(t)] for t in kept])
        beats = 0
        for f in dataclasses.fields(emb):
            whole, part = getattr(emb, f.name), getattr(some, f.name)
            if f.name in ("offsets", "_index"):
                continue
            for a, b in zip(*((d.values() for d in (whole, part)) if f.name == "layouts" else ((whole,), (part,)))):
                if isinstance(a, np.ndarray) and len(a) == emb.n_segments:
                    assert np.array_equal(b, a[rows], equal_nan=a.dtype.kind == "f"), f.name
                    beats += 1
                elif isinstance(a, np.ndarray) and len(a) == len(emb.track_ids):
                    assert np.array_equal(b, a[[0, 2, 3]]), f.name
                else:
                    assert b is a, f.name
        assert beats >= 12 and some.n_segments == len(rows) == some.offsets[-1]
        assert all(np.array_equal(some.track(t), emb.track(t)) for t in kept) and int(emb.track_ids[1]) not in some
        assert emb.only(emb.track_ids) is emb

    @pytest.fixture
    def aside(self, own):
        """Two songs set aside."""
        own.ids = [int(t) for t in own.load_embedding("all").track_ids]
        own.choose(own.ids[1:3], False)
        return own

    def test_they_are_left_out_and_back_at_once(self, aside):
        left = [aside.ids[0], *aside.ids[3:]]
        assert aside.load_embedding("all").track_ids.tolist() == left == aside.selection_ids() == sorted(aside.tracks())
        assert aside.stale_spaces() == ["all"] and all(aside.store.exists(t) for t in aside.ids)
        aside.choose(aside.ids[1:3])
        assert aside.load_embedding("all").track_ids.tolist() == aside.ids and aside.stale_spaces() == []

    def test_what_is_added_to_a_space_is_added_to_all_of_it(self, aside):
        """It is saved, and would be lost."""
        aside.compute_layouts("all", ["pacmap"])
        aside.add_forms("all")
        aside.fit_context_space("passages", "all", window=2, n_components=3, n_states=3)
        for name in ("all", "passages"):
            assert len(aside.load_embedding(name).track_ids) == 3 and len(aside.load_embedding(name, whole=True).track_ids) == 5
        assert len(aside.load_embedding("all", whole=True).layouts["pacmap"]) == aside.load_embedding("all", whole=True).n_segments

    def test_the_next_update_fits_without_them(self, aside):
        with aside.library.db as db:
            db.execute("UPDATE selections SET standard = 'all'")
        assert aside.update_spaces() == ["All music/all"] and aside.stale_spaces() == []
        assert aside.load_embedding("all", whole=True).track_ids.tolist() == [aside.ids[0], *aside.ids[3:]]
        aside.choose(aside.ids[1:3])
        assert aside.spaces_to_fit() == ["all"]

    def test_nothing_is_worked_out_for_them(self, aside, monkeypatch):
        assert aside.to_separate(aside.ids) == aside.unheard(aside.ids, "btc") == aside.selection_ids()
        with aside.library.db as db:
            db.execute("""UPDATE features SET versions = '{"librosa": "0.1"}'""")
        assert aside.other_versions() == {"0.1": 3}


def test_a_second_connection_sees_the_ticks(own):
    """Jobs open the catalogue for themselves."""
    [first, *_] = own.tracks()
    own.choose([first], False)
    other = Project(own.data_dir)
    assert first not in other.tracks() and len(other.tracks()) == 4
    other.close()
    assert sqlite3.connect(own.data_dir / "library.sqlite").execute("SELECT COUNT(*) FROM tracks").fetchone() == (5,)
