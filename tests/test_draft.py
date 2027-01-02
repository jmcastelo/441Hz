"""The collection as the Library window lists it, and ticks that wait (`collection.py`), without a window. What the ticks mean in the
catalogue: `test_collection.py`."""

import random
import time
from types import SimpleNamespace

import pytest

from hz441.collection import CHORDS, PARTS, SHOW, VIEWS, Collection, Draft, analysis_seconds, rows
from hz441.embedding.model import Embedding
from hz441.library import ALL_MUSIC, NEW_DAYS, Library, Track
from hz441.project import Project

# id: (file, artist, album, title, genre, year, number, seconds), all of it below /m
SONGS = {
    1: ("Pixies/Doolittle/10 La La.flac", "Pixies", "Doolittle", "La La", "Rock", 1989, 10, 100),
    2: ("Pixies/Doolittle/2 Tame.flac", "Pixies", "Doolittle", "Tame", "Rock", 1989, 2, 200),
    3: ("Pixies/Bossa/Gone.flac", "Pixies", "Bossa", "Gone", "Rock; Pop", 1990, 1, 300),
    4: ("Tatum/Solo.flac", "Art Tatum", "Solos", "Solo", "Jazz", 1940, None, 400),
    5: ("odd.flac", None, None, None, None, None, None, None),
}


def collection(chosen=(1, 2), files=None, **more) -> Collection:
    songs = {i: Track(i, f"/m/{f}", title, artist, album, genre, year, number, seconds, chosen=i in chosen)
             for i, (f, artist, album, title, genre, year, number, seconds) in SONGS.items()}
    for i in more.pop("lost", ()):
        songs[i].found = False
    places = {i: [t.path] for i, t in songs.items()} | (files or {})
    return Collection(songs, places, **{"sources": ["/m"], "choices": {"/m/Pixies/Doolittle": True}, **more})


def told(tree) -> list:
    """The names in a tree, as [name, [what is in it]]."""
    return [r.name if r.song is not None else [r.name, told(r.rows)] for r in tree]


def find(tree, name):
    for row in tree:
        if row.name == name or (found := find(row.rows, name)):
            return row if row.name == name else found
    return None


class TestTheTree:
    def test_by_folder(self):
        c = collection()
        tree = rows("folder", c, SONGS)
        assert told(tree) == [["/m", [["Pixies", [["Bossa", ["Gone.flac"]], ["Doolittle", ["2 Tame.flac", "10 La La.flac"]]]],
                                      ["Tatum", ["Solo.flac"]], "odd.flac"]]]
        assert find(tree, "Pixies").folder == "/m/Pixies" and sorted(find(tree, "Pixies").songs) == [1, 2, 3]

    @pytest.mark.parametrize("view, names", [
        ("artist", [["Art Tatum", [["Solos  (1940)", ["Solo"]]]],
                    ["Pixies", [["Doolittle  (1989)", ["02  Tame", "10  La La"]], ["Bossa  (1990)", ["01  Gone"]]]],
                    ["Unknown artist", [["Unknown album", ["odd"]]]]]),
        ("album", [["Bossa  (1990)", ["01  Gone"]], ["Doolittle  (1989)", ["02  Tame", "10  La La"]], ["Solos  (1940)", ["Solo"]],
                   ["Unknown album", ["odd"]]]),
        ("genre", [["Jazz", [["Art Tatum", [["Solos  (1940)", ["Solo"]]]]]], ["Pop", [["Pixies", [["Bossa  (1990)", ["01  Gone"]]]]]],
                   ["Rock", [["Pixies", [["Doolittle  (1989)", ["02  Tame", "10  La La"]], ["Bossa  (1990)", ["01  Gone"]]]]]],
                   ["No genre", [["Unknown artist", [["Unknown album", ["odd"]]]]]]]),
        ("decade", [["1940s", [["Art Tatum", [["Solos  (1940)", ["Solo"]]]]]],
                    ["1980s", [["Pixies", [["Doolittle  (1989)", ["02  Tame", "10  La La"]]]]]],
                    ["1990s", [["Pixies", [["Bossa  (1990)", ["01  Gone"]]]]]],
                    ["No year", [["Unknown artist", [["Unknown album", ["odd"]]]]]]]),
    ])
    def test_by_tags(self, view, names):
        assert told(rows(view, collection(), SONGS)) == names

    def test_a_file_outside_the_music_folders_is_in_none(self):
        assert find(rows("folder", collection(files={5: ["/elsewhere/odd.flac"]}), SONGS), "odd.flac") is None

    def test_an_album_of_several_years(self):
        c = collection()
        c.songs[1].year = 1990
        assert find(rows("album", c, SONGS), "Doolittle") is not None

    def test_every_row_knows_its_place(self):
        for view in VIEWS:
            tree = rows(view, collection(), SONGS)

            def check(inside, around):
                for i, row in enumerate(inside):
                    assert row.at == i and row.around is around and row.key == (around.key if around else "") + f"/{row.name}"
                    check(row.rows, row)

            check(tree, None)

    def test_a_song_with_two_files_is_in_both_folders(self):
        c = collection(files={4: ["/m/Tatum/Solo.flac", "/m/Pixies/copy.flac"]})
        tree = rows("folder", c, SONGS)
        assert find(tree, "copy.flac").song == 4 and len(find(tree, "/m").songs) == 5

    def test_music_folders(self):
        """One inside another is a folder like any; an empty one is listed if asked for; and one can be a single file."""
        c = collection(sources=["/m", "/m/Pixies", "/empty", "/one.flac"], files={5: ["/one.flac"]})
        assert c.sources == ["/m", "/empty", "/one.flac"]
        assert [r.name for r in rows("folder", c, SONGS)] == ["/m", "one.flac"]
        assert [r.name for r in rows("folder", c, SONGS, empty=True)] == ["/m", "/empty", "one.flac"]


class TestWhatIsListed:
    def test_the_lists(self):
        c = collection(chosen=(1, 2, 5), lost=[2], worked={1, 3}, new={3, 4, 99},
                       work={"analysed": {1, 3}, "chords": {1}, "parts": set()}, marked={"checked": {1, 4, 99}, "dropped": {5}})
        assert {show: "".join(map(str, sorted(c.shown(show)))) for show in SHOW} == {
            "all": "12345", "library": "125", "outside": "34", "new": "34", "news": "", "dropped": "5", "lost": "2", "aside": "3", "no analysis": "25",
            "no chords": "25", "no parts": "125", "selection": "", "checked": "14"}

    @staticmethod
    def can(**more) -> dict:
        """Songs 1, 2, 3 and 5 are in the library, and 4 is not."""
        c = collection(chosen=(1, 2, 3, 5), **{"work": {"analysed": {1, 2, 3, 4}, "chords": set(), "parts": set()}, **more})
        return {what: "".join(map(str, songs)) for what, songs in c.can([5, 4, 3, 2, 1, 99]).items()}

    def test_what_can_be_done(self):
        """With the library, and with what is there."""
        assert self.can() == {"analyse": "5", "hear": "321", "separate": "5321", "read": "", "again": "", "delete": "4", "forget": ""}
        assert self.can(lost=[3, 4]) == {"analyse": "5", "hear": "21", "separate": "521", "read": "", "again": "", "delete": "4",
                                         "forget": "43"}

    def test_what_has_been_done_can_be_done_better_or_deleted(self):
        have = self.can(work={"analysed": {1, 2, 3}, "chords": {1, 2, 4}, "parts": {2, 3, 4}}, better={1}, instruments={3},
                        voices={3})
        assert have == {"analyse": "5", "hear": "32", "separate": "521", "read": "32", "again": "", "delete": "4321", "forget": ""}
        assert self.can(work={"analysed": set(), "chords": set(), "parts": {2, 3, 4}}, instruments={2, 3}, voices={3})["separate"] == "521"
        assert self.can(better={5}, work={"analysed": set(), "chords": set(), "parts": set()})["delete"] == "5"
        heard = {"work": {"analysed": {1, 2, 3}, "chords": {1, 2, 3}, "parts": set()}, "better": {1, 2}}
        assert self.can(**heard)["hear"] == "3" and self.can(**heard, no_lowest={2})["hear"] == "32"

    def test_the_notes_are_read_in_the_parts(self):
        """Once, also of a song whose file is not found, for its parts are there."""
        work = {"analysed": set(), "chords": set(), "parts": {2, 3, 4}}
        assert self.can(work=work, notes={3})["read"] == "2" and self.can(work=work, lost=[2])["read"] == "32"

    def test_what_is_worth_analysing_again(self):
        """What failed, and what another version did; not what would come out the same."""
        failed = self.can(failed={5: "damaged", 4: "damaged"}, older={1}, lost=[1])
        assert failed["again"] == "5" and failed["analyse"] == ""
        assert self.can(older={1, 4})["again"] == "1"

    def test_a_search_wants_every_word_somewhere(self):
        c = collection()
        assert c.found("pixies", SONGS) == {1, 2, 3} and c.found("PIXIES 1990", SONGS) == {3} and c.found("tame pixies", SONGS) == {2}
        assert c.found("doolittle", [3, 4]) == set() and c.found("", SONGS) == set(SONGS) and c.found("odd", SONGS) == {5}
        assert c.found("/m", SONGS) == set()                    # where the music folder itself lies does not count


class TestDraft:
    def test_songs_that_are_ticked(self):
        d = Draft(collection())
        assert not d.waiting and d.added == d.aside == [] and d.rules == {}
        d.choose([2, 3, 4], True)
        d.choose([1], False)
        assert (d.added, d.aside, d.rules, d.waiting) == ([3, 4], [1], {}, True) and d.now == {1, 2}

    def test_a_folder(self):
        """With what is inside it, and for new files."""
        d = Draft(collection())
        assert d.joins("/m/Pixies/Doolittle") and not d.joins("/m/Pixies")
        d.choose_folder("/m/Pixies", True)
        assert d.added == [3] and d.rules == {"/m/Pixies": True} and d.joins("/m/Pixies/Bossa") and not d.joins("/m")
        d.choose_folder("/m/Pixies/Doolittle", False)
        assert d.added == [3] and d.aside == [1, 2] and not d.joins("/m/Pixies/Doolittle") and d.joins("/m/Pixies")

    def test_only_the_rule(self):
        d = Draft(collection(choices={}))
        d.choose_folder("/m/Pixies/Doolittle", True)
        assert d.added == d.aside == [] and d.rules == {"/m/Pixies/Doolittle": True} and d.waiting

    def test_what_is_taken_back_leaves_nothing(self):
        d = Draft(collection())
        d.choose([3], True), d.choose([3], False)
        assert not d.waiting and d._steps == []
        d.choose([3], True), d.undo()
        assert not d.waiting and d.wanted == {1, 2}

    def test_what_was_applied_is_not_done_again(self):
        """Not even when somebody else takes it back."""
        d = Draft(collection())
        d.choose([3], True), d.apply(SimpleNamespace(choose=lambda *_: 0))
        d.start(collection())
        assert not d.waiting

    def test_ticks_go_on_waiting_when_the_catalogue_is_read_again(self):
        """A song that came to a ticked folder meanwhile is taken too, and one that is gone is forgotten."""
        d = Draft(collection())
        d.choose_folder("/m/Tatum", True), d.choose([3, 5], True)
        c = collection(files={3: ["/m/Tatum/new.flac"]})
        del c.songs[5]
        d.start(c)
        assert d.added == [3, 4] and d.joins("/m/Tatum")

    def test_what_is_to_be_analysed(self):
        d = Draft(collection(lost=[3], work={"analysed": {4}, "chords": set(), "parts": set()}))
        d.choose([3, 4, 5], True)
        assert d.to_analyse == [5]                              # 3 is not found, and 4 has been

    def test_what_a_row_says(self):
        d = Draft(collection(work={"analysed": {1, 2}, "chords": {1}, "parts": set()}, worked={1, 2, 4}))
        d.choose([4], True), d.choose([1], False)
        n = d.count((1, 2, 3, 4, 5))
        assert (n.songs, n.inside, n.added, n.aside, n.seconds) == (5, 2, 1, 1, 1000)
        assert n.done == {"analysed": 1.0, "chords": 0.5, "parts": 0.0}         # of the two that are in the library now
        assert d.count((3, 5)).done[CHORDS] is None
        assert d.count((3,)).done[PARTS] is None and d.count((4,)).done[PARTS] == 0        # one set aside says what it has

    def test_it_says_what_the_library_will_do(self, tmp_path):
        """Whatever is ticked, in whatever order: the same songs, and the same folders that new files join."""
        rng = random.Random(3)
        p = Project(tmp_path / "data")
        folders = ["/m", "/m/a", "/m/a/x", "/m/a/y", "/m/b", "/m/b/x"]
        with p.library.db as db:
            db.execute("INSERT INTO sources (path, added) VALUES ('/m', 0)")
            for i in range(18):
                path = f"{rng.choice(folders)}/{i}.flac"
                song = p.library.add_song(path, {"title": str(i), "duration": 100.0}, chosen=False)
                db.execute("INSERT INTO files VALUES (?, 1, 1, ?, 1)", (path, song))
        ids = list(p.collection().songs)
        for _ in range(40):
            d = Draft(p.collection())
            for _ in range(rng.randint(1, 5)):
                if rng.random() < 0.6:
                    d.choose_folder(rng.choice(folders), rng.random() < 0.5)
                else:
                    d.choose(rng.sample(ids, 4), rng.random() < 0.5)
            wanted, choices, joins = set(d.wanted), dict(d.choices), [d.joins(f) for f in folders]
            d.apply(p)
            assert {t.id for t in p.library.tracks()} == wanted and p.library.choices() == choices
            assert [p.library.chosen_in(f"{f}/new.flac") for f in folders] == joins and not Draft(p.collection()).waiting
        p.close()


def test_songs_are_read_as_they_were_written(tmp_path):
    """In plain tuples, whose order is that of the fields of a `Track`."""
    lib = Library(tmp_path)
    tags = {"title": "T", "artist": "A", "album": "B", "genre": "G", "year": 1999, "tracknumber": 7, "duration": 12.5, "guessed": "album"}
    song = lib.add_song("/m/a", tags, chosen=False)
    with lib.db as db:
        db.execute("UPDATE tracks SET sound = 'S', found = 0")
    assert lib.collection() == [Track(song, "/m/a", **tags, found=False, sound="S", chosen=False)]
    assert lib.collection()[0].found is False and lib.lost() == lib.collection()
    lib.close()


def test_whether_the_catalogue_has_changed(tmp_path):
    lib, job = Library(tmp_path), Library(tmp_path)
    before = lib.changes()
    lib.collection(), lib.places(), lib.new()
    assert lib.changes() == before
    song = lib.add_song("/m/a", {"title": "a", "duration": 1.0})
    lib.db.commit()
    here = lib.changes()
    job.choose([song], False)
    assert len({before, here, lib.changes()}) == 3
    lib.close(), job.close()


def test_where_a_song_is_that_is_not_found(tmp_path):
    """Where it was last."""
    lib = Library(tmp_path)
    with lib.db as db:
        here, lost = (lib.add_song(p, {"title": p, "duration": 1.0}, chosen=True) for p in ("/m/here", "/m/lost"))
        db.execute("INSERT INTO files VALUES ('/m/here', 1, 1, ?, 1), ('/m/copy', 1, 1, ?, 1)", (here, here))
        db.execute("UPDATE tracks SET found = 0 WHERE id = ?", (lost,))
    assert lib.places() == {here: ["/m/copy", "/m/here"], lost: ["/m/lost"]}
    with lib.db as db:                                      # (its files stay on record, as they were)
        db.execute("INSERT INTO files VALUES ('/m/lost', 1, 1, ?, 0), ('/m/before', 1, 1, ?, 0)", (lost, lost))
    assert lib.places() == {here: ["/m/copy", "/m/here"], lost: ["/m/before", "/m/lost"]}
    lib.close()


class TestWhatWaitsForAnUpdate:
    """`own`: five songs, analysed and in the spaces of All music."""

    def test_nothing_that_was_only_set_aside(self, own):
        assert not own.wait_for_update(list(own.tracks()))

    def test_a_song_that_the_spaces_lack(self, own, monkeypatch):
        song, *others = own.tracks()
        monkeypatch.setattr(Embedding, "songs_in", staticmethod(lambda _path: dict.fromkeys(others, False)))
        assert own.wait_for_update([song]) and not own.wait_for_update(others)

    def test_when_there_are_no_spaces_yet(self, own, monkeypatch):
        """All music gets its spaces unasked, and another selection only if it had some."""
        real, song = own.embeddings, next(iter(own.tracks()))
        own.library.add_to_selection(own.library.add_selection("mine", "manual"), [song])
        assert not own.wait_for_update([song])
        monkeypatch.setattr(own, "embeddings", lambda sel: [] if sel == ALL_MUSIC else real(sel))
        assert own.wait_for_update([song])


def test_time_for_the_analysis():
    assert analysis_seconds([], 4, 10) == 0
    assert analysis_seconds([100] * 8, 4, 10) == 20             # two songs for each worker
    assert analysis_seconds([100, 400], 4, 10) == 40            # as long as the longest


class TestWhatIsNew:
    @pytest.fixture
    def library(self, tmp_path):
        lib = Library(tmp_path)
        yield lib
        lib.close()

    @staticmethod
    def add(lib, path, days_ago) -> int:
        with lib.db:
            song = lib.add_song(path, {"title": path, "duration": 100.0}, chosen=False)
            lib.db.execute("UPDATE tracks SET added = ? WHERE id = ?", (time.time() - days_ago * 86400, song))
            lib.db.execute("INSERT INTO files VALUES (?, 1, 1, ?, 1)", (path, song))
        return song

    def test_what_came_after_the_first_look(self, library):
        with library.db as db:
            db.execute("INSERT INTO sources (path, added, looked) VALUES ('/m', 0, ?)", (time.time() - 40 * 86400,))
            db.execute("INSERT INTO sources (path, added, looked) VALUES ('/now', 0, ?)", (time.time() - 86400,))
            db.execute("INSERT INTO sources (path, added) VALUES ('/never', 0)")
        self.add(library, "/m/first", 41), self.add(library, "/m/long ago", NEW_DAYS + 1)
        late = self.add(library, "/m/late", NEW_DAYS - 1)
        self.add(library, "/now/first", 2), self.add(library, "/never/looked at", 0)
        came = self.add(library, "/now/came", 0.5)
        assert library.new() == {late, came}

    def test_a_larger_folder_that_is_added_around(self, library):
        """What is in it is not new; what had come to the one inside is."""
        with library.db as db:
            db.execute("INSERT INTO sources (path, added, looked) VALUES ('/m/a', 0, ?)", (time.time() - 40 * 86400,))
            db.execute("INSERT INTO sources (path, added, looked) VALUES ('/m', 0, ?)", (time.time() - 86400,))
        self.add(library, "/m/b/first", 2)
        came = self.add(library, "/m/a/came", 10)
        assert library.new() == {came}

    def test_a_folder_is_looked_at_once_for_the_first_time(self, library, tmp_path):
        library.add_source(tmp_path, chosen=False)
        assert library.db.execute("SELECT looked FROM sources").fetchone()[0] is None
        library.scan_sources()
        first = library.db.execute("SELECT looked FROM sources").fetchone()[0]
        library.scan_sources()
        assert first == library.db.execute("SELECT looked FROM sources").fetchone()[0] and time.time() - first < 60

    def test_a_catalogue_from_before(self, library, tmp_path):
        """What it has is not new."""
        self.add(library, "/m/a", 0)
        with library.db as db:
            db.execute("INSERT INTO sources (path, added) VALUES ('/m', 0)")
            db.execute("ALTER TABLE sources DROP COLUMN looked")
        library.close()
        library.__init__(tmp_path)
        assert library.new() == set()
        assert self.add(library, "/m/b", -0.001) in library.new()
