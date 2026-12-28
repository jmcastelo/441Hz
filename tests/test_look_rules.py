"""What must hold after any story of the files in the music folders and of the ticks (`look.py`, `library.py`): files are moved, copied,
exchanged, retagged, overwritten and deleted, songs and folders ticked, songs analysed, and now and then the project looks.

One story at a time, told by hand: `test_look.py` and `test_collection.py`.
"""

import itertools
import os
import shutil
import tempfile
from pathlib import Path

import hypothesis.strategies as st
import pytest
from hypothesis.stateful import RuleBasedStateMachine, initialize, rule, run_state_machine_as_test

import rules
from hz441 import Project, fingerprint, look
from hz441.library import tick_of

FOLDERS = ("one", "two", "two/in")
PLACES = [f"{f}/{n}.flac" for f in FOLDERS for n in "abc"]
place, folder = st.sampled_from(PLACES), st.sampled_from(("", *FOLDERS))
sound, title = st.sampled_from("PQRS"), st.sampled_from("xyz")


# A file is a text here, "sound|title", so that nothing has to be decoded. Each sound has a length of its own.

def read(path) -> list[str]:
    return Path(path).read_text().split("|")


def tags(path) -> dict:
    s, t = read(path)
    return dict.fromkeys(("artist", "album", "genre", "year", "tracknumber")) | {"title": t, "duration": 100.0 + ord(s)}


@pytest.fixture
def text_files(monkeypatch):
    monkeypatch.setattr(fingerprint, "maker", lambda: "a fake")
    monkeypatch.setattr(fingerprint, "fingerprint", lambda p: read(p)[0])
    monkeypatch.setattr(fingerprint, "fingerprints", lambda paths: ([(p, read(p)[0]) for p in b] for b in itertools.batched(paths, 64)))
    monkeypatch.setattr(look, "read_tags", tags)


class Story(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.dir = Path(tempfile.mkdtemp(prefix="441hz-rules-"))
        self.music = self.dir / "music"
        for f in FOLDERS:
            (self.music / f).mkdir(parents=True)
        self.project = Project(self.dir / "data")
        self.library = self.project.library
        self.clock = itertools.count(1_000_000_000)
        self.disk: dict[str, tuple[str, str]] = {}      # {file: (sound, title)}
        self.sound: dict[int, str] = {}                 # that each song had at the last look
        self.work: set[int] = set()                     # the songs that were analysed

    def teardown(self):
        self.project.close()
        shutil.rmtree(self.dir)

    @initialize(some=st.dictionaries(place, st.tuples(sound, title), min_size=2, max_size=5), chosen=st.booleans())
    def begin(self, some, chosen):
        for p, (s, t) in some.items():
            self.write(p, s, t)
        self.project.add_source(self.music, chosen=chosen)
        self.look()

    # --- what happens to the files ---

    def path(self, p: str) -> str:
        return str(self.music / p)

    @rule(p=place, s=sound, t=title)
    def write(self, p, s, t):
        """A new file, or another one in the place of an old one."""
        Path(self.path(p)).write_text(f"{s}|{t}")
        now = next(self.clock)
        os.utime(self.path(p), (now, now))
        self.disk[self.path(p)] = (s, t)

    @rule(p=place, t=title)
    def retag(self, p, t):
        if self.path(p) in self.disk:
            self.write(p, self.disk[self.path(p)][0], t)

    @rule(p=place)
    def delete(self, p):
        if self.disk.pop(self.path(p), None):
            os.unlink(self.path(p))

    @rule(p=place, q=place)
    def move(self, p, q):
        p, q = self.path(p), self.path(q)
        if p in self.disk and p != q:
            os.replace(p, q)
            self.disk[q] = self.disk.pop(p)

    @rule(p=place, q=place)
    def copy(self, p, q):
        p, q = self.path(p), self.path(q)
        if p in self.disk and p != q:
            shutil.copy2(p, q)
            self.disk[q] = self.disk[p]

    @rule(p=place, q=place)
    def exchange(self, p, q):
        p, q = self.path(p), self.path(q)
        if p in self.disk and q in self.disk and p != q:
            os.rename(p, p + "~"), os.rename(q, p), os.rename(p + "~", q)
            self.disk[p], self.disk[q] = self.disk[q], self.disk[p]

    # --- what the user does ---

    @rule(p=place, on=st.booleans())
    def tick_a_song(self, p, on):
        self.project.choose([n for n, places in self.library.places().items() if self.path(p) in places], on)

    @rule(f=folder, on=st.booleans())
    def tick_a_folder(self, f, on):
        self.project.choose_folder(self.music / f if f else self.music, on)

    @rule()
    def look_and_analyse(self):
        self.look()
        for t in self.library.pending(self.project.cfg.key):
            self.library.record_features(t.id, self.project.cfg.key, status="ok")
            self.work.add(t.id)

    # --- and what must hold then ---

    def catalogue(self) -> tuple[dict, dict[str, int]]:
        """{number: song} and {file: number}."""
        return ({t.id: t for t in self.library.collection()},
                dict(self.library.db.execute("SELECT path, song FROM files WHERE here").fetchall()))

    def last_places(self) -> dict[str, int]:
        """{file: whose it was when it was last there}."""
        return dict(self.library.db.execute("SELECT path, song FROM files").fetchall())

    @rule()
    def look(self):
        before, places_before = self.catalogue()
        last_before, lay_in = self.last_places(), self.library.places()
        result = self.project.scan()
        songs, places = self.catalogue()
        ticks = self.library.choices()

        # Every file is of one song, and that song lies in it and wears its tags.
        assert places.keys() == self.disk.keys()
        sounds: dict[int, set[str]] = {n: set() for n in songs}
        for p, n in places.items():
            sounds[n].add(self.disk[p][0])
        for n, t in songs.items():
            assert len(sounds[n]) == t.found, "a song has one sound"
            assert t.sound is None or not t.found or {t.sound} == sounds[n]
            if t.found:
                assert places[t.path] == n and t.title == self.disk[t.path][1]
                assert t.sound or not t.chosen, "a song of the library is known by its sound"
        known = [t.sound for t in songs.values() if t.sound]
        assert len(known) == len(set(known)), "and there only once"

        # What was chosen or worked on is the same song still, and as it was.
        gone = set()
        for n, was in before.items():
            if not (was.chosen or was.sound or n in self.work):
                continue
            if n in songs:
                assert sounds[n] <= {self.sound[n]}
                assert songs[n].chosen or not was.chosen, "a look sets no song aside"
                continue
            gone.add(n)
            assert n not in self.work
            became = [t for t in songs.values() if t.sound == self.sound[n] and t.chosen >= was.chosen]
            # … or it is forgotten, as it had nothing but its folder's tick.
            assert became or was.chosen in {tick_of(p, ticks) for p in lay_in[n]}

        # Why a song has joined the library, and which has to.
        new = [p for p in places if p not in places_before]

        def took_the_place(n, chosen: bool) -> bool:
            """Whether this song is now where one with such a tick was. It gets the same."""
            return any(before[last_before[p]].chosen == chosen for p in places if places[p] == n and p in last_before)

        for n, t in songs.items():
            if t.chosen and not (n in before and before[n].chosen):
                assert (any(tick_of(p, ticks) for p in new if places[p] == n)
                        or took_the_place(n, True)
                        or any(before[g].chosen and self.sound[g] == t.sound for g in gone)), "it has joined for no reason"
        for p in new:
            n = places[p]
            if tick_of(p, ticks) and not songs[n].chosen:       # only a song that was set aside, where the others are not
                assert took_the_place(n, False) or any(tick_of(q, ticks) for q in lay_in[n])

        # A song that is not found is nowhere that it could be known: under its title or its name.
        for t in songs.values():
            if not t.found and t.sound:
                assert not [p for p, (s, name) in self.disk.items()
                            if s == t.sound and (name == t.title or Path(p).stem == Path(t.path).stem)]

        # What the look says of it.
        was = {n: t for n, t in before.items() if t.chosen}
        ours = {n: t for n, t in songs.items() if t.chosen}
        assert result.new == sorted(songs.keys() - before.keys())
        assert result.added == len(ours.keys() - was.keys())
        assert result.lost == [n for n in sorted(ours) if n in was and was[n].found and not ours[n].found]
        assert result.back == sum(n in was and not was[n].found and t.found for n, t in ours.items())
        assert result.moved == sum(n in was and was[n].found and t.found and was[n].path != t.path for n, t in ours.items())

        for n in songs:
            if sounds[n]:
                self.sound[n] = min(sounds[n])

        # And there is nothing left to do.
        assert not self.project.scan().changed
        assert self.catalogue() == (songs, places)


@pytest.mark.rule
def test_the_look(text_files):
    run_state_machine_as_test(Story, settings=rules.settings(30, stateful_step_count=20))
