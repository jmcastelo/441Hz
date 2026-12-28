"""Songs known by their sound: fingerprints, and what a look at the music folders makes of what happened to the files."""

import os
import shutil
import sqlite3
from pathlib import Path

import mutagen
import numpy as np
import pytest
import soundfile as sf

from hz441 import Project, fingerprint, look
from hz441.library import BEFORE_SOUNDS, Library
from hz441.progress import Cancelled
from kept import save_parts
from music_folder import RATE, Music, sound, tag, write


# --- fingerprints ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["flac", "wav", "mp3", "ogg"])
def test_tags_do_not_matter(tmp_path, kind):
    song = write(tmp_path / f"song.{kind}", 1)
    before = fingerprint.fingerprint(song)
    assert len(before) == 64
    tag(song, title="Quite another title " * 30)
    assert fingerprint.fingerprint(song) == before


def test_a_volume_note_does_not_matter(tmp_path):
    """ffmpeg gives it a hash of its own, after that of the sound."""
    song = write(tmp_path / "song.flac", 1)
    before = fingerprint.packets(song)
    file = mutagen.File(song)
    file["REPLAYGAIN_TRACK_GAIN"], file["REPLAYGAIN_TRACK_PEAK"] = "-7.12 dB", "0.98"
    file.save()
    assert fingerprint.packets(song) == before


def test_lyrics_after_the_sound_do_not_matter(tmp_path):
    """ffmpeg takes them for a last packet, with the tag that follows them."""
    def lyrics(title: bytes) -> bytes:
        text = b"LYRICSBEGININD00002" + b"10LYR00012" + b"some words.."
        return text + b"%06d" % len(text) + b"LYRICS200" + b"TAG" + title.ljust(125, b"\0")

    song = write(tmp_path / "song.mp3", 1)
    plain = song.read_bytes()
    song.write_bytes(plain + lyrics(b"One"))
    one, first = fingerprint.packets(song), fingerprint.fingerprint(song)
    song.write_bytes(plain + lyrics(b"Two"))
    two, second = fingerprint.packets(song), fingerprint.fingerprint(song)
    assert one[:-1] == two[:-1] and one[-1] != two[-1]
    assert first == second


def test_the_sound_matters(tmp_path):
    x = sound(1)
    for name, y in {"as it is": x, "10 ms cut from the start": x[220:], "softer": 0.9 * x, "another": sound(2)}.items():
        sf.write(tmp_path / f"{name}.flac", y, RATE)
    sf.write(tmp_path / "coded otherwise.mp3", x, RATE)
    found = {f.name: fingerprint.fingerprint(f) for f in tmp_path.iterdir()}
    assert all(found.values()) and len(set(found.values())) == len(found) == 5


def test_what_is_no_sound_has_none(tmp_path):
    (tmp_path / "notes.mp3").write_text("not audio")
    assert fingerprint.fingerprint(tmp_path / "notes.mp3") == "" == fingerprint.fingerprint(tmp_path / "nothing.mp3")


def test_batches_keep_the_order(tmp_path, monkeypatch):
    monkeypatch.setattr(fingerprint, "BATCH", 3)
    files = [str(write(tmp_path / f"{i}.flac", i, 0.5)) for i in range(7)]
    batches = list(fingerprint.fingerprints(files))
    assert [len(b) for b in batches] == [3, 3, 1]
    assert [x for b in batches for x in b] == [(f, fingerprint.fingerprint(f)) for f in files]


# --- what happens to the files ---------------------------------------------------------------

@pytest.fixture
def music(tmp_path):
    m = Music(tmp_path)
    yield m
    m.project.close()


def test_a_deleted_file_leaves_its_song(music):
    (music.folder / "b.flac").unlink()
    result = music.project.scan()
    assert result.lost == [music.b] and result.changed and (result.added, result.moved, result.back) == (0, 0, 0)
    assert result.away == []                                    # the folder is there, with the other two
    song = music.tracks[music.b]
    assert not song.found and song.path == str(music.folder / "b.flac") and song.title == "Song b"
    assert music.all_there(music.a, music.b, music.c)
    assert music.project.lost() == [music.b] and music.b in music.project.analysed_ids()
    again = music.project.scan()
    assert not again.changed and again.lost == [] and again.unchanged == 2


def test_a_file_that_comes_back(music):
    file = music.folder / "b.flac"
    file.rename(music.data / "elsewhere")
    music.project.scan()
    (music.data / "elsewhere").rename(file)
    result = music.project.scan()
    assert result.back == 1 and result.added == 0 and result.lost == [] and result.retagged == 0
    assert music.tracks[music.b].found and music.project.lost() == []


@pytest.mark.parametrize("to", ["z.flac", "deep/down/b.flac"])
def test_a_file_moved_or_renamed(music, to):
    (music.folder / to).parent.mkdir(parents=True, exist_ok=True)
    (music.folder / "b.flac").rename(music.folder / to)
    result = music.project.scan()
    assert (result.moved, result.added, result.back, result.lost) == (1, 0, 0, [])
    assert music.tracks[music.b].path == str(music.folder / to) and music.tracks[music.b].found
    assert len(music.tracks) == 3 and music.all_there(music.a, music.b, music.c)
    assert not music.project.scan().changed


def test_moved_and_retagged_at_once(music):
    (music.folder / "b.flac").rename(music.folder / "z.flac")
    tag(music.folder / "z.flac", title="Better")
    assert music.project.scan().moved == 1
    assert music.tracks[music.b].title == "Better" and music.all_there(music.b)


def test_other_tags(music):
    tag(music.folder / "b.flac", title="Better", artist="Somebody")
    result = music.project.scan()
    assert (result.retagged, result.added, result.moved, result.lost) == (1, 0, 0, [])
    assert music.tracks[music.b].label == "Somebody – Better" and music.all_there(music.b)


def test_a_file_only_touched(music):
    os.utime(music.folder / "b.flac", (1e9, 1e9))
    result = music.project.scan()
    assert not result.changed and music.all_there(music.b)
    assert music.project.scan().unchanged == 3


def test_a_folder_that_goes_and_comes_back(music):
    """As when a drive is unplugged. This lost the work of every song."""
    before = {t: song.path for t, song in music.tracks.items()}
    music.folder.rename(music.data / "unplugged")
    result = music.project.scan()
    assert result.lost == [music.a, music.b, music.c] and result.away == [str(music.folder)]
    assert music.all_there(music.a, music.b, music.c)
    assert music.project.scan().away == [str(music.folder)]             # (said again, though nothing has changed)
    (music.data / "unplugged").rename(music.folder)
    result = music.project.scan()
    assert result.back == 3 and result.added == 0 and result.away == []
    assert {t: song.path for t, song in music.tracks.items() if song.found} == before


def test_a_folder_under_another_name(music):
    """The old name is still among the music folders, and is told to be away only while songs are missing."""
    new = music.folder.with_name("renamed")
    music.folder.rename(new)
    music.project.add_source(new)
    result = music.project.scan()
    assert result.moved == 3 and result.added == 0 and result.lost == [] and result.away == []
    assert music.project.library.only_in(music.folder) == []
    assert music.project.remove_source(music.folder) == 0 and music.all_there(music.a, music.b, music.c)


def test_a_copy_is_a_second_place(music):
    copy = music.folder / "a best of" / "b.flac"                 # (before the first one in the order of names)
    copy.parent.mkdir()
    shutil.copy2(music.folder / "b.flac", copy)
    result = music.project.scan()
    assert not result.changed and len(music.tracks) == 3
    assert music.tracks[music.b].path == str(music.folder / "b.flac")
    lib = music.project.library
    inside = lib.add_selection("best", "folders", {"folders": [str(copy.parent)]})
    assert lib.selection_track_ids(inside) == [music.b]
    assert {str(copy), str(music.folder / "b.flac")} <= lib.paths()
    (music.folder / "b.flac").unlink()                          # the other one serves
    result = music.project.scan()
    assert result.moved == 1 and result.lost == [] and music.tracks[music.b].path == str(copy)
    copy.unlink()
    assert music.project.scan().lost == [music.b]
    assert lib.selection_track_ids(inside) == [music.b]         # where it was last


def test_the_tags_of_a_copy_are_its_own(music):
    copy = music.folder / "z.flac"
    shutil.copy2(music.folder / "b.flac", copy)
    music.project.scan()
    tag(copy, title="Of the copy")
    assert not music.project.scan().changed and music.tracks[music.b].title == "Song b"
    (music.folder / "b.flac").unlink()
    music.project.scan()
    assert music.tracks[music.b].title == "Of the copy"


def test_not_the_tags_of_another_song_in_the_place_of_a_copy(music):
    """One copy is deleted, and another song is written over the other."""
    copy = music.folder / "deep" / "z.flac"
    copy.parent.mkdir()
    shutil.copy2(music.folder / "b.flac", copy)
    music.project.scan()
    (music.folder / "b.flac").rename(music.folder.parent / "away.flac")
    tag(write(copy, 9, 3.0), title="Another")
    result = music.project.scan()
    lost = music.tracks[music.b]
    assert result.lost == [music.b] and result.added == 1 and (lost.title, lost.duration) == ("Song b", 2.0)
    (music.folder.parent / "away.flac").rename(music.folder / "back.flac")
    assert music.project.scan().back == 1 and music.tracks[music.b].path == str(music.folder / "back.flac")


def test_a_copy_that_is_still_being_written_may_be_another_song(music, monkeypatch):
    """It is the song's only place until that is known, with the tags it had."""
    copy = music.folder / "z.flac"
    shutil.copy2(music.folder / "b.flac", copy)
    music.project.scan()
    (music.folder / "b.flac").unlink()
    tag(write(copy, 9, 3.0), title="Another")
    with monkeypatch.context() as m:
        real, n = look._stamp, iter(range(10**6))
        m.setattr(look, "_stamp", lambda p: (next(n), 0.0) if str(p) == str(copy) else real(p))
        assert music.project.scan().waiting == 1
    song = music.tracks[music.b]
    assert song.found and (song.title, song.path) == ("Song b", str(copy))
    assert music.project.scan().lost == [music.b] and music.tracks[music.b].title == "Song b"


def test_another_sound_under_the_old_name(music):
    write(music.folder / "b.flac", 9)
    result = music.project.scan()
    new = music.song("b.flac") if music.tracks[music.b].found else next(t for t, s in music.tracks.items() if s.found and
                                                                       s.path.endswith("b.flac"))
    assert result.added == 1 and result.lost == [music.b] and new not in (music.a, music.b, music.c)
    assert music.all_there(music.b) and not music.project.store.exists(new)
    assert [t.id for t in music.project.library.pending(music.project.cfg.key)] == [new]
    write(music.folder / "found.flac", 1)                       # the old sound turns up again
    assert music.project.scan().back == 1 and music.tracks[music.b].path == str(music.folder / "found.flac")


def test_back_in_its_old_place_with_another_title(music):
    """Another song's file lay there for a while. (Found by rules about random stories of files.)"""
    file, away = music.folder / "b.flac", music.data / "away.flac"
    shutil.copy2(file, away)
    write(file, 9)
    assert music.project.scan().lost == [music.b]
    tag(away, title="Better")
    away.replace(file)
    assert music.project.scan().back == 1
    assert music.tracks[music.b].path == str(file) and music.tracks[music.b].title == "Better"
    assert not music.project.scan().changed


def test_another_sound_in_a_file_as_large_and_as_old(tmp_path):
    """Size and date only stand in for a fingerprint that cannot be compared."""
    music = Music(tmp_path)
    one, two = (write(tmp_path / f"{seed}.wav", seed) for seed in (7, 8))
    for file in (one, two):
        os.utime(file, (1e9, 1e9))
    assert one.stat().st_size == two.stat().st_size
    here = one.rename(music.folder / "one.wav")
    music.project.scan()
    music.work(old := music.song("one.wav"))
    here.unlink()
    two.rename(music.folder / "two.wav")
    result = music.project.scan()
    assert result.added == 1 and result.lost == [old]
    music.project.close()


def test_two_files_without_a_sound_are_two_songs(music):
    """Of what cannot be read there is nothing to know it by."""
    for name in ("x", "y"):
        (music.folder / f"{name}.flac").write_bytes(b"no music " + name.encode())
    assert music.project.scan().added == 2 and len(music.tracks) == 5
    assert [music.tracks[music.song(f"{name}.flac")].sound for name in ("x", "y")] == ["", ""]


def test_moved_over_another_song_with_other_tags(music):
    """All between two looks."""
    (music.folder / "b.flac").replace(music.folder / "a.flac")
    tag(music.folder / "a.flac", title="Better")
    result = music.project.scan()
    b = music.tracks[music.b]
    assert (b.title, b.path) == ("Better", str(music.folder / "a.flac")) and (result.lost, result.moved) == ([music.a], 1)


def test_two_songs_with_one_sound(music):
    """As when a copy had become a song of its own, before songs were known by their sound: a file goes to the one that has none."""
    with music.project.library.db as db:
        db.execute("UPDATE tracks SET sound = (SELECT sound FROM tracks WHERE id = ?) WHERE id = ?", (music.b, music.c))
    (music.folder / "c.flac").unlink()
    assert music.project.scan().lost == [music.c]
    shutil.copy2(music.folder / "b.flac", music.folder / "z.flac")
    assert music.project.scan().back == 1 and music.tracks[music.c].path == str(music.folder / "z.flac")
    assert music.tracks[music.b].path == str(music.folder / "b.flac")


def test_two_files_change_names(music):
    a, b, x = music.folder / "a.flac", music.folder / "b.flac", music.folder / "x"
    a.rename(x), b.rename(a), x.rename(b)
    result = music.project.scan()
    assert (result.moved, result.added, result.lost) == (2, 0, [])
    assert music.tracks[music.a].path == str(b) and music.tracks[music.b].path == str(a)
    assert music.tracks[music.a].title == "Song a"


def test_a_song_without_work_has_nothing_to_lose(music):
    new = write(music.folder / "new.flac", 5)
    assert music.project.scan().added == 1 and len(music.tracks) == 4
    new.unlink()
    result = music.project.scan()
    assert result.lost == [] and len(music.tracks) == 3


@pytest.mark.parametrize("kind", ["analysis", "parts", "chords"])
def test_any_work_keeps_a_song(music, kind):
    file = write(music.folder / "new.flac", 5)
    p = music.project
    p.scan()
    new = music.song("new.flac")
    if kind == "analysis":
        p.library.record_features(new, "another", status="ok")
    elif kind == "parts":
        x = np.stack([sound(1)] * 2)
        save_parts(p.parts, new, 0.25 * np.stack([x] * 4), x)
    else:
        p.heard.save(new, "tsumugi", np.zeros((3, 170)), 0.0, 10.0)
    file.unlink()
    assert p.scan().lost == [new] and new in music.tracks


# --- files that are being written -------------------------------------------------------------------

def test_a_file_still_being_copied_waits(music, monkeypatch):
    new = write(music.folder / "new.flac", 5)
    monkeypatch.setattr(look.time, "sleep", lambda s: s == look.WAIT and new.open("ab").write(b"more"))
    result = music.project.scan()
    assert result.waiting == 1 and result.added == 0 and len(music.tracks) == 3
    monkeypatch.undo()
    result = music.project.scan()
    assert result.waiting == 0 and result.added == 1


def test_a_file_written_to_during_the_look_waits(music, monkeypatch):
    new = write(music.folder / "new.flac", 5)
    os.utime(new, (1e9, 1e9))                                   # an old file, so nobody waits for it
    made = fingerprint.fingerprint
    monkeypatch.setattr(fingerprint, "fingerprint", lambda path: (made(path), Path(path).open("ab").write(b"x"))[0])
    result = music.project.scan()
    assert result.waiting == 1 and result.added == 0


def test_a_look_that_is_cancelled_goes_on_next_time(music, monkeypatch):
    monkeypatch.setattr(fingerprint, "BATCH", 2)
    for i in range(5):
        write(music.folder / f"new {i}.flac", 10 + i)

    def stop(stage, done, total):
        if total and done >= 2:
            raise Cancelled

    with pytest.raises(Cancelled):
        music.project.scan(stop)
    assert music.project.scan().added == 3 and len(music.tracks) == 8


# --- numbers, counts, forgetting ------------------------------------------------------------------------

def test_a_number_is_never_given_twice(music):
    last = max(music.tracks)
    music.project.forget([last])
    assert last not in music.tracks and not music.project.store.exists(last) and not music.project.parts.exists(last)
    assert last not in music.project.heard.ids("btc") and music.all_there(music.a, music.b)
    assert music.project.scan().added == 1                      # its file is there: a new song
    assert max(music.tracks) > last


def test_songs_that_are_not_found_are_not_waited_for(music):
    p = music.project
    write(music.folder / "new.flac", 5)
    p.scan()
    new = music.song("new.flac")
    p.library.record_features(new, "another", status="ok")
    p.library.record_features(music.c, p.cfg.key, status="error", error="broken")
    assert p.library.stats(p.cfg.key) == {"tracks": 4, "ok": 2, "error": 1, "pending": 1, "lost": 0}
    for name in ("new.flac", "b.flac", "c.flac"):
        (music.folder / name).unlink()
    p.scan()
    assert p.library.stats(p.cfg.key) == {"tracks": 4, "ok": 2, "error": 0, "pending": 0, "lost": 3}
    assert p.library.pending(p.cfg.key, retry_errors=True) == [] == p.library.errors(p.cfg.key)
    p.delete_work([music.a, music.b], ["parts", "chords"])
    assert p.to_separate([music.a, music.b]) == [music.a] == p.unheard([music.a, music.b], "btc")


# --- a catalogue from before songs were known by their sound -------------------------------------------------

OLD = """
CREATE TABLE tracks (id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, size INTEGER NOT NULL, mtime REAL NOT NULL, title TEXT,
    artist TEXT, album TEXT, added REAL NOT NULL, genre TEXT, year INTEGER, tracknumber INTEGER, duration REAL, guessed TEXT);
"""


@pytest.fixture
def old(music):
    """The same library, its catalogue put back as it was: songs 1 to 3, one in a selection made by hand."""
    lib = music.project.library
    hand = lib.add_selection("By hand", "manual", track_ids=[music.b])
    music.project.close()
    db = sqlite3.connect(music.data / "library.sqlite")
    db.execute("PRAGMA foreign_keys = OFF")
    db.executescript(OLD.replace("TABLE tracks", "TABLE new"))
    db.execute("INSERT INTO new SELECT t.id, t.path, f.size, f.mtime, title, artist, album, added, genre, year, tracknumber, "
               "duration, guessed FROM tracks t JOIN files f ON f.song = t.id")
    db.executescript("DROP TABLE joined; DROP TABLE files; DROP TABLE tracks; ALTER TABLE new RENAME TO tracks;")
    db.close()

    def reopen():
        music.project = Project(music.data)
        return music.project

    music.hand, music.reopen = hand, reopen
    return music


def test_an_old_catalogue_is_converted(old):
    p = old.reopen()
    assert sorted(old.tracks) == [old.a, old.b, old.c] and all(s.found and s.sound is None for s in old.tracks.values())
    assert p.analysed_ids() == [old.a, old.b, old.c] and p.library.selection_track_ids(old.hand) == [old.b]
    assert p.library.db.execute("PRAGMA foreign_key_check").fetchall() == []
    assert p.library.joined("chords") == p.library.joined("parts") == []        # they are not new
    p.scan()
    assert p.library.joined("chords") == p.library.joined("parts") == []
    p.library.forget([old.b])                                   # what belongs to a song still goes with it
    assert p.analysed_ids() == [old.a, old.c] and p.library.selection_track_ids(old.hand) == []


def test_a_copy_of_the_old_catalogue_is_kept(old):
    before = sqlite3.connect(old.data / "library.sqlite").execute("SELECT * FROM tracks").fetchall()
    old.reopen()
    copy = sqlite3.connect(old.data / BEFORE_SOUNDS)
    assert copy.execute("SELECT * FROM tracks").fetchall() == before and len(before) == 3
    made = (old.data / BEFORE_SOUNDS).stat().st_mtime_ns
    old.project.close()
    old.reopen()
    assert (old.data / BEFORE_SOUNDS).stat().st_mtime_ns == made


def test_the_first_look_makes_the_fingerprints(old):
    p = old.reopen()
    result = p.scan()
    assert not result.changed and result.unchanged == 3 and old.all_there(old.a, old.b, old.c)
    assert all(s.sound == fingerprint.fingerprint(s.path) for s in old.tracks.values())
    (old.folder / "b.flac").rename(old.folder / "z.flac")
    assert p.scan().moved == 1


def test_changes_made_before_the_first_look(old):
    """There is no fingerprint to know them by: a file that was renamed kept its size and date, one that was retagged its length."""
    (old.folder / "a.flac").rename(old.folder / "z.flac")
    tag(old.folder / "b.flac", title="Better " * 100)
    write(old.folder / "c.flac", 9, 3.0)
    result = old.reopen().scan()
    assert (result.moved, result.retagged, result.added, result.lost) == (1, 1, 1, [old.c])
    assert old.tracks[old.a].path == str(old.folder / "z.flac") and old.tracks[old.b].title.startswith("Better")
    assert old.all_there(old.a, old.b, old.c) and len(old.tracks) == 4


# --- ffmpeg ---------------------------------------------------------------------------------------------------

def test_another_ffmpeg_that_makes_the_same(music, monkeypatch):
    """A few songs of each kind of file are tried, and the others believed."""
    monkeypatch.setattr(look, "TRIED", 1)
    monkeypatch.setattr(fingerprint, "maker", lambda: "99")
    made, real = [], fingerprint.fingerprint
    monkeypatch.setattr(fingerprint, "fingerprint", lambda path: made.append(path) or real(path))
    assert not music.project.scan().changed and len(made) == 1
    by = {r[0] for r in music.project.library.db.execute("SELECT sound_by FROM tracks")}
    assert by == {"99"}
    music.project.scan()
    assert len(made) == 1


def test_another_ffmpeg_that_makes_one_of_them_otherwise(music, monkeypatch):
    """One of the songs tried is enough to make them all again."""
    monkeypatch.setattr(fingerprint, "maker", lambda: "99")
    made, real = [], fingerprint.fingerprint
    monkeypatch.setattr(fingerprint, "fingerprint", lambda path: made.append(path) or real(path) + "+" * str(path).endswith("b.flac"))
    assert not music.project.scan().changed and len(made) > 3
    assert music.tracks[music.b].sound.endswith("+") and not music.tracks[music.a].sound.endswith("+")


def test_another_ffmpeg_that_makes_others(music, monkeypatch):
    monkeypatch.setattr(fingerprint, "maker", lambda: "99")
    real = fingerprint.of_packets
    monkeypatch.setattr(fingerprint, "of_packets", lambda hashes: real([*hashes[:3], *hashes]))
    tag(music.folder / "a.flac", title="Better")                # changed at the same time: known by its length
    result = music.project.scan()
    assert result.retagged == 1 and result.added == 0 and result.lost == []
    assert all(s.sound == fingerprint.fingerprint(s.path) for s in music.tracks.values())
    (music.folder / "b.flac").rename(music.folder / "z.flac")
    assert music.project.scan().moved == 1


@pytest.mark.parametrize("same", [True, False])
def test_another_ffmpeg_does_not_ask_the_file_in_the_place_of_a_lost_song(music, monkeypatch, same):
    """That is another song's."""
    (music.folder / "a.flac").rename(music.folder.parent / "away.flac")
    write(music.folder / "a.flac", 9, 3.0)
    assert music.project.scan().lost == [music.a]
    was = music.tracks[music.a].sound
    monkeypatch.setattr(fingerprint, "maker", lambda: "99")
    if not same:
        real = fingerprint.of_packets
        monkeypatch.setattr(fingerprint, "of_packets", lambda hashes: real([*hashes[:3], *hashes]))
    made, real_one = [], fingerprint.fingerprint
    monkeypatch.setattr(fingerprint, "fingerprint", lambda path: made.append(path) or real_one(path))
    assert not music.project.scan().changed and music.tracks[music.a].sound == was
    assert len(made) == (3 if same else 4)                      # (one tried in vain, and then all three that are there)
    if same:                                                    # (what an old version made can be compared with nothing)
        (music.folder.parent / "away.flac").rename(music.folder / "back.flac")
        assert music.project.scan().back == 1 and music.all_there(music.a)


def test_without_ffmpeg(music, monkeypatch):
    """Files are then known by their name, size, date and length."""
    monkeypatch.setattr(fingerprint, "maker", lambda: "")
    monkeypatch.setattr(fingerprint, "fingerprint", lambda path: pytest.fail("there is no ffmpeg"))
    (music.folder / "a.flac").rename(music.folder / "z.flac")
    tag(music.folder / "b.flac", title="Better")
    write(music.folder / "new.flac", 5)
    result = music.project.scan()
    assert (result.moved, result.retagged, result.added, result.lost) == (1, 1, 1, [])


def test_only_some_folders(tmp_path):
    """A look at one folder says nothing of the songs in the others."""
    write(tmp_path / "one" / "a.flac", 1), write(tmp_path / "two" / "b.flac", 2)
    lib = Library(tmp_path / "data")
    lib.scan([tmp_path / "one", tmp_path / "two"])
    assert lib.scan([tmp_path / "one"], complete=True).lost == []       # not listed, but it is there
    (tmp_path / "two" / "b.flac").unlink()
    result = lib.scan([tmp_path / "one"])
    assert result.unchanged == 1 and result.lost == [] and all(t.found for t in lib.tracks())
    lib.close()
