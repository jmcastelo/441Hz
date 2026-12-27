"""Playlists that are read, and folders, files and playlists that are dropped: which songs they are."""

import os

import pytest

from hz441.collection import Collection
from hz441.dropped import Finder, around, find_songs, outside, sort_out
from hz441.library import Track
from hz441.playlist import Entry, read_playlist, write_m3u


class TestPlaylists:
    @staticmethod
    def read(tmp_path, name, text, encoding="utf-8"):
        (tmp_path / name).write_bytes(text.encode(encoding))
        return read_playlist(tmp_path / name)

    def test_what_is_written_is_read(self, tmp_path):
        entries = [Entry("/m/Björk/01.flac", "Björk – Hunter", 255.0), Entry("/m/b.mp3", "B", -1.0, 12.5, 30.25)]
        write_m3u(tmp_path / "a.m3u8", entries)
        assert read_playlist(tmp_path / "a.m3u8") == entries

    def test_relative_to_the_playlist(self, tmp_path):
        got = self.read(tmp_path, "a.m3u", "x/y.mp3\n\n# a remark\n../z.flac\n./w.ogg\n")
        assert [e.path for e in got] == [f"{tmp_path}/x/y.mp3", f"{tmp_path.parent}/z.flac", f"{tmp_path}/w.ogg"]
        assert {e.title for e in got} == {""} and {e.duration for e in got} == {-1.0}

    def test_titles_go_with_their_own_file(self, tmp_path):
        got = self.read(tmp_path, "a.m3u", "#EXTM3U\n#EXTINF:12,One, two\n/a.mp3\n/b.mp3\n#EXTINF:-1 tvg-id=x,Three\n/c.mp3\n#EXTINF:,\n/d.mp3")
        assert [(e.title, e.duration) for e in got] == [("One, two", 12.0), ("", -1.0), ("Three", -1.0), ("", -1.0)]

    def test_letters_of_older_ones(self, tmp_path):
        assert self.read(tmp_path, "a.m3u", "/m/Beyoncé.mp3", "cp1252")[0].path == "/m/Beyoncé.mp3"
        assert self.read(tmp_path, "b.m3u", "\ufeff/m/Beyoncé.mp3")[0].path == "/m/Beyoncé.mp3"

    def test_addresses(self, tmp_path):
        got = self.read(tmp_path, "a.m3u", "file:///m/a%20b.mp3\nFILE:///C:/Music/x.mp3\nhttp://radio.org/live\n")
        assert [e.path for e in got] == ["/m/a b.mp3", "C:/Music/x.mp3", "http://radio.org/live"]

    def test_from_windows(self, tmp_path):
        got = self.read(tmp_path, "a.m3u", "D:\\Music\\Queen\\01 Mustapha.mp3\r\nQueen\\02.mp3\r\n")
        assert [e.path for e in got] == ["D:/Music/Queen/01 Mustapha.mp3", f"{tmp_path}/Queen/02.mp3"]

    def test_pls(self, tmp_path):
        got = self.read(tmp_path, "a.PLS", "[playlist]\nFile10=/j.mp3\nfile2 = b.mp3 \nTitle2=B\nLength2=100\nTitle3=no file\nNumberOfEntries=2")
        assert got == [Entry(f"{tmp_path}/b.mp3", "B", 100.0), Entry("/j.mp3", "")]

    def test_xspf(self, tmp_path):
        got = self.read(tmp_path, "a.xspf", '<?xml version="1.0"?><playlist version="1" xmlns="http://xspf.org/ns/0/"><trackList><track>'
                        "<location>file:///m/a%20b.flac</location><creator>X</creator><title>Y</title><duration>271066</duration></track>"
                        "<track><title>nowhere</title></track><track><location>c%20d.ogg</location></track></trackList></playlist>")
        assert got == [Entry("/m/a b.flac", "X - Y", 271.066), Entry(f"{tmp_path}/c d.ogg", "")]

    @pytest.mark.parametrize("name", ["none.m3u", "bad.xspf"])
    def test_what_cannot_be_read(self, tmp_path, name):
        (tmp_path / "bad.xspf").write_text("<playlist>")
        with pytest.raises(ValueError, match=name):
            read_playlist(tmp_path / name)


def collection(**places) -> Collection:
    """Songs 1, 2, … that lie in these places; `s4=[…]` is song 4."""
    songs = {int(k[1:]): Track(int(k[1:]), p[0], f"Title {k[1:]}", "X", None, duration=100.0 * int(k[1:])) for k, p in places.items()}
    return Collection(songs, {int(k[1:]): p for k, p in places.items()}, ["/m"])


class TestWhichSongs:
    def test_the_same_place(self):
        f = Finder(collection(s1=["/m/a/01.mp3", "/m/copy/01.mp3"], s2=["/m/b/01.mp3"]))
        assert [f.find(Entry(p, "")) for p in ("/m/copy/01.mp3", "/m/b/01.mp3")] == [1, 2]

    def test_another_computer(self):
        """The place that ends most alike, if it is only one."""
        f = Finder(collection(s1=["/m/Queen/Jazz/01.mp3"], s2=["/m/Queen/News/01.mp3"], s3=["/m/Pixies/Jazz/01.mp3"], s4=["/m/x/odd.mp3"]))
        assert f.find(Entry("D:/Music/queen/Jazz/01.MP3", "")) == 1 and f.find(Entry("/home/other/Pixies/Jazz/01.mp3", "")) == 3
        assert f.find(Entry("/away/Jazz/01.mp3", "")) is None                       # 1 or 3
        assert f.find(Entry("/away/odd.mp3", "")) == 4 and f.find(Entry("/away/other.mp3", "")) is None

    def test_a_name_that_is_not_as_long_is_another_song(self):
        f = Finder(collection(s1=["/m/a/01.mp3"], s2=["/m/b/01.mp3"]))
        assert f.find(Entry("/away/01.mp3", "", 201.5)) == 2 and f.find(Entry("/away/01.mp3", "", 300.0)) is None

    def test_a_file_that_got_another_name(self):
        f = Finder(collection(s1=["/m/a.mp3"], s2=["/m/b.mp3"]))
        assert f.find(Entry("/m/old name.mp3", "x - title 2")) == 2 and f.find(Entry("/m/old name.mp3", "X – Title 2", 201.0)) == 2
        assert f.find(Entry("/m/old name.mp3", "X – Title 2", 90.0)) is None and f.find(Entry("/m/old name.mp3", "Title 2")) is None

    def test_two_with_one_title(self):
        c = collection(s1=["/m/a.mp3"], s2=["/m/b.mp3"])
        c.songs[1] = Track(1, "/m/a.mp3", "Title 2", "X", None, duration=100.0)
        assert Finder(c).find(Entry("/gone.mp3", "X - Title 2")) is None and Finder(c).find(Entry("/gone.mp3", "X - Title 2", 100.0)) == 1


class TestWhatWasDropped:
    @pytest.fixture
    def folder(self, tmp_path):
        for name in ("a/1.mp3", "a/2.flac", "b/3.mp3", "text.txt", "none.m3u"):
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).touch()
        (tmp_path / "list.m3u").write_text("a/1.mp3\nb/3.mp3\nb/gone.mp3\n")
        return os.path.realpath(tmp_path)

    def test_what_they_are(self, folder):
        d = sort_out([f"{folder}/{n}" for n in ("a", "b/3.mp3", "b/3.mp3", "list.m3u", "text.txt", "none.m3u", "gone.mp3")])
        assert d.folders == [f"{folder}/a"] and d.files == [f"{folder}/b/3.mp3", f"{folder}/gone.mp3"]
        assert [os.path.basename(e.path) for e in d.entries] == ["1.mp3", "3.mp3", "gone.mp3"]
        assert [(os.path.basename(p), why.split(",")[0]) for p, why in d.unusable] == [
            ("text.txt", "This is neither a folder"), ("none.m3u", "There are no songs in this playlist")]
        assert [p[len(folder) + 1:] for p in d.paths] == ["a", "b/3.mp3", "gone.mp3", "a/1.mp3", "b/3.mp3"]

    def test_a_playlist_that_leads_through_a_link(self, folder):
        os.symlink(f"{folder}/b", f"{folder}/link")
        with open(f"{folder}/list.m3u", "w") as f:
            f.write("link/3.mp3")
        assert sort_out([f"{folder}/list.m3u"]).entries[0].path == f"{folder}/b/3.mp3"

    def test_what_is_in_no_music_folder(self, folder):
        assert outside([f"{folder}/a", f"{folder}/ab", f"{folder}/b/3.mp3"], [f"{folder}/a"]) == [f"{folder}/ab", f"{folder}/b/3.mp3"]
        assert around([f"{folder}/a/1.mp3", f"{folder}/a/2.flac", f"{folder}/b/3.mp3"]) == [f"{folder}/a", f"{folder}/b"]
        assert around([f"{folder}/a/1.mp3", f"{folder}/text.txt"]) == [folder]

    def test_the_songs(self, folder):
        c = collection(s1=[f"{folder}/a/1.mp3"], s3=[f"{folder}/b/3.mp3"])
        songs, missing = find_songs(sort_out([f"{folder}/list.m3u", f"{folder}/a/1.mp3", f"{folder}/a/2.flac"]), c)
        assert songs == {1, 3} and [name for name, _ in missing] == [f"{folder}/a/2.flac", f"{folder}/b/gone.mp3"]
        assert "not in your music folders" in missing[0][1] and "Neither the file" in missing[1][1]
