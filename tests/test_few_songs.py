"""*Few songs* (M57): mixed walks that come back to the songs they have played."""

import dataclasses

import numpy as np
import pytest

from hz441.parts import PARTS
from hz441.parts_walk import FEW, PartsWalk

from helpers import pick
from test_parts_walk import PATCH, check, material
from test_walk_controls import app, controls  # noqa: F401 (fixtures)


@pytest.fixture(scope="module")
def songs():
    return material()


def walk(m, few, seconds=90, **options):
    w = PartsWalk(m, 0, dataclasses.replace(PATCH, mix_few=few, **options))
    w.more(seconds)
    return w


@pytest.fixture
def chosen(monkeypatch):
    """Walks that remember the songs they chose, in that order (`names`)."""
    made = PartsWalk._heard

    def remember(self, row, lane=""):
        made(self, row, lane)
        self.names = [*getattr(self, "names", []), (lane, int(self.material.name[self.material.song[row]]))]
    monkeypatch.setattr(PartsWalk, "_heard", remember)


def test_the_more_the_fewer(songs):
    """The number of songs, over a few walks. (These made-up songs fit so well that a little is much.)"""
    counts = [np.mean([len(walk(songs, few, seconds=60, seed=seed, mix_fit=False).plan.songs()) for seed in range(3)]) for few in (0, 0.05, 1)]
    assert counts[0] > 1.25 * counts[1] > 1.25 * counts[2]


def test_what_a_known_song_is_worth(songs):
    """In proportion to what is asked for; nothing to the others."""
    for few in (0.5, 1.0):
        w = walk(songs, few, seconds=20)
        names = songs.name[songs.song]
        assert w._known_songs()("voice", np.arange(len(names))) == pytest.approx(FEW * few * np.isin(names, list(set().union(*w.home.values()))))
    assert walk(songs, 0, seconds=20)._known_songs() is None


def again(w):
    """(lane, whether the lane had played it before) of each choice of a song that one of the last `no_repeat` pieces had."""
    first = int(w.material.name[w.material.song[w.row]])
    out, recent, own = [], [first], {part: set() for part in PARTS}
    own["rest"].add(first)
    for lane, name in w.names:
        if name in recent[-w.options.no_repeat:]:
            out.append((lane, name in own[lane]))
        recent.append(name)
        own[lane].add(name)
    return out


def test_a_lane_comes_back_soon_to_its_own_songs_only(songs, chosen):
    """Not to one that another lane has just played: whole songs would sound again."""
    found = [x for seed in range(4) for x in again(walk(songs, 1.0, seed=seed))]
    assert found and all(own for _lane, own in found) and {lane for lane, _own in found} == set(PARTS)
    assert not [x for seed in range(4) for x in again(walk(songs, 0.0, seed=seed))]


def test_the_starting_song_is_the_harmonys(songs):
    w = PartsWalk(songs, 0, PATCH)
    assert w.home == {"drums": set(), "bass": set(), "rest": {int(songs.name[0])}, "voice": set()}
    w.more(60)
    for part in ("drums", "bass", "voice"):
        assert w.home[part] == {int(songs.name[songs.song[p.row]]) for p in w.plan.lanes[part].pieces if p.at > 0}


def test_the_harmony_moves_on(songs):
    """Never twice the same song running, or it would play on to its end."""
    for seed in range(4):
        lane = walk(songs, 1.0, seed=seed).plan.lanes["rest"].pieces
        assert all(a.track_id != b.track_id for a, b in zip(lane, lane[1:])) and len(lane) > 5


def test_the_walk_holds_together(songs):
    w = walk(songs, 1.0, seconds=300)
    check(songs, w)
    assert w.time >= 300


def test_another_piece_from_a_known_song(songs):
    """More often than without; and the lane may come back to the song from then on."""
    def known(few):
        w = walk(songs, few, no_repeat=2, mix_fit=False)
        ids, new = w.plan.songs(), [w.another(p) for p in w.plan.lanes["voice"].pieces[2:]]
        assert all(int(songs.name[songs.song[p.row]]) in w.home["voice"] for p in new)
        return np.mean([p.track_id in ids for p in new])
    assert known(1.0) > 0.8 > known(0.0)


def test_another_piece_may_be_a_neighbours(songs):
    """Of the songs that the lane has played itself, also one that sounds beside it; the harmony never."""
    def beside(few, part):
        w, found = walk(songs, few, mix_fit=False), 0
        for p in w.plan.lanes[part].pieces[1:]:
            near = {q.track_id for q in w.plan.pieces if q is not p and q.at <= p.at + p.length and q.at + q.length >= p.at}
            found += w.another(p).track_id in near
        return found
    assert beside(1.0, "drums") and not beside(0.0, "drums") and not beside(1.0, "rest")


def test_the_control_shows_in_a_patchwork(controls):  # noqa: F811
    c = controls
    for mix, there in (("patchwork", True), ("handover", False), ("off", False)):
        pick(c.parts.mix, mix)
        assert c.parts.few.isVisibleTo(c) is there
    c.parts.few.setValue(66)
    assert c.options().mix_few == 0.66
