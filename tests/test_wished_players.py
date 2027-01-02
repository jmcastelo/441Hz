"""Who plays in a patchwork, as one wishes from moment to moment (M57): nobody, somebody else, a solo with its own harmony."""

import dataclasses
import re

import numpy as np
import pytest

from hz441.parts import PARTS
from hz441.parts_walk import LEADS, LOOK, LOOK_FOR, PartsWalk
from hz441.wishes import Mark, Row

from test_bands import EVERYONE, PIANO, SAX, twice, with_instruments
from test_parts_walk import STEADY, check
from test_wished_walks import ROOMY, fell, wished

@pytest.fixture(scope="module")
def songs():
    return with_instruments()


def who(lane, *marks):
    return Row("who", marks, lane)


def between(w, lane, a, b):
    """The pieces of a lane that sound from the walk's beat a to b."""
    return [p for p in w.plan.lanes[lane].pieces if p.on < b and a < p.on + p.beats]


# --- nobody -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("options", [ROOMY, STEADY], ids=["following", "steady"])
@pytest.mark.parametrize("lane", PARTS)
def test_nobody_from_one_moment_to_another(songs, lane, options):
    w = wished(songs, who(lane, Mark(20, ""), Mark(45)), options=options, seconds=80)
    check(songs, w, gaps=True)
    a, b = fell(w).values()
    pieces = w.plan.lanes[lane].pieces
    assert not between(w, lane, a, b) and any(p.on + p.beats == a for p in pieces) and any(p.on == b for p in pieces)
    assert all(between(w, other, a, b) for other in PARTS if other != lane) and w.time >= 80
    assert all(told.why == "" for told in w.plan.told)


@pytest.mark.parametrize("lane", PARTS)
def test_nobody_at_the_start(songs, lane):
    w = wished(songs, who(lane, Mark(0, ""), Mark(15)), seconds=50)
    check(songs, w, gaps=True)
    assert w.plan.lanes[lane].pieces[0].on == fell(w)[1] > 0 and all(w.plan.lanes[other].pieces[0].on == 0 for other in PARTS if other != lane)
    assert [told.why for told in w.plan.told] == ["", ""]


def test_a_song_that_is_not_heard_is_no_known_song(songs):
    """Where few songs are wanted, the lanes come back to those that they have played."""
    w = wished(songs, who("rest", Mark(0), Mark(12, "")), seconds=50)
    heard = {int(songs.name[songs.song[p.row]]) for p in w.plan.lanes["rest"].pieces}
    assert w.home["rest"] == heard and int(songs.name[songs.song[w.last["rest"].row]]) not in heard


def test_nobody_in_a_very_short_walk(songs):
    """What is not heard ends with it."""
    w = wished(songs, who("rest", Mark(0, "")), length=6, more=500, options=dataclasses.replace(STEADY, piece=8.0))
    check(songs, w, gaps=True)
    assert set(w.ends.values()) == {w.limit} and w.last["rest"].beats == w.limit


@pytest.mark.parametrize("options", [ROOMY, STEADY], ids=["following", "steady"])
@pytest.mark.parametrize("seconds", [50, 54, 60])
def test_nobody_to_the_end(songs, options, seconds):
    """It is as long as it was to be, though a lane has stopped long before."""
    w = wished(songs, who("rest", Mark(30, "")), length=seconds, more=500, options=options)
    check(songs, w, gaps=True)
    assert w.ended and not w.short and abs(w.plan.length - seconds) < 3 and w.plan.lanes["rest"].pieces[-1].at < 30
    assert set(w.ends.values()) == {w.limit}


def test_the_others_follow_a_harmony_that_is_not_heard(songs):
    """Bass and tune agree with each other as if it were there; what they went by may be heard later."""
    w = wished(songs, who("rest", Mark(20, ""), Mark(60)), seconds=70, options=ROOMY)
    a, b = fell(w).values()
    agreement = [1 - p.distance for lane in ("bass", "voice") for p in between(w, lane, a + 16, b) if p.on >= a]
    assert np.mean(agreement) > 0.5 and len(w.sounding) >= b == w.plan.lanes["rest"].pieces[-2].on or w.plan.lanes["rest"].pieces[-1].on >= b
    unheard = np.setdiff1d(w.carried[a:b], [row for p in w.plan.lanes["rest"].pieces for row in range(p.row, p.row + p.beats)])
    assert len(unheard) and not w.played["rest"][unheard].any()


def test_a_drummer_who_comes_later_keeps_the_starting_groove(songs):
    """There is no last piece to compare with."""
    w = PartsWalk(songs, 0, ROOMY)
    rows = np.array([0, 160, 480])
    n = 8
    want = [-0.6 * np.mean([np.linalg.norm(songs.groove[row + k] - songs.groove[k]) for k in range(n)]) for row in rows]
    assert w._groove(rows, 16, None) == pytest.approx(want)


# --- somebody else ------------------------------------------------------------------------------------


@pytest.mark.parametrize("lane, name", [("rest", "piano"), ("voice", "saxophone"), ("drums", "percussion")])
def test_an_instrument_from_a_moment_on(songs, lane, name):
    """Though the options do not have it."""
    w = wished(songs, who(lane, Mark(20, name), Mark(50, lane)), seconds=70, options=ROOMY)
    check(songs, w, gaps=True)
    a, b = fell(w).values()
    assert {p.source for p in between(w, lane, a, b)} == {name} and {p.source for p in w.plan.lanes[lane].pieces if p.on < a or p.on >= b} == {lane}
    assert not twice(w) and all(told.why == "" for told in w.plan.told)


def test_the_options_say_who_plays_where_it_is_free(songs):
    w = wished(songs, who("voice", Mark(20, "voice"), Mark(50)), seconds=90, options=dataclasses.replace(ROOMY, **EVERYONE))
    a, b = fell(w).values()
    assert {p.source for p in between(w, "voice", a, b)} == {"voice"} and {p.source for p in w.plan.lanes["voice"].pieces} > {"voice"}


@pytest.mark.parametrize("lane, name, words", [("rest", "organ", "organ: in no song"), ("rest", "trumpet,organ", "trumpet or organ: in no song"),
                                               ("voice", "organ", "organ that leads: in no"), ("voice", "trumpet,organ", "organ that lead: in no")])
def test_an_instrument_that_no_song_has(songs, lane, name, words):
    """Those of the options play."""
    w = wished(songs, who(lane, Mark(20, name)), seconds=50)
    check(songs, w)
    assert {p.source for p in w.plan.lanes[lane].pieces} == {lane}
    assert re.search(words, w.plan.told[0].why, re.IGNORECASE)


def test_an_instrument_that_fits_nowhere(songs):
    """There is one, but at a tempo out of reach."""
    slow = songs.durations.copy()
    slow[np.repeat(SAX, 160)] *= 3
    m = with_instruments(durations=slow, times=np.concatenate([np.cumsum(slow[k:k + 160]) - slow[k] for k in range(0, len(slow), 160)]))
    w = wished(m, who("voice", Mark(20, "saxophone")), seconds=50)
    assert {p.source for p in w.plan.lanes["voice"].pieces} == {"voice"} and "leads: none that fits here" in w.plan.told[0].why


def test_the_start_is_played_by_whom_one_asks_for(songs):
    """The starting song has a piano; its tune is a singer's, so somebody else's song has the saxophone."""
    assert PIANO[0] and not SAX[0]
    w = wished(songs, who("rest", Mark(0, "piano")), who("voice", Mark(0, "saxophone")), seconds=40)
    first, tune = (w.plan.lanes[lane].pieces[0] for lane in ("rest", "voice"))
    assert (first.source, first.track_id, first.on) == ("piano", 100, 0) and (tune.source, tune.on) == ("saxophone", 0) and tune.track_id != 100
    own = songs.sounding_notes("piano")[:first.beats]           # (the tune was chosen beside it)
    assert (w.playing[:first.beats] == own).all() and (own != songs.sounding_notes("rest")[:first.beats]).any()


def test_the_harmony_of_the_start_cannot_always_be_changed(songs):
    w = wished(songs, who("rest", Mark(0, "piano")), seconds=40, row=160)           # (the second song has none)
    assert w.plan.lanes["rest"].pieces[0].source == "rest" and "starts with this song" in w.plan.told[0].why
    assert w.plan.lanes["rest"].pieces[1].source == "piano"


def test_who_cannot_play_there(songs):
    with pytest.raises(ValueError, match="flute"):
        wished(songs, who("voice", Mark(0, "flute")))


def test_the_harmony_is_chosen_with_the_solo_in_mind(songs, monkeypatch):
    """More of its next pieces are looked at, as solos fit few of them."""
    looked = {}
    before = PartsWalk._choose

    def choose(self, *args, look=LOOK, **kwargs):
        if kwargs.get("company"):
            looked[self.ends["rest"]] = look
        return before(self, *args, look=look, **kwargs)
    monkeypatch.setattr(PartsWalk, "_choose", choose)
    w = wished(songs, who("voice", Mark(16, "saxophone"), Mark(40, "voice,saxophone")), seconds=60)
    a, b = fell(w).values()
    assert {look for beat, look in looked.items() if a <= beat < b} == {LOOK_FOR} != {LOOK} == {look for beat, look in looked.items() if beat >= b}


def test_another_piece_is_played_by_whom_one_asks_for(songs):
    w = wished(songs, who("voice", Mark(0, "saxophone")), seconds=60)
    old = w.plan.lanes["voice"].pieces[2]
    new = w.another(old)
    assert old.source == new.source == "saxophone" and new.track_id != old.track_id


# --- a solo with its own harmony ----------------------------------------------------------------------


def test_a_solo_brings_its_harmony_along(songs):
    """The harmony is then a song in which it leads; the lane of the tune rests, or it would be heard twice."""
    w = wished(songs, who("voice", Mark(20, "saxophone", along=True), Mark(45, "voice")), seconds=70)
    check(songs, w, gaps=True)
    a, b = fell(w).values()
    solo = between(w, "rest", a, b)
    assert not between(w, "voice", a, b) and solo[0].on == a and solo[-1].on + solo[-1].beats == b
    assert all(p.source == "rest" and songs.leading(np.array([p.row]), p.beats, "saxophone")[0] >= LEADS for p in solo)
    assert w.plan.lanes["voice"].pieces[-1].on >= b and not any(told.why for told in w.plan.told)


def test_only_where_it_leads_somewhere(songs):
    """Else it plays over the harmony of another song, and that is told."""
    leads = dict(songs.leads, saxophone=np.zeros(len(songs.times), bool))
    leads["saxophone"][np.repeat(SAX, 160) & (np.arange(len(songs.times)) % 160 < 12)] = True       # (not for half of a piece of the harmony)
    w = wished(with_instruments(leads=leads), who("voice", Mark(20, "saxophone", along=True)), seconds=50)
    check(songs, w)
    assert not w.guide.solos and {p.source for p in w.plan.lanes["voice"].pieces[2:]} >= {"saxophone"}
    assert "harmony of another song" in w.plan.told[0].why
    w = wished(songs, who("voice", Mark(20, "organ", along=True)), seconds=60)
    assert "in no song" in w.plan.told[0].why                                           # (which is worse)


def test_its_harmony_is_chosen_with_the_bass_in_mind(songs, monkeypatch):
    """No other tune comes over it."""
    others = {}
    before = PartsWalk._company

    def company(self, lead, beats, lanes):
        others.setdefault(self.ends["rest"], set()).add(lanes)
        return before(self, lead, beats, lanes)
    monkeypatch.setattr(PartsWalk, "_company", company)
    w = wished(songs, who("voice", Mark(16, "saxophone", along=True), Mark(40, "voice")), seconds=60)
    assert w.guide.solos and all(lanes == ({("bass",)} if t in w.guide.solos else {("bass", "voice")}) for t, lanes in others.items())


def test_the_starting_song_may_have_the_solo(songs):
    row = 3 * 160
    w = wished(songs, who("voice", Mark(0, "saxophone", along=True), Mark(12, "voice")), seconds=40, row=row)
    assert w.guide.solos[0] == w.plan.lanes["rest"].pieces[0].beats and w.plan.lanes["voice"].pieces[0].on == fell(w)[1]


@pytest.mark.parametrize("options", [ROOMY, dataclasses.replace(STEADY, piece=8.0)], ids=["following", "steady"])
def test_the_starting_tune_ends_where_a_solo_comes(songs, options):
    """The starting song has no saxophone; its singer, asked for too, would sing on over that of the next."""
    assert not SAX[0]
    w = wished(songs, who("voice", Mark(0, "voice,saxophone", along=True)), seconds=40, options=options)
    start = min(w.guide.solos)
    check(songs, w, gaps=True)
    assert start > 0 and [p.on for p in between(w, "voice", 0, start)][:1] == [0]
    assert not any(between(w, "voice", a, b) for a, b in w.guide.solos.items())


def test_not_if_only_its_piano_is_heard(songs):
    """The saxophone of the starting song would not be."""
    row = 15 * 160
    assert PIANO[15] and SAX[15]
    w = wished(songs, who("voice", Mark(0, "saxophone", along=True)), who("rest", Mark(0, "piano"), Mark(12, "rest")), seconds=40, row=row)
    assert w.plan.lanes["rest"].pieces[0].source == "piano" and 0 not in w.guide.solos and w.plan.lanes["voice"].pieces[0].on == 0


def test_another_solo(songs):
    w = wished(songs, who("voice", Mark(16, "saxophone", along=True)), Row("loudness", (Mark(16, -1),), "bass"), seconds=60)
    old = next(p for p in w.plan.lanes["rest"].pieces if p.on in w.guide.solos)
    bass = next(p for p in w.plan.lanes["bass"].pieces if p.on == old.on)
    new = w.another(old)
    assert new.track_id != old.track_id and songs.leading(np.array([new.row]), new.beats, "saxophone")[0] >= LEADS and new.source == "rest"
    assert w.another(bass).source == "bass"


def test_another_solo_is_heard_whoever_else_is_asked_for(songs):
    """The whole harmony of its song comes with it, not only a piano."""
    w = wished(songs, who("voice", Mark(16, "saxophone", along=True)), who("rest", Mark(16, "piano")), seconds=60)
    old = next(p for p in w.plan.lanes["rest"].pieces if p.on in w.guide.solos)
    assert old.source == w.another(old).source == "rest"


def test_no_solo_over_nobody(songs):
    """A harmony that is not heard cannot bring the solo."""
    w = wished(songs, who("voice", Mark(16, "saxophone", along=True)), who("rest", Mark(16, "")), seconds=50)
    a = fell(w)[0]
    assert not w.guide.solos and {p.source for p in between(w, "voice", a, a + 40)} == {"saxophone"}
