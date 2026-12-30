"""What a wished walk asks its `Guide` (`hz441.parts_wishes`, M57), one question at a time: when a moment comes, how long a piece may be,
what is wished there, and what is told. Whole walks are in `test_wished_walks`."""

import dataclasses

import numpy as np
import pytest

from hz441.parts import PARTS
from hz441.parts_walk import BAR, NOTES, RAISED, Choice, PartsWalk, both
from hz441.parts_wishes import IN_KEY
from hz441.wishes import Mark, Row, Wishes

from test_bands import SAX, with_instruments
from test_parts_walk import BEATS, SONGS, STEADY, material
from test_wished_walks import ROOMY, cuts, fell, key, tempo, wished


@pytest.fixture(scope="module")
def songs():
    return material()


def walk(m, *rows, options=ROOMY, **changes):
    """A walk that has not begun; its unit is 16 beats."""
    return PartsWalk(m, 0, dataclasses.replace(options, **changes), wishes=Wishes(rows))


# --- when a moment comes ------------------------------------------------------------------------------


def test_the_time_of_beats_that_are_not_known_yet(songs):
    """They go on at the pace of the last two bars, or at that of what is about to come."""
    w = walk(songs, tempo(Mark(0, 120)))
    w.plan.grid[:] = np.cumsum([0] + [0.5] * 8 + [0.6] * 8).tolist()
    assert [w.guide._time(beat) for beat in (4, 10, 16, 20)] == pytest.approx([2, 5.2, 8.8, 11.2])
    w.guide._ahead = 0.4
    assert w.guide._time(20) == pytest.approx(10.4)


def test_before_the_first_piece_the_starting_songs_beats_count():
    """It may become slower soon; what comes after it is taken to be as fast as it is on the whole."""
    beat = np.full(SONGS * BEATS, 0.5)
    beat[24:BEATS] = 0.8
    times = np.concatenate([np.cumsum(beat[k:k + BEATS]) - beat[k] for k in range(0, len(beat), BEATS)])
    w = PartsWalk(material(durations=beat, times=times), 8, ROOMY, wishes=Wishes((tempo(Mark(0, 120)),)))
    assert [w.guide._nearest(t) for t in (0, 8, 8 + 16 * 0.8, 8 + 32 * 0.8)] == [0, 16, 32, 48]
    assert w.guide._nearest(1000) == round(1000 / w.plan.beat / BAR) * BAR


def test_how_many_beats_are_left(songs):
    """Those at the tempo that it has, and after a mark for another, those at that."""
    marks = Mark(2, 120), Mark(10, 100), Mark(16), Mark(20, 100), Mark(26, 125, glide=True), Mark(30, 120)
    w = walk(songs, tempo(*marks), mix_stretch=0.3)
    w.plan.grid[:] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    assert w.guide.beats_to(9.0, 0.5) == pytest.approx(10) and w.guide.beats_to(16.0, 0.5) == pytest.approx(12 + 6 / 0.6)
    assert w.guide.beats_to(28.0, 0.5) == pytest.approx(12 + 16 / 0.6 + 2 / 0.48)
    assert walk(songs).guide.beats_to(10.0, 0.4) == pytest.approx(25)


def test_a_mark_stays_where_the_harmony_put_it(songs):
    """Whatever comes after it: another bar may turn out to be nearer."""
    w = walk(songs, key(Mark(20.0, 3), Mark(40.0, 4), Mark(60.0, 5)))
    w.plan.grid[:] = (np.arange(49) * 0.5).tolist()
    w.ends["rest"] = 48
    w.guide.settle(32, {20.0: 44, 40.0: 80, 60.0: 30})
    assert w.guide.fell == {20.0: 48, 60.0: 30}                 # (it ended for the first; it has not got to the second; one had passed)
    w.plan.grid[:] = (np.arange(97) * 0.4).tolist()
    assert [w.guide.beat_of(0, k) for k in range(3)] == [48, 100, 30]
    w.guide.settle(48, {20.0: 60})
    assert w.guide.fell[20.0] == 48


# --- how long a piece may be --------------------------------------------------------------------------


@pytest.mark.parametrize("left, beats", [(4, 4), (16, 16), (20, 12), (24, 16), (40, 16)], ids=["a bar", "a piece", "two halves", "more", "far"])
def test_room_before_a_change(songs, left, beats):
    w = walk(songs, Row("busy", (Mark(0, 0.5), Mark(50, 0.9)), "bass"), options=STEADY, piece=8.0, mix_beat=0.5)
    w.ends["bass"] = 100 - left
    assert w.guide.room("bass", 16) == beats and w.guide.room("drums", 16) == 16


def test_the_tune_ends_where_a_solo_of_the_harmony_begins(songs):
    """And goes on where it ends."""
    w = walk(songs, Row("busy", (Mark(0, 0.5),), "voice"))
    w.guide.solos[64] = 96
    for t, left in ((52, 12), (88, 8), (96, 16)):
        w.ends.update(voice=t, bass=t)
        assert w.guide.room("voice", 16) == left and w.guide.room("bass", 16) == 16


def test_a_solo_begins_and_ends_with_a_piece_of_the_harmony():
    """If it brings that along."""
    marks = Mark(0, "voice"), Mark(10, "saxophone"), Mark(20, "piano", along=True), Mark(30, "voice"), Mark(40, "saxophone")
    w = walk(with_instruments(), Row("who", marks, "voice"))
    assert w.guide._jumps("rest") == [(0, 2), (0, 3)] and w.guide._jumps("bass") == []


BARS = 10.0 + 2 * np.arange(1, 7)       # when the bars of a piece that starts at 10 s end; it was to have four


@pytest.mark.parametrize("at, beat, beats", [
    (14.2, 24, 8),                      # its own beats get there sooner than was expected
    (18.0, 24, 16),
    (21.7, 32, 24),                     # or later: it goes on
    (21.7, 36, 16),                     # not expected in this piece at all
    (15.0, 16, 16),                     # it has passed
])
def test_how_much_of_a_piece_is_taken_for_a_mark(songs, at, beat, beats):
    w = walk(songs, key(Mark(at, 3)))
    w.ends["rest"] = 16
    assert w.guide.fitted(16, {at: beat}, BARS) == beats


def test_a_mark_that_fell_is_not_waited_for(songs):
    w = walk(songs, key(Mark(14, 3), Mark(16, 4)))
    w.ends["rest"], w.guide.fell[14.0] = 16, 24
    assert w.guide.fitted(16, {14.0: 24}, BARS) == 16 and w.guide.fitted(16, {14.0: 24, 16.0: 32}, BARS) == 12


def test_how_far_a_piece_could_go_on(songs):
    """Two bars more at most, not past its song's end, nor over what was played."""
    w = walk(songs)
    row = 3 * BEATS

    def lasts(start):
        return w._could_last(Choice(start, 0, 1.0, 0.0, "rest"), 16)
    assert [lasts(row + k) for k in (0, BEATS - 20, BEATS - 16)] == [24, 20, 16]
    w.played["rest"][row + 20] = True
    assert lasts(row) == 20


@pytest.mark.slow("many walks: it is seldom that another bar is nearer")
@pytest.mark.parametrize("piece", [4.0, 8.0])
def test_a_mark_falls_near_its_moment_and_in_all_lanes(piece):
    """The harmony that comes may be much slower or faster than that before: its own beats say where the mark falls. After it another bar may
    turn out to be nearer, but the lanes have to change together."""
    speed = np.repeat(np.random.default_rng(1).uniform(0.42, 0.62, SONGS), BEATS)
    m = material(durations=speed, times=np.arange(SONGS * BEATS) % BEATS * speed)
    off = []
    for k in range(20):
        at = 20 + 1.7 * k
        w = wished(m, Row("loudness", (Mark(at, -5),)), seconds=at + 10, options=dataclasses.replace(
            ROOMY, piece=piece, mix_stretch=0.6, variety=5, seed=k))
        off.append(abs(w.plan.told[0].at - at))
        assert all(fell(w)[0] in cuts(w, part) for part in PARTS), at
    assert max(off) <= BAR / 2 * 0.62 + 1e-6


# --- what is wished there -----------------------------------------------------------------------------


def test_a_glide_is_asked_for_as_it_is_in_the_middle_of_a_piece(songs):
    w = walk(songs, Row("busy", (Mark(0, 0.0, glide=True), Mark(16, 1.0)), "bass"), options=STEADY, mix_beat=0.5)
    assert w.guide._value("busy", "bass", 0, 16) == pytest.approx(0.25) and w.guide._value("busy", "bass", 8, 16) == pytest.approx(0.5)


def test_steps_count_from_the_starting_songs_key(songs):
    w = wished(songs, key(Mark(0, 2, step=True)), seconds=30)
    own = int((songs.chances[:32] @ IN_KEY).sum(0).argmax())
    assert w.guide.key_at(0) == (own + 2) % 12


def test_a_key_that_was_once_counted_stays(songs):
    """What is heard after it does not change it."""
    w = wished(songs, key(Mark(20, 1, step=True)), seconds=60)
    was = w.guide.key_at(fell(w)[0])
    w.sounding[:] = np.eye(25, dtype=np.float32)[(was + 6) % 12]
    assert w.guide.key_at(fell(w)[0]) == was


def test_what_two_say_of_a_key_adds_up():
    a, b = (lambda source, rows, up: rows * up), (lambda source, rows, up: rows + 100)
    assert both(a, b)("rest", 3, 2) == 109 and both(None, b) is b and both(a, None) is a and both(None, None) is None


def test_the_key_counts_as_much_as_it_says(songs):
    """The choice takes a share of what is said of each key."""
    w = wished(songs, key(Mark(0, 6)), seconds=20)
    assert w._chords_wished(16, 16)("rest", np.array([320]), 1) * NOTES == pytest.approx(0.4 * songs.in_key(np.array([320]), 16, 5))


# --- how fast -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("beats, slowest, fastest", [
    ([], 0.5, 0.5),                                 # nobody: the walk's own beat
    ([0.50, 0.52], 0.50, 0.52),                     # fewer than five: where all of them can play
    ([0.40, 0.60], 0.60, 0.40),                     # nowhere both of them: where one can
    ([0.40, 0.42, 0.44, 0.50, 0.52, 0.54, 0.56], 0.44, 0.52),
    ([0.40, 0.41, 0.42, 0.60, 0.61, 0.62], 0.60, 0.42),         # not five anywhere, but three
], ids=["none", "both", "either", "five", "three"])
def test_as_fast_as_the_songs_there_are(beats, slowest, fastest):
    speed = np.append(beats, np.full(SONGS - len(beats), 0.5)).repeat(BEATS)
    m = material(durations=speed, times=np.arange(SONGS * BEATS) % BEATS * speed)
    w = walk(m, tempo(Mark(0, 100)), options=STEADY, mix_beat=0.5, mix_stretch=0.1)
    w.pool[:] = np.arange(SONGS) < len(beats)
    assert w.guide._slowest_and_fastest == pytest.approx((slowest * 1.1, fastest / 1.1), rel=0.002)


def test_an_instrument_that_no_song_has_carries_nothing(songs):
    w = walk(songs, tempo(Mark(0, 100)), options=STEADY, mix_harmony="rest,organ")
    assert w.guide._slowest_and_fastest == walk(songs, tempo(Mark(0, 100)), options=STEADY).guide._slowest_and_fastest


def test_a_steady_walk_has_its_own_tempo_until_the_first_mark(songs):
    own = PartsWalk(songs, 0, STEADY).plan.beat
    w = wished(songs, tempo(Mark(20, 130)), options=STEADY, seconds=40)
    assert np.diff(w.plan.grid)[:32] == pytest.approx(own) and np.diff(w.plan.grid)[60:] == pytest.approx(60 / 130)


# --- who ----------------------------------------------------------------------------------------------


def test_the_worst_that_happened_under_a_mark_is_told():
    """That somebody else had to play, rather than that they play over the harmony of another song."""
    w = walk(with_instruments(), Row("who", (Mark(0, "saxophone"),), "voice"))
    said = []
    for why, there in (("over another", True), ("none", False), ("over a third", True)):
        w.guide.not_there("voice", 0, why, there=there)
        said.append(w.guide.others[0, 0])
    assert said == ["over another", "none", "none"]
    w.guide.not_there("bass", 0, "nothing is wished of it")
    assert w.guide.others == {(0, 0): "none"}


def test_who_is_asked_for_may_play_on_in_the_same_song():
    """If nobody else has the instrument; even if nothing else was chosen in between."""
    m = with_instruments()
    level = dict(m.level, saxophone=np.where(m.song == 3, m.level["saxophone"], -90.0).astype(np.float32))
    assert SAX[3]
    w = wished(dataclasses.replace(m, level=level), Row("who", (Mark(10, "saxophone"),), "voice"), Row("who", (Mark(10, ""),), "bass"),
               Row("who", (Mark(10, ""),), "drums"), seconds=30, options=dataclasses.replace(ROOMY, mix_keys=6, mix_stretch=0.6))
    found = {(p.source, p.track_id) for p in w.plan.lanes["voice"].pieces if p.on >= fell(w)[0]}
    assert found == {("saxophone", 103)}


def test_an_instrument_has_to_hold_the_chords():
    """Also one that a mark asks for, and the rest where it may be compared with one."""
    m = with_instruments()
    w, s = walk(m), np.arange(0, 6 * BEATS, BEATS)
    plain = w._harmony(16)("rest", s)
    assert (w._harmony(16, ())("rest", s) == plain).all() and (w._harmony(16, ("rest",))("rest", s) == plain).all()
    for source in ("rest", "piano"):
        bare = plain - w._harmony(16, ("rest", "piano"))(source, s)
        assert np.ptp(bare) > 0 and np.allclose(bare / bare.max(), (1 - m.holds(s, 16, source)) / (1 - m.holds(s, 16, source)).max())


def test_whom_a_harmony_is_chosen_for(songs):
    """Not for a lane in which nobody plays; nor for a tune that it brings along."""
    w = wished(songs, Row("who", (Mark(0), Mark(10, "")), "bass"), seconds=30)
    lead = Choice(480, 0, 1.0, 0.0, "rest")
    assert w._company(lead, 16, ("bass",)) == 0 < w._company(lead, 16, ("voice",)) == w._company(lead, 16)


def test_the_company_plays_at_the_walks_tempo(songs, monkeypatch):
    """Where it glides, at the one that it has there."""
    paces = []
    offers = PartsWalk._offers
    monkeypatch.setattr(PartsWalk, "_offers", lambda self, lane, n, shut, pace, *a, **k: paces.append(pace) or offers(self, lane, n, shut, pace, *a, **k))
    w = wished(songs, tempo(Mark(0, 100, glide=True), Mark(60, 140)), options=STEADY, seconds=50)
    paces.clear()
    t = w.ends["rest"]
    w.guide.reach(t + 16)
    w._company(Choice(480, 0, 1.0, 0.0, "rest"), 16)
    assert paces == pytest.approx([(w.plan.when(t + w.unit) - w.plan.when(t)) / w.unit] * 2) and abs(paces[0] / w.plan.beat - 1) > 0.02


# --- what is told -------------------------------------------------------------------------------------


@pytest.mark.parametrize("marks, bars, why", [
    ((Mark(0, 120),), [150, 124, 170], ""),                                                 # one bar near it is enough
    ((Mark(0, 120),), [150, 128, 170], "the nearest is 128 beats a minute"),
    ((Mark(0, 100, glide=True), Mark(1e3, 100)), [100, 100, 120], "the nearest is 120 beats a minute"),       # a glide: where it gets to
    ((Mark(0, 100, glide=True), Mark(1e3, 100)), [120, 120, 100], ""),
])
def test_a_tempo_that_was_met_or_not(songs, marks, bars, why):
    w = walk(songs, tempo(*marks))
    w.plan.grid[:] = np.cumsum([0, *np.repeat(60 / np.array(bars), BAR)]).tolist()
    assert w.guide._why_tempo(0, w.guide.wishes.rows[0], 0, 0, len(bars) * BAR, []) == why


def test_a_glide_of_how_busy_is_compared_piece_by_piece(songs, monkeypatch):
    w = wished(songs, Row("busy", (Mark(0, 0.0, glide=True), Mark(12, 1.0)), "bass"), seconds=30, options=STEADY)
    row, p = w.guide.wishes.rows[0], w.plan.lanes["bass"].pieces[0]
    due = (p.at + p.length / 2) / 12
    for got, why in ((due, ""), (due - 0.24, ""), (due + 0.26, "what fits here is busier"), (due - 0.26, "what fits here is calmer")):
        monkeypatch.setattr(type(songs), "busy", lambda self, s, n, source, got=got: np.array([got]))
        assert w.guide._why_busy(0, row, 0, 0, 16, [p]) == why


@pytest.mark.parametrize("row", [Row("busy", (Mark(20, 0.9),), "bass"), Row("loudness", (Mark(20, 6),), "bass")], ids=["busy", "loud"])
def test_nothing_to_tell_of_a_lane_that_rests(songs, row):
    w = wished(songs, row, Row("who", (Mark(20, ""),), "bass"), seconds=50)
    assert [told.why for told in w.plan.told] == ["", ""]


def test_the_starting_song_is_as_loud_as_it_is(songs):
    """Its bass is faint, and that is its own balance; but it is not raised as far as one likes either."""
    level = dict(songs.level, bass=songs.level["bass"].copy())
    level["bass"][:BEATS] = -25
    for db, short in ((0, 0), (4, 0), (6, 12 - RAISED)):
        w = wished(material(level=level), Row("loudness", (Mark(0, db),)), Row("loudness", (Mark(0, db),), "bass"), seconds=20)
        assert w.too_soft(w.plan.lanes["bass"].pieces[0]) == pytest.approx(short)
