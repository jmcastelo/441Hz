"""How many songs of a mixed walk can do what is asked for (`hz441.who_can`, M57), over songs whose chords and tempos are known. For any wishes:
`test_who_can_rules.py`; how it is asked for and seen: `test_walk_advice.py`, `test_wish_advice.py`."""

import dataclasses

import numpy as np

from hz441.parts import PARTS
from hz441.walk import WalkOptions
from hz441.who_can import GRID, PLACE, Span, WhoCan
from hz441.wishes import Mark, Row, Wishes
from hz441.written_chords import by_the_beat
from test_song_rounds import playing

AS_IT_IS = WalkOptions(mix="patchwork", mix_keys=0)
ROUND, OTHER = "C G Am F", "Dm Em Dm Em"      # (without a chord in common)
SONGS = (ROUND, 100, 0), (ROUND, 120, 0), (ROUND, 120, 3), (OTHER, 120, 0), ("Dm Dm A A", 140, 0)      # chords, beats a minute, semitones up
KEY, CHORDS, TEMPO, LOUD = ("key", ""), ("chords", ""), ("tempo", ""), ("loudness", "")


def music(songs=SONGS, times=4, names=None, **changes):
    m = playing(*[(text, times, up) for text, _, up in songs], names=names)
    beat = np.repeat([60 / bpm for _, bpm, _ in songs], np.diff(m.offsets))
    m = dataclasses.replace(m, times=m.times * 2 * beat, durations=beat)
    return dataclasses.replace(m, **changes)


def who(options=AS_IT_IS, pool=None, **changes):
    return WhoCan(music(**changes), options, pool)


def each(m, *values):
    """(beats,) a value for each song."""
    return np.repeat(np.asarray(values, np.float32), np.diff(m.offsets))


# --- one wish -------------------------------------------------------------------------------------------


def test_nothing_is_asked_for():
    """Then all can that have a place of four bars, in which the lane's part plays."""
    m = music((*SONGS, ("C F", 120, 0)), times=2)                   # (the last has but four bars …
    m.level["voice"][m.song < 2] = -90.0
    can = WhoCan(m, AS_IT_IS)
    assert [can.songs(lane, {}) for lane in PARTS] == [6, 6, 6, 4]
    assert WhoCan(music((*SONGS, ("C F", 120, 0)), times=1), AS_IT_IS).songs("rest", {}) == 5      # … or only two)


def test_the_songs_that_may_play():
    assert who(pool=[100, 103]).songs("rest", {}) == 2 and who(pool=[]).songs("rest", {}) == 0


def test_versions_are_one_song():
    names = [("A", "One"), ("A", "One"), ("A", "Two"), ("B", "One"), ("B", "One")]
    assert who(names=names).songs("rest", {}) == 3


def test_in_a_key():
    """C G Am F lies in C, and but for one chord in F; three semitones higher in E♭. Moved by two semitones it lies in B♭ as well, and B♭ in C."""
    can = who()
    assert [can.songs("rest", {KEY: key}) for key in (0, 3, 5)] == [3, 1, 2]
    assert [who(dataclasses.replace(AS_IT_IS, mix_keys=2)).songs("rest", {KEY: key}) for key in (0, 10)] == [4, 4]


def test_the_drums_have_no_key():
    asked = {KEY: 6, CHORDS: "C♯ F♯"}
    assert who().songs("drums", asked) == 5 and [who().songs(lane, asked) for lane in ("bass", "rest", "voice")] == [0, 0, 0]


def test_some_chords():
    """In the key that is asked for; where none is, in the one that is known, or else in the one in which most songs have them."""
    can = who()
    assert [can.songs("rest", {CHORDS: ROUND, KEY: key}) for key in (0, 3, 1)] == [2, 1, 0]
    assert [can.songs("rest", {CHORDS: ROUND}, home) for home in (None, 0, 3, 1)] == [2, 2, 1, 0]
    assert who(dataclasses.replace(AS_IT_IS, mix_keys=3)).songs("rest", {CHORDS: ROUND}) == 3


def test_chords_and_their_key_are_moved_together():
    """The third song has the chords in C and in F♯ if it is moved by three semitones; in G it is if it is moved by one, but not the chords."""
    can = who(dataclasses.replace(AS_IT_IS, mix_keys=3), pool=[102])
    assert [can.songs("rest", {KEY: key, CHORDS: ROUND}) for key in (0, 6, 7)] == [1, 1, 0]
    assert can.songs("rest", {KEY: 7}) == 1


def test_a_long_round_is_as_hard_as_its_rarest_four_bars():
    """Four of its bars are played by two songs, the others by one."""
    can = who()
    assert [can.songs("rest", {CHORDS: text}, 0) for text in (ROUND, OTHER, f"{ROUND} {OTHER}", f"{OTHER} {ROUND}")] == [2, 1, 1, 1]


def test_at_a_tempo():
    """The harmony as fast as that but for 6 %, as the walk takes its beats; the others are stretched by up to 12 %."""
    can = who()
    assert [can.songs("rest", {TEMPO: bpm}) for bpm in (100, 105, 107, 110, 120, 148.3, 149)] == [1, 1, 0, 0, 3, 1, 0]
    assert [can.songs("bass", {TEMPO: bpm}) for bpm in (110, 130, 160)] == [4, 4, 0]
    assert who(dataclasses.replace(AS_IT_IS, mix_steady=True)).songs("rest", {TEMPO: 110}) == 4
    assert who(dataclasses.replace(AS_IT_IS, mix_stretch=0.0)).songs("bass", {TEMPO: 121}) == 0


def test_as_loud_or_as_soft():
    """Each song has a place as loud as it is on the whole; the first one also a loud one, the second a soft one."""
    m = music()
    for song, db in ((0, 3.0), (1, -5.0)):
        for part in PARTS:
            rows = np.arange(m.offsets[song], m.offsets[song] + 32)
            m.level[part][rows] += db
    m.level.update({part: level - 10 * np.log10(sum(10 ** (m.level[p][-1] / 10) for p in PARTS)) for part, level in m.level.items()})
    can = WhoCan(m, AS_IT_IS)
    assert [can.songs("rest", {LOUD: db}) for db in (0, 2, 6, -4, -5.5, -12)] == [5, 1, 1, 1, 0, 0]
    assert can.songs("rest", {LOUD: -6, ("loudness", "rest"): 6}) == 5 and can.songs("rest", {LOUD: -6, ("loudness", "rest"): 8}) == 1
    assert can.songs("bass", {LOUD: 6, ("loudness", "rest"): -12}) == 1


def test_as_busy():
    """Among all places of a part; an instrument's among its own."""
    m = music()
    m.begins["bass"] = each(m, 1, 2, 3, 4, 5)
    m.level["bass"][m.song == 4] = -90.0
    can = WhoCan(m, AS_IT_IS)                                       # (their ranks: 0, a quarter, a half, three quarters)
    assert [can.songs("bass", {("busy", "bass"): v}) for v in (0, 0.1, 0.5, 1)] == [2, 2, 3, 1] and can.songs("rest", {("busy", "bass"): 0}) == 5


def test_who_plays():
    m = music()
    m.level["piano"] = each(m, -10, -10, -90, -90, -90)
    m.level["saxophone"] = each(m, -90, -10, -10, -90, -90)
    m.leads["saxophone"] = each(m, 1, 0, 1, 1, 1) > 0
    can = WhoCan(m, AS_IT_IS)
    def songs(lane, names):
        return can.songs(lane, {("who", lane): names})
    assert [songs("rest", names) for names in ("piano", "saxophone", "piano,saxophone", "rest", "flute", "")] == [2, 2, 3, 5, 0, None]
    assert [songs("voice", names) for names in ("saxophone", "piano", "voice")] == [1, 0, 5]           # (the tune: it has to lead)
    assert WhoCan(m, dataclasses.replace(AS_IT_IS, mix_harmony="piano")).songs("rest", {}) == 2        # (if nobody is asked for: whom the options say)


# --- for every value -------------------------------------------------------------------------------------


def test_all_that_a_row_could_ask_for():
    can = who()
    tempo = can.over("tempo", "", {TEMPO: 60.0, CHORDS: ROUND})
    assert len(tempo) == len(GRID["tempo"]) and [tempo[np.abs(GRID["tempo"] - bpm).argmin()] for bpm in (60, 100, 120, 140)] == [0, 1, 1, 0]
    assert can.in_keys({CHORDS: ROUND, KEY: 5}).tolist() == [2, 0, 0, 1, *[0] * 8]


def test_nobody_is_to_play():
    """As a mark says, or the options."""
    asked = {("who", "drums"): "", ("busy", "drums"): 0.5}
    assert who().over("busy", "drums", asked) is None and who().over("busy", "bass", asked).max() == 5
    assert who().in_keys({("who", "rest"): ""}).tolist() == [0] * 12
    rests = who(dataclasses.replace(AS_IT_IS, mix_drums=""))
    assert rests.songs("drums", {}) is None is rests.over("busy", "drums", {}) and rests.songs("drums", {("who", "drums"): "drums"}) == 5


def test_which_other_row_keeps_the_most_away():
    can = who()
    assert can.without(TEMPO, {TEMPO: 100.0, CHORDS: OTHER, ("who", "rest"): "rest"}, 0) == (CHORDS, 1)
    assert can.without(CHORDS, {TEMPO: 100.0, CHORDS: OTHER, KEY: 0}, 0) == (TEMPO, 1)
    assert can.without(CHORDS, {CHORDS: ROUND, KEY: 7}, 7) == (KEY, 2)                       # (then they sound where most have them)
    assert can.without(TEMPO, {TEMPO: 70.0, CHORDS: OTHER}, 0) is None and can.without(TEMPO, {TEMPO: 100.0}) is None


# --- all along a walk --------------------------------------------------------------------------------------


def seen(can, *rows, home=0, end=60.0):
    return can.along(Wishes(rows), home, end)


def test_a_row_is_cut_where_any_row_changes():
    """Before the first mark it says nothing: then as many can as do all else."""
    found = seen(who(), Row("chords", (Mark(10, ROUND), Mark(40))), Row("tempo", (Mark(0, 120.0), Mark(20, 100.0))), Row("section", (Mark(5, "A"),)))
    assert set(found) == {CHORDS, TEMPO}
    assert [span[:4] for span in found[CHORDS]] == [(0, 10, 3, None), (10, 20, 1, 2), (20, 40, 1, 2), (40, 60, 1, None)]
    assert [span[:4] for span in found[TEMPO]] == [(0, 10, 3, 3), (10, 20, 1, 3), (20, 40, 1, 1), (40, 60, 1, 1)]
    assert found[CHORDS][0].over is None and found[TEMPO][1].over.max() == 1 < found[TEMPO][0].over.max()


def test_a_key_has_the_songs_of_each_key():
    span, = seen(who(), Row("key", (Mark(0, 0),)), Row("chords", (Mark(0, ROUND),)))[KEY]
    assert span.over.tolist() == [2, 0, 0, 1, *[0] * 8]


def test_while_it_glides_it_is_looked_at_again():
    """From 100 to 120 beats a minute: some songs fall out before the others come in."""
    songs = [(span.start, span.end, span.songs) for span in seen(who(), Row("tempo", (Mark(0, 100.0, glide=True), Mark(30, 120.0))))[TEMPO]]
    assert [start for start, *_ in songs] == [0, 6, 12, 18, 24, 30] and [n for *_, n in songs] == [1, 1, 0, 3, 3, 3]


def test_a_glide_that_is_over_at_once():
    row = Row("tempo", (Mark(0, 100.0, glide=True), Mark(2, 120.0)))
    assert [span[:3] for span in seen(who(), row)[TEMPO]] == [(0, 2, 0), (2, 60, 3)] and [span[:2] for span in seen(who(), row, end=1.0)[TEMPO]] == [(0, 1)]


def test_a_lane_asks_nothing_of_another():
    """The drums have no chords; how busy the bass is does not matter to the harmony. The rows of the whole walk are the harmony's."""
    m = music()
    m.begins["bass"] = each(m, 1, 2, 3, 4, 5)
    rows = Row("chords", (Mark(0, OTHER),)), Row("busy", (Mark(0, 0.0),), "bass"), Row("who", (Mark(0, "drums"),), "drums"), Row("who", (Mark(0, ""),), "voice")
    found = seen(WhoCan(m, AS_IT_IS), *rows)
    assert {name: spans[0][2:4] for name, spans in found.items()} == {CHORDS: (1, 1), ("busy", "bass"): (0, 2), ("who", "drums"): (5, 5), ("who", "voice"): (None, None)}


def test_a_wished_loudness_does_not_count_for_the_others():
    """The walk turns every piece up or down as is asked."""
    found = seen(who(), Row("loudness", (Mark(0, 6.0),)), Row("tempo", (Mark(0, 120.0),)))
    assert found[LOUD][0].songs == 0 and found[TEMPO][0].songs == 3


def test_what_to_change_is_said_where_songs_are_few():
    found = seen(who(), Row("chords", (Mark(0, OTHER), Mark(30))), Row("tempo", (Mark(0, 100.0),)))
    assert [span.without for span in found[TEMPO]] == [(CHORDS, 1), None] and [span.without for span in found[CHORDS]] == [(TEMPO, 1), None]
    many = [(ROUND, 120, 0)] * 5 + [(OTHER, 100, 0)] * 4
    found = seen(WhoCan(music(many), AS_IT_IS), Row("chords", (Mark(0, ROUND),)), Row("tempo", (Mark(0, 120.0),)))
    assert found[TEMPO][0] == Span(0.0, 60.0, 5, 5, found[TEMPO][0].over, None)                 # (five are enough)


def test_what_is_known_is_not_counted_again(monkeypatch):
    """A section that comes back asks for the same; and while a mark is moved most of the rows stay."""
    can, counted = who(), []
    songs = WhoCan.songs
    monkeypatch.setattr(WhoCan, "songs", lambda self, lane, asked, home=None: (counted.append(asked), songs(self, lane, asked, home))[1])
    rows = Row("chords", (Mark(0, ROUND), Mark(20, OTHER), Mark(40, ROUND))),
    first = seen(can, *rows)
    n = len(counted)
    assert seen(can, *rows) == first and len(counted) == n and first[CHORDS][0][2:] == first[CHORDS][2][2:]
    seen(can, *rows, home=3)
    assert len(counted) > n


def test_a_place_is_four_bars():
    """The chords of a round are to be heard one after the other in one song."""
    m = music(((ROUND, 120, 0), ("C C G G Am Am F F", 120, 0)))
    assert WhoCan(m, AS_IT_IS).songs("rest", {CHORDS: ROUND}, 0) == 1 and PLACE == len(by_the_beat(ROUND))


def test_what_is_known_does_not_grow_for_ever(monkeypatch):
    """While a mark is dragged, every moment asks for something else."""
    from hz441 import who_can

    monkeypatch.setattr(who_can, "MOST_KNOWN", 3)
    can, fresh = who(), who()
    for bpm in range(100, 120, 2):
        wishes = Wishes((Row("tempo", (Mark(0, float(bpm)),)),))
        fresh._known.clear()
        assert [span[:4] for span in can.along(wishes, None, 60.0)[TEMPO]] == [span[:4] for span in fresh.along(wishes, None, 60.0)[TEMPO]]
    assert len(can._known) <= 4
