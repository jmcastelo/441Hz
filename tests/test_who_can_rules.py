"""What holds for any wishes: how many songs of a mixed walk can do what is asked for (`hz441.who_can`, M57), beside a plain count, place by place, that
goes by the words of its docstring."""

import dataclasses
import math
from functools import lru_cache

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from rules import tried

from hz441.analysis.harmony import NONE
from hz441.parts import PARTS
from hz441.parts_walk import BAR
from hz441.walk import WalkOptions
from hz441.who_can import GRID, WhoCan
from hz441.wishes import Mark, Row, Wishes
from hz441.written_chords import by_the_beat
from test_bands import with_instruments

TEXTS = ["C G Am F", "C F Am G", "Am F C G", "C | F C | Am G", "- F - G", "C F Am G C F Am G Dm Dm Dm Dm"]
VALUES = {
    "key": st.integers(0, 11), "chords": st.sampled_from(TEXTS), "tempo": st.integers(80, 170), "loudness": st.integers(-30, 30).map(lambda n: n / 10),
    "busy": st.integers(0, 20).map(lambda n: n / 20)}
WHO = {"drums": ["drums", "percussion", "drums,percussion", ""], "bass": ["bass", ""], "rest": ["rest", "piano", "rest,piano"], "voice": ["voice", "saxophone", "voice,saxophone", ""]}
SCALE = {0: (0, 5, 7, 14, 16, 21)}          # the chords of C


@lru_cache(4)
def counted(keys, steady):
    """Songs whose parts are louder here and there, and busier; a dozen of them, and who can do what among them."""
    m, rng = with_instruments(), np.random.default_rng(3)
    swell = np.repeat(rng.normal(0, 2, len(m.times) // 16), 16).astype(np.float32)
    m = dataclasses.replace(m, level={name: level + swell for name, level in m.level.items()}, begins={
        name: np.repeat(rng.integers(0, 9, len(m.times) // 16), 16).astype(np.float32) for name in ("drums", "bass", "piano")})
    options = WalkOptions(mix="patchwork", mix_keys=keys, mix_steady=steady)
    return WhoCan(m, options, range(100, 112))


@st.composite
def wanted(draw):
    """What one lane is asked for."""
    lane = draw(st.sampled_from(PARTS))
    rows = [(what, "") for what in ("key", "chords", "tempo", "loudness")] + [("busy", lane), ("loudness", lane)]
    asked = {row: draw(VALUES[row[0]]) for row in rows if draw(st.booleans())}
    if draw(st.booleans()):
        asked["who", lane] = draw(st.sampled_from(WHO[lane]))
    return lane, asked


def plainly(can, lane, asked, home) -> int | None:
    """Place by place."""
    m, players = can.material, can.lanes[lane].players if ("who", lane) not in asked else [name for name in asked["who", lane].split(",") if name]
    if not players:
        return None
    songs = set()
    for s in can.starts.tolist():
        a, b = s, s + 4 * BAR
        bpm, db = 60 * 16 / (m.ends[b - 1] - m.times[a]), sum(v for (what, whose), v in asked.items() if what == "loudness" and whose in ("", lane))
        loud = 10 * math.log10(max(np.mean(sum(10 ** (m.level[part][a:b].astype(float) / 10) for part in PARTS)), 1e-6))
        good = db == 0 or (loud <= max(db, -6) if db < 0 else loud >= min(db, 2))
        if ("tempo", "") in asked:
            off = 0.06 if lane == "rest" and not can.options.mix_steady else 0.12
            good &= max(bpm / asked["tempo", ""], asked["tempo", ""] / bpm) <= 1 + off
        good &= any(can._plays[lane, name][np.searchsorted(can.starts, s)] and (("busy", lane) not in asked or abs(
            m.busy(np.array([s]), 16, name)[0] - asked["busy", lane]) <= 0.25) for name in players if name in m.level)
        if lane != "drums" and good:
            good = any(_sounds(m.chances[a:b], asked, home, up) for up in can.moves)
        if good:
            songs.add(int(m.song[s]))
    return len(songs)


def _sounds(chances, asked, home, up) -> bool:
    key = asked.get(("key", ""))
    if key is not None:
        there = [(c % 12 + key - up) % 12 + c // 12 * 12 for c in SCALE[0]]
        if chances[:, there].sum() / 16 < 0.6 - 1e-6:
            return False
    if ("chords", "") in asked:
        home, total = home if key is None else key, 0.0
        for beat, c in enumerate(by_the_beat(asked["chords", ""])[:16]):
            total += 1.0 if c == NONE else chances[beat, (c % 12 + home - up) % 12 + c // 12 * 12]
        return total / 16 >= 0.5
    return True


@tried(25)
@given(asked=wanted(), home=st.integers(0, 11), keys=st.sampled_from([0, 2]), steady=st.booleans())
def test_as_many_as_counted_one_by_one(asked, home, keys, steady):
    """But for the rounds of more than four bars, which count by their rarest four: no more than by the first."""
    can, (lane, wishes) = counted(keys, steady), asked
    long = len(by_the_beat(wishes.get(("chords", ""), "C"))) > 16
    can.songs(lane, {key: value for key, value in wishes.items() if key[0] == "who"} or {})     # (who plays where)
    found, plain = can.songs(lane, wishes, home), plainly(can, lane, wishes, home)
    assert found == plain or (long and found <= plain)


@tried(25)
@given(asked=wanted(), home=st.sampled_from([None, 3]), what=st.sampled_from([*GRID, "key"]), whole=st.booleans())
def test_what_a_row_could_ask_for_is_what_is_counted_there(asked, home, what, whole):
    """For each number of a row, and each key, as if that were asked for. The rows of the whole walk are the harmony's."""
    can, (lane, wishes) = counted(2, False), asked
    if what == "key":
        assert can.in_keys(wishes).tolist() == [can.songs("rest", {**wishes, ("key", ""): key}) or 0 for key in range(12)]
        return
    row = (what, "" if what == "tempo" or (what == "loudness" and whole) else lane)
    over, player = can.over(*row, wishes, home), row[1] or "rest"
    one_by_one = [can.songs(player, {**wishes, row: float(value)}, home) for value in GRID[what]]
    assert (over is None and set(one_by_one) == {None}) or over.tolist() == one_by_one


@tried(25)
@given(asked=wanted(), home=st.integers(0, 11))
def test_who_asks_for_less_has_more_to_choose_from(asked, home):
    """Whichever row asks for nothing; but for the key while chords are asked for, which would sound in another then, and for a loudness beside another."""
    can, (lane, wishes) = counted(2, False), asked
    now = can.songs(lane, wishes, home)
    for row in wishes:
        if now is not None and row[0] not in ("loudness", "who") and not (row[0] == "key" and ("chords", "") in wishes):
            assert can.songs(lane, {one: value for one, value in wishes.items() if one != row}, home) >= now


@tried(20)
@given(marks=st.lists(st.tuples(st.integers(0, 50), VALUES["tempo"], st.booleans()), min_size=1, max_size=4, unique_by=lambda one: one[0]),
       keys=st.lists(st.tuples(st.integers(0, 50), st.none() | VALUES["key"]), max_size=3, unique_by=lambda one: one[0]))
def test_the_stretches_of_a_row_follow_each_other(marks, keys):
    """From the walk's beginning to its end without a gap, those of all rows alike, and each has what is counted in its middle."""
    rows = Row("tempo", tuple(Mark(at, bpm, glide=glide) for at, bpm, glide in marks)), Row("key", tuple(Mark(at, key) for at, key in keys))
    can, end = counted(2, False), 40.0
    found = can.along(Wishes(rows), None, end)
    spans = found["tempo", ""]
    assert spans[0].start == 0 and spans[-1].end == end and all(a.end == b.start and a.end > a.start for a, b in zip(spans, spans[1:]))
    assert [span[:2] for span in spans] == [span[:2] for span in found["key", ""]]
    for span in spans:
        t = (span.start + span.end) / 2
        asked = {(row.what, ""): value for row in rows if (k := row.before(t)) >= 0 and (value := row.number(k, t)) is not None}
        assert span.songs == can.songs("rest", asked) and (span.alone is None) == (("tempo", "") not in asked)
