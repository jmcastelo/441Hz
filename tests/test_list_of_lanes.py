"""The lanes of a walk that mixes parts as a list (`hz441.lanes`, M58): what each of the first four does, and that nothing counts on there being
four. The fixture `fifth` puts one more in the list, as any lane to come: an instrument that plays beside the others from the first beat on. It has to be
planned, wished for, exchanged, saved, heard and seen without another word. Its rows in Timelines are in `test_list_of_lanes_drawn`."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hz441 import lanes as L
from hz441.parts import PARTS
from hz441.parts_walk import BAR, PartsPlan, PartsWalk, describe, from_recipe, to_recipe
from hz441.shadow import ShadowPlan
from hz441.walk import WalkOptions
from hz441.who_can import WhoCan
from hz441.wishes import Mark, Row, Wishes, can_be_wished, from_data
from helpers import said
from test_bands import BEATS, pieces, sounding, songs, twice, walk  # noqa: F401 - fixtures
from test_lane_mixer import mixer, state  # noqa: F401 - fixtures
from test_mixer import app  # noqa: F401 - fixture
from test_parts_walk import check
from test_who_plays import lanes, plan  # noqa: F401 - fixture

SECOND = L.Lane("second", "voice", "Second", "Second", ("saxophone", "piano"), ("saxophone",), (0.65, -20.0), 1, 0.0, 0.05, 0.3, tune=True)
FIVE = (*PARTS, "second")


@pytest.fixture
def fifth(monkeypatch):
    monkeypatch.setitem(L.FOUR, "second", SECOND)


@pytest.fixture
def singer(monkeypatch):
    """In its place a second singer, who plays a part that has not the name of the lane."""
    monkeypatch.setitem(L.FOUR, "second", dataclasses.replace(SECOND, players=("voice",), sources=("voice", "saxophone")))


# --- the first four ------------------------------------------------------------------------------------


def test_the_first_four_are_the_parts():
    """Each has the name of the part that it begins with, and can play it; the harmony leads, and the drums have no notes."""
    assert tuple(L.FOUR) == PARTS == tuple(lane.part for lane in L.FOUR.values())
    assert all(lane.key == key == lane.sources[0] and lane.players == (key,) and lane.first for key, lane in L.FOUR.items())
    assert [key for key, lane in L.FOUR.items() if lane.beside] == ["bass", "voice"] and not L.FOUR["drums"].notes and L.FOUR["rest"].notes


def test_who_may_play_is_an_option_of_three():
    assert set(L.OWN_PARTS) == {name for name in vars(WalkOptions()) if name in ("mix_harmony", "mix_tune", "mix_drums")}
    assert all(getattr(WalkOptions(), option) == L.FOUR[lane].part for option, lane in L.OWN_PARTS.items())


@pytest.mark.parametrize("name, where", [("parts", []), ("leads", ["voice"]), ("winds", ["rest", "voice"])])
def test_where_others_than_its_own_part_may_play(name, where):
    names = L.lane_names(WalkOptions(mix="patchwork", **L.BANDS[name]))
    assert [lane for lane in names if L.others_may(lane, names)] == where


def test_another_piece_for_the_drums_goes_on_from_the_one_before_it(songs, monkeypatch):  # noqa: F811
    """Not from the last of the walk; and no note that is held counts, as they have none."""
    w, heard = walk(songs, 60), []
    groove = w._groove
    monkeypatch.setattr(w, "_groove", lambda s, beats, last: heard.append(last) or groove(s, beats, last))
    monkeypatch.setattr(w, "_whole_notes", None)
    before, old = w.plan.lanes["drums"].pieces[1:3]
    assert w.another(old) is not None and heard and all(last is before for last in heard)


# --- one more: the planner ------------------------------------------------------------------------------


def test_it_plays_beside_the_others(songs, fifth):  # noqa: F811
    """From the first beat on, as the starting song has no part for it; on the walk's beats, in its harmony's chords, and never what sounds already."""
    w = walk(songs, 90)
    check(songs, w, gaps=True)
    mine = w.plan.lanes["second"].pieces
    assert tuple(w.plan.lanes) == tuple(w.ends) == FIVE and w.time >= 90
    assert mine[0].on < 8 * BAR and {p.source for p in mine} == {"saxophone"} and len(mine) > 5 and not twice(w)
    assert np.mean([1 - p.distance for p in mine]) > 0.5 and {p.lane for p in w.plan.pieces} == set(FIVE)
    assert "second (saxophone): " in describe(w.plan, str)


def test_it_ends_with_the_others(songs, fifth):  # noqa: F811
    w = PartsWalk(songs, 0, WalkOptions(mix="patchwork", piece=4.0, seed=2), seconds=40)
    w.more(60)
    assert w.ended and not w.short and len(set(w.ends.values())) == 1
    last = w.plan.lanes["second"].pieces[-1]
    assert last.on + last.beats < w.limit or last.fade[1] == 1


def test_one_can_wish_for_it(songs, fifth):  # noqa: F811
    """And what is wished of it alone changes nothing of the others."""
    w = PartsWalk(songs, 0, WalkOptions(mix="patchwork", piece=4.0), seconds=80)
    w.more(90)
    rows = (Row("who", (Mark(20, ""), Mark(40, "piano"), Mark(60)), "second"), Row("loudness", (Mark(0, -6),), "second"), Row("busy", (Mark(0, 0.5),), "second"))
    wishes = Wishes(length=80)
    for row in rows:
        wishes = wishes.put(row)
    assert [(row.what, row.lane) for row in wishes.rows] == [("who", "second"), ("busy", "second"), ("loudness", "second")] == can_be_wished(w.lanes)[-3:]
    assert from_data(json.loads(json.dumps(wishes.to_data()))) == wishes
    a = w.again(wishes)
    a.more(90)
    assert all(p is q for lane in PARTS for p, q in zip(a.plan.lanes[lane].pieces, w.plan.lanes[lane].pieces, strict=True))
    empty, piano = (slice(*(a.plan.bar_at(t) for t in times)) for times in ((20, 40), (40, 60)))
    mine = a.plan.lanes["second"].pieces
    assert not [p for p in mine if p.on < empty.stop and p.on + p.beats > empty.start]
    assert {p.source for p in mine if piano.start <= p.on < piano.stop} <= {"piano", "saxophone"} and a.plan.told[0].why == ""
    loud = [[p.gain_db for p in found.plan.lanes["second"].pieces if p.source == "saxophone"][0] for found in (w, a)]
    assert loud[0] - loud[1] == pytest.approx(6, abs=1e-6)


def test_nobody_can_be_asked_for_who_cannot_play_there(songs, fifth):  # noqa: F811
    with pytest.raises(ValueError, match="the lane 'second' cannot play 'trumpet'"):
        PartsWalk(songs, 0, WalkOptions(mix="patchwork"), wishes=Wishes((Row("who", (Mark(0, "trumpet"),), "second"),)))


def test_another_piece_in_it(songs, fifth):  # noqa: F811
    w = walk(songs, 60)
    old = w.plan.lanes["second"].pieces[2]
    new = w.another(old)
    assert new.lane == "second" and new.source == "saxophone" and new.track_id != old.track_id and (new.on, new.beats) == (old.on, old.beats)
    assert w.exchange(old, new) and new in w.plan.lanes["second"].pieces


def test_it_comes_back_with_its_section(songs, fifth):  # noqa: F811
    sections = Row("section", (Mark(0, "A"), Mark(24, "B"), Mark(48, "A")))
    w = PartsWalk(songs, 0, WalkOptions(mix="patchwork", piece=4.0, mix_steady=True), seconds=70, wishes=Wishes((sections,), 70, back="same"))
    w.more(80)
    came = [p for p in w.plan.lanes["second"].pieces if p.of >= 0]
    assert came and all(any(q.row == p.row and q.source == p.source for q in w.plan.lanes["second"].pieces if q.on <= p.of < q.on + q.beats) for p in came)


@pytest.mark.parametrize("other", [0, 5])
def test_it_plays_the_part_it_stands_for(songs, singer, other):  # noqa: F811
    """If nothing else is said; as loud as that part, and in the song that starts the walk as it is there."""
    row, loud = int(songs.offsets[other]) + 8, songs.level["voice"].copy()
    loud[row:row + 8] += 3
    w = walk(dataclasses.replace(songs, level=songs.level | {"voice": loud}), 30)
    mine = {p.source for p in w.plan.lanes["second"].pieces}
    said, unsaid = (w._make("second", row, 8, 16, 0, float("nan"), source) for source in ("voice", ""))
    assert mine == {"voice"} and repr(unsaid) == repr(said) and said.source == "voice" and np.isfinite(said.gain_db)
    assert said.gain_db == w._make("voice", row, 8, 16, 0, float("nan")).gain_db and (said.gain_db == 0) == (other == 0)


def test_it_has_no_say_in_where_a_walk_starts(songs, monkeypatch):  # noqa: F811
    """As it does not begin with the starting song."""
    from hz441 import parts_start

    rows = np.arange(0, len(songs.times) - 32, 8)
    wishes = Wishes((Row("busy", (Mark(0, 0.5),), "bass"),))
    four = parts_start._worth(PartsWalk(songs, 0, WalkOptions(mix="patchwork"), wishes=wishes), rows, 16)
    monkeypatch.setitem(L.FOUR, "second", SECOND)
    assert np.array_equal(parts_start._worth(PartsWalk(songs, 0, WalkOptions(mix="patchwork"), wishes=wishes), rows, 16), four) and np.ptp(four) > 0


def test_how_many_songs_can_play_it(songs, fifth):  # noqa: F811
    """As many as in the lane of the tune, asked for the same: a key too, as it has notes."""
    can = WhoCan(songs, WalkOptions(mix="patchwork", mix_tune="saxophone", mix_keys=0))
    found = [(can.songs("second", asked), can.songs("voice", asked)) for asked in ({}, *({("key", ""): key} for key in range(12)))]
    assert all(mine == tune for mine, tune in found) and 0 <= min(found)[0] < found[0][0]


class Space:
    """The songs of the material, as a space."""

    def __init__(self, m):
        self.m = m

    def __contains__(self, t):
        return t in self.m.track_ids

    def segment_at(self, t, at):
        a = (t - 100) * BEATS
        return int(a + np.searchsorted(self.m.times[a:a + BEATS], at, side="right") - 1)


def test_it_is_saved(songs, fifth):  # noqa: F811
    """And planned again from there."""
    w = walk(songs, 60)
    tracks = {int(t): SimpleNamespace(path=f"/music/{t}.flac", label=f"song {t}") for t in songs.track_ids}
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, tracks, "all")))
    plan, missing = from_recipe(data, Space(songs), tracks, SimpleNamespace(has=lambda t, source: True))
    assert not missing and tuple(plan.lanes) == FIVE and plan.names["second"] == "Second"
    assert [(p.lane, p.source, p.row, p.up) for p in plan.pieces] == [(p.lane, p.source, p.row, p.up) for p in w.plan.pieces]
    again = PartsWalk.saved(plan, songs, w.options)
    assert again.ends == w.ends and len(again.more(20)) > 5 and again.plan.lanes["second"].pieces[-1].at > 50


def test_what_its_own_part_played_is_saved(songs, singer):  # noqa: F811
    w = walk(songs, 40)
    tracks = {int(t): SimpleNamespace(path=f"/music/{t}.flac", label=f"song {t}") for t in songs.track_ids}
    plan, _missing = from_recipe(json.loads(json.dumps(to_recipe(w.plan, w.options, tracks, "all"))), Space(songs), tracks, SimpleNamespace(has=lambda t, source: True))
    assert {p.source for p in plan.lanes["second"].pieces} == {"voice"} and len(plan.lanes["second"].pieces) > 1


# --- one more: its sound -------------------------------------------------------------------------------


@pytest.mark.slow("renders a walk twice")
def test_it_is_heard(songs, sounding, fifth, monkeypatch):  # noqa: F811
    """In a file and live; and a walk of four lanes after it has four again."""
    from hz441.audition import SR
    from hz441.parts_sound import PartsStream, render_parts

    _w, sound = sounding
    w = walk(songs, 30, mix_fit=False)
    at = w.plan.lanes["second"].pieces[0].at + 1.0
    whole, without = (render_parts(w.plan, sound, (at, at + 1.0), parts) for parts in (None, PARTS))
    assert np.abs(whole - without).max() > 0.02
    stream = PartsStream()
    try:
        stream.set_plan(w.plan, sound, songs.track_ids)
        assert tuple(stream.lanes) == FIVE
        stream.seek(at)
        stream.prefetch(wait=True)
        live = np.concatenate([stream.render(441) for _ in range(100)])
        assert np.abs(live[SR // 100:] - whole[SR // 100:]).max() < 1e-3
        assert set(stream.loudness(at + 0.5)) == set(FIVE) and stream.loudness(at + 0.5)["second"] > 0
        mine, others = stream.lanes["second"], [stream.lanes[part] for part in PARTS]
        monkeypatch.delitem(L.FOUR, "second")
        stream.set_plan(walk(songs, 20).plan, sound, songs.track_ids)
        assert tuple(stream.lanes) == PARTS and mine._closed and [*stream.lanes.values()] == others
    finally:
        stream.close()


@pytest.mark.slow("renders a walk")
def test_it_begins_where_the_others_are(songs, sounding, monkeypatch):  # noqa: F811
    """A walk with one lane more than the last one that played, without a seek in between."""
    from hz441.parts_sound import PartsStream

    _w, sound = sounding
    stream = PartsStream()
    try:
        stream.seek(3.0)
        monkeypatch.setitem(L.FOUR, "second", SECOND)
        stream.set_plan(walk(songs, 20).plan, sound, songs.track_ids)
        assert {lane.position for lane in stream.lanes.values()} == {3.0} and len(stream.lanes) == 5
    finally:
        stream.close()


# --- one more: the windows ------------------------------------------------------------------------------


def five(source="saxophone", **options) -> PartsPlan:
    """A walk of one piece a lane."""
    made = plan(**options)
    piece = dataclasses.replace(made.lanes["voice"].pieces[0], lane="second", source=source)
    made.lanes["second"] = ShadowPlan(7, made.options, [piece])
    return made


def test_pieces_of_one_moment_go_from_top_to_bottom(fifth):
    assert [p.lane for p in five().pieces] == list(FIVE) and pieces(SimpleNamespace(plan=five()))[-1][1] == "saxophone"


def test_it_is_seen_under_the_others(lanes, monkeypatch):  # noqa: F811
    """Who plays there is said, and a click plays from there. The lanes of another walk are four again, as high as before."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    view = lanes.view
    lanes.set_plan(plan())
    low = view.sizeHint().height()
    monkeypatch.setitem(L.FOUR, "second", SECOND)
    lanes.set_plan(five())
    assert view.names["second"] == "Second" and view.high.lanes == 5 and view.sizeHint().height() > low
    lane, above = (view.lane_rect(key) for key in ("second", "voice"))
    assert lane.top() > above.bottom() and lanes.words.text().count("<tr>") == 5 and "saxophone, from 1:05" in lanes.words.text()
    assert view.describe(view.plan.lanes["second"].pieces[0]).startswith("Second (saxophone): ")
    lanes.show()
    times = said(view.clicked)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(round(view.x_of(5.0)), round(view.lane_rect("second").center().y())))
    assert times and times[0] == pytest.approx(5.0, abs=0.1) and not view.grab().isNull()
    monkeypatch.delitem(L.FOUR, "second")
    lanes.set_plan(plan())
    assert view.sizeHint().height() == low and view.high.lanes == 4
    lanes.close()


def test_there_has_to_be_room_for_it(lanes, monkeypatch):  # noqa: F811
    """In the same window five lanes are higher together than four, and as high as a hand may make them, each is lower."""
    from PySide6.QtWidgets import QApplication

    def shown(walk):
        lanes.set_plan(walk)
        QApplication.processEvents()
        return lanes.view.height(), lanes.view.high.room
    lanes.resize(500, 900)
    lanes.show()
    (high, room), _ = shown(plan()), monkeypatch.setitem(L.FOUR, "second", SECOND)
    higher, each = shown(five())
    assert higher > high and 5 * each < 4 * room
    lanes.close()


def test_it_has_a_slider(mixer, fifth):  # noqa: F811
    """Above the others, as the lanes go from the foot up there; it says who plays."""
    from hz441.gui.lanes_panel import LanesPanel

    panel = LanesPanel(mixer)
    mixer.begin(five())
    assert mixer.rows == ("second", "voice", "rest", "bass", "drums") and panel.rows.names == mixer.rows and mixer.gains["second"] == 1
    panel.show()
    panel._show_now()
    assert panel.rows.rows["second"].now.text() == "saxophone now"
    mixer.turn_off("second", True, mixer.rows)
    assert mixer.stream.gains == dict(second=0, voice=1, rest=1, bass=1, drums=1)
    panel.close()


def test_its_rows_of_wishes_are_offered(lanes, fifth):  # noqa: F811
    from test_wish_strip import entries

    lanes.set_plan(five())
    assert list(entries(lanes.wishes.menu))[-2:] == ["Voice", "Second"] and entries(lanes.wishes.menu)["Second"] == ["Who plays", "How busy", "Loudness"]
