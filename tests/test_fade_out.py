"""*Fade out* (M57): how long a mixed walk with a length fades at its end, and that it stops on its last beat without."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hz441.parts import PARTS
from hz441.parts_walk import BAR, PartsPlan, PartsWalk, copied, from_recipe, to_recipe

from helpers import pick
from test_parts_walk import BEATS, HAND, PATCH, STEADY, check, material
from test_walk_controls import app, controls, shown  # noqa: F401 (fixtures)


@pytest.fixture(scope="module")
def songs():
    return material()


def walk(m, options, bars, seconds=60.0, **others):
    w = PartsWalk(m, 0, dataclasses.replace(options, mix_fade=bars), seconds=seconds, **others)
    w.more(1000)
    return w


def shares(w, part):
    """How far the fade of a lane has come at each beat of the walk: 0 before it, 1 at its end."""
    out = np.zeros(w.limit + 1)
    for p in w.plan.lanes[part].pieces:
        if p.fade != (0.0, 0.0):
            k = np.arange(p.beats + 1)
            out[p.on + k] = np.clip(p.fade[0] + (p.fade[1] - p.fade[0]) * k / p.beats, 0, 1)
    return out


# --- the walk -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("bars", [2, 4, 8])
@pytest.mark.parametrize("options", [PATCH, STEADY, HAND], ids=["patchwork", "steady", "handover"])
def test_all_lanes_fade_over_the_last_bars(songs, options, bars):
    w = walk(songs, options, bars)
    check(songs, w)
    assert w.ended and w.plan.ends and abs(w.plan.length - 60) < 2 * BAR * w.plan.beat
    due = np.clip((np.arange(w.limit + 1) - (w.limit - bars * BAR)) / (bars * BAR), 0, 1)
    for part in PARTS:
        assert shares(w, part) == pytest.approx(due)


@pytest.mark.parametrize("options", [PATCH, STEADY, HAND], ids=["patchwork", "steady", "handover"])
def test_off_it_stops_on_the_last_beat(songs, options):
    w = walk(songs, options, 0)
    check(songs, w)
    assert w.ended and w.plan.ends and abs(w.plan.length - 60) < 2 * BAR * w.plan.beat
    assert all(p.fade == (0.0, 0.0) for p in w.plan.pieces)
    assert {lane.pieces[-1].on + lane.pieces[-1].beats for lane in w.plan.lanes.values()} == {w.limit}


def test_no_longer_than_the_walk(songs):
    """A fade of 16 bars in a walk of 10 s: over what is not planned yet when its end is known, all lanes together."""
    w = walk(songs, STEADY, 16, seconds=10.0)
    assert 0 < w.fading < 16 * BAR and w.plan.length == pytest.approx(10, abs=BAR * w.plan.beat)
    due = np.maximum(np.arange(w.limit + 1) - (w.limit - w.fading), 0) / w.fading
    assert all(shares(w, part) == pytest.approx(due) for part in PARTS)


def test_what_is_planned_does_not_fade(songs):
    """In a walk whose end is known only when a piece is there already that reaches into a fade as long as asked: it is shorter, and
    all lanes fade together all the same."""
    w = walk(songs, dataclasses.replace(PATCH, mix_fit=False, seed=2), 16)
    assert w.fading == 15 * BAR
    for part in PARTS:
        assert shares(w, part) == pytest.approx(np.maximum(np.arange(w.limit + 1) - (w.limit - w.fading), 0) / w.fading)


def test_only_the_end_changes(songs):
    """At a steady tempo, where the end is known from the start: the same pieces."""
    plain, long = (walk(songs, STEADY, bars) for bars in (2, 8))
    assert [(p.lane, p.row, p.beats) for p in plain.plan.pieces] == [(p.lane, p.row, p.beats) for p in long.plan.pieces]


def test_an_endless_walk_does_not_fade(songs):
    """Its control is hidden, and does nothing: also where there is nowhere to go and the walk ends early."""
    def pieces(bars, **others):
        w = PartsWalk(songs, 0, dataclasses.replace(PATCH, mix_fade=bars), **others)
        w.more(100)
        assert not w.plan.ends and all(p.fade == (0.0, 0.0) for p in w.plan.pieces)
        return w.ended, repr(w.plan.pieces)
    assert pieces(2) == pieces(16) and pieces(2, pool=[100]) == pieces(16, pool=[100])
    assert pieces(2, pool=[100])[0] and not pieces(2)[0]


# --- its sound ----------------------------------------------------------------------------------------


@pytest.fixture
def rendered(monkeypatch):
    """The end of a walk as it is saved, its last 4 s faded unless it ends by itself: every piece a steady tone of 0.1."""
    from hz441 import parts_sound
    from hz441.audition import SR
    from hz441.shadow import faded

    def tone(p, _sound, crossfade):
        return int(round(p.at * SR)), faded(np.full((int(round(p.length * SR)), 2), 0.1, np.float32), p, 0.0, 0.0)
    monkeypatch.setattr(parts_sound, "part_audio", tone)

    def render(plan):
        out = parts_sound.render_parts(plan, lambda tid, part: "", (plan.length - 8, plan.length), parts=["rest"], fade=4.0)[:, 0]
        return [float(out[int(t * SR)]) / parts_sound.HEADROOM for t in (0.5, 4.5, 6, 7.9)]
    return render


def test_a_walk_that_stops_is_saved_so(songs, rendered):
    assert rendered(walk(songs, STEADY, 0).plan) == pytest.approx([0.1] * 4, rel=0.01)


def test_a_walk_without_an_end_is_saved_with_one(songs, rendered):
    w = PartsWalk(songs, 0, STEADY)
    w.more(30)
    level = rendered(w.plan)
    assert level[0] == pytest.approx(0.1, rel=0.01) and level[0] > level[1] > level[2] > level[3] and level[3] < 0.001


def test_the_fade_is_not_made_twice(songs, rendered):
    """Of 2 bars, here 4 s: as (1 − u)², the course of records that fade."""
    w = walk(songs, dataclasses.replace(STEADY, mix_beat=0.5), 2)
    assert rendered(w.plan) == pytest.approx([0.1, 0.1 * 0.875 ** 2, 0.1 * 0.5 ** 2, 0.1 * 0.025 ** 2], abs=1e-3)


# --- what is kept of it -------------------------------------------------------------------------------


@pytest.mark.parametrize("seconds", [60.0, None])
def test_kept_in_copies_and_recipes(songs, seconds):
    w = PartsWalk(songs, 0, dataclasses.replace(PATCH, mix_fade=0), seconds=seconds)
    w.more(60)
    ends = seconds is not None
    assert w.plan.ends is copied(w.plan).ends is ends

    class Space:
        def __contains__(self, t):
            return True

        def segment_at(self, t, at):
            a = (t - 100) * BEATS
            return int(a + np.searchsorted(songs.times[a:a + BEATS], at, side="right") - 1)
    tracks = {int(t): SimpleNamespace(path=f"/music/{t}.flac", label=f"song {t}") for t in songs.track_ids}
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, tracks, "all")))
    parts = SimpleNamespace(has=lambda t, source: True)
    assert from_recipe(data, Space(), tracks, parts)[0].ends is ends
    del data["ends"]
    assert from_recipe(data, Space(), tracks, parts)[0].ends is False and not PartsPlan({}).ends


# --- its control --------------------------------------------------------------------------------------


def test_the_control_shows_with_a_length(controls):  # noqa: F811
    """Of walks that mix parts: those of whole songs end otherwise."""
    c = controls
    for mix, length, there in (("off", 60, False), ("patchwork", 60, True), ("patchwork", 0, False), ("handover", 300, True)):
        pick(c.parts.mix, mix)
        pick(c.route.length, length)
        assert ("Walk.fade" in shown(c)) is there
    fades = [(c.route.fade.itemText(i), c.route.fade.itemData(i)) for i in range(c.route.fade.count())]
    assert fades == [("Off", 0), *((f"{bars} bars", bars) for bars in (2, 4, 8, 16))]
    pick(c.route.fade, 8)
    assert c.options().mix_fade == 8
