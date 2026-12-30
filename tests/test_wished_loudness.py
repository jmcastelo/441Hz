"""How loud and how busy a patchwork is, as one wishes (M57): the pieces that are chosen, their gains and glides, the sound, and the
pictures of it."""

import dataclasses
import re
from types import SimpleNamespace

import numpy as np
import pytest

from hz441.analysis import mixed_walk
from hz441.analysis.parts import FLOOR
from hz441.parts import PARTS
from hz441.parts_walk import RAISED, PartPiece, PartsPlan, PartsWalk
from hz441.shadow import ShadowPlan
from hz441.wishes import Mark, Row, Wishes

from test_parts_walk import BEATS, HAND, PATCH, SONGS, check, material
from test_wished_walks import ROOMY, fell, wished

N = SONGS * BEATS


def loud(*marks, lane=""):
    return Row("loudness", marks, lane)


def busy(*marks, lane="bass"):
    return Row("busy", marks, lane)


@pytest.fixture(scope="module")
def songs():
    """Songs of one loudness, the first 80 beats of each 8 dB softer than the last 80."""
    level = {part: np.where(np.arange(N) % BEATS < 80, -14.0, -6.0).astype(np.float32) for part in PARTS}
    return material(level=level, loud=np.full(SONGS, -20.0))


# --- how loud a piece is ------------------------------------------------------------------------------


def test_a_piece_is_turned_down_and_up():
    m = material(loud=np.full(SONGS, -20.0))
    w = wished(m, loud(Mark(20, -10), Mark(40, 3), Mark(60)), seconds=80)
    a, b, c = fell(w).values()
    for p in w.plan.pieces:
        assert p.gain_db == pytest.approx(-10 if a <= p.on < b else 3 if b <= p.on < c else 0, abs=1e-4) and p.turn == ()


def test_the_walks_and_a_lanes_add_up():
    m = material(loud=np.full(SONGS, -20.0))
    w = wished(m, loud(Mark(0, -4)), loud(Mark(0, -3), lane="drums"), seconds=40)
    assert {p.lane: round(p.gain_db, 3) for p in w.plan.pieces} == {"drums": -7, "bass": -4, "rest": -4, "voice": -4}


def test_no_louder_than_the_separation_allows():
    """And a mark says so, if a lane is to be louder than it can be."""
    quiet = np.full(SONGS, -28.0)
    quiet[0] = -20.0
    w = wished(material(loud=quiet), loud(Mark(20, 6), lane="bass"), seconds=60)
    assert max(p.gain_db for p in w.plan.lanes["bass"].pieces) == RAISED and re.match("[34] dB softer", w.plan.told[0].why)
    w = wished(material(loud=quiet), loud(Mark(20, 3), lane="bass"), seconds=60)
    assert w.plan.told[0].why == ""


def test_a_glide_goes_through_the_pieces():
    """It cuts none: each is as loud on the whole as it should be in the mean, and turns beside that."""
    m = material(loud=np.full(SONGS, -20.0))
    w, plain = wished(m, loud(Mark(20, 0, glide=True), Mark(50, -15)), seconds=80), wished(m, seconds=80)
    assert [p.on for p in w.plan.lanes["drums"].pieces][:3] == [p.on for p in plain.plan.lanes["drums"].pieces][:3] and not w.guide.fell
    for p in w.plan.pieces:
        at = np.linspace(0, p.length, 50)
        due, turn = np.clip((p.at + at - 20) / (50 - 20) * -15, -15, 0), np.interp(at, *zip(*p.turn)) if p.turn else 0
        assert np.allclose(p.gain_db + turn, due, atol=1e-3)
        assert not p.turn or np.trapezoid([db for _, db in p.turn], [at for at, _ in p.turn]) == pytest.approx(0, abs=1e-6)
    assert any(len(p.turn) == 3 for p in w.plan.pieces)                                 # (it bends where the glide ends)


# --- which pieces come --------------------------------------------------------------------------------


@pytest.mark.parametrize("db, softer", [(-10, True), (4, False)])
def test_soft_places_where_it_is_to_be_soft(songs, db, softer):
    """Not only the same turned down."""
    def share(w):
        return np.mean([p.row % BEATS + p.beats <= 80 for p in w.plan.pieces if p.at > 21])
    w, plain = wished(songs, loud(Mark(20, db)), seconds=80), wished(songs, seconds=80)
    assert share(w) > max(share(plain), 0.75) if softer else share(w) < min(share(plain), 0.1)


def test_as_loud_as_usual_asks_for_no_place(songs):
    w = wished(songs, loud(Mark(20, 0)))
    s = np.array([0, 80, 160])
    assert [cost("bass", s).tolist() for cost in w.guide.costs("bass", fell(w)[0], 16)] == [[0, 0, 0]]


@pytest.mark.parametrize("db", [-2, -20, 6])
def test_what_a_place_costs(songs, db):
    """0.04 for each dB that it lacks on the side that is asked for: a place that is softer still is as good. How far is limited, as hardly
    any place is that far from its song."""
    w = wished(songs, loud(Mark(0, db)), seconds=20)
    s = np.array([0, 80])
    level = 10 * np.log10(4 * 10 ** (np.array([-14, -6]) / 10))
    assert songs.swell(s, 16) == pytest.approx(level, abs=1e-5)
    want = -0.04 * (np.maximum(level - max(db, -6), 0) if db < 0 else np.maximum(min(db, 2) - level, 0))
    assert w.guide.costs("bass", 0, 16)[0]("bass", s) == pytest.approx(want, abs=1e-6)


# --- how busy -----------------------------------------------------------------------------------------


def many_notes(**changes):
    """The bass begins 1 to 4 notes a beat, by eights of its songs, the drums hit twice as often; of the voice nothing is known, nor of
    the bass in the last ten songs."""
    notes = np.random.default_rng(4).integers(1, 5, N // 16).repeat(16).astype(np.float32)
    notes[-10 * BEATS:] = np.nan
    return material(begins={"bass": notes, "drums": np.nan_to_num(notes, nan=1.0) * 2}, **changes)


def test_how_busy_a_place_is():
    """Its rank among the places where the part plays; in the middle if it is not known."""
    m = many_notes()
    s = m.windows(16)[0]
    s = s[(s % 16 == 0) & (s < 30 * BEATS)]
    rank = m.busy(s, 16, "bass")
    order = np.argsort(m.begins["bass"][s], kind="stable")
    assert (np.diff(rank[order]) >= 0).all() and rank.min() == 0 and 0.6 < rank.max() < 0.9
    assert m.busy(np.array([N - 32]), 16, "bass") == [0.5] and m.busy(s, 16, "voice").tolist() == [0.5] * len(s)


def test_only_places_where_it_plays_count_in_that():
    m = many_notes()
    silent = np.repeat(np.arange(SONGS) % 2 == 1, BEATS)
    s = np.array([0, 16, 32, 48])
    level = dict(m.level, bass=np.where(silent, FLOOR, -10.0).astype(np.float32))
    ranks = [material(level=level, begins={"bass": np.where(silent, notes, m.begins["bass"]).astype(np.float32)}).busy(s, 16, "bass").tolist()
             for notes in (0.0, np.nan)]
    assert ranks[0] == ranks[1] != m.busy(s, 16, "bass").tolist()


@pytest.mark.parametrize("lane", ["bass", "drums"])
def test_calm_and_busy(lane):
    m = many_notes(groove=np.zeros((N, 3)))
    w = wished(m, busy(Mark(0, 0.0), Mark(45, 0.9), lane=lane), seconds=100, options=dataclasses.replace(ROOMY, mix_keys=6, mix_stretch=0.3))
    rank = {p.on: m.busy(np.array([p.row]), p.beats, lane)[0] for p in w.plan.lanes[lane].pieces if p.at > 0}
    calm, much = ([v for on, v in rank.items() if (on < fell(w)[1]) is early] for early in (True, False))
    assert np.mean(calm) < 0.2 < 0.55 < np.mean(much) and w.plan.told[0].why == ""


def test_busier_than_it_can_be_is_told():
    m = many_notes()
    calm = dict(m.begins, bass=np.minimum(m.begins["bass"], 1))                         # (all alike: the calmest of all)
    w = wished(material(begins=calm), busy(Mark(20, 1.0)), seconds=60)
    assert "calmer" in w.plan.told[0].why


# --- the sound ----------------------------------------------------------------------------------------


@pytest.fixture
def tone(tmp_path):
    """A piece of a second of a steady tone, and what is made of it."""
    import soundfile as sf

    from hz441.audition import SR
    from hz441.parts_sound import part_audio

    path = tmp_path / "tone.wav"
    x = 0.1 * np.sin(2 * np.pi * 441 * np.arange(3 * SR) / SR)
    sf.write(path, np.stack([x, x], 1), SR)

    def play(crossfade=0.0, **changes):
        p = PartPiece(0, 1.0, 1, 1.0, 0, 0, source_length=1.0, lane="bass", beats=2, marks=(1.0, 1.5, 2.0), **changes)
        at, y = part_audio(p, lambda source: path, crossfade)
        return y[-at:, 0] if at else y[:, 0]
    return play


def test_a_piece_sounds_louder_and_softer_within(tone):
    from hz441.audition import SR
    plain, turned = tone(), tone(turn=((0.0, -6.0), (0.5, 6.0), (1.0, 0.0)))
    for at, db in ((0.0, -6), (0.25, 0), (0.5, 6), (0.75, 3), (0.99, 0.12)):
        i = slice(int(at * SR), int((at + 0.01) * SR))
        assert 20 * np.log10(np.abs(turned[i]).max() / np.abs(plain[i]).max()) == pytest.approx(db, abs=0.25)


def test_a_glide_begins_with_the_piece_and_not_with_its_crossfade(tone):
    from hz441.audition import SR
    plain, turned = tone(0.2), tone(0.2, turn=((0.0, 0.0), (0.4, 0.0), (0.401, -12.0), (1.0, -12.0)))
    n = np.flatnonzero(np.abs(plain) > 0.02)
    first = next(k for k in n if abs(turned[k] / plain[k]) < 0.5)
    assert first / SR == pytest.approx(0.4, abs=0.005)


@pytest.mark.parametrize("db, limited", [(3, True), (-3, False), (0, False)])
def test_peaks_are_lowered_where_it_is_to_be_louder(monkeypatch, db, limited):
    """As if a lane of the mixer was up: rendered, and played."""
    from hz441 import parts_sound
    made = []

    class Watched(parts_sound.Limiter):
        def __init__(self):
            made.append(self)
            super().__init__()
    monkeypatch.setattr(parts_sound, "Limiter", Watched)
    plan = PartsPlan({part: ShadowPlan(1, PATCH) for part in PARTS}, rests=dict.fromkeys(PARTS, 1.0), wishes=Wishes((loud(Mark(5, db)),)))
    assert len(parts_sound.render_parts(plan, lambda tid, part: None)) and len(made) == limited
    stream = parts_sound.PartsStream()
    try:
        stream.set_plan(plan, lambda tid, part: None)
        stream.render(512)
        stream.render(512)
        assert len(made) == 2 * limited
    finally:
        stream.close()


# --- the pictures -------------------------------------------------------------------------------------


def test_a_glide_in_the_pictures():
    """How much louder each beat is than its piece; nothing in a lane that does not glide."""
    pieces = [PartPiece(0, 2.0, 1, 0, 0, 0, lane="bass", on=0, beats=4, turn=((0.0, -4.0), (2.0, 4.0))),
              PartPiece(2.0, 2.0, 1, 0, 0, 0, lane="bass", on=4, beats=4),
              PartPiece(4.0, 2.0, 1, 0, 0, 0, lane="bass", on=8, beats=4, turn=((0.0, 0.0), (2.0, -8.0)))]        # (it goes on past the end)
    plan = PartsPlan({part: ShadowPlan(1, PATCH, pieces if part == "bass" else []) for part in PARTS}, 0.5, dict.fromkeys(PARTS, 5.0))
    assert mixed_walk._turns(plan, "bass").tolist() == [-3, -1, 1, 3, 0, 0, 0, 0, -1, -3] and not mixed_walk._turns(plan, "drums").any()


def test_a_glide_in_the_pictures_of_uneven_beats():
    """It goes by the time, wherever the piece is in the walk."""
    piece = PartPiece(1.0, 3.0, 1, 0, 0, 0, lane="bass", on=2, beats=2, turn=((0.0, -3.0), (3.0, 3.0)), laid=(0.0, 1.0, 3.0))
    plan = PartsPlan({part: ShadowPlan(1, PATCH, [piece] if part == "bass" else []) for part in PARTS}, 0.5, dict.fromkeys(PARTS, 4.0),
                     grid=[0.0, 0.5, 1.0, 2.0, 4.0])
    assert mixed_walk._turns(plan, "bass").tolist() == pytest.approx([0, 0, -2, 1])


@pytest.fixture
def pictured(monkeypatch):
    """The pictures of a walk whose bass gets 8 dB louder over a piece: where each song's level is −20 dB and its notes are all alike."""
    store = SimpleNamespace(exists=lambda t: True, levels=lambda t: np.zeros((8, 4)))
    beats = np.arange(8) * 0.5

    class Song:
        beat_times, parts = beats, store

        def levels(self):
            return dict.fromkeys(PARTS, np.full(8, -20.0, np.float32))

        def notes_of(self, source):
            return {"notes": np.full((8, 84), 100.0, np.float32)}
    monkeypatch.setattr(mixed_walk, "song_power", lambda levels: 1.0)
    found = {}
    monkeypatch.setattr(mixed_walk, "chords", lambda notes: found.update(notes))
    monkeypatch.setattr(mixed_walk, "chord_values", lambda chords, n: np.zeros((n, 1)))
    lanes = {part: ShadowPlan(1, PATCH, [PartPiece(0, 2.0, 1, 0, -1.0, 0, 0, lane=part, on=0, beats=4, marks=(0, 0.5, 1, 1.5, 2),
                                                   turn=((0.0, -4.0), (2.0, 4.0)) if part == "bass" else ())]) for part in PARTS}
    plan = PartsPlan(lanes, 0.5, dict.fromkeys(PARTS, 2.0))
    emb = SimpleNamespace(segment_at=lambda t, at: int(at / 0.5), rows=lambda t: range(8), track_times=lambda t: beats)

    def picture(key):
        return mixed_walk._lane_series(key, plan, lambda tid: Song(), emb, {}, ""), found
    return picture


def test_how_loud_a_lane_is_in_its_picture(pictured):
    assert pictured("part:bass")[0].values.tolist() == pytest.approx([-24, -22, -20, -18]) and pictured("part:rest")[0].values.tolist() == [-21] * 4


def test_the_gains_in_their_picture(pictured):
    s = pictured("walk:gain")[0]
    by_name = dict(zip(s.rows, s.values.T.tolist()))
    assert [v for name, v in by_name.items() if "bass" in name.lower()] == [pytest.approx([-4, -2, 0, 2])] and [-1] * 4 in by_name.values()


def test_the_chords_hear_the_glide(pictured):
    """The notes of a louder bass count for more."""
    notes = pictured("chords")[1]
    assert (20 * np.log10(notes["bass"][:, 5] / 100)).tolist() == pytest.approx([-4, -2, 0, 2], abs=1e-4)
    assert (20 * np.log10(notes["rest"][:, 5] / 100)).tolist() == pytest.approx([-1] * 4, abs=1e-4)


def test_a_stretch_is_heard_again_when_its_glide_changes():
    def stretches(turn):
        piece = PartPiece(0, 2.0, 1, 0, 0, 0, lane="bass", on=0, beats=4, turn=turn)
        return mixed_walk.stretches(PartsPlan({part: ShadowPlan(1, PATCH, [piece] if part == "bass" else []) for part in PARTS}, 0.5,
                                              dict.fromkeys(PARTS, 2.0)))
    assert stretches(()) != stretches(((0.0, -1.0), (2.0, 1.0))) and stretches(()) == stretches(())


def test_a_handover_keeps_its_gains():
    m = material()
    plans = [PartsWalk(m, 0, HAND, wishes=wishes) for wishes in (None, Wishes((loud(Mark(0, -10)),)))]
    for w in plans:
        w.more(40)
    assert [p.gain_db for p in plans[0].plan.pieces] == [p.gain_db for p in plans[1].plan.pieces]
    check(m, plans[1])
