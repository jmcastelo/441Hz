"""What Timelines draws of a walk that mixes parts (`analysis.mixed_walk`), read from its lanes: the levels, who plays, the tune and the
chords follow the parts and instruments that are heard, whatever lane they play in. Made-up songs of a few beats, whose levels,
lines and notes are known. How the walk itself is heard is in `test_gui_walks`; the planning, in `test_bands`."""

import numpy as np
import pytest

from hz441.analysis import mixed_walk, timeline
from hz441.analysis.lead import Lead
from hz441.analysis.mixed_walk import lane_labels, mixed_label, mixed_series, players
from hz441.analysis.parts import FLOOR, PLAYS, STEP
from hz441.analysis.timeline import SongContext
from hz441.config import FeatureConfig
from hz441.embedding.model import Embedding
from hz441.features.store import FeatureStore
from hz441.parts import PARTS
from hz441.lanes import BANDS
from hz441.parts_walk import PartPiece, PartsPlan
from hz441.shadow import ShadowPlan
from hz441.walk import WalkOptions
from helpers import leaky_energy

N, BEAT = 24, 0.5
PLAIN, BAND, OTHER = 7, 8, 9                    # a song in four parts, and two with instruments
LOUD = {PLAIN: -20.0, BAND: -16.0, OTHER: -23.0}
LEVEL = {PLAIN: dict(drums=-10, bass=-12, rest=-8, voice=-6),
         BAND: dict(drums=-11, bass=-13, rest=-7, voice=-5, piano=-14, saxophone=-9),
         OTHER: dict(drums=-9, bass=-15, rest=-6, voice=-4, piano=-12, trumpet=-10)}
C, D, F_SHARP = (0, 4, 7), (2, 6, 9), (6, 10, 1)


def chord_notes(classes, octave=3):
    """(beats, 84) a chord held in one octave, from C1 up."""
    found = np.zeros((N, 84), np.float32)
    found[:, [12 * octave + c for c in classes]] = 1.0
    return {"notes": found, "pitch": leaky_energy(found)}


class Store:
    """The levels of the whole songs: all that is asked of it here."""

    def __init__(self, without=()):
        self.without = without

    def exists(self, tid):
        return tid not in self.without

    def levels(self, tid):
        power = [10 ** ((LOUD[tid] + LEVEL[tid][part]) / 10) for part in PARTS]
        return np.repeat([[p] for p in (*power, 10 ** (LOUD[tid] / 10))], round(N * BEAT / STEP), axis=1).astype(np.float32)


@pytest.fixture
def emb():
    n = 3 * N
    return Embedding(name="t", measures=("timbre",), coords=np.zeros((n, 2), np.float32), track_ids=np.array([PLAIN, BAND, OTHER]),
                     offsets=np.arange(4) * N, times=np.tile(np.arange(N) * BEAT, 3), durations=np.full(n, BEAT),
                     explained_variance_ratio=np.ones(2), silent=np.zeros(n, bool), composition=np.ones((2, 1)),
                     scalar_corr=np.zeros((2, 1)))


@pytest.fixture
def songs(emb, tmp_path):
    """The songs' contexts, as if all had been read: in `BAND` the voice leads for 8 beats, then the saxophone, then the piano."""
    made = {}
    for tid, level in LEVEL.items():
        ctx = made[tid] = SongContext(tid, emb, lambda name: emb, lambda name: None, FeatureStore(tmp_path, FeatureConfig()), None, Store())
        names = tuple(level)[len(PARTS):]
        ctx._cache["parts"] = np.tile([level[part] for part in PARTS], (N, 1)).T.astype(np.float32)
        ctx._cache["instruments"] = names, np.tile([level[name] for name in names], (N, 1)).T.astype(np.float32)
        ctx._cache["part notes"] = {"bass": chord_notes(C[:1], 1), "rest": chord_notes(F_SHARP if names else C), "voice": chord_notes(C[:1], 4)}
        for name in names:
            ctx._cache["notes of", name] = chord_notes(C)
        ctx._cache["leaders"] = None
    lines = np.full((5, N), np.nan)
    lines[0], lines[1], lines[2] = 60.0, 80.0, 70.0 + np.arange(N) / 10                 # the voice, the piano, the saxophone
    made[BAND]._cache["leaders"] = Lead(("voice", "piano", "saxophone", "bass", "drums"), np.repeat([0, 2, 1], 8), lines, np.zeros((5, N)))
    return made


def piece(lane, tid, on=0, beats=8, first=0, source="", gain_db=0.0, up=0):
    """`beats` beats of a song from its beat `first`, on the walk's beat `on`."""
    marks = tuple(BEAT * (first + np.arange(beats + 1)))
    return PartPiece(on * BEAT, beats * BEAT, tid, marks[0], gain_db, 0.01, 0.01, source_length=beats * BEAT, lane=lane, on=on,
                     beats=beats, marks=marks, source=source, up=up)


def walk(*pieces, beats=8, who="any", mix="patchwork"):
    """A walk that starts with a plain song; lanes without a piece rest."""
    options = WalkOptions(mix=mix, **BANDS[who])
    lanes = {part: ShadowPlan(PLAIN, options, [p for p in pieces if p.lane == part]) for part in PARTS}
    return PartsPlan(lanes, BEAT, dict.fromkeys(PARTS, beats * BEAT))


@pytest.fixture
def draw(songs, emb):
    return lambda key, plan: mixed_series(key, plan, songs.get, emb)


def heard_at(tid, name, gain=0.0):
    """dB of a part or an instrument in the walk, beside the loudness of the song that starts it."""
    return LEVEL[tid][name] + LOUD[tid] + gain - LOUD[PLAIN]


# --- the levels -----------------------------------------------------------------------------------


@pytest.mark.parametrize("lane, source", [("rest", ""), ("rest", "piano"), ("voice", ""), ("voice", "saxophone"), ("drums", ""), ("bass", "")])
def test_the_level_of_a_lane(draw, lane, source):
    """That of who plays there, at the loudness of its song and with the piece's gain; silence where the lane rests."""
    s = draw(f"part:{lane}", walk(piece(lane, BAND, on=2, beats=4, source=source, gain_db=1.5)))
    assert s.values.tolist() == pytest.approx([FLOOR] * 2 + [heard_at(BAND, source or lane, 1.5)] * 4 + [FLOOR] * 2, abs=1e-3)
    assert s.unit == "dB"


def test_the_level_of_an_unknown_instrument(draw):
    """Not known, which is not silence."""
    assert np.isnan(draw("part:rest", walk(piece("rest", PLAIN, source="organ"))).values).all()


# --- who plays ------------------------------------------------------------------------------------


def test_players_from_the_foot_up():
    """The four parts always, and the instruments that some lane plays."""
    assert players(walk()) == ["drums", "bass", "rest", "voice"]
    plan = walk(piece("voice", BAND, source="saxophone"), piece("rest", BAND, source="piano"), piece("drums", BAND, source="percussion"))
    assert players(plan) == ["drums", "percussion", "bass", "rest", "piano", "saxophone", "voice"]


def test_who_plays_has_a_row_for_each(draw):
    """Each sounds in its own row while it plays, and in no other."""
    plan = walk(piece("rest", PLAIN, beats=4), piece("rest", BAND, on=4, beats=4, source="piano"),
                piece("voice", OTHER, beats=6, source="trumpet"), piece("bass", BAND))
    s = draw("parts", plan)
    assert s.rows == ["Drums", "Bass", "The rest", "Piano", "Trumpet", "Voice"] and s.kind == "image" and s.label == "Who plays"
    quiet = [FLOOR]
    expected = [quiet * 8, [heard_at(BAND, "bass")] * 8, [heard_at(PLAIN, "rest")] * 4 + quiet * 4, quiet * 4 + [heard_at(BAND, "piano")] * 4,
                [heard_at(OTHER, "trumpet")] * 6 + quiet * 2, quiet * 8]
    assert s.values.T == pytest.approx(np.array(expected, float), abs=1e-3)


def test_one_instrument_in_two_lanes(draw):
    """The pianos of two songs at once: as loud as both together, in one row; the lanes keep their own levels."""
    plan = walk(piece("rest", BAND, source="piano"), piece("voice", OTHER, beats=4, source="piano"))
    s, a, b = draw("parts", plan), heard_at(BAND, "piano"), heard_at(OTHER, "piano")
    assert s.rows.count("Piano") == 1
    both = 10 * np.log10(10 ** (a / 10) + 10 ** (b / 10))
    assert s.values[:, s.rows.index("Piano")].tolist() == pytest.approx([both] * 4 + [a] * 4, abs=1e-3)
    assert draw("part:rest", plan).values.tolist() == pytest.approx([a] * 8) and draw("part:voice", plan).values[0] == pytest.approx(b)


@pytest.mark.parametrize("key", ["river", "shares"])
def test_the_rivers_have_a_stream_for_each(draw, key):
    plan = walk(piece("rest", BAND, source="piano"), piece("voice", BAND, beats=4, source="saxophone"), piece("drums", PLAIN, gain_db=-25.0))
    s = draw(key, plan)
    assert s.rows == players(plan) == ["drums", "bass", "rest", "piano", "saxophone", "voice"]
    width = {name: s.values[:, i] for i, name in enumerate(s.rows)}
    assert width["piano"].tolist() == pytest.approx([10 ** (heard_at(BAND, "piano") / 20)] * 8)
    assert width["saxophone"].tolist() == pytest.approx([10 ** (heard_at(BAND, "saxophone") / 20)] * 4 + [0] * 4)
    assert heard_at(PLAIN, "drums", -25) < PLAYS and not any(width[name].any() for name in ("drums", "bass", "rest", "voice"))


def test_a_walk_of_the_four_parts(draw):
    """Its rows and streams are those of the parts, instruments or not in its songs."""
    plan = walk(*(piece(part, BAND) for part in PARTS), who="parts")
    assert draw("parts", plan).rows == ["Drums", "Bass", "The rest", "Voice"] and draw("river", plan).rows == list(players(plan)) == \
        ["drums", "bass", "rest", "voice"]
    assert draw("parts", plan).values[0].tolist() == pytest.approx([heard_at(BAND, part) for part in ("drums", "bass", "rest", "voice")], abs=1e-3)


# --- the tune and the bass ------------------------------------------------------------------------


def test_the_tune_of_an_instrument(draw):
    """Its own line, wherever it leads in its song, where the piece lies in it, moved in key."""
    s = draw("tune", walk(piece("voice", BAND, on=2, beats=5, first=3, source="saxophone", up=-2)))
    assert np.isnan(s.values[[0, 1, 7]]).all() and s.values[2:7].tolist() == pytest.approx([68.3, 68.4, 68.5, 68.6, 68.7])


def test_the_tune_of_a_singer(draw, songs):
    """In a song with instruments and in one without; nothing where the voice does not sound."""
    assert draw("tune", walk(piece("voice", BAND, first=10, up=1))).values.tolist() == pytest.approx([61.0] * 8)
    songs[PLAIN]._cache["parts"][PARTS.index("voice"), 5:] = PLAYS - 1
    s = draw("tune", walk(piece("voice", PLAIN, up=3)))
    assert s.values[:5].tolist() == pytest.approx([75.0] * 5, abs=0.3) and np.isnan(s.values[5:]).all()


def test_a_tune_that_is_not_known(draw, songs, monkeypatch):
    """Not that of the song in its place: an instrument whose line has not been read, and a voice too soft to be heard."""
    assert np.isnan(draw("tune", walk(piece("voice", OTHER, source="trumpet"))).values).all()
    whole = timeline.Series("curve", songs[PLAIN].beat_times, np.full(N, 64.0, np.float32), N * BEAT, "Tune")
    monkeypatch.setattr(mixed_walk, "song_series", lambda key, ctx: whole)
    songs[PLAIN]._cache["parts"][PARTS.index("voice"), 3:] = PLAYS - 1
    s = draw("tune", walk(piece("voice", PLAIN)))
    assert s.values[:3].tolist() == [64.0] * 3 and np.isnan(s.values[3:]).all()


@pytest.mark.parametrize("source, expected", [("", [np.nan] * 2 + [71.0, 71.1]), ("piano", [np.nan] * 4)])
def test_the_tune_where_its_lane_rests(draw, source, expected):
    """The line of the instrument that leads in the harmony's song, if it is heard: here the voice leads for two beats more, then the
    saxophone, which sounds in the rest but not with the piano alone."""
    s = draw("tune", walk(piece("rest", BAND, beats=4, first=6, source=source, up=1), beats=4))
    assert s.values.tolist() == pytest.approx([v if np.isnan(v) else v + 0.8 for v in expected], abs=1e-3, nan_ok=True)


def test_the_tune_of_who_carries_the_harmony(draw):
    """From its beat 16 on the piano leads, and it is what is heard."""
    s = draw("tune", walk(piece("rest", BAND, beats=4, first=14, source="piano", up=2), beats=4))
    assert s.values.tolist() == pytest.approx([np.nan, np.nan, 82.0, 82.0], nan_ok=True)


def test_the_tune_goes_to_the_harmony_and_back(draw, songs):
    """Where the lane of the tune plays but its instrument draws breath, too."""
    songs[BAND]._cache["leaders"].lines[2, 2:4] = np.nan
    s = draw("tune", walk(piece("voice", BAND, beats=6, source="saxophone"), piece("rest", BAND, first=16)))
    assert s.values.tolist() == pytest.approx([70, 70.1, 80, 80, 70.4, 70.5, 80, 80])
    assert np.isnan(draw("tune", walk(piece("rest", PLAIN))).values).all()              # no leaders are known there


def test_the_bass_note(draw):
    """Of the bass's lane alone."""
    s = draw("bass_note", walk(piece("bass", PLAIN, beats=5, up=2), piece("rest", BAND, first=16)))
    assert s.values[:5].tolist() == pytest.approx([38.0] * 5, abs=0.3) and np.isnan(s.values[5:]).all()


# --- the chords -----------------------------------------------------------------------------------


@pytest.mark.parametrize("source, up, chord", [("piano", 0, C), ("piano", 2, D), ("", 0, F_SHARP)])
def test_the_chords_are_of_who_plays(draw, source, up, chord):
    """Here the piano's chord is not that of its song's rest."""
    s = draw("chords", walk(piece("rest", BAND, source=source, up=up)))
    assert set(s.values[:, 0]) == {chord[0]} and (s.values[:, 1] > 0.5).all()


@pytest.mark.parametrize("third, chord", [(4, 0), (3, 12)])
def test_the_chords_hear_every_pitched_lane(draw, songs, third, chord):
    """Over the bare fifth of a piano, the trumpet's note makes it C major or C minor."""
    songs[BAND]._cache["notes of", "piano"], songs[OTHER]._cache["notes of", "trumpet"] = chord_notes((0, 7)), chord_notes((third,), 4)
    s = draw("chords", walk(piece("rest", BAND, source="piano"), piece("voice", OTHER, source="trumpet")))
    assert set(s.values[:, 0]) == {chord}


def test_chords_without_notes(draw, songs):
    """Those that are known are enough; without any, the chords are not known."""
    songs[OTHER]._cache["notes of", "trumpet"] = None
    trumpet = piece("voice", OTHER, source="trumpet")
    assert set(draw("chords", walk(piece("rest", BAND, source="piano"), trumpet)).values[:, 0]) == {0}
    assert np.isnan(draw("chords", walk(trumpet)).values).all()


def test_notes_of_an_instrument(songs, monkeypatch):
    """The three parts are read together, an instrument by itself, each once; not known, they are None."""
    asked = []

    def read(store, tid, cfg, beats, names=("bass", "rest", "voice")):
        asked.append((tid, beats, names))
        return None if "organ" in names else {name: {"notes": name} for name in names}
    monkeypatch.setattr(timeline, "part_notes", read)
    ctx = songs[BAND]
    ctx._cache.clear()
    assert [ctx.notes_of(name) for name in ("rest", "voice", "piano", "piano", "organ", "organ")] == \
        [{"notes": "rest"}, {"notes": "voice"}, {"notes": "piano"}, {"notes": "piano"}, None, None]
    assert asked == [(BAND, N, ("bass", "rest", "voice")), (BAND, N, ("piano",)), (BAND, N, ("organ",))]
    ctx.parts = None
    ctx._cache.clear()
    assert ctx.notes_of("piano") is None and ctx.notes_of("rest") is None


# --- the names ------------------------------------------------------------------------------------


@pytest.mark.parametrize("who, mix, rest, voice", [
    ("parts", "patchwork", None, None), ("leads", "patchwork", None, "Tune"), ("winds", "patchwork", "Harmony", "Tune"),
    ("any", "handover", None, None)])
def test_names_of_the_tracks(draw, who, mix, rest, voice):
    """A lane bears the name of its part, or of its work where others may play there; so do its level and its row."""
    plan = walk(piece("rest", PLAIN), who=who, mix=mix)
    assert mixed_label("part:rest", plan) == (f"{rest} level" if rest else "The rest")
    assert mixed_label("part:voice", plan) == draw("part:voice", plan).label == (f"{voice} level" if voice else "Voice part")
    assert mixed_label("part:drums", plan) == "Drums part" and mixed_label("tune", plan) == "Tune"
    names = {"drums": "Drums", "bass": "Bass", "rest": rest or "The rest", "voice": voice or "Voice"}
    assert lane_labels(plan) == names
    assert draw("walk:songs", plan).rows == [names[part] for part in PARTS]
    assert draw("walk:gain", plan).rows == [names[part] for part in ("drums", "bass", "rest", "voice")]
