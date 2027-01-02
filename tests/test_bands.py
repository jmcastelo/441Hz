"""Patchworks whose lanes take instruments as well as parts (M52, *who plays*): the planner, its material, sound and recipes (no
GUI). The songs are those of `test_parts_walk`, some of them with a piano, a saxophone or percussion."""

import dataclasses
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from hz441.analysis.parts import FLOOR
from hz441.parts import PARTS
from hz441.parts.instruments import INSTRUMENTS
from hz441.parts.voices import LEAD_VOICE
from hz441.lanes import BANDS, FOUR, band_of
from hz441.parts_walk import SOUND, PartPiece, PartsWalk, chord_tones, describe, doubled
from hz441.walk import WalkOptions
from test_parts_walk import BEATS, HAND, PATCH, SONGS, check, material

PIANO, SAX, SHAKER = (np.arange(SONGS) % k == r for k, r in ((3, 0), (4, 3), (5, 2)))      # the songs that have them
HANDS = PIANO & (np.arange(SONGS) // 2 % 2 == 1)                                            # where the piano has the chords
SOLO = np.arange(BEATS) < 80                                                                # where the saxophone leads
FEW = dict(pool=[100 + i for i in (0, 3, 9, 15, 27, 39)], no_repeat=1, mix_keys=6, mix_stretch=0.4,
           mix_harmony="rest", mix_tune="saxophone")      # songs so few that a saxophone would often meet itself
EVERYONE = dict(mix_harmony="rest,piano", mix_tune="voice,saxophone,piano", mix_drums="drums,percussion")


def with_instruments(**changes):
    """In the songs `HANDS` the piano plays the whole chords and the rest their roots alone; elsewhere it is the other way round. The
    saxophone rests at the fourth beat of every eight (the voice does at the first), and is 5 dB louder than the parts."""
    m = material()
    level, edge = dict(m.level), dict(m.edge)
    for name, has, db in (("piano", PIANO, -12.0), ("saxophone", SAX, -5.0), ("percussion", SHAKER, -10.0)):
        level[name] = np.where(np.repeat(has, BEATS), db, FLOOR).astype(np.float32)
        edge[name] = level[name].copy()
    edge["saxophone"][np.arange(len(m.times)) % 8 == 4] = FLOOR
    leads = {"saxophone": np.repeat(SAX, BEATS) & np.tile(SOLO, SONGS), "piano": np.zeros(len(m.times), bool)}
    n, root, notes = np.arange(len(m.times)), m.chord % 12, {}
    for name, whole in (("rest", ~HANDS[m.song]), ("piano", HANDS[m.song])):
        notes[name] = np.zeros((len(n), 12), np.uint8)
        for step in (0, np.where(m.chord >= 12, 3, 4), 7):
            notes[name][n, (root + step) % 12] = np.where(whole | (np.asarray(step) == 0).all(), 100, 0)
    return dataclasses.replace(m, **(dict(level=level, edge=edge, leads=leads, notes=notes) | changes))


@pytest.fixture(scope="module")
def songs():
    return with_instruments()


def walk(m, seconds=90, row=0, pool=None, base=PATCH, **options):
    w = PartsWalk(m, row, dataclasses.replace(base, **options), pool=pool)
    w.more(seconds)
    return w


def chosen(w, lane):
    """The lane's pieces after the starting song's."""
    return [p for p in w.plan.lanes[lane].pieces if p.at > 0]


def pieces(w):
    return [(p.lane, p.source, p.row, p.beats, p.up, p.at) for p in w.plan.pieces]


def twice(w):
    """The pairs of pieces that let the same sound be heard twice."""
    found = w.plan.pieces
    return [(a, b) for i, a in enumerate(found) for b in found[i + 1:] if a.track_id == b.track_id and doubled(a.source, b.source)
            and a.at < b.at + b.length - 1e-6 and b.at < a.at + a.length - 1e-6]


# --- who may play -------------------------------------------------------------------------------------


def test_a_lane_plays_its_own_part_unless_told():
    assert band_of(WalkOptions()) == {part: (part,) for part in PARTS}
    assert PartPiece(0, 1, 1, 0, 0, 0, 0, lane="rest").source == "rest"


def test_who_is_asked_for():
    """In one order, however they were written; nobody but for the harmony."""
    band = band_of(WalkOptions(mix_harmony="organ,piano,", mix_tune="", mix_drums="percussion,drums"))
    assert band == {"drums": ("drums", "percussion"), "bass": ("bass",), "rest": ("piano", "organ"), "voice": ()}


@pytest.mark.parametrize("option, name", [("mix_harmony", "voice"), ("mix_harmony", "percussion"), ("mix_tune", "drums"),
                                          ("mix_tune", "rest"), ("mix_drums", "piano"), ("mix_tune", "bagpipes")])
def test_who_cannot_play_there(option, name):
    with pytest.raises(ValueError, match=name):
        band_of(WalkOptions(**{option: name}))


@pytest.mark.parametrize("name, harmony, tune", [
    ("parts", 1, 1), ("leads", 1, 1 + len(INSTRUMENTS)), ("winds", 1, 4), ("any", 6, 1 + len(INSTRUMENTS))])
def test_choices_by_name(name, harmony, tune):
    """In the order of the lanes' sources, as the form writes them; the first is what a walk does by itself."""
    band = band_of(WalkOptions(**BANDS[name]))
    assert (len(band["rest"]), len(band["voice"]), band["drums"]) == (harmony, tune, ("drums",))
    assert BANDS[name] == {"mix_harmony": ",".join(band["rest"]), "mix_tune": ",".join(band["voice"]), "mix_drums": "drums"}
    assert (WalkOptions(**BANDS[name]) == WalkOptions()) == (name == "parts")


def test_somebody_carries_the_harmony(songs):
    with pytest.raises(ValueError, match="harmony"):
        PartsWalk(songs, 0, dataclasses.replace(PATCH, mix_harmony=""))


def test_every_instrument_has_a_lane():
    assert set().union(*(lane.sources for lane in FOUR.values())) == {*PARTS, *INSTRUMENTS}


@pytest.mark.parametrize("a, b, same", [("rest", "piano", True), ("piano", "rest", True), ("rest", "percussion", True), ("piano", "piano", True),
                                        ("voice", "voice", True), ("piano", "saxophone", False), ("rest", "voice", False),
                                        ("drums", "percussion", False), ("rest", "bass", False)])
def test_the_same_sound(a, b, same):
    assert doubled(a, b) == same


# --- the planner --------------------------------------------------------------------------------------


def test_the_harmony_by_an_instrument(songs):
    """The starting song whole, in its four parts, then only pianos."""
    w = walk(songs, mix_harmony="piano")
    check(songs, w)
    assert all(p.source == p.lane for p in w.plan.pieces if p.at == 0)
    lead = chosen(w, "rest")
    assert len(lead) > 8 and {p.source for p in lead} == {"piano"} and all(PIANO[songs.song[p.row]] for p in lead)
    assert all(p.source == p.lane for lane in ("drums", "bass", "voice") for p in w.plan.lanes[lane].pieces)


def test_its_chords_are_followed(songs):
    """What the piano's song plays there is what the others agree with."""
    w = walk(songs, mix_harmony="piano", mix_keys=6, mix_stretch=0.4, variety=1)
    due = np.concatenate([(songs.chord[p.row:p.row + p.beats] % 12 + p.up) % 12 for p in w.plan.lanes["rest"].pieces])
    same, at = [], w.plan.lanes["bass"].pieces[0].beats
    for p in chosen(w, "bass"):
        same += ((songs.chord[p.row:p.row + p.beats] % 12 + p.up) % 12 == due[at:at + p.beats]).tolist()
        at += p.beats
    assert np.mean(same) > 0.95


def test_whoever_fits_best(songs):
    """All those asked for take turns."""
    w = walk(songs, 300, **EVERYONE)
    check(songs, w)
    who = {lane: Counter(p.source for p in chosen(w, lane)) for lane in PARTS}
    assert min(who["rest"][s] for s in ("rest", "piano")) > 3 and min(who["voice"][s] for s in ("voice", "saxophone")) > 3
    assert min(who["drums"][s] for s in ("drums", "percussion")) > 1 and set(who["bass"]) == {"bass"}


def test_the_fuller_harmony(songs):
    """Of the rest of a song and its piano, on the same chords, the one that plays more of them."""
    found = [p for seed in range(3) for p in chosen(walk(songs, mix_harmony="rest,piano", seed=seed), "rest")]
    both = [p.source for p in found if PIANO[songs.song[p.row]]]
    assert set(both) == {"rest", "piano"}
    assert all(p.source == ("piano" if HANDS[songs.song[p.row]] else "rest") for p in found if PIANO[songs.song[p.row]])


def test_how_much_of_its_chords_it_plays():
    """C major, A minor and none; of C, E and G: all of the first, two of the second."""
    plays = np.zeros((4, 12), np.uint8)
    plays[:3, [0, 4, 7]] = 9
    assert chord_tones(plays, np.array([0, 21, 24, 0])) == pytest.approx([1, 2 / 3, 0, 0])
    m = with_instruments()
    assert m.holds(np.array([0, 6 * BEATS]), 8, "piano") == pytest.approx([1 / 3, 1]) and not m.holds(np.array([0]), 8, "voice").any()


def test_an_instrument_has_the_tune_only_where_it_leads(songs):
    w = walk(songs, mix_tune="saxophone,piano")
    tune = chosen(w, "voice")
    assert len(tune) > 10 and {p.source for p in tune} == {"saxophone"}                         # (the piano never leads)
    assert all(SAX[songs.song[p.row]] and SOLO[p.row % BEATS:p.row % BEATS + p.beats].mean() >= 0.5 for p in tune)


def test_but_carries_the_harmony_anywhere(songs):
    assert len(chosen(walk(songs, mix_harmony="saxophone"), "rest")) > 8
    assert {p.row % BEATS >= 80 for p in chosen(walk(songs, mix_harmony="saxophone", variety=8), "rest")} == {False, True}


def test_the_tune_is_cut_where_its_own_player_rests(songs):
    """At the saxophone's quiet beats, not at those of the voice."""
    for tune, quiet in (("saxophone", 4), ("voice", 0)):
        found = [p.row % 8 for seed in range(3) for p in chosen(walk(songs, mix_tune=tune, seed=seed, mix_fit=False), "voice")]
        assert len(found) > 50 and np.mean(np.array(found) == quiet) > 0.7, tune                # (of two places, by chance: half)


def test_as_loud_as_the_part_it_stands_for(songs):
    """A piano as the starting song's rest, a saxophone as its voice: by its own level, not by its song's rest; also when the
    starting song comes back with its piano."""
    w = walk(songs, 200, mix_harmony="piano", mix_tune="saxophone", no_repeat=2)
    assert any(p.track_id == 100 for p in chosen(w, "rest"))
    for lane, db in (("rest", 2.0), ("voice", -5.0)):
        for p in chosen(w, lane):
            want = songs.loud[0] - songs.loud[songs.song[p.row]] + db
            assert p.gain_db == pytest.approx(min(want, 10), abs=0.01)                      # (raised by 10 dB at most)


@pytest.mark.parametrize("harmony", ["rest", "saxophone"])
def test_never_the_same_sound_twice(songs, harmony):
    """A saxophone neither with itself nor with the rest it is part of, though a song's bass may play under it."""
    walks = [walk(songs, 200, seed=seed, **(FEW | dict(mix_harmony=harmony))) for seed in range(4)]
    assert not any(map(twice, walks))
    met = {frozenset((a.source, b.source)) for w in walks for a in w.plan.pieces for b in w.plan.pieces
           if a.lane < b.lane and a.track_id == b.track_id and b.at > 0 and a.at < b.at + b.length - 1e-6 and b.at < a.at + a.length - 1e-6}
    assert {"bass", "saxophone"} in met


def test_a_lane_without_anybody_rests(songs):
    """After the starting song; the others play on."""
    w = walk(songs, mix_tune="", mix_drums="")
    check(songs, w, gaps=True)
    assert not chosen(w, "voice") and not chosen(w, "drums") and len(chosen(w, "bass")) > 10 and w.time >= 90
    assert w.plan.length == pytest.approx(w.time)                       # (whoever plays it goes by this)
    assert set(w.plan.sounding(60.0)) == {"rest", "bass"}
    assert pieces(walk(songs, mix_tune="trumpet", mix_drums="")) == pieces(w)                   # nobody has a trumpet


def test_nobody_can_carry_the_harmony(songs):
    """The starting song, then the end."""
    w = walk(songs, mix_harmony="organ")
    check(songs, w, gaps=True)
    assert w.ended and not chosen(w, "rest") and w.time < 30 and w.short and w.able["rest"] == 0


def test_a_walk_ends_in_time_or_short(songs):
    """With a length, whether it got there; without one, never by itself but for want of songs."""
    for harmony, limit, short in (("rest", 60, False), ("organ", 60, True), ("organ", None, True)):
        w = PartsWalk(songs, 0, dataclasses.replace(PATCH, mix_harmony=harmony), seconds=limit)
        assert not w.short
        w.more(90)
        assert w.ended and w.short is short, (harmony, limit)
    assert not walk(songs).short


@pytest.mark.parametrize("pool", [None, range(100, 112)])
def test_how_many_songs_can(songs, pool):
    """Those of the pool, but for the starting one, with a place long enough for somebody who may play there."""
    short = np.repeat(np.arange(SONGS) >= 20, BEATS) & (np.arange(len(songs.times)) % 40 >= 12)     # a piano of three bars at a time
    m = dataclasses.replace(songs, level=songs.level | {"piano": np.where(short, FLOOR, songs.level["piano"])})
    first = int(m.offsets[3])
    w = walk(m, 1, row=first, pool=pool, mix_harmony="piano", mix_tune="saxophone")
    among = np.ones(SONGS, bool) if pool is None else np.isin(m.track_ids, list(pool))

    def places(song, lane, ok):
        n = FOUR[lane].long * w.unit
        return any(ok[s:s + n].mean() >= 0.95 for s in m.windows(n)[0] if m.song[s] == song)
    piano = [i for i in range(SONGS) if among[i] and PIANO[i] and i != 3 and places(i, "rest", m.level["piano"] > -30)]
    sax = [i for i in range(SONGS) if among[i] and SAX[i] and i != 3 and places(i, "voice", m.leads["saxophone"])]
    assert PIANO[3] and SAX[3] and w.able == {"rest": len(piano), "voice": len(sax)} and 0 < len(piano) and 0 < len(sax)
    assert walk(m, 1, row=first, pool=pool, mix_harmony="piano", mix_tune="").able["voice"] == 0


def test_handovers_are_of_whole_songs(songs):
    assert pieces(walk(songs, base=HAND, **EVERYONE)) == pieces(walk(songs, base=HAND))


def test_instruments_nobody_asked_for_change_nothing(songs):
    plain = material(notes={"rest": songs.notes["rest"]})
    assert pieces(walk(songs)) == pieces(walk(plain)) == pieces(walk(songs, mix_tune="voice,trumpet"))


def test_the_notes_are_those_of_who_plays(songs):
    """The piano beside the bass by a semitone in every song but some: a piano is taken from these, as the bass is chosen by the
    notes the piano plays, not by those of the rest."""
    n = len(songs.times)
    root = songs.chord % 12
    beside = songs.song % 2 == 1
    notes = {name: np.zeros((n, 12), np.uint8) for name in ("bass", "rest", "voice", "piano")}
    notes["piano"][np.arange(n), root] = notes["voice"][np.arange(n), root] = 100
    notes["bass"][np.arange(n), (root + beside) % 12] = 100
    notes["rest"][np.arange(n), (root + 1) % 12] = 100                                          # as if the bass beside it were right
    m = dataclasses.replace(songs, notes=notes)
    w = walk(m, mix_harmony="piano")
    assert np.mean([beside[p.row] for p in chosen(w, "bass")[3:]]) < 0.25                       # (once the rest has left)
    lead = np.concatenate([np.roll(notes[p.source][p.row:p.row + p.beats], p.up, 1) for p in w.plan.lanes["rest"].pieces])
    assert w.playing.tolist() == [1 << int(k) for k in lead.argmax(1)]


def test_another_piece(songs):
    """Of those who may play there, and not of a song that would be heard twice, now or by what is planned after."""
    sources = Counter()
    for seed in range(8):
        w = walk(songs, 60, seed=seed, **FEW)
        for lane in PARTS:
            for old in chosen(w, lane):
                if (new := w.another(old)) is not None:
                    assert new.source in band_of(w.options)[lane] and new.track_id != old.track_id and w.plan.change(old, new)
                    sources[new.source] += 1
        assert not twice(w)
        w.more(60)
        assert not twice(w)
    assert min(sources[s] for s in ("rest", "saxophone", "bass", "drums")) > 0


def test_described(songs):
    text = describe(walk(songs, mix_harmony="piano").plan, str)
    assert ":" in text and "  rest (piano): " in text and "  rest: 100 @ 0:00" in text and "bass (" not in text


# --- the material -------------------------------------------------------------------------------------


def test_material_of_a_song_with_instruments(project, tmp_path, monkeypatch):
    """The levels, the edges and the notes of its instruments, and where each leads; not those of what is left of the rest."""
    from hz441.features.part_notes import LEADER, NOBODY
    from test_parts import made_up_notes

    monkeypatch.setattr(project, "parts", type(project.parts)(tmp_path))
    emb = project.load_embedding("all")
    tids = [int(t) for t in emb.track_ids[1:3]]
    for tid in tids:
        rows = emb.rows(tid)
        n = rows.stop - rows.start
        chord, notes = made_up_notes(n)
        for name in ("piano", "percussion"):
            notes |= {f"{name}_{kind}": notes[f"rest_{kind}"] for kind in ("notes", "pitch")}
        times, steps = emb.times[rows], int(np.ceil(10 * (emb.times[rows][-1] + 1)))
        folder = project.parts.path(tid)
        folder.mkdir(parents=True)
        np.save(folder / "levels.npy", np.full((5, steps), 0.01, np.float32))
        own = np.full((3, steps), 0.001, np.float32)
        k = n // 2                                              # the piano comes in within this beat
        assert times[k + 1] - times[k] > 0.4
        own[0, :int(np.ceil(10 * (times[k] + times[k + 1]) / 2))] = 0
        if tid == tids[0]:
            leader = np.where(np.arange(n) < n // 2, 0, 1).astype(np.uint8)     # the voice, then the piano
            leader[-1] = NOBODY
            notes[LEADER] = leader
            np.save(folder / "instruments.npy", own)
        (folder / "info.json").write_text(json.dumps({"instruments": ["piano", "percussion", "left"]} if tid == tids[0] else {}))
        project.parts.save_notes(tid, project.cfg.key, notes)
    m = project.parts_material(emb, project.tracks())
    rows, other = emb.rows(tids[0]), emb.rows(tids[1])
    n = rows.stop - rows.start
    assert m.ready.tolist() == [int(t) in tids for t in emb.track_ids]
    assert set(m.level) == {*PARTS, LEAD_VOICE, "piano", "percussion"} and set(m.edge) == {"voice", LEAD_VOICE, "piano", "percussion"}
    piano, starts = m.level["piano"][rows], m.edge["piano"][rows]
    assert (piano[:k] == FLOOR).all() and -20 < piano[k] < -10.5 and piano[k + 1:] == pytest.approx(-10, abs=0.1) and (m.level["rest"][rows] == pytest.approx(0, abs=0.01))
    assert (starts[:k + 1] == FLOOR).all() and starts[k + 1:] == pytest.approx(-10, abs=0.1)
    assert (m.level["percussion"][rows] == pytest.approx(-10, abs=0.01)) and (m.level["piano"][other] == FLOOR).all()
    assert m.leads["piano"][rows].tolist() == (leader == 1).tolist() and not m.leads["piano"][other].any()
    assert not m.leads["percussion"].any() and set(m.leads) <= set(INSTRUMENTS)
    assert np.array_equal(m.notes["piano"][rows], m.notes["rest"][rows]) and m.notes["piano"][rows].any()
    assert not m.notes["piano"][other].any()
    blocks = project.walk_blocks(emb)
    assert len(m.sound) == len(SOUND) and all(x is blocks.parts[b] and scale == blocks.scale[b] for (x, scale), b in zip(m.sound, SOUND))
    assert not {"harmony", "pitch", "bass", "chords"} & set(SOUND)


# --- sound and recipes --------------------------------------------------------------------------------

HZ = {"bass": 110, "rest": 440, "voice": 660, "piano": 350, "saxophone": 520, "percussion": 800, "drums": 1000}


@pytest.fixture(scope="module")
def sounding(songs, tmp_path_factory):
    """A walk with instruments, and the files of its songs: every part and instrument a tone of its own."""
    import soundfile as sf

    from hz441.audition import SR

    folder = tmp_path_factory.mktemp("sound")

    def sound(tid, source):
        path = folder / f"{tid}-{source}.wav"
        if not path.exists():
            i = int(tid) - 100
            n = int(songs.ends[(i + 1) * BEATS - 1] * SR)
            x = 0.1 * np.sin(2 * np.pi * HZ[source] * 2 ** (songs.tuning[i] / 12) * np.arange(n) / SR)
            sf.write(path, np.stack([x, x], 1), SR)
        return path
    return walk(songs, 40, seed=1, mix_harmony="piano", mix_tune="saxophone", mix_drums="percussion"), sound


@pytest.mark.slow("renders whole walks")
def test_each_piece_sounds_of_its_source(songs, sounding, monkeypatch):
    """The right file, tuned as the walk is and moved by its semitones, with the windows of its instrument."""
    from hz441 import parts_sound
    from hz441.audition import SR
    from hz441.lay import WINDOWS, lay

    w, sound = sounding
    laid = []
    monkeypatch.setattr(parts_sound, "lay", lambda *a: laid.append(a[-1]) or lay(*a))
    assert set(WINDOWS) == {*PARTS, *INSTRUMENTS}
    for lane in ("rest", "voice"):
        out = parts_sound.render_parts(w.plan, sound, (0.0, 30.0), parts=[lane])[:, 0]
        found = [p for p in w.plan.lanes[lane].pieces if p.at + p.length < 30]
        assert {p.source for p in found} == {lane, {"rest": "piano", "voice": "saxophone"}[lane]}
        for p in found:
            a = int((p.at + 0.2) * SR)
            x = out[a:a + int((p.length - 0.4) * SR)]
            got = np.argmax(np.abs(np.fft.rfft(x * np.hanning(len(x)), 8 * len(x)))) * SR / (8 * len(x))
            want = HZ[p.source] * 2 ** ((p.up + songs.tuning[0]) / 12)
            assert abs(1200 * np.log2(got / want)) < 8, p.source
    assert set(laid) == {"rest", "voice", "piano", "saxophone"}


@pytest.mark.slow("renders a walk twice")
def test_live_as_rendered(songs, sounding):
    from hz441.audition import SR
    from hz441.parts_sound import PartsStream, render_parts

    w, sound = sounding
    whole = render_parts(w.plan, sound, (20.0, 22.0))
    stream = PartsStream()
    try:
        stream.set_plan(w.plan, sound, songs.track_ids)
        stream.seek(20.0)
        stream.prefetch(wait=True)
        live = np.concatenate([stream.render(441) for _ in range(200)])
        assert np.abs(live[SR // 100:] - whole[SR // 100:]).max() < 1e-3 and np.abs(live).max() > 0.1
    finally:
        stream.close()


def test_saved_and_opened(songs):
    """Who plays is kept; a song that no longer has the instrument is left out, named, and its lane rests there."""
    from hz441.parts_walk import from_recipe, to_recipe
    from hz441.walk import recipe_options

    class Space:
        def __contains__(self, t):
            return t in songs.track_ids

        def segment_at(self, t, at):
            a = (t - 100) * BEATS
            return int(a + np.searchsorted(songs.times[a:a + BEATS], at, side="right") - 1)

    w = walk(songs, 60, **EVERYONE)
    tracks = {int(t): SimpleNamespace(path=f"/music/{t}.flac", label=f"song {t}") for t in songs.track_ids}
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, tracks, "all")))
    plan, missing = from_recipe(data, Space(), tracks, SimpleNamespace(has=lambda t, source: True))
    assert not missing and recipe_options(data) == w.options
    assert [(p.lane, p.source, p.row, p.up) for p in plan.pieces] == [(p.lane, p.source, p.row, p.up) for p in w.plan.pieces]
    lost = next(p for p in w.plan.pieces if p.source == "piano")
    plan, missing = from_recipe(data, Space(), tracks, SimpleNamespace(has=lambda t, source: (t, source) != (lost.track_id, "piano")))
    assert missing == [f"song {lost.track_id}"] and "rest" not in plan.sounding(lost.at + 0.1)
    assert len(plan.pieces) == sum((p.track_id, p.source) != (lost.track_id, "piano") for p in w.plan.pieces)
    for d in data["pieces"]:                                                                    # saved before M52
        del d["source"]
    old = from_recipe(data, Space(), tracks, SimpleNamespace(has=lambda t, source: source in PARTS))
    assert not old[1] and all(p.source == p.lane for p in old[0].pieces)
