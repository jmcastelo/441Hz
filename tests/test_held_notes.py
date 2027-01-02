"""*Notes finish* (M57): which notes a cut breaks (`analysis.held`), and pieces of mixed walks that start and end between notes."""

import dataclasses

import numpy as np
import pytest

from hz441.analysis.held import MARGIN, held
from hz441.parts.voices import LEAD_VOICE
from hz441.parts_walk import BAR, PartsWalk

from helpers import pick
from test_notes import rows
from test_parts_walk import BEATS, HAND, PATCH, SONGS, check, material
from test_walk_controls import app, controls, heard  # noqa: F401 (fixtures)

PITCHED_LANES = "bass", "rest", "voice"


# --- the notes at a cut -------------------------------------------------------------------------------


def cuts(*notes, beats=4):
    """The shares broken at the starts and at the ends of beats of a second."""
    at = np.arange(beats, dtype=float)
    found = held(rows(*((*note, 60, 0.9) for note in notes)), at, at + 1)
    assert found.shape == (beats, 2) and found.dtype == np.float32
    return found.T.tolist()


def test_a_note_held_over_a_beat():
    """From 0 to 2: it is broken by a cut at 1, whether a piece starts or ends there, and by no other."""
    assert cuts((0, 2)) == [[0, 1, 0, 0], [1, 0, 0, 0]]


@pytest.mark.parametrize("notes", [[], [(0, 1), (1, 2), (2, 3)], [(1.3, 1.7)]])
def test_nothing_broken(notes):
    assert cuts(*notes) == [[0] * 4, [0] * 4]


def test_a_share_of_what_sounds():
    """Of the three notes that sound after 1, one began before it; of the two before it, one ends there."""
    starts, ends = cuts((0, 1), (0, 2), (1, 2), (1, 3))
    assert starts == pytest.approx([0, 1 / 3, 1, 0]) and ends == pytest.approx([1 / 2, 1 / 3, 0, 0])


@pytest.mark.parametrize("early, late, broken", [(0.5, 0.5, 1), (0.5, 0.09, 0), (0.09, 0.5, 0), (0.11, 0.11, 1)])
def test_close_to_a_cut_is_not_broken(early, late, broken):
    """A note that begins a little before the beat, as players do, or ends a little after it."""
    starts, ends = cuts((1 - early, 1 + late))
    assert starts[1] == ends[0] == broken and sum(starts) == sum(ends) == broken


def test_many_notes_as_counted_one_by_one():
    rng = np.random.default_rng(5)
    first = rng.uniform(0, 60, 400)
    notes = np.stack([first, first + rng.exponential(0.7, 400), np.full(400, 60), np.ones(400)], 1)
    at = np.sort(rng.uniform(0, 62, 90))
    found = held(notes, at[:-1], at[1:])
    for k, (a, b) in enumerate(zip(at[:-1], at[1:])):
        for cut, side, got in ((a, -MARGIN, found[k, 0]), (b, MARGIN, found[k, 1])):
            there = (notes[:, 0] + side < cut) & (cut < notes[:, 1] + side)
            broken = (notes[:, 0] + MARGIN < cut) & (cut < notes[:, 1] - MARGIN)
            assert got == pytest.approx(broken.sum() / max(there.sum(), 1))


# --- in a space's songs -------------------------------------------------------------------------------


def test_beside_what_is_usual_in_the_song():
    """A song whose notes are all held is no worse than one whose notes are all short: its cuts are as usual there."""
    cut = np.zeros((SONGS * BEATS, 2), np.float32)
    cut[:BEATS] = 1                                                 # song 0: every cut breaks everything; song 1: the starts of half of its bars
    cut[BEATS:2 * BEATS:2 * BAR, 0] = cut[2 * BEATS + BAR - 1:3 * BEATS:2 * BAR, 1] = 1     # song 2: the ends of the others
    m = material(held={"bass": cut})
    s = np.array([0, 3 * BAR, BEATS, BEATS + BAR, 2 * BEATS, 2 * BEATS + BAR, 3 * BEATS])
    assert m.broken(s, BAR, "bass") == pytest.approx([0, 0, 0.5, -0.5, 0.5, -0.5, 0])
    assert m.broken(s[2:4], 2 * BAR, "bass") == pytest.approx([0.5, -0.5])
    assert not m.broken(s, BAR, "voice").any()                      # (nothing is known of it)


@pytest.fixture
def two_songs(project, tmp_path, monkeypatch):
    """The material of a project with two separated songs, one of whose notes were heard, a note over every second beat (`rows`: its
    beats), and that has a hit on every beat, three on every fourth."""
    from hz441.features.part_notes import HITS
    from test_finer_wheel import C2, C4
    from test_parts import made_up_notes

    monkeypatch.setattr(project, "parts", type(project.parts)(tmp_path))
    emb = project.load_embedding("all")
    heard_, unheard = (int(t) for t in emb.track_ids[1:3])
    monkeypatch.setattr(project.parts, "instruments", lambda tid: ("piano", "percussion", "left"))
    for name, players in (("levels", 5), ("instrument_levels", 3)):
        monkeypatch.setattr(project.parts, name, lambda tid, n=players: np.full((n, 400), 0.01, np.float32))
    for tid in (heard_, unheard):
        project.parts.path(tid).mkdir(parents=True)
        (project.parts.path(tid) / "info.json").write_text("{}")
        beats = emb.rows(tid).stop - emb.rows(tid).start
        hits = np.zeros((beats, 3, 12), np.float32)
        hits[:, 0, 0] = 2.0
        hits[::4, 1, [0, 6]] = 2.0, 1.0
        project.parts.save_notes(tid, project.cfg.key, made_up_notes(beats)[1] | ({HITS: hits} if tid == heard_ else {}))
    r = emb.rows(heard_)
    t = emb.times[r]
    end = t[-1] + emb.durations[r][-1]

    def notes(pitch, sure=0.9, of=2):
        """Held over every second beat."""
        return np.array([(t[k], t[k + of] - 0.01, pitch, sure) for k in range(0, len(t) - of, of)] + [(end - 0.2, end + 0.5, pitch, sure)])
    project.parts.save_played(heard_, {"bass": notes(C2), "rest": notes(C4), "voice": notes(C4, sure=0.05), "piano": notes(C4),
                                       "percussion": notes(C4), "left": notes(C4)})
    m = project.parts_material(emb, project.tracks())
    assert m.ready.tolist() == [int(t) in (heard_, unheard) for t in emb.track_ids]
    return m, r


def test_read_from_the_notes_of_the_parts(two_songs):
    """Of the song whose notes were heard, whatever has a pitch, but the notes that do not count; the others' stay 0."""
    m, r = two_songs
    assert {"bass", "rest", "piano"} <= set(m.held) and "percussion" not in m.held
    for source in ("bass", "rest", "piano"):
        found = m.held[source]
        assert found[r][1:9, 0].tolist() == [1, 0] * 4 and found[r][:8, 1].tolist() == [1, 0] * 4
        assert found[r.stop - 1, 1] == 1                            # (a note over the end of its last beat)
        assert not found[:r.start].any() and not found[r.stop:].any()
    assert not m.held.get("voice", np.zeros(1)).any()               # (too unsure to count)


def test_how_many_notes_and_hits_begin(two_songs):
    """In each beat; a hit half as strong as the strongest is half a hit. In a song whose notes were not heard it is not known."""
    m, r = two_songs
    assert set(m.begins) == {"bass", "rest", "voice", LEAD_VOICE, "piano", "drums"}
    assert m.begins["piano"][r][:8].tolist() == [1, 0] * 4 and m.begins["voice"][r][0] == 0
    assert m.begins["drums"][r][:8].tolist() == [2.5, 1, 1, 1] * 2
    for source in m.begins:
        assert np.isfinite(m.begins[source][r]).all() and np.isnan(m.begins[source][:r.start]).all() and np.isnan(m.begins[source][r.stop:]).all()


# --- walks --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def songs():
    """In each song and part half of the bars, drawn, begin inside held notes."""
    rng = np.random.default_rng(8)
    cut = {}
    for part in PITCHED_LANES:
        cut[part] = np.zeros((SONGS * BEATS, 2), np.float32)
        bars = np.flatnonzero(rng.random(SONGS * BEATS // BAR) < 0.5) * BAR
        cut[part][bars, 0] = 1
        cut[part][bars[bars > 0] - 1, 1] = 1
    return material(held=cut)


def walk(m, options, seconds=90, row=0):
    w = PartsWalk(m, row, options)
    w.more(seconds)
    return w


def broken(m, w, part):
    """The share of the lane's pieces, after the starting song's, that begin, and that end, inside held notes."""
    pieces = [p for p in w.plan.lanes[part].pieces if p.at > 0]
    return np.array([[m.held[part][p.row, 0], m.held[part][p.row + p.beats - 1, 1]] for p in pieces]).mean(0)


@pytest.mark.parametrize("part", PITCHED_LANES)
def test_pieces_go_from_note_to_note(songs, part):
    """At their starts and at their ends, in most of the places in which a walk that does not ask would break them."""
    now, before = (np.mean([broken(songs, walk(songs, dataclasses.replace(PATCH, mix_finish=on, seed=seed)), part) for seed in range(4)],
                           axis=0) for on in (True, False))
    assert (now < 0.2).all() and (before > 0.3).all()


def test_the_walk_holds_together(songs):
    check(songs, walk(songs, dataclasses.replace(PATCH, mix_finish=True)))


@pytest.mark.parametrize("part", PITCHED_LANES)
def test_another_piece_does_too(songs, part):
    def share(on):
        w = walk(songs, dataclasses.replace(PATCH, mix_finish=on))
        new = [w.another(p) for p in w.plan.lanes[part].pieces[1:]]
        return np.mean([songs.held[part][p.row, 0] + songs.held[part][p.row + p.beats - 1, 1] for p in new if p]) / 2
    assert share(True) < 0.2 < share(False)


def pieces(w):
    return repr(w.plan.pieces)


def test_off_or_without_notes_nothing_changes(songs):
    """Off, it is the walk of songs whose notes nobody heard; and these are the same walk on or off."""
    unheard = dataclasses.replace(songs, held={})
    plain = pieces(walk(unheard, dataclasses.replace(PATCH, mix_finish=False)))
    assert pieces(walk(unheard, PATCH)) == plain == pieces(walk(songs, dataclasses.replace(PATCH, mix_finish=False)))
    assert pieces(walk(songs, PATCH)) != plain


def test_a_handover_does_not_ask(songs):
    assert pieces(walk(songs, HAND)) == pieces(walk(dataclasses.replace(songs, held={}), HAND))


# --- its tick -----------------------------------------------------------------------------------------


def test_the_tick_shows_where_notes_are_known(controls, monkeypatch):  # noqa: F811
    """Of songs that the walk may play, in a patchwork; it comes when Dettato has read them."""
    c, store = controls, controls.state.project.parts
    songs_ = [int(t) for t in c.songs.chooser.embedding().track_ids[:2]]
    read = set()
    monkeypatch.setattr(store, "ids", lambda: set(songs_))
    monkeypatch.setattr(store, "with_played", lambda: read)
    c.state.partsChanged.emit()
    pick(c.parts.mix, "patchwork")
    assert not c.parts.finish.isVisibleTo(c) and c.options().mix_finish
    read = {songs_[1], 10 ** 6}
    c.state.notesHeard.emit()
    assert c.parts.finish.isVisibleTo(c)
    pick(c.parts.mix, "handover")
    assert not c.parts.finish.isVisibleTo(c)
    pick(c.parts.mix, "patchwork")
    c.state.set_shown(songs_[:1])
    pick(c.songs.pool, "checked")
    assert not c.parts.finish.isVisibleTo(c)
