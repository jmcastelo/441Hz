"""Whether the notes of two parts fit: `analysis.note_fit`, what is read for it, and the patchworks that choose by it (no GUI)."""

import dataclasses

import numpy as np
import pytest

from hz441.analysis import note_fit as F
from hz441.parts_walk import NOTES, PartsWalk
from test_parts_walk import BEATS, HAND, PATCH, STEADY, material

C, CIS, D, E, G, B = 0, 1, 2, 4, 7, 11


def notes(*beats):
    """(beats, 12) classes, each beat {class: how strong}."""
    out = np.zeros((len(beats), 12), np.uint8)
    for b, found in enumerate(beats):
        for i, x in found.items():
            out[b, i] = x
    return out


def fit(x, y, up=0):
    return float(F.fits(x, np.zeros(1, int), F.played(y), np.zeros(1, int), len(x), up)[0])


# --- the notes of a beat ------------------------------------------------------------------------------


def test_classes_fold_the_octaves():
    semitones = np.zeros((3, 84))
    semitones[0, [0, 12, 40]] = 1, 1, 0.8                        # C twice, and an E
    semitones[1, [0, 7, 14]] = 1, 0.29, 0.31                     # a G too weak to count, a D just strong enough
    found = F.classes(semitones)
    assert found.dtype == np.uint8 and found[0, C] == 255 and found[0, E] == 102 and not found[2].any()
    assert np.flatnonzero(found[1]).tolist() == [C, D]


def test_what_is_heard_is_never_lost():
    """In a beat a thousand times weaker than the song's strongest the notes are still there."""
    assert F.classes(np.array([[1.0] * 1 + [0] * 11, [0] * 4 + [1e-4] + [0] * 7]))[1].tolist() == [0] * 4 + [1] + [0] * 7


@pytest.mark.parametrize("silent", [np.zeros((4, 84)), np.full((4, 84), np.nan), np.zeros((0, 84))])
def test_nothing_played(silent):
    found = F.classes(silent)
    assert found.shape == (len(silent), 12) and not found.any()


def test_a_bit_for_each_class_and_moved():
    mask = F.played(notes({C: 9, E: 1}, {B: 200}, {}))
    assert mask.tolist() == [0b10001, 1 << 11, 0]
    for up in (-13, -1, 0, 1, 5, 12):
        assert F.moved(mask, up).tolist() == F.played(np.roll(notes({C: 9, E: 1}, {B: 200}, {}), up, 1)).tolist()


# --- how well they fit --------------------------------------------------------------------------------


@pytest.mark.parametrize("tune, want", [
    ({C: 100}, 1), ({CIS: 100}, -1), ({B: 100}, -1),             # on one, beside one, also over the end of the octave
    ({D: 100}, 0),                                               # neither
    ({C: 60, CIS: 40}, 0.2), ({C: 50, D: 50}, 0.5), ({}, 0)])
def test_fit_with_a_chord(tune, want):
    assert fit(notes(tune), notes({C: 1, E: 255, G: 3})) == pytest.approx(want)


def test_a_note_on_one_and_beside_another_fits():
    assert fit(notes({C: 100}), notes({C: 9, CIS: 9})) == 1


def test_fit_over_several_beats():
    """Loud beats count more; those in which the other is silent not at all."""
    tune, chords = notes({C: 100}, {CIS: 50}, {CIS: 255}), notes({C: 1}, {C: 1}, {})
    assert fit(tune, chords) == pytest.approx(50 / 150)
    assert fit(tune[2:], chords[2:]) == 0


def test_fit_in_another_key():
    tune, chords = notes({CIS: 9}, {D: 9}), notes({D: 1}, {E: 1})
    assert fit(tune[:1], chords[:1], 1) == fit(tune[:1], chords[:1], 13) == fit(tune[:1], chords[:1], -11) == 1
    assert fit(tune[1:], chords[1:], 2) == 1 and fit(tune[1:], chords[1:], 1) == -1


def test_many_passages_at_once():
    """Of one part with one of the other's, and the other way about: as each by itself, worked out plainly."""
    rng = np.random.default_rng(3)
    a, b = (np.where(rng.random((60, 12)) < 0.3, rng.integers(1, 256, (60, 12)), 0).astype(np.uint8) for _ in range(2))
    b[::7] = 0

    def plainly(x, y):
        x, y = x.astype(float), y > 0
        x = x * y.any(1, keepdims=True)
        near = (np.roll(y, 1, 1) | np.roll(y, -1, 1)) & ~y
        return (x * y - x * near).sum() / x.sum()

    at = np.array([0, 5, 44, 17])
    one = F.fits(a, at, F.played(b), np.array([8]), 16, 3)
    assert one == pytest.approx([plainly(np.roll(a[i:i + 16], 3, 1), b[8:24]) for i in at], abs=1e-6)
    other = F.fits(a, np.array([8]), F.played(b), at, 16, -3)
    assert other == pytest.approx([plainly(np.roll(a[8:24], -3, 1), b[i:i + 16]) for i in at], abs=1e-6)


# --- what is read of a song's parts -------------------------------------------------------------------


def test_classes_of_the_parts(project, tmp_path):
    from hz441.features.part_notes import part_classes
    from hz441.parts.store import PartsStore
    from test_parts import made_up_notes

    store = PartsStore(tmp_path)
    chord, found = made_up_notes(40)
    store.path(1).mkdir(parents=True)
    store.save_notes(1, project.cfg.key, found)
    got = part_classes(store, 1, project.cfg, 40)
    assert set(got) == {"bass", "rest", "voice"}
    assert (got["bass"].argmax(1) == chord % 12).all() and ((got["rest"] > 0).sum(1) == 3).all()
    assert part_classes(store, 1, project.cfg, 39) is None and part_classes(store, 2, project.cfg, 40) is None


# --- walks --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def songs():
    """The rest plays triads and the bass their roots; the voice the root too, but in every other song a semitone above it."""
    m = material()
    root, minor = m.chord % 12, m.chord >= 12
    n = np.arange(len(m.chord))
    found = {part: np.zeros((len(n), 12), np.uint8) for part in ("bass", "rest", "voice")}
    for step in (0, np.where(minor, 3, 4), 7):
        found["rest"][n, (root + step) % 12] = 200
    found["bass"][n, root] = 100
    found["voice"][n, (root + m.song % 2) % 12] = 100
    return dataclasses.replace(m, notes=found)


def beside(m, w, part):
    """The share of a lane's pieces, after the starting song's, whose notes are beside the rest's (made-up songs)."""
    return np.mean([m.song[p.row] % 2 for p in w.plan.lanes[part].pieces if p.at > 0])


def walk(m, options, seconds=90, row=0):
    w = PartsWalk(m, row, options)
    w.more(seconds)
    return w


def test_the_voice_keeps_off_the_neighbours(songs):
    """Of two songs on the same chords, the one whose notes are the rest's."""
    plain = dataclasses.replace(songs, notes={})
    before, now = (np.mean([beside(m, walk(m, dataclasses.replace(PATCH, seed=s)), "voice") for s in range(3)]) for m in (plain, songs))
    assert before > 0.3 and now < before / 2


def test_songs_without_notes_are_judged_by_chords(songs):
    """As if there were none at all: nobody is preferred."""
    def rows(m):
        return [(p.lane, p.row, p.up) for p in walk(m, PATCH).plan.pieces]
    silent = {part: np.zeros_like(v) for part, v in songs.notes.items()}
    assert rows(dataclasses.replace(songs, notes=silent)) == rows(dataclasses.replace(songs, notes={})) != rows(songs)


def test_the_notes_count_in_the_choice_of_key(songs):
    """A semitone costs a little: less than what notes that fit are worth."""
    w = PartsWalk(songs, 0, PATCH)
    level = np.full((8, 25), 1 / 25, np.float32)                 # of any chord as much: all keys agree alike
    at = np.array([BEATS, 3 * BEATS])
    assert w._best_key(at, level)[1].tolist() == [0, 0]
    best, up, agreement = w._best_key(at, level, lambda r: np.array([r == -1, r == 2], float))
    assert up.tolist() == [-1, 2] and best == pytest.approx(agreement + NOTES - 0.015 * np.abs(up))


def test_what_the_rest_plays_is_followed(songs):
    """Moved as its pieces are, beat by beat."""
    w = walk(songs, PATCH)
    lead = np.concatenate([np.roll(songs.notes["rest"][p.row:p.row + p.beats], p.up, 1) for p in w.plan.lanes["rest"].pieces])
    assert any(p.up for p in w.plan.lanes["rest"].pieces) and w.playing.tolist() == F.played(lead).tolist()


def test_compared_with_what_the_rest_plays_meanwhile(songs):
    w = PartsWalk(songs, 0, PATCH)
    root = int(songs.notes["bass"][0].argmax())
    w.playing = np.array([1 << (root + 1) % 12] * 8 + [1 << root] * 4 + [0] * 4)
    assert [float(w._on_the_rest(t, 4)("bass", np.array([0]), 0)[0]) for t in (0, 4, 8, 12)] == [-1, -1, 1, 0]
    assert float(w._on_the_rest(0, 4)("bass", np.array([0]), 1)[0]) == 1
    assert not w._on_the_rest(0, 4)("drums", np.array([0, 9]), 0).any()          # (a part without notes)


def test_a_handover_goes_by_the_chords(songs):
    a, b = (walk(m, HAND) for m in (songs, dataclasses.replace(songs, notes={})))
    assert [(p.lane, p.row, p.up) for p in a.plan.pieces] == [(p.lane, p.row, p.up) for p in b.plan.pieces]


def test_another_voice_keeps_off_the_neighbours_too(songs):
    w = walk(songs, dataclasses.replace(PATCH, variety=1))
    taken = [w.another(p) for p in w.plan.lanes["voice"].pieces[1:]]
    assert np.mean([songs.song[p.row] % 2 for p in taken if p is not None]) < 0.25


def test_another_rest_fits_the_bass_and_the_voice(songs):
    """All songs on one chord, so that only the notes tell: every fourth rest plays those of the bass and the voice there."""
    n = len(songs.chord)
    chances = np.tile(songs.chances[:1], (n, 1))
    rest = np.zeros((n, 12), np.uint8)
    rest[np.arange(n), np.where(songs.song % 4 == 3, C, CIS)] = 200
    other = np.zeros((n, 12), np.uint8)
    other[:, C] = 100
    m = dataclasses.replace(songs, chances=chances, notes={"bass": other, "rest": rest, "voice": other})
    w = walk(m, dataclasses.replace(PATCH, variety=1, mix_keys=0))
    for old in w.plan.lanes["rest"].pieces[1:4]:
        new = w.another(old)
        w.plan.change(old, new)
        assert m.song[new.row] % 4 == 3
        a = new.on
        assert (w.playing[a:a + new.beats] == 1 << C).all()


def test_the_others_are_moved_too(songs):
    """A rest for a bass moved up by two semitones in its first quarter, and a voice as it was in all of it: each counts by its
    beats, and only what lies within the piece."""
    n = len(songs.chord)
    plays = {part: np.zeros((n, 12), np.uint8) for part in ("bass", "rest", "voice")}
    for part, i in (("bass", C), ("rest", C), ("voice", G)):
        plays[part][:, i] = 100
    w = PartsWalk(dataclasses.replace(songs, notes=plays), 0, STEADY)          # (the pieces are put where no beats are known yet)
    bass, voice, drums = (w._make(part, 0, beats, at, up, 0.0) for part, beats, at, up in
                          (("bass", 16, 24, 2), ("voice", 32, 32, 0), ("drums", 32, 32, 0)))
    fit_of = w._under_the_others([bass, voice, drums], 32, 32)
    for up, want in ((2, 8), (1, -8), (3, -8), (7, 32), (6, -32), (0, 0)):         # C moved to D, beside it, to G …
        assert fit_of("rest", np.array([0, BEATS]), up) == pytest.approx([want / 40] * 2)
    assert w._under_the_others([drums], 32, 32) is None and w._under_the_others([bass], 40, 8) is None
