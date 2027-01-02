"""What is read of a separated part for the pictures of the band (M51): where its notes start, and its notes at every quarter of a
beat; on made-up sounds whose notes are known."""

import numpy as np
import pytest

from hz441.config import FeatureConfig
from hz441.features.beats import LEAD
from hz441.features.fine_notes import FAINT, STEPS, FineNotes, fine_notes, heard, packed, steps, unpacked
from hz441.features.hits import PLACES, note_starts
from hz441.features.part_notes import (FINE, GROUPS, HITS, KEPT, LEADER, NOBODY, STARTS, leaders, part_fine_notes, part_leader, part_notes,
                                       part_starts, pitched, read_part, read_song, unread)
from hz441.features.pitch import MIDI_LOW, pitch_groups
from hz441.features.store import FeatureStore
from hz441.parts import PARTS, SAMPLE_RATE
from hz441.parts.store import PartsStore
from hz441.parts.voices import BACKING, LEAD_VOICE, SINGERS

from kept import save_parts

CFG = FeatureConfig()
RATE, BEAT = CFG.sample_rate, 0.6
E1, C4 = 28, 60


def tone(midi, seconds, fade=6.0, partials=(1.0, 0.5, 0.25, 0.12), rate=RATE):
    """A string plucked: it starts at once, dies away and is damped, without a click."""
    t = np.arange(round(seconds * rate)) / rate
    f = 440 * 2 ** ((midi - 69) / 12)
    return sum(a * np.sin(2 * np.pi * f * (k + 1) * t) for k, a in enumerate(partials)) \
        * np.exp(-fade * t) * np.minimum(t / 0.003, 1) * np.minimum((seconds - t) / 0.05, 1)


def played(beats, notes):
    """The sound of (start in beats, MIDI, length in beats, …) and the times and durations of its beats, which start just before what is
    played on them, as those of a song do."""
    x = np.random.default_rng(0).normal(0, 1e-5, round((beats + 0.5) * BEAT * RATE))
    for at, midi, long in notes:
        i, sound = round((at * BEAT + LEAD) * RATE), tone(midi, long * BEAT)
        x[i:i + len(sound)] += sound[:len(x) - i]
    return x, np.arange(beats) * BEAT, np.full(beats, BEAT)


# --- where the notes start -----------------------------------------------------------

def test_starts_fall_on_their_places():
    """On the beat, a third of a beat after it and just before the next: these places, and hardly any other."""
    x, times, durations = played(20, [(b + p / PLACES, C4 + (5 * b + p) % 12, 0.2) for b in range(2, 20) for p in (0, 4, 11)])
    starts = note_starts(x, RATE, times, durations)
    assert starts.shape == (20, PLACES) and not starts[:1].any()
    of = starts[3:19]
    assert of[:, [0, 4, 11]].min() > 3 * of[:, [1, 2, 3, 5, 6, 7, 8, 9, 10]].max()


def test_a_place_is_centred_on_its_moment():
    """Played a little early or late, a note is still on the beat: by half a place either way."""
    late = np.linspace(-0.9, 0.9, 37)
    x, times, durations = played(39, [(b + 1 + d / PLACES, C4, 0.5) for b, d in enumerate(late)])
    on = late[note_starts(x, RATE, times, durations)[1:38, 0] > 1]
    assert abs(on.mean()) < 0.1 and 0.35 < on.max() < 0.6 and -0.6 < on.min() < -0.35


def test_a_start_lights_one_place():
    """Where it falls between two places, one of them has it and the other nothing: only its peak counts."""
    x, times, durations = played(16, [(b + 0.5 / PLACES, C4, 0.5) for b in range(1, 16)])
    pair = np.sort(note_starts(x, RATE, times, durations)[2:, :2], axis=1)
    assert (pair[:, 1] > 1).all() and (pair[:, 0] == 0).all()


def test_a_drone_has_no_starts():
    x, times, durations = played(16, [(1, C4, 1)])
    t = np.arange(len(x)) / RATE
    drone = note_starts(np.sin(2 * np.pi * 110 * t) * np.minimum(t / 2, 1) + x * 0, RATE, times, durations)
    assert drone[5:-1].max() < 0.1 * note_starts(x, RATE, times, durations).max()
    assert not note_starts(np.zeros(9000), RATE, times, durations).any()


# --- the notes at every quarter of a beat --------------------------------------------

def read(x, times, durations, part):
    frames = pitch_groups(x, RATE, CFG.hop_length, tuning=0.0)
    return fine_notes(frames, RATE / CFG.hop_length, times, durations, part)


def test_steps():
    assert np.allclose(steps(np.array([1.0, 2.0]), np.array([1.0, 0.4])), [1, 1.25, 1.5, 1.75, 2, 2.1, 2.2, 2.3])


@pytest.mark.parametrize("part, scale", [("saxophone", (60, 62, 64, 67)), ("bass", (33, 36, 40, 43))])
def test_line_of_a_fast_solo(part, scale):
    """Two notes a beat: a line by beats could show only half of them."""
    tune = [scale[(3 * k) % 4] for k in range(32)]
    x, times, durations = played(16, [(k / 2, midi, 0.5) for k, midi in enumerate(tune)])
    found = read(x, times, durations, part)
    assert found.line.shape == (16 * STEPS,) and found.notes.shape == (16 * STEPS, 84)
    second = found.line.reshape(-1, 2)[:, 1]                # (the first of its two steps may still hold the note before)
    assert (second[1:-1] == tune[1:-1]).mean() > 0.9


def test_notes_of_a_chord():
    """All its notes, beside the part's level; and what is faint is left out."""
    x, times, durations = played(12, [(b, midi, 1) for b in range(12) for midi in (60, 64, 67)])
    found = read(x, times, durations, "piano")
    middle = found.notes[STEPS:-STEPS]
    assert set(np.argsort(middle.mean(axis=0))[-3:] + MIDI_LOW) == {60, 64, 67}
    assert middle[1::STEPS, [36, 40, 43]].min() > 0.1 and found.notes[found.notes > 0].min() >= FAINT


def test_silence_has_no_notes():
    _, times, durations = played(8, [])
    found = fine_notes({"notes": np.zeros((84, 200)), "pitch": np.full((84, 200), -80.0)}, 43.0, times, durations, "bass")
    assert not found.notes.any() and np.isnan(found.line).all()


def test_beats_shorter_than_the_frames():
    """A step without a frame of its own has the next one's notes, and the last ones the last frame's."""
    frames = {"notes": np.tile(np.eye(84)[36], (3, 1)).T, "pitch": np.zeros((84, 3))}
    found = fine_notes(frames, 10.0, np.array([0.0, 0.1, 0.2]), np.full(3, 0.1), "voice")
    assert np.allclose(found.notes, np.eye(84)[36]) and (found.line == C4).all()


def test_a_bass_note_that_is_not_heard():
    """Below the lowest string: an octave up if only the octave sounds, but not a deep bass that does sound itself."""
    energy = np.full((4, 84), -40.0)
    line = np.array([E1 - 2, E1 - 2, E1 + 5, np.nan])
    energy[0, E1 - 2 + 12 - MIDI_LOW] = 0
    energy[1, [E1 - 2 - MIDI_LOW, E1 - 2 + 12 - MIDI_LOW]] = 0
    energy[2, E1 + 5 + 12 - MIDI_LOW] = 0
    assert np.array_equal(heard(line, energy), [E1 + 10, E1 - 2, E1 + 5, np.nan], equal_nan=True) and line[0] == E1 - 2


def test_in_bytes_and_back():
    rng = np.random.default_rng(2)
    notes = np.where(rng.random((12, 84)) < 0.1, rng.uniform(FAINT, 3.9, (12, 84)), 0).astype(np.float32)
    line = np.where(rng.random(12) < 0.3, np.nan, rng.integers(24, 100, 12)).astype(float)
    kept = packed(FineNotes(notes, line))
    assert [v.dtype for v in kept] == [np.uint8, np.uint8] and [v.shape for v in kept] == [(3, STEPS, 84), (3, STEPS)]
    back = unpacked(*kept)
    assert np.array_equal(back.line, line, equal_nan=True) and np.array_equal(back.notes > 0, notes > 0)
    assert np.allclose(np.sqrt(back.notes), np.sqrt(notes), atol=0.005) and back.notes.dtype == np.float32
    assert np.allclose(unpacked(*packed(FineNotes(notes + 50, line))).notes, 4)             # far too loud a one stays in its byte


# --- kept beside the other notes -----------------------------------------------------

@pytest.fixture
def separated(project, tmp_path):
    """(the song, its features, the parts): a song in its four parts, with a piano."""
    import shutil

    from hz441.audio import load_audio

    tid = project.analysed_ids()[0]
    features, parts = FeatureStore(tmp_path, project.cfg), PartsStore(tmp_path)
    features.path(tid).parent.mkdir(parents=True)
    shutil.copy(project.store.path(tid), features.path(tid))
    x = load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True)
    save_parts(parts, tid, np.stack([share * x for share in (0.4, 0.3, 0.2, 0.1, 0.1, 0.1)]), x, instruments=["piano", "left"])
    return tid, features, parts


def test_what_is_read_of_a_part():
    x, times, durations = played(12, [(b, C4, 0.5) for b in range(12)])
    found = read_part("voice", x, CFG, times, durations, 0.0)
    assert set(found) == set(KEPT) and all(len(v) == 12 for v in found.values())
    assert found[STARTS].dtype == np.uint8 and (found[STARTS][1:].argmax(axis=1) == 0).all()
    assert (found["line"][1:-1, 1] == C4).all()
    some = read_part("voice", x, CFG, times, durations, 0.0, [STARTS])
    assert list(some) == [STARTS] and np.array_equal(some[STARTS], found[STARTS])


@pytest.mark.slow("reads notes in processes")
def test_songs_read_before_are_read_again(separated, tmp_path):
    """A song with the notes of its beats alone, as until M50: those stay as they are, and the rest is added."""
    tid, features, parts = separated
    beats, key = features.load(tid).n_segments, CFG.key
    assert read_song(tid, "", str(tmp_path), CFG).ok and unread(parts, features, [tid]) == []
    whole = parts.notes(tid, key)
    before = {name: v + 1 for name, v in whole.items() if name == HITS or name.split("_")[1] in GROUPS}
    parts.save_notes(tid, key, before)
    assert unread(parts, features, [tid]) == [tid] and part_notes(parts, tid, CFG, beats) is not None
    assert unread(parts, features, [tid], GROUPS) == []                     # nothing is missing for who needs those alone
    assert part_starts(parts, tid, CFG, beats, ["piano"]) is None and part_fine_notes(parts, tid, CFG, beats, ["piano"]) is None
    assert read_song(tid, "", str(tmp_path), CFG).ok and unread(parts, features, [tid]) == []
    now = parts.notes(tid, key)
    assert set(now) == set(whole) and all(np.allclose(now[name], v, rtol=2e-3) for name, v in before.items())
    added = [name for name in whole if name.split("_")[1] in (STARTS, *FINE)]
    assert all(np.array_equal(now[name], whole[name]) and now[name].dtype == np.uint8 for name in added)


@pytest.mark.slow("reads notes in processes")
def test_what_was_read_in_another_way_is_read_again(separated, tmp_path):
    """The starts and the hits of another reading: they give way to the new ones, and the notes stay as they are."""
    tid, features, parts = separated
    assert read_song(tid, "", str(tmp_path), CFG).ok
    whole = parts.notes(tid, CFG.key)
    ours = {name for name in whole if name == HITS or name.endswith(STARTS)}
    old = {f"{name[:-1]}1" if name in ours else name: v if v.dtype == np.uint8 else v + 1 for name, v in whole.items()}
    parts.save_notes(tid, CFG.key, old)
    assert unread(parts, features, [tid]) == [tid]
    assert read_song(tid, "", str(tmp_path), CFG).ok and unread(parts, features, [tid]) == []
    now = parts.notes(tid, CFG.key)
    assert set(now) == set(whole) and all(np.array_equal(now[name], whole[name]) for name in ours)
    assert all(np.allclose(now[name], old[name], rtol=2e-3) for name in set(whole) - ours)


def test_who_leads_is_kept(separated, tmp_path):
    """As `who_leads` finds it, where it plays; worked out again only when the notes it is found from are read again."""
    from hz441.analysis.lead import who_leads

    tid, features, parts = separated
    song = features.load(tid)
    beats, key = song.n_segments, CFG.key
    assert read_song(tid, "", str(tmp_path), CFG).ok
    kept, lead = part_leader(parts, tid, CFG, beats), who_leads(parts, tid, CFG, song.times, song.durations)
    assert leaders(parts, tid) == lead.names == ("voice", "piano", "bass", "drums") and kept.dtype == np.uint8
    assert np.array_equal(kept != NOBODY, lead.sounding) and np.array_equal(kept[lead.sounding], lead.who[lead.sounding])
    assert lead.sounding.any() and part_leader(parts, tid, CFG, beats - 1) is None

    whole = parts.notes(tid, key)
    def again(without, leader):
        parts.save_notes(tid, key, {n: v for n, v in whole.items() if n not in without} | leader)
        needed = unread(parts, features, [tid]), unread(parts, features, [tid], GROUPS)
        assert read_song(tid, "", str(tmp_path), CFG).ok and unread(parts, features, [tid]) == []
        return needed, part_leader(parts, tid, CFG, beats)
    marked = {LEADER: np.full(beats, 7, np.uint8)}
    needed, found = again([LEADER], {})                                     # a song read before M52
    assert needed == ([tid], []) and np.array_equal(found, kept)
    assert (again(["bass_" + STARTS], marked)[1] == 7).all()
    assert np.array_equal(again(["voice_pitch"], marked)[1], kept)


def test_who_leads_is_not_asked_of_four_parts(separated, tmp_path, project):
    tid, features, parts = separated
    x = np.zeros((2, SAMPLE_RATE * 40), np.float32)
    save_parts(parts, tid, np.stack([x] * 4), x)
    assert read_song(tid, "", str(tmp_path), CFG).ok and LEADER not in parts.notes(tid, CFG.key)
    assert unread(parts, features, [tid]) == [] and part_leader(parts, tid, CFG, features.load(tid).n_segments) is None


def test_who_hardly_play_do_not_lead(separated, tmp_path):
    tid, features, parts = separated
    x = np.zeros((2, SAMPLE_RATE * 40), np.float32)
    save_parts(parts, tid, np.stack([x] * 6), x, instruments=["piano", "left"])
    assert read_song(tid, "", str(tmp_path), CFG).ok
    assert (part_leader(parts, tid, CFG, features.load(tid).n_segments) == NOBODY).all()


def test_asked_for_by_name(separated, tmp_path):
    tid, features, parts = separated
    beats = features.load(tid).n_segments
    assert read_song(tid, "", str(tmp_path), CFG).ok
    starts = part_starts(parts, tid, CFG, beats, ["piano", "bass"])
    assert list(starts) == ["piano", "bass"] and starts["bass"].shape == (beats, PLACES) and 0.5 < starts["bass"].max() < 25.5
    fine = part_fine_notes(parts, tid, CFG, beats, ["rest", "piano"])
    assert list(fine) == ["rest", "piano"] and fine["piano"].notes.shape == (beats * STEPS, 84)
    # Beside each part's own level: the same sound, half as loud, has the same notes.
    assert np.allclose(fine["piano"].notes, fine["rest"].notes, atol=0.1) and fine["piano"].notes.any()
    for read_of in (part_starts, part_fine_notes):
        assert read_of(parts, tid, CFG, beats - 1, ["bass"]) is None and read_of(parts, tid, CFG, beats, ["left"]) is None


# --- the two voices ------------------------------------------------------------------------------


@pytest.fixture
def sung(separated, tmp_path):
    """(the song, its features, its parts) as `separated`; one sings C4 in it and others, softer, G4, and nobody plays. It has been read."""
    tid, features, parts = separated
    sounds = np.zeros((7, 2, SAMPLE_RATE * 40), np.float32)
    lead, others = (tone(midi, 40, fade=0, rate=SAMPLE_RATE) for midi in (C4, C4 + 7))
    sounds[PARTS.index("voice")], sounds[-1] = lead + others / 2, others / 2
    save_parts(parts, tid, sounds, sounds[:4].sum(axis=0), instruments=["piano", "left"], backing=True)
    assert read_song(tid, "", str(tmp_path), CFG).ok and unread(parts, features, [tid]) == []
    return tid, features, parts


def test_each_voice_has_its_own_notes(sung):
    """Besides those of the whole voice, which stays one of the song's parts, and they are none."""
    tid, features, parts = sung
    found = part_fine_notes(parts, tid, CFG, features.load(tid).n_segments, ("voice", *SINGERS))
    assert parts.voices(tid) == SINGERS and not {*SINGERS} & {*pitched(parts, tid), *leaders(parts, tid)}
    middle = slice(STEPS * 4, STEPS * 40)
    low, high = ({name: fine.notes[middle, midi - MIDI_LOW].mean() for name, fine in found.items()} for midi in (C4, C4 + 7))
    assert (found[LEAD_VOICE].line[middle] == C4).all() and (found[BACKING].line[middle] == C4 + 7).all()
    assert min(low[LEAD_VOICE], low["voice"]) > 0.3 > 0.05 > low[BACKING] and min(high[BACKING], high["voice"]) > 0.05 > 0.01 > high[LEAD_VOICE]


def test_they_are_added_to_a_song_read_before(sung, tmp_path):
    """One whose voices were told apart later: what it has stays, who leads too, and no picture takes it for unread."""
    tid, features, parts = sung
    whole = parts.notes(tid, CFG.key)
    before = {name: v if v.dtype == np.uint8 else v + 1 for name, v in whole.items() if name.split("_")[0] not in SINGERS}
    before[LEADER] = np.full_like(whole[LEADER], 7)
    parts.save_notes(tid, CFG.key, before)
    assert unread(parts, features, [tid]) == [tid] and not any(unread(parts, features, [tid], kinds) for kinds in (GROUPS, FINE, (STARTS,)))
    assert read_song(tid, "", str(tmp_path), CFG).ok and unread(parts, features, [tid]) == []
    now = parts.notes(tid, CFG.key)
    assert set(now) == set(whole) and all(np.allclose(now[name], v, rtol=2e-3) for name, v in before.items())
    assert all(np.array_equal(now[name], whole[name]) for name in set(whole) - set(before))
