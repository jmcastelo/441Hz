"""A song as what one wishes of a walk (`hz441.like_song`, M57), over songs whose chords, levels and beats are known."""

import dataclasses

import numpy as np
import pytest

from hz441.analysis.harmony import NONE
from hz441.analysis.parts import FLOOR
from hz441.like_song import BLOCK, TAKES, Passage, as_wishes, fades, how_well, outline, written_right
from hz441.parts import PARTS
from hz441.sections import unfolded
from hz441.wishes import Like, Mark, Row
from hz441.written_chords import by_the_beat
from test_song_rounds import playing

A, B = "C F C F", "Am G Am G"           # four bars each: a block
ALL = tuple(name for name in TAKES if name != "who")


def song(form="ABA", texts=(A, B), times=1, up=0, others=(), first=0, **changes):
    """A song (the first of the material) with a section for each letter, each its chords so many times; and `others`, (text, times, up)."""
    named = dict(zip("ABCDEFGH", texts))
    m = playing((" ".join(named[letter] for letter in form for _ in range(times)), 1, up), *others, first=first)
    m.begins = {lane: np.full(len(m.times), 1.0, np.float32) for lane in PARTS}
    for name, value in changes.items():
        getattr(m, name)[:len(value)] = value
    beats = [16 * times] * len(form)
    return m, outline(m, 0, [(letter, sum(beats[:k]), beats[k]) for k, letter in enumerate(form)])


def marks(wishes, what, lane="") -> list:
    row = wishes.row(what, lane)
    return [] if row is None else [(mark.at, mark.value) for mark in row.marks]


def says(wishes, what, lane="", every=8.0) -> list:
    """What holds in the middle of each block of 8 s, returns written out."""
    out, found = unfolded(wishes).wishes, []
    row = out.row(what, lane)
    for t in np.arange(every / 2, wishes.length, every):
        k = row.before(float(t)) if row else -1
        found.append(None if k < 0 else row.marks[k].value)
    return found


# --- its sections, from bar to bar ----------------------------------------------------------------------------


def test_the_outline_of_a_song():
    m, o = song("ABA")
    assert o.passages == (Passage("A", 0, 16), Passage("B", 16, 16), Passage("A", 32, 16))
    assert (o.row, o.end, o.seconds, o.track_id, o.key) == (0, 48, 24.0, 100, 0)
    assert o.at(0) == 0 and o.at(16) == 8 and o.at(48) == 24 and o.blocks == [[(0, 16)], [(16, 16)], [(32, 16)]]


def test_it_begins_and_ends_with_whole_bars():
    """Sections that begin inside a bar begin with the next one, and what there is before the first bar is not of the walk."""
    m, _ = song("ABA", first=2)
    o = outline(m, 0, [("A", 0, 17), ("B", 17, 15), ("A", 32, 16)])
    assert o.passages == (Passage("A", 2, 16), Passage("B", 18, 16), Passage("A", 34, 12))         # (its last two beats are no bar)
    assert o.at(2) == 0 and o.at(18) == 8 and o.seconds == 22


def test_what_has_no_two_bars_is_no_section():
    m, _ = song("AB")
    o = outline(m, 0, [("A", 0, 12), ("B", 13, 6), ("C", 19, 13)])
    assert o.passages == (Passage("A", 0, 20), Passage("C", 20, 12))
    assert outline(m, 0, [("A", 1, 6)]) is None and outline(m, 0, []) is None


def test_silence_and_other_bars_do_not_count():
    m, _ = song("AB")
    m.audible[:8] = False
    m.group[28:] = 3
    o = outline(m, 0, [("A", 0, 16), ("B", 16, 16)])
    assert o.passages == (Passage("A", 8, 8), Passage("B", 16, 12))


def test_a_song_inside_the_space():
    """Its beats are counted from its own start."""
    m = playing((A, 2, 0), (B, 2, 3))
    o = outline(m, 1, [("A", 0, 16), ("B", 16, 16)])
    assert o.passages[1] == Passage("B", 48, 16) and o.at(48) == 8 and o.track_id == 101 and o.key == 3


@pytest.mark.parametrize("beats, blocks", [(16, [16]), (24, [16, 8]), (20, [20]), (12, [12]), (36, [16, 20]), (40, [16, 24])])
def test_no_block_is_a_stump(beats, blocks):
    m = playing(("C", 20, 0))
    o = outline(m, 0, [("A", 0, beats)])
    assert [n for _, n in o.blocks[0]] == blocks


# --- as marks ---------------------------------------------------------------------------------------------------


def test_what_a_song_does():
    _, o = song("ABA", up=2)
    w = as_wishes(o, ALL)
    assert w.length == 24 and w.like == Like(100, 0.0, ()) and w.back == "variation" and w.follow == 1
    assert marks(w, "section") == [(0, "A"), (8, "B"), (16, "A")]
    assert marks(w, "key") == [(0, 2)]
    assert marks(w, "chords") == [(0, "C F"), (8, "Am G")]              # (as if in C; the return has them from the first time)
    assert marks(w, "tempo") == [(0, 120)]
    assert not marks(w, "loudness") and all(not marks(w, "who", lane) for lane in PARTS)       # (nothing out of the usual)


@pytest.mark.parametrize("name, rows", [("section", {"section"}), ("chords", {"chords"}), ("key", {"key"}), ("tempo", {"tempo"}),
                                        ("loudness", {"loudness"}), ("rests", {"who"}), ("busy", {"busy"}), ("ending", set())])
def test_only_what_is_taken_over(name, rows):
    m, o = song("ABA")
    for lane in PARTS:
        m.level[lane][:16] = -20
    m.level["voice"][16:32] = FLOOR
    assert {row.what for row in as_wishes(o, (name,)).rows} == rows
    assert name not in {row.what for row in as_wishes(o, [one for one in ALL if one != name]).rows}


def test_where_it_starts_in_its_song():
    m, _ = song("ABA", first=2)
    assert as_wishes(outline(m, 0, [("A", 0, 48)])).like.start == 1.0


# --- a return says by itself what its first time did --------------------------------------------------------------


def loud(o, *blocks):
    """The same song, every lane so many dB louder in each block."""
    for lane in PARTS:
        o.m.level[lane][o.row:o.end] = -10 + np.repeat(blocks, BLOCK)
    return o


def test_loudness_is_not_written_again():
    """A soft verse, a loud chorus; and so again."""
    _, o = song("ABAB")
    w = as_wishes(loud(o, -12, 0, -12, 0), ALL)
    assert [at for at, _ in marks(w, "loudness")] == [0, 8]
    soft, high = (value for _, value in marks(w, "loudness"))
    assert says(w, "loudness") == [soft, high, soft, high] and high - soft == 12


def test_a_return_that_is_louder():
    _, o = song("ABAB")
    w = as_wishes(loud(o, -12, 0, -6, 0), ALL)
    said = [mark.at for mark in w.row("loudness").marks]
    assert said == [0, 8, 16] and np.diff(says(w, "loudness")) == pytest.approx([12, -6, 6], abs=1)


def test_a_mark_only_for_what_can_be_heard():
    """Within 1 dB nothing is said."""
    _, o = song("ABAB")
    assert marks(as_wishes(loud(o, 0, 1, 0, 1), ALL), "loudness") == [] and marks(as_wishes(loud(o, 0, 0, 0, -4), ALL), "loudness")


def test_no_louder_than_a_mark_can_ask_for():
    """The limit of the row: its last section is 8 dB louder than the song."""
    _, o = song("AAAAAAAB")
    assert marks(as_wishes(loud(o, *[0] * 7, 15), ("loudness",)), "loudness") == [(0, -7), (56, 6)]


def test_who_rests():
    """The voice in the first section and where that comes back; the drums in the second return only."""
    m, o = song("ABAB")
    m.level["voice"][:16] = m.level["voice"][32:48] = m.level["drums"][48:64] = FLOOR
    w = as_wishes(o, ALL)
    assert marks(w, "who", "voice") == [(0, ""), (8, None)] and says(w, "who", "voice") == ["", None, "", None]
    assert marks(w, "who", "drums") == [(24, "")] and not marks(w, "who", "bass")


def test_a_longer_return_begins_the_first_time_anew():
    """The section does twice what it did once: nothing is to be written."""
    m = playing((" ".join([A, B, A, A]), 1, 0))
    for lane, silent in (("voice", (0, 2, 3)), ("drums", (1,))):
        m.level[lane][np.isin(np.arange(64) // 16, silent)] = FLOOR
    w = as_wishes(outline(m, 0, [("A", 0, 16), ("B", 16, 16), ("A", 32, 32)]), ALL)
    assert marks(w, "who", "voice") == [(0, ""), (8, None)] and says(w, "who", "voice") == ["", None, "", ""]
    assert marks(w, "who", "drums") == [(8, "")] and says(w, "who", "drums") == [None, "", None, None] and marks(w, "chords") == [(0, "C F"), (8, "Am G")]


def test_what_a_longer_return_does_in_its_second_half():
    m = playing((" ".join([A, B, A, A]), 1, 0))
    m.level["voice"][:16] = m.level["voice"][48:] = FLOOR
    w = as_wishes(outline(m, 0, [("A", 0, 16), ("B", 16, 16), ("A", 32, 32)]), ALL)
    assert says(w, "who", "voice") == ["", None, None, ""]


def test_without_sections_everything_is_written():
    _, o = song("ABAB")
    w = as_wishes(loud(o, -12, 0, -12, 0), [name for name in ALL if name != "section"])
    assert [at for at, _ in marks(w, "loudness")] == [0, 8, 16, 24] and [at for at, _ in marks(w, "chords")] == [0, 8, 16, 24]
    assert w.row("section") is None


def test_what_fades_out_is_not_said_twice():
    """The walk fades by itself: no marks for its last bars."""
    _, o = song("ABAB")
    loud(o, 0, 0, 0, -20)
    assert fades(o) == 4
    assert marks(as_wishes(o, ALL), "loudness") == [] and marks(as_wishes(o, ("section", "loudness")), "loudness")


# --- its tempo and how busy it is -----------------------------------------------------------------------------------


def paced(form, *beats):
    """A song whose blocks have beats of so many seconds."""
    m, _ = song(form, (A, B, A, B))
    n = BLOCK * len(form)
    m.durations[:n] = np.repeat(beats, BLOCK)
    m.times[:n] = np.concatenate([[0], np.cumsum(m.durations[:n - 1])])
    m.ends[:n] = m.times[:n] + m.durations[:n]
    return outline(m, 0, [(letter, BLOCK * k, BLOCK) for k, letter in enumerate(form)])


def test_one_tempo_is_that_of_the_whole_song():
    """Not of its first bars, which are 3 % slower."""
    assert marks(as_wishes(paced("ABCD", 0.515, 0.5, 0.5, 0.5), ALL), "tempo") == [(0, 119)]


def test_a_tempo_that_changes():
    w = as_wishes(paced("ABAB", 0.5, 0.4, 0.5, 0.4), ALL)
    assert [value for _, value in marks(w, "tempo")] == [120, 150] and says(w, "tempo", every=paced("ABAB", 0.5, 0.4, 0.5, 0.4).seconds / 4) == [120, 150] * 2


def test_how_busy():
    m, _ = song("ABAB", others=[("C", 64, 0)])
    m.begins["bass"][64:] = np.repeat(np.arange(16), 16) / 4               # another song, from none to four notes a beat
    m.begins["bass"][:64] = np.repeat([0.5, 3, 0.5, 3], 16)
    w = as_wishes(outline(m, 0, [(letter, 16 * k, 16) for k, letter in enumerate("ABAB")]), ALL)
    calm, busy = (value for _, value in marks(w, "busy", "bass"))
    assert calm < 0.3 and busy > 0.6 and says(w, "busy", "bass") == [calm, busy, calm, busy] and marks(w, "busy", "drums") == [(0, 0.0)]


def test_how_busy_says_nothing_of_who_rests():
    m, o = song("ABAB")
    m.level["bass"][:16] = m.level["bass"][32:48] = FLOOR
    assert says(as_wishes(o, ALL), "busy", "bass") == [None, 0.0, None, 0.0]


# --- which instruments ------------------------------------------------------------------------------------------------


def with_a_solo():
    """A piano over the others, but for the second section, where a saxophone leads."""
    m, o = song("ABAB")
    n = len(m.times)
    here = np.arange(n) // 16 == 1
    m.level["piano"] = np.where(here, FLOOR, -12.0).astype(np.float32)
    m.level["saxophone"] = np.where(here, -8.0, FLOOR).astype(np.float32)
    m.leads["saxophone"] = here
    m.level["voice"][here] = FLOOR
    return m, o


def test_who_leads_and_who_is_heard():
    _, o = with_a_solo()
    w = as_wishes(o, TAKES)
    assert says(w, "who", "voice") == ["voice", "saxophone", "voice", "voice"]
    assert says(w, "who", "rest") == ["piano", None, "piano", "piano"] or says(w, "who", "rest")[0] == "piano"
    assert says(as_wishes(o, ALL), "who", "voice") == [None, "", None, None]      # (else only that nobody sings)


def test_an_instrument_beneath_the_others_is_not_named():
    m, o = with_a_solo()
    m.level["piano"][:16] = -17                                  # 7 dB softer than the whole harmony
    assert says(as_wishes(o, TAKES), "who", "rest")[0] is None


# --- what it plays itself ------------------------------------------------------------------------------------------------


def test_nothing_is_asked_of_what_it_plays_itself():
    m, o = song("ABAB")
    for lane in PARTS:
        m.level[lane][:16] = FLOOR if lane != "rest" else -10
    w = as_wishes(o, ALL, ("voice", "bass"))
    assert w.like.keep == ("bass", "voice") and {row.lane for row in w.rows} == {"", "drums", "rest"}
    assert w.row("tempo") is None and w.row("key") and w.row("chords")            # (its beats are there; the others play in its key)


def test_its_own_harmony_needs_no_chords():
    _, o = song("ABAB")
    w = as_wishes(o, ALL, ("rest",))
    assert not {"chords", "key", "tempo"} & {row.what for row in w.rows} and w.row("section")


def test_the_others_play_in_its_key():
    """Even if that was not asked for, as it cannot be moved."""
    _, o = song("ABAB", up=3)
    assert marks(as_wishes(o, ("chords",), ("voice",)), "key") == [(0, 3)] and marks(as_wishes(o, ("chords",)), "key") == []
    assert marks(as_wishes(o, ("section",), ("voice",)), "key") == []


# --- its chords ------------------------------------------------------------------------------------------------------------


def test_a_return_with_other_chords():
    """That are right in more than a tenth of its beats beyond those of the first time."""
    m = playing((" ".join([A, B, "Dm Em Dm Em"]), 1, 0))
    o = outline(m, 0, [("A", 0, 16), ("B", 16, 16), ("A", 32, 16)])
    assert marks(as_wishes(o, ALL), "chords") == [(0, "C F"), (8, "Am G"), (16, "Dm Em")] and written_right(o) == 1


def test_a_return_with_nearly_the_same():
    """One bar of sixteen is another: the first time's will do."""
    m = playing((" ".join([A] * 4 + [B] + [A] * 3 + ["C F C G"]), 1, 0))
    o = outline(m, 0, [("A", 0, 64), ("B", 64, 16), ("A", 80, 64)])
    assert [at for at, _ in marks(as_wishes(o, ALL), "chords")] == [0, 32] and written_right(o) == pytest.approx(35 / 36)


def test_a_section_too_long_for_one_mark():
    """64 bars a mark."""
    m = playing((A, 20, 0))
    m.chord[256:] = np.resize(by_the_beat(B), 64)
    o = outline(m, 0, [("A", 0, 320)])
    assert marks(as_wishes(o, ALL), "chords") == [(0, "C F"), (128, "Am G")] and written_right(o) == 1


def test_a_song_without_chords():
    m, o = song("AB")
    m.chord[:] = NONE
    assert as_wishes(o, ALL).row("chords") is None and written_right(o) == 0


# --- how it ends ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bars, said", [(0, 0), (1, 0), (2, 2), (3, 2), (4, 4), (7, 8), (12, 8), (13, 16)])
def test_for_how_long_it_fades(bars, said):
    """The bars at its end that are 9 dB softer than the song, or more; as near to them as a walk can."""
    m = playing(("C", 40, 0))
    for lane in PARTS:
        m.level[lane][160 - 4 * bars:] = -40
    assert fades(outline(m, 0, [("A", 0, 160)])) == said


# --- how well it can be followed ------------------------------------------------------------------------------------------------------


def follow(*others, keys=0, text=A, pool=None):
    m = playing((text, 4, 0), *others)
    o = outline(m, 0, [("A", 0, 64)])
    return how_well(m, np.ones(len(others) + 1, bool) if pool is None else np.array(pool), {0: o}, keys)[0]


HAS, NOT = 0.76, 0.01                                             # how sure the made-up songs are of their chords


def test_songs_that_have_its_chords():
    """The five that do it best."""
    assert follow(*[(A, 4, 0)] * 5) == pytest.approx(HAS)
    assert follow(*[(A, 4, 0)] * 5, *[("Bm", 16, 0)] * 9) == pytest.approx(HAS)
    assert follow(*[(A, 4, 0)] * 4) == pytest.approx(0.8 * HAS)         # (and the song itself is none of them)


def test_half_of_its_chords():
    assert follow(*[("C", 16, 0)] * 5) == pytest.approx((HAS + NOT) / 2)


def test_moved_by_a_few_semitones():
    others = [(A, 4, 2)] * 5
    assert follow(*others) < 0.1 and follow(*others, keys=1) < 0.1 and follow(*others, keys=2) == pytest.approx(HAS - 0.03)


def test_only_songs_that_may_play():
    assert follow(*[(A, 4, 0)] * 5, pool=[True, *[False] * 5]) != follow(*[(A, 4, 0)] * 5) and np.isnan(follow(*[(A, 4, 0)] * 5, pool=[False] * 6))


def test_not_its_other_versions():
    m = playing(*[(A, 4, 0)] * 6)
    m.name[:] = [0, 0, 0, 0, 0, 1]
    assert how_well(m, np.ones(6, bool), {0: outline(m, 0, [("A", 0, 64)])}, 0)[0] == pytest.approx(HAS / 5)


def test_what_cannot_be_written_cannot_be_asked_for():
    """The share of its chords that the marks have right counts too."""
    m = playing((A, 4, 0), *[(A, 4, 0)] * 5)
    o = outline(m, 0, [("A", 0, 32), ("B", 32, 16), ("A", 48, 16)])
    m.chord[60:61] = 9                                          # (one beat of a return is another: that is not written)
    assert written_right(o) == pytest.approx(63 / 64)
    assert how_well(m, np.ones(6, bool), {0: o}, 0)[0] == pytest.approx(63 / 64 * (31 * HAS + NOT) / 32)


def test_a_song_of_less_than_a_block_cannot_be_judged():
    """The chords of the next song are not its own."""
    m = playing(("C F G", 1, 0), *[("C F G C", 8, 0)] * 5)
    assert np.isnan(how_well(m, np.ones(6, bool), {0: outline(m, 0, [("A", 0, 12)])}, 0)[0])


def test_a_song_without_chords_cannot_be_followed():
    m = playing((A, 4, 0), *[(A, 4, 0)] * 5)
    m.chord[:64] = NONE
    assert np.isnan(how_well(m, np.ones(6, bool), {0: outline(m, 0, [("A", 0, 64)])}, 0)[0]) and how_well(m, np.ones(6, bool), {}) == {}


def test_several_songs_at_once_are_judged_as_alone():
    m = playing((A, 4, 0), (B, 4, 1), ("C", 16, 0), *[(A, 4, 1)] * 5, *[(B, 4, 0)] * 3)
    all_of_them = np.ones(len(m.track_ids), bool)
    found = {i: outline(m, i, [("A", 0, 64)]) for i in range(4)}
    together = how_well(m, all_of_them, found)
    assert together == pytest.approx({i: how_well(m, all_of_them, {i: o})[i] for i, o in found.items()}) and len(set(together.values())) > 2


def test_a_wish_is_what_can_be_kept():
    """The marks go through a recipe, and are in order."""
    from hz441.wishes import from_data
    _, o = with_a_solo()
    w = as_wishes(o, TAKES, ("bass",))
    assert from_data(w.to_data()) == w and all(isinstance(row, Row) and isinstance(row.marks[0], Mark) for row in w.rows)
    assert dataclasses.replace(w, like=None) != w
