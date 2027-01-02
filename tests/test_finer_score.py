"""The painted score from the notes that Dettato heard (M56, step 3): the score itself (`analysis.score.played_score`), which of the two
readings a song gets (`song_score`), how the notes are drawn, those it is less sure of as outlines (`gui.score`), the two controls
(`NoteReading`), and both panels."""

import numpy as np
import pytest

import test_score
from helpers import pick
from hz441.analysis import score as SC
from hz441.analysis.comes_back import TUNE
from hz441.analysis.lead import Lead
from hz441.features.fine_notes import STEPS
from hz441.parts.voices import BACKING, LEAD_VOICE
from test_score import C2, C4, C5, E4, G4, LONG, TIMES, N, _boxes, _led, _notes, _of, _painted

app, state, ids, separate, read, options, timelines = (
    getattr(test_score, name) for name in ("app", "state", "ids", "separate", "read", "options", "timelines"))


def rows(*notes):
    """Notes as (pitch, start, end, how sure: 0.9), as the store has them."""
    return np.array([(start, end, pitch, *(sure or (0.9,))) for pitch, start, end, *sure in notes], float).reshape(-1, 4)


VOICE = rows((C4, 0.1, 0.8), (E4, 1.03, 1.45, 0.4), (E4, 1.5, 1.9), (C4, 5.0, 5.6))
SAXOPHONE = rows((C5, 0.2, 0.3), (G4, 3.7, 4.2), (G4, 4.31, 4.38, 0.35), (C5, 5.0, 7.9, 0.5))
BASS = rows((C2, 0.0, 4.0), (C2, 4.0, 8.0))


def finer(level=None, lead="saxophone", **played):
    """The voice leads in the first four seconds, and then the saxophone; None: nobody is known to."""
    played = {"voice": VOICE, "saxophone": SAXOPHONE, "bass": BASS} | played
    levels = {name: np.full(N, -3.0) for name in played} | {"bass": np.full(N, -16.5)} | (level or {})
    return SC.played_score(played, levels, lead and _led(["voice"] * (N // 2) + [lead] * (N // 2)), TIMES, LONG)


def of(score, name, field):
    n = score.notes[1]
    return getattr(n, field)[n.part == score.names.index(name)].tolist()


# --- the score -----------------------------------------------------------------------------------


def test_the_notes_as_they_were_played():
    """Not cut to beats, and struck again where they were."""
    score = finer()
    assert score.names == ("bass", "saxophone", "voice") and list(score.notes) == [1] and score.finer
    assert _of(score, "voice") == [(C4, 0.1, 0.8), (E4, 1.03, 1.45), (E4, 1.5, 1.9), (C4, 5.0, 5.6)]
    assert _of(score, "bass") == [(C2, 0, 4), (C2, 4, 8)] and of(score, "voice", "sure") == [0.9, 0.4, 0.9, 0.9]


def test_the_programs_own_are_not_finer():
    """Nobody says how sure they are, so none is less sure."""
    score = test_score._score()
    assert not score.finer and all(np.isnan(n.sure).all() for n in score.notes.values())
    assert [len(n) for n in score.surely().notes.values()] == [len(n) for n in score.notes.values()]


def test_as_strong_as_the_part_is_where_the_note_starts():
    level = np.linspace(-3.0, -33.0, N)
    n = finer({"voice": level}).of(lambda n: n.part == 2).notes[1]
    expected = np.clip((level[[0, 2, 3, 10]] - SC.PLAYS) / (SC.LOUD - SC.PLAYS), 0, 1)
    assert n.strength == pytest.approx(expected) and n.strength[0] == 1 and 0 < n.strength[2] < n.strength[1]


def test_who_leads_for_most_of_a_note():
    """It is not cut where the lead passes on: more than half of its time counts."""
    score = finer()
    assert of(score, "voice", "leads") == [True, True, True, False]
    assert of(score, "saxophone", "leads") == [False, False, True, True] and of(score, "bass", "leads") == [False, False]
    assert of(finer(saxophone=rows((G4, 3.9, 4.2), (G4, 3.5, 4.5))), "saxophone", "leads") == [True, False]


def test_nobody_is_known_to_lead():
    """The voice does."""
    score = finer(lead=None)
    assert all(of(score, "voice", "leads")) and not any(of(score, "saxophone", "leads")) and not any(of(score, "bass", "leads"))


def test_a_drum_solo():
    """The drums lead, who have no notes: nobody else does."""
    lead = _led(["voice"] * 8 + ["drums"] * 8, ("voice", "drums"))
    score = SC.played_score({"voice": VOICE, "bass": BASS}, {name: np.zeros(N) for name in ("voice", "bass")}, lead, TIMES, LONG)
    assert of(score, "voice", "leads") == [True, True, True, False] and of(score, "bass", "leads") == [False, False]


def test_a_note_in_the_last_beat():
    score = finer(saxophone=rows((C5, 7.6, 7.9)))
    assert of(score, "saxophone", "leads") == [True] and score.shares["saxophone"] == 1 / N


def test_nobody_leads_in_a_long_rest():
    """A saxophone that rests for 20 beats: what is heard of it there is not the tune."""
    n, line = 48, np.full((2, 48), 60.0)
    line[0, 20:40] = np.nan
    lead = Lead(("saxophone", "voice"), np.zeros(n, int), line, np.zeros((2, n)))
    score = SC.played_score({"saxophone": rows((C5, 1, 2), (C5, 14, 15), (C5, 21, 22))}, {"saxophone": np.zeros(n)}, lead, np.arange(n) / 2,
                            np.full(n, 0.5))
    assert of(score, "saxophone", "leads") == [True, False, True]


def test_how_much_of_the_song_each_plays_in():
    """In how many beats it has a note, and whoever leads."""
    shares = finer().shares
    assert shares["bass"] == 1 and shares["voice"] == (2 + 2 + 2) / N                       # 0.1–0.8, 1.03–1.9, 5.0–5.6
    assert shares["saxophone"] == (1 + 2 + 6) / N                                            # (two in the ninth beat)
    assert shares[TUNE] == (2 + 2 + 1 + 6) / N
    assert finer(voice=rows((C4, 1.0, 1.5))).shares["voice"] == 1 / N                       # (it ends where the next beat starts)


def test_a_part_without_a_note():
    score = finer(voice=rows())
    assert score.shares["voice"] == 0 and _of(score, "voice") == [] and score.seconds()[2] == 0
    empty = finer(voice=rows(), saxophone=rows(), bass=rows())
    assert len(empty.notes[1]) == 0 and empty.span() == (24, 108) and empty.shares[TUNE] == 0


def test_notes_beyond_the_beats():
    """Before the first beat and after the last the nearest one counts, for the loudness too."""
    late = SC.played_score({"voice": rows((C4, 0.0, 0.5), (E4, 9.0, 12.0))}, {"voice": np.full(N, -3.0)}, None, TIMES + 1, LONG)
    assert _of(late, "voice") == [(C4, 0, 0.5), (E4, 9, 12)] and late.notes[1].strength.tolist() == [1, 1]
    assert late.shares["voice"] == 2 / N


def test_without_those_that_are_less_sure():
    """0.5 is sure enough. How much of the song each plays in stays: it is what there is to tick."""
    score = finer()
    sure = score.surely()
    assert _of(sure, "voice") == [(C4, 0.1, 0.8), (E4, 1.5, 1.9), (C4, 5.0, 5.6)] and of(sure, "saxophone", "sure") == [0.9, 0.9, 0.5]
    assert sure.shares == score.shares and sure.finer


def test_only_who_leads():
    assert finer().only([TUNE]).notes[1].leads.all() and len(finer().only([TUNE]).notes[1]) == 5
    assert set(finer().only(["voice"]).notes[1].part.tolist()) == {2}


def test_a_range_below_the_first_c():
    """A piano goes down to A0, under the notes that the program reads itself."""
    low, high = finer(piano=rows((21, 0, 4), (23, 4, 8))).only(["piano"]).span()
    assert low <= 20 and high >= 25 and high - low == SC.LEAST


def test_a_stray_note_does_not_widen_the_range():
    """By how long the notes last, whatever their order."""
    low, high = finer(voice=rows((60, 0, 7.9), (100, 7.9, 7.901), (30, 7.91, 7.911))).only(["voice"]).span()
    assert high - low == SC.LEAST and low < 60 < high


def test_who_read_them():
    own, new = test_score._score(), finer()
    assert SC.readers([own]) == "441Hz" and SC.readers([new, new]) == "Dettato" and SC.readers([own, new]) == "Dettato / 441Hz"


# --- which reading a song gets -------------------------------------------------------------------


@pytest.fixture
def hear(state):
    """What Dettato would have heard of a separated song: a note of 0.7 s in each second in every part, G4 but in the bass, by turns
    surely and less so."""
    def hear(tid, **played):
        store, r = state.project.parts, state.embedding.rows(tid)
        end = float(state.embedding.times[r][-1])
        names = ("bass", "voice", "rest", *(n for n in store.instruments(tid) if n != "left"))
        store.save_played(tid, {name: rows(*((C2 if name == "bass" else G4, t, t + 0.7, 0.9 - 0.5 * (t % 2)) for t in range(int(end)))) for name in names}
                          | played)
        return tid

    return hear


def song(state, tid, **how):
    r = state.embedding.rows(tid)
    return SC.song_score(state.project.parts, tid, state.project.cfg, state.embedding.times[r], state.embedding.durations[r], None, **how)


def test_the_finer_notes_of_a_song(state, separate, read, hear):
    """Once they are heard, but not if they are not wanted. Its instruments stand for the rest."""
    tid = read(separate("mixed", "saxophone"))
    assert not song(state, tid).finer
    hear(tid)
    score = song(state, tid)
    assert score.finer and score.names == ("bass", "saxophone", "voice") and _of(score, "saxophone")[1] == (G4, 1, 1.7)
    assert not song(state, tid, finer=False).finer and _of(song(state, tid, finer=False), "saxophone")[0][0] == C5


def test_the_backing_voices_are_a_part_of_their_own(state, separate, read, hear):
    """And the voice's notes are then those of the lead, as loud as it is. Not before both were read, and not among the program's own."""
    tid = read(separate("mixed", "saxophone", backing=0.04))                # (of a voice of 0.1)
    chord, one = rows((C4, 0, 1), (E4, 0, 1)), rows((C5, 0, 1))
    hear(tid, **{BACKING: chord})
    assert song(state, tid).names == ("bass", "saxophone", "voice") and _of(song(state, tid), "voice")[0] == (G4, 0, 0.7)
    hear(tid, **{BACKING: chord, LEAD_VOICE: one})
    score = song(state, tid)
    assert score.names == ("bass", "saxophone", BACKING, "voice") and _of(score, BACKING) == [(C4, 0, 1), (E4, 0, 1)]
    assert _of(score, "voice") == [(C5, 0, 1)] and of(score, "voice", "leads") == [True] and of(score, BACKING, "leads") == [False] * 2
    assert np.diff(score.level[[2, 3]], axis=0) == pytest.approx(20 * np.log10(0.06 / 0.04), abs=0.1)
    assert song(state, tid, finer=False).names == ("bass", "saxophone", "voice")


def test_never_half_one_and_half_the_other(state, separate, read, hear):
    """Without the notes of one of its parts, none of the others are taken."""
    tid = hear(read(separate("mixed", "saxophone")))
    store = state.project.parts
    store.save_played(tid, {part: store.played(tid, part) for part in ("bass", "voice")})
    assert not song(state, tid).finer and _of(song(state, tid), "saxophone")[0][0] == C5


def test_heard_but_not_read(state, separate, hear):
    """The finer notes do not need the program's own: after another analysis these are read again, and take a while."""
    tid = hear(separate("mixed", "saxophone"))
    assert song(state, tid).finer and song(state, tid, finer=False) is None


def test_only_the_notes_that_count(state, separate, read, hear):
    """By the rules of `notes.rules`: sure enough, one at a time in the voice, and the bass in the octave that the program hears."""
    tid = hear(read(separate("mixed", "saxophone")), voice=rows((C4, 1, 2, 0.8), (E4, 1, 2, 0.6), (C5, 3, 4, 0.2)), bass=rows((C2 + 12, 0, 5)))
    score = song(state, tid)
    assert _of(score, "voice") == [(C4, 1, 2)] and _of(score, "bass") == [(C2, 0, 5)]
    other = hear(separate("low", "saxophone"), bass=rows((C2 + 12, 0, 5)))
    assert _of(song(state, other), "bass") == [(C2 + 12, 0, 5)]                             # (no line to ask)


def test_the_series_has_them_if_wanted(state, separate, read, hear):
    from hz441.analysis.timeline import SongContext, song_series

    tid, project, emb = hear(read(separate("mixed", "saxophone"))), state.project, state.embedding

    def series(**how):
        return song_series("score", SongContext(tid, emb, lambda _n: emb, project.load_model, project.store, parts=project.parts, **how))

    assert series().score.finer and not series(finer=False).score.finer


# --- how they are drawn --------------------------------------------------------------------------


def shape(score=None, **how):
    from hz441.gui.score import ScoreShape

    return ScoreShape(TIMES, 8.0, finer() if score is None else score, **how)


def hollow(drawn, scale=100.0, tall=390.0):
    """The outlines: [their box, …]."""
    laid = drawn.lay_out(scale, 0.0, -tall, tall, 0.0, float(drawn.edges[-1]))
    return [box for _, boxes, inside in laid.notes if inside is not None for box in boxes]


def test_the_same_notes_at_any_zoom(app):
    """There are no quarters of a beat to change to."""
    drawn = shape()
    assert drawn.steps(0.0001) == drawn.steps(1.0) == 1 and shape(test_score._score()).steps(0.0001) == STEPS
    assert len(_boxes(drawn, scale=1000)) == len(_boxes(drawn, scale=10)) == 10


def test_less_sure_ones_as_outlines(app):
    """If they are to be: those under 0.5, along the pixels at the bounds that the note would fill."""
    plain, outlined = shape(finer().only(["voice"])), shape(finer().only(["voice"]), outlined=True)
    assert hollow(plain) == [] and len(hollow(outlined)) == 1
    full, line = next(b for _, b in _boxes(plain) if b.left() == pytest.approx(103)), hollow(outlined)[0]
    assert all(at % 1 == 0.5 for at in (line.left(), line.top(), line.right(), line.bottom()))
    apart = line.left() - full.left(), line.top() - full.top(), full.right() - line.right(), full.bottom() - line.bottom()
    assert all(0 <= by <= 1 for by in apart)


def test_an_outline_needs_room(app):
    """3 pixels of thickness and 4 of length; without it the note is as the others."""
    def many(scale, tall):
        found = shape(finer().only(["voice"]), outlined=True)
        assert len(_boxes(found, scale=scale, tall=tall)) == 4
        return len(hollow(found, scale, tall))

    semitones = shape(finer().only(["voice"])).high - shape(finer().only(["voice"])).low
    thick = semitones * 3 / 1.4
    assert many(100, thick + 1) == 1 and many(100, thick - 1) == 0
    assert many(12.2, 390) == 1 and many(11.7, 390) == 0             # 0.42 s, without the gap


def test_the_programs_own_have_no_outlines(app):
    assert hollow(shape(test_score._score(), outlined=True)) == []


def test_who_leads_is_on_top_also_in_outline(app):
    from hz441.gui.score import THICK, THICKER

    drawn = shape(finer(piano=rows((E4, 1.0, 2.0, 0.4), (E4, 2.5, 3.0))), outlined=True)
    one = 1000 / (drawn.high - drawn.low)
    leading = [b.height() > (THICK + THICKER) / 2 * one for _, b in _boxes(drawn, tall=1000)]
    assert leading == sorted(leading) and any(leading) and not all(leading) and len(hollow(drawn, tall=1000)) == 3


def test_an_outline_is_darker_inside(app):
    """Also of a soft part that does not lead, which is dim itself."""
    drawn = shape(finer({"piano": np.full(N, -20.0)}, piano=rows((E4, 1.0, 2.0, 0.4))), outlined=True)
    found = [(line.lightness(), inside.lightness()) for line, _, inside in drawn.lay_out(100.0, 0.0, -390.0, 390.0, 0.0, 8.0).notes if inside]
    assert len(found) == 3 and all(inside < 0.75 * line for line, inside in found)


def test_an_outline_painted(app):
    """In the colour of the part, with a dark inside; a sure note is full, and has no line round it."""
    from hz441.gui.part_colours import COLOURS, GROUND

    image, drawn = _painted(shape(finer().only(["voice"]), outlined=True)), shape(finer().only(["voice"]))
    y = int(390 * (1 - drawn.height(E4 + 0.5)))
    inside, sure = image.pixelColor(124, y), image.pixelColor(170, y)
    assert sure.name() == COLOURS["voice"].name() and inside.lightness() < 0.5 * sure.lightness()
    assert image.pixelColor(189, y).name() == GROUND.name() != image.pixelColor(187, y).name()          # (it ends at 189)
    edge = max((image.pixelColor(124, y - k) for k in range(15)), key=lambda c: c.lightness())
    assert edge.lightness() > 0.9 * sure.lightness()


def test_a_full_note_after_an_outline_has_no_line(app):
    """The pen of an outline is put away."""
    both, sure = finer().only(["voice"]), finer().surely().only(["voice"])
    a, b = (_painted(shape(s, outlined=True, span=(50, 80))) for s in (both, sure))
    assert a.copy(145, 0, 655, 390) == b.copy(145, 0, 655, 390) and a.copy(100, 0, 45, 390) != b.copy(100, 0, 45, 390)


def test_how_sure_is_said(app):
    drawn = shape()

    def said(x, pitch, pixel=0.001):
        return drawn.describe(x, drawn.height(pitch + 0.5), pixel)

    assert said(1.2, E4) == "Voice, E4, −3 dB, leads, 40 % sure" and said(0.25, C5) == "Saxophone, C5, −3 dB, 90 % sure"
    assert "sure" not in shape(test_score._score()).describe(1.2, 0.5, 0.01)


def test_a_short_note_is_found_beside_it(app):
    """Within three pixels; but the one under the mouse comes first."""
    drawn = shape(finer(saxophone=rows((C5, 2.0, 2.02), (C5, 2.05, 2.5, 0.6))))

    def said(x, pixel=0.01):
        return drawn.describe(x, drawn.height(C5 + 0.5), pixel)

    assert "90 %" in said(1.975) and said(1.965) == "" and "90 %" in said(2.03) and "60 %" in said(2.045) and "60 %" in said(2.06)
    assert "60 %" in said(2.525) and said(2.535) == "" and said(2.505, pixel=0.001) == ""


def test_the_note_that_sounds_and_the_row_of_the_mouse(app):
    """Of two on one pitch the one that sounds then, though another that is about to start leads; but first of all the pitch that is
    pointed at."""
    drawn = shape(finer(trumpet=rows((C5, 4.0, 5.0)), saxophone=rows((C5, 5.01, 6.0), (C5 + 1, 5.01, 6.0))))
    assert drawn.describe(4.995, drawn.height(C5 + 0.5), 0.01).startswith("Trumpet, C5")
    assert drawn.describe(4.995, drawn.height(C5 + 1.5), 0.01).startswith("Saxophone, C♯5")


def test_over_another_axis(app):
    """As one of several songs, where only a stretch of it matches."""
    placed = shape(outlined=True).placed(lambda t: np.where(np.asarray(t) < 1, np.nan, np.asarray(t) * 10))
    n = placed.score.notes[1]
    assert placed.score.finer and placed.outlined and n.start.min() == 10 and len(n) == 8 and len(hollow(placed, scale=10.0)) == 2 == len(hollow(shape(outlined=True)))


# --- the controls --------------------------------------------------------------------------------


@pytest.fixture
def reading(app):
    from hz441.gui.picture_options import NoteReading, OptionsRow

    made = NoteReading("side")
    made.row = OptionsRow(made)             # (what has no parent would be a window)
    return made


def there(reading):
    """Which of the two are shown."""
    return [not w.isHidden() for w in reading.widgets]


def test_the_controls_only_where_they_do_something(reading):
    """With the painted score, if a song shown has finer notes; and the less sure ones only among these."""
    reading.refresh("score", small=False)
    assert there(reading) == [False, False]
    reading.offer(True)
    assert there(reading) == [True, True]
    reading.finer.setChecked(False)
    assert there(reading) == [True, False]
    reading.finer.setChecked(True)
    reading.refresh("river", small=False)
    assert there(reading) == [False, False]
    reading.offer(True)
    assert there(reading) == [False, False]
    reading.refresh("score", small=False)
    assert there(reading) == [True, True]
    reading.offer(False)
    assert there(reading) == [False, False]


def test_the_controls_are_remembered(reading):
    """Each panel has its own. At first the finer notes, with outlines."""
    from hz441.gui.picture_options import NoteReading

    told = []
    reading.changed.connect(lambda: told.append((reading.finer.isChecked(), reading.sure(), reading.outlined())))
    assert reading.finer.isChecked() and reading.outlined() and not reading.sure()
    pick(reading.unsure, "alike")
    pick(reading.unsure, "out")
    reading.finer.setChecked(False)
    assert told == [(True, False, False), (True, True, False), (False, True, False)]
    again, other = NoteReading("side"), NoteReading("timelines")
    assert not again.finer.isChecked() and again.sure() and other.finer.isChecked() and other.outlined()


# --- in Side by side -----------------------------------------------------------------------------


@pytest.fixture
def picture(state, options, reading):
    from hz441.gui.picture_data import PictureData
    from hz441.gui.score_view import ScorePicture

    reading.refresh("score", small=False)
    return ScorePicture(PictureData(state), options, reading)


def test_a_song_with_finer_notes(state, separate, read, hear, picture, reading):
    """Drawn from them, and it is told who read them; off: the program's own."""
    view, tid = picture.view(), hear(read(separate("mixed", "saxophone")))
    picture.put(view, tid)
    assert view.drawn.score.finer and view.drawn.outlined and there(reading) == [True, True]
    assert picture.key().notes[-2:] == ("Outlined: less sure", "Read by Dettato")
    reading.finer.setChecked(False)
    assert not view.drawn.score.finer and picture.key().notes[-1] == "Read by 441Hz" and "Outlined: less sure" not in picture.key().notes


def test_how_the_less_sure_ones_are_drawn(separate, read, hear, picture, reading):
    view = picture.view()
    picture.put(view, hear(read(separate("mixed", "saxophone"))))
    every = len(view.drawn.score.notes[1])
    pick(reading.unsure, "alike")
    assert not view.drawn.outlined and len(view.drawn.score.notes[1]) == every and "Outlined: less sure" not in picture.key().notes
    pick(reading.unsure, "out")
    assert view.drawn.score.notes[1].sure.min() >= 0.5 and 0 < len(view.drawn.score.notes[1]) < every


def test_a_control_that_is_hidden_does_nothing(separate, read, hear, picture, reading):
    """*Left out*, chosen before: the program's own notes, of which nobody knows how sure they are, are all there."""
    view, tid = picture.view(), hear(read(separate("mixed", "saxophone")))
    reading.finer.setChecked(False)
    picture.put(view, tid)
    every = len(view.drawn.score.notes[1])
    pick(reading.unsure, "out")
    assert len(view.drawn.score.notes[1]) == every > 0


def test_nothing_is_sure(separate, read, hear, picture, reading, options):
    """Why there is nothing."""
    from hz441.gui.picture_data import ALL_UNSURE

    view, tid = picture.view(), separate("mixed", "saxophone")
    picture.put(view, hear(read(tid), voice=rows((C4, 1, 2, 0.4))))
    pick(options.of_box, "voice")
    pick(reading.unsure, "out")
    assert view.drawn is None and view.message == ALL_UNSURE
    pick(options.of_box, "piano")
    assert view.message == "Piano: no notes in this song"


def test_why_there_is_none_of_a_song_heard_but_not_read(separate, hear, picture, reading):
    from hz441.gui.picture_data import PARTS_NOT_READ, TOO_LITTLE

    view, tid = picture.view(), separate("mixed", "saxophone")
    picture.put(view, hear(tid, bass=rows(), voice=rows(), saxophone=rows()))
    assert view.drawn is None and view.message == TOO_LITTLE
    reading.finer.setChecked(False)
    assert view.message == PARTS_NOT_READ


def test_songs_read_by_both(state, separate, read, hear, picture, reading):
    """It is said, and the controls stay while one of them has finer notes."""
    one, two = hear(read(separate("mixed", "saxophone"))), read(separate("high", "piano"))
    views = [picture.view(), picture.view()]
    for view, tid in zip(views, (one, two)):
        picture.put(view, tid)
    assert [v.drawn.score.finer for v in views] == [True, False] and picture.key().notes[-1] == "Read by Dettato / 441Hz"
    assert there(reading) == [True, True]
    picture.put(views[0], two)
    assert there(reading) == [False, False]


def test_notes_heard_meanwhile(state, separate, read, hear, picture, reading):
    view, tid = picture.view(), read(separate("mixed", "saxophone"))
    picture.put(view, tid)
    assert not view.drawn.score.finer and there(reading) == [False, False]
    hear(tid)
    state.notesHeard.emit()
    assert view.drawn.score.finer and there(reading) == [True, True]


def test_the_panel_has_the_controls(app, state, separate, read, hear):
    """In the form that opens from the picture's name."""
    from hz441.gui.side_by_side import SideBySidePanel

    tid = hear(read(separate("mixed", "saxophone")))
    panel = SideBySidePanel(state)
    try:
        panel.options.pictures.choose(["score"])
        state.set_shown([tid])
        panel.show()
        panel.views.fill_now()
        panel._open("score")
        assert there(panel.how.reading) == [True, True] and panel.how.reading.finer.isVisibleTo(panel.form)
        panel.how.reading.finer.click()
        panel.views.fill_now()
        assert not panel.views.views[tid, "score"].drawn.score.finer and panel.heads["score"].view.key.notes[-1] == "Read by 441Hz"
    finally:
        panel.form.close()
        panel.close()


# --- in Timelines --------------------------------------------------------------------------------


def test_the_track(state, separate, read, hear, timelines):
    """From the finer notes, and it says so."""
    tid = read(separate("mixed", "saxophone"))
    state.set_focus(tid)
    assert " · notes read by 441Hz" in timelines.info.text() and there(timelines.reading) == [False, False]
    hear(tid)
    state.notesHeard.emit()
    drawn = timelines._shapes["score"].drawn
    assert drawn.score.finer and drawn.outlined and there(timelines.reading) == [True, True]
    assert " · notes read by Dettato" in timelines.info.text() and _notes(timelines)[0:1] != ["No part is ticked"]
    timelines.reading.finer.click()
    assert not timelines._shapes["score"].drawn.score.finer and there(timelines.reading) == [True, False]
    assert " · notes read by 441Hz" in timelines.info.text()


def test_the_controls_go_with_the_track(state, separate, read, hear, timelines):
    state.set_focus(hear(read(separate("mixed", "saxophone"))))
    timelines._set_tracks(["river"])
    timelines._tracks_changed()
    assert there(timelines.reading) == [False, False] and "notes read" not in timelines.info.text()
    timelines._add_track("score")
    assert there(timelines.reading) == [True, True]
    state.set_focus(read(separate("high", "piano")))
    assert there(timelines.reading) == [False, False] and "score" in timelines._shapes


def test_the_less_sure_ones_in_the_track(state, separate, read, hear, timelines):
    from hz441.gui.picture_data import ALL_UNSURE

    tid = hear(read(separate("mixed", "saxophone")), voice=rows((C4, 1, 2, 0.4)))
    state.set_focus(tid)
    every = len(timelines._shapes["score"].drawn.score.notes[1])
    pick(timelines.reading.unsure, "alike")
    assert not timelines._shapes["score"].drawn.outlined and len(timelines._shapes["score"].drawn.score.notes[1]) == every
    pick(timelines.reading.unsure, "out")
    assert 0 < len(timelines._shapes["score"].drawn.score.notes[1]) < every
    for name in ("bass", "saxophone"):
        timelines.notes_of.boxes[name].click()
    assert timelines.notes_of.ticked() == ["voice"] and _notes(timelines)[0] == ALL_UNSURE and "score" not in timelines._shapes
    pick(timelines.reading.unsure, "outlined")
    assert timelines._shapes["score"].drawn.score.seconds().tolist() == [0, 0, 1]


def test_under_the_mouse(app, state, separate, read, hear, timelines):
    state.set_focus(hear(read(separate("mixed", "saxophone"))))
    app.processEvents()
    drawn = timelines._shapes["score"].drawn
    assert "Voice, G4, −" in (said := timelines._describe_x(1.3, drawn.height(G4 + 0.5), "score")) and ", 40 % sure" in said


@pytest.fixture
def several(state, timelines):
    """The score of several songs under each other."""
    timelines._on_embedding(state.embedding)            # (as in the window, which has its panels before a space)
    pick(timelines.mode, "songs")
    pick(timelines.source, "score")
    return timelines


def test_several_songs(state, separate, read, hear, several):
    """Each from the notes it has; another reading is not what was drawn before."""
    timelines, one, two = several, hear(read(separate("mixed", "saxophone"))), read(separate("low", "trumpet"))
    state.set_shown([one, two])
    state.set_focus(one)
    assert [timelines._shapes[t].drawn.score.finer for t in (one, two)] == [True, False]
    assert timelines.info.text() == "notes read by Dettato / 441Hz" and there(timelines.reading) == [True, True]
    assert timelines._shapes[one].drawn.outlined and timelines._shapes[one].drawn.named
    timelines.reading.finer.click()
    assert [timelines._shapes[t].drawn.score.finer for t in (one, two)] == [False, False] and timelines.info.text() == "notes read by 441Hz"
    timelines.reading.finer.click()
    pick(timelines.reading.unsure, "out")
    assert timelines._shapes[one].drawn.score.notes[1].sure.min() >= 0.5
    pick(timelines.source, "river")
    assert there(timelines.reading) == [False, False] and timelines.info.text() == ""


def test_several_songs_heard_meanwhile(state, separate, read, hear, several):
    tid = read(separate("mixed", "saxophone"))
    state.set_shown([tid])
    assert not several._shapes[tid].drawn.score.finer
    hear(tid)
    state.notesHeard.emit()
    assert several._shapes[tid].drawn.score.finer


def test_notes_heard_while_another_track_is_shown(state, separate, read, hear, timelines, monkeypatch):
    """Nothing is drawn again for them."""
    state.set_focus(hear(read(separate("mixed", "saxophone"))))
    timelines._set_tracks(["river"])
    timelines._tracks_changed()
    drawn = []
    monkeypatch.setattr(timelines, "_draw", lambda: drawn.append(1))
    state.notesHeard.emit()
    assert not drawn
    timelines._set_tracks(["score"])
    state.notesHeard.emit()
    assert drawn
