"""The tune from the notes that Dettato heard (M56, step 4): the top line of notes (`analysis.top_line`), whose line it becomes (`analysis.lead`), its
track by beats and per frame (`analysis.timeline`), and the tick *Finer notes* where a tune is drawn: Timelines and the portraits."""

from types import SimpleNamespace

import numpy as np
import pytest

import test_finer_score
import test_score
from helpers import pick
from hz441.analysis import lead as LD
from hz441.analysis import timeline as TL
from hz441.analysis import top_line as T
from hz441.analysis.lead import Lead
from test_finer_score import rows, there
from test_score import C4, C5, G4

app, ids, separate, read, timelines = (getattr(test_score, name) for name in ("app", "ids", "separate", "read", "timelines"))
plain = test_score.state
hear = test_finer_score.hear
A4 = 69


# --- the top line --------------------------------------------------------------------------------


def runs(line):
    """[(note, its first step, how many)] of a line; `NONE` too."""
    cuts = [0, *(np.flatnonzero(np.diff(line)) + 1).tolist(), len(line)]
    return [(int(line[a]), a, b - a) for a, b in zip(cuts[:-1], cuts[1:])]


def test_the_highest_that_sounds():
    line = T.highest(rows((C5, 0.2, 0.5), (C4, 0.1, 0.9), (G4, 0.4, 0.7)), 1.0)
    assert runs(line) == [(T.NONE, 0, 10), (C4, 10, 10), (C5, 20, 30), (G4, 50, 20), (C4, 70, 20), (T.NONE, 90, 10)]


@pytest.mark.parametrize("gap, falls", [(0.04, False), (0.05, False), (0.06, True)])
def test_a_note_shows_through_a_gap(gap, falls):
    """A lower one that is held does not take the line for a moment, nor does silence; one that is higher does."""
    line = T.highest(rows((C4, 0, 1), (C5, 0.1, 0.4), (G4, 0.4 + gap, 0.8)), 1.0)
    assert (C4 in line[40:80]) is falls and line[79] == G4 and line[85] == C4
    assert runs(T.highest(rows((C4, 0, 1), (C5, 0.4, 0.4 + gap)), 1.0))[1] == (C5, 40, round(100 * gap))
    assert (T.highest(rows((C5, 0.1, 0.4), (G4, 0.4 + gap, 0.8)), 1.0) == T.NONE).sum() == 10 + (6 if falls else 0) + 20


def test_a_line_that_goes_by_steps():
    """Down or up, each step is a note of its own, however short: only what lies lower than both its neighbours is a gap."""
    down, up = rows((C5, 0, 0.5), (G4, 0.5, 0.53), (C4, 0.53, 1)), rows((C4, 0, 0.5), (G4, 0.5, 0.53), (C5, 0.53, 1))
    assert runs(T.highest(down, 1.0)) == [(C5, 0, 50), (G4, 50, 3), (C4, 53, 47)]
    assert runs(T.highest(up, 1.0)) == [(C4, 0, 50), (G4, 50, 3), (C5, 53, 47)]


def test_a_gap_belongs_to_the_note_before_it():
    assert runs(T.highest(rows((C4, 0, 1), (G4, 0, 0.4), (C5, 0.43, 1)), 1.0)) == [(G4, 0, 43), (C5, 43, 57)]


def test_notes_at_the_edges():
    """One shorter than a step is there; what lies past the end is not; and of no notes there is no line."""
    assert runs(T.highest(rows((C4, 0.5, 0.501), (C5, 0.9, 7), (G4, 3, 4)), 1.0)) == [(T.NONE, 0, 50), (C4, 50, 1), (T.NONE, 51, 39), (C5, 90, 10)]
    assert runs(T.highest(rows(), 0.25)) == [(T.NONE, 0, 25)] and not len(T.highest(rows((C4, 0, 1)), 0.0))


def test_at_a_moment():
    line = T.highest(rows((C4, 0, 0.5), (C5, 0.6, 1)), 1.0)
    assert T.at(line, [0, 0.499, 0.5, 0.6, 0.99]).tolist() == pytest.approx([C4, C4, np.nan, C5, C5], nan_ok=True)
    assert np.isnan(T.at(line, [-0.1, 1.0, 9.0])).all() and np.isnan(T.at(line[:0], [0.0, 1.0])).all()


def test_by_beats():
    """The note it is on the longest, of beats that need not begin at once nor be even; from a fifth of the beat on."""
    line = T.highest(rows((C4, 0, 1.3), (C5, 1.3, 2.0), (G4, 2.0, 2.19), (C5, 3.0, 3.2), (G4, 4.0, 4.1), (C5, 4.1, 4.3)), 6.0)
    times, durations = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0]), np.array([0.5, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert T.by_beats(line, times, durations).tolist() == pytest.approx([C4, C5, np.nan, C5, C5, np.nan], nan_ok=True)
    assert T.by_beats(line, times[:1], durations[:1]).tolist() == [C4]


def test_a_fifth_of_the_beat_itself():
    """Not of a second; and a beat begins with the very step at which it does."""
    line = T.highest(rows((C5, 0, 0.1), (G4, 0.5, 0.59), (C4, 1.0, 1.3), (C5, 3.0, 3.4), (G4, 5.0, 5.01)), 6.0)
    found = T.by_beats(line, np.array([0, 0.5, 1.0, 3.0, 5.0]), np.array([0.5, 0.5, 2.0, 2.0, 0.01]))
    assert found.tolist() == pytest.approx([C5, np.nan, np.nan, C5, G4], nan_ok=True)


# --- whose line it is ----------------------------------------------------------------------------


NAMES = ("voice", "saxophone", "piano", "bass", "drums")
TIMES, EACH = np.arange(8) * 0.5, np.full(8, 0.5)


def leading(who=(0, 0, 1, 1, 1, 2, 2, 3)):
    """The voice, the saxophone, the piano and the bass lead by turns, each on a line of its own; the saxophone rests in the fifth beat."""
    lines = np.repeat([[60.0], [61.0], [62.0], [40.0], [np.nan]], 8, axis=1)
    levels = np.full((5, 8), -5.0)
    levels[1, 4] = -40
    lines[1, 4] = np.nan
    return Lead(NAMES, np.array(who), lines, levels)


def test_the_instruments_get_the_top_line():
    """Those that were heard, where they play; the others keep theirs, and nobody else leads for it."""
    before = leading()
    lead = LD.with_tops(before, {"saxophone": rows((C5, 0, 4), (C4, 0, 4)), "piano": None}, TIMES, EACH)
    assert lead.lines[1].tolist() == pytest.approx([C5] * 4 + [np.nan] + [C5] * 3, nan_ok=True)
    np.testing.assert_array_equal(np.delete(lead.lines, 1, axis=0), np.delete(leading().lines, 1, axis=0))
    assert lead.who.tolist() == leading().who.tolist() and lead.names == NAMES and set(lead.tops) == {"saxophone"}
    assert lead.tune.tolist() == pytest.approx([60, 60, C5, C5, np.nan, 62, 62, 40], nan_ok=True)
    assert not before.tops
    np.testing.assert_array_equal(before.lines, leading().lines)


def test_only_the_notes_that_count():
    """Not those that are hardly sure."""
    lead = LD.with_tops(leading(), {"piano": rows((C5, 0, 4, 0.2), (C4, 0, 2, 0.3))}, TIMES, EACH)
    assert lead.lines[2].tolist() == pytest.approx([C4] * 4 + [np.nan] * 4, nan_ok=True)


def test_whether_the_tune_is_finer():
    """If one of those with a top line leads somewhere."""
    heard = {"saxophone": rows((C5, 0, 4)), "piano": rows((C5, 0, 4))}
    assert LD.with_tops(leading(), heard, TIMES, EACH).finer and LD.with_tops(leading((0,) * 6 + (2, 2)), heard, TIMES, EACH).finer
    assert not LD.with_tops(leading((0,) * 6 + (3, 3)), heard, TIMES, EACH).finer and not leading().finer


# --- a song's ------------------------------------------------------------------------------------


@pytest.fixture
def state(plain, monkeypatch):
    """As in `test_score`: the voice leads in the first half and the first instrument in the second, on C4; but who leads is made up
    before the finer notes come in."""
    from hz441.gui import picture_data

    def lead_of(names, _found, everybody, levels):
        who = (np.arange(levels.shape[1]) >= levels.shape[1] // 2).astype(int)
        names = (*names, *LD.SOLOISTS)
        return Lead(names, who, np.full((len(names), len(who)), 60.0), np.stack([levels[everybody.index(name)] for name in names]))

    monkeypatch.setattr(LD, "lead_of", lead_of)
    for module in (TL, picture_data):
        monkeypatch.setattr(module, "who_leads", LD.who_leads)
    return plain


@pytest.fixture
def heard(separate, read, hear):
    """A separated song in whose saxophone Dettato heard C5 over C4."""
    return hear(read(separate("mixed", "saxophone")), saxophone=rows((C5, 0, 60), (C4, 0, 60)))


def series(state, tid, frames=None, **how):
    project, emb = state.project, state.embedding
    ctx = TL.SongContext(tid, emb, lambda _n: emb, project.load_model, project.store, frames=frames, parts=project.parts, **how)
    return TL.song_series("tune", ctx, per_frame=frames is not None)


def notes_in(values):
    return sorted({round(float(v)) for v in values[np.isfinite(values)]})


def test_the_tune_by_beats(state, heard):
    """The singer's as it was, and then the top of the saxophone's; without the finer notes all as it was."""
    s = series(state, heard)
    half = len(s.values) // 2
    assert notes_in(s.values[:half]) == [C4] and notes_in(s.values[half:]) == [C5] and not s.per_frame
    assert notes_in(series(state, heard, finer=False).values) == [C4]


def test_a_song_that_was_not_heard(state, separate, read):
    tid = read(separate("mixed", "saxophone"))
    assert notes_in(series(state, tid).values) == [C4] and not LD.has_tops(state.project.parts, tid)


def test_nobody_known_to_lead(state, separate, hear):
    """Heard by Dettato, but its notes for who leads are not read yet."""
    tid, emb = hear(separate("mixed", "saxophone")), state.embedding
    beats = emb.times[emb.rows(tid)], emb.durations[emb.rows(tid)]
    assert LD.who_leads(state.project.parts, tid, state.project.cfg, *beats, finer=True) is None


def test_which_songs_have_another_tune(state, heard, separate, read, hear):
    """Those that have instruments with a name, and were heard."""
    parts = state.project.parts
    assert LD.has_tops(parts, heard) and not LD.has_tops(parts, hear(read(separate("high"))))
    assert not LD.has_tops(parts, 10 ** 6)


class Frames(dict):
    """An analysis per frame: 50 a second, with these `parts` on a note each."""

    def __init__(self, seconds, **parts):
        self.times, self.song = np.arange(0, seconds, 0.02), {}
        for name, note in parts.items():
            strength = np.zeros((len(self.times), 84), np.float32)
            strength[:, note - 24] = 1
            self |= {f"{name}_notes": strength, f"{name}_pitch": 60 * strength - 60}
        self.groups = self


def test_the_tune_per_frame(state, heard, monkeypatch):
    """The top line needs no analysis; a singer whose frames are not there yet has the line by beats, and then their own."""
    monkeypatch.setattr(TL, "notes_level", lambda _notes: 1.0)
    emb = state.embedding
    seconds = float((emb.times[emb.rows(heard)] + emb.durations[emb.rows(heard)])[-1])
    half = float(emb.times[emb.rows(heard)][(emb.rows(heard).stop - emb.rows(heard).start) // 2])
    for frames, sung in ((Frames(seconds), C4), (Frames(seconds, voice=A4), A4), (Frames(seconds, voice=A4, saxophone=G4), A4)):
        s = series(state, heard, frames)
        assert s.per_frame and len(s.values) == len(s.times) == len(frames.times)
        assert notes_in(s.values[frames.times < half - 0.01]) == [sung] and notes_in(s.values[frames.times > half + 0.01]) == [C5]
    s = series(state, heard, Frames(seconds, voice=A4, saxophone=G4), finer=False)
    assert notes_in(s.values[s.times > half + 0.01]) == [G4]
    assert not series(state, heard, Frames(seconds), finer=False).per_frame


def test_the_notes_begin_where_they_do(state, heard, hear):
    """Per frame a note begins in the middle of a beat; past the last beat there is none."""
    emb = state.embedding
    start = float(emb.times[emb.rows(heard)][-6]) + 0.2
    hear(heard, saxophone=rows((C4, 0, start), (C5, start, 60)))
    frames = Frames(90)
    s = series(state, heard, frames)
    k = int(np.searchsorted(frames.times, start + 0.005))
    assert notes_in(s.values[k - 8:k]) == [C4] and notes_in(s.values[k:k + 8]) == [C5] and np.isnan(s.values[-5:]).all()


def test_where_the_instrument_does_not_play(state, heard, monkeypatch):
    """Per frame too there is a tune only where the part is loud enough."""
    parts = state.project.parts
    levels = parts.instrument_levels(heard).copy()
    levels[:, levels.shape[1] * 3 // 4:] = 0
    monkeypatch.setattr(parts, "instrument_levels", lambda _tid: levels)
    emb, frames = state.embedding, Frames(90)
    end = float((emb.times[emb.rows(heard)] + emb.durations[emb.rows(heard)])[-1])
    s = series(state, heard, frames)
    assert np.isnan(s.values[frames.times > 0.8 * end]).all() and notes_in(s.values[(frames.times > 0.6 * end) & (frames.times < 0.7 * end)]) == [C5]


# --- in Timelines --------------------------------------------------------------------------------


@pytest.fixture
def tuned(state, timelines):
    """The panel with the tune alone."""
    timelines._set_tracks(["tune"])
    timelines._tracks_changed()
    return timelines


def drawn(panel):
    """The notes of the curves drawn."""
    return [notes_in(np.asarray(item.getData()[1], float)) for plot in panel.plots for item in plot.listDataItems() if item.getData()[1] is not None]


def test_the_track(state, heard, tuned):
    """It says whose tune is from Dettato; the tick goes back, and the way to draw less sure notes is not offered."""
    state.set_focus(heard)
    assert drawn(tuned) == [[C4, C5]] and there(tuned.reading) == [True, False]
    assert tuned.info.text().endswith(" · tune of the instruments read by Dettato")
    tuned.reading.finer.click()
    assert drawn(tuned) == [[C4]] and there(tuned.reading) == [True, False] and "Dettato" not in tuned.info.text()


def test_the_tick_only_where_it_does_something(state, heard, tuned, separate, read, hear):
    state.set_focus(read(separate("low", "trumpet")))
    assert there(tuned.reading) == [False, False] and "Dettato" not in tuned.info.text()
    state.set_focus(hear(read(separate("high"))))
    assert there(tuned.reading) == [False, False]
    tuned._add_track("score")
    assert there(tuned.reading) == [True, True]                     # (its score has them)
    tuned._set_tracks(["river"])
    tuned._tracks_changed()
    state.set_focus(heard)
    assert there(tuned.reading) == [False, False] and "Dettato" not in tuned.info.text()


def test_heard_meanwhile(state, separate, read, hear, tuned):
    tid = read(separate("mixed", "saxophone"))
    state.set_focus(tid)
    assert drawn(tuned) == [[C4]]
    hear(tid, saxophone=rows((C5, 0, 60)))
    state.notesHeard.emit()
    assert drawn(tuned) == [[C4, C5]] and there(tuned.reading) == [True, False]


def test_several_songs(state, heard, separate, read, tuned):
    tuned._on_embedding(state.embedding)
    pick(tuned.mode, "songs")
    pick(tuned.source, "tune")
    pick(tuned.display, "overlay")
    other = read(separate("low", "trumpet"))
    state.set_shown([heard, other])
    state.set_focus(heard)
    assert sorted(drawn(tuned)) == [[C4], [C4, C5]] and there(tuned.reading) == [True, False]
    assert tuned.info.text() == "tune of the instruments read by Dettato"
    pick(tuned.source, "chords")                                    # (the tune is still among the tracks of one song)
    assert there(tuned.reading) == [False, False] and "Dettato" not in tuned.info.text()
    pick(tuned.source, "tune")
    state.set_shown([other])
    state.set_focus(other)
    assert there(tuned.reading) == [False, False] and tuned.info.text() == ""


@pytest.mark.parametrize("mixed", [False, True])
def test_a_walk(state, heard, tuned, mixed, monkeypatch):
    """The tick is there if one of its songs has them, and the songs are read again when it is clicked."""
    asked = []
    pieces = [SimpleNamespace(track_id=heard)]
    monkeypatch.setattr(tuned, "_draw_walk", lambda: asked.append(tuned._walk_context(heard).finer))
    monkeypatch.setattr(state, "walk_pieces", pieces)
    monkeypatch.setattr(state, "walk_parts", SimpleNamespace(songs=lambda: [heard]) if mixed else None)
    pick(tuned.mode, "walk")
    tuned._set_tracks(["tune"])
    tuned._tracks_changed()
    assert asked[-1] is True and there(tuned.reading) == [True, False]
    tuned._walk_cache["a song"] = 1
    tuned.reading.finer.click()
    assert asked[-1] is False and not tuned._walk_cache


# --- the portrait of who leads -------------------------------------------------------------------


@pytest.fixture
def portrait(state):
    """The picture and its options, shown as in the panel."""
    from hz441.gui.picture_data import PictureData
    from hz441.gui.picture_options import OptionsRow, PortraitOptions
    from hz441.gui.pictures import LeadPicture

    options = PortraitOptions("portraits")
    picture = LeadPicture(PictureData(state), options)
    picture.row = OptionsRow(options)
    options.refresh("lead", small=False)
    return picture


def test_the_portrait(heard, portrait):
    """Its ribbon goes out to the higher notes; the tick goes back."""
    view, finer = portrait.view(), portrait.options.finer
    assert finer.isHidden()
    portrait.put(view, heard)
    half = len(view.drawn.times) // 2
    out = view.drawn.radius[half:].copy()
    assert not finer.isHidden() and finer.isChecked() and notes_in(view.drawn.lead.tune[half:]) == [C5]
    finer.click()
    assert notes_in(view.drawn.lead.tune) == [C4] and (view.drawn.radius[half:] < out).all() and not finer.isHidden()


def test_the_portraits_tick_only_where_it_does_something(heard, separate, read, portrait):
    view, finer = portrait.view(), portrait.options.finer
    portrait.put(view, read(separate("low", "trumpet")))
    assert finer.isHidden()
    portrait.put(view, heard)
    portrait.options.refresh("sound", small=False)
    assert finer.isHidden()
    portrait.options.refresh("lead", small=False)
    assert not finer.isHidden()
    portrait.forget(view)
    portrait.options.look_again()
    assert finer.isHidden()


def test_the_herbarium(state, separate, read, hear, portrait):
    """There it stands for all the songs of the space, whichever was shown large."""
    options, tid = portrait.options, read(separate("mixed", "saxophone"))
    options.refresh("lead", small=True)
    assert options.finer.isHidden()
    hear(tid, saxophone=rows((C5, 0, 60)))
    make, _ = portrait.thumbnail()
    assert not options.finer.isHidden() and notes_in(make(tid).lead.tune) == [C4, C5]
    options.finer.setChecked(False)
    assert notes_in(portrait.thumbnail()[0](tid).lead.tune) == [C4]


def test_the_scores_leader_is_the_portraits(state, separate, read, hear, portrait):
    """Where an instrument that leads has hardly a finer note for long, nobody leads, in the painted score as in the portrait."""
    tid = read(separate("mixed", "saxophone"))
    late = float(state.embedding.times[state.embedding.rows(tid)][-8])
    hear(tid, saxophone=rows((C5, 0, 1), (C5, late, late + 0.03)), voice=rows((C4, 0, 60)))
    data = portrait.data
    assert [i for *_, i in data.lead(tid).stretches] == [0] and [i for *_, i in data.lead(tid, finer=False).stretches] == [0, 1]
    notes = data.score(tid).score.notes[1]
    assert notes.leads[notes.part == data.score(tid).score.names.index("saxophone")].tolist() == [False, False]
