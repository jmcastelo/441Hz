"""The painted score (M51, step 4): the notes of a song's parts and who leads (`analysis.score`), how they are drawn (`gui.score`),
whose are chosen (`ScoreOptions`), the picture (`score_view`) and the track of Timelines. Each alone, then in its panel."""

import os
import time

import numpy as np
import pytest

from helpers import click_track, ids_by_label, pick
from hz441.analysis import score as SC
from hz441.analysis.comes_back import TUNE
from hz441.analysis.lead import Lead
from hz441.features.fine_notes import STEPS, FineNotes, packed
from hz441.features.part_notes import GROUPS, HITS, STARTS
from hz441.features.pitch import MIDI_LOW
from test_parts import SAMPLE_RATE, PartsStore, load_audio, save_with_instruments

N = 16                  # beats of half a second, in the made-up song
TIMES, LONG = np.arange(N) / 2, np.full(N, 0.5)
C2, C4, E4, G4, C5 = 36, 60, 64, 67, 72
BOTH = ("saxophone", "voice")


def _line(*notes):
    """A part that plays these notes (MIDI, NaN: none), one a beat, over and over."""
    line = np.repeat(np.resize(np.array(notes, float), N), STEPS)
    return FineNotes(np.zeros((len(line), 84), np.float32), line)


def _chords(**share):
    """A part with these notes ("n60") all the time, as shares of its level."""
    notes = np.zeros((N * STEPS, 84), np.float32)
    for name, v in share.items():
        notes[:, int(name[1:]) - MIDI_LOW] = v
    return FineNotes(notes, np.full(len(notes), np.nan))


def _led(who, names=BOTH):
    """Each beat led by one of these names."""
    who = np.array([names.index(name) for name in who])
    return Lead(names, who, np.full((len(names), len(who)), 60.0), np.zeros((len(names), len(who))))


def _score(lead="saxophone", saxophone=-3.0, voice=-3.0, **others):
    """A voice on C4 and E4 by turns, and a saxophone on C5, over a bass on C2; whoever leads does so in the second half, after the
    voice; None: nobody is known to."""
    fine = {"voice": _line(C4, E4), "saxophone": _line(C5), "bass": _line(C2), **others}
    level = {"saxophone": np.full(N, saxophone), "voice": np.full(N, voice), "bass": np.full(N, -16.5)}
    level |= {name: np.full(N, -3.0) for name in others if name not in level}
    return SC.painted_score(fine, level, lead and _led(["voice"] * (N // 2) + [lead] * (N // 2)), TIMES, LONG)


def _of(score, name, a_beat=1):
    """The notes of one part, as (MIDI, start, end)."""
    n = score.notes[a_beat]
    n = n.of(n.part == score.names.index(name))
    return list(zip(n.pitch.tolist(), n.start.tolist(), n.end.tolist()))


# --- which notes there are -----------------------------------------------------------------------


def test_a_line_is_one_note_at_a_time():
    found = SC.line_notes(np.array([C4, np.nan, 24.0]))
    assert np.argwhere(found).tolist() == [[0, C4 - 24], [2, 0]] and found.max() == 1


def test_a_chord():
    """As strong as the root of its share; not what is weak, or weak beside the strongest."""
    share = np.zeros((3, 84), np.float32)
    share[0, [36, 41, 44, 47]] = 1.0, 0.25, 0.14, 0.04           # C4, F4, G♯4, B4
    share[2, [36, 41]] = 0.04, 0.03                              # a moment in which it hardly sounds
    share[1, [36, 41, 44, 47]] = 0.2, 4.0, 0.06, 0.04
    strong = SC.chord_notes(share)
    assert strong[0, [36, 41, 44, 47]].tolist() == [1, 0.5, 0, 0]
    assert strong[1, [36, 41, 44, 47]].tolist() == [0, 1, 0, 0] and not strong[2].any()


def test_the_overtones_of_a_chord_are_no_notes():
    """An octave or a fifth over a stronger note; not the same if they are the stronger ones."""
    share = np.zeros((3, 84), np.float32)
    share[0, [36, 48, 55, 60]] = 1.0, 0.6, 0.5, 0.4              # C4, and what sounds over it
    share[1, [36, 48, 55, 60]] = 0.5, 0.6, 0.55, 0.4             # C5 and G5 of their own
    share[2, [36, 43]] = 1.0, 0.6                                # a fifth above: the two of a chord
    assert [np.flatnonzero(row).tolist() for row in SC.chord_notes(share)] == [[36], [36, 48, 55], [36, 43]]


def test_with_a_step_a_beat():
    """The note a line is on the longest, the first of several; a chord as it is on average."""
    nan = np.nan
    line = np.array([[60, 62, 62, 60], [60, 64, 64, 64], [nan, nan, nan, 67], [nan] * 4, [60, 62, 64, 65]], float)
    notes = np.random.default_rng(0).random((20, 84)).astype(np.float32)
    found = SC.by_beats(FineNotes(notes, line.ravel()))
    assert np.array_equal(found.line, [60, 64, 67, nan, 60], equal_nan=True)
    assert np.allclose(found.notes, notes.reshape(5, 4, 84).mean(axis=1))


def test_a_note_goes_on():
    """While it is there; as strong as it is on average."""
    strength = np.zeros((6, 84))
    strength[1:4, 10], strength[5, 10], strength[2, 11] = [0.2, 0.4, 0.6], 0.5, SC.SHOWN - 0.01
    n = SC.held(strength, np.zeros(6, bool), np.arange(7) * 2.0)
    assert (n.pitch - MIDI_LOW).tolist() == [10, 10] and n.start.tolist() == [2, 10] and n.end.tolist() == [8, 12]
    assert np.allclose(n.strength, [0.4, 0.5]) and not n.leads.any() and len(n) == 2


def test_a_note_is_cut_where_its_part_begins_to_lead():
    strength = np.zeros((6, 84))
    strength[:, 10] = 0.5
    n = SC.held(strength, np.array([0, 0, 1, 1, 1, 0], bool), np.arange(7.0))
    assert n.start.tolist() == [0, 2, 5] and n.end.tolist() == [2, 5, 6] and n.leads.tolist() == [False, True, False]


# --- the score -----------------------------------------------------------------------------------


def test_the_notes_of_a_score():
    """In seconds, from the foot of the river up, by beats and by quarters of one."""
    score = _score()
    assert score.names == ("bass", "saxophone", "voice") and _of(score, "bass") == [(C2, 0, 8)]
    assert _of(score, "voice")[:3] == [(C4, 0, 0.5), (C4, 1, 1.5), (C4, 2, 2.5)] and len(_of(score, "voice", STEPS)) == 16
    fast = np.tile([60.0, 62, 64, 65], N)
    score = _score(voice=-3.0, **{"trumpet": FineNotes(np.zeros((N * STEPS, 84), np.float32), fast)})
    assert len(_of(score, "trumpet")) == 1 and len(_of(score, "trumpet", STEPS)) == N * STEPS
    assert (62, 0.125, 0.25) in _of(score, "trumpet", STEPS)


def test_who_is_read_as_chords():
    """The guitars, the keyboards and a rest whose instruments are not known; of the others the line alone counts."""
    both = _chords(n60=1.0, n64=0.8)
    score = _score(piano=both, rest=both, trumpet=both)
    assert [sorted({p for p, *_ in _of(score, name)}) for name in ("piano", "rest", "trumpet")] == [[C4, E4], [C4, E4], []]


def test_who_leads():
    """The voice and then the saxophone, whose one note is cut there; the bass never."""
    n = _score().notes[1]
    assert [(p, s, e) for p, s, e in _of(_score(), "saxophone")] == [(C5, 0, 4), (C5, 4, 8)]
    leads = {(int(part), float(start)) for part, start in zip(n.part[n.leads], n.start[n.leads])}
    assert {part for part, _ in leads} == {1, 2} and min(s for part, s in leads if part == 1) == 4
    assert max(s for part, s in leads if part == 2) < 4 and not n.leads[n.part == 0].any()


def test_nobody_leads_in_a_rest():
    """Where who leads has no line for the moment."""
    lead = _led(["saxophone"] * N)
    lead.lines[0, 4:8] = np.nan
    score = SC.painted_score({"saxophone": _line(C5)}, {"saxophone": np.zeros(N)}, lead, TIMES, LONG)
    n = score.notes[1]
    assert list(zip(n.start, n.end, n.leads)) == [(0, 2, True), (2, 4, False), (4, 8, True)]


def test_without_a_leader_the_voice_leads():
    n = _score(lead=None).notes[STEPS]
    assert set(n.part[n.leads].tolist()) == {2} and n.leads[n.part == 2].all()


def test_as_strong_as_the_part_is_loud():
    """From nothing where it does not play to 1; what is under `SHOWN` is not there, nor a part that was not measured."""
    score = _score(saxophone=-3.0, voice=np.nan)
    n = score.notes[1]
    assert n.strength[n.part == 1].max() == 1 and n.strength[n.part == 0] == pytest.approx([0.5])
    assert _of(score, "voice") == [] and _of(_score(voice=-29.0), "voice") == [] and _of(_score(voice=-27.0), "voice")
    n = _score(saxophone=np.where(np.arange(N) < 4, np.nan, -3.0)).notes[1]                 # not measured in its first beats
    assert n.strength[n.part == 1].tolist() == [1, 1] and n.start[n.part == 1].tolist() == [2, 4]


def test_in_how_much_of_the_song():
    score = _score(voice=np.where(np.arange(N) < 4, -3.0, -60.0))
    assert score.shares == {"bass": 1, "saxophone": 1, "voice": 0.25, TUNE: 0.75}


def test_some_of_the_notes():
    """Of the parts asked for, and of who leads."""
    score = _score()
    assert set(score.only(["voice"]).notes[1].part) == {2} and set(score.only(["bass", "voice"]).notes[STEPS].part) == {0, 2}
    leaders, more = score.only([TUNE]), score.only([TUNE, "bass"])
    assert all(n.leads.all() and set(n.part) == {1, 2} for n in leaders.notes.values())
    assert _of(leaders, "saxophone") == [(C5, 4, 8)] and _of(more, "bass") == _of(score, "bass")
    assert score.only([]).seconds().tolist() == [0, 0, 0] and leaders.names == score.names and leaders.shares == score.shares


def test_how_long_the_notes_last():
    assert _score().seconds().tolist() == [8, 8, 8]


def test_the_range_of_a_score():
    """A note above and below; two octaves at least, and all there is without notes. A single note far off does not count."""
    assert _score().span() == (C2 - 1, C5 + 2)
    low, high = _score().only(["voice"]).span()
    assert high - low == SC.LEAST and low < C4 and E4 < high and abs((low + high) / 2 - 62.5) <= 1
    assert _score().only([]).span() == (24, 108)
    n = 2000
    line = np.full(n * STEPS, 60.0)
    line[:STEPS] = 100
    long = SC.painted_score({"voice": FineNotes(np.zeros((n * STEPS, 84), np.float32), line)}, {"voice": np.zeros(n)}, None,
                            np.arange(n) / 2, np.full(n, 0.5))
    assert long.span()[1] < 80


# --- a song's ------------------------------------------------------------------------------------


@pytest.fixture
def app():
    """The application, with fresh settings."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    yield app
    QSettings().clear()


@pytest.fixture
def state(app, project, tmp_path, monkeypatch):
    """The songs of the test library, none of them separated. In those whose notes are read (`read`) the voice leads in the first half
    and the first instrument in the second."""
    from hz441.analysis import timeline
    from hz441.gui import picture_data
    from hz441.gui.state import AppState

    def leads(store, tid, _cfg, times, _durations, _finer=False):
        names = ("voice", *(name for name in store.instruments(tid) if name != "left")) if store.exists(tid) else ()
        if len(names) < 2:
            return None
        who = (np.arange(len(times)) >= len(times) // 2).astype(int)
        return Lead(names, who, np.full((len(names), len(times)), 60.0), np.zeros((len(names), len(times))))

    monkeypatch.setattr(timeline, "who_leads", leads)
    monkeypatch.setattr(picture_data, "who_leads", leads)
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path / "parts"))
    state = AppState(project)
    state.load_embedding("all")
    yield state
    state.shutdown()


@pytest.fixture
def ids(state):
    return ids_by_label(state.project, state.embedding)


@pytest.fixture
def separate(state, ids):
    """Separate a song into its parts and these instruments."""
    def separate(label, *names, **how):
        tid = ids[label]
        save_with_instruments(state.project.parts, tid, load_audio(state.project.tracks()[tid].path, SAMPLE_RATE, stereo=True), names, **how)
        return tid

    return separate


LINES = {"voice": C4, "saxophone": C5, "trumpet": G4, "bass": C2}


@pytest.fixture
def read(state):
    """Made-up notes for a separated song: `LINES`, and a chord of C for the rest and the keyboards."""
    def read(tid, silent=()):
        store, rows = state.project.parts, state.embedding.rows(tid)
        n, kept = rows.stop - rows.start, {}
        for part in ("bass", "rest", "voice", *(name for name in store.instruments(tid) if name != "left")):
            notes, line = np.zeros((n * STEPS, 84), np.float32), np.full(n * STEPS, np.nan)
            if part in LINES and part not in silent:
                line[:] = LINES[part]
            elif part not in silent:
                notes[:, [C4 - MIDI_LOW, E4 - MIDI_LOW, G4 - MIDI_LOW]] = 0.8
            kept[f"{part}_fine"], kept[f"{part}_line"] = packed(FineNotes(notes, line))
            kept |= {f"{part}_{group}": np.zeros((n, 84), np.float32) for group in GROUPS}
            kept[f"{part}_{STARTS}"] = np.zeros((n, 12), np.uint8)
        store.save_notes(tid, state.project.cfg.key, kept | {HITS: np.zeros((n, 3, 12), np.float32)})
        return tid

    return read


def _song_score(state, tid):
    rows = state.embedding.rows(tid)
    return SC.song_score(state.project.parts, tid, state.project.cfg, state.embedding.times[rows], state.embedding.durations[rows], None)


def test_the_score_of_a_song(state, ids, separate, read):
    """None before it is separated and read. Its instruments stand for the rest; what is left of them has no notes."""
    assert _song_score(state, ids["mixed"]) is None
    tid = separate("mixed", "saxophone", "piano")
    assert _song_score(state, tid) is None
    score = _song_score(state, read(tid))
    assert score.names == ("bass", "piano", "saxophone", "voice")
    assert [sorted({p for p, *_ in _of(score, name)}) for name in score.names] == [[C2], [C4, E4, G4], [C5], [C4]]
    assert score.notes[1].end.max() == pytest.approx(state.embedding.times[state.embedding.rows(tid)][-1] + 0.5, abs=0.1)


def test_the_series_of_a_track(state, ids, separate, read):
    """With how loud each part is at each beat, as every series has a value a beat; none for a song that is not known."""
    from hz441.analysis.timeline import SongContext, song_series

    def series(tid):
        project, emb = state.project, state.embedding
        ctx = SongContext(tid, emb, lambda _n: emb, project.load_model, project.store, parts=project.parts)
        return song_series("score", ctx), emb.rows(tid).stop - emb.rows(tid).start

    s, n = series(ids["mixed"])
    assert s.kind == "score" and s.score is None and len(s.times) == len(s.values) == n and np.isnan(s.values).all()
    s, n = series(read(separate("mixed", "saxophone")))
    assert s.rows == ["bass", "saxophone", "voice"] and np.allclose(s.values, s.score.level.T) and s.values.shape == (n, 3)


def test_a_song_in_four_parts(state, separate, read):
    """Its instruments not known: the rest as one, and the voice leads."""
    score = _song_score(state, read(separate("mixed")))
    n = score.notes[1]
    assert score.names == ("bass", "rest", "voice") and set(n.part[n.leads].tolist()) == {2} and len(_of(score, "rest")) == 3


# --- its shape -----------------------------------------------------------------------------------


def _shape(score=None, **how):
    from hz441.gui.score import ScoreShape

    return ScoreShape(TIMES, 8.0, score or _score(), **how)


def _boxes(shape, scale=100.0, tall=390.0, start=0.0, end=8.0):
    """[(colour, box), …] in the order they are drawn, of a picture `tall` pixels high, a second `scale` wide."""
    laid = shape.lay_out(scale, 0.0, -tall, tall, start, end)
    return [(colour, box) for colour, boxes, _inside in laid.notes for box in boxes]


def _box(shape, name, **where):
    """The first note of a part."""
    from hz441.gui.part_colours import COLOURS

    return next(box for colour, box in _boxes(shape, **where) if colour.hsvHue() == pytest.approx(COLOURS[name].hsvHue(), abs=6))


def test_where_a_note_is(app):
    """Over its time, as high as its pitch: C2 is the second of the 39 semitones, 10 pixels each."""
    box = _box(_shape(), "bass")
    assert (box.left(), box.right()) == (0, pytest.approx(799)) and box.center().y() == pytest.approx(390 - 15)
    assert _box(_shape(), "voice").center().y() == pytest.approx(390 - 10 * (C4 + 0.5 - 35))


def test_who_leads_is_bright_and_thick_and_on_top(app):
    from hz441.gui.part_colours import COLOURS
    from hz441.gui.score import THICK, THICKER

    boxes = [(c, b) for c, b in _boxes(_shape()) if b.center().y() == pytest.approx(390 - 10 * (C5 + 0.5 - 35))]
    assert [(b.left(), pytest.approx(b.height())) for _, b in boxes] == [(0, 10 * THICK), (400, 10 * THICKER)]
    assert boxes[1][0].name() == COLOURS["saxophone"].name() and boxes[0][0].lightness() < 0.8 * boxes[1][0].lightness()
    heights = [round(b.height(), 3) for _, b in _boxes(_shape())]
    assert heights == sorted(heights)


def test_the_softer_the_dimmer(app):
    def lightness(level, start=0.0):
        return [c.lightness() for c, b in _boxes(_shape(_score(saxophone=level).only(["saxophone"]))) if b.left() == start * 100]

    for start in (0.0, 4.0):                                # behind, and where it leads
        loud, soft, softer = (lightness(level, start)[0] for level in (-3.0, -12.0, -24.0))
        assert loud > soft > softer > 20


def test_quarters_where_there_is_room(app):
    """12 pixels a beat."""
    line = FineNotes(np.zeros((N * STEPS, 84), np.float32), np.tile([60.0, 62, 64, 65], N))
    shape = _shape(_score(voice=-3.0, trumpet=line).only(["trumpet"]))
    assert len(_boxes(shape, scale=23.9)) == 1 and len(_boxes(shape, scale=24.0)) == N * STEPS


def test_a_gap_between_two_notes(app):
    """A pixel, or a quarter of a short one; but none is thinner than a pixel."""
    shape = _shape(_score().only(["voice"]))
    assert sorted({round(b.width(), 2) for _, b in _boxes(shape, scale=100)}) == [49]
    assert {round(b.width(), 2) for _, b in _boxes(shape, scale=5)} == {1.88} and {b.width() for _, b in _boxes(shape, scale=1)} == {1}


def test_only_what_is_in_sight(app):
    """Of the time, and of the heights."""
    assert len(_boxes(_shape(_score().only(["voice"])), start=2.1, end=3.9)) == 4
    assert len(_boxes(_shape(_score(), span=(50, 70)))) == len(_boxes(_shape(_score().only(["voice"]))))


def test_a_line_at_each_c(app):
    shape = _shape()
    laid = shape.lay_out(100.0, 0.0, -390.0, 390.0, 1.0, 8.0)
    assert shape.octaves() == [36, 48, 60, 72] and [name for name, _ in laid.octaves] == ["C2", "C3", "C4", "C5"]
    assert laid.octaves[2][1] == pytest.approx(390 - 250) and (laid.left, laid.right) == (100, 800)


def _painted(shape, w=800, h=390):
    from PySide6.QtGui import QImage, QPainter

    from hz441.gui.part_colours import GROUND

    image = QImage(w, h, QImage.Format.Format_RGB32)
    image.fill(GROUND)
    p = QPainter(image)
    shape.paint(p, shape.lay_out(w / 8, 0.0, -h, h, 0.0, 8.0))
    p.end()
    return image


@pytest.mark.parametrize("tall", [390, 60])
def test_painted(app, tall):
    """In the colours of the parts, large and small, with a faint line at each C."""
    from hz441.gui.part_colours import COLOURS, GROUND

    image = _painted(_shape(), h=tall)

    def at(seconds, pitch):
        return image.pixelColor(int(seconds * 100), int(tall * (1 - (pitch + 0.5 - 35) / 39)))

    assert at(6.2, C5).name() == COLOURS["saxophone"].name() and at(6.2, 66).name() == GROUND.name()
    assert abs(at(1.2, C5).hsvHue() - COLOURS["saxophone"].hsvHue()) <= 6 and at(1.2, C5).lightness() < at(6.2, C5).lightness()
    assert GROUND.lightness() < max(image.pixelColor(300, y).lightness() for y in range(round(tall * 26 / 39) - 1, round(tall * 26 / 39) + 2)) < 60


def test_the_names_of_the_cs(app):
    """In a small picture, which has no axis."""
    bare, named = _painted(_shape()), _painted(_shape(named=True))
    differ = [(x, y) for x in range(0, 60) for y in range(390) if bare.pixelColor(x, y) != named.pixelColor(x, y)]
    assert differ and max(x for x, _ in differ) < 40 and bare.copy(60, 0, 740, 390) == named.copy(60, 0, 740, 390)


def test_what_is_said_of_a_note(app):
    """Whose, which and how loud, on it or a semitone beside, whether it leads; nothing elsewhere."""
    shape = _shape()

    def said(x, pitch):
        return shape.describe(x, shape.height(pitch), 0.01)

    assert said(6.2, C5 + 0.5) == "Saxophone, C5, −3 dB, leads" and said(1.2, C5 + 0.5) == "Saxophone, C5, −3 dB"
    assert said(0.2, C4 + 1.4) == "Voice, C4, −3 dB, leads" and said(0.2, C4 + 2.4) == "" == said(0.7, C4 + 0.5)
    assert said(0.2, C2 + 0.5) == "Bass, C2, −16 dB"
    shape = _shape(_score(saxophone=np.linspace(-3.0, -18.0, N)))
    assert said(0.2, C5 + 0.5) == "Saxophone, C5, −3 dB" and said(7.9, C5 + 0.5) == "Saxophone, C5, −18 dB, leads"


def test_who_leads_is_said_first(app):
    """Of two on the same note; but the nearest of two notes."""
    shape = _shape(_score(saxophone=-3.0, trumpet=_line(C4), organ=_chords(n61=1.0)))
    assert shape.describe(0.2, shape.height(C4 + 0.5), 0.01).startswith("Voice, C4")
    assert shape.describe(0.2, shape.height(C4 + 1.5), 0.01).startswith("Organ, C♯4")


# --- what a picture is given ---------------------------------------------------------------------


def test_the_score_for_a_picture(state, ids, separate, read):
    """With the range of every song, and why there is none."""
    from hz441.gui.picture_data import NO_SONG, NOT_SEPARATED, PARTS_NOT_READ, PictureData

    data = PictureData(state)
    assert data.score(-1) is None and data.why_no_score(-1) == NO_SONG
    assert data.score(ids["mixed"]) is None and data.why_no_score(ids["mixed"]) == NOT_SEPARATED
    tid = separate("mixed", "saxophone")
    assert data.score(tid) is None and data.why_no_score(tid) == PARTS_NOT_READ
    read(tid)
    shape = data.score(tid)
    assert (shape.low, shape.high) == (24, 96) and shape.named and shape.score.names == ("bass", "saxophone", "voice")
    n = shape.score.notes[1]
    assert set(n.part[n.leads].tolist()) == {1, 2} and shape.edges[-1] == pytest.approx(n.end.max())


def test_notes_by_beats_alone_are_not_enough(state, separate, read):
    """Of a song that was read before its notes were kept by quarters of a beat."""
    from hz441.gui.picture_data import PARTS_NOT_READ, PictureData

    tid, store, key = read(separate("mixed", "saxophone")), state.project.parts, state.project.cfg.key
    store.save_notes(tid, key, {name: v for name, v in store.notes(tid, key).items() if not name.endswith(("fine", "line"))})
    data = PictureData(state)
    assert data.score(tid) is None and data.why_no_score(tid) == PARTS_NOT_READ


def test_the_score_of_one(state, separate, read):
    """Of who leads, or of one part; why there is none of it."""
    from hz441.gui.picture_data import NO_LEADER, TOO_LITTLE, PictureData

    data, tid = PictureData(state), read(separate("mixed", "saxophone"), silent=("bass",))
    leading, voice = (data.score(tid, of).score.notes[1] for of in (TUNE, "voice"))
    assert leading.leads.all() and set(leading.part.tolist()) == {1, 2} and set(voice.part.tolist()) == {2}
    assert data.score(tid, "bass") is None and data.why_no_score(tid, "bass") == "Bass: no notes in this song"
    assert data.score(tid, "piano") is None and data.why_no_score(tid, "piano") == "Piano: no notes in this song"
    read(tid, silent=("bass", "saxophone", "voice"))
    assert data.score(tid) is None and data.why_no_score(tid) == TOO_LITTLE and data.why_no_score(tid, TUNE) == NO_LEADER


def test_a_damaged_song_has_none(state, separate, read, monkeypatch):
    from hz441.gui.picture_data import PictureData

    tid = read(separate("mixed", "saxophone"))
    monkeypatch.setattr(state.project.parts, "levels", lambda _tid: (_ for _ in ()).throw(OSError("gone")))
    assert PictureData(state).score(tid) is None


# --- the options and the picture -----------------------------------------------------------------


@pytest.fixture
def options(app):
    from hz441.gui.picture_options import ScoreOptions

    return ScoreOptions("side")


def test_whose_notes(options):
    """Every part at first; told, and remembered in its place. The drums have none."""
    from hz441.gui.picture_data import EVERY
    from hz441.gui.picture_options import ScoreOptions

    told = []
    options.changed.connect(lambda *_a: told.append(options.of()))
    assert options.of() == EVERY and options.of_box.findData("drums") < 0
    assert [options.of_box.itemText(i) for i in range(3)] == ["Every part", "Who leads", "Voice"]
    pick(options.of_box, "piano")
    pick(options.of_box, TUNE)
    assert told == ["piano", TUNE] and ScoreOptions("side").of() == TUNE and ScoreOptions("elsewhere").of() == EVERY


@pytest.fixture
def picture(state, options):
    from hz441.gui.picture_data import PictureData
    from hz441.gui.picture_options import NoteReading, OptionsRow
    from hz441.gui.score_view import ScorePicture

    picture = ScorePicture(PictureData(state), options, NoteReading("side"))
    picture.row = OptionsRow(picture.reading)
    return picture


def test_songs_in_the_picture(state, ids, separate, read, picture):
    """Each in a view of its own, and a legend with everybody in any, from the top down."""
    one, two = read(separate("mixed", "saxophone")), read(separate("high", "piano"))
    views = [picture.view() for _ in range(3)]
    assert not picture.key().patches
    for view, tid in zip(views, (one, two, ids["low"])):
        picture.put(view, tid)
    assert [(v.track_id, v.title) for v in views[:2]] == [(tid, state.label(tid)) for tid in (one, two)]
    assert views[2].drawn is None and "not been separated" in views[2].message
    assert [name for name, _ in picture.key().patches] == ["Voice", "Saxophone", "Piano", "Bass"]
    assert "height: the note, from C1 to C7" in picture.key().same


def test_the_option_of_the_picture(separate, read, options, picture):
    """Drawn again, with the legend of who is there."""
    view = picture.view()
    picture.put(view, read(separate("mixed", "saxophone")))
    pick(options.of_box, TUNE)
    assert view.drawn.score.notes[1].leads.all() and [name for name, _ in picture.key().patches] == ["Voice", "Saxophone"]
    pick(options.of_box, "piano")
    assert view.drawn is None and view.message == "Piano: no notes in this song"


@pytest.mark.parametrize("told", ["partsChanged", "partNotesRead"])
def test_a_song_read_meanwhile(state, ids, separate, read, picture, told):
    view = picture.view()
    picture.put(view, ids["mixed"])
    assert view.drawn is None
    read(separate("mixed", "saxophone"))
    getattr(state, told).emit()
    assert view.drawn.score.names == ("bass", "saxophone", "voice")


def test_in_a_view(app, separate, read, picture):
    """The mouse and the clicks are those of `ShapeView`, over this shape."""
    view = picture.view()
    view.resize(500, 300)
    picture.put(view, read(separate("mixed", "saxophone")))
    place = view._place(500, 300)
    x, y = place.left() + 0.1 * place.width(), place.bottom() - view.drawn.height(C4 + 0.5) * place.height()
    assert view.text_under(x, y, view.beat_under(x, y)).splitlines()[1].startswith("Voice, C4, −")
    assert not view.grab().isNull()


# --- in the panels -------------------------------------------------------------------------------


@pytest.fixture
def timelines(app, state):
    """The panel with the preset *Painted score*."""
    import shiboken6

    from hz441.gui.timelines_panel import TimelinesPanel

    panel = TimelinesPanel(state)
    panel.resize(1000, 700)
    panel.preset.setCurrentIndex(panel.preset.findData("Painted score"))
    panel._preset_chosen(0)
    panel.show()
    yield panel
    panel.close()
    shiboken6.delete(panel)


def _notes(panel):
    return [i.toPlainText() for p in panel.plots for i in p.items if hasattr(i, "toPlainText")]


def _drawn(panel):
    """Whose notes are drawn."""
    score = panel._shapes["score"].drawn.score
    return {name for name, long in zip(score.names, score.seconds()) if long > 0}


def test_the_track(app, state, ids, separate, read, timelines):
    """Drawn, named and told, once the song is separated and read."""
    state.set_focus(ids["mixed"])
    assert timelines.keys() == ["score", "chords", "form"]
    assert _notes(timelines)[0].startswith("not separated")
    tid = separate("mixed", "saxophone")
    state.partsChanged.emit()
    assert any("not been read" in t for t in _notes(timelines)) and not timelines._shapes
    read(tid)
    state.partNotesRead.emit()
    assert _drawn(timelines) == {"voice", "saxophone", "bass"} and not any("read" in t for t in _notes(timelines))
    beside = timelines.glw.getItem(0, 0).text
    assert [beside.index(name) for name in ("Painted score", "Voice", "Saxophone", "Bass")] == sorted(
        beside.index(name) for name in ("Painted score", "Voice", "Saxophone", "Bass"))
    app.processEvents()
    shape = timelines._shapes["score"].drawn
    assert "Voice, C4, −" in timelines._describe_x(1.0, shape.height(C4 + 0.5), "score")
    assert "C4" not in timelines._describe_x(1.0, shape.height(C4 + 0.5), "form")


def test_the_track_alone(state, ids, separate, read, timelines):
    """Without another track that changes when a song is separated."""
    timelines._set_tracks(["score"])
    state.set_focus(ids["mixed"])
    read(separate("mixed", "saxophone"))
    state.partsChanged.emit()
    assert _drawn(timelines) == {"voice", "saxophone", "bass"}


def test_the_axis_names_every_c(state, separate, read, timelines):
    """At their heights; every other one first, for a low track."""
    state.set_focus(read(separate("mixed", "saxophone")))
    shape = timelines._shapes["score"].drawn
    first, more = timelines.plots[0].getAxis("left")._tickLevels
    assert [name for _, name in first] == ["C3", "C5"] and [name for _, name in more] == ["C2", "C4"]
    assert dict((name, at) for at, name in first)["C5"] == shape.height(C5)


def test_quarters_when_zoomed_in(app, state, separate, read, timelines, monkeypatch):
    """Drawn, and under the mouse."""
    state.set_focus(read(separate("mixed", "saxophone")))
    item = timelines._shapes["score"]
    app.processEvents()
    room = 1000 * item.drawn.beat / item.drawn.edges[-1]
    assert room > 12 and item.drawn.steps(item.pixel()) == STEPS
    monkeypatch.setattr(item.drawn, "describe", lambda _x, _y, pixel: str(item.drawn.steps(pixel)))
    assert item.describe(1.0, 0.5) == str(STEPS)
    timelines.resize(420, 700)
    app.processEvents()
    assert item.drawn.steps(item.pixel()) == 1


def test_a_click_plays(app, state, separate, read, timelines):
    """A click of the mouse on the notes themselves, with the whole song in sight and zoomed in."""
    tid, asked = read(separate("mixed", "saxophone")), []
    state.seekRequested.connect(lambda *it: asked.append(it))
    state.set_focus(tid)
    app.processEvents()
    click_track(timelines, 0, 6.0)
    timelines.plots[0].setXRange(4.0, 9.0, padding=0)
    app.processEvents()
    click_track(timelines, 0, 8.0)
    assert asked == [(tid, pytest.approx(6.0, abs=0.1)), (tid, pytest.approx(8.0, abs=0.02))]


def test_laid_out_once_for_a_place(app, state, separate, read, timelines):
    """Not again for the playhead, which repaints it; but when zoomed."""
    state.set_focus(read(separate("mixed", "saxophone")))
    item = timelines._shapes["score"]
    timelines.grab()
    first = item.laid
    timelines._move_playhead(3.0)
    timelines.grab()
    assert first is not None and item.laid is first
    timelines.plots[0].setXRange(4.0, 9.0, padding=0)
    timelines.grab()
    assert item.laid is not first and item.laid.right - item.laid.left == pytest.approx(first.right - first.left, rel=0.05)


def test_choosing_whose_notes(state, separate, read, timelines):
    """By their ticks, with how much of the song each has a note in; the choice stays for the next song."""
    one, two = read(separate("mixed", "saxophone")), read(separate("high", "piano"))
    state.set_focus(one)
    ticks = timelines.notes_of
    assert not ticks.isHidden() and ticks.tune.text() == "Who leads 100 %" and ticks.boxes["voice"].text() == "Voice 100 %"
    assert "has a note in 100 % of the song" in ticks.boxes["bass"].toolTip() and ticks.boxes["piano"].isHidden()
    ticks.boxes["bass"].click()
    assert _drawn(timelines) == {"voice", "saxophone"}
    ticks.tune.click()
    ticks.boxes["voice"].click()
    ticks.boxes["saxophone"].click()
    score = timelines._shapes["score"].drawn.score
    assert ticks.ticked() == [TUNE] and score.notes[1].leads.all() and _drawn(timelines) == {"voice", "saxophone"}
    assert "Bass" not in timelines.glw.getItem(0, 0).text
    state.set_focus(two)
    assert ticks.ticked() == [TUNE] and _drawn(timelines) == {"voice", "piano"} and not ticks.boxes["piano"].isHidden()


def test_a_part_without_notes_has_no_tick(state, separate, read, timelines):
    state.set_focus(read(separate("mixed", "saxophone"), silent=("bass",)))
    assert timelines.notes_of.boxes["bass"].isHidden() and not timelines.notes_of.boxes["saxophone"].isHidden()


def test_nothing_to_draw(state, separate, read, timelines):
    """It is told, and there is a way back."""
    tid = read(separate("mixed", "saxophone"))
    state.set_focus(tid)
    ticks = timelines.notes_of
    ticks.all.click()
    assert _notes(timelines)[0] == "No part is ticked" and not timelines._shapes and not ticks.isHidden()
    ticks.all.click()
    assert _drawn(timelines) == {"voice", "saxophone", "bass"}
    read(tid, silent=("voice", "saxophone", "bass"))
    state.partNotesRead.emit()
    assert _notes(timelines)[0] == "No notes were found in its parts" and ticks.boxes["voice"].isHidden()


def test_the_ticks_only_with_the_track(state, separate, read, timelines):
    state.set_focus(read(separate("mixed", "saxophone")))
    timelines._set_tracks(["river"])
    timelines._tracks_changed()
    assert timelines.notes_of.isHidden()
    timelines._add_track("score")
    assert not timelines.notes_of.isHidden() and "score" in timelines._shapes
    pick(timelines.mode, "songs")
    assert timelines.notes_of.isHidden()


def test_smoothing_leaves_the_score(state, separate, read, timelines):
    state.set_focus(read(separate("mixed", "saxophone")))
    before = timelines._shapes["score"].drawn.score.notes[1]
    timelines.smoothing.setValue(4.0)
    after = timelines._shapes["score"].drawn.score.notes[1]
    assert np.array_equal(before.start, after.start) and np.array_equal(before.strength, after.strength)


def test_a_walk_has_none(state, separate, read, timelines):
    """It is not offered, and a track that is there says so."""
    from hz441.shadow import Piece

    tid = read(separate("mixed", "saxophone"))
    state.walk_pieces = [Piece(0.0, 6.0, tid, 0.0, 0.0, 0.0), Piece(6.0, 6.0, tid, 12.0, 0.0, 0.0)]

    def offered():
        timelines._fill_add_menu()
        return {a.text() for group in timelines.add_menu.actions() for a in group.menu().actions()}

    timelines._set_tracks(["form"])
    assert "Painted score (separated songs)" in offered()
    pick(timelines.mode, "walk")
    assert "River" in offered() and "Painted score (separated songs)" not in offered()
    timelines._set_tracks(["score", "river"])
    timelines._draw()
    assert "of one song only" in " ".join(_notes(timelines)) and list(timelines._shapes) == ["river"]


def test_side_by_side(app, state, separate, read):
    """Beside other pictures, with its option."""
    from hz441.gui.side_by_side import SideBySidePanel

    songs = [read(separate("mixed", "saxophone")), read(separate("high", "piano"))]
    panel = SideBySidePanel(state)
    try:
        assert list(panel.pictures)[-1] == "score"
        panel.options.pictures.choose(["score"])
        state.set_shown(songs)
        panel.resize(900, 600)
        panel.show()

        def filled():
            until = time.monotonic() + 20
            while time.monotonic() < until and not panel.views.full():
                app.processEvents()
            assert panel.views.full()

        filled()
        views = [panel.views.views[tid, "score"] for tid in songs]
        assert ["piano" in v.drawn.score.names for v in views] == [False, True] and views[0].drawn.high == views[1].drawn.high
        pick(panel.how.score.of_box, "saxophone")
        filled()
        assert views[0].drawn is not None and views[1].drawn is None and "no notes" in views[1].message
        assert [name for name, _ in panel.heads["score"].view.key.patches] == ["Saxophone"]
        panel._open("score")
    finally:
        panel.form.close()
        panel.close()
