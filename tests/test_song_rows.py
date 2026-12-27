"""The pictures of a band of several songs under each other (Timelines, *One track, several songs*): a shape over another axis
(`SongShape.placed`), *Who plays* as a shape, the row of a song (`song_rows`), and all of it in the panel."""

import time

import numpy as np
import pytest

import test_score
from helpers import click_track, pick
from hz441.analysis import turns as Q
from test_gui_river import _shape as river_shape

app, state, ids, separate, read = (getattr(test_score, name) for name in ("app", "state", "ids", "separate", "read"))


def written(shape, tall=390):
    """The texts in the picture of a shape, 400 pixels wide."""
    from PySide6.QtGui import QImage, QPainter

    image, texts = QImage(400, tall, QImage.Format.Format_RGB32), []

    class Painter(QPainter):
        def drawText(self, *args):
            texts.append(args[-1])

    p = Painter(image)
    start, end = shape.edges[[0, -1]].tolist()
    shape.paint(p, shape.lay_out(400 / (end - start), -start * 400 / (end - start), -float(tall), float(tall), start, end))
    p.end()
    return texts


def percent(seconds):
    return lambda t: np.asarray(t) / seconds * 100


def partly(t):
    """As an alignment: nothing before 30 s or after 90 s, the ten seconds from 50 on at one moment, and twice as fast after them."""
    t = np.asarray(t, np.float64)
    x = np.interp(t, [30, 50, 60, 90], [100, 120, 120, 135])
    return np.where((t < 30) | (t > 90), np.nan, x)


# --- a shape over another axis -------------------------------------------------------------------


def test_a_river_over_another_axis(app):
    """The same picture: 120 s are 100 %."""
    river = river_shape()
    placed = river.placed(percent(120))
    assert placed.edges[[0, -1]] == pytest.approx([0, 100]) and placed.beat == pytest.approx(0.5 / 1.2)
    at = np.array([10.0, 59.0, 61.0, 100.0])
    assert placed.banks(at / 1.2, 0.1 / 1.2) == pytest.approx(river.banks(at, 0.1), abs=1e-6)
    assert placed.describe(30 / 1.2, 0.5, 0.1).startswith("Saxophone, 0 dB") and river.edges[-1] == 120     # (the first is as it was)


def test_a_river_where_a_song_matches(app):
    """Only the stretch that has a place, at its place; the saxophone gives way to the trumpet where it is by then."""
    river = river_shape()
    placed = river.placed(partly)
    assert placed.edges[[0, -1]] == pytest.approx([100, 135]) and len(placed.width) == 120
    assert placed.describe(99.0, 0.5, 0.1) == placed.describe(136.0, 0.5, 0.1) == ""
    assert "Saxophone" in placed.describe(110.0, 0.5, 0.1) and "Trumpet" in placed.describe(130.0, 0.5, 0.1)
    assert placed.full == river.full                # (as wide as in the whole song)


def test_most_beats_at_one_moment(app):
    """An alignment may leave most beats without a length: they are drawn all the same."""
    placed = river_shape().placed(lambda t: np.maximum(np.asarray(t) - 100, 0))
    assert np.median(np.diff(placed.edges)) == 0 and placed.beat > 0
    laid = placed.lay_out(10.0, 0.0, -100.0, 100.0, 0.0, 20.0)
    assert {name for name, _ in laid.streams} >= {"trumpet"} and np.isfinite(placed.banks(np.linspace(0, 20, 50), 0.1)).all()


@pytest.mark.parametrize("to_x", [lambda t: np.full(len(t), np.nan), lambda t: np.zeros(len(t))])
def test_nothing_of_it_there(app, to_x):
    assert river_shape().placed(to_x) is None


def test_a_score_over_another_axis(app):
    """Its notes begin and end where their beats do, and those outside are gone."""
    shape = test_score._shape()
    whole = shape.score.notes[1]
    placed = shape.placed(percent(8))
    assert placed.score.notes[1].start == pytest.approx(whole.start * 12.5) and placed.score.notes[1].end == pytest.approx(whole.end * 12.5)
    part = shape.placed(lambda t: np.where(np.asarray(t) < 2, np.nan, np.asarray(t) + 10.0))
    notes = part.score.notes[1]
    assert notes.start.min() == 12 and notes.end.max() == 18 and (notes.end > notes.start).all()
    assert part.score.level.shape[1] == (test_score.TIMES >= 2).sum() and shape.score.notes[1] is whole


def test_what_is_said_of_a_note_there(app):
    """The level is that of its beat, wherever that is now."""
    shape = test_score._shape()
    i = int(np.argmax(shape.score.notes[1].leads))
    note = shape.score.notes[1]
    x, y = float(note.start[i]) + 0.5, shape.height(note.pitch[i] + 0.5)
    said = shape.describe(x, y, 0.01)
    assert said and shape.placed(lambda t: np.asarray(t) * 2 + 7).describe(2 * x + 7, y, 0.02) == said


def test_question_and_answer_over_another_axis(app):
    """Its brightness goes along, and whether its turns are clear is of the whole song."""
    from hz441.gui.talk import NOTHING_CLEAR, TalkShape

    turns = np.r_[np.full(20, 0.9), np.full(100, -0.5)]
    talk = Q.Talk(Q.Sides(("voice",), ("piano",)), turns)
    shape = TalkShape(np.arange(120.0), np.ones((120, 2)), 120.0, talk)
    late = shape.placed(lambda t: np.where(np.asarray(t) < 60, np.nan, t))
    assert len(late.bright) == len(late.talk.turns) == 60 and late.bright == pytest.approx(shape.bright[60:])
    assert late.clear == shape.clear == talk.clear and not late.talk.clear
    assert NOTHING_CLEAR not in written(late) and NOTHING_CLEAR in written(TalkShape(np.arange(120.0), np.ones((120, 2)), 120.0, Q.Talk(talk.sides, 0 * turns)))
    assert "not taking turns" in late.describe(70.5, 0.6, 0.1) and "not" not in shape.placed(percent(120)).describe(5.0, 0.6, 0.1)


# --- who plays, as a shape -----------------------------------------------------------------------


@pytest.fixture
def who(app):
    """Two beats a second for 60 s: the drums all the time, the voice in the second half."""
    from hz441.gui.who_shape import WhoShape

    level = np.full((120, 2), -60.0)
    level[:, 0], level[60:, 1] = -20.0, 0.0
    return WhoShape(np.arange(120) / 2, 60.0, level, ["drums", "voice"])


def test_a_lane_for_each(who):
    """The first at the foot, each in its colour, as bright as it is loud."""
    from hz441.gui.part_colours import COLOURS

    laid = who.lay_out(10.0, 5.0, -80.0, 100.0, 0.0, 60.0)
    assert laid.place.getRect() == (5, 20, 600, 80) and (laid.image.width(), laid.image.height()) == (600, 2)
    colour = lambda x, lane: laid.image.pixelColor(x, lane)
    assert colour(500, 0) == COLOURS["voice"] and colour(299, 0) == colour(0, 0) != colour(300, 0)
    assert colour(0, 1) == colour(599, 1) and colour(0, 1).lightness() < COLOURS["drums"].lightness()


def test_only_what_is_in_sight_of_who_plays(who):
    laid = who.lay_out(100.0, 0.0, -80.0, 80.0, 29.0, 31.0)
    assert laid.place.left() == 2900 and laid.image.width() == 200
    assert laid.image.pixelColor(99, 0) != laid.image.pixelColor(100, 0)


def test_what_is_said_of_a_lane(who):
    assert who.describe(40.0, 0.9, 0.1) == "Voice, 0 dB" and who.describe(10.0, 0.9, 0.1) == "Voice, not playing"
    assert who.describe(10.0, 0.1, 0.1) == "Drums, −20 dB" and who.describe(60.0, 0.1, 0.1) == who.describe(10.0, 1.0, 0.1) == ""
    assert who.placed(percent(60)).describe(60.0, 0.9, 0.1) == "Voice, 0 dB"


# --- the rows ------------------------------------------------------------------------------------


def test_a_row_has_its_foot_below(who):
    """In a chart whose rows go down; what is between two rows is nobody's."""
    from hz441.gui.song_rows import GAP, RowItem

    item = RowItem(who, 2)
    box = item.mapRectToParent(item.boundingRect())
    assert (box.top(), box.bottom()) == pytest.approx((2 + GAP / 2, 3 - GAP / 2))
    assert item.said(40.0, 2.2).startswith("Voice") and item.said(40.0, 2.8).startswith("Drums")
    assert item.said(40.0, 2.01) == item.said(40.0, 2.99) == ""


def test_one_range_for_all_scores(app):
    """The lowest note of one and the highest of the other."""
    from types import SimpleNamespace

    from hz441.gui.song_rows import one_span

    series = [SimpleNamespace(score=SimpleNamespace(span=lambda span=span: span)) for span in ((40, 70), (50, 90))]
    assert one_span(series) == (40, 90) and one_span(series[:1]) == (40, 70)


def test_the_colours_beside_the_songs(app):
    """From the voice down to the drums, whatever their order here."""
    from hz441.gui.part_colours import COLOURS
    from hz441.gui.song_rows import colours_text

    text = colours_text({"drums", "voice", "piano"})
    assert text.index("Voice") < text.index("Piano") < text.index("Drums") and "Bass" not in text
    assert COLOURS["piano"].name() in text


@pytest.mark.parametrize("tall, named", [(390, ["C2", "C3", "C4", "C5"]), (40, ["C2", "C4"])])
def test_as_many_cs_as_there_is_room_for(app, tall, named):
    """In a low row their names would lie one on another."""
    from hz441.gui.score import ScoreShape

    assert written(ScoreShape(test_score.TIMES, 8.0, test_score._score(), (36, 84), named=True), tall) == named


# --- in the panel --------------------------------------------------------------------------------


@pytest.fixture
def panel(app, state):
    """One track, several songs, with none checked yet."""
    import shiboken6

    from hz441.gui.timelines_panel import TimelinesPanel

    panel = TimelinesPanel(state)
    panel.resize(1000, 700)
    panel._on_embedding(state.embedding)            # (as in the window, which has its panels before a space)
    pick(panel.mode, "songs")
    panel.show()
    yield panel
    panel.close()
    shiboken6.delete(panel)


@pytest.fixture
def two(state, separate, read, ids):
    """Two songs with other instruments, checked, the first in focus."""
    tids = [read(separate("mixed", "saxophone")), read(separate("low", "trumpet", "piano"))]
    state.set_shown(tids)
    state.set_focus(tids[0])
    return tids


@pytest.fixture
def answering(state, two):
    """Sides for question and answer in both: in these songs everybody plays all the time, so none are proposed."""
    for tid in two:
        state.set_sides(tid, Q.Sides(("voice",), ("bass",)))


def notes(panel):
    return [item.toPlainText() for item in panel.plots[0].items if hasattr(item, "toPlainText")]


def beside(panel):
    """The text beside the rows: the colours."""
    return panel.glw.getItem(0, 2).text


def middle(panel, tid, height=0.5):
    """The height in the chart of a place in the row of a song (0–1 from its foot)."""
    from PySide6.QtCore import QPointF

    return panel._shapes[tid].mapToParent(QPointF(0, height)).y()


@pytest.mark.parametrize("key, kind, those", [
    ("parts", "WhoShape", ("Voice", "Saxophone", "Trumpet", "Piano", "What is left", "Bass", "Drums")),
    ("river", "RiverShape", ("Voice", "Saxophone", "Trumpet", "Piano", "What is left", "Bass", "Drums")),
    ("shares", "RiverShape", ("Voice", "Saxophone", "Trumpet", "Piano", "What is left", "Bass", "Drums")),
    ("talk", "TalkShape", ("Voice", "Bass")),
    ("score", "ScoreShape", ("Voice", "Saxophone", "Trumpet", "Piano", "Bass"))])
def test_a_picture_for_each_song(app, state, two, answering, panel, key, kind, those):
    """Its own instruments in its row, one under the other in the order of the songs, and the colours of all of them beside."""
    pick(panel.source, key)
    app.processEvents()
    assert panel._rows == two and set(panel._shapes) == set(two) and len(panel.plots) == 1
    assert {type(item.drawn).__name__ for item in panel._shapes.values()} == {kind}
    assert middle(panel, two[0]) == pytest.approx(0.5) and middle(panel, two[1]) == pytest.approx(1.5)
    assert all(item.laid is not None for item in panel._shapes.values())            # drawn
    text = beside(panel)
    assert [name for name in those if name not in text] == [] and "The rest" not in text
    assert [name for _at, name in panel.plots[0].getAxis("left")._tickLevels[0]] == [state.label(t) for t in two]


def test_the_shares_fill_the_row(app, two, panel):
    pick(panel.source, "shares")
    assert all(item.drawn.shares for item in panel._shapes.values())
    pick(panel.source, "river")
    assert not any(item.drawn.shares for item in panel._shapes.values())


def test_every_picture_is_in_the_list(panel):
    """And the form, which the list lacked."""
    offered = {panel.source.itemData(i): panel.source.itemText(i) for i in range(panel.source.count())}
    assert [offered.get(key) for key in ("parts", "river", "shares", "talk", "score", "form")] == [
        "Who plays", "River", "Shares", "Question and answer", "Painted score", "Form"]


def test_the_choice_is_kept(app, state, two, panel):
    """For the next start."""
    from hz441.gui.timelines_panel import TimelinesPanel

    pick(panel.source, "river")
    again = TimelinesPanel(state)
    again._on_embedding(state.embedding)
    assert again.source.currentData() == "river" and set(again._shapes) == set(two)
    again.close()


def test_a_song_without_parts(state, ids, two, answering, panel):
    """Its row says why it is empty, and the others are drawn."""
    state.set_shown([*two, ids["high"]])
    for key in ("river", "parts", "talk", "score"):
        pick(panel.source, key)
        assert set(panel._shapes) == set(two) and [text for text in notes(panel) if text.startswith("not separated")]
    assert panel._rows == [*two, ids["high"]]


def test_none_of_them_separated(state, ids, panel):
    state.set_shown([ids["high"], ids["low"]])
    for key in ("river", "score"):
        pick(panel.source, key)
        assert panel._shapes == {} and len(notes(panel)) == 2


def test_separated_meanwhile(state, ids, separate, two, panel):
    pick(panel.source, "river")
    state.set_shown([*two, ids["high"]])
    separate("high", "trumpet")
    state.partsChanged.emit()
    assert set(panel._shapes) == {*two, ids["high"]} and notes(panel) == []


def test_read_meanwhile(state, separate, read, panel):
    tid = separate("mixed", "saxophone")
    state.set_shown([tid])
    pick(panel.source, "score")
    assert panel._shapes == {} and "not been read" in notes(panel)[0]
    read(tid)
    state.partNotesRead.emit()
    assert set(panel._shapes) == {tid} and notes(panel) == []


def test_under_the_mouse(state, two, panel):
    """The song, and who is there in it."""
    pick(panel.source, "river")
    for tid, name in zip(two, ("Saxophone", "Trumpet")):
        drawn = panel._shapes[tid].drawn
        height = float(drawn.banks(np.array([5.0]), 0.02)[drawn.streams.index(name.lower()):][:2].mean())
        said = panel._describe_x(5.0, middle(panel, tid, height))
        assert said.startswith(f"▸ 0:05.0 · {state.label(tid)} · {name}, ") and said.endswith("% of the band")
    assert panel._describe_x(5.0, 1.0).endswith(state.label(two[1]))                # between the two rows: only the song


def test_as_shares_of_each_song(state, two, panel):
    """They all end together, and the mouse tells the time in the song."""
    pick(panel.source, "parts")
    pick(panel.time_mode, "percent")
    assert [item.drawn.edges[-1] for item in panel._shapes.values()] == pytest.approx([100, 100])
    half = panel.duration_of(two[1]) / 2
    said = panel._describe_x(50.0, middle(panel, two[1], 0.99))
    assert f"{state.label(two[1])} at 0:{half:04.1f} · Voice, " in said


def test_aligned_to_the_first(app, state, separate, read, ids, panel):
    """A song beside its copy: the same moments one under the other."""
    tids = [read(separate(name, "trumpet")) for name in ("low", "low_copy")]
    state.set_shown(tids)
    state.set_focus(tids[0])
    pick(panel.source, "score")
    pick(panel.time_mode, "aligned")
    end = time.monotonic() + 20
    while len(panel._shapes) < 2:
        assert time.monotonic() < end
        app.processEvents()
        time.sleep(0.005)
    first, second = (panel._shapes[tid].drawn for tid in tids)
    n = len(second.edges)
    assert n >= len(first.edges) - 1 and second.edges == pytest.approx(first.edges[:n], abs=0.6)


def test_no_moment_in_common(state, two, panel, monkeypatch):
    """The row of a song that has none says so."""
    pick(panel.source, "river")
    nowhere = lambda x: np.full(len(np.atleast_1d(x)), np.nan)
    monkeypatch.setattr(panel, "_time_maps", lambda _m, ref, tid, _d: (np.asarray, np.asarray) if tid == ref else (nowhere, nowhere))
    panel._draw()
    assert set(panel._shapes) == {two[0]} and notes(panel) == ["no matching moments"]


def test_a_click_plays_that_song(app, state, two, panel):
    """A click of the mouse in the second row, at its moment there."""
    asked = []
    state.seekRequested.connect(lambda *it: asked.append(it))
    pick(panel.source, "river")
    app.processEvents()
    click_track(panel, 0, 5.0, height=0.75)         # (of what the chart shows, from the top down)
    assert asked[-1] == (two[1], pytest.approx(5.0, abs=0.1))
    pick(panel.time_mode, "percent")
    app.processEvents()
    click_track(panel, 0, 50.0, height=0.25)
    assert asked[-1] == (two[0], pytest.approx(panel.duration_of(two[0]) / 2, abs=0.2))


def test_only_curves_can_overlay(two, panel):
    """*Display* is there only where it does something."""
    pick(panel.source, "measure:loudness")
    assert not panel.how_shown.isHidden()
    for key in ("river", "score", "states", "form", "chords"):
        pick(panel.source, key)
        assert panel.how_shown.isHidden()
    pick(panel.source, "tune")
    assert not panel.how_shown.isHidden()
    pick(panel.mode, "song")
    assert panel.how_shown.isHidden()


def test_whose_notes_of_several_songs(two, panel):
    """The ticks are those of all the songs, without a share, as each has its own. A song without any of those ticked says so."""
    pick(panel.source, "score")
    ticks = panel.notes_of
    assert ticks._names == ["voice", "trumpet", "saxophone", "piano", "bass"] and ticks.boxes["saxophone"].text() == "Saxophone"
    assert not ticks.isHidden()
    ticks.all.click()                               # none …
    ticks.boxes["saxophone"].click()                # … but the saxophone
    assert set(panel._shapes) == {two[0]} and notes(panel) == ["no notes of those that are ticked"]
    assert "Saxophone" in beside(panel) and "Bass" not in beside(panel)
    pick(panel.source, "river")
    assert ticks.isHidden()


def test_one_scale_of_notes(two, panel):
    """A note is as high in one row as in the other."""
    pick(panel.source, "score")
    first, second = (panel._shapes[tid].drawn for tid in two)
    assert (first.low, first.high) == (second.low, second.high) and first.named


def test_other_sides_for_one_of_them(state, two, answering, panel):
    """Chosen by hand elsewhere, they are drawn at once."""
    pick(panel.source, "talk")
    before = panel._shapes[two[0]].drawn
    state.set_sides(two[0], Q.Sides(("bass",), ("drums",)))
    assert panel._shapes[two[0]].drawn.streams != before.streams
    assert set(panel._shapes[two[0]].drawn.streams) == {"bass", "drums"}
    assert panel.sides.isHidden()                   # (the form is of one song)


def test_nobody_answers(two, panel):
    """The row says so."""
    pick(panel.source, "talk")
    assert panel._shapes == {} and len(notes(panel)) == 2 and not any("separated" in text for text in notes(panel))


def test_the_part_of_a_form(state, two, panel):
    """Under the mouse, in each song's own time."""
    pick(panel.source, "form")
    assert " · part A" in panel._describe_x(1.0, 0.5) and " · part A" in panel._describe_x(1.0, 1.5)
    pick(panel.source, "states")
    assert "part" not in panel._describe_x(1.0, 0.5)


def test_made_once(state, two, panel, monkeypatch):
    """Smoothing them, or another axis, does not read the songs again; another space does."""
    from hz441.gui import timelines_panel

    pick(panel.source, "river")
    made, real = [], timelines_panel.song_series
    monkeypatch.setattr(timelines_panel, "song_series", lambda key, ctx, per_frame: made.append(ctx.track_id) or real(key, ctx, per_frame))
    rough = panel._shapes[two[0]].drawn.width
    panel.smoothing.setValue(4.0)
    pick(panel.time_mode, "percent")
    assert made == [] and np.ptp(panel._shapes[two[0]].drawn.width) < np.ptp(rough)
    state.partsChanged.emit()
    assert made == two
    panel._on_embedding(state.embedding)
    assert made == two + two
