"""What comes back of each part of a song (M49): the analysis (`analysis.comes_back`), the pictures of the Song panel's square and the
row of parts to tick, each alone; then the panel. What the pictures draw: `test_gui_song_squares.py`."""

import numpy as np
import pytest

from hz441.analysis import comes_back as CB
from hz441.features.part_notes import HITS

from helpers import ids_by_label, pick
from test_parts import SAMPLE_RATE, PartsStore, load_audio, save_with_instruments

BEATS = CB.BEATS


@pytest.fixture
def app():
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    yield app
    QSettings().clear()


def tune(beats, seed):
    """(beats, 84) a made-up tune: a note of its own at each beat, between C3 and B3."""
    rng = np.random.default_rng(seed)
    notes = np.zeros((beats, 84), np.float32)
    notes[np.arange(beats), 24 + rng.integers(0, 12, beats)] = 1
    return notes


def theme_solo_theme(up=0):
    """A theme of 32 beats, a solo of 64 and the theme again, this time `up` semitones."""
    theme = tune(32, 1)
    return np.concatenate([theme, tune(64, 2), np.roll(theme, up, axis=1)])


def beats_of(n, each=0.5):
    from hz441.gui.song_squares import Beats

    times = np.arange(n) * each
    return Beats(times, times + each, n * each)


# --- the analysis -------------------------------------------------------------------------------


@pytest.mark.parametrize("up, comes_back", [(0, True), (12, True), (5, False)], ids=["the same", "an octave up", "in another key"])
def test_a_theme_comes_back_and_a_solo_does_not(up, comes_back):
    r = CB.returns(CB.pitch_classes(theme_solo_theme(up)), np.ones(128, bool))
    theme, solo = slice(0, 25), slice(32, 89)       # the passages wholly within each
    assert r.best[solo].max() < CB.ALIKE
    assert (r.best[theme] > 0.99).all() == comes_back and (r.best[96:] > 0.99).all() == comes_back
    assert r.share == pytest.approx(50 / 121 if comes_back else 0, abs=0.06)
    assert (r.alike(np.arange(25), 96 + np.arange(25)) > 0.99).all() == comes_back


def test_a_passage_is_not_its_own_return():
    """Two passages that share a beat do not count, however alike: a note held for 12 beats does not come back."""
    notes = tune(100, 3)
    notes[40:52] = notes[40]
    r = CB.returns(CB.pitch_classes(notes), np.ones(100, bool))
    assert r.alike(40, 40) == pytest.approx(1) == r.alike(40, 44) and r.best[40] < CB.ALIKE and r.share == 0


def test_where_a_part_rests_nothing_comes_back():
    on = np.ones(128, bool)
    on[40:60] = False
    r = CB.returns(CB.pitch_classes(theme_solo_theme()), on)
    # A passage of 8 beats needs 6 with the part in it.
    assert np.flatnonzero(~r.whole).tolist() == list(range(35, 58))
    assert np.isnan(r.alike(45, 0)) and r.best[45] == -1 and np.isfinite(r.alike(34, 58))


def test_a_part_that_hardly_plays_is_left_out():
    on = np.zeros(200, bool)
    on[:CB.LEAST - 1] = True
    assert CB.returns(np.ones((200, 12)), on) is None and CB.returns(np.ones((5, 12)), np.ones(5, bool)) is None


@pytest.mark.parametrize("beats, there", [(CB.LEAST, True), (CB.LEAST - 1, False)])
def test_how_much_a_part_must_play(beats, there):
    assert (CB.returns(CB.pitch_classes(tune(beats, 1)), np.ones(beats, bool)) is not None) == there


def test_a_song_of_one_passage_or_less(monkeypatch):
    monkeypatch.setattr(CB, "LEAST", 1)
    assert CB.returns(CB.pitch_classes(tune(BEATS - 1, 1)), np.ones(BEATS - 1, bool)) is None
    r = CB.returns(CB.pitch_classes(tune(BEATS, 1)), np.ones(BEATS, bool))
    assert r.best.tolist() == [-1] and r.share == 0                 # the only one: there is no other


def test_notes_read_where_a_part_does_not_play_count_for_nothing():
    on = np.ones(128, bool)
    on[40:60] = False
    notes = CB.pitch_classes(theme_solo_theme())
    noise = notes.copy()
    noise[40:60] = 5
    a, b = CB.returns(notes, on), CB.returns(noise, on)
    np.testing.assert_array_equal(a.passages, b.passages)


def test_a_part_that_never_plays_a_whole_passage():
    """Two beats in every six: 64 of them, and no passage in which it plays most of the time."""
    on = np.arange(6 * CB.LEAST) % 6 < 2
    r = CB.returns(CB.pitch_classes(tune(len(on), 1)), on)
    assert not r.whole.any() and (r.best == -1).all() and np.isnan(r.share)


def test_alike_off_the_song():
    r = CB.returns(CB.pitch_classes(tune(100, 3)), np.ones(100, bool))
    last = 100 - BEATS
    assert np.isnan(r.alike(np.array([-1, last + 1, 0]), np.array([0, 0, last + 1]))).all() and np.isfinite(r.alike(0, last))


@pytest.mark.parametrize("every", [1, 3])
def test_pooled_keeps_the_most_alike(every, monkeypatch):
    """A point of a picture that stands for several beats shows the best of them, whatever the size of the pieces worked in."""
    on = np.ones(128, bool)
    on[40:60] = False
    r = CB.returns(CB.pitch_classes(theme_solo_theme()), on)
    i = np.arange(128)
    each = np.nan_to_num(r.alike(i[:, None], i[None, :]), nan=-2)
    cuts = np.arange(0, 128, every)
    want = np.array([[each[a:a + every, b:b + every].max() for b in cuts] for a in cuts])
    for rows in (1024, 7):
        monkeypatch.setattr(CB, "_ROWS", rows)
        r._pooled.clear()
        found = r.pooled(cuts)
        assert np.array_equal(np.isnan(found), want == -2) and np.allclose(np.nan_to_num(found, nan=-2), want, atol=1e-5)
    assert r.pooled(cuts) is found


def test_best_in_pieces(monkeypatch):
    whole = CB.returns(CB.pitch_classes(theme_solo_theme()), np.ones(128, bool))
    monkeypatch.setattr(CB, "_ROWS", 7)
    assert np.allclose(CB.returns(CB.pitch_classes(theme_solo_theme()), np.ones(128, bool)).best, whole.best, atol=1e-5)


def test_drums_have_a_lower_limit():
    """A pattern that comes back with its hits a little early or late, now stronger and now weaker."""
    rng = np.random.default_rng(4)
    pattern = rng.random((16, 3, 12)) ** 4
    hits = np.concatenate([pattern, rng.random((48, 3, 12)) ** 4, pattern]) + 0.22 * rng.random((80, 3, 12))
    r = CB.returns(hits.reshape(80, -1), np.ones(80, bool), CB.DRUMS_ALIKE)
    assert (r.best[:9] > CB.DRUMS_ALIKE).all() and r.best[24:56].max() < CB.DRUMS_ALIKE


def separated(project, store, label, names):
    """A song of the test library separated into these instruments, with nothing read yet. Returns (id, times, durations)."""
    emb = project.load_embedding("all")
    tid = ids_by_label(project, emb)[label]
    save_with_instruments(store, tid, load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True), names)
    rows = emb.rows(tid)
    return tid, emb.times[rows], emb.durations[rows]


def read(store, project, tid, n, names):
    """Made-up notes for the parts and instruments of a song of n beats, the same 16 beats over and over, and hits."""
    notes = np.tile(tune(16, 5), (n // 16 + 1, 1))[:n]
    made = {f"{name}_{group}": notes for name in ("bass", "rest", "voice", *names) for group in ("notes", "pitch")}
    hits = np.random.default_rng(6).random((n, 3, 12)).astype(np.float32)
    store.save_notes(tid, project.cfg.key, made | {HITS: hits})


def test_parts_of_a_song(project, tmp_path, monkeypatch):
    """The voice, the instruments, the bass and the drums, not the rest beside them; None before they are there and read."""
    monkeypatch.setattr(CB, "LEAST", 32)            # (the test songs have 48 beats)
    store, names = PartsStore(tmp_path), ("saxophone", "piano")
    assert CB.song_returns(store, 1, project.cfg, np.zeros(1), np.ones(1)) is None
    tid, times, durations = separated(project, store, "mixed", names)
    assert CB.song_returns(store, tid, project.cfg, times, durations) is None
    read(store, project, tid, len(times), names)
    found = CB.song_returns(store, tid, project.cfg, times, durations)
    assert list(found) == ["voice", "saxophone", "piano", "bass", "drums"]
    assert found["piano"].share == 1 and found["drums"].limit == CB.DRUMS_ALIKE and found["drums"].share < 0.5


def test_one_part_alone(project, tmp_path, monkeypatch):
    """The same as among the others; nothing of one that the song does not have."""
    monkeypatch.setattr(CB, "LEAST", 32)
    store, names = PartsStore(tmp_path), ("saxophone", "piano")
    tid, times, durations = separated(project, store, "mixed", names)
    read(store, project, tid, len(times), names)
    song = store, tid, project.cfg, times, durations
    every = CB.song_returns(*song)
    for name in ("piano", "drums"):
        alone = CB.song_returns(*song, only=name)
        assert list(alone) == [name] and np.array_equal(alone[name].best, every[name].best)
    assert CB.song_returns(*song, only="organ") == {}


def test_the_tune_of_a_song(project, tmp_path, monkeypatch):
    """With who leads in it; None before the notes are read, or without a leader."""
    monkeypatch.setattr(CB, "LEAST", 32)
    store, names = PartsStore(tmp_path), ("saxophone", "piano")
    tid, times, durations = separated(project, store, "mixed", names)
    song = store, tid, project.cfg, times, durations
    assert CB.song_tune(*song) is None
    read(store, project, tid, len(times), names)
    found, lead = CB.song_tune(*song)
    assert found.share == 1 and len(found.whole) == len(times) - BEATS + 1 and "saxophone" in lead.names
    monkeypatch.setattr(CB, "who_leads", lambda *_a: None)
    assert CB.song_tune(*song) is None


@pytest.mark.parametrize("leads", [True, False])
def test_percussion_only_where_it_leads(leads, project, tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(CB, "LEAST", 32)
    store, names = PartsStore(tmp_path), ("percussion",)
    tid, times, durations = separated(project, store, "mixed", names)
    read(store, project, tid, len(times), names)
    who = np.full(len(times), int(leads))
    monkeypatch.setattr(CB, "who_leads", lambda *_a: SimpleNamespace(names=("voice", "percussion"), who=who))
    assert ("percussion" in CB.song_returns(store, tid, project.cfg, times, durations)) == leads


def lead_of(names, who, resting=()):
    """Who leads at each beat, all of them as loud, but for the beats in which the leader rests."""
    from hz441.analysis.lead import Lead

    levels = np.zeros((len(names), len(who)))
    levels[:, list(resting)] = -50.0
    return Lead(names, np.asarray(who), np.zeros((len(names), len(who))), levels)


def test_a_theme_that_another_takes_over_comes_back():
    """The tune is of whoever leads: the saxophone's theme, the piano's solo, and the theme again, by the trumpet. What the others
    play meanwhile does not matter."""
    names = ("voice", "saxophone", "piano", "trumpet", "bass", "drums")
    line, who = theme_solo_theme(), np.repeat([1, 2, 3], [32, 64, 32])
    notes = {name: tune(128, 10 + i) for i, name in enumerate(names[:-1])}
    for i in (1, 2, 3):
        notes[names[i]][who == i] = line[who == i]
    r = CB.tune_returns(lead_of(names, who), notes)
    assert np.array_equal(r.best, CB.returns(CB.pitch_classes(line), np.ones(128, bool)).best)
    assert CB.returns(CB.pitch_classes(notes["trumpet"]), np.ones(128, bool)).share < 0.1       # (its own do not)


def test_no_tune_in_a_drum_solo_or_a_rest():
    names, who = ("voice", "bass", "drums"), np.repeat([0, 2, 0], [40, 20, 68])
    r = CB.tune_returns(lead_of(names, who, resting=range(100, 110)), {"voice": tune(128, 1), "bass": tune(128, 2)})
    assert np.flatnonzero(~r.whole).tolist() == [*range(35, 58), *range(95, 108)]


def test_too_few_passages_make_no_statistic(monkeypatch):
    r = CB.returns(CB.pitch_classes(theme_solo_theme()), np.ones(128, bool))
    assert CB._statistic(r) == r.share and np.isnan(CB._statistic(None))
    monkeypatch.setattr(CB, "PASSAGES", 122)
    assert np.isnan(CB._statistic(r))


def test_statistics_of_the_lines(project, tmp_path, monkeypatch):
    """What is known of a song: nothing before its notes are read; its bass alone when nobody is known to lead. A damaged song does
    not stop the others."""
    monkeypatch.setattr(CB, "LEAST", 32)
    monkeypatch.setattr(CB, "PASSAGES", 20)
    store, names, emb = PartsStore(tmp_path), ("saxophone", "piano"), project.load_embedding("all")
    tid, times, durations = separated(project, store, "mixed", names)
    assert CB.line_statistics(store, tid, project.cfg, times, durations) == {}
    read(store, project, tid, len(times), names)
    found = CB.line_statistics(store, tid, project.cfg, times, durations)
    assert set(found) == {"tune_pitch", "tune_returns", "bass_returns"} and found["tune_returns"] == found["bass_returns"] == 1
    monkeypatch.setattr(CB, "who_leads", lambda *_a: None)
    assert CB.line_statistics(store, tid, project.cfg, times, durations) == {"bass_returns": 1}
    other, there, _ = separated(project, store, "low", names)
    read(store, project, other, len(there), names)
    (store.path(other) / "levels.npy").write_bytes(b"nothing")
    assert CB.lines_of_songs(store, project.cfg, emb, emb.track_ids) == {tid: {"bass_returns": 1}}


def test_statistics_follow_the_notes(app, project, tmp_path, monkeypatch):
    """Missing until the notes of the parts are read, which may be long after the song was separated; then there by themselves."""
    from hz441.analysis.song_stats import KEYS
    from hz441.gui.state import AppState

    monkeypatch.setattr(CB, "LEAST", 32)
    monkeypatch.setattr(CB, "PASSAGES", 20)
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    state = AppState(project)
    state.load_embedding("all")

    def bass(tid):
        stats = state.song_stats(state.embedding)
        return stats.values[stats.row(tid), KEYS.index("bass_returns")]

    tid, times, _ = separated(project, project.parts, "mixed", ("piano",))
    state.partsChanged.emit()
    assert np.isnan(bass(tid))
    read(project.parts, project, tid, len(times), ("piano",))
    state.partNotesRead.emit()
    assert bass(tid) == 1


# --- the pictures, each alone -------------------------------------------------------------------


@pytest.fixture
def plot(app):
    import pyqtgraph as pg
    import shiboken6

    widget = pg.PlotWidget()
    widget.resize(500, 500)
    widget.show()
    widget.setRange(xRange=(0, 64), yRange=(0, 64), padding=0)
    app.processEvents()
    yield widget.getPlotItem()
    shiboken6.delete(widget)


def theme_returns():
    return {"piano": CB.returns(CB.pitch_classes(theme_solo_theme()), np.ones(128, bool)),
            "bass": CB.returns(CB.pitch_classes(tune(128, 9)), np.ones(128, bool))}


def test_returns_picture(plot):
    """Drawn, asked and cleared: the theme's return is on its diagonal, on both sides, and named with its times."""
    from hz441.gui.part_colours import COLOURS
    from hz441.gui.song_matrix import ReturnsPicture
    from hz441.gui.song_squares import ReturnsSquare

    picture, beats = ReturnsPicture(plot), beats_of(128)
    assert picture.says(1, 1) == ""
    picture.draw(ReturnsSquare(beats, theme_returns()))
    assert picture.says(5.1, 53.1) == picture.says(53.1, 5.1) == "Piano: 8 beats at 0:05 come back at 0:53"
    assert picture.says(20, 40) == ""
    image = picture.image.image
    assert len(image) == 256 and np.array_equal(image, image.transpose(1, 0, 2))        # (no finer than a quarter of a second)
    at = lambda s: int(s / beats.duration * len(image))         # noqa: E731
    picture.draw(ReturnsSquare(beats, {"piano": theme_returns()["piano"]}))
    assert picture.image.image[at(5.1), at(53.1)].tolist() == list(COLOURS["piano"].getRgb()[:3])
    picture.draw(ReturnsSquare(beats, {}))
    assert picture.says(5.1, 53.1) == "" and picture.image.image is None


def test_returns_picture_follows_its_size(plot, app):
    """As fine as the pixels there are, so that no line falls between them; drawn anew after another size or zoom."""
    from hz441.gui import song_matrix as M
    from hz441.gui.song_squares import ReturnsSquare

    picture = M.ReturnsPicture(plot)
    picture.draw(ReturnsSquare(beats_of(128), theme_returns()))
    coarse = picture.bins
    assert coarse == pytest.approx(plot.vb.width(), abs=2)
    plot.setRange(xRange=(0, 16), yRange=(0, 16), padding=0)
    picture._later.stop()
    picture._redraw()
    assert picture.bins == pytest.approx(min(4 * coarse, M.GRID_BINS), abs=8)
    picture.show(False)
    plot.setRange(xRange=(0, 64), yRange=(0, 64), padding=0)
    picture._redraw()
    assert picture.bins != coarse                               # (not while another picture is shown)


def test_recurrence_picture(plot):
    """The returns outlined on both sides, and named."""
    from types import SimpleNamespace

    from hz441.gui.song_matrix import RecurrencePicture
    from hz441.gui.song_squares import RecurrenceSquare

    square, picture = RecurrenceSquare(beats_of(40), np.array([[4], [24]])), RecurrencePicture(plot)
    bands = [SimpleNamespace(a0=0, a1=8, b0=20, b1=28, beats=8), SimpleNamespace(a0=10, a1=14, b0=30, b1=34, beats=4)]
    picture.draw(square, bands, None)
    assert picture.says(2.1, 12.1) == picture.says(12.1, 2.1) == "8 beats at 0:00 come back at 0:10"
    assert picture.band_at(6.1, 16.1) is bands[1] and picture.says(2.1, 18) == ""
    assert np.nanmin(picture.outlines.getData()[0]) == 5 and np.nanmax(picture.longest.getData()[0]) == 14
    picture.draw(square, [], (1, 5, 21, 25))                    # none found: the fixed rule's longest
    assert np.nanmin(picture.longest.getData()[0]) == 0.5 and picture.says(2.1, 12.1) == ""
    picture.clear()
    assert picture.image.image is None and not len(picture.longest.getData()[0] or []) and picture.band_at(2.1, 12.1) is None


@pytest.fixture
def square(app):
    import shiboken6

    from hz441.gui.song_matrix import SongMatrix

    made = SongMatrix()
    made.resize(400, 600)
    made.show()
    app.processEvents()
    yield made
    shiboken6.delete(made)


@pytest.mark.parametrize("key", ["similarity", "recurrence", "returns"])
def test_one_picture_at_a_time(square, key):
    square.choose(key)
    assert [k for k, p in square.pictures.items() if p.image.isVisible()] == [key]
    assert square.similarity.bar.isVisible() == (key == "similarity")
    title = square.getPlotItem().titleLabel
    assert title.text == square.pictures[key].title and title.minimumWidth() == 0


def test_axes_follow_the_song(square, app):
    """A short song after a long one: the time axis shows the short one's (pyqtgraph alone leaves the long one's)."""
    for seconds in (100, 500, 100):
        square.set_duration(seconds)
        app.processEvents()
        assert square.getAxis("bottom").range == pytest.approx([0, seconds])


@pytest.mark.parametrize("size", [(900, 800), (800, 900), (850, 793), (1200, 500)])
def test_all_of_the_song_in_view(square, app, size):
    """However long the song and whatever the shape; a part of it that was zoomed into stays."""
    view = square.plotItem.vb
    square.resize(*size)
    for seconds in np.random.default_rng(0).uniform(60, 1200, 12):
        square.set_duration(seconds)
        app.processEvents()
        square.resize(size[0] + 7, size[1])
        app.processEvents()
        square.resize(*size)
        app.processEvents()
        for low, high in view.viewRange():
            assert low <= 1e-3 * seconds and high >= (1 - 1e-3) * seconds
    view.scaleBy((0.25, 0.25))
    view.sigRangeChangedManually.emit(view.state["mouseEnabled"])       # (what the mouse's wheel does)
    square.resize(size[0] + 60, size[1])
    app.processEvents()
    assert np.ptp(view.viewRange()[1]) < 0.6 * seconds


def test_click_and_hover_in_the_square(square, app, monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtWidgets import QToolTip

    from hz441.gui.song_squares import ReturnsSquare

    said, asked = [], []
    monkeypatch.setattr(QToolTip, "showText", lambda _pos, text, *_a: said.append(text))
    square.pointed.connect(asked.append)
    square.set_duration(64)
    square.choose("returns")
    square.returns.draw(ReturnsSquare(beats_of(128), theme_returns()))
    app.processEvents()
    scene = lambda x, y: square.plotItem.vb.mapViewToScene(QPointF(x, y))       # noqa: E731
    square._hover(scene(5.1, 53.1))
    assert said == ["Piano: 8 beats at 0:05 come back at 0:53"]
    square._hover(scene(5.1, -20))                              # over the song
    assert len(said) == 1
    left = Qt.MouseButton.LeftButton
    square._click(SimpleNamespace(button=lambda: left, scenePos=lambda: scene(5.1, 53.1)))
    square._click(SimpleNamespace(button=lambda: left, scenePos=lambda: QPointF(-5, -5)))
    assert asked == [pytest.approx(5.1)]


# --- the parts to tick --------------------------------------------------------------------------


@pytest.fixture
def ticks(app):
    from hz441.gui.part_ticks import PartTicks

    def make():
        return PartTicks("{name}: {share} %", "test/parts")
    return make


def test_ticks_of_a_song(ticks):
    """A box for each part, from top to bottom, with its share; or why there are none."""
    t = ticks()
    t.show_parts({"drums": float("nan"), "piano": 0.234, "voice": 1.0})
    shown = [box.text() for box in t.boxes.values() if not box.isHidden()]
    assert shown == ["Voice 100 %", "Piano 23 %", "Drums"] and t.ticked() == ["voice", "piano", "drums"]
    assert t.boxes["piano"].toolTip() == "Piano: 23 %" and not t.boxes["piano"].icon().isNull() and t.note.isHidden()
    t.show_parts({}, "not yet")
    assert all(box.isHidden() for box in (t.all, *t.boxes.values())) and t.note.text() == "not yet" and t.ticked() == []


def test_ticking_all_or_some(ticks):
    from PySide6.QtCore import Qt

    t, told = ticks(), []
    t.changed.connect(lambda: told.append(t.ticked()))
    t.show_parts({"voice": 0.5, "piano": 0.5, "bass": 0.5})
    t.boxes["bass"].click()
    assert t.all.checkState() == Qt.CheckState.PartiallyChecked
    t.all.click()
    t.all.click()
    assert t.all.checkState() == Qt.CheckState.Unchecked
    t.boxes["piano"].click()
    t.boxes["piano"].click()
    assert told == [["voice", "piano"], ["voice", "piano", "bass"], [], ["piano"], []]
    for name in ("voice", "piano", "bass"):
        t.boxes[name].click()
    assert t.all.checkState() == Qt.CheckState.Checked


def test_choice_goes_on_to_other_songs(ticks):
    """Everything stays everything; names are kept, wait where a song has none of them, and are there the next time."""
    t = ticks()
    t.show_parts({"voice": 0.5, "bass": 0.5})
    t.show_parts({"piano": 0.5, "bass": 0.5})
    assert t.ticked() == ["piano", "bass"]                      # all of another song's
    t.boxes["bass"].click()
    t.show_parts({"voice": 0.5, "piano": 0.5})
    assert t.ticked() == ["piano"] == ticks_again(ticks, {"voice": 0.5, "piano": 0.5})
    t.show_parts({"voice": 0.5, "bass": 0.5})
    assert t.ticked() == ["voice", "bass"]                      # none of them: everything, while the choice waits
    t.show_parts({"piano": 0.5, "bass": 0.5, "voice": 0.5})
    t.boxes["voice"].click()
    t.show_parts({"voice": 0.5, "bass": 0.5})
    t.boxes["voice"].click()                                    # the last one here off: nothing, though the piano waited
    assert t.ticked() == [] == ticks_again(ticks, {"voice": 0.5, "bass": 0.5})


def test_a_part_ticked_waits_while_others_are_ticked(ticks):
    """The piano, ticked, is not in the song where the voice is ticked too: it is still ticked in the next one."""
    t = ticks()
    t.show_parts({"voice": 0.5, "piano": 0.5, "bass": 0.5})
    t.boxes["voice"].click()
    t.show_parts({"voice": 0.5, "bass": 0.5, "drums": 0.5})
    assert t.ticked() == ["bass"]
    t.boxes["voice"].click()
    t.show_parts({"voice": 0.5, "piano": 0.5, "bass": 0.5, "drums": 0.5})
    assert t.ticked() == ["voice", "piano", "bass"]


def test_the_tune_beside_the_parts(ticks):
    """No part: *All* goes without it. Alone when it is ticked beside everything; with some parts, together."""
    from PySide6.QtCore import Qt

    t, shares = ticks(), {"tune": 0.4, "voice": 0.5, "piano": 0.5, "bass": 0.5}
    t.show_parts(shares)
    assert t.tune.text() == "Tune 40 %" and not t.tune.isHidden() and t.ticked() == ["voice", "piano", "bass"]
    assert t.all.checkState() == Qt.CheckState.Checked
    t.tune.click()
    assert t.ticked() == ["tune"] == ticks_again(ticks, shares) and t.all.checkState() == Qt.CheckState.Unchecked
    t.boxes["bass"].click()
    assert t.ticked() == ["tune", "bass"] and t.all.checkState() == Qt.CheckState.PartiallyChecked
    t.boxes["bass"].click()
    assert t.ticked() == ["tune"]
    t.all.click()
    assert t.ticked() == ["voice", "piano", "bass"]
    t.tune.click()
    t.tune.click()
    assert t.ticked() == ["voice", "piano", "bass"] and t.all.checkState() == Qt.CheckState.Checked     # nothing else was
    t.boxes["voice"].click()
    t.tune.click()
    assert t.ticked() == ["tune", "piano", "bass"]
    t.boxes["voice"].click()                                    # every part, by hand: it stays
    assert t.ticked() == ["tune", "voice", "piano", "bass"] and t.all.checkState() == Qt.CheckState.Checked
    t.all.click()
    assert t.ticked() == ["tune"]
    t.all.click()                                               # every part, without it
    assert t.ticked() == ["voice", "piano", "bass"]


def test_a_song_without_a_tune(ticks):
    """Its box is not there; the tune, ticked, waits for the next song."""
    t = ticks()
    t.show_parts({"tune": 0.4, "voice": 0.5, "bass": 0.5})
    t.tune.click()
    t.show_parts({"voice": 0.5, "bass": 0.5})
    assert t.tune.isHidden() and t.ticked() == ["voice", "bass"]
    t.show_parts({"tune": 0.4, "voice": 0.5, "bass": 0.5})
    t.boxes["bass"].click()
    t.show_parts({"voice": 0.5, "bass": 0.5})
    assert t.ticked() == ["bass"]
    t.boxes["voice"].click()
    t.show_parts({"tune": 0.4, "voice": 0.5, "piano": 0.5})
    assert t.ticked() == ["voice", "piano"]                      # everything was ticked by then: *All*, from song to song


def ticks_again(ticks, shares):
    """What another session shows of these parts."""
    t = ticks()
    t.show_parts(shares)
    return t.ticked()


# --- the panel ----------------------------------------------------------------------------------


def test_what_comes_back_in_the_song_panel(app, project, tmp_path, monkeypatch):
    """Chosen in the matrix's list and remembered. Why there is none; the parts and their shares; only the ticked ones drawn;
    another song; a long song followed in a walk."""
    import shiboken6
    from PySide6.QtCore import QSettings

    from hz441.gui import song_panel as SP
    from hz441.gui.state import AppState

    monkeypatch.setattr(CB, "LEAST", 32)
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    state = AppState(project)
    state.load_embedding("all")
    panel = SP.SongPanel(state)
    try:
        panel.resize(1200, 700)
        panel.show()
        emb, picture, ticks = state.embedding, panel.square.returns, panel.ticks
        ids = ids_by_label(project, emb)
        state.set_focus(ids["mixed"])
        assert ticks.isHidden()
        pick(panel.matrix, "returns")
        assert QSettings().value("song/matrix") == "returns" and ticks.isVisible() and panel.chords_button.isHidden()
        assert ticks.note.text() == SP.NOT_SEPARATED and picture.square is None
        tid, times, _ = separated(project, project.parts, "mixed", ("saxophone", "piano"))
        state.partsChanged.emit()
        assert ticks.note.text() == SP.NOT_READ
        read(project.parts, project, tid, len(times), ("saxophone", "piano"))
        state.partNotesRead.emit()
        assert list(picture.square.shown) == ["voice", "saxophone", "piano", "bass", "drums"] and ticks.note.isHidden()
        assert ticks.boxes["piano"].text() == "Piano 100 %" and "Piano: 100 % of what is played" in ticks.boxes["piano"].toolTip()
        everybody = picture.image.image.copy()
        ticks.boxes["piano"].click()
        assert "piano" not in picture.square.shown and not np.array_equal(everybody, picture.image.image)
        ticks.tune.click()
        assert list(picture.square.shown) == ["tune", "voice", "saxophone", "bass", "drums"] and picture.square.lead is not None
        ticks.tune.click()
        state.set_focus(ids["low"])
        assert ticks.note.text() == SP.NOT_SEPARATED and picture.square is None
        state.set_focus(tid)
        assert list(picture.square.shown) == ["voice", "saxophone", "bass", "drums"]
        pick(panel.matrix, "similarity")
        assert ticks.isHidden() and panel.square.similarity.image.isVisible() and not picture.image.isVisible()
        # Followed in a walk, a song too long is left alone until it is clicked.
        pick(panel.matrix, "returns")
        monkeypatch.setattr(SP, "FOLLOW_RECURRENCE", 0)
        state.set_focus(ids["low"])
        state.set_follow(tid)
        assert panel.track == tid and ticks.note.text() == SP.SKIPPED and picture.square is None
        state.set_focus(tid)
        assert list(picture.square.shown) == ["voice", "saxophone", "bass", "drums"]
    finally:
        panel.close()
        shiboken6.delete(panel)
        state.shutdown()
