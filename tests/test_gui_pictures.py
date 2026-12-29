"""The pieces the Portraits panel is put together from, each made alone: the groups of options, what a picture draws, the
herbarium's order, and the pictures, which show any songs in any number of views. The panel itself: `test_gui_portraits.py`."""

import dataclasses
import os
import time

import numpy as np
import pytest
from helpers import ids_by_label, pick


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
def state(app, project):
    from hz441.gui.state import AppState

    state = AppState(project)
    state.load_embedding("all")
    yield state
    state.shutdown()


@pytest.fixture
def data(state):
    from hz441.gui.picture_data import PictureData

    return PictureData(state)


def _heard(group):
    """What a group tells, as it tells it."""
    told = []
    group.changed.connect(lambda: told.append("changed"))
    group.largeChanged.connect(lambda: told.append("large"))
    return told


def _shown(group, picture, small):
    """The controls a group shows, by the names of its attributes."""
    from hz441.gui.picture_options import OptionsRow

    row = OptionsRow(group)
    row.refresh(picture, small)
    names = {name for name, w in vars(group).items() if not name.startswith("_") and hasattr(w, "isVisibleTo") and w.isVisibleTo(row)}
    for w in group.widgets:
        w.setParent(None)                     # laid again by the next
    return names


def _wait(app, done, seconds=20.0):
    until = time.monotonic() + seconds
    while time.monotonic() < until and not done():
        app.processEvents()
        time.sleep(0.005)
    assert done()


# --- the groups of options -----------------------------------------------------------------------


def test_which_picture(app):
    """View, Portrait of, Wheel of and Pictures together say which picture is shown, and the herbarium's when it is not."""
    from hz441.gui.picture_options import ViewOptions

    group = ViewOptions()
    told = _heard(group)
    assert (group.picture(), group.small(), group.small_picture()) == ("sound", False, "sound")
    pick(group.of, "lead")
    assert (group.picture(), group.small_picture()) == ("lead", "lead")
    pick(group.view, "wheel")
    pick(group.drawn, "tapestries")
    assert (group.picture(), group.small_picture()) == ("wheel", "tapestry")
    pick(group.wheel_of, "band")
    assert (group.picture(), group.small_picture()) == ("band", "tapestry")
    pick(group.view, "herbarium")
    assert group.small()
    for drawn, picture in (("portraits", "lead"), ("grooves", "band"), ("keypaths", "keypath"), ("tapestries", "tapestry")):
        pick(group.drawn, drawn)
        assert group.picture() == group.small_picture() == picture
    assert set(told) == {"changed"} and len(told) == 9
    assert _shown(group, "sound", False) == _shown(group, "lead", False) == {"view", "of"}
    assert _shown(group, "wheel", False) == _shown(group, "band", False) == {"view", "wheel_of"}
    assert _shown(group, "wheel", True) == {"view", "wheel_of", "drawn"} and _shown(group, "tapestry", True) == {"view", "drawn"}
    assert _shown(group, "lead", True) == {"view", "of", "drawn"}


def test_portrait_options(app):
    from hz441.gui.picture_options import PortraitOptions

    group = PortraitOptions()
    told = _heard(group)
    assert not group.smooth()
    pick(group.ribbon, "smooth")
    group.others.setChecked(True)
    assert group.smooth() and told == ["changed", "large"]           # the others behind are not drawn small
    assert _shown(group, "sound", False) == _shown(group, "sound", True) == _shown(group, "lead", True) == {"ribbon"}
    assert _shown(group, "lead", False) == {"ribbon", "others"} and _shown(group, "wheel", False) == set()


def test_weave_options(app):
    """Row counts groups by parts and beats in sequence; Try sets the beats."""
    from hz441.gui.picture_data import Rows
    from hz441.gui.picture_options import OptionsRow, WeaveOptions

    group = WeaveOptions()
    told = _heard(group)
    pick(group.bars, 2)
    assert group.rows(3, 1) == Rows(beats=0, bars=2, group=3, turn=1)
    assert _shown(group, "tapestry", False) == {"layout", "bars", "measures", "scale"}
    assert _shown(group, "tapestry", True) == {"layout", "bars", "measures"} and _shown(group, "keypath", False) == set()
    row = OptionsRow(group)
    row.refresh("tapestry", False)
    pick(group.layout, "sequential")                                 # shown at once
    assert group.beats.isVisibleTo(row) and group.suggest.isVisibleTo(row) and not group.bars.isVisibleTo(row)
    assert group.rows(3, 1) == Rows(beats=16)                        # the same rows whatever the group of beats
    group.offer([(8, "2 groups"), (31, "the repeat period")], waiting=False)
    texts = [a.text() for a in group.suggest.menu().actions()]
    assert texts == ["8 beats (2 groups)", "31 beats (the repeat period)"]
    group.suggest.menu().actions()[1].trigger()
    assert group.beats.value() == 31 and group.rows(None, 0) == Rows(beats=31)
    group.offer([], waiting=True)
    assert [a.isEnabled() for a in group.suggest.menu().actions()] == [False]
    group.measures.set_keys(["loudness"])
    assert told == ["changed"] * 4
    pick(group.scale, "space")
    assert told[4:] == ["large"]


def test_fold_options(app):
    """Turn goes once round the group of the song shown: fitting it is no edit."""
    from PySide6.QtCore import QSettings

    from hz441.gui.picture_options import FoldOptions

    group = FoldOptions()
    assert group.group() is None and group.turn() == 0
    pick(group.group_box, 7)
    group.turn_box.setValue(5)
    told = _heard(group)
    group.fit(3)
    assert (group.group(), group.turn(), group.turn_box.maximum()) == (7, 2, 2) and not told
    assert int(QSettings().value("portraits/turn")) == 5
    group.fit(10)
    assert group.turn() == 2 and group.turn_box.maximum() == 9
    for picture, small in (("wheel", False), ("wheel", True), ("band", False), ("band", True), ("tapestry", False), ("tapestry", True)):
        assert _shown(group, picture, small) == {"group_box", "turn_box"}
    assert _shown(group, "keypath", False) == set()


def test_wheel_and_key_path_options(app):
    from hz441.analysis.key_path import SMOOTHING
    from hz441.gui.picture_options import KeyPathOptions, WheelOptions

    wheel, path = WheelOptions(), KeyPathOptions()
    of_wheel, of_path = _heard(wheel), _heard(path)
    pick(wheel.colour, "parts")
    assert of_wheel == ["large"]                                     # the groove signatures have no colour to choose
    assert _shown(wheel, "wheel", False) == {"colour"} and _shown(wheel, "wheel", True) == set()
    assert path.smoothing() == SMOOTHING["chords"]
    pick(path.path, "sections")
    pick(path.colour, "time")
    assert path.smoothing() == SMOOTHING["sections"] and of_path == ["changed"] * 2
    assert _shown(path, "keypath", False) == _shown(path, "keypath", True) == {"colour", "path"}


def test_image_options(state):
    """The chords belong to the portrait of the sound; nothing of it to the herbarium."""
    from hz441.gui.picture_options import ImageOptions

    group = ImageOptions(state.chords)
    assert group.legend.isChecked() and _shown(group, "sound", False) == {"chords", "legend", "save"}
    assert _shown(group, "lead", False) == _shown(group, "band", False) == _shown(group, "tapestry", False) == {"legend", "save"}
    assert _shown(group, "sound", True) == set()


@pytest.mark.parametrize("under", ["portraits", "side"])
def test_every_option_is_remembered(app, under):
    """Each control of the pictures' options comes back as it was left, and those of another panel stay as they were."""
    from PySide6.QtWidgets import QCheckBox, QComboBox, QSpinBox

    from hz441.gui.picture_options import EveryOption, PictureOptions, ViewOptions

    def groups():
        return (ViewOptions(), *PictureOptions(under).groups) if under == "portraits" else EveryOption(under).groups

    def controls(groups):
        return {f"{type(group).__name__}.{name}": w for group in groups for name, w in vars(group).items()
                if isinstance(w, (QCheckBox, QComboBox, QSpinBox))}

    def value(w):
        return w.currentData() if isinstance(w, QComboBox) else w.isChecked() if isinstance(w, QCheckBox) else w.value()

    def elsewhere():
        made = EveryOption({"portraits": "side", "side": "portraits"}[under]).groups
        return {name: value(w) for name, w in controls(made).items()}

    apart, left, first = elsewhere(), {}, groups()
    for name, w in controls(first).items():
        before = value(w)
        if isinstance(w, QComboBox):
            w.setCurrentIndex(w.count() - 1)
        elif isinstance(w, QCheckBox):
            w.toggle()
        else:
            w.setValue(w.value() + 1)
        left[name] = value(w)
        assert left[name] != before, name
    again = groups()
    assert len(left) == {"portraits": 17, "side": 19}[under] and {name: value(w) for name, w in controls(again).items()} == left
    assert elsewhere() == apart


# --- what a picture draws ------------------------------------------------------------------------


def test_data_is_kept_while_the_space_is_the_same(state, data, project):
    tid = int(state.embedding.track_ids[0])
    portrait, scales, weave = data.portrait(tid), data.scales(), data.tapestry(tid)
    assert data.portrait(tid) is portrait and data.scales() is scales and data.tapestry(tid) is weave
    assert data.portrait(tid, smooth=True) is not portrait and data.wheel(tid, 3) is not data.wheel(tid, 4)
    data.forget_weaves()                                            # the states have other colours: only the tapestries
    assert data.portrait(tid) is portrait and data.tapestry(tid) is not weave
    state.invalidate()
    state.load_embedding("all")                                     # read anew
    assert data.portrait(tid) is not portrait and data.scales() is not scales


def test_data_without_a_song_or_a_space(app, project):
    from hz441.gui.picture_data import NO_SONG, NO_SPACE, PictureData
    from hz441.gui.state import AppState

    state = AppState(project)
    data = PictureData(state)

    def nothing(tid):
        made = (data.portrait(tid), data.lead(tid), data.wheel(tid), data.tapestry(tid), data.key_path(tid), data.part_levels(tid))
        return all(x is None for x in made) and data.row_lengths(tid) == []

    assert nothing(1) and data.scales() is None and data.nothing() == data.why_no_leader(1) == NO_SPACE
    state.load_embedding("all")
    assert nothing(-1) and nothing(10**6) and data.nothing() == data.why_no_leader(-1) == NO_SONG
    state.shutdown()


def test_tapestry_rows(state, data):
    from hz441.gui.picture_data import Rows

    tid = int(state.embedding.track_ids[0])
    own = data.wheel(tid).group
    assert data.tapestry(tid).layout.group == own and data.tapestry(tid, Rows(group=5)).layout.group == 5
    assert data.tapestry(tid, Rows(bars=2)).layout.width == 2 * own
    row = data.tapestry(tid, Rows(beats=13), ("state", "loudness"), "space")
    assert row.layout.width == 13 and [s.key for s in row.strands] == ["state", "loudness"] and row.scale == "space"
    assert data.row_lengths(tid, 4, 0, period=24) == [(4, "a group"), (8, "2 groups"), (16, "4 groups"),
                                                      (24, "6 groups, the repeat period"), (32, "8 groups")]
    assert (31, "the repeat period") in data.row_lengths(tid, 4, 0, period=31)


# --- the herbarium's songs -----------------------------------------------------------------------


def test_herbarium_options(state):
    from hz441.gui.herbarium import HerbariumOptions

    group = HerbariumOptions(state)
    told = _heard(group)
    pick(group.order, "year")
    group.size.setValue(160)
    pick(group.songs, "checked")
    assert told == ["changed"] * 3 and group.chooser.pool_ids() == list(state.shown)
    assert _shown(group, "sound", True) == {"songs", "order", "size"} and _shown(group, "sound", False) == set()


def test_order_of_songs(state, data, monkeypatch):
    """By tags, by a measure of the pictures, by a song statistic; those without a value last, as they were."""
    from hz441.gui.herbarium import HARMONY_ORDERS, PORTRAIT_ORDERS, RHYTHM_ORDERS, SongOrder

    order, emb = SongOrder(data), state.embedding
    ids = [int(t) for t in emb.track_ids]
    tags = {ids[0]: ("b", "z", 2, 1999), ids[1]: ("B", "y", 1, None), ids[2]: ("a", "x", 1, 1970), ids[3]: ("c", "w", 1, None)}
    tagged = {t: dataclasses.replace(tr, artist=tags[t][0], title=tags[t][1], album="", tracknumber=tags[t][2], year=tags[t][3])
              for t, tr in state.project.tracks().items() if t in tags}
    monkeypatch.setattr(state.project, "tracks", lambda: tagged)
    four = ids[:4]
    assert order.songs(four, "artist") == [ids[2], ids[1], ids[0], ids[3]]              # an album in the order of its tracks
    assert order.songs(four, "title") == [ids[3], ids[2], ids[1], ids[0]]
    assert order.songs(four, "year") == [ids[2], ids[0], ids[1], ids[3]]
    assert order.songs([*four, 10**6], "year") == order.songs(four, "year")             # not in the space
    seconds = {t: emb.durations[emb.rows(t)].sum() for t in ids}
    assert order.songs(None, "duration") == sorted(ids, key=seconds.get)
    keys = [*PORTRAIT_ORDERS, *(f"rhythm.{k}" for k in RHYTHM_ORDERS), *(f"harmony.{k}" for k in HARMONY_ORDERS), "songstat.duration"]
    for key in keys:
        values = dict(zip(ids, order.values(ids, key)))
        got = [values[t] for t in order.songs(None, key)]
        known = [v for v in got if np.isfinite(v)]
        assert known and known == sorted(known) and got[:len(known)] == known, key
    stats = state.song_stats(emb)
    assert list(order.values(ids[::-1], "songstat.duration")) == [stats.column("duration")[stats.row(t)] for t in ids[::-1]]


def test_order_waits_for_the_statistics(state, data, monkeypatch):
    """While they are computed the songs are by artist; then it is told that they are ready."""
    from hz441.gui.herbarium import SongOrder

    waiting, told = [], []
    monkeypatch.setattr(state, "song_stats_soon", lambda emb, jobs, done: waiting.append(done))
    order = SongOrder(data, jobs=object(), ready=lambda: told.append(True))
    ids = [int(t) for t in state.embedding.track_ids]
    assert order.values(ids, "songstat.bpm") is None and sorted(order.songs(None, "songstat.bpm")) == sorted(ids)
    waiting[0](None)
    assert told == [True]


# --- the pictures --------------------------------------------------------------------------------


@pytest.fixture
def pictures(data):
    from hz441.gui.picture_options import PictureOptions
    from hz441.gui.pictures import pictures_of

    options = PictureOptions()
    return options, pictures_of(data, options)


@pytest.mark.parametrize("name", ["sound", "wheel", "tapestry", "keypath"])
def test_two_songs_side_by_side(state, pictures, name):
    """A picture shows a song in each view, draws both again when an option changes, and leaves alone a view it was told to forget."""
    options, picture = pictures[0], pictures[1][name]
    one, two = (int(t) for t in state.embedding.track_ids[:2])
    a, b = picture.view(), picture.view()
    picture.put(a, one)
    picture.put(b, two)
    assert (a.drawn.track_id, b.drawn.track_id) == (one, two) and a.title == state.label(one) and b.title == state.label(two)
    told = []
    picture.changed.connect(lambda: told.append(name))
    before = a.drawn, b.drawn
    edit = {"sound": lambda: pick(options.portrait.ribbon, "smooth"), "wheel": lambda: pick(options.fold.group_box, 5),
            "tapestry": lambda: pick(options.weave.bars, 1), "keypath": lambda: pick(options.key_path.path, "sections")}[name]
    edit()
    assert a.drawn is not before[0] and b.drawn is not before[1] and told == [name]
    assert (a.drawn.track_id, b.drawn.track_id) == (one, two)
    picture.put(a, two)                                             # another song in the same view
    assert a.drawn is b.drawn
    left = b.drawn
    picture.forget(b)
    {"sound": lambda: pick(options.portrait.ribbon, "hairy"), "wheel": lambda: pick(options.fold.group_box, 3),
     "tapestry": lambda: pick(options.weave.bars, 2), "keypath": lambda: pick(options.key_path.path, "chords")}[name]()
    assert b.drawn is left and a.drawn is not left
    picture.put(a, -1)
    assert a.drawn is None and a.message.startswith("No song") and b.drawn is left
    make, paint = picture.thumbnail()
    assert make(one) is not None and make(-1) is None and callable(paint)


def test_options_of_the_large_picture_leave_the_small_alone(pictures):
    options, made = pictures
    told = []
    for name, picture in made.items():
        picture.changed.connect(lambda name=name: told.append(name))
    options.portrait.others.setChecked(True)
    pick(options.wheel.colour, "parts")
    pick(options.weave.scale, "space")
    pick(options.band.rings, "every")
    assert not told
    pick(options.fold.group_box, 3)
    pick(options.portrait.ribbon, "smooth")
    assert sorted(told) == ["band", "lead", "sound", "tapestry", "wheel"]


def test_chords_of_two_portraits(app, state, pictures):
    """The chords of each song come when they are worked out; hidden at once in both."""
    picture = pictures[1]["sound"]
    views = [picture.view(), picture.view()]
    for view, tid in zip(views, state.embedding.track_ids[:2]):
        picture.put(view, int(tid))
    _wait(app, lambda: all(view.chords is not None for view in views))
    kept = [view.chords for view in views]
    state.chords.set_options(dataclasses.replace(state.chords.options, lighten=0.1))       # a colour: nothing to find
    assert all(view.chord_options.lighten == 0.1 and view.chords is chords for view, chords in zip(views, kept))
    state.chords.set_options(dataclasses.replace(state.chords.options, show="off"))
    assert all(view.chord_options.show == "off" for view in views)


def test_try_is_for_one_song(app, state, pictures):
    """The row lengths worth trying are the offered song's, its repeat period once it is known; none when there is no song."""
    options, made = pictures
    tid, group = int(state.embedding.track_ids[0]), options.weave
    made["tapestry"].offer(tid)

    def texts():
        return [a.text() for a in group.suggest.menu().actions()]

    assert texts()[-1].startswith("The repeat period: being worked out")
    _wait(app, lambda: not texts()[-1].startswith("The repeat"))
    first = made["tapestry"].data.fold(tid)[0]
    assert texts()[0] == f"{first} beats (a group)"
    pick(options.fold.group_box, 7)
    assert texts()[0] == "7 beats (a group)"
    made["tapestry"].offer(-1)
    assert texts() == []


def test_a_wheel_needs_the_drums(state, pictures):
    from hz441.gui.picture_data import NO_PERCUSSION

    state.embedding.percussive, kept = None, state.embedding.percussive
    try:
        view = pictures[1]["wheel"].view()
        pictures[1]["wheel"].put(view, int(state.embedding.track_ids[0]))
        assert view.drawn is None and view.message == NO_PERCUSSION
    finally:
        state.embedding.percussive = kept


def test_the_leader_changes_with_the_parts(state, pictures, monkeypatch):
    """Songs separated or read meanwhile: every view of who leads is drawn again, and the herbarium."""
    options, picture = pictures[0], pictures[1]["lead"]
    tid = ids_by_label(state.project, state.embedding)["mixed"]
    view = picture.view()
    picture.put(view, tid)
    assert view.drawn is None and view.message == picture.data.why_no_leader(tid) and not view.others
    asked, told = [], []
    monkeypatch.setattr(picture.data, "lead", lambda t, *how: asked.append((t, *how)))
    picture.changed.connect(lambda: told.append(True))
    state.partsChanged.emit()
    state.partNotesRead.emit()
    state.notesHeard.emit()
    assert asked == [(tid, False, True)] * 3 and len(told) == 3
    options.portrait.others.setChecked(True)
    assert view.others and len(told) == 3
    options.portrait.finer.setChecked(False)
    assert asked[-1] == (tid, False, False) and len(told) == 4


@pytest.mark.parametrize("closed", [False, True])
def test_chords_that_come_after_the_end_reach_nobody(app, state, monkeypatch, closed):
    """The window closes while a song's chords are being worked out: its views are gone when they come."""
    from hz441.gui import chord_finder

    finder, tid, told, found = state.chords, ids_by_label(state.project, state.embedding)["mixed"], [], chord_finder.C.song_distances
    finder.answered.connect(told.append)
    monkeypatch.setattr(chord_finder.C, "song_distances", lambda *a: (time.sleep(0.2), found(*a))[1])
    assert finder.answer(tid) is None
    if closed:
        finder.shutdown()
    end = time.monotonic() + 20
    while finder._pending and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert not finder._pending and told == ([] if closed else [finder.key(tid)])
