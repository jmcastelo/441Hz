"""Songs side by side (M50): the grid that places cells and names, the names, the controls and the views, each alone; then the panel
they make together."""

import os
import time
from types import SimpleNamespace

import pytest
from helpers import pick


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
    state.chords.shutdown()


@pytest.fixture
def ids(state):
    return [int(t) for t in state.embedding.track_ids]


def _wait(app, done, seconds=20.0):
    until = time.monotonic() + seconds
    while time.monotonic() < until and not done():
        app.processEvents()
        time.sleep(0.002)
    assert done()


# --- the grid ------------------------------------------------------------------------------------


@pytest.fixture
def grid(app):
    """(a grid of 600 × 500, what makes it show so many columns and rows of plain cells)."""
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QWidget

    from hz441.gui.picture_grid import PictureGrid

    class Name(QWidget):
        def sizeHint(self):
            return QSize(70, 40)

    grid = PictureGrid()
    grid.resize(600, 500)

    def lay(across, down):
        over, beside = [Name() for _ in range(across)], [Name() for _ in range(down)]
        grid.lay(over, beside, {(c, r): QWidget() for c in range(across) for r in range(down)})
        app.processEvents()

    grid.show()
    yield grid, lay
    grid.close()


def _place(grid, w):
    """Where a widget is seen on the grid: (left, top)."""
    from PySide6.QtCore import QPoint

    at = w.mapTo(grid, QPoint(0, 0))
    return at.x(), at.y()


def test_the_largest_cells_that_fit():
    from hz441.gui.picture_grid import GAP, SMALLEST, fitted

    assert fitted(1000, 500, 2, 1) == (1000 - GAP) // 2                 # the width decides …
    assert fitted(1000, 500, 1, 1) == 500                              # … or the height
    assert fitted(1000, 1000, 3, 2) == (1000 - 2 * GAP) // 3
    assert fitted(1000, 500, 9, 1) == fitted(1000, 500, 1, 9) == fitted(0, 0, 1, 1) == fitted(1000, 500, 0, 3) == SMALLEST


def test_everything_in_sight(grid):
    """As large as fits beside the names, each under and beside its own, without scroll bars; and again after another size."""
    from hz441.gui.picture_grid import GAP

    grid, lay = grid
    lay(2, 1)
    side = grid.cell()
    assert side == (600 - 70 - GAP) // 2
    assert not grid.horizontalScrollBar().isVisible() and not grid.verticalScrollBar().isVisible()
    for (c, r), w in grid.cells.items():
        assert _place(grid, w) == (70 + c * (side + GAP), 40 + r * (side + GAP)) and w.width() == w.height() == side
    assert [_place(grid, w) for w in grid.over.widgets] == [(70, 0), (70 + side + GAP, 0)] and grid.over.widgets[0].width() == side
    assert _place(grid, grid.beside.widgets[0]) == (0, 40) and grid.beside.widgets[0].height() == side
    grid.resize(900, 700)
    assert grid.cell() == (900 - 70 - GAP) // 2 == grid.cells[1, 0].width()


def test_names_stay_in_sight(grid):
    """Too many to fit: the cells keep their least size, and the names follow them in their own direction only."""
    from hz441.gui.picture_grid import SMALLEST

    grid, lay = grid
    lay(5, 4)
    assert grid.cell() == SMALLEST and grid.horizontalScrollBar().isVisible() and grid.verticalScrollBar().isVisible()
    grid.horizontalScrollBar().setValue(130)
    grid.verticalScrollBar().setValue(90)
    for c, w in enumerate(grid.over.widgets):
        assert _place(grid, w) == (_place(grid, grid.cells[c, 0])[0], 0)
    for r, w in enumerate(grid.beside.widgets):
        assert _place(grid, w) == (0, _place(grid, grid.cells[0, r])[1])
    assert _place(grid, grid.cells[0, 0]) == (70 - 130, 40 - 90)


def test_a_size_of_ones_own(grid):
    grid, lay = grid
    lay(2, 1)
    fits = grid.cell()
    grid.set_side(300)
    assert grid.cell() == grid.cells[1, 0].height() == 300
    grid.set_side(0)
    assert grid.cell() == grid.cells[1, 0].height() == fits


def test_what_goes_is_hidden(grid):
    from PySide6.QtWidgets import QWidget

    grid, lay = grid
    lay(2, 1)
    stays, goes, name = grid.cells[0, 0], grid.cells[1, 0], grid.over.widgets[1]
    grid.lay(grid.over.widgets[:1], grid.beside.widgets, {(0, 0): stays})
    assert stays.isVisible() and not goes.isVisible() and not name.isVisible()
    grid.lay([], [], {})
    assert not stays.isVisible() and grid.board.width() == 0
    assert not [w for w in grid.board.findChildren(QWidget) if w.isVisible()]


# --- the names -----------------------------------------------------------------------------------


def test_wrapped(app):
    from PySide6.QtGui import QFont, QFontMetrics

    from hz441.gui.side_names import wrapped

    fm = QFontMetrics(QFont())
    text = "The Girl From Ipanema (45 rpm Issue)"
    assert wrapped(text, fm, 2000, 2) == [text] and wrapped("", fm, 100, 2) == []
    two = wrapped(text, fm, fm.horizontalAdvance("The Girl From Ipanema "), 2)
    assert two == ["The Girl From Ipanema", "(45 rpm Issue)"]
    narrow = fm.horizontalAdvance("The Girl From ")
    cut = wrapped(text, fm, narrow, 2)
    assert cut[0] == "The Girl From" and cut[1].startswith("Ipanema") and cut[1].endswith("…")
    assert all(fm.horizontalAdvance(line) <= narrow for line in cut)
    assert wrapped("Llanfairpwllgwyngyll", fm, 40, 3)[0].endswith("…")              # a word wider than the line


def test_a_songs_name(app):
    """What tells two takes apart; clicks; a song without tags goes by its file's name."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor
    from PySide6.QtTest import QTest

    from hz441.gui.side_names import SongName

    track = SimpleNamespace(id=7, title="Giant Steps", artist="John Coltrane", album="Giant Steps", duration=286.4, path="/a/b.flac")
    name = SongName(track, QColor("#4e9cf5"))
    assert name.lines(400) == [("Giant Steps", True), ("John Coltrane", False), ("4:46 · Giant Steps", False)]
    asked = []
    name.clicked.connect(lambda t: asked.append(("focus", t)))
    name.doubleClicked.connect(lambda t: asked.append(("play", t)))
    name.resize(200, 80)
    name.show()
    QTest.mouseClick(name, Qt.MouseButton.RightButton)
    QTest.mouseClick(name, Qt.MouseButton.LeftButton)
    QTest.mouseDClick(name, Qt.MouseButton.LeftButton)
    assert asked[0] == ("focus", 7) and asked[-1] == ("play", 7) and asked.count(("play", 7)) == 1
    plain = name.grab().toImage()
    name.set_marks(True, False)
    focused = name.grab().toImage()
    name.set_marks(False, True)
    assert plain != focused != name.grab().toImage() != plain
    bare = SongName(SimpleNamespace(id=8, title=None, artist=None, album=None, duration=None, path="/a/some take.flac"), QColor("red"))
    assert bare.lines(400) == [("some take", True)]
    name.close()


# --- the controls --------------------------------------------------------------------------------


THREE = {"sound": ("The sound", ""), "lead": ("Who leads", ""), "keypath": ("Key path", "")}


def test_the_choice_of_pictures(app):
    """At least one stays ticked; the choice is remembered, without pictures that are no more."""
    from PySide6.QtCore import QSettings

    from hz441.gui.side_options import PictureChooser

    box = PictureChooser(THREE)
    told = []
    box.changed.connect(lambda: told.append(box.chosen()))
    assert box.chosen() == ("lead",)                                    # of the first ones, those there are
    box.boxes["keypath"].click()
    box.boxes["sound"].click()
    assert told == [("lead", "keypath"), ("sound", "lead", "keypath")]  # in the order of the form, not of the clicks
    box.choose(["lead"])
    box.boxes["lead"].click()                                           # the last one
    assert box.chosen() == ("lead",) and box.boxes["lead"].isChecked() and len(told) == 3
    box.choose(["sound", "keypath"])
    assert PictureChooser(THREE).chosen() == ("sound", "keypath")
    QSettings().setValue("side/pictures", "keypath,gone")
    assert PictureChooser(THREE).chosen() == ("keypath",)
    QSettings().setValue("side/pictures", "gone")
    assert PictureChooser(THREE).chosen() == ("lead",)


def test_the_form_opens(app):
    from hz441.gui.side_options import PictureChooser

    box = PictureChooser(THREE)
    box.show()
    box.click()
    assert box.form.isVisible() and all(b.isVisible() for b in box.form.children() if hasattr(b, "isChecked"))
    box.form.close()
    box.close()


def test_the_way_and_the_size(app):
    from hz441.gui.side_options import FIT, SideOptions

    options = SideOptions(THREE)
    ways, sides = [], []
    options.changed.connect(lambda: ways.append(options.across()))
    options.sideChanged.connect(sides.append)
    assert options.across() and options.side() == 0 and options.size_box.text() == "Fit"
    pick(options.way, "down")
    options.size_box.stepUp()
    options.size_box.setValue(320)
    options.size_box.setValue(FIT)
    assert ways == [False] and sides == [200, 320, 0]
    options.size_box.setValue(260)
    options.pictures.choose(["sound"])
    again = SideOptions(THREE)
    assert ways == [False, False] and not again.across() and again.side() == 260 and again.pictures.chosen() == ("sound",)


def test_how_many_songs(app):
    from hz441.gui.side_options import SideOptions

    options = SideOptions(THREE)
    said = []
    for shown, checked in ((0, 0), (1, 1), (3, 3), (24, 680)):
        options.tell_songs(shown, checked)
        said.append(options.count.text())
    assert said == ["0 checked songs", "1 checked song", "3 checked songs", "24 of 680 checked songs"]


# --- the views -----------------------------------------------------------------------------------


class _Drawn:
    """A picture that only notes what it is asked."""

    def __init__(self, view):
        self.view, self.shown, self.put_ = view, {}, []

    def put(self, view, tid):
        self.shown[view] = tid
        self.put_.append(tid)

    def forget(self, view):
        self.shown.pop(view)


@pytest.fixture
def views(app):
    from hz441.gui.portrait_view import PortraitView
    from hz441.gui.side_by_side import SideViews

    made = SideViews({"a": _Drawn(PortraitView), "b": _Drawn(PortraitView)})
    yield made
    made.stop()


def test_a_view_for_each_song_and_picture(app, views):
    """Those that stay are not drawn again; those that go are forgotten by their picture."""
    a, b = views.pictures.values()
    views.go()
    views.keep([1, 2], ["a", "b"])
    _wait(app, views.full)
    assert set(views.views) == {(1, "a"), (2, "a"), (1, "b"), (2, "b")} and a.put_ == b.put_ == [1, 2]
    stays = views.views[2, "a"]
    assert not stays.titled and not stays.legend
    views.keep([2, 3], ["a"])
    _wait(app, views.full)
    assert views.views[2, "a"] is stays and set(views.views) == {(2, "a"), (3, "a")}
    assert a.put_ == [1, 2, 3] and set(a.shown.values()) == {2, 3} and not b.shown
    views.fill_again()                                                  # another space
    _wait(app, views.full)
    assert a.put_ == [1, 2, 3, 2, 3]


def test_nothing_is_drawn_until_told(app, views):
    a = views.pictures["a"]
    views.keep([1, 2], ["a"])
    for _ in range(5):
        app.processEvents()
    assert not a.put_ and not views.full() and len(views.views) == 2
    views.go()
    app.processEvents()
    views.stop()
    drawn = len(a.put_)
    for _ in range(5):
        app.processEvents()
    assert len(a.put_) == drawn < 2 or views.full()
    views.keep([2], ["a"])                                              # one that waited is no longer wanted
    views.go()
    _wait(app, views.full)
    assert a.put_[-1] == 2


def test_those_in_sight_come_first(app, views):
    views.keep([1, 2, 3], ["a"])
    seen = views.views[3, "a"]
    seen.show()
    app.processEvents()
    views.go()
    _wait(app, views.full)
    assert views.pictures["a"].put_ == [3, 1, 2]
    seen.close()


def test_the_playhead_of_one_song(app, views):
    views.go()
    views.keep([1, 2], ["a", "b"])
    views.set_playhead(2, 12.5)
    assert {key: view.playhead for key, view in views.views.items()} == {(1, "a"): None, (1, "b"): None, (2, "a"): 12.5, (2, "b"): 12.5}
    _wait(app, views.full)
    views.set_playhead(3, 4.0)
    assert all(view.playhead is None for view in views.views.values())
    views.keep([3], ["a"])                                              # a song that plays already
    _wait(app, views.full)
    assert views.views[3, "a"].playhead == 4.0


def test_a_view_without_its_title(app):
    """The picture takes the line of the title that stands elsewhere."""
    from hz441.gui.portrait_view import TITLE, PortraitView
    from hz441.gui.tapestry_view import TapestryView

    view = PortraitView()
    _x, middle, radius = view._frame(300, 300)
    view.set_titled(False)
    _x, higher, larger = view._frame(300, 300)
    assert higher == 150 == middle - TITLE / 2 and larger == pytest.approx(radius * 300 / (300 - TITLE))
    woven = TapestryView()
    _x, top, _w, high = woven._area(300, 300)
    woven.set_titled(False)
    assert woven._area(300, 300)[1] == top - TITLE and woven._area(300, 300)[3] == high + TITLE


# --- the panel -----------------------------------------------------------------------------------


@pytest.fixture
def panel(app, state):
    from hz441.gui.side_by_side import SideBySidePanel

    panel = SideBySidePanel(state)
    panel.resize(1000, 800)
    yield panel
    panel.close()


def _shown(app, panel):
    panel.show()
    _wait(app, panel.views.full)
    return panel.grid


def test_the_checked_songs_in_the_pictures(app, state, ids, panel):
    """The songs in the order in which they were checked, from left to right or from the top down."""
    state.set_shown([ids[2], ids[0]])
    panel.options.pictures.choose(["wheel", "keypath"])
    grid = _shown(app, panel)
    assert [n.track_id for n in grid.over.widgets] == [ids[2], ids[0]] and [n.text() for n in grid.beside.widgets] == ["Rhythm wheel", "Key path"]
    where = {at: (type(v).__name__, v.drawn.track_id) for at, v in grid.cells.items()}
    assert where == {(0, 0): ("WheelView", ids[2]), (1, 0): ("WheelView", ids[0]), (0, 1): ("KeyPathView", ids[2]), (1, 1): ("KeyPathView", ids[0])}
    kept = dict(panel.views.views)
    pick(panel.options.way, "down")
    assert [n.track_id for n in grid.beside.widgets] == [ids[2], ids[0]] and [n.text() for n in grid.over.widgets] == ["Rhythm wheel", "Key path"]
    assert grid.cells[1, 0].drawn.track_id == ids[2] and type(grid.cells[1, 0]).__name__ == "KeyPathView"
    assert panel.views.views == kept and panel.views.full()             # only moved
    state.set_shown([ids[0], ids[1]])
    _wait(app, panel.views.full)
    assert [n.track_id for n in grid.beside.widgets] == [ids[0], ids[1]] and panel.views.views[ids[0], "wheel"] is kept[ids[0], "wheel"]
    assert all(v.isVisible() for v in grid.cells.values())


def test_no_more_songs_than_fit_the_eye(app, state, ids, panel, monkeypatch):
    from hz441.gui import side_by_side

    monkeypatch.setattr(side_by_side, "MOST", 2)
    state.set_shown(ids[:4])
    grid = _shown(app, panel)
    assert [n.track_id for n in grid.over.widgets] == ids[:2] and panel.options.count.text() == "2 of 4 checked songs"


def test_no_song_or_no_space(app, project, panel, state, ids):
    from hz441.gui.picture_data import NO_SPACE
    from hz441.gui.side_by_side import NOTHING_CHECKED, SideBySidePanel
    from hz441.gui.state import AppState

    state.set_shown([])
    panel.show()
    assert panel.stack.currentWidget() is panel.message and panel.message.text() == NOTHING_CHECKED
    state.set_shown(ids[:1])
    assert panel.stack.currentWidget() is panel.grid
    bare = AppState(project)
    other = SideBySidePanel(bare)
    other.show()
    assert other.stack.currentWidget() is other.message and other.message.text() == NO_SPACE
    other.close()
    bare.chords.shutdown()


def test_hidden_it_does_nothing(app, state, ids, panel, monkeypatch):
    """What changes meanwhile is drawn when the panel is seen again."""
    made = []
    keep = panel.views.keep
    monkeypatch.setattr(panel.views, "keep", lambda *a: (made.append(a[0]), keep(*a)))
    state.set_shown(ids[:2])
    state.set_shown(ids[:3])
    app.processEvents()
    assert not made and not panel.views.views
    _shown(app, panel)
    assert made == [ids[:3]]
    panel.hide()
    state.set_shown(ids[:1])
    assert len(made) == 1
    panel.show()
    assert made == [ids[:3], ids[:1]]
    panel.hide()
    panel.show()                                                        # nothing had changed
    assert len(made) == 2


def test_another_space(app, state, ids, panel):
    state.set_shown(ids[:2])
    panel.options.pictures.choose(["keypath"])
    grid = _shown(app, panel)
    view = grid.cells[0, 0]
    before = view.drawn
    state.invalidate()
    state.load_embedding("all")                                         # read anew
    _wait(app, panel.views.full)
    assert grid.cells[0, 0] is view and view.drawn is not before and view.drawn.track_id == ids[0]


def test_clicks_and_the_song_that_plays(app, state, ids, panel):
    """A picture plays its moment, a name focuses or plays its song; the playhead and the marks go with the song that plays."""
    state.set_shown(ids[:2])
    panel.options.pictures.choose(["sound", "tapestry"])
    grid = _shown(app, panel)
    played, sought = [], []
    state.excerptsRequested.connect(lambda ex, _k: played.append(ex))
    state.seekRequested.connect(lambda t, s: sought.append((t, s)))
    grid.cells[1, 0].beatClicked.emit(ids[1], 3.0, 0.5)
    grid.cells[1, 1].beatDoubleClicked.emit(ids[1], 4.0)
    grid.over.widgets[0].doubleClicked.emit(ids[0])
    assert played == [[(ids[1], 3.0, 3.5)]] and sought == [(ids[1], 4.0), (ids[0], 0.0)]
    grid.over.widgets[1].clicked.emit(ids[1])
    assert state.focus == ids[1] and [(n.focused, n.playing) for n in grid.over.widgets] == [(False, False), (True, False)]
    state.set_current_track(ids[0], 2.0)
    assert [(n.focused, n.playing) for n in grid.over.widgets] == [(False, True), (True, False)]
    state.set_position(6.5)
    assert {at: v.playhead for at, v in grid.cells.items()} == {(0, 0): 6.5, (0, 1): 6.5, (1, 0): None, (1, 1): None}


def test_names_follow_the_library(app, state, ids, panel, monkeypatch):
    """Other tags: the names are made again."""
    import dataclasses

    state.set_shown(ids[:1])
    grid = _shown(app, panel)
    tracks = {t: dataclasses.replace(track, title="Another") for t, track in state.project.tracks().items()}
    monkeypatch.setattr(state.project, "tracks", lambda: tracks)
    assert grid.over.widgets[0].title != "Another"
    state.libraryChanged.emit()
    assert grid.over.widgets[0].title == "Another" and grid.over.widgets[0].isVisible()


def test_options_of_its_own(app, state, ids, panel):
    """Other than those of Portraits, and as comparing needs them at first: a tapestry on the scale of the space."""
    from hz441.gui.portraits_panel import PortraitsPanel

    portraits = PortraitsPanel(state)
    assert (panel.how.weave.scale.currentData(), portraits.options.weave.scale.currentData()) == ("space", "song")
    pick(panel.how.portrait.ribbon, "smooth")
    pick(portraits.options.fold.group_box, 5)
    assert not portraits.options.portrait.smooth() and panel.how.fold.group() is None


def test_its_place_in_the_window(app, project, monkeypatch):
    """Docked behind Portraits in Everything, pinned in Explore; it shares what the pictures draw; the window closes cleanly."""
    import sys

    from hz441.gui.app import MainWindow
    from hz441.gui.layout import LAYOUTS
    from hz441.gui.part_colours import GROUND

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))
    assert all("side" in spec for _tip, spec in LAYOUTS.values())
    w = MainWindow(project)
    w.resize(1600, 1000)
    w.show()
    docks = w.docking.docks
    for name, pinned in (("Everything", False), ("Explore", True)):
        w.docking.builtin[name].trigger()
        for _ in range(10):
            app.processEvents()
        assert docks["side"].isAutoHide() == pinned, name
        assert pinned or docks["side"].dockAreaWidget() is docks["portraits"].dockAreaWidget() and docks["portraits"].isCurrentTab()
    w.docking.builtin["Everything"].trigger()
    docks["side"].setAsCurrentTab()
    w.state.set_shown([int(t) for t in w.state.embedding.track_ids[:3]])
    _wait(app, lambda: w.side_by_side.views.full() and w.side_by_side.isVisible())
    side = w.side_by_side
    assert len(side.grid.cells) == 9 and side.pictures["wheel"].data is w.portraits.data
    w.state.set_shown(w.state.shown[:1])
    side.options.pictures.choose(["keypath"])
    side.options.size_box.setValue(200)
    app.processEvents()
    seen = side.grid.grab().toImage()                                   # the room beside the cells is as dark as they are
    dots = {seen.pixelColor(x, y).name() for x, y in ((2, 2), (seen.width() - 3, 2), (2, seen.height() - 3), (seen.width() - 3, seen.height() - 3))}
    assert dots == {GROUND.name()}
    w.close()
    assert not errors
