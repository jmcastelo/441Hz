"""Songs side by side (M50, step 2): what the colours of each picture stand for, beside its name; the form with its options; the grid
saved as an image. Each alone, then in the panel. The grid, the views and the panel itself: `test_gui_side_by_side.py`."""

import os
import time

import numpy as np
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
    state.shutdown()


@pytest.fixture
def ids(state):
    return [int(t) for t in state.embedding.track_ids]


@pytest.fixture
def pictures(state):
    """(their options, the pictures)."""
    from hz441.gui.picture_data import PictureData
    from hz441.gui.picture_options import PictureOptions
    from hz441.gui.pictures import pictures_of

    options = PictureOptions("side", scale="space")
    return options, pictures_of(PictureData(state), options)


@pytest.fixture
def panel(app, state, ids):
    """Two songs in every picture."""
    from hz441.gui.side_by_side import SideBySidePanel

    panel = SideBySidePanel(state)
    panel.options.pictures.choose(list(panel.pictures))
    state.set_shown(ids[:2])
    panel.resize(1000, 800)
    panel.show()
    _wait(app, panel.views.full)
    yield panel
    panel.form.close()
    panel.close()


def _wait(app, done, seconds=20.0):
    until = time.monotonic() + seconds
    while time.monotonic() < until and not done():
        app.processEvents()
        time.sleep(0.002)
    assert done()


def _portrait_led_by(tid, *names, behind=()):
    """A portrait of who leads: these, one after the other, and somebody who plays along."""
    from hz441.analysis.lead import SOLOISTS, Lead
    from hz441.analysis.lead_portrait import lead_portrait

    everybody, n = (*names, *behind, *SOLOISTS), 20 * len(names)
    lines = np.full((len(everybody), n), 60.0)
    lines[-2:] = np.nan                                                 # (the bass and the drums)
    lead = Lead(everybody, np.repeat(np.arange(len(names)), 20), lines, np.full(lines.shape, -10.0))
    return lead_portrait(tid, np.arange(n) * 0.5, np.full(n, 0.5), lead)


# --- a key, laid ---------------------------------------------------------------------------------


@pytest.fixture
def fm(app):
    from PySide6.QtGui import QFont, QFontMetricsF

    from hz441.gui.picture_keys import key_font

    return QFontMetricsF(key_font(QFont()))


def _said(pieces):
    return [p.what for p in pieces if isinstance(p.what, str)]


def test_a_key_is_laid_from_the_top(fm):
    """Bars with their ends beside them, then patches as many a line as fit, then notes on as many lines as they take."""
    from PySide6.QtGui import QColor

    from hz441.gui.picture_keys import Bar, Key, lay

    names = ("Voice", "Bass", "Electric guitar", "Piano")
    key = Key(bars=(("The drums", Bar((QColor("black"), QColor("white")), "soft", "hard")),),
              patches=tuple((name, QColor("red")) for name in names), notes=("A sound state has one colour in every song",))
    pieces = lay(key, fm, 140, 400)
    said = _said(pieces)
    assert said[:3] == ["The drums", "soft", "hard"] and said[3:7] == list(names) and " ".join(said[7:]) == key.notes[0] and len(said) > 8
    at = {p.what: p.at for p in pieces if isinstance(p.what, str)}
    strip = next(p.at for p in pieces if isinstance(p.what, Bar))
    assert at["soft"].right() < strip.left() < strip.right() < at["hard"].left() and at["hard"].right() == pytest.approx(140)
    assert at["Voice"].top() == at["Bass"].top() < at["Electric guitar"].top() and at["Voice"].right() < at["Bass"].left()
    assert all(p.at.left() >= 0 and p.at.right() <= 140.01 for p in pieces)
    tops = [p.at.top() for p in pieces if isinstance(p.what, str)]
    assert tops == sorted(tops)


def test_names_under_their_places(fm):
    from hz441.gui.picture_keys import Key, hues, lay

    strip, *names = lay(Key(bars=(("Hue: the key", hues()),)), fm, 144, 400)[1:]
    assert [p.what for p in names] == ["C", "D", "E", "F♯", "A♭", "B♭"] and len(strip.what.colours) == 12
    for k, p in enumerate(names):
        assert p.at.center().x() == pytest.approx((2 * k + 0.5) * 12, abs=6) and p.at.top() >= strip.at.bottom() and p.at.left() >= 0


def test_a_key_without_room(fm):
    """The patches that are left out are counted, and there are no notes; without any room, nothing."""
    from PySide6.QtGui import QColor

    from hz441.gui.picture_keys import Key, lay

    key = Key(patches=tuple((f"Instrument {i}", QColor("red")) for i in range(9)), notes=("A note",))
    line = fm.height()
    assert len(_said(lay(key, fm, 100, 10 * line))) == 10
    said = _said(lay(key, fm, 100, 4 * line))
    assert said == ["Instrument 0", "Instrument 1", "Instrument 2", "+6"]
    for height in (0, 1.5 * line, 3 * line):
        assert all(p.at.bottom() <= height + 0.01 for p in lay(key, fm, 100, height))


# --- what each picture says ----------------------------------------------------------------------


def test_the_key_of_who_leads(state, ids, pictures, monkeypatch):
    """Those who lead in any of the songs shown, each once and always in the same order; the others when they are drawn."""
    from hz441.gui.part_colours import COLOURS

    options, made = pictures
    drawn = {ids[0]: _portrait_led_by(ids[0], "piano", "saxophone", behind=("organ",)), ids[1]: _portrait_led_by(ids[1], "voice", "piano"), ids[2]: None}
    lead = made["lead"]
    monkeypatch.setattr(lead.data, "lead", lambda tid, _smooth: drawn[tid])
    views = [lead.view() for _ in drawn]
    assert not lead.key().patches
    for view, tid in zip(views, drawn):
        lead.put(view, tid)
    assert lead.key().patches == (("Voice", COLOURS["voice"]), ("Saxophone", COLOURS["saxophone"]), ("Piano", COLOURS["piano"]))
    assert not lead.key().notes
    options.portrait.others.setChecked(True)
    assert [name for name, _ in lead.key().patches] == ["Voice", "Saxophone", "Piano", "Organ"] and lead.key().notes
    lead.forget(views[0])
    assert [name for name, _ in lead.key().patches] == ["Voice", "Piano"]


def test_the_key_of_the_sound(state, ids, pictures, monkeypatch):
    """The parts are named once a song has their lanes."""
    _options, made = pictures
    sound, levels = made["sound"], {ids[0]: None, ids[1]: np.full((4, 1), -10.0)}
    monkeypatch.setattr(sound.data, "part_levels", lambda tid: levels[tid])
    views = [sound.view() for _ in levels]
    sound.put(views[0], ids[0])
    assert not sound.key().patches and "Outside" not in " ".join(sound.key().same)
    sound.put(views[1], ids[1])
    assert [name for name, _ in sound.key().patches] == ["Voice", "The rest", "Bass", "Drums"]
    assert sound.key().own and [what for what, _ in sound.key().bars] == ["Hue: the key"]


def test_the_key_of_the_wheel(pictures):
    """The group is each song's own until one is chosen."""
    options, made = pictures
    auto = made["wheel"].key()
    assert [(bar.low, bar.high) for _, bar in auto.bars] == [("soft", "hard")]
    assert "once round" in auto.own[0] and len(auto.same) == 1
    pick(options.fold.group_box, 5)
    chosen = made["wheel"].key()
    assert not chosen.own and "5 beats" in chosen.same[1] and "Once round: 5 beats" in chosen.notes
    pick(options.wheel.colour, "parts")
    parts = made["wheel"].key()
    assert not parts.bars and "part A" in parts.own[0] and parts.notes[0].startswith("Colours")


def test_the_key_of_the_tapestry(pictures):
    """By its measures and its scale: with one measure, on the space's, its ends are given."""
    from hz441.gui.tapestry_view import value_text

    options, made = pictures
    tapestry = made["tapestry"]
    assert not tapestry.key().bars and "sound states" in tapestry.key().same[0] and "a row" in tapestry.key().own[0]
    options.weave.measures.set_keys(["loudness"])
    (what, bar), = tapestry.key().bars
    low, high = tapestry.data.weave_context().scale("loudness")
    assert what.startswith("Loudness") and (bar.low, bar.high) == (value_text("loudness", low), value_text("loudness", high))
    assert "loudness" in tapestry.key().same[0]
    pick(options.weave.scale, "song")
    (_, bar), = tapestry.key().bars
    assert (bar.low, bar.high) == ("low", "high") and "loudness" in tapestry.key().own[0] and not tapestry.key().same
    options.weave.measures.set_keys(["key", "part", "loudness", "brightness"])
    assert [what for what, _ in tapestry.key().bars] == ["Hue: the key", "Each measure"]
    pick(options.weave.layout, "sequential")
    assert f"a row: {options.weave.beats.value()} beats" in tapestry.key().same


def test_the_key_of_the_key_path(pictures):
    options, made = pictures
    assert not made["keypath"].key().bars and made["keypath"].key().notes
    pick(options.key_path.colour, "time")
    (_, bar), = made["keypath"].key().bars
    assert (bar.low, bar.high) == ("start", "end") and not made["keypath"].key().notes


# --- the name with its key -----------------------------------------------------------------------


def test_a_pictures_name(app):
    """It asks for the same room whatever the key, and for less without it."""
    from PySide6.QtGui import QColor

    from hz441.gui.picture_keys import Key
    from hz441.gui.side_names import PictureName

    name = PictureName("Who leads", "How it is read")
    name.resize(name.sizeHint())
    room, bare = name.sizeHint(), name.grab().toImage()
    name.set_key(Key(patches=(("Piano", QColor("#60a2ff")),)))
    assert name.sizeHint() == room and name.grab().toImage() != bare
    name.set_legend(False)
    assert name.sizeHint().width() < room.width() and name.sizeHint().height() < room.height()
    assert name.button.text().startswith("Who leads") and name.toolTip().startswith("How it is read")


# --- the form ------------------------------------------------------------------------------------


def test_the_form_of_a_picture(app, state):
    """Only what belongs to it, and what may be compared; another picture, another form."""
    from PySide6.QtWidgets import QPushButton

    from hz441.gui.picture_keys import Key
    from hz441.gui.picture_options import PictureOptions
    from hz441.gui.side_options import PictureForm

    how, button = PictureOptions("side"), QPushButton()
    button.show()
    form = PictureForm(how.groups, state.chords)

    def shown():
        controls = [(name, w) for group in (*how.groups, form) for name, w in vars(group).items() if hasattr(w, "isVisible")]
        return {name for name, w in controls if w.isVisible() and not name.startswith("_")} - {"compare"}

    form.open("sound", Key(same=("hue: the key",)), button)
    assert shown() == {"ribbon", "chords"} and "Hue: the key" in form.compare.text() and "own" not in form.compare.text()
    form.open("lead", Key(own=("thickness",)), button)
    assert shown() == {"ribbon", "others"} and "Thickness" in form.compare.text() and "every song" not in form.compare.text()
    form.open("wheel", Key(), button)
    assert shown() == {"group_box", "turn_box", "colour"}
    form.open("tapestry", Key(), button)
    assert shown() == {"layout", "bars", "measures", "scale", "group_box", "turn_box"}
    small = form.height()
    pick(how.weave.layout, "sequential")
    assert shown() == {"layout", "beats", "suggest", "measures", "scale", "group_box", "turn_box"}
    app.processEvents()
    assert form.height() > small                                        # as large as what it shows
    form.close()
    button.close()


def test_a_name_opens_its_options(app, state, ids, panel):
    """What is chosen there is drawn in every song, and only there; the key and the form tell of it."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.mouseClick(panel.heads["wheel"].button, Qt.MouseButton.LeftButton)
    assert panel.form.isVisible() and panel.form.picture == "wheel" and "Drums" not in panel.form.compare.text()
    others = {key: view.drawn for key, view in panel.views.views.items() if key[1] in ("sound", "keypath")}
    pick(panel.how.fold.group_box, 5)
    _wait(app, panel.views.full)
    assert {panel.views.views[tid, "wheel"].drawn.group for tid in ids[:2]} == {5}
    assert "Once round: 5 beats" in panel.heads["wheel"].view.key.notes and "5 beats" in panel.form.compare.text()
    assert all(panel.views.views[key].drawn is drawn for key, drawn in others.items())


def test_try_is_for_the_focused_song(app, state, ids, panel, monkeypatch):
    """… or for the first one, if the focused song is not among them."""
    offered = []
    monkeypatch.setattr(panel.pictures["tapestry"], "offer", offered.append)
    state.set_focus(ids[1])
    panel.heads["tapestry"].button.click()
    state.set_focus(ids[3])
    panel.heads["tapestry"].button.click()
    panel.heads["wheel"].button.click()
    assert offered == [ids[1], ids[0]]


def test_another_drawing_waits_its_turn(app, state, ids, panel, monkeypatch):
    """Other options do not stop the window: the pictures are drawn one at a time, and not while the panel is hidden."""
    drawn = []
    monkeypatch.setattr(panel.pictures["keypath"], "draw", lambda _view, tid: drawn.append(tid))
    pick(panel.how.key_path.path, "sections")
    pick(panel.how.key_path.colour, "time")
    assert not drawn
    _wait(app, panel.views.full)
    assert drawn == ids[:2]                                             # once, for both changes
    panel.hide()
    pick(panel.how.key_path.colour, "parts")
    for _ in range(5):
        app.processEvents()
    assert len(drawn) == 2
    panel.show()
    _wait(app, panel.views.full)
    assert drawn == ids[:2] * 2


# --- keys in the panel ---------------------------------------------------------------------------


def test_keys_follow_the_songs(app, state, ids, panel, monkeypatch):
    """Who leads is told of the songs shown, also when their parts come later; the names stay the same widgets."""
    head, led = panel.heads["lead"], {}
    monkeypatch.setattr(panel.pictures["lead"].data, "lead", lambda tid, _smooth: led.get(tid))
    names = lambda: [name for name, _ in head.view.key.patches]
    assert not names()
    led.update({ids[0]: _portrait_led_by(ids[0], "violins"), ids[1]: _portrait_led_by(ids[1], "trumpet")})
    state.partsChanged.emit()
    _wait(app, panel.views.full)
    assert names() == ["Trumpet", "Violins"]
    state.set_shown(ids[:1])
    assert names() == ["Violins"] and head in panel.grid.beside.widgets and head.isVisible()


def test_lanes_that_come_later(app, state, ids, panel, monkeypatch):
    """The parts are named in the key of the sound as soon as they are drawn."""
    head, data = panel.heads["sound"], panel.pictures["sound"].data
    assert not head.view.key.patches
    monkeypatch.setattr(data, "part_levels", lambda tid: np.full((4, len(data.portrait(tid).times)), -10.0))
    state.partsChanged.emit()
    assert [name for name, _ in head.view.key.patches] == ["Voice", "The rest", "Bass", "Drums"]


def test_without_legends(app, panel):
    """Larger pictures, if their names are narrower than the legends; remembered."""
    from hz441.gui.side_options import SideOptions

    panel.options.pictures.choose(["wheel", "river"])
    head, wide = panel.heads["wheel"], panel.grid.margins()[0]
    assert head.view.isVisible()
    panel.options.legend.click()
    assert not head.view.isVisible() and panel.grid.margins()[0] < wide
    pick(panel.options.way, "down")
    low = panel.grid.margins()[1]
    panel.options.legend.click()
    assert head.view.isVisible() and panel.grid.margins()[1] > low
    panel.options.legend.click()
    assert not SideOptions({"wheel": ("", "")}).legend.isChecked()


# --- the image -----------------------------------------------------------------------------------


def test_how_fine_an_image():
    """Twice as fine as the screen, but no larger than can be drawn and kept."""
    from hz441.gui.image_file import FINE, LONGEST, MOST, fineness

    assert fineness(1000, 800) == FINE
    assert fineness(20_000, 300) == LONGEST / 20_000
    wide, high = (x * fineness(14_000, 9_000) for x in (14_000, 9_000))
    assert wide * high == pytest.approx(MOST) and wide / high == pytest.approx(14 / 9)


@pytest.mark.qt_warns("could not open output device|begin.*Returned false")
def test_a_drawing_in_a_file(app, tmp_path):
    from PySide6.QtCore import QRectF, QSettings
    from PySide6.QtGui import QColor, QImage

    from hz441.gui.image_file import FOLDER, write

    def paint(p):
        p.fillRect(QRectF(0, 0, 40, 30), QColor("#102030"))
        p.fillRect(QRectF(20, 0, 20, 30), QColor("#a0b0c0"))

    write(str(tmp_path / "a.png"), 40, 30, paint, scale=2)
    image = QImage(str(tmp_path / "a.png"))
    assert (image.width(), image.height()) == (80, 60) and image.pixelColor(39, 59).name() == "#102030" and image.pixelColor(41, 0).name() == "#a0b0c0"
    write(str(tmp_path / "a.svg"), 40, 30, paint, scale=2, title="Two songs")
    text = (tmp_path / "a.svg").read_text()
    assert 'viewBox="0 0 40 30"' in text and "Two songs" in text and "#a0b0c0" in text
    assert QSettings().value(FOLDER) == str(tmp_path)
    for ending in ("png", "svg"):
        with pytest.raises(OSError):
            write(str(tmp_path / "nowhere" / f"a.{ending}"), 40, 30, paint)


def test_where_to_save(app, tmp_path, monkeypatch):
    """In the last folder; an ending is added if it has none that is known; None if it is given up."""
    from PySide6.QtCore import QSettings

    from hz441.gui import image_file

    asked, answers = [], iter([str(tmp_path / "x"), str(tmp_path / "x.svg"), ""])
    monkeypatch.setattr(image_file.QFileDialog, "getSaveFileName", lambda _parent, what, start, _kinds: (asked.append((what, start)), (next(answers), ""))[1])
    QSettings().setValue(image_file.FOLDER, str(tmp_path))
    assert [image_file.ask(None, "it", "Naima") for _ in range(3)] == [str(tmp_path / "x.png"), str(tmp_path / "x.svg"), None]
    assert asked[0] == ("Save it", str(tmp_path / "Naima.png"))


@pytest.mark.slow("draws all the pictures")
def test_all_of_it_is_saved(app, state, ids, panel, tmp_path, monkeypatch):
    """Also what is out of sight and what still waits, with the names; without the marks of the program."""
    from PySide6.QtGui import QImage

    from hz441.gui import image_file, side_by_side, side_image
    from hz441.gui.part_colours import GROUND

    monkeypatch.setattr(side_by_side.QMessageBox, "warning", lambda *said: pytest.fail(said[-1]))
    panel.options.size_box.setValue(320)
    state.set_shown(ids[:4])
    assert not panel.views.full() and panel.grid.verticalScrollBar().maximum() > 0
    path = tmp_path / "all"
    monkeypatch.setattr(image_file.QFileDialog, "getSaveFileName", lambda *_a: (str(path), ""))
    panel.options.save.click()
    assert panel.views.full()
    image = QImage(f"{path}.png")
    (left, top), side, step, down = panel.grid.margins(), 320, 324, len(panel.pictures)
    assert (image.width(), image.height()) == (2 * (left + 4 * step), 2 * (top + down * step)) == tuple(2 * x for x in side_image.size(panel.grid))

    def drawn(x, y, width, height):
        """Whether anything is there."""
        piece = image.copy(2 * x, 2 * y, 2 * width, 2 * height)
        return any(piece.pixelColor(i, j) != GROUND for i in range(0, piece.width(), 3) for j in range(0, piece.height(), 3))

    assert all(drawn(left + c * step, top + r * step, side, side) for c in range(4) for r in range(down))
    assert all(drawn(left + c * step, 0, side, top) for c in range(4)) and all(drawn(0, top + r * step, left, side) for r in range(down))
    assert not drawn(0, 0, left, top)
    _wait(app, lambda: all(view.chords is not None for (_, name), view in panel.views.views.items() if name == "sound"))
    state.set_focus(ids[2])
    panel.options.save.click()
    image = QImage(f"{path}.png")
    state.set_focus(ids[0])
    state.set_current_track(ids[1], 2.0)
    assert panel.names[ids[0]].focused and panel.names[ids[1]].playing and panel.views.views[ids[1], "sound"].playhead == 2.0
    panel.options.save.click()
    assert QImage(f"{path}.png") == image


def test_an_image_that_cannot_be_saved(app, panel, tmp_path, monkeypatch):
    """It is said; giving up saves nothing."""
    from hz441.gui import image_file, side_by_side

    said, where = [], [str(tmp_path / "nowhere" / "all.png")]
    monkeypatch.setattr(side_by_side.QMessageBox, "warning", lambda _parent, _title, text: said.append(text))
    monkeypatch.setattr(image_file.QFileDialog, "getSaveFileName", lambda *_a: (where[0], ""))
    panel.options.save.click()
    assert len(said) == 1 and "nowhere" in said[0]
    where[0] = ""
    panel.options.save.click()
    assert len(said) == 1 and not list(tmp_path.iterdir())
