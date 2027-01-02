"""*Who plays* in the Walks panel (`gui.who_plays`, `gui.walk_controls.PartsGroup`, `gui.part_lanes`): the form of ticks alone, the
choice by name alone, both in the panel's options, and who plays named in the lanes. The planning is in `test_bands`."""

import pytest

from hz441.parts import PARTS
from hz441.parts.instruments import INSTRUMENTS
from hz441.lanes import BANDS, OWN_PARTS
from hz441.parts_walk import PartPiece, PartsPlan
from hz441.shadow import ShadowPlan
from hz441.walk import WalkOptions

from helpers import pick
from test_walk_controls import app, controls, heard  # noqa: F401 - fixtures

SOME = {"piano": 5, "saxophone": 2}                 # songs of the walk that have each instrument
OWN = OWN_PARTS | {"mix_harmony": "rest,piano", "mix_tune": "saxophone"}


@pytest.fixture
def form(app):  # noqa: F811
    from hz441.gui.who_plays import BandForm

    made = BandForm()
    made.count(dict.fromkeys(INSTRUMENTS, 1))
    return made


@pytest.fixture
def parts(app):  # noqa: F811
    """The group of a patchwork, some of whose songs have instruments."""
    from hz441.gui.walk_controls import PartsGroup

    made = PartsGroup()
    made.know_instruments(SOME)
    made.show_options(WalkOptions(mix="patchwork"))
    return made


def click(box) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(8, box.height() // 2))


def playing(group) -> dict:
    return {option: group.options()[option] for option in OWN_PARTS}


# --- the form -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", BANDS)
def test_form_shows_a_band(form, name):
    """What is shown is what is read; showing is no edit."""
    edits = heard(form.changed)
    form.show_band(BANDS[name])
    assert form.band() == BANDS[name] and not edits


def test_a_tick_by_hand(form):
    edits = heard(form.changed)
    click(form.ticks["mix_tune"]["trumpet"])
    assert form.band() == OWN_PARTS | {"mix_tune": "voice,trumpet"} and len(edits) == 1
    click(form.ticks["mix_tune"]["voice"])
    assert form.band()["mix_tune"] == "trumpet" and len(edits) == 2


def test_somebody_carries_the_harmony(form):
    """Its last tick stays, and it is said why; the tune and the drums may do without anybody."""
    edits, said = heard(form.changed), heard(form.said)
    click(form.ticks["mix_harmony"]["rest"])
    assert form.band()["mix_harmony"] == "rest" and not edits and len(said) == 1
    click(form.ticks["mix_harmony"]["organ"])
    click(form.ticks["mix_harmony"]["rest"])
    assert form.band()["mix_harmony"] == "organ" and len(said) == 1
    click(form.ticks["mix_tune"]["voice"])
    click(form.ticks["mix_drums"]["drums"])
    assert (form.band()["mix_tune"], form.band()["mix_drums"]) == ("", "") and len(said) == 1


def test_a_greyed_tick_carries_nothing(form):
    """The last one that some song has stays, even beside others that none has."""
    form.show_band(OWN_PARTS | {"mix_harmony": "rest,organ"})
    form.count({"piano": 1})
    said = heard(form.said)
    click(form.ticks["mix_harmony"]["rest"])
    assert form.band()["mix_harmony"] == "rest,organ" and len(said) == 1


def test_who_can_be_ticked(form):
    """Percussion carries no harmony, and only it stands for the drums."""
    assert set(form.ticks["mix_harmony"]) == {"rest", *INSTRUMENTS} - {"percussion"}
    assert set(form.ticks["mix_tune"]) == {"voice", *INSTRUMENTS} and set(form.ticks["mix_drums"]) == {"drums", "percussion"}


def test_songs_of_each(form):
    """Counted, and greyed where there are none: the ticks stay for other songs."""
    form.show_band(BANDS["any"])
    form.count(SOME)
    assert (form.counts["piano"].text(), form.counts["saxophone"].text(), form.counts["organ"].text()) == ("5", "2", "0")
    assert form.ticks["mix_harmony"]["piano"].isEnabled() and form.names["piano"].isEnabled()
    assert not any(w.isEnabled() for w in (form.ticks["mix_harmony"]["organ"], form.ticks["mix_tune"]["organ"], form.names["organ"]))
    assert form.band() == BANDS["any"] and all(form.ticks[option][part].isEnabled() for option, part in OWN_PARTS.items())


def test_what_cannot_be_read_is_left_out(form):
    form.show_band({"mix_harmony": "kazoo", "mix_tune": "voice,kazoo", "mix_drums": ""})
    assert form.band() == {"mix_harmony": "rest", "mix_tune": "voice", "mix_drums": ""}


# --- the choice by name ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", BANDS)
def test_a_choice_by_name(parts, name):
    """Chosen, it is what the walk gets; loaded, its name is found again."""
    from hz441.gui.walk_controls import PartsGroup

    pick(parts.who, name)
    assert playing(parts) == BANDS[name]
    other = PartsGroup()
    other.show_options(WalkOptions(**parts.options()))
    assert other.who.currentData() == name


def test_one_edit_each(parts):
    edits = heard(parts.changed)
    pick(parts.who, "any")
    pick(parts.who, "own")
    click(parts.band.ticks["mix_drums"]["percussion"])
    assert len(edits) == 2                          # (no song has percussion: greyed)
    click(parts.band.ticks["mix_harmony"]["rest"])
    assert len(edits) == 3


def test_ones_own_starts_from_the_last_by_name(parts):
    pick(parts.who, "winds")
    pick(parts.who, "own")
    assert playing(parts) == BANDS["winds"]
    pick(parts.who, "leads")
    pick(parts.who, "own")                          # nothing was ticked: from the last again
    assert playing(parts) == BANDS["leads"]


def test_ones_own_is_remembered(parts):
    pick(parts.who, "own")
    click(parts.band.ticks["mix_tune"]["saxophone"])
    pick(parts.who, "winds")
    assert playing(parts) == BANDS["winds"]
    pick(parts.who, "own")
    assert playing(parts) == OWN_PARTS | {"mix_tune": "voice,saxophone"}


def test_ones_own_stays_so(parts):
    """Ticks that are those of a choice with a name do not close the form."""
    pick(parts.who, "own")
    parts.show_options(WalkOptions(**parts.options()))
    assert parts.who.currentData() == "own"


def test_a_walk_with_others(parts):
    """Loaded, whoever plays there is ticked."""
    edits = heard(parts.changed)
    parts.show_options(WalkOptions(mix="patchwork", **OWN))
    assert parts.who.currentData() == "own" and playing(parts) == OWN and not edits


def test_where_it_shows(parts):
    """In a patchwork whose songs have instruments; its form when it is one's own."""
    def shown():
        parts.refresh(parts.mixing(), True)
        return parts.who.isVisibleTo(parts), parts.band.isVisibleTo(parts)
    assert shown() == (True, False)
    pick(parts.who, "own")
    assert shown() == (True, True)
    for mix in ("handover", "off"):
        pick(parts.mix, mix)
        assert shown() == (False, False)
    pick(parts.mix, "patchwork")
    parts.know_instruments({})
    assert shown() == (False, False)


def test_hidden_it_does_nothing(parts):
    """No song has instruments: the four parts play; as chosen again once one has."""
    pick(parts.who, "winds")
    parts.know_instruments({})
    assert playing(parts) == OWN_PARTS
    parts.know_instruments(SOME)
    assert playing(parts) == BANDS["winds"]


# --- in the panel ---------------------------------------------------------------------------------


@pytest.fixture
def separated(controls, monkeypatch):  # noqa: F811
    """The panel's options, two songs of the space separated: one with a piano and what is left, one with its four parts."""
    c, store = controls, controls.state.project.parts
    songs = [int(t) for t in c.songs.chooser.embedding().track_ids[:2]]
    monkeypatch.setattr(store, "ids", lambda: {*songs, 10 ** 6})
    monkeypatch.setattr(store, "instruments", lambda tid: {songs[0]: ("piano", "left"), 10 ** 6: ("organ",)}.get(tid, ()))
    c.state.partsChanged.emit()
    pick(c.parts.mix, "patchwork")
    return c, songs


def test_the_walks_songs_are_counted(separated):
    """Those of the space, and of the pool chosen; none with instruments, and the choice hides."""
    c, songs = separated
    assert (c.parts.band.counts["piano"].text(), c.parts.band.counts["organ"].text()) == ("1", "0")
    assert c.parts.who.isVisibleTo(c)
    c.state.set_shown(songs[1:])
    pick(c.songs.pool, "checked")
    assert not c.parts.who.isVisibleTo(c) and c.steering.singers.toolTip()
    c.state.set_shown(songs[:1])
    assert c.parts.who.isVisibleTo(c)


def test_it_appears_once_songs_are_separated(separated, monkeypatch):
    """Or goes with their parts, without a touch."""
    c, _songs = separated
    assert c.parts.who.isVisibleTo(c)
    for names, there in ((("left",), False), (("piano", "left"), True)):
        monkeypatch.setattr(c.state.project.parts, "instruments", lambda tid, names=names: names)
        c.state.partsChanged.emit()
        assert c.parts.who.isVisibleTo(c) is there


@pytest.mark.parametrize("name, own", [("any", False), ("own", True), ("winds", True)])
def test_who_plays_is_kept_between_sessions(separated, name, own):
    """The choice, and one's own behind it; also when at the end no song has instruments."""
    import shiboken6

    from hz441.gui.walk_controls import WalkControls

    c, songs = separated
    if own:
        pick(c.parts.who, "own")
        click(c.parts.band.ticks["mix_harmony"]["piano"])
    pick(c.parts.who, name)
    chosen, ticked = playing(c.parts), c.parts.band.band()
    c.state.set_shown(songs[1:])
    pick(c.songs.pool, "checked")
    assert playing(c.parts) == OWN_PARTS
    again = WalkControls(c.state)
    try:
        assert playing(again.parts) == OWN_PARTS
        c.state.set_shown(songs[:1])
        assert again.parts.who.currentData() == name and playing(again.parts) == chosen
        pick(again.parts.who, "own")
        assert again.parts.band.band() == ticked
    finally:
        shiboken6.delete(again)


def test_the_panel_tells(separated):
    """Why the last tick of the harmony stays."""
    c, _songs = separated
    said = heard(c.said)
    pick(c.parts.who, "own")
    click(c.parts.band.ticks["mix_harmony"]["rest"])
    assert said and "harmony" in said[-1]


# --- the lanes ------------------------------------------------------------------------------------


def plan(harmony="rest", tune="voice", **options):
    """A walk of one piece a lane."""
    options = WalkOptions(**dict(mix="patchwork") | options)
    lanes = {}
    for part, source in zip(PARTS, ("drums", "bass", harmony, tune)):
        piece = PartPiece(0.0, 10.0, 7, 65.0, 0.0, 0.2, 0.2, source_length=10.0, lane=part, row=0, beats=20, source=source)
        lanes[part] = ShadowPlan(7, options, [piece])
    return PartsPlan(lanes)


@pytest.fixture
def lanes(app):  # noqa: F811
    from PySide6.QtGui import QColor

    from hz441.gui.part_lanes import PartLanes

    made = PartLanes(lambda tid: "Somebody – A song", lambda tid: QColor("#80a0c0"))
    made.resize(500, 320)
    return made


@pytest.mark.parametrize("options, rest, voice", [
    ({}, "Rest", "Voice"), (BANDS["leads"], "Rest", "Tune"), (BANDS["winds"], "Harmony", "Tune"),
    (BANDS["any"] | {"mix": "handover"}, "Rest", "Voice")])
def test_names_of_the_lanes(lanes, options, rest, voice):
    """After the parts, or after their work where others may play."""
    lanes.set_plan(plan(**options))
    assert lanes.names == {"drums": "Drums", "bass": "Bass", "rest": rest, "voice": voice}
    assert f">{rest}<" in lanes.words.text() and f">{voice}<" in lanes.words.text()


def test_the_names_have_room(lanes):
    from PySide6.QtGui import QFontMetricsF

    lanes.set_plan(plan(**BANDS["any"]))
    assert lanes.view.gutter > QFontMetricsF(lanes.view.font()).horizontalAdvance("Harmony")
    lanes.set_plan(None)
    assert "Harmony" not in lanes.names.values()


def test_who_plays_a_piece(lanes):
    """Under the lanes and in its tooltip; the parts say nothing in lanes that bear their names."""
    walk = plan("piano", "voice", **BANDS["any"])
    lanes.set_plan(walk)
    text = lanes.words.text()
    assert "piano, from 1:05" in text and "voice, from 1:05" in text and "bass, from" not in text
    said = {part: lanes.view.describe(walk.lanes[part].pieces[0]).splitlines()[0] for part in PARTS}
    assert said == {"drums": "Drums: Somebody – A song", "bass": "Bass: Somebody – A song",
                    "rest": "Harmony (piano): Somebody – A song", "voice": "Tune (voice): Somebody – A song"}
    lanes.set_plan(plan())
    assert lanes.words.text().count(">from 1:05<") == 4


def test_percussion_in_the_place_of_the_drums(lanes):
    """It is named, though the lane is called after the drums whoever plays there."""
    walk = plan(**BANDS["any"])
    walk.lanes["drums"].pieces[0].source = "percussion"
    lanes.set_plan(walk)
    assert "percussion, from 1:05" in lanes.words.text() and lanes.view.describe(walk.lanes["drums"].pieces[0]).startswith("Drums (percussion): ")


@pytest.mark.parametrize("height, words", [(300, "Somebody – A song\nPiano, from 1:05"), (110, "Piano: Somebody – A song")])
def test_who_plays_on_its_block(lanes, monkeypatch, height, words):
    """In its second line, or before the song where there is one line only."""
    from PySide6.QtGui import QPainter

    drawn, draw = [], QPainter.drawText
    monkeypatch.setattr(QPainter, "drawText", lambda self, *a: (drawn.append(a[-1]), draw(self, *a))[1])
    lanes.view.scale = 40.0
    lanes.view.setFixedHeight(height)
    lanes.set_plan(plan("piano", **BANDS["any"]))
    assert not lanes.view.grab().isNull() and words in drawn, drawn
