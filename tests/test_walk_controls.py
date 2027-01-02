"""The options of the Walks panel (`gui.walk_controls`): each group of controls alone, without a window or a library; then all
of them together on the test library, still without a window."""

import dataclasses

import pytest

from hz441.blocks import CHORDS, PRESENT, PRESENT_CHORDS, SCORES, SPACE, score_weights
from hz441.walk import PRESETS, WalkOptions

from helpers import ids_by_label, pick

# Options unlike the defaults, for the groups that need nothing else.
OPTIONS = {
    "PartsGroup": dict(mix="handover", mix_keys=1, mix_stretch=0.25, mix_steady=True, mix_beat=0.5, mix_alike=0.7,
                       mix_harmony="piano,organ", mix_tune="trumpet", mix_drums="drums,percussion", mix_few=0.6, mix_finish=False),
    "RouteGroup": dict(mix_fade=8),
    "PiecesGroup": dict(piece=2.5, regularity=0.4, look_back=7, look_ahead=5, variety=9, seed=33, no_repeat=2, plan_ahead=3, mix_fit=False, mix_beats=24),
    "JudgeGroup": dict(weights=(("harmony", 1.0), ("timbre", 0.5))),
    "SoundGroup": dict(tempo="stretch", beat=0.5, crossfade=0.12, crossfade_beats=0.0),
    "SteeringGroup": dict(momentum=0.1, key=0.25, bar=0.5, singers=0.65, quiet=0.75, palette=0.9, palette_size=12, anchor=0.6),
}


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


@pytest.fixture
def controls(app, project):
    """All the groups, on the test library."""
    import shiboken6

    from hz441.gui.state import AppState
    from hz441.gui.walk_controls import WalkControls

    state = AppState(project)
    state.load_embedding("all")
    made = WalkControls(state)
    yield made
    shiboken6.delete(made)


def heard(signal) -> list:
    """What a signal sends from now on."""
    got = []
    signal.connect(lambda *values: got.append(values[0] if values else None))
    return got


def edit(box) -> None:
    """Another value in a control, as by hand."""
    from PySide6.QtWidgets import QCheckBox, QComboBox

    if isinstance(box, QComboBox):
        box.setCurrentIndex((box.currentIndex() + 1) % box.count())
    elif isinstance(box, QCheckBox):
        box.toggle()
    else:
        box.setValue(box.value() - box.singleStep() if box.value() == box.maximum() else box.value() + box.singleStep())


def shown(widget) -> set[str]:
    """The names of the controls to be seen in a group; of all the groups, with the group's (`WalkControls`)."""
    from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QCheckBox, QLabel, QLineEdit, QPushButton

    if hasattr(widget, "groups"):
        return {f"{heading}.{name}" for heading, group in widget.groups.items() if group.isVisibleTo(widget) for name in shown(group)}
    kinds = (QAbstractSpinBox, QComboBox, QCheckBox, QLabel, QLineEdit, QPushButton)
    return {name for name, w in vars(widget).items() if isinstance(w, kinds) and w.isVisibleTo(widget)}


# --- the makers of controls -----------------------------------------------------------------------


def test_controls_in_a_line(app):
    from PySide6.QtCore import Qt

    from hz441.gui.controls import choice, choose, number, percent, tick

    box = choice({"a": "First", "b": "Second"}, "Which", key="tests/which", tips={"b": "The second one"})
    assert [(box.itemText(i), box.itemData(i)) for i in range(2)] == [("First", "a"), ("Second", "b")]
    assert box.toolTip() == "Which" and box.itemData(1, Qt.ItemDataRole.ToolTipRole) == "The second one"
    choose(box, "b")
    assert choice([("a", "First"), ("b", "Second")], key="tests/which").currentData() == "b"        # remembered
    choose(box, "not there")
    assert box.currentData() == "a"
    beats = number(1, 8, "How many", suffix=" beats", value=4)
    assert (beats.text(), beats.toolTip(), beats.maximum()) == ("4 beats", "How many", 8)
    assert percent().text() == "off" and percent().maximum() == 100 and tick("On", on=True).isChecked()


# --- each group alone -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", OPTIONS)
def test_group_shows_its_options(app, name):
    """What is shown is what is read; showing is no edit."""
    from hz441.gui import walk_controls as W

    group = getattr(W, name)()
    edits = heard(group.changed)
    assert set(group.options()) == set(OPTIONS[name])
    group.show_options(WalkOptions())
    assert group.options() == {k: getattr(WalkOptions(), k) for k in OPTIONS[name]}
    group.show_options(WalkOptions(**OPTIONS[name]))
    assert {k: v if isinstance(v, (str, tuple)) else round(v, 6) for k, v in group.options().items()} == OPTIONS[name]
    assert not edits


@pytest.mark.parametrize("name, controls", [
    ("PartsGroup", "who keys stretch tempo bpm alike few finish"), ("PiecesGroup", "piece beats unit fit regularity look_back look_ahead variety seed no_repeat plan_ahead"),
    ("RouteGroup", "start_from length fade journey end"), ("JudgeGroup", "score"), ("SoundGroup", "tempo bpm crossfade unit"),
    ("SteeringGroup", "momentum key bar singers quiet palette_box palette_size anchor anchor_to"), ("FormGroup", "which")])
def test_group_tells_of_edits(app, name, controls):
    """Each control by hand: one edit, one `changed`."""
    from hz441.gui import walk_controls as W

    group = getattr(W, name)()
    for control in controls.split():
        edits = heard(group.changed)
        edit(getattr(group, control))
        assert len(edits) == 1, control


def test_crossfade_in_ms_or_beats(app):
    from hz441.gui.walk_controls import SoundGroup

    sound = SoundGroup()
    sound.show_options(WalkOptions(crossfade=0.02))
    assert sound.crossfade.text() == "20" and sound.unit.currentText() == "ms"
    pick(sound.unit, "beats")
    assert sound.crossfade.value() == 1.0 and sound.options()["crossfade_beats"] == 1.0 and sound.crossfade.maximum() == 4.0
    sound.show_options(PRESETS["DJ"])
    assert sound.in_beats()
    sound.show_options(WalkOptions(crossfade=0.5))
    assert sound.options()["crossfade"] == 0.5 and sound.options()["crossfade_beats"] == 0.0


def test_beat_shown_as_tempo(app):
    from hz441.gui.walk_controls import SoundGroup

    sound = SoundGroup()
    sound.show_options(WalkOptions(tempo="stretch", beat=0.625))
    assert sound.bpm.text() == "96 BPM" and sound.options()["beat"] == 0.625
    sound.refresh(mixing=False, free=True)
    assert sound.bpm.isVisibleTo(sound)
    pick(sound.tempo, "free")
    sound.refresh(mixing=False, free=True)
    assert not sound.bpm.isVisibleTo(sound)


def test_tempo_of_mixed_parts(app):
    """That of the harmony's song at first; or steady, the starting song's or one that is set: the number shows only then."""
    from hz441.gui.walk_controls import PartsGroup

    parts = PartsGroup()

    def now():
        o = parts.options()
        return o["mix_steady"], o["mix_beat"], parts.bpm.isVisibleTo(parts)
    assert now() == (False, 0.0, False) and parts.tempo.currentText() == "The harmony's"
    pick(parts.tempo, "start")
    assert now() == (True, 0.0, False)
    pick(parts.tempo, "set")
    parts.bpm.setValue(96)
    assert now() == (True, 0.625, True)
    parts.show_options(WalkOptions())
    assert now() == (False, 0.0, False)
    for options, tempo in ((dict(mix_steady=True), "start"), (dict(mix_steady=True, mix_beat=0.5), "set"), (dict(mix_beat=0.5), "harmony")):
        parts.show_options(WalkOptions(**options))
        assert parts.tempo.currentData() == tempo and now()[0] is (tempo != "harmony")
    assert parts.bpm.text() == "120 BPM" and now()[1] == 0.0         # (one that is not steady has no number)


def test_alike_sounds_at_first_and_off(app):
    from hz441.gui.walk_controls import PartsGroup

    parts = PartsGroup()
    parts.show_options(WalkOptions())
    assert parts.alike.text() == "30 %" and parts.options()["mix_alike"] == 0.3
    parts.alike.setValue(0)
    assert parts.alike.text() == "off" and parts.options()["mix_alike"] == 0


def test_beat_of_stretched_walks_is_not_that_of_mixed_parts(controls):
    """One set for a stretched walk, and hidden since, must not change the tempo of a walk that mixes parts."""
    controls.load(WalkOptions(tempo="stretch", beat=60 / 140))
    pick(controls.sound.tempo, "free")
    pick(controls.parts.mix, "patchwork")
    assert controls.options().mix_beat == 0.0 and not controls.sound.bpm.isVisibleTo(controls)


def test_typed_form(app):
    """A named form shows its parts; a typed one is kept, and what is wrong with it is shown and said."""
    from PySide6.QtCore import QSettings

    from hz441.gui.walk_controls import DEFAULT_CUSTOM, FormGroup
    from hz441.song import NAMED_FORMS, parse_form

    group = FormGroup()
    said = heard(group.said)

    def shown():
        group.refresh(mixing=False, free=group.free())
        return group.text.isVisibleTo(group), group.text.isReadOnly()

    assert group.form() is None and not shown()[0]
    pick(group.which, "Flexible")
    assert group.text.text() == NAMED_FORMS["Flexible"] and shown() == (True, True)
    assert group.form() == parse_form(NAMED_FORMS["Flexible"])
    pick(group.which, "structure")
    assert group.form() == "structure" and not shown()[0]
    pick(group.which, "custom")
    assert group.text.text() == DEFAULT_CUSTOM and shown() == (True, False) and not said
    group.text.setText("A x8")
    group._on_text()
    assert said[-1].startswith("The form: ") and "x" in said[-1] and group.text.styleSheet()
    assert group.form().startswith("The form cannot be read")
    group.text.setText("A6 B6 x")
    group._on_text()
    assert not group.text.styleSheet() and QSettings().value("walks/custom_form") == "A6 B6 x"
    group.show_form(parse_form(NAMED_FORMS["Flexible"]))
    assert group.which.currentData() == "Flexible"
    group.show_form(parse_form("A4 A4"))
    assert group.which.currentData() == "custom" and parse_form(group.text.text()) == parse_form("A4 A4")


def test_scores_and_weights(app):
    """A score sets the weights; a weight changed makes it Custom, until they are a score's again; Present has none, for it
    follows the space."""
    from hz441.gui.walk_controls import JudgeGroup

    space = ["harmony", "timbre"]
    judge = JudgeGroup(lambda: tuple(space))
    judge.show_options(WalkOptions())
    shown = lambda: {b: box.value() for b, box in judge.weights.items() if box.value()}
    assert judge.score.currentData() == PRESENT and judge.options()["weights"] == ()
    assert shown() == {b: round(100 * w) for b, w in score_weights(PRESENT, ("harmony", "timbre"))}
    space.append("dynamics")
    judge.another_space()
    assert "dynamics" in shown()
    pick(judge.score, "Rhythm Lock")
    assert dict(judge.options()["weights"]) == {"spectrum": 0.1, "harmony": 0.1, "dynamics": 0.3, "percussion": 1.0}
    judge.weights["timbre"].setValue(50)
    assert judge.score.currentData() == "Custom" and dict(judge.options()["weights"])["timbre"] == 0.5
    before = shown()
    judge.another_space()
    assert shown() == before                                    # one's own weights stay
    judge.weights["timbre"].setValue(0)
    assert judge.score.currentData() == "Rhythm Lock"
    assert judge.weights[CHORDS].value() == 0
    pick(judge.score, PRESENT_CHORDS)
    assert dict(judge.options()["weights"]) == pytest.approx(dict(score_weights(PRESENT_CHORDS, tuple(space))), abs=0.005)
    assert judge.weights[CHORDS].value() > 0


@pytest.mark.parametrize("score", [PRESENT, PRESENT_CHORDS, SPACE, *SCORES])
def test_score_is_found_again(app, score):
    """From its weights alone, as they come from a recipe; and saved and restored by its name, for the space there is."""
    from PySide6.QtCore import QSettings

    from hz441.gui.walk_controls import JudgeGroup

    space = ("harmony", "timbre", "percussion")
    judge = JudgeGroup(lambda: space)
    pick(judge.score, score)
    judge.save(QSettings())
    other = JudgeGroup(lambda: space)
    other.show_options(WalkOptions(weights=judge.options()["weights"]))
    assert other.named() == score == other.score.currentData()
    other.show_options(WalkOptions(weights=other.saved(QSettings())))
    assert other.score.currentData() == score


@pytest.mark.parametrize("text, weights", [("harmony:1,timbre:0.5", {"harmony": 1.0, "timbre": 0.5}), ("", {}), (None, {}),
                                           ("harmony", {}), ("harmony:much", {})])
def test_weights_saved_as_text(text, weights):
    from hz441.gui.walk_controls import read_weights

    assert dict(read_weights(text)) == weights


def test_length_of_pieces_of_each_kind_of_walk(app):
    from hz441.gui.walk_controls import MIX_PIECE, PiecesGroup

    pieces = PiecesGroup()
    pieces.piece.setValue(3.0)
    pieces.set_mixing(True)
    assert pieces.piece.value() == MIX_PIECE
    pieces.piece.setValue(2.0)
    pieces.set_mixing(True)
    assert pieces.piece.value() == 2.0
    pieces.set_mixing(False)
    assert pieces.piece.value() == 3.0 and pieces.other_piece == 2.0


def test_length_of_pieces_in_seconds_or_in_beats(app):
    """Each has a number of its own, which is there again when one comes back to it; only walks that mix parts can be in beats."""
    from PySide6.QtCore import QSettings

    from hz441.gui.walk_controls import MIX_BEATS, PiecesGroup

    pieces = PiecesGroup()
    pieces.set_mixing(True)
    pieces.refresh(mixing=True, free=True)
    assert shown(pieces) >= {"piece", "unit"} and "beats" not in shown(pieces) and pieces.options()["mix_beats"] == 0
    pick(pieces.unit, "beats")
    pieces.refresh(mixing=True, free=True)
    assert "piece" not in shown(pieces) and pieces.options()["mix_beats"] == pieces.beats.value() == MIX_BEATS
    pieces.beats.setValue(32)
    pick(pieces.unit, "s")
    assert pieces.options()["mix_beats"] == 0 and pieces.piece.value() == pieces.options()["piece"]
    pieces.save(QSettings())
    again = PiecesGroup()
    again.restore(QSettings())
    pick(again.unit, "beats")
    assert again.options()["mix_beats"] == 32
    again.refresh(mixing=False, free=True)
    assert shown(again).isdisjoint({"beats", "unit", "fit"}) and "piece" in shown(again)


def test_what_the_length_means_is_told(app):
    """An average, the length of all, or that of a song."""
    from hz441.gui.walk_controls import MIX_PIECE_TIPS, PIECE_TIP, PiecesGroup

    pieces, said = PiecesGroup(), []
    for mixing, patchwork, fit in ((False, False, True), (True, True, True), (True, True, False), (True, False, False)):
        pieces.patchwork = patchwork
        pick(pieces.fit, fit)
        pieces.refresh(mixing=mixing, free=True)
        assert pieces.piece.toolTip() == pieces.beats.toolTip() and ("fit" in shown(pieces)) == patchwork
        said.append(pieces.piece.toolTip())
    assert said == [PIECE_TIP, *MIX_PIECE_TIPS.values()]


def test_lists_keep_their_choice(app):
    """Another space: the state and the song chosen stay if they are there; at first, those saved."""
    from PySide6.QtCore import QSettings

    from hz441.gui.walk_controls import RouteGroup

    QSettings().setValue("walks/start_state", "2")
    route = RouteGroup()
    edits = heard(route.changed)
    states = [(n, f"State {n}") for n in range(4)]
    route.fill(states, [(7, "A song"), (9, "Another")])
    assert route.state_box.currentData() == 2 and route.end_song.currentData() == -1 and route.end_song.count() == 3
    pick(route.end_song, 9)
    assert len(edits) == 1
    route.fill(states[::-1], [(9, "Another")])
    assert route.state_box.currentData() == 2 and route.end_song.currentData() == 9
    route.fill([], [])
    assert route.state_box.currentData() is None and route.end_song.currentData() == -1 and len(edits) == 1


def test_route_shows_what_applies(app):
    from hz441.gui.walk_controls import RouteGroup

    route = RouteGroup()
    route.show_waypoints(2)
    route.refresh(mixing=False, free=True)
    assert shown(route) == {"start_from", "length", "journey", "waypoints", "clear", "end"} and route.clear.isEnabled()
    pick(route.start_from, "state")
    pick(route.end, "song_end")
    route.refresh(mixing=False, free=True)
    assert shown(route) == {"start_from", "state_box", "length", "journey", "waypoints", "clear", "end", "end_song"}
    route.refresh(mixing=False, free=False)                     # a song walk: its form sets the length
    assert shown(route) == {"start_from", "state_box", "waypoints", "clear", "end", "end_song"}
    route.refresh(mixing=True, free=False)
    assert shown(route) == {"start_from", "state_box", "length"}
    route.show_waypoints(0)
    route.refresh(mixing=False, free=True)
    assert route.waypoints.text() == "none" and not route.clear.isEnabled()


def test_pieces_show_what_applies(app):
    from hz441.gui.walk_controls import PiecesGroup

    pieces, both = PiecesGroup(), {"piece", "variety", "no_repeat"}
    for variety, drawn in ((1, set()), (2, {"seed"})):          # (always the best jump: another seed changes nothing)
        pieces.variety.setValue(variety)
        pieces.refresh(mixing=True, free=True)
        assert shown(pieces) == both | drawn | {"unit"}
        pieces.refresh(mixing=False, free=True)
        assert shown(pieces) == both | drawn | {"preset", "regularity", "look_back", "look_ahead", "plan_ahead"}


def test_steering_in_a_space_without_keys(app):
    from hz441.gui.walk_controls import SteeringGroup

    steering = SteeringGroup()
    steering.fill([(0, "One")], keys=False, played=None)
    assert not steering.key.isEnabled() and "no pitch classes" in steering.key.toolTip()
    assert steering.palette_size.specialValueText() == "auto"
    steering.fill([(0, "One")], keys=True, played=6)
    assert steering.key.isEnabled() and "no pitch classes" not in steering.key.toolTip()
    assert steering.palette_size.specialValueText() == "auto (6)"
    steering.know_singers(False)
    assert not steering.singers.isEnabled() and "separated into parts: Music menu" in steering.singers.toolTip()
    steering.know_singers(True)
    assert steering.singers.isEnabled() and "Music menu" not in steering.singers.toolTip()


def test_steering_shows_what_applies(app):
    """What the anchor pulls to, and the palette's size, once these count."""
    from hz441.gui.walk_controls import SteeringGroup

    steering, always = SteeringGroup(), {"momentum", "key", "bar", "singers", "quiet", "palette_box", "anchor"}
    pick(steering.anchor_to, "state")
    for anchor, palette, more in ((0, 0, set()), (30, 0, {"anchor_to", "anchor_state"}), (0, 10, {"palette_size"})):
        steering.anchor.setValue(anchor)
        steering.palette_box.setValue(palette)
        steering.refresh(mixing=False, free=True)
        assert shown(steering) == always | more
    steering.anchor.setValue(30)
    pick(steering.anchor_to, "start")
    steering.refresh(mixing=False, free=True)
    assert "anchor_to" in shown(steering) and "anchor_state" not in shown(steering)


# --- all together ---------------------------------------------------------------------------------


def test_every_walk_option_has_a_control(controls):
    """In one group, and only one: an option added to `WalkOptions` needs a field in its group."""
    of = [name for group in controls.groups.values() for name in group.options()]
    assert sorted(of) == sorted(f.name for f in dataclasses.fields(WalkOptions) if f.name != "mix_more")        # (to come: M58, step 7)


def test_singers_finish_once_a_song_is_separated(controls, monkeypatch):
    """One of the space's; asked again when songs are separated or their parts removed."""
    c, there = controls, set()
    monkeypatch.setattr(c.state.project.parts, "ids", lambda: there)
    first = int(c.songs.chooser.embedding().track_ids[0])
    assert not c.steering.singers.isEnabled()
    for ids, can in (({first}, True), ({10 ** 6}, False)):
        there = ids
        c.state.partsChanged.emit()
        assert c.steering.singers.isEnabled() is can


def test_nothing_is_edited_at_the_start(app, project):
    """The settings stay as they were until something is changed; a first start is Drift."""
    from PySide6.QtCore import QSettings

    from hz441.gui.state import AppState
    from hz441.gui.walk_controls import WalkControls

    state = AppState(project)
    state.load_embedding("all")
    controls = WalkControls(state)
    assert controls.options() == PRESETS["Drift"] and controls.pieces.preset.currentData() == "Drift"
    assert not [k for k in QSettings().allKeys() if k.startswith("walks/")]


@pytest.mark.parametrize("name", PRESETS)
def test_preset(controls, name):
    """Its options, but for those it leaves alone; another value of one of its own makes it Custom."""
    from hz441.gui.walk_controls import NOT_OF_PRESETS

    c, own = controls, dict(palette=0.5, palette_size=9, bar=0.25, quiet=0.0, plan_ahead=0, seed=3, momentum=0.2,
                            weights=score_weights("Rhythm Lock", ()))
    assert set(own) | {f.name for f in dataclasses.fields(WalkOptions) if f.name.startswith("mix")} < set(NOT_OF_PRESETS)
    c.show_options(dataclasses.replace(WalkOptions(piece=1.25), **own))
    assert c.pieces.preset.currentData() == "Custom"
    edits = heard(c.changed)
    pick(c.pieces.preset, name)
    assert c.options() == dataclasses.replace(PRESETS[name], **own) and len(edits) == 1
    c.steering.bar.setValue(75)
    assert c.pieces.preset.currentData() == name
    c.steering.key.setValue(50)
    assert c.pieces.preset.currentData() == "Custom"
    pick(c.pieces.preset, name)
    assert c.steering.key.value() == 100 * PRESETS[name].key and c.pieces.preset.currentData() == name


@pytest.mark.parametrize("mix", ["patchwork", "handover"])
def test_mixing_parts_shows_what_it_uses(controls, mix, monkeypatch):
    """And nothing else; what it does is `test_an_option_it_does_not_use_does_not_act`."""
    from hz441.gui.walk_controls import MIX_PIECE, NOT_SEPARATED

    c, said = controls, heard(controls.said)
    monkeypatch.setattr(c.state.project.parts, "ids", set)      # (whatever other tests separated)
    c.state.partsChanged.emit()
    before = shown(c)
    c.pieces.piece.setValue(3.0)
    pick(c.parts.mix, mix)
    assert {name: shown(group) for name, group in c.groups.items() if group.isVisibleTo(c)} == {
        "Songs": {"space", "pool"}, "Walk": {"start_from", "length"},
        "Parts": {"mix", "tempo", "keys", "stretch", "alike", "note"} | ({"few"} if mix == "patchwork" else set()),
        "Pieces": {"piece", "unit", "variety", "seed", "no_repeat"} | ({"fit"} if mix == "patchwork" else set())}
    assert said == [NOT_SEPARATED] and c.pieces.piece.value() == MIX_PIECE
    c.parts.keys.setValue(1)
    assert len(said) == 1 and (c.options().mix, c.options().mix_keys) == (mix, 1)
    pick(c.parts.mix, "off")
    assert shown(c) == before and "Parts.alike" not in before and {"Form.which", "Judge jumps by.score", "Sound.tempo",
                                                                  "Steering.momentum", "Songs.other_songs"} < before
    assert c.pieces.piece.value() == 3.0 and len(said) == 1


def test_a_panel_that_starts_with_parts_mixed(controls):
    """From the settings of the last session, and from a recipe."""
    from hz441.gui.walk_controls import WalkControls
    import shiboken6

    pick(controls.parts.mix, "patchwork")
    again = WalkControls(controls.state)
    assert shown(again) == shown(controls) and not again.judge.isVisibleTo(again)
    again.load(WalkOptions())
    assert again.judge.isVisibleTo(again) and not again.parts.alike.isVisibleTo(again)
    shiboken6.delete(again)


def test_song_walk_turns_the_palette_on(controls):
    c, said, edits = controls, heard(controls.said), heard(controls.changed)
    pick(c.form.which, "Flexible")
    assert c.steering.palette_box.value() == 100 and "The palette is on" in said[-1] and len(edits) == 1
    assert not {"Walk.length", "Walk.journey"} & shown(c)
    c.steering.palette_box.setValue(40)
    pick(c.form.which, "structure")
    assert c.steering.palette_box.value() == 40 and "palette" not in said[-1]           # one's own strength stays
    pick(c.form.which, "free")
    assert {"Walk.length", "Walk.journey"} < shown(c) and c.steering.palette_box.value() == 40


def test_only_a_patchwork_starts_where_wishes_fit(controls):
    """Another walk starts at the playing moment instead; and a patchwork there again, if nothing else was chosen meanwhile."""
    from PySide6.QtCore import Qt

    route, mix = controls.route, controls.parts.mix

    def offered():
        return route.start_from.findData("fits") >= 0

    assert not offered()
    pick(mix, "patchwork")
    pick(route.start_from, "fits")
    pick(mix, "handover")
    assert not offered() and route.start_from.currentData() == "now"
    pick(mix, "patchwork")
    assert offered() and route.start_from.currentData() == "fits" and route.start_from.itemData(route.start_from.currentIndex(), Qt.ItemDataRole.ToolTipRole)
    pick(mix, "off")
    pick(route.start_from, "beginning")
    pick(mix, "patchwork")
    assert offered() and route.start_from.currentData() == "beginning"
    pick(mix, "off")
    pick(mix, "patchwork")
    assert route.start_from.currentData() == "beginning"


def test_a_song_that_plays_a_part_itself(controls):
    """The walk starts with it and has its beats, so these controls are gone, for a patchwork only; the note says so."""
    c, theirs = controls, {"Walk.start_from", "Walk.state_box", "Parts.tempo", "Parts.bpm"}
    pick(c.parts.mix, "patchwork")
    pick(c.route.start_from, "state")
    pick(c.parts.tempo, "set")
    before, options = shown(c), c.options()
    assert theirs < before and "Start" not in c.parts.note.text()
    c.know_own("Naima")
    assert shown(c) == before - theirs and "Start and Tempo: Naima plays a part itself" in c.parts.note.text()
    c._ask_who_there_is()                                       # (that refreshes the parts alone)
    assert shown(c) == before - theirs and c.options() == options
    pick(c.parts.mix, "handover")
    assert theirs < shown(c) and "Naima" not in c.parts.note.text()
    pick(c.parts.mix, "off")
    assert {"Walk.start_from", "Walk.state_box"} < shown(c) and "Parts.tempo" not in shown(c)
    pick(c.parts.mix, "patchwork")
    assert not theirs & shown(c)
    c.know_own("")
    assert shown(c) == before and "Naima" not in c.parts.note.text()


def test_as_a_song(controls):
    """As long, fading as it does, from where the wishes fit; told once."""
    route = controls.route
    pick(controls.parts.mix, "patchwork")
    before, edits = [route.length.itemData(k) for k in range(route.length.count())], heard(route.changed)
    route.be_like(200.4, 4)
    assert route.length.currentData() == 200.4 and route.length.currentText() == "3:20" and route.start_from.currentData() == "fits"
    assert route.fade.currentData() == 4 and len(edits) == 1
    now = [route.length.itemData(k) for k in range(route.length.count())]
    assert sorted(now, key=lambda s: s or 0) == now and set(now) - set(before) == {200.4}
    route.be_like(90.0, 0)
    assert [route.length.itemData(k) for k in range(route.length.count())].count(200.4) == 0 and route.length.currentData() == 90.0 and route.fade.currentData() == 0


def test_a_songs_length_is_there_again(controls):
    """In the next session, as what was chosen; one of the list is not there twice."""
    import shiboken6

    from hz441.gui.walk_controls import LENGTHS, WalkControls

    pick(controls.parts.mix, "patchwork")
    for seconds, more in ((200.4, 1), (list(LENGTHS)[2], 0)):
        controls.route.be_like(seconds, 4)
        again = WalkControls(controls.state)
        try:
            assert again.route.length.currentData() == seconds and again.route.length.count() == len(LENGTHS) + more
            assert again.route.start_from.currentData() == "fits" and again.route.fade.currentData() == 4
        finally:
            shiboken6.delete(again)


def test_options_are_kept_between_sessions(controls, project):
    """Every option and list, in the controls of the next session."""
    import shiboken6

    from hz441.gui.walk_controls import WalkControls

    c, song = controls, ids_by_label(project, controls.state.embedding)["high"]
    for group in c.groups.values():
        for box in group.kept.values():
            if box.count() > 1:
                box.setCurrentIndex(1)
    pick(c.route.end_song, song)
    pick(c.form.which, "free")
    pick(c.judge.score, "Harmonic Lock")
    for name in ("RouteGroup", "PiecesGroup", "SoundGroup", "SteeringGroup"):
        group = next(g for g in c.groups.values() if type(g).__name__ == name)
        group.show_options(WalkOptions(**OPTIONS[name]))
    c.songs.other_songs.setChecked(True)
    kept = {key: box.currentData() for group in c.groups.values() for key, box in group.kept.items()}
    again = WalkControls(c.state)
    try:
        assert again.options() == c.options() and again.options().other_songs and again.options().seed == 33
        assert {key: box.currentData() for group in again.groups.values() for key, box in group.kept.items()} == kept
        assert kept["end_song"] == song and again.judge.score.currentData() == "Harmonic Lock"
    finally:
        shiboken6.delete(again)


def test_mixed_walks_pieces_are_kept_apart(controls):
    from PySide6.QtCore import QSettings

    c = controls
    c.pieces.piece.setValue(3.0)
    pick(c.parts.mix, "patchwork")
    c.pieces.piece.setValue(2.0)
    assert QSettings().value("walks/mix") == "patchwork" and float(QSettings().value("walks/other_piece")) == 3.0
    c.restore()
    assert c.pieces.piece.value() == 2.0 and c.pieces.mixing
    pick(c.parts.mix, "off")
    assert c.pieces.piece.value() == 3.0


def test_damaged_settings(controls):
    """What cannot be read is as if it were not there."""
    from PySide6.QtCore import QSettings

    for key, value in (("piece", "long"), ("seed", "x"), ("weights", "harmony"), ("other_piece", "?"), ("length", "never"),
                       ("form", "sonata"), ("preset", "Nothing"), ("start_state", "77"), ("variety", 5)):
        QSettings().setValue(f"walks/{key}", value)
    c = type(controls)(controls.state)
    assert c.options() == WalkOptions(variety=5) and c.form.form() is None and c.route.length.currentData() == 0


def test_a_recipes_options(controls):
    """Shown, saved, told once; with the form of a song walk."""
    from PySide6.QtCore import QSettings

    from hz441.song import parse_form

    c, edits = controls, heard(controls.changed)
    c.load(PRESETS["Collage"], parse_form("A6 B6 x C6 x"))
    assert c.options() == PRESETS["Collage"] and c.pieces.preset.currentData() == "Collage" and len(edits) == 1
    assert c.form.which.currentData() == "custom" and QSettings().value("walks/custom_form") == "A6 B6 x C6 x"
    assert QSettings().value("walks/preset") == "Collage" and c.steering.palette_box.value() == 0


def test_another_space_or_pool(controls, monkeypatch):
    """The lists follow the walk's songs."""
    c, state = controls, controls.state
    songs = list(state.embedding.track_ids)
    assert c.route.end_song.count() == len(songs) + 1 and c.steering.palette_size.specialValueText().startswith("auto (")
    state.set_shown([int(songs[0])])
    pick(c.songs.pool, "checked")
    assert c.route.end_song.count() == 2 and c.route.end_song.itemData(1) == songs[0]
    edits = heard(c.changed)
    monkeypatch.setattr(c.songs.chooser, "embedding", lambda: None)
    state.embeddingChanged.emit(state.embedding)
    assert edits and c.route.end_song.count() == 1 and c.route.state_box.count() == 0


def test_waypoints(controls):
    c = controls
    c.state.waypoints = [(1, 2.0), (1, 5.0)]
    c.state.waypointsChanged.emit()
    assert c.route.waypoints.text() == "2" and c.route.clear.isEnabled()
    c.route.clear.click()
    assert not c.state.waypoints and c.route.waypoints.text() == "none" and not c.route.clear.isEnabled()
