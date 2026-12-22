"""The 3D view: layouts and measures, outlines, rotation, lines, playhead, the cued song."""

import dataclasses
import json
import os

import numpy as np
import pytest

from hz441.embedding import STANDARD_SPACES, fit_layouts

from helpers import LAYOUTS, ids_by_label


@LAYOUTS
def test_context_space_in_the_gui(project):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.timeline import SongContext, song_series
    from hz441.embedding.axes import AxisSource
    from hz441.gui.app import MainWindow
    from hz441.gui.dialogs import FitDialog

    project.fit_context_space("all context ±8", "all", n_components=6, n_states=4, layouts=["densmap"])
    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    # The Fit dialog: a context space opens in its mode with its settings; the name follows the source.
    dialog = FitDialog(project, w.jobs, name="all context ±8", sel=1, parent=w)
    spec = dialog.spec()
    assert spec["kind"] == "context" and spec["source"] == "all" and spec["window"] == 8 and "measures" not in spec
    assert not dialog.context_box.isHidden() and dialog.measures_box.isHidden() and dialog.silence.isHidden()
    dialog.window.setValue(4)
    assert dialog.spec()["name"] == "all context ±4"
    dialog.name.setCurrentText("passages")
    dialog.window.setValue(6)
    assert dialog.spec()["name"] == "passages"                    # a typed name stays
    dialog.kind.setCurrentIndex(0)
    assert dialog.spec()["kind"] == "sound" and not dialog.measures_box.isHidden()
    assert dialog.context_box.isHidden()
    sound = FitDialog(project, w.jobs, name="all", sel=1, parent=w)
    assert sound.spec()["kind"] == "sound" and sound.spec()["measures"]
    heads = [h.text() for h in sound.group_checks.values()]                       # a group per kind
    assert heads == ["Spectrum and timbre 2/2", "Pitch and harmony 6/6", "Dynamics 8/8", "Percussion 5/5",
                     "Modulation 3/3"]
    assert sound.total.text().startswith("24 measures, 257 numbers a beat")       # the columns of "all"
    sound.checks["mod_rate"].setChecked(False)
    sound.checks["modulation"].setChecked(False)
    modulation = sound.group_checks["Modulation"]
    assert modulation.text() == "Modulation 1/3" and modulation.checkState() == Qt.CheckState.PartiallyChecked
    assert sound.total.text().startswith("22 measures, 226 numbers a beat")
    modulation.click()                                                            # partly ticked: all ticked
    assert all(sound.checks[m].isChecked() for m in ("modulation", "mod_depth", "mod_rate"))
    modulation.click()                                                            # all ticked: none
    assert not any(sound.checks[m].isChecked() for m in ("modulation", "mod_depth", "mod_rate"))
    assert modulation.checkState() == Qt.CheckState.Unchecked
    sound.checks["mod_rate"].setChecked(True)
    assert sound.total.text().startswith("22 measures, 226 numbers a beat")
    # A standard space fitted with an older definition: out of date, and shown (and refitted) with the
    # definition as it is now; one fitted under a standard name with other measures keeps them.
    import json

    from hz441.project import space_measures
    path = project.space_dir(1) / "all.json"
    saved = path.read_text()
    info = json.loads(saved)
    info["measures"] = [m for m in info["measures"] if m not in ("groove", "harmonic_change")]
    path.write_text(json.dumps(info))
    assert "all" in project.stale_spaces(1) and space_measures("all", project.space_info("all", 1)) == STANDARD_SPACES["all"]
    old = FitDialog(project, w.jobs, name="all", sel=1, parent=w)
    assert all(cb.isChecked() for cb in old.checks.values()) and set(old.spec()["measures"]) == set(STANDARD_SPACES["all"])
    info["standard"] = False
    path.write_text(json.dumps(info))
    assert "all" not in project.stale_spaces(1)
    custom = FitDialog(project, w.jobs, name="all", sel=1, parent=w)
    assert not custom.checks["groove"].isChecked() and custom.checks["timbre"].isChecked()
    path.write_text(saved)
    assert "all" not in project.stale_spaces(1)
    # In the window: the toolbar, the 3D view with its layout, the components panel, the timelines.
    w.state.load_embedding("all context ±8")
    for _ in range(5):
        app.processEvents()
    view = w.docking.docks["view1"].widget()
    view._select([AxisSource.of_layout("all context ±8", "densmap", k).key() for k in range(3)])
    assert view.quality.text().startswith("layout: neighbours kept ")
    emb = w.state.embedding
    tid = int(emb.track_ids[0])
    ctx = SongContext(tid, emb, w.state.get_embedding, w.state.get_model, project.store, frames=object())
    s = song_series("pc:@:0", ctx, per_frame=True)
    assert not s.per_frame and len(s.times) == len(ctx.beat_times)    # per beat: no model to place frames
    w.close()
    project.delete_space("all context ±8")


@LAYOUTS
def test_layout_measures_shown_in_the_3d_view(project):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.embedding.axes import AxisSource
    from hz441.gui.app import MainWindow
    from hz441.gui.dialogs import FitDialog, LayoutsDialog

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    view = w.docking.docks["view1"].widget()
    view._select([AxisSource.pc("all", k).key() for k in (2, 0, 1)])          # PC1–3 in any order
    assert view.quality.text().startswith("layout: neighbours kept ")
    view.set_axis(2, AxisSource.of_measure("loudness").key())                 # other axes: no measures
    assert view.quality.text() == ""
    view._fill_presets()
    titles = [a.text() for a in view.presets.menu().actions()]
    assert titles[0] == "PC1–3 of 'all'" and not any("\t" in t for t in titles)   # measures: status line only
    # A layout: its own axes, preset and measures; the axes follow it to another base that has it.
    emb = w.state.embedding
    fit_layouts(emb, ["densmap"])
    view._on_embedding(emb)
    keys = [AxisSource.of_layout("all", "densmap", k).key() for k in range(3)]
    assert all(view.axis_boxes[0].findData(k) >= 0 for k in keys)
    assert view.axis_boxes[0].itemText(view.axis_boxes[0].findData(keys[0])) == "all · densMAP 1"
    view._fill_presets()
    titles = [a.text() for a in view.presets.menu().actions()]
    assert "densMAP of 'all'" in [t.split("\t")[0] for t in titles]
    view._select(keys)
    view._on_embedding(emb)
    assert [b.currentData() for b in view.axis_boxes] == keys
    # The Fit dialog: four layouts, t-SNE's settings only with t-SNE.
    dialog = FitDialog(project, w.jobs, name="all", sel=1, parent=w)
    assert dialog.spec()["layouts"] == [] and not dialog.layouts.dof.isEnabled()
    dialog.layouts.checks["tsne"].setChecked(True)
    dialog.layouts.checks["umap"].setChecked(True)
    dialog.layouts.dof.setValue(0.5)
    spec = dialog.spec()
    assert spec["layouts"] == ["umap", "tsne"] and spec["tsne_dof"] == 0.5 and spec["tsne_exaggeration"] == 1.0
    assert dialog.layouts.dof.isEnabled() and "about" in dialog.layouts.estimate.text()
    # The Tonnetz: its axes in the pickers, presets for fifths and thirds, harmonic change as a measure.
    tonnetz_keys = [AxisSource.of_tonnetz(i).key() for i in range(6)]
    assert all(view.axis_boxes[0].findData(k) >= 0 for k in tonnetz_keys)
    assert {"Circle of fifths", "Circle of fifths over time", "Circles of thirds", "Circle of minor thirds over time",
            "Circle of major thirds over time"} <= set(view._preset_keys())
    assert view._select(view._preset_keys()["Circle of major thirds over time"])
    assert view._select(view._preset_keys()["Circle of fifths over time"])
    assert view.axis_boxes[0].findData(AxisSource.of_measure("harmonic_change").key()) >= 0
    layouts = LayoutsDialog(project, "all", sel=1, parent=w)
    assert not layouts.ok.isEnabled() and layouts.choice.checks["umap"].text() == "UMAP"
    layouts.choice.checks["pacmap"].setChecked(True)
    assert layouts.ok.isEnabled() and layouts.spec()["names"] == ["pacmap"]
    w.close()


def test_outlines_in_3d():
    from hz441.analysis.songmap import outline3d

    cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    verts, tri, edges = outline3d(np.vstack([cube, [[0.5, 0.5, 0.5]]]))
    assert len(verts) == 9 and len(tri) == 12            # 6 square faces, two triangles each
    assert len(edges) == 12                               # the cube's 12 edges; no face diagonals
    sq = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1], [0.5, 0.5, 1]], float)
    verts, tri, edges = outline3d(sq)                     # coplanar: a flat square
    assert len(verts) == 4 and len(tri) == 2 and len(edges) == 4 and np.allclose(verts[:, 2], 1)
    verts, tri, edges = outline3d(np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], float))
    assert len(tri) == 0 and edges.tolist() == [[0, 1]] and np.allclose(sorted(verts[:, 0]), [0, 2])
    assert len(outline3d(np.zeros((1, 3)))[0]) == 0


def test_new_walk_button_and_passage_markers_switch(project, monkeypatch):
    import sys

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))   # Qt slots report here
    w = MainWindow(project)
    w.show()
    for _ in range(20):
        app.processEvents()
    walks = w.docking.docks["walks"].widget()
    walks.new_button.click()                       # used to pass Qt's 'checked' flag as the start
    for _ in range(20):
        app.processEvents()
    assert not errors, errors
    walks.pause()
    # The walk's line looks as the leading line of the 3D view (not bolder).
    from hz441.gui.space_view import LINE_LOOK
    view = w.docking.docks[w.docking.views[0]].widget()
    tid = int(w.state.embedding.track_ids[0])
    w.state.set_walk([(tid, 0.0, 4.0)], 0)
    view._update_walk()
    assert view.walk_line.visible and np.isclose(view.walk_line.material.thickness, LINE_LOOK[0][0])
    assert np.allclose(view.walk_line.geometry.colors.data[:, 3], LINE_LOOK[0][1])
    walks.preset.setCurrentIndex(walks.preset.findData("Drift"))
    walks.palette_box.setValue(50)                 # the palette: an option kept across presets
    assert walks.options().palette == 0.5 and walks.preset.currentData() == "Drift"
    walks.preset.setCurrentIndex(walks.preset.findData("DJ"))
    assert walks.options().palette == 0.5 and walks.preset.currentData() == "DJ"
    # The key: DJ holds it; another strength is no longer DJ.
    assert walks.groups["Steering"].isAncestorOf(walks.key) and walks.key.isEnabled()
    assert walks.key.value() == 100 and walks.options().key == 1.0
    walks.key.setValue(50)
    assert walks.options().key == 0.5 and walks.preset.currentData() != "DJ"
    walks.preset.setCurrentIndex(walks.preset.findData("DJ"))
    assert walks.key.value() == 100 and walks.preset.currentData() == "DJ"
    # The strip on the left, the options on the right in groups (one column, scrolled); the splitter
    # remembered.
    assert walks.splitter.widget(0).isAncestorOf(walks.strip) and walks.splitter.widget(1).isAncestorOf(walks.preset)
    assert walks.groups["Steering"].isAncestorOf(walks.palette_box) and walks.palette_box.isVisibleTo(walks)
    assert walks.groups["Pieces"].isAncestorOf(walks.look_back)
    walks.splitter.setSizes([300, 700])
    walks.splitter.splitterMoved.emit(300, 1)
    app.processEvents()
    sizes = walks.splitter.sizes()
    walks.splitter.setSizes([700, 300])               # changed without saving: restored as saved
    walks._restore()
    app.processEvents()
    assert walks.splitter.sizes() == sizes
    # A natural start and end: from the focused song's beginning to another song's end.
    import time
    emb = walks.chooser.embedding()
    ids = ids_by_label(project, emb)
    w.state.set_focus(ids["quiet_intro"])
    walks.start_from.setCurrentIndex(walks.start_from.findData("beginning"))
    walks.length.setCurrentIndex(walks.length.findData(0))
    walks.end.setCurrentIndex(walks.end.findData("song_end"))
    assert walks.end_song_pair.isVisibleTo(walks)
    walks.end_song.setCurrentIndex(walks.end_song.findData(ids["high"]))
    walks.new_walk()
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and (walks.walk is None or not walks.walk.ended or walks._planning):
        app.processEvents()
        time.sleep(0.01)
    walks.pause()
    assert not errors, errors
    ps = walks.walk.plan.pieces
    assert ps[0].track_id == ids["quiet_intro"] and ps[0].start == 0.0
    high = emb.rows(ids["high"])
    assert ps[-1].track_id == ids["high"] and ps[-1].row + ps[-1].beats == high.stop
    walks.end.setCurrentIndex(walks.end.findData("anywhere"))
    assert not walks.end_song_pair.isVisibleTo(walks)
    walks.start_from.setCurrentIndex(walks.start_from.findData("now"))
    # Earlier journey settings: the focused song goes to End.
    QSettings().setValue("walks/journey", "both")
    walks._restore()
    assert walks.journey.currentData() == "waypoints" and walks.end.currentData() == "focus"
    walks.journey.setCurrentIndex(walks.journey.findData("off"))
    walks.end.setCurrentIndex(walks.end.findData("anywhere"))
    # The walker judges jumps on the space's blocks (from the project), Present by default; it is kept
    # for the next walks in the same space and songs.
    walker = walks.planner._walker_for(emb, project.tracks(), None, walks.planner.gen, walks.options())
    assert walker.blocks.parts is project.walk_blocks(emb).parts and walks.options().weights == ()
    assert walks.planner._walker_for(emb, project.tracks(), None, walks.planner.gen, walks.options()) is walker
    from hz441.walk import Walker
    walker = Walker(emb, project.tracks(), walker.blocks)              # a fresh one: no key track yet
    # A piece's rows name its key once the walker's key track is known.
    from types import SimpleNamespace
    keep_walk = walks.walk
    walks.walk = SimpleNamespace(walker=walker)
    row = int(np.flatnonzero(~emb.silent)[5])
    assert walks._key_text(SimpleNamespace(row=row)) == ""            # not computed: nothing said
    walker.keys()
    assert walks._key_text(SimpleNamespace(row=row)).startswith("Key: ")
    walks.walk = keep_walk
    walks.palette_size.setValue(9)
    walks.preset.setCurrentIndex(walks.preset.findData("Drift"))
    assert walks.options().palette_size == 9 and walks.preset.currentData() == "Drift"
    walks.set_options(walks.options())
    assert walks.palette_box.value() == 50 and walks.palette_size.value() == 9
    assert walks.palette_size.specialValueText().startswith("auto (")
    # Cuts: one length in seconds, each preset its own, and a regularity; pieces in beats saved before
    # are carried over to a length once.
    assert walks.options().piece == 4.0
    walks.preset.setCurrentIndex(walks.preset.findData("DJ"))
    assert walks.piece.value() == 12.0 and walks.options().key == 1.0
    walks.regularity.setValue(50)
    assert walks.options().regularity == 0.5 and walks.preset.currentData() == "Custom"
    walks.preset.setCurrentIndex(walks.preset.findData("Drift"))
    assert walks.options().regularity == 0.0 and walks.piece.value() == 4.0
    settings = QSettings()
    settings.remove("walks/piece")
    settings.setValue("walks/pieces", "fixed")
    settings.setValue("walks/every", 4)
    walks._restore()
    assert abs(walks.piece.value() - 4 * 0.47) < 0.01
    walks._save()                                      # saved as a length: not carried over again
    settings.setValue("walks/every", 8)
    walks._restore()
    assert abs(walks.piece.value() - 4 * 0.47) < 0.01
    for k in ("walks/pieces", "walks/every"):
        settings.remove(k)
    walks.preset.setCurrentIndex(walks.preset.findData("Drift"))
    # Judge jumps by: Present stores no weights (it follows the space); a score sets the boxes, a changed
    # weight makes it Custom; weights, planning and quiet landings are kept across presets and saved; a
    # groove share saved before is carried over once.
    from hz441.blocks import PERCUSSION, PRESENT, score_weights
    from hz441.gui.walks_panel import COLUMNS
    space = walks._space_blocks()
    o = walks.options()
    assert o.weights == () and o.plan_ahead == 2 and o.quiet == 1.0 and walks.judge.currentData() == PRESENT
    assert {b: box.value() for b, box in walks.weight_boxes.items() if box.value()} == {
        b: round(100 * w) for b, w in score_weights(PRESENT, space)}
    walks.judge.setCurrentIndex(walks.judge.findData("Rhythm Lock"))
    assert dict(walks.options().weights) == {"spectrum": 0.1, "harmony": 0.1, "dynamics": 0.3, "percussion": 1.0}
    walks.weight_boxes["timbre"].setValue(50)
    assert walks.judge.currentData() == "Custom" and dict(walks.options().weights)["timbre"] == 0.5
    walks.weight_boxes["timbre"].setValue(0)
    assert walks.judge.currentData() == "Rhythm Lock"
    walks.plan_ahead.setCurrentIndex(walks.plan_ahead.findData(0))
    walks.quiet.setValue(0)
    walks.preset.setCurrentIndex(walks.preset.findData("Collage"))
    o = walks.options()
    assert o.plan_ahead == 0 and o.quiet == 0.0 and dict(o.weights)["percussion"] == 1.0
    assert walks.preset.currentData() == "Collage"
    walks.weight_boxes["timbre"].setValue(70)
    walks._restore()
    assert walks.judge.currentData() == "Custom" and dict(walks.options().weights)["timbre"] == 0.7
    assert walks.options().plan_ahead == 0
    walks.set_options(dataclasses.replace(walks.options(), weights=(), plan_ahead=2, quiet=1.0))
    assert walks.judge.currentData() == PRESENT and walks.options().weights == ()
    walks._save()
    walks._restore()
    assert walks.options().weights == ()
    settings.remove("walks/weights")
    settings.setValue("walks/groove", 0.5)
    walks._restore()
    assert dict(walks.options().weights)["percussion"] == PERCUSSION * 2 and walks.judge.currentData() == "Custom"
    settings.remove("walks/groove")
    walks.set_options(dataclasses.replace(walks.options(), weights=()))
    walks.preset.setCurrentIndex(walks.preset.findData("Drift"))
    assert walks.strip.horizontalHeaderItem(COLUMNS.index("Junction")).toolTip().startswith("How well")
    assert walks.strip.horizontalHeaderItem(COLUMNS.index("Seam")).toolTip().startswith("How smooth")
    # Song walks: the Form group; a form turns the palette on; planned whole, parts in the strip;
    # a part re-rolled; the recipe saved and loaded back as a song walk.
    from hz441.gui.walks_panel import PART_COL
    from hz441.song import SongWalk

    def wait_planned():
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and walks._planning:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        walks.pause()

    assert walks.groups["Form"].isAncestorOf(walks.form) and not walks.form_text_row.isVisibleTo(walks)
    w.state.set_focus(ids["low"])
    walks.start_from.setCurrentIndex(walks.start_from.findData("focus"))
    walks.palette_box.setValue(0)
    walks.form.setCurrentIndex(walks.form.findData("Flexible"))
    assert walks.palette_box.value() == 100 and walks.form_text.text() == "A B x x C x x x"
    assert walks.form_text_row.isVisibleTo(walks) and walks.form_text.isReadOnly() and not walks.length.isEnabled()
    walks.form.setCurrentIndex(walks.form.findData("custom"))
    assert not walks.form_text.isReadOnly()
    walks.form_text.setText("A x8")
    walks._on_form_text()
    assert "x" in walks.status.text() and walks.form_text.styleSheet()
    walks.new_walk()
    assert walks.status.text().startswith("The form cannot be read") and not walks._planning
    walks.form_text.setText("A6 B6 x C6 x")
    walks._on_form_text()
    assert not walks.form_text.styleSheet()
    assert QSettings().value("walks/custom_form") == "A6 B6 x C6 x"
    walks.preset.setCurrentIndex(walks.preset.findData("Wander"))
    walks.new_walk()
    wait_planned()
    assert not errors, errors
    song = walks.walk
    assert isinstance(song, SongWalk) and song.order[:2] == ["A", "B"] and walks._limit() == 0
    assert not walks.strip.isColumnHidden(PART_COL) and walks.strip.rowCount() == len(song.plan.pieces)
    assert walks.strip.item(0, PART_COL).text() == "A1"
    seam = COLUMNS.index("Seam")                       # the first piece starts; the next ones have a seam
    assert walks.strip.item(0, seam).text() == "start"
    assert all(walks.strip.item(r, seam).text().endswith("%") for r in range(1, walks.strip.rowCount()))
    assert walks.status.text().startswith("Song walk in") and "fading out" in walks.status.text()
    b_row = next(k for k, p in enumerate(song.plan.pieces) if p.part == "B1")
    walks.reroll_part("B")
    wait_planned()
    assert not errors, errors
    again = walks.walk
    assert again is not song and again.rerolls == 1 and again.plan.pieces[:b_row] == song.plan.pieces[:b_row]
    recipe = str(project.data_dir.parent / "song.walk.json")
    walks.save_recipe(recipe)
    assert json.load(open(recipe))["song"]["form"] == "A6 B6 x C6 x"
    walks.form.setCurrentIndex(walks.form.findData("free"))
    walks.load_recipe(recipe)
    walks.pause()
    assert not errors, errors
    loaded = walks.walk
    assert isinstance(loaded, SongWalk) and loaded.order == again.order and walks.form.currentData() == "custom"
    assert walks.form_text.text() == "A6 B6 x C6 x" and walks.strip.rowCount() == len(again.plan.pieces)
    # The walk in Timelines: published by the Walks panel, drawn on its own clock, its own tracks;
    # the playhead follows the walk, a click seeks it.
    assert len(w.state.walk_pieces) == len(loaded.plan.pieces)
    tl = w.docking.docks["timelines"].widget()
    song_tracks = tl.keys()
    tl.mode.setCurrentIndex(tl.mode.findData("walk"))
    app.processEvents()
    assert tl.keys()[:3] == ["walk:songs", "walk:parts", "walk:junction"] and tl.list_box.isVisibleTo(tl)
    assert len(tl.plots) == len(tl.keys()) and tl.title.text().startswith("Song walk")
    assert tl.duration == pytest.approx(loaded.length)
    tl._add_track("walk:palette")
    assert QSettings().value("timelines/walk_tracks")[-1] == "walk:palette"
    walks.seek(loaded.length / 2)
    app.processEvents()
    assert w.state.walk_time == pytest.approx(loaded.length / 2)
    assert tl.playheads[0].isVisible() and tl.playheads[0].value() == pytest.approx(loaded.length / 2)
    text = tl._describe_x(loaded.length / 2, 0.5)
    assert "piece" in text and any(p.part in text for p in loaded.plan.pieces)
    tl._seek_at(1.0, 0.5)
    app.processEvents()
    assert w.state.walk_time == pytest.approx(1.0)
    walks.pause()
    # Per frame: every piece analysed on its own (excerpts), redrawn as they come.
    tl.resolution.setCurrentIndex(tl.resolution.findData("frame"))
    app.processEvents()
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and "analysing" in tl.info.text():
        app.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        app.processEvents()
    assert "per frame" in tl.info.text() and "analysing" not in tl.info.text(), tl.info.text()
    assert not errors, errors
    tl.resolution.setCurrentIndex(tl.resolution.findData("beat"))
    tl.mode.setCurrentIndex(tl.mode.findData("song"))     # each mode keeps its own tracks
    assert tl.keys() == song_tracks
    tl.mode.setCurrentIndex(tl.mode.findData("walk"))
    assert tl.keys()[-1] == "walk:palette"
    walks.form.setCurrentIndex(walks.form.findData("free"))
    walks.new_walk()
    wait_planned()
    assert not isinstance(walks.walk, SongWalk) and walks.strip.isColumnHidden(PART_COL)
    walks.pause()
    for _ in range(5):
        app.processEvents()
    assert tl.title.text().startswith("Walk ·")                # redrawn for the new walk
    walks.stop()                                               # (a plan on its way is dropped)
    app.processEvents()
    assert tl.title.text().startswith("No walk") and not tl.plots
    tl.mode.setCurrentIndex(tl.mode.findData("song"))

    view = w.docking.docks["view1"].widget()
    w.state.set_markers((0, [5, 9]))
    app.processEvents()
    assert view.markers.visible
    view.passages_check.setChecked(False)
    assert not view.markers.visible
    view.passages_check.setChecked(True)
    assert view.markers.visible

    w.state.set_shown(list(project.tracks())[:2])                # Time in song: a 0–100 % colour bar
    view.color_mode.setCurrentIndex(view.color_mode.findData("track"))
    app.processEvents()
    assert not view.colorbar.isVisibleTo(view) and not hasattr(view, "ends_check")
    view.color_mode.setCurrentIndex(view.color_mode.findData("time"))
    app.processEvents()
    bar = view.colorbar
    assert bar.isVisibleTo(view) and (bar._lo, bar._hi) == (0.0, 1.0) and bar._fmt(0.5) == "50%"
    trajs = list(view._track_objs.values())
    assert trajs
    for tr in trajs:                                             # coloured by the share of the song's time
        share = tr.times / tr.duration
        expect = view._viridis.map(share, mode="float").astype(np.float32)
        assert np.allclose(tr.rgba, expect, atol=1e-5) and tr.rgba[0, 1] < tr.rgba[-1, 1]
    view.color_mode.setCurrentIndex(view.color_mode.findData("state"))
    app.processEvents()
    assert not view.colorbar.isVisibleTo(view)
    # Lines: on, around the playhead or off, all faint, a dot at each beat; a hovered path drawn whole
    # and solid.
    from hz441.gui.space_view import DOT_WIDER, HOVER, LINE_LOOK, WINDOW_LOOK, WINDOW_WHOLE
    assert [view.lines.itemData(i) for i in range(view.lines.count())] == ["on", "window", "off"]
    view.lines.setCurrentIndex(view.lines.findData("window"))
    view.others.setCurrentIndex(view.others.findData("seconds"))
    app.processEvents()
    tids = list(view._track_objs)
    w.state.set_current_track(tids[0], 1.0)
    app.processEvents()
    lead, other = view._track_objs[tids[0]], view._track_objs[tids[1]]
    assert lead.key[0] == WINDOW_LOOK[0] and other.key[0] == WINDOW_LOOK[1]
    assert abs(lead.line.material.thickness - WINDOW_LOOK[0][0]) < 1e-6
    alpha = lead.line.geometry.colors.data[:, 3]
    assert alpha.max() <= WINDOW_LOOK[0][1] + 1e-6
    assert not np.isfinite(lead.line.geometry.positions.data[:, 0]).all()     # only a stretch
    dots = lead.dots.geometry                                                    # the beats, standing out
    assert np.array_equal(dots.positions.data, lead.line.geometry.positions.data, equal_nan=True)
    shown = alpha > 0
    assert (dots.colors.data[shown, 3] > alpha[shown]).all() and (dots.colors.data[~shown, 3] == 0).all()
    assert abs(lead.dots.material.size - (WINDOW_LOOK[0][0] + DOT_WIDER)) < 1e-6
    stretch = np.isfinite(other.line.geometry.positions.data[:, 0])
    assert 0 < stretch.sum() < len(other.x)                                     # same time: a stretch
    view._set_hover(tids[1])                       # hovered around the playhead: its stretch, solid
    assert other.key[0] == HOVER and abs(other.line.material.thickness - HOVER[0]) < 1e-6
    pos = other.line.geometry.positions.data
    assert np.array_equal(np.isfinite(pos[:, 0]), stretch)
    assert other.line.geometry.colors.data[stretch, 3].max() > WINDOW_LOOK[1][1]
    assert abs(other.dots.material.size - (HOVER[0] + DOT_WIDER)) < 1e-6
    view._set_hover(None)
    assert other.key[0] == WINDOW_LOOK[1]
    view.others.setCurrentIndex(view.others.findData("off"))                    # others: off
    app.processEvents()
    lead, other = view._track_objs[tids[0]], view._track_objs[tids[1]]
    assert not np.isfinite(other.line.geometry.positions.data).any()
    assert 0 < np.isfinite(lead.line.geometry.positions.data[:, 0]).sum() < len(lead.x)
    view.others.setCurrentIndex(view.others.findData("whole"))
    app.processEvents()
    assert view._track_objs[tids[1]].key[0] == WINDOW_WHOLE     # whole, stronger than with Lines: on
    view._set_hover(tids[1])                       # others whole: hovered, the whole path, solid
    assert view._track_objs[tids[1]].key == (HOVER, 0, len(view._track_objs[tids[1]].x))
    view._set_hover(None)
    # A click plays the beat alone; a second click on the same song soon after plays on from the first.
    asked = []
    w.state.excerptsRequested.connect(lambda ex, key: asked.append(("beat", ex, key)))
    w.state.seekRequested.connect(lambda tid, t: asked.append(("on", tid, t)))
    emb = view.emb
    row = emb.rows(tids[1]).start + 3
    view._last_click = None
    view._click_beat((tids[1], float(emb.times[row]), row))
    assert asked == [("beat", [(tids[1], float(emb.times[row]), float(emb.times[row]) + float(emb.durations[row]))], None)]
    view._click_beat((tids[1], float(emb.times[row + 1]), row + 1))
    assert asked[-1] == ("on", tids[1], float(emb.times[row]))
    view._click_beat((tids[1], float(emb.times[row]), row))                     # a third: a beat again
    assert asked[-1][0] == "beat"
    view._last_click = (view._last_click[0] - 10.0,) + view._last_click[1:]     # long after: a beat again
    view._click_beat((tids[1], float(emb.times[row]), row))
    assert asked[-1][0] == "beat" and sum(a[0] == "on" for a in asked) == 1
    view.lines.setCurrentIndex(view.lines.findData("on"))                       # whole paths, faint
    app.processEvents()
    assert not view.others.isVisibleTo(view)
    for tr in view._track_objs.values():
        assert tr.key[1:] == (0, len(tr.x)) and tr.key[0] in LINE_LOOK
        assert np.array_equal(np.isfinite(tr.line.geometry.positions.data[:, 0]), np.isfinite(tr.x[:, 0]))
    view.lines.setCurrentIndex(view.lines.findData("off"))
    app.processEvents()
    assert all(tr.line is None and tr.dots is None for tr in view._track_objs.values())
    assert not errors, errors
    w.close()


def test_focused_song_cued_before_anything_plays(project, monkeypatch):
    """Before anything has played, the focused song waits in the player at 0:00 as the current song:
    around the playhead, the 3D view draws its first seconds, and seeking moves them; a newly focused
    song takes its place until something plays. With no song at all, every path is drawn at the
    playhead's time."""
    import sys

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))
    w = MainWindow(project)
    w.show()
    for _ in range(20):
        app.processEvents()
    view = w.docking.docks["view1"].widget()
    view.lines.setCurrentIndex(view.lines.findData("window"))
    view.window.setValue(2)
    emb = view.emb
    a, b = (int(t) for t in emb.track_ids[:2])
    w.state.set_shown([a, b])
    w.state.set_focus(a)
    app.processEvents()
    player = w.player
    assert w.state.current_track == a and player.loaded_track == a and not player.playing
    assert w.state.position == 0.0

    def drawn(tid):
        tr = view._track_objs[tid]
        shown = np.isfinite(tr.line.geometry.positions.data[:, 0])
        return tr.times[shown]

    first = drawn(a)
    assert len(first) and first.min() == 0.0 and first.max() <= 2.0 + 1e-6     # its first seconds
    assert len(drawn(b)) == np.isfinite(view._track_objs[b].x[:, 0]).sum()     # others: whole
    player.seek(10.0)                                                            # the slider
    app.processEvents()
    later = drawn(a)
    assert w.state.position == 10.0 and later.min() >= 7.0 and later.max() <= 12.0
    w.state.set_focus(b)                                                         # not played: b instead
    app.processEvents()
    assert w.state.current_track == b and player.loaded_track == b and w.state.position == 0.0
    w.state.set_current_track(-1)                                                # no song at all
    app.processEvents()
    for tid in (a, b):                     # each its stretch at 0:00 (a silent lead-in draws nothing)
        tr = view._track_objs[tid]
        _look, lo, hi = tr.key
        assert view._window_centre(tid) == 0.0 and lo == 0 and 0 < hi < len(tr.x) and tr.times[hi - 1] <= 2.0
    w.state.request_seek(a, 5.0)                                                 # played: kept
    app.processEvents()
    w.state.set_focus(b)
    app.processEvents()
    assert player.loaded_track == a and w.state.current_track == a
    assert not errors, errors
    QSettings().clear()
    w.close()


def test_3d_rotation_trackball_or_orbit(project):
    """View → 3D rotation: trackball by default, orbit on demand, switched in every open 3D scene
    at once and remembered; orbit keeps Z up and levels the camera when chosen."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pylinalg as la
    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow
    from hz441.gui.scene3d import rotation

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    view = w.docking.docks["view1"].widget()
    surface = w.docking.docks["surface"].widget()
    turnings = [view.controller, surface.controller]
    assert rotation() == "trackball" and w.rotation_actions["trackball"].isChecked()
    assert all(t.mode == "trackball" and t.active.enabled and not t._all["orbit"].enabled for t in turnings)

    def roll(camera):                        # height of the camera's right-hand direction
        return abs(la.vec_transform_quat((1, 0, 0), camera.world.rotation)[2])

    def centred(camera, target):             # same distance from the target, still looking at it
        pos = np.asarray(camera.world.position)
        ahead = la.vec_transform_quat((0, 0, -1), camera.world.rotation)
        to = np.asarray(target) - pos
        return abs(np.linalg.norm(to) - dist) < 1e-4 and np.dot(ahead, to / np.linalg.norm(to)) > 1 - 1e-6

    t = view.controller
    t.target = (0.1, 0.2, 0.0)
    dist = np.linalg.norm(np.asarray(view.camera.world.position) - (0.1, 0.2, 0.0))
    for _ in range(3):
        t.active.rotate((0.4, 0.3), (0, 0, 400, 300))
        assert centred(view.camera, (0.1, 0.2, 0.0))   # turns about the scene's centre
    assert roll(view.camera) > 0.05          # the trackball rolls the scene over

    w.rotation_actions["orbit"].trigger()
    assert QSettings().value("view/rotation3d") == "orbit"
    assert all(x.mode == "orbit" and x.active.enabled and not x._all["trackball"].enabled for x in turnings)
    assert tuple(t.target) == (0.1, 0.2, 0.0) and roll(view.camera) < 1e-6   # levelled, same target
    for _ in range(3):
        t.active.rotate((0.4, 0.3), (0, 0, 400, 300))
        assert centred(view.camera, (0.1, 0.2, 0.0))
    assert roll(view.camera) < 1e-6          # orbiting keeps Z up
    w.close(); shiboken6.delete(w); del w, view, surface, turnings, t

    w = MainWindow(project)                  # remembered
    assert w.rotation_actions["orbit"].isChecked()
    assert w.docking.docks["view1"].widget().controller.mode == "orbit"
    w.close(); shiboken6.delete(w); del w
    QSettings().clear()
