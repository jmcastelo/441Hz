"""The Map and the Statistics panel."""

import os

import numpy as np

from helpers import LAYOUTS


def test_map_point_size(project):
    """The Map's point size: Auto (0.6 × the median gap to the nearest point on screen, 3–8 px) or a size
    chosen; checked songs larger; zooming in grows automatic points; remembered."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow
    from hz441.gui.map_panel import POINT_SIZES, auto_point_size

    grid = np.stack(np.meshgrid(np.arange(10.0), np.arange(10.0)), -1).reshape(-1, 2)
    assert auto_point_size(grid * 10) == 6.0                          # gaps of 10 px → 6 px
    assert auto_point_size(grid * 100) == POINT_SIZES[1]              # sparse: at most 8
    assert auto_point_size(grid) == POINT_SIZES[0]                    # crowded: at least 3
    assert auto_point_size(np.zeros((1, 2))) == POINT_SIZES[1]

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    w.resize(1400, 900)
    w.show()
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    m = w.map_panel
    m._refresh()
    for _ in range(10):
        app.processEvents()
    assert m._auto() and m.size_box.text() == "Auto"
    sizes = m.scatter.data["size"]
    assert len(sizes) == len(m.ids) and POINT_SIZES[0] <= sizes.min() <= sizes.max() <= POINT_SIZES[1]

    m.size_box.setValue(5)                                             # chosen
    assert set(m.scatter.data["size"]) == {5.0}
    w.state.set_shown([int(m.ids[0])])
    app.processEvents()
    assert sorted(set(m.scatter.data["size"])) == [5.0, 8.0]           # the checked song 3 px larger

    m.size_box.setValue(1)                                             # Auto again
    m._auto_size = m._drawn_size = 3.0
    vb = m.plot.getViewBox()
    (x0, x1), (y0, y1) = vb.viewRange()
    alone = next(i for i, t in enumerate(m.ids) if "mixed" in project.label(int(t)))   # low has a copy
    cx, cy = m.pos[alone]
    vb.setRange(xRange=(cx - (x1 - x0) / 200, cx + (x1 - x0) / 200),
                yRange=(cy - (y1 - y0) / 200, cy + (y1 - y0) / 200), padding=0)
    m._resize_points()                                                 # what the zoom's timer calls
    assert m._drawn_size == POINT_SIZES[1]                             # zoomed in: one point, full size
    m.size_box.setValue(7)
    w.close(); shiboken6.delete(w); del w, m, vb

    w = MainWindow(project)
    assert w.map_panel.size_box.value() == 7
    w.close(); shiboken6.delete(w); del w
    QSettings().clear()


def test_statistics_panel(project, monkeypatch, tmp_path):
    """The Statistics panel: a row per song of the space with the home key and every statistic,
    sortable, clicking focuses and double-clicking plays, the checked songs alone, the Distribution
    view (the comparison behind, the focused song's line), right-click check and CSV export;
    computed only while visible; its choices remembered."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    import shiboken6
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.song_stats import KEYS, STATS
    from hz441.gui import stats_panel
    from hz441.gui.app import MainWindow
    from hz441.gui.stats_panel import FIXED, StatsModel, histogram_edges

    assert list(histogram_edges(np.array([1.0, 2, 2, 4]), whole=True)) == [0.5, 1.5, 2.5, 3.5, 4.5]
    assert len(histogram_edges(np.linspace(0, 1, 100))) == stats_panel.BINS + 1

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    w.resize(1400, 900)
    w.show()
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    p = w.stats_panel
    assert p.stats is None or not p.isVisible()                       # pinned away: nothing computed
    w.docking.docks["stats"].toggleView(True)
    for _ in range(10):
        app.processEvents()
    if p.stats is None:
        p._refresh()
    ids = list(w.state.embedding.track_ids)
    assert p.stats is not None and p.model.rowCount() == len(ids)
    assert p.model.columnCount() == len(FIXED) + len(STATS)
    assert "Key:" in p.model.headerData(len(FIXED), Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole)
    dur = len(FIXED) + KEYS.index("duration")
    p.table.sortByColumn(dur, Qt.SortOrder.DescendingOrder)
    durations = [p.proxy.data(p.proxy.index(r, dur), StatsModel.SORT) for r in range(p.proxy.rowCount())]
    assert durations == sorted(durations, reverse=True)

    seeks = []
    w.state.seekRequested.connect(lambda t, s: seeks.append((t, s)))
    first = p._tid(p.proxy.index(0, 0))
    p._on_click(p.proxy.index(0, 0))
    assert w.state.focus == first and not seeks
    p._on_double(p.proxy.index(0, 0))
    assert seeks == [(first, 0.0)]

    p._on_header(dur)                                                  # a column clicked: shown in the view
    assert p.statistic.currentData() == "duration"
    items = p.dist.getPlotItem().items
    assert any(isinstance(i, pg.BarGraphItem) for i in items)
    assert not any(isinstance(i, pg.PlotDataItem) for i in items)      # all songs: nothing to compare with
    assert any(isinstance(i, pg.InfiniteLine) and i.pen.color().name() == "#ffd75e" for i in items)
    assert "median" in p.dist_text.text()

    w.state.set_shown(ids[:2])                                         # the checked songs alone
    p.pool.pool.setCurrentIndex(p.pool.pool.findData("checked"))
    for _ in range(5):
        app.processEvents()
    assert p.model.rowCount() == 2
    assert any(isinstance(i, pg.PlotDataItem) for i in p.dist.getPlotItem().items)   # all music behind
    assert "all music" in p.dist_text.text()

    def view(name):
        p.view_buttons.button(stats_panel.VIEWS.index(name)).click()
        app.processEvents()
        return p.texts[stats_panel.VIEWS.index(name)].text()

    w.state.set_focus(ids[0])
    assert p.grouping.isHidden() and not p.statistic.isHidden()
    text = view("Groups")                                              # one artist per song here: none of 3
    assert not p.grouping.isHidden() and "no artist" in text
    p.grouping.setCurrentIndex(p.grouping.findData("decade"))
    assert "Tempo" in view("Groups") or "decade" in p.groups_text.text()
    text = view("Keys")
    assert p.statistic.isHidden()
    homes = p.stats.homes[p.model.rows]
    if (homes >= 0).any():
        wedges = [i for i in p.keys_plot.getPlotItem().items if isinstance(i, stats_panel.QGraphicsPolygonItem)]
        assert "Home keys" in text and wedges
    text = view("Sections")
    offsets, lengths = p._pooled_of(p.model.rows)
    assert (f"{len(lengths)} sections" in text) if len(lengths) else "No sections" in text
    text = view("Profile")
    assert "most apart in" in text
    ticks = p.profile_plot.getAxis("left")._tickLevels[0]
    assert 6 <= len(ticks) <= len(STATS)
    p.compare.setCurrentIndex(p.compare.findData("none"))
    assert "Nothing" in p.profile_text.text()
    view("Distribution")
    assert not any(isinstance(i, pg.PlotDataItem) for i in p.dist.getPlotItem().items)
    text = p.table_text()
    assert text.count("\n") == 3 and text.startswith("Artist,Title,Home key,")
    assert p.table_text([ids[0]]).count("\n") == 2

    out = tmp_path / "s.csv"
    monkeypatch.setattr(stats_panel.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    p._export()
    assert out.read_text().count("\n") == 3
    p.table.sortByColumn(dur, Qt.SortOrder.AscendingOrder)
    w.close(); shiboken6.delete(w); w = p = None

    w = MainWindow(project)                                            # remembered
    p = w.stats_panel
    assert p.statistic.currentData() == "duration" and p.compare.currentData() == "none"
    assert p.pool.pool.currentData() == "checked" and p.grouping.currentData() == "decade"
    assert QSettings().value("stats/sort") == f"{dur}:0"
    w.close(); shiboken6.delete(w); w = p = None
    QSettings().clear()


def test_ticks_are_no_finer_than_their_labels():
    """No two ticks that read the same: whole numbers from 3 to 5 have three ticks, not 3 4 4 4 5."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.profiles import _fmt_bpm
    from hz441.analysis.song_stats import BY_KEY
    from hz441.gui.plot_style import ValueAxis

    _app = QApplication.instance() or QApplication([])
    axis = ValueAxis("bottom")

    def shown(fmt, lo, hi, size):
        axis.fmt = fmt
        return [axis.tickStrings(values, 1, step) for step, values in axis.tickValues(lo, hi, size)]

    assert shown(BY_KEY["places"].fmt, 3, 5, 1000) == [["3", "4", "5"]]
    assert shown(BY_KEY["tune_returns"].fmt, 0.1, 0.14, 1000) == [["10 %", "11 %", "12 %", "13 %", "14 %"]]
    assert shown(BY_KEY["tune_returns"].fmt, 0, 0.7, 350)[0] == ["0 %", "20 %", "40 %", "60 %"]
    assert shown(_fmt_bpm, -100, 100, 350)[0][-1] == "100 BPM"          # below 0 there is no tempo, but there is an axis
    axis.fmt = None                                                    # plain numbers: pyqtgraph's own
    assert axis.tickStrings([3, 3.5, 4], 1, 0.5) == ["3.0", "3.5", "4.0"] and len(axis.tickValues(3, 5, 1000)) > 1


def test_a_statistic_is_written_in_its_unit_under_the_plot(project, monkeypatch):
    """The Distribution's and the Groups' axis: 20 %, not 0.2 nor 200 (x0.001), as in the table and the Map; also
    where no song has a value (these are not separated: no tune), instead of the statistic shown before."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.song_stats import BY_KEY
    from hz441.gui import stats_panel
    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    monkeypatch.setattr(stats_panel, "MIN_GROUP", 1)
    w = MainWindow(project)
    w.show()
    w.state.load_embedding("all")
    w.docking.docks["stats"].toggleView(True)
    for _ in range(5):
        app.processEvents()
    p = w.stats_panel
    if p.stats is None:
        p._refresh()
    try:
        for view, plot in (("Distribution", p.dist), ("Groups", p.groups_plot)):
            p.view_buttons.button(stats_panel.VIEWS.index(view)).click()
            axis = plot.getPlotItem().getAxis("bottom")
            for key, shown in (("tune_returns", ["20 %", "40 %"]), ("duration", ["0.2", "0.4"])):
                p.statistic.setCurrentIndex(p.statistic.findData(key))
                app.processEvents()
                assert axis.tickStrings([0.2, 0.4], axis.autoSIPrefixScale, 0.2) == shown, (view, key)
                assert axis.autoSIPrefixScale == 1 and BY_KEY[key].label in axis.labelText
        assert "(min)" in axis.labelText                               # the unit is told once, in the axis' name
    finally:
        w.close(); shiboken6.delete(w); w = p = None
        QSettings().clear()


def test_song_statistics_in_the_map(project):
    """The Map's Song statistics item (a perspective from the 22 statistics, standardised; missing at
    the middle), the statistics as Axes choices, and the Statistics panel's Show in the Map; the
    statistics computed once and shared."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.song_stats import STATS
    from hz441.analysis.songmap import ITEM_LABELS, perspective_matrix
    from hz441.gui.app import MainWindow

    profiles = project.song_profiles()
    n = len(profiles)
    m = np.random.default_rng(0).normal(size=(n, len(STATS)))
    m[0, 0] = np.nan
    x, cols = perspective_matrix(profiles, ["songstats"], songstats=m)
    assert x.shape == (n, len(STATS)) and np.isfinite(x).all()
    assert cols[0].key == "songstat.clear" and cols[0].item == "songstats" and cols[0].high == "more clear beats"
    assert perspective_matrix(profiles, ["songstats"])[0].shape[1] == 0     # without them: left out
    assert "Song statistics" in ITEM_LABELS["songstats"]

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    w.resize(1400, 900)
    w.show()
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    mp = w.map_panel
    w.docking.show_beside_views("map")
    for _ in range(10):
        app.processEvents()
    mp._refresh()
    mp._set_items({"songstats"})
    assert [c.item for c in mp.map.columns] == ["songstats"] * len(STATS)
    stats = w.state.cached_song_stats(w.state.embedding)
    assert stats is not None and w.state.song_stats(w.state.embedding) is stats   # computed once, kept

    p = w.stats_panel
    p.statistic.setCurrentIndex(p.statistic.findData("bpm"))
    p.against.setCurrentIndex(p.against.findData("duration"))
    assert not p.to_map.isHidden() or p.view_buttons.checkedId() > 1
    p.to_map.click()
    for _ in range(5):
        app.processEvents()
    assert mp._mode() == "axes" and mp._dims() == 2
    assert [b.currentData() for b in mp.axis_boxes[:2]] == ["songstat.bpm", "songstat.duration"]
    assert mp.axis_boxes[0].currentText() == "Tempo (song statistic)"
    # The colour (and axis) entries are grouped, not one long list: measures by measure, song statistics
    # by their groups; entries read short inside their groups.
    from hz441.gui.picker import _Popup
    popup = _Popup(mp.color_box)
    root = popup.model.invisibleRootItem()
    top = [root.child(r).text().split("  (")[0] for r in range(root.rowCount())]
    assert top[:2] == ["Group", "Plain"] and len(top) <= 8, top
    assert {"Sound measures", "Harmony", "Song", "Form (current space)", "Song statistics"} <= set(top)
    measures = root.child(top.index("Sound measures"))
    loud = next(measures.child(r) for r in range(measures.rowCount()) if measures.child(r).text().startswith("Loudness"))
    assert loud.rowCount() == 3 and loud.child(0).text() == "median"
    songstats = root.child(top.index("Song statistics"))
    assert songstats.rowCount() == len({st.group for st in STATS})
    popup.close()
    rows = [stats.row(int(t)) for t in mp.ids]
    want = stats.column("bpm")[rows]
    ok = np.isfinite(want)
    assert np.allclose(mp.pos[ok, 0], want[ok])
    w.close(); shiboken6.delete(w); del w, mp, p
    QSettings().clear()


def test_song_statistics_in_a_job(project, monkeypatch):
    """A space too large to compute its statistics at once: the Statistics panel and the Map wait for one
    background job, drawn when it is done; a failed job is asked for again."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.song_stats import STATS
    from hz441.gui.app import MainWindow
    from hz441.gui.state import AppState

    monkeypatch.setattr(AppState, "SONG_STATS_DIRECT", 0)
    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    w.resize(1400, 900)
    w.show()
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    emb = w.state.embedding
    titles = []
    w.jobs.started.connect(titles.append)

    def wait():
        deadline = time.monotonic() + 60
        while w.jobs.busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        for _ in range(5):
            app.processEvents()

    # A failed job leaves nothing waiting, so the statistics are asked for again.
    w.state.song_stats_soon(emb, w.jobs, lambda s: None, profiles=project.song_profiles())
    w.state._song_stats_dropped(f"Song statistics of {len(emb.track_ids)} songs (all)")     # as on `failed`
    assert not w.state._song_stats_waiting
    wait()
    w.state._song_stats.clear()
    titles.clear()

    p, mp = w.stats_panel, w.map_panel
    w.docking.show_beside_views("map")
    for _ in range(10):
        app.processEvents()
    mp._refresh()
    titles.clear()
    w.docking.docks["stats"].toggleView(True)        # shown: it asks for them, no events processed yet
    p._refresh()
    assert p.stats is None and "Computing" in p.status.text()
    mp._set_items({"songstats"})
    assert not any(c.item == "songstats" for c in mp.map.columns)    # not yet: left out meanwhile
    wait()
    assert titles == [f"Song statistics of {len(emb.track_ids)} songs (all)"]    # one job for both
    assert p.stats is not None and p.stats is w.state.cached_song_stats(emb)
    assert p.stats.values.shape == (len(emb.track_ids), len(STATS))
    assert [c.item for c in mp.map.columns] == ["songstats"] * len(STATS)
    w.close()
    shiboken6.delete(w)
    QSettings().clear()


def test_map_focus_ticks_its_groups(project):
    """Focusing a song ticks its groups in the Map's list (outlined); unticking one hides its outline;
    focusing another song unticks the first one's unless ticked by hand; focus ticks are not saved;
    clicking the focused song again un-picks it; Undo and Redo of the checked songs."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import shiboken6
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    ids = sorted(t.id for t in project.library.tracks())
    pair = project.library.add_selection("pair", "manual", track_ids=ids[:2])   # two groups: in it or not
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    m = w.map_panel
    m._refresh()
    m.group_box.setCurrentIndex(m.group_box.findData("selection"))
    assert len(m.groups) == 2 and not m.outlined

    def item(name):
        return next(m.legend.item(i) for i in range(m.legend.count())
                    if m.legend.item(i).data(Qt.ItemDataRole.UserRole) == name)

    def group_of(r):
        return next(n for n, rows in m.groups.items() if r in rows)

    rows = {group_of(r): r for r in range(len(m.ids))}
    (g1, r1), (g2, r2) = list(rows.items())[:2]
    m._focus_row(r1)
    assert m.outlined == {g1} and item(g1).checkState() == Qt.CheckState.Checked
    assert len(m.hulls) == 2                                           # its outline and label
    assert "focused song" in item(g1).toolTip()
    assert not str_list_of(QSettings().value(f"map/outlined/{m._grouping()}"))   # not saved

    item(g1).setCheckState(Qt.CheckState.Unchecked)                    # untick: the outline goes
    assert not m.outlined and not m.hulls
    m._on_focus()                                                      # the same focus: stays hidden
    assert not m.outlined and not m.hulls

    item(g1).setCheckState(Qt.CheckState.Checked)                      # ticked by hand: the user's
    m._focus_row(r2)
    assert m.outlined == {g1, g2} and m._by_focus == {g2}
    assert str_list_of(QSettings().value(f"map/outlined/{m._grouping()}")) == [g1]
    m._focus_row(r1)
    assert m.outlined == {g1} and item(g2).checkState() == Qt.CheckState.Unchecked

    # Clicked again, the focused song is un-picked: no focus, its group's tick goes (the user's stays).
    item(g1).setCheckState(Qt.CheckState.Unchecked)
    m._focus_row(r2)
    assert w.state.focus == int(m.ids[r2]) and m._by_focus == {g2}
    m._focus_row(r2)
    assert w.state.focus == -1 and not m.outlined and not m.hulls

    # Undo and Redo of the checked songs (Selections menu), whichever panel changed them.
    assert not w.undo_shown_action.isEnabled()
    a, b = int(m.ids[0]), int(m.ids[1])
    w.state.set_shown([a])
    w.state.set_shown([a, b])
    w.state.set_shown([])                                              # e.g. the Songs panel's None
    assert w.undo_shown_action.isEnabled() and not w.redo_shown_action.isEnabled()
    w.undo_shown_action.trigger()
    assert w.state.shown == [a, b] and w.redo_shown_action.isEnabled()
    w.undo_shown_action.trigger()
    assert w.state.shown == [a]
    w.redo_shown_action.trigger()
    assert w.state.shown == [a, b]
    w.state.set_shown([b])                                             # a new change drops the redo steps
    assert not w.redo_shown_action.isEnabled()
    w.undo_shown_action.trigger()
    w.undo_shown_action.trigger()
    w.undo_shown_action.trigger()
    w.undo_shown_action.trigger()
    assert w.state.shown == [] and not w.undo_shown_action.isEnabled()
    w.close(); shiboken6.delete(w); w = m = None
    project.library.delete_selection(pair)
    QSettings().clear()


def str_list_of(value):
    from hz441.gui.layout import str_list
    return str_list(value) if value is not None else []


@LAYOUTS
def test_song_layouts_in_the_map(project, monkeypatch):
    """M25: the Map's neighbour layouts: too few songs → the PCA map with a note; placed at once or in a
    background job (the last picture kept meanwhile for the same points, an empty map for new ones),
    then kept; titled axes, measures in the status line, 3D, sections (no Axes for them), one redraw per
    change of points, the choice and the side column's width remembered."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    import hz441.analysis.songmap as songmap
    import hz441.gui.map_panel as map_panel
    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    m = w.map_panel
    m._refresh()
    n = len(m.ids)
    assert n == 5
    m.layout_box.setCurrentIndex(m.layout_box.findData("tsne"))      # 5 songs: too few
    assert m.map is m._pca_map and "too few songs for t-SNE" in m.status.text()
    assert "neighbours kept" in m.status.text()                       # the PCA map's measures
    assert QSettings().value("map/layout") == "tsne"

    monkeypatch.setattr(songmap, "MIN_POINTS", 4)
    monkeypatch.setattr(map_panel, "MIN_POINTS", 4)
    m._place(keep_view=False)                                          # placed at once (few points)
    assert m.map.title == "t-SNE" and m.map.coords.shape == (n, 3) and not m.map.coords[:, 2].any()
    assert m.quality is not None and "t-SNE map of these 5 songs" in m.status.text()
    assert m.plot.getAxis("bottom").labelText.startswith("t-SNE 1")
    assert not m.map.explained.any()

    def wait():
        deadline = time.monotonic() + 60
        while (m._pending or w.jobs.busy) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()

    # In the background: the same points keep their last picture meanwhile; then the layout, kept: no
    # second job when asked again.
    monkeypatch.setattr(map_panel, "BACKGROUND_POINTS", 0)
    m.layout_box.setCurrentIndex(m.layout_box.findData("umap"))
    assert m.map.title == "t-SNE" and m.stack.currentWidget() is m.plot
    assert "Placing 5 songs by UMAP in the background… The map shows the last picture" in m.status.text()
    wait()
    assert m.map.title == "UMAP" and m.quality is not None and not m._pending
    m.layout_box.setCurrentIndex(m.layout_box.findData("map"))       # its measures: at once, few points
    assert m.map is m._pca_map and m.quality is not None and not w.jobs.busy
    m.layout_box.setCurrentIndex(m.layout_box.findData("umap"))       # from the cache, at once
    assert m.map.title == "UMAP" and not m._pending and not w.jobs.busy
    monkeypatch.setattr(map_panel, "BACKGROUND_POINTS", 300)

    # 3D: a layout of its own, in three dimensions.
    m.dims_box.setCurrentIndex(m.dims_box.findData(3))
    assert m.map.title == "UMAP" and m.map.coords[:, 2].any()
    m.dims_box.setCurrentIndex(m.dims_box.findData(2))

    # Sections: the layouts apply, Axes does not. Changing the points draws once (not the old points
    # again first); placed in the background, the map is empty until the layout arrives.
    drawn = []
    redraw = m._redraw
    m._redraw = lambda *a, keep_view=True: (drawn.append(m._what()), redraw(*a, keep_view=keep_view))
    monkeypatch.setattr(map_panel, "BACKGROUND_POINTS", 0)
    m.points_box.setCurrentIndex(m.points_box.findData("sections"))
    axes = m.layout_box.model().item(m.layout_box.findData("axes"))
    assert not axes.isEnabled() and m.layout_box.parentWidget().isVisibleTo(m)
    if len(m.ids) >= 4:
        assert m.stack.currentWidget() is m.waiting and drawn == []
        assert m.status.text() == f"Placing {len(m.ids)} sections by UMAP in the background…"
        m._restyle()                                                   # other redraws keep it empty
        m._redraw(keep_view=True)
        assert m.stack.currentWidget() is m.waiting
        wait()
        assert m.stack.currentWidget() is m.plot and drawn[-1] == "sections"
        assert m.map.title == "UMAP" and m.map.coords.shape[0] == len(m.ids) and "by UMAP" in m.status.text()
    monkeypatch.setattr(map_panel, "BACKGROUND_POINTS", 300)
    drawn.clear()
    m.points_box.setCurrentIndex(m.points_box.findData("songs"))
    assert drawn == ["songs"] and m.map.title == "UMAP"
    m._redraw = redraw
    assert axes.isEnabled()
    m.layout_box.setCurrentIndex(m.layout_box.findData("axes"))
    assert m._mode() == "axes" and m.map is m._pca_map

    # The side column (groups, nearest songs) takes the width it is given, remembered.
    m.split.setSizes([500, 300])
    m.split.splitterMoved.emit(500, 1)
    assert QSettings().value("map/split") is not None
    w.close()
