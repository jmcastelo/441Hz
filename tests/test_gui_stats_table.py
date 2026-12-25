"""The table of the Statistics panel and the choice of its columns, each made alone. The panel: `test_gui_map_stats.py`."""

import os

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
def table(app):
    """Four songs with made-up statistics, none separated into parts; the third has no loudness."""
    from hz441.analysis.song_stats import FROM_PARTS, KEYS, STATS, SongStats
    from hz441.gui.stats_table import StatsTable

    values = np.arange(4.0 * len(STATS)).reshape(4, -1)
    values[:, [KEYS.index(key) for key in FROM_PARTS]] = np.nan
    values[:, KEYS.index("loudness")] = [-10, -30, np.nan, -20]
    stats = SongStats(np.array([11, 12, 13, 14]), values, np.array([0, 3, -1, 1]))
    table = StatsTable()
    table.show_songs(stats, np.arange(4), [("b", "one"), ("a", "two"), ("d", "three"), ("c", "four")])
    return table


def _choose(chooser, name):
    """A preset chosen in the list by hand."""
    pick(chooser.preset, name)
    chooser.preset.activated.emit(chooser.preset.currentIndex())


# --- the columns ---------------------------------------------------------------------------------


def test_presets(app):
    """Every statistic is in some preset about one thing; Overview is short, and has something of nearly every group."""
    from hz441.analysis.song_stats import BY_KEY, GROUPS
    from hz441.gui.stats_columns import BY_GROUP, COLUMNS, HOME, PRESETS

    assert next(iter(PRESETS)) == "Overview" and PRESETS["All"] == COLUMNS
    assert all(set(keys) <= set(COLUMNS) and len(keys) == len(set(keys)) for keys in PRESETS.values())
    about = {key for name, keys in PRESETS.items() if name not in ("Overview", "All") for key in keys}
    assert about == set(COLUMNS)
    groups = {BY_KEY[key].group for key in PRESETS["Overview"] if key != HOME}
    assert len(PRESETS["Overview"]) <= 12 and set(GROUPS) - groups == {"Key", "Recurrence", "Harmony"}
    assert [key for items in BY_GROUP.values() for key, *_ in items] == list(COLUMNS)


def test_a_preset_is_chosen_and_changed(app):
    """Ticking another column makes it Custom, until what is ticked is a preset again."""
    from hz441.gui.stats_columns import CUSTOM, PRESETS, ColumnChooser

    chooser = ColumnChooser()
    told = []
    chooser.changed.connect(lambda: told.append(chooser.keys()))
    assert chooser.name() == "Overview" and chooser.form.ticked() == chooser.keys() and chooser.preset.findData(CUSTOM) < 0
    _choose(chooser, "Sound")
    assert set(chooser.keys()) == set(PRESETS["Sound"]) and chooser.form.ticked() == chooser.keys()
    chooser.form.boxes["bpm"].click()
    assert "bpm" in chooser.keys() and chooser.preset.currentData() == CUSTOM
    chooser.form.boxes["bpm"].click()
    assert chooser.preset.currentData() == "Sound" and chooser.preset.findData(CUSTOM) < 0
    assert len(told) == 3
    _choose(chooser, "Sound")                                        # as it is: nothing to tell
    chooser.set_keys(())                                             # no columns is no choice
    assert len(told) == 3 and chooser.name() == "Sound"


def test_a_group_is_ticked_at_once(app):
    from PySide6.QtCore import Qt

    from hz441.gui.stats_columns import BY_GROUP, ColumnChooser

    chooser = ColumnChooser()
    form, keys = chooser.form, {key for key, *_ in BY_GROUP["Sound"]}
    head = form.groups["Sound"]
    assert head.checkState() == Qt.CheckState.PartiallyChecked and form.groups["Recurrence"].checkState() == Qt.CheckState.Unchecked
    others = set(chooser.keys()) - keys
    head.click()
    assert set(chooser.keys()) == others | keys and head.checkState() == Qt.CheckState.Checked
    head.click()
    assert set(chooser.keys()) == others and head.checkState() == Qt.CheckState.Unchecked


def test_the_last_column_stays(app):
    from hz441.gui.stats_columns import ColumnChooser

    chooser = ColumnChooser()
    chooser.set_keys(["bpm"])
    chooser.form.boxes["bpm"].click()
    assert chooser.keys() == ("bpm",) and chooser.form.boxes["bpm"].isChecked()


def test_presets_of_ones_own(app):
    """Saved under a name of its own, in the list, there next time; removed, its columns stay."""
    from hz441.gui.stats_columns import CUSTOM, ColumnChooser

    chooser = ColumnChooser()
    form = chooser.form
    form.boxes["jitter"].click()
    kept = chooser.keys()
    for name, may in (("", False), ("  ", False), ("Sound", False), (CUSTOM, False), ("Mine", True)):
        form.name.setText(name)
        assert form.save.isEnabled() == may, name
    assert form.remove.isHidden()
    form.save.click()
    assert chooser.preset.currentData() == "Mine" and not form.name.text() and not form.remove.isHidden()
    _choose(chooser, "All")
    assert form.remove.isHidden()                                    # one of the application's
    again = ColumnChooser()
    assert again.name() == "All"
    _choose(again, "Mine")
    assert again.keys() == kept and ColumnChooser().name() == "Mine"
    again.form.remove.click()
    assert again.keys() == kept and again.name() == CUSTOM and again.preset.findData("Mine") < 0
    assert ColumnChooser().own == {}


@pytest.mark.parametrize("saved", ["[1, 2]", "not json", '{"Mine": 3}', '{"Mine": ["gone"], "All": ["bpm"]}'])
def test_settings_that_make_no_sense(app, saved):
    from PySide6.QtCore import QSettings

    from hz441.gui.stats_columns import ColumnChooser

    QSettings().setValue("stats/presets", saved)
    QSettings().setValue("stats/columns", "gone,nothing")
    chooser = ColumnChooser()
    assert chooser.own == {} and chooser.name() == "Overview"


def test_the_form_opens_where_there_is_room(app):
    """Under its button, or above it at the bottom of the screen; inside the screen either way."""
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QFrame, QToolButton

    from hz441.gui.controls import open_under

    button, form = QToolButton(), QFrame()
    form.setFixedSize(300, 200)
    button.setFixedSize(60, 24)
    button.show()
    room = button.screen().availableGeometry()
    button.move(room.left() + 40, room.top() + 40)
    open_under(form, button)
    corner = button.mapToGlobal(QPoint(0, 0))
    assert (form.x(), form.y()) == (corner.x(), corner.y() + 24)
    button.move(room.right() - 70, room.bottom() - 40)
    open_under(form, button)
    corner = button.mapToGlobal(QPoint(0, 0))
    assert corner.y() > room.bottom() - 100 and form.y() == corner.y() - 200 and form.x() + 300 <= room.right() + 1
    form.close()
    button.close()


# --- the table -----------------------------------------------------------------------------------


def _names(table):
    return [table.songs.name(c) for c in range(table.model().columnCount()) if not table.isColumnHidden(c)]


def test_the_columns_chosen_are_shown(table):
    """After the artist and the title, in their own order; those of the parts only once there is something in them."""
    from hz441.analysis.song_stats import FROM_PARTS, KEYS
    from hz441.gui.stats_columns import COLUMNS

    assert table.known() == tuple(key for key in COLUMNS if key not in FROM_PARTS)
    table.show_columns(("loudness", "home", "voice_share", "bpm"))
    assert _names(table) == ["Artist", "Title", "Home key", "Tempo", "Loudness"] and table.columns() == ("home", "bpm", "loudness")
    stats = table.songs.stats
    stats.values[2, KEYS.index("voice_share")] = 0.5
    table.show_songs(stats, np.arange(4), table.songs.meta)
    assert _names(table) == ["Artist", "Title", "Home key", "Tempo", "Loudness", "Voice"]


def test_a_column_keeps_the_width_it_was_given(table):
    """Each is as wide as its text the first time it is shown; then as wide as it is left."""
    from hz441.analysis.song_stats import KEYS

    table.show_columns(("bpm",))
    tempo, places = (3 + KEYS.index(key) for key in ("bpm", "places"))
    assert table.columnWidth(tempo) != table.horizontalHeader().defaultSectionSize()
    table.setColumnWidth(tempo, 151)
    table.show_columns(("places",))
    table.show_columns(("places", "bpm"))
    assert table.columnWidth(tempo) == 151 and table.columnWidth(places) != 151


def test_long_names_take_two_lines():
    from hz441.gui.stats_table import on_two_lines

    assert on_two_lines("Loudness") == "Loudness" and on_two_lines("Loudness smoothness") == "Loudness\nsmoothness"
    assert on_two_lines("Dynamic range (dB)") == "Dynamic\nrange (dB)" and on_two_lines("Tune comes back") == "Tune\ncomes back"


def test_the_order_of_the_songs(app, table):
    """Those without a value last; the order stays when its column is hidden or the songs change, and is remembered."""
    from PySide6.QtCore import QSettings, Qt

    from hz441.analysis.song_stats import KEYS
    from hz441.gui.stats_table import StatsTable

    assert table.order() == "artist" and table.track_ids() == [12, 11, 14, 13]
    loudness = 3 + KEYS.index("loudness")
    table.sortByColumn(loudness, Qt.SortOrder.DescendingOrder)
    assert table.track_ids() == [11, 14, 12, 13] and table.order() == "loudness" and table.name_of("loudness") == "Loudness"
    table.show_columns(("bpm",))
    assert table.track_ids() == [11, 14, 12, 13] and table.order() == "loudness"
    songs = table.songs
    table.show_songs(songs.stats, np.array([1, 2, 3]), [("a", "two"), ("d", "three"), ("c", "four")])
    assert table.track_ids() == [14, 12, 13]
    assert QSettings().value("stats/sort") == "loudness:1"
    again = StatsTable()
    again.show_songs(songs.stats, np.arange(4), [("b", "one"), ("a", "two"), ("d", "three"), ("c", "four")])
    assert again.track_ids() == [11, 14, 12, 13]


def test_what_is_copied_is_what_is_shown(table, tmp_path, monkeypatch):
    """The columns shown and the songs in their order, unformatted; all the columns if they are asked for."""
    from hz441.gui import stats_table
    from hz441.gui.stats_columns import COLUMNS

    table.show_columns(("loudness", "home"))
    lines = table.text().splitlines()
    assert lines[0] == "Artist,Title,Home key,Loudness (dB)" and [line.split(",")[0] for line in lines[1:]] == ["a", "b", "c", "d"]
    assert lines[4] == "d,three,–,"                                  # no clear key, no value
    assert table.text([12], "\t").splitlines()[1].split("\t")[-1] == "-30"
    out = tmp_path / "s.csv"
    monkeypatch.setattr(stats_table.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    table.export()
    assert out.read_text(encoding="utf-8") == table.text()
    table.export(COLUMNS)
    assert len(out.read_text(encoding="utf-8").splitlines()[0].split(",")) == 2 + len(COLUMNS)


def test_the_table_tells_what_is_clicked(table):
    """A song, or a statistic; the names of the songs and the home key are none."""
    from hz441.analysis.song_stats import KEYS

    told = []
    table.songClicked.connect(lambda tid: told.append(("song", tid)))
    table.songDoubleClicked.connect(lambda tid: told.append(("play", tid)))
    table.statisticClicked.connect(lambda key: told.append(("statistic", key)))
    table.clicked.emit(table.sorted.index(1, 0))
    table.doubleClicked.emit(table.sorted.index(3, 5))
    for section in (0, 2, 3 + KEYS.index("bpm")):
        table.horizontalHeader().sectionClicked.emit(section)
    assert told == [("song", 11), ("play", 13), ("statistic", "bpm")]


def test_the_menu_of_a_column(table):
    """Any but the names of the songs and the last one can be hidden."""
    from hz441.analysis.song_stats import KEYS

    told, tempo = [], 3 + KEYS.index("bpm")
    table.hideRequested.connect(told.append)
    table.show_columns(("bpm", "loudness"))
    assert not table.menu_of_column(0).actions() and not table.menu_of_column(1).actions()
    (hide,) = table.menu_of_column(tempo).actions()
    hide.trigger()
    assert hide.text() == "Hide Tempo" and told == ["bpm"]
    table.show_columns(("bpm",))
    assert not table.menu_of_column(tempo).actions()


def test_the_menu_of_the_songs(app, table, monkeypatch):
    """The songs selected are checked or copied; the table is exported as shown, or whole."""
    from hz441.gui.stats_columns import COLUMNS

    def acts():
        return {act.text(): act for act in table.menu_of_songs().actions() if act.text()}

    none = acts()
    assert not none["Copy"].isEnabled() and not none["Check these 0 songs"].isEnabled() and none["Export CSV…"].isEnabled()
    table.select_song(14)
    checked, exported = [], []
    table.checkRequested.connect(checked.append)
    monkeypatch.setattr(table, "export", lambda *a: exported.append(a))
    one = acts()
    one["Check this song"].trigger()
    one["Copy"].trigger()
    assert checked == [[14]] and app.clipboard().text() == table.text([14], "\t")
    one["Export CSV…"].trigger()
    one["Export CSV with all columns…"].trigger()
    assert exported == [(), (COLUMNS,)]


# --- together in the panel -----------------------------------------------------------------------


def test_the_panel_shows_the_columns_chosen(app, project):
    """The choice changes the table, and hiding a column the choice; an order that is not shown is told; the songs checked are
    added to those that were."""
    from PySide6.QtCore import Qt

    from hz441.analysis.song_stats import FROM_PARTS, KEYS
    from hz441.gui.state import AppState
    from hz441.gui.stats_columns import CUSTOM
    from hz441.gui.stats_panel import StatsPanel

    state = AppState(project)
    state.load_embedding("all")
    panel = StatsPanel(state, None)
    panel._refresh()
    table, chooser = panel.table, panel.columns
    assert set(table.columns()) == set(chooser.keys()) - FROM_PARTS
    assert {key for key, box in chooser.form.boxes.items() if not box.isEnabled()} == FROM_PARTS
    table.sortByColumn(3 + KEYS.index("loudness"), Qt.SortOrder.AscendingOrder)
    assert "in order of" not in panel.status.text()
    _choose(chooser, "Rhythm")
    assert set(table.columns()) == set(chooser.keys()) - FROM_PARTS and "loudness" not in table.columns()
    assert panel.status.text().endswith("in order of Loudness, which is not shown")
    table.sortByColumn(3 + KEYS.index("bpm"), Qt.SortOrder.AscendingOrder)
    assert "in order of" not in panel.status.text()
    table.hideRequested.emit("drift")
    assert "drift" not in chooser.keys() and "drift" not in table.columns() and chooser.name() == CUSTOM
    ids = [int(t) for t in state.embedding.track_ids]
    state.set_shown(ids[:2])
    table.checkRequested.emit(ids[1:3])
    assert state.shown == ids[:3]
    state.chords.shutdown()
