"""Small GUI pieces: axes, song trees, styles, layouts, pickers, remembered controls."""

import os
import subprocess
import sys

import numpy as np


def test_log_axis_ticks():
    """Timelines label the curves of logarithmic measures in their units, at round values."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from hz441.gui.timelines_panel import unit_ticks

    rate = unit_ticks("measure:mod_rate", np.log2(2.5), np.log2(13.0))[0]
    assert [label for _, label in rate] == ["12.0 Hz", "6.0 Hz", "3.0 Hz"]   # a quarter of the range apart
    assert np.isclose(rate[-1][0], np.log2(3.0))
    depth = unit_ticks("measure:mod_depth", -1.5, 0.1)[0]
    assert [label for _, label in depth] == ["100 %", "20 %", "5 %"]
    assert unit_ticks("measure:brightness", 10.0, 10.5) is None        # under two round values: plain


def test_time_axis(project):
    from hz441.embedding.axes import AxisSource, values

    emb = project.load_embedding("all")
    secs = values(AxisSource.time(), lambda n: emb, emb)
    frac = values(AxisSource.time(fraction=True), lambda n: emb, emb)
    assert np.array_equal(secs, emb.times)
    for tid in emb.track_ids:
        f = frac[emb.rows(int(tid))]
        assert f[0] == 0 and 0.9 < f[-1] < 1 and np.all(np.diff(f) > 0)
    for s in (AxisSource.time(), AxisSource.time(fraction=True)):
        assert AxisSource.from_key(s.key()) == s


def test_song_tree_groups():
    from hz441.song_tree import song_tree
    from hz441.library import Track

    tracks = {1: Track(1, "/m/a", "Debaser", "Pixies", "Doolittle", "Rock; Alternative", 1989, 1),
              2: Track(2, "/m/b", "Hey", "Pixies", "Doolittle", "Rock", 1989, 5),
              3: Track(3, "/m/c", "Gigantic", "Pixies", "Surfer Rosa", "Rock", 1988, 7),
              4: Track(4, "/m/d", "Cut Your Hair", "Pavement", "Crooked Rain", None, 1994, 2),
              5: Track(5, "/m/Zed.mp3", None, None, None, None, None, None),
              6: Track(6, "/m/f", "Elephant", "The Pixies Tribute", None, None, None, None)}
    ids = [1, 2, 3, 4, 5, 6]
    assert song_tree("list", tracks, ids) == [(None, [4, 1, 3, 2, 6, 5])]
    assert song_tree("artist", tracks, ids) == [("Pavement", [4]), ("Pixies", [1, 3, 2]),
                                                ("The Pixies Tribute", [6]), ("Unknown artist", [5])]
    tree = dict(song_tree("artist_album", tracks, ids))
    assert tree["Pixies"] == [("Surfer Rosa", [3]), ("Doolittle", [1, 2])]     # by year, then track
    assert tree["The Pixies Tribute"] == [("Unknown album", [6])]
    assert dict(song_tree("genre", tracks, ids)) == {"Alternative": [1], "Rock": [1, 3, 2], "No genre": [4, 6, 5]}
    assert [g for g, _ in song_tree("decade", tracks, ids)] == ["1980s", "1990s", "No year"]
    states = {1: (2, "2 · loud"), 2: (0, "0 · quiet"), 3: (2, "2 · loud")}
    assert song_tree("state", tracks, ids, states.get) == [("0 · quiet", [2]), ("2 · loud", [1, 3]),
                                                           ("No sound state", [4, 6, 5])]


def test_style_fits_controls_and_wraps_tooltips():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication, QComboBox, QHBoxLayout, QPushButton, QToolTip, QWidget

    from hz441.gui.style import TIP_CHARS, install

    app = QApplication.instance() or QApplication([])
    install(app)
    w = QWidget()
    row = QHBoxLayout(w)
    box = QComboBox()
    box.addItems(["Off", "Waypoints, then the focused song"])
    button = QPushButton("New")
    row.addWidget(box)
    row.addWidget(button)
    row.addStretch(1)
    w.resize(900, 40)
    w.show()
    app.processEvents()
    first = box.width()
    longest = box.fontMetrics().horizontalAdvance("Waypoints, then the focused song")
    assert longest < first < longest + 60                # as wide as its longest entry, whichever shows
    box.setCurrentIndex(1)
    app.processEvents()
    assert box.width() == first
    box.addItem("A much longer entry added afterwards, which the list must make room for")
    app.processEvents()
    assert box.width() > first + 100
    assert button.width() < 70                           # not Fusion's 80 px minimum, nor stretched

    QToolTip.showText(QPoint(100, 100), "word " * 60)
    app.processEvents()
    label = next(x for x in app.topLevelWidgets() if x.objectName() == "qtooltip_label")
    assert label.wordWrap() and label.width() <= TIP_CHARS * label.fontMetrics().averageCharWidth() + 30
    QToolTip.hideText()
    w.close()


def test_forms_and_rows_fit_their_contents():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import (QApplication, QComboBox, QFormLayout, QLabel, QLineEdit, QPushButton,
                                   QSpinBox, QVBoxLayout, QWidget)

    from hz441.gui.flow_layout import wrap_row
    from hz441.gui.picker import PickerCombo
    from hz441.gui.style import install

    app = QApplication.instance() or QApplication([])
    install(app)
    dialog = QWidget()
    form = QFormLayout(dialog)
    spin, box, name = QSpinBox(), QComboBox(), QLineEdit()
    box.addItems(["k-means (fast)", "HMM"])
    form.addRow("Components", spin)
    form.addRow("Model", box)
    form.addRow("Name", name)
    dialog.resize(800, 200)
    dialog.show()
    app.processEvents()
    assert spin.width() <= spin.sizeHint().width() + 2         # fields at their natural width
    assert box.width() <= box.sizeHint().width() + 2
    assert name.width() > 600                                  # text fields still take the room
    dialog.close()

    picker = PickerCombo()
    picker.add("A song whose title is long enough to need a wide drop-down, really", 1)
    assert picker.minimumSizeHint().width() < picker.sizeHint().width() / 2   # it may give way
    short = PickerCombo()
    short.add("Off", 0)
    assert short.minimumSizeHint().width() == short.sizeHint().width()

    panel = QWidget()
    column = QVBoxLayout(panel)
    info = QLabel("whole songs aligned · alignment cost 0.42 · tempo ratio 1.03 · most passages match")
    info.setWordWrap(True)
    row = wrap_row(QPushButton("Jump"), [QLabel("A:"), picker], info)
    column.addWidget(row)
    column.addStretch(1)
    assert panel.minimumSizeHint().width() < 250               # a long label or picker doesn't widen it
    panel.resize(1400, 300)
    panel.show()
    app.processEvents()
    assert info.height() < 2 * info.fontMetrics().height()   # one line when there is room
    panel.resize(160, 300)
    app.processEvents()
    assert info.width() <= 160 and info.height() >= info.heightForWidth(info.width())   # wrapped, not cut
    panel.close()


def test_flow_layout_keeps_groups_together():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QApplication, QPushButton, QWidget

    from hz441.gui.flow_layout import FlowLayout

    app = QApplication.instance() or QApplication([])
    holder = QWidget()
    flow = FlowLayout(holder)
    a = [QPushButton(f"First {i}") for i in range(3)]
    b = [QPushButton(f"Second {i}") for i in range(3)]
    flow.add_group(a)
    flow.add_group(b)
    widest = max(sum(w.sizeHint().width() for w in g) + 2 * flow.spacing() for g in (a, b))
    for width, together in ((2000, True), (widest + 20, False)):
        flow.setGeometry(QRect(0, 0, width, 200))
        app.processEvents()
        assert len({w.y() for w in a}) == 1 and len({w.y() for w in b}) == 1     # each group on one line
        assert (a[0].y() == b[0].y()) == together                               # side by side when they fit
    flow.setGeometry(QRect(0, 0, 2000, 200))
    sep = flow._separators[1]
    assert a[-1].geometry().right() < sep.geometry().center().x() < b[0].x()    # a line between them
    assert flow.heightForWidth(2000) < flow.heightForWidth(widest + 20)


def test_picker_searches_grouped_entries():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    from hz441.gui.picker import PickerCombo

    app = QApplication.instance() or QApplication([])
    box = PickerCombo()
    songs = [(1, "The Who", "Who's Next", "Baba O'Riley"), (2, "The Who", "Who's Next", "Bargain"),
             (3, "Pixies", "Doolittle", "Debaser"), (4, "Pixies", "Doolittle", "Hey")]
    for tid, artist, album, title in songs:
        box.add(f"{artist} – {title}", tid, (artist, album), title)
    box.set_shortcuts(lambda: [("Checked songs", [4])])
    box.setCurrentIndex(box.findData(3))
    picked = []
    box.activated.connect(picked.append)
    box.show()

    def key(widget, k):
        app.sendEvent(widget, QKeyEvent(QEvent.Type.KeyPress, k, Qt.KeyboardModifier.NoModifier))

    box.showPopup()
    pop = box._popup
    top = [pop.proxy.index(r, 0).data() for r in range(pop.proxy.rowCount())]
    assert top == ["Checked songs", "The Who  (2)", "Pixies  (2)"]
    shortcut = pop.proxy.index(0, 0, pop.proxy.index(0, 0))
    assert shortcut.data() == "Pixies – Hey"                       # shortcuts show their whole text
    assert pop.view.currentIndex().data() == "Debaser"             # the current entry, its group open
    assert not pop.view.isExpanded(pop.proxy.index(1, 0))          # other groups closed
    pop.search.setText("who bab")                                  # every word, any order
    assert pop.view.currentIndex().data() == "Baba O'Riley"
    key(pop.search, Qt.Key.Key_Down)                               # the only match: it stays chosen
    key(pop.search, Qt.Key.Key_Return)
    assert box.currentData() == 1 and picked == [0] and box._popup is None
    box.showPopup()
    box._popup.search.setText("doolittle")                         # a group's name finds its entries:
    key(box._popup.search, Qt.Key.Key_Down)                        # Hey (checked, first), then Debaser
    key(box._popup.search, Qt.Key.Key_Return)
    assert box.currentData() == 3
    box.showPopup()
    key(box._popup.search, Qt.Key.Key_Escape)
    assert box._popup is None and box.currentData() == 3
    box.close()


def test_the_tests_are_not_heard():
    """Both ways to the speakers, the player's and the audio thread's, are silent whatever the volume (see `conftest.py`)."""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QApplication

    from hz441.gui import audio_engine
    from hz441.gui.player import Player
    from hz441.gui.state import AppState

    app = QApplication.instance() or QApplication([])
    assert audio_engine.SILENT and app
    set_to = []
    worker = audio_engine._Worker(None)
    worker.sink = SimpleNamespace(setVolume=set_to.append)
    worker.set_volume(0.7)
    assert set_to == [0.0] and worker.volume == 0.7
    player = Player(AppState(SimpleNamespace(tracks=dict)))
    player.set_volume(0.7)
    assert player.file.audio.isMuted()
    player.shutdown()


def test_picker_let_go_before_its_popup_is_deleted():
    """A closed popup is deleted a moment later; if nobody holds its box any more, that must not delete it twice."""
    code = ("import gc; gc.disable()\n"             # (the collector would mostly come first and hide it)
            "from PySide6.QtWidgets import QApplication\n"
            "from hz441.gui.picker import PickerCombo\n"
            "app = QApplication([])\n"
            "def use():\n"
            "    box = PickerCombo(); box.add('one', 1, ('x',), 'one'); box.show(); box.showPopup(); box.hidePopup(); box.close()\n"
            "for _ in range(5): use(); app.processEvents()\n")
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "MALLOC_PERTURB_": "165"}      # (what is freed is overwritten)
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=50)
    assert done.returncode == 0, done.stderr


def test_walk_strip_song_column_fits_its_names():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QHeaderView, QTableWidget, QTableWidgetItem

    from hz441.gui.walks_panel import _FitColumn

    app = QApplication.instance() or QApplication([])
    table = QTableWidget(0, 5)
    table.setHorizontalHeaderLabels(["At", "Song", "From", "Beats", "Junction"])
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
    header.setStretchLastSection(False)
    fit = _FitColumn(table, 1)
    for name in ["Pixies — Debaser", "Nina Simone — Sinnerman (a long live version from somewhere)"]:
        r = table.rowCount()
        table.insertRow(r)
        for c, text in enumerate(["0:00", name, "1:23", "16", "0.42"]):
            table.setItem(r, c, QTableWidgetItem(text))
    fit.update()
    need = table.sizeHintForColumn(1)

    table.resize(1600, 300)
    table.show()
    app.processEvents()
    assert header.sectionSize(1) == need                      # wide: the names whole, the rest beside them
    assert header.sectionPosition(4) + header.sectionSize(4) < table.viewport().width() - 400

    table.resize(300, 300)
    app.processEvents()
    assert header.sectionSize(1) < need                       # narrow: names elided, every column shown
    assert header.sectionPosition(4) + header.sectionSize(4) <= table.viewport().width()
    table.close()


def test_controls_remembered_between_sessions(project):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()

    def open_window():
        w = MainWindow(project)
        for _ in range(10):
            app.processEvents()
        d = {k: w.docking.docks[k].widget() for k in ("view1", "timelines", "song", "states", "across", "audition")}
        return w, d

    w, d = open_window()
    view, across = d["view1"], d["across"]
    view.state_map.setChecked(True)
    view.links.setValue(5)
    view.color_mode.setCurrentIndex(view.color_mode.findData("time"))
    view.cloud_check.setChecked(False)
    view.cloud_size.setValue(50_000)
    view.cloud_from.setCurrentIndex(view.cloud_from.findData("selected"))
    view.hide_silence.setChecked(False)
    view.similar_check.setChecked(False)
    view.follow.setChecked(True)
    d["timelines"].window.setValue(45)
    d["song"].kernel.setValue(20)
    d["states"].songs.setCurrentIndex(1)
    d["states"].scope.setCurrentIndex(1)
    across.setCurrentIndex(2)
    across.passages.k.setValue(30)
    across.passages.per_track.setValue(4)
    across.passages.by.setCurrentIndex(1)
    across.passages.same_song.setChecked(True)
    across.compare.show_path.setChecked(False)
    across.songs.k.setValue(40)
    d["audition"].mode.setCurrentIndex(d["audition"].mode.findData("sequence"))
    d["audition"].seq.setValue(12)
    d["audition"].match.setChecked(False)
    w.transport.volume.setValue(55)
    w.close()
    del w, d, view, across

    w, d = open_window()
    view, across, audition = d["view1"], d["across"], d["audition"]
    assert view.state_map.isChecked() and view.links.value() == 5
    assert view.color_mode.currentData() == "time" and view._mode() == "time"
    assert not view.cloud_check.isChecked() and view.cloud_size.value() == 50_000
    assert view.cloud_from.currentData() == "selected"
    assert not view.hide_silence.isChecked() and not view.similar_check.isChecked() and view.follow.isChecked()
    assert d["timelines"].window.value() == 45 and d["song"].kernel.value() == 20
    assert d["states"].songs.currentData() == "all" and d["states"].scope.currentData() == "song"
    assert across.currentIndex() == 2 and across.passages.k.value() == 30 and across.passages.per_track.value() == 4
    assert across.passages.same_song.isChecked() and across.songs.k.value() == 40
    assert across.passages.by.currentData() == "chords"
    assert not across.compare.show_path.isChecked() and not across.compare.path.isVisible()
    assert audition.mode.currentData() == "sequence" and audition.mixer.mode == "sequence"
    assert audition.mixer.seq_seconds == 12 and not audition.mixer.match
    assert w.transport.volume.value() == 55 and abs(w.player.volume - 0.55) < 1e-9
    w.close()
    QSettings().clear()


def test_unselected_tab_labels_read_on_a_dark_desktop():
    """KDE gives labels a palette of their own whose Text (a role for text fields) can be dark on a dark
    window; QtAds coloured unselected tab labels with it, so they could not be read. They now take the
    window text colour."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication, QLabel, QMainWindow

    from hz441.gui.layout import Docking

    app = QApplication.instance() or QApplication([])
    before = QPalette(app.palette())
    before_label = QPalette(app.palette("QLabel"))
    try:
        pal = QPalette(before)
        for role, value in ((QPalette.ColorRole.Window, "#202326"), (QPalette.ColorRole.WindowText, "#fcfcfc"),
                            (QPalette.ColorRole.Text, "#fcfcfc")):
            pal.setColor(role, QColor(value))
        app.setPalette(pal)
        label_pal = QPalette(pal)
        label_pal.setColor(QPalette.ColorRole.Text, QColor("#161719"))
        app.setPalette(label_pal, "QLabel")
        w = QMainWindow()
        docking = Docking(w)
        docks = [docking.add(f"p{i}", f"Panel {i}", QLabel(f"content {i}")) for i in range(3)]
        for d in docks[1:]:
            docking.manager.addDockWidgetTabToArea(d, docks[0].dockAreaWidget())
        w.setCentralWidget(docking.manager)
        w.resize(500, 120)
        w.show()
        for _ in range(20):
            app.processEvents()
        docks[0].setAsCurrentTab()
        for _ in range(20):
            app.processEvents()
        img = w.grab().toImage()
        for d in docks[1:]:
            tab = d.tabWidget()
            assert not tab.isActiveTab()
            origin = tab.mapTo(w, tab.rect().topLeft())
            brightest = max(QColor(img.pixel(origin.x() + x, origin.y() + y)).lightness()
                            for x in range(4, tab.width() - 20) for y in range(3, tab.height() - 3))
            assert brightest > 200, (d.windowTitle(), brightest)            # light text on the dark tab
        w.close()
    finally:
        app.setPalette(before_label, "QLabel")
        app.setPalette(before)


def test_everything_and_walks_layouts(project, monkeypatch):
    """Everything and Walks dock Portraits beside the 3D view, in its row (the other layouts pin it). Walks
    (Ctrl+9) is as Everything, with the Timelines and the Walks panel side by side under the 3D view."""
    import sys
    import traceback

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow
    from hz441.gui.layout import LAYOUTS

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))
    w = MainWindow(project)
    w.resize(1600, 1000)
    w.show()
    for _ in range(10):
        app.processEvents()                        # shown at its size before a layout is chosen
    assert list(LAYOUTS).index("Walks") == 8 and w.docking.builtin["Walks"].shortcut().toString() == "Ctrl+9"
    docks = w.docking.docks
    top = lambda d: d.mapTo(w, QPoint(0, 0))
    for name in ("Everything", "Walks"):
        w.docking.builtin[name].trigger()
        for _ in range(20):
            app.processEvents()
        portraits, view = docks["portraits"], docks[w.docking.views[0]]
        assert not portraits.isAutoHide() and portraits.isVisible(), name
        assert abs(top(portraits).y() - top(view).y()) < 5, name                 # the same row
        assert top(portraits).x() >= top(view).x() + view.width() - 5, name      # to its right
        assert portraits.width() > 300 and view.width() > 300, name
    timelines, walks, view = docks["timelines"], docks["walks"], docks[w.docking.views[0]]
    for d in (timelines, walks):
        assert not d.isAutoHide() and not d.isClosed() and d.isCurrentTab() and d.isVisible()
    assert timelines.dockAreaWidget() is not walks.dockAreaWidget()
    assert abs(top(timelines).y() - top(walks).y()) < 5 and top(walks).x() > top(timelines).x() + 300
    assert top(timelines).y() > top(view).y() + view.height() - 5                 # under the 3D view
    assert walks.width() > 300 and timelines.width() > 300
    # The rest as in Everything: docked, none pinned or closed.
    everything = LAYOUTS["Everything"][1]
    for key in everything:
        assert not docks[key].isAutoHide() and not docks[key].isClosed(), key
    # The other layouts pin Portraits.
    assert all(spec["portraits"] == ("pin-right",) for name, (_tip, spec) in LAYOUTS.items()
               if name not in ("Everything", "Walks"))
    w.docking.builtin["Explore"].trigger()
    for _ in range(10):
        app.processEvents()
    assert docks["portraits"].isAutoHide()
    assert not errors, "".join(traceback.format_exception(*errors[0]))
    w.close()
    QSettings().clear()


def test_job_bar_in_the_middle(project, monkeypatch):
    """The running job's stage, progress, time left and Cancel sit together in the middle of the status
    bar (not spread along it), and move aside for a long status message."""
    import sys
    import time
    import traceback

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
    w.resize(1600, 900)
    w.show()
    jb = w.job_bar
    app.processEvents()
    deadline = time.monotonic() + 20
    while w.jobs.busy and time.monotonic() < deadline:          # the look at the music folders, as the window opens
        app.processEvents()
        time.sleep(0.01)
    w.jobs.busyChanged.emit(True)
    w.jobs.progress.emit("Analysing songs", 10, 300)
    for _ in range(5):
        app.processEvents()
    x = lambda wid: wid.mapTo(w, wid.rect().topLeft()).x()
    parts = [jb.stage, jb.bar, jb.eta, jb.cancel]
    gaps = [x(b) - (x(a) + a.width()) for a, b in zip(parts, parts[1:])]
    assert all(g < 20 for g in gaps), gaps
    assert x(jb.cancel) + jb.cancel.width() - x(jb.stage) < 500                 # packed, not spread
    status = w.statusBar()
    middle = lambda: (x(jb.stage) + x(jb.cancel) + jb.cancel.width()) / 2 - status.mapTo(w, status.rect().topLeft()).x()
    assert abs(middle() - status.width() / 2) < 20, (middle(), status.width())
    assert x(jb.stage) > x(w.summary) + w.summary.width()
    w.statusBar().showMessage("Preparing 'x': fitting its 'all' space first")        # short: still in the middle
    for _ in range(5):
        app.processEvents()
    assert abs(middle() - status.width() / 2) < 20
    message = "A long message " * 8
    w.statusBar().showMessage(message)                                               # long: the widgets after it
    for _ in range(5):
        app.processEvents()
    assert x(jb.stage) > status.fontMetrics().horizontalAdvance(message)
    w.statusBar().clearMessage()
    w.jobs.busyChanged.emit(False)
    assert not errors, "".join(traceback.format_exception(*errors[0]))
    w.close()
    QSettings().clear()


def test_meters_in_a_context_space(project, monkeypatch):
    """The meters' component meters move in a context space too: it has no model to place the frames
    in it, so they read the playing beat's stored coordinates. Levels and the state lamp as in any space.
    Each meter is a panel: *Inside a song* docks them as a grid of two columns beside the 3D view, other
    layouts close them, and the song's frames are followed only while one is shown."""
    import sys
    import time
    import traceback

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, QSettings
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    project.fit_context_space("meters ctx", "all", n_components=4, n_states=8)
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))
    w = MainWindow(project)
    try:
        w.resize(1600, 1000)
        w.show()
        from hz441.gui.meters_panel import METER_KEYS, SECTIONS

        w.docking.builtin["Inside a song"].trigger()
        for _ in range(10):
            app.processEvents()
        meters = w.meters
        docks = [w.docking.docks[METER_KEYS[name]] for name in SECTIONS]
        assert all(not d.isClosed() and not d.isAutoHide() for d in docks)
        assert meters.shown() == list(SECTIONS) and w.state.frames._following >= {"meters"}
        view = w.docking.docks["view1"].dockAreaWidget()
        corner = [d.dockAreaWidget().mapTo(w, d.dockAreaWidget().rect().topLeft()) for d in docks]
        assert all(c.x() > view.mapTo(w, view.rect().topLeft()).x() for c in corner)
        assert corner[0].x() < corner[1].x() and corner[0].x() == corner[2].x() == corner[6].x()
        assert corner[1].x() == corner[3].x() == corner[7].x() and corner[0].y() == corner[1].y()
        assert corner[0].y() < corner[2].y() < corner[4].y() < corner[6].y()
        w.state.load_embedding("meters ctx")
        emb = w.state.embedding
        assert w.state.get_model("meters ctx") is None
        tid = int(emb.track_ids[0])
        w.state.request_seek(tid, 5.0)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and meters._meters is None:
            app.processEvents()
            time.sleep(0.02)
        if w.player.playing:
            w.player.toggle()                      # paused: the position holds still
        t = w.state.position
        meters._targets(t)
        n = len(meters.space.labels)
        want = meters._scale.standardise(emb.coords[emb.segment_at(tid, t)])[:n]
        assert n and np.allclose(meters.space.raw, want) and np.abs(meters.space.raw).sum() > 0
        assert np.isfinite(meters.levels.raw).any() and meters.space.lamp is not None
        # Every meter gets its values; the groove's from the song's rhythm wheel in this space.
        targets = meters._targets(t)
        assert list(targets) == list(SECTIONS)
        assert targets["Bass"].shape == (12,) and targets["Modulation"].shape == (30,)
        assert targets["Timbre"].shape == (2 * w.state.project.cfg.n_mels,)
        assert targets["Groove"].shape == (8 * meters._wheel.group,) and meters.groove.hand is not None
        assert np.abs(targets["Timbre"]).max() <= 1 and 0 <= targets["Modulation"].min()
        # The chromatic circle is a mode of Harmony and Bass (remembered).
        for box, meter in ((meters.harmony_mode, meters.harmony), (meters.bass_mode, meters.bass)):
            box.setCurrentIndex(box.findData("chromatic"))
            assert meter.mode == "chromatic"
            meter.grab()                                    # paints
        assert QSettings().value("meters/bass") == "chromatic"
        for name in SECTIONS:
            meters.meters[name].grab()
        # Closing every meter panel stops following the song; the menu's grid brings them all back.
        w.docking.builtin["Across songs"].trigger()
        for _ in range(10):
            app.processEvents()
        assert all(d.isClosed() for d in docks) and not meters.shown()
        assert "meters" not in w.state.frames._following
        w.docking.show_grid(list(METER_KEYS.values()))
        for _ in range(10):
            app.processEvents()
        assert meters.shown() == list(SECTIONS) and "meters" in w.state.frames._following
        # Quitting with the meters moving: closing deletes the panels before the object that reads for them.
        meters._last_pos = None
        meters._wake()
        assert meters.timer.isActive()
        w.close()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not any(isValid(panel) for panel in meters.panels.values())
        assert not meters.timer.isActive() and "meters" not in w.state.frames._following
        meters._wake()
        meters._tick()
        assert not errors, "".join(traceback.format_exception(*errors[0]))
    finally:
        w.close()
        project.delete_space("meters ctx")
        QSettings().clear()


def test_songs_analysed_with_another_librosa(project, monkeypatch):
    """The status bar says when songs were analysed with another librosa, and offers to do it again."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox

    from hz441 import project as project_module
    from hz441.gui import app as app_module

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = app_module.MainWindow(project)
    try:
        w.show()
        assert not w.versions_button.isVisible()
        newer = {**project_module.installed(), "librosa": "99.0"}
        for module in (project_module, app_module):
            monkeypatch.setattr(module, "installed", lambda: newer)
        w._refresh_summary()
        n = len(project.analysed_ids())
        assert w.versions_button.isVisible() and w.versions_button.text().startswith(f"{n} analysed")
        texts, titles = [], []
        monkeypatch.setattr(w.jobs, "submit", lambda title, *_: titles.append(title))

        def answer(role):
            def run(box):
                texts.append(box.text())
                next(b for b in box.buttons() if box.buttonRole(b) == role).click()
            return run

        monkeypatch.setattr(app_module, "_ask", answer(QMessageBox.ButtonRole.RejectRole))
        w.versions_button.click()
        assert "librosa 99.0" in texts[0] and f"{n} songs: librosa" in texts[0] and titles == []
        monkeypatch.setattr(app_module, "_ask", answer(QMessageBox.ButtonRole.AcceptRole))
        w.versions_button.click()
        assert titles == ["Analysing songs again"]
    finally:
        w.close()
        QSettings().clear()


def test_no_chart_item_hides_a_method_of_qt():
    """pyqtgraph calls the methods of its items by their names, `shape()` among them at each click: an attribute of ours with such a
    name would be called in its place."""
    import ast
    import importlib
    import inspect
    import pkgutil
    import textwrap

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PySide6.QtWidgets import QGraphicsItem

    import hz441.gui

    modules = [importlib.import_module(f"hz441.gui.{m.name}") for m in pkgutil.iter_modules(hz441.gui.__path__)]
    items = {cls for module in modules for _, cls in inspect.getmembers(module, inspect.isclass)
             if cls.__module__.startswith("hz441") and issubclass(cls, (QGraphicsItem, pg.GraphicsItem))}
    assert len(items) >= 5
    hidden = []
    for cls in items:
        theirs = [base for base in cls.__mro__ if not base.__module__.startswith("hz441")]
        set_here = {node.attr for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(cls))))
                    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                    and isinstance(node.value, ast.Name) and node.value.id == "self"}
        hidden += [f"{cls.__name__}.{name}" for name in set_here if any(callable(vars(base).get(name)) for base in theirs)]
    assert not hidden
