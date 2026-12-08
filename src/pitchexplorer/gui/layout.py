"""Panel docking with Qt Advanced Docking System (QtAds): arrange panels freely, keep layouts.

The 3D view is the fixed centre. Every other panel can be dragged anywhere (drop targets appear
while dragging), stacked as tabs, floated in its own window, closed, or pinned to a window edge
("auto-hide": it then shows as a tab on that edge and slides out when clicked).

Built-in layouts show only what one task needs; the rest waits on the edges. Your own arrangements
can be saved under a name. The arrangement in use when quitting is restored on the next start.
The player is not a panel: it is a fixed bar under the docking area (see app.py).
"""

from __future__ import annotations

import PySide6QtAds as ads
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QInputDialog, QMenu, QMessageBox, QSplitter, QWidget

A = ads.DockWidgetArea
F = ads.CDockWidget.DockWidgetFeature
EDGE = {"left": ads.SideBarLeft, "right": ads.SideBarRight, "bottom": ads.SideBarBottom}

# name -> (description, {panel: placement}); placement: ("left"|"right"|"bottom", share) docked with
# that share of the window, or ("pin-left"|"pin-right"|"pin-bottom",) pinned to that edge.
# Panels listed under the same docked side are stacked as tabs (the first one in front).
LAYOUTS: dict[str, tuple[str, dict[str, tuple]]] = {
    "Explore": ("The 3D view with the library; everything else on the edges", {
        "library": ("left", 0.18), "across": ("pin-right",), "components": ("pin-right",),
        "song": ("pin-bottom",), "states": ("pin-bottom",)}),
    "3D only": ("Just the 3D view; all panels on the edges", {
        "library": ("pin-left",), "across": ("pin-right",), "components": ("pin-right",),
        "song": ("pin-bottom",), "states": ("pin-bottom",)}),
    "Inside a song": ("The playing song's structure under the 3D view", {
        "library": ("left", 0.16), "song": ("bottom", 0.5), "states": ("pin-bottom",),
        "across": ("pin-right",), "components": ("pin-right",)}),
    "Across songs": ("Similar passages, song comparison and similar songs beside the 3D view", {
        "library": ("left", 0.16), "across": ("right", 0.4), "components": ("pin-right",),
        "song": ("pin-bottom",), "states": ("pin-bottom",)}),
    "Sound states": ("State usage and transitions under the 3D view (turn on its State map)", {
        "library": ("left", 0.16), "states": ("bottom", 0.45), "song": ("pin-bottom",),
        "components": ("pin-right",), "across": ("pin-right",)}),
    "Everything": ("All panels docked at once", {
        "library": ("left", 0.17), "across": ("right", 0.3), "components": ("right", 0.3),
        "song": ("bottom", 0.4), "states": ("bottom", 0.4)}),
}
DEFAULT = "Explore"
STATE_VERSION = 1


def configure() -> None:
    """Global QtAds settings; must run before the dock manager is created."""
    flags = ads.CDockManager.eConfigFlag
    ads.CDockManager.setConfigFlags(ads.CDockManager.eConfigFlag.DefaultOpaqueConfig)
    for flag in (flags.FocusHighlighting, flags.DockAreaHasCloseButton, flags.AllTabsHaveCloseButton,
                 flags.DockAreaDynamicTabsMenuButtonVisibility, flags.MiddleMouseButtonClosesTab):
        ads.CDockManager.setConfigFlag(flag, True)
    ads.CDockManager.setAutoHideConfigFlags(ads.CDockManager.eAutoHideFlag.DefaultAutoHideConfig)


class Docking:
    def __init__(self, parent: QWidget, center: QWidget, center_title: str):
        configure()
        self.manager = ads.CDockManager(parent)
        self.manager.setStyleSheet(self.manager.styleSheet() + _STYLE)
        c = ads.CDockWidget(self.manager, center_title)
        c.setObjectName("center")
        c.setWidget(center)
        c.setFeatures(F.NoDockWidgetFeatures)
        c.setFeature(F.NoTab, True)
        self.manager.setCentralWidget(c)
        self.docks: dict[str, ads.CDockWidget] = {}
        self.order: list[str] = []
        self.current = DEFAULT
        # Built-in layouts as window actions, so their shortcuts (Ctrl+1…) work anywhere.
        self.builtin: dict[str, QAction] = {}
        for i, (name, (tip, _)) in enumerate(LAYOUTS.items(), start=1):
            act = QAction(name, parent)
            act.setToolTip(tip)
            act.setCheckable(True)
            act.setShortcut(QKeySequence(f"Ctrl+{i}"))
            act.triggered.connect(lambda _=False, name=name: self.apply(name))
            self.builtin[name] = act

    def add(self, key: str, title: str, widget: QWidget) -> ads.CDockWidget:
        d = ads.CDockWidget(self.manager, title)
        d.setObjectName(key)
        d.setWidget(widget)
        self.docks[key] = d
        self.order.append(key)
        self.manager.addDockWidget(A.LeftDockWidgetArea, d)   # placed properly by apply()
        return d

    # --- built-in layouts -------------------------------------------------------------

    def apply(self, name: str) -> None:
        """Arrange the panels as the built-in layout `name`."""
        _, spec = LAYOUTS[name]
        self.current = name
        for d in self.docks.values():
            if d.isAutoHide():
                d.setAutoHide(False)
        areas: dict[str, ads.CDockAreaWidget] = {}
        shares: dict[str, float] = {}
        for side in ("left", "right", "bottom"):     # left/right first: bottom then spans the width
            for key in self.order:
                where = spec.get(key)
                if where is None or where[0] != side:
                    continue
                d = self.docks[key]
                d.toggleView(True)
                if side in areas:
                    self.manager.addDockWidgetTabToArea(d, areas[side])
                else:
                    target = {"left": A.LeftDockWidgetArea, "right": A.RightDockWidgetArea,
                              "bottom": A.BottomDockWidgetArea}[side]
                    areas[side] = self.manager.addDockWidget(target, d)
                    shares[side] = where[1]
        for key in self.order:
            where = spec.get(key)
            if where is not None and where[0].startswith("pin-"):
                d = self.docks[key]
                d.toggleView(True)
                d.setAutoHide(True, EDGE[where[0][4:]])
        for side, area in areas.items():     # the first panel listed in front
            first = next(k for k in self.order if spec.get(k, ("",))[0] == side)
            self.docks[first].setAsCurrentTab()
        QTimer.singleShot(0, lambda: self._size(areas, shares))

    def _size(self, areas: dict, shares: dict) -> None:
        """Give each docked side its share of the window (QtAds builds the splitters itself)."""
        for side, area in areas.items():
            splitter = area.parentWidget()
            while splitter is not None and not isinstance(splitter, QSplitter):
                splitter = splitter.parentWidget()
            if splitter is None or splitter.count() < 2:
                continue
            sizes = splitter.sizes()
            total = sum(sizes)
            i = next((j for j in range(splitter.count()) if splitter.widget(j) is area or
                      splitter.widget(j).isAncestorOf(area)), None)
            if i is None or total <= 0:
                continue
            want = int(total * shares[side])
            rest = total - sizes[i]
            sizes = [want if j == i else max(1, int(s * (total - want) / max(rest, 1)))
                     for j, s in enumerate(sizes)]
            splitter.setSizes(sizes)

    # --- saved layouts ----------------------------------------------------------------

    def saved_names(self) -> list[str]:
        return sorted(self.manager.perspectiveNames())

    def save_as(self, parent: QWidget) -> None:
        name, ok = QInputDialog.getText(parent, "Save layout", "Name of this arrangement:")
        name = name.strip()
        if not ok or not name:
            return
        if name in LAYOUTS:
            QMessageBox.information(parent, "Save layout", f"'{name}' is a built-in layout; choose another name.")
            return
        self.manager.addPerspective(name)
        self._store_perspectives()

    def open_saved(self, name: str) -> None:
        self.manager.openPerspective(name)
        self.current = name

    def delete_saved(self, name: str) -> None:
        self.manager.removePerspective(name)
        self._store_perspectives()

    def _store_perspectives(self) -> None:
        s = QSettings()
        s.beginGroup("layouts")
        s.remove("")
        self.manager.savePerspectives(s)
        s.endGroup()

    def fill_menu(self, menu: QMenu, parent: QWidget) -> None:
        """Layouts menu: built-in layouts, saved ones, save/delete."""
        menu.clear()
        for name, act in self.builtin.items():
            act.setChecked(name == self.current)
            menu.addAction(act)
        saved = self.saved_names()
        if saved:
            menu.addSeparator()
            for name in saved:
                act = menu.addAction(name, lambda name=name: self.open_saved(name))
                act.setCheckable(True)
                act.setChecked(name == self.current)
        menu.addSeparator()
        menu.addAction("Save current layout as…", lambda: self.save_as(parent))
        if saved:
            delete = menu.addMenu("Delete saved layout")
            for name in saved:
                delete.addAction(name, lambda name=name: self.delete_saved(name))
        menu.setToolTipsVisible(True)

    # --- session ----------------------------------------------------------------------

    def restore(self) -> None:
        """Last session's arrangement, else the default layout."""
        s = QSettings()
        s.beginGroup("layouts")
        self.manager.loadPerspectives(s)
        s.endGroup()
        state = s.value("docks")
        self.current = s.value("docks_layout", DEFAULT)
        if not state or not self.manager.restoreState(state, STATE_VERSION):
            self.apply(DEFAULT)

    def save(self) -> None:
        s = QSettings()
        s.setValue("docks", self.manager.saveState(STATE_VERSION))
        s.setValue("docks_layout", self.current)

    def toggle_actions(self, keys: list[str] | None = None) -> list:
        return [self.docks[k].toggleViewAction() for k in (keys or self.order)]


# Thinner splitters and a clearer focused tab than the QtAds default.
_STYLE = """
ads--CDockSplitter::handle { background: palette(mid); }
ads--CDockSplitter::handle:horizontal { width: 3px; }
ads--CDockSplitter::handle:vertical { height: 3px; }
"""
