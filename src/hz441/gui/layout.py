"""Panel docking with Qt Advanced Docking System (QtAds): arrange panels freely, keep layouts.

Every panel, the 3D views included, can be dragged anywhere (drop targets appear while dragging),
stacked as tabs, floated in its own window, closed, or pinned to a window edge ("auto-hide": it
then shows as a tab on that edge and slides out when clicked). Further 3D views are created on
demand (`add_view`) and deleted when closed; the first one is only hidden.

Built-in layouts show only what one task needs; the rest waits on the edges. Your own arrangements
can be saved under a name. The arrangement in use when quitting is restored on the next start.
The player is not a panel: it is a fixed bar under the docking area (see app.py).
"""

from __future__ import annotations

import PySide6QtAds as ads
import shiboken6
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QInputDialog, QMenu, QMessageBox, QSplitter, QWidget

from .meters_panel import METER_KEYS

A = ads.DockWidgetArea
F = ads.CDockWidget.DockWidgetFeature
EDGE = {"left": ads.SideBarLeft, "right": ads.SideBarRight, "bottom": ads.SideBarBottom}
# How much of the window a pinned panel takes when it slides out: of the width (left, right edges)
# or of the height (bottom edge). QtAds would otherwise keep the size of the dock area the panel
# was in when pinned, which after re-arranging can be a sliver.
PIN_SHARE = {ads.SideBarLeft: 0.22, ads.SideBarRight: 0.36, ads.SideBarBottom: 0.42}



def METERS_GRID(share: float) -> dict[str, tuple]:  # noqa: N802 - read as a placement in LAYOUTS
    """Every meter docked in a grid of `GRID_COLUMNS` columns at the window's right, with that share of
    its width."""
    return {key: ("grid", share) for key in METER_KEYS.values()}


def METERS_TABS(share: float) -> dict[str, tuple]:  # noqa: N802
    """Every meter as a tab of the right side's panels."""
    return {key: ("right", share) for key in METER_KEYS.values()}


GRID_COLUMNS = 2
# name -> (description, {panel: placement}); placement: ("left"|"right"|"bottom", share) docked with
# that share of the window, ("bottom-right", share) docked to the right of the bottom panels with
# that share of their width, ("views-right", share) docked to the right of the 3D views, in their row,
# with that share of it, ("grid", share) docked in a grid of GRID_COLUMNS columns at the window's right, in
# the order listed, with that share of its width, or ("pin-left"|"pin-right"|"pin-bottom",) pinned to
# that edge.
# Panels listed under the same docked side are stacked as tabs (the first one listed in front). The 3D
# views always take the middle, side by side; panels a layout does not list are closed.
LAYOUTS: dict[str, tuple[str, dict[str, tuple]]] = {
    "Explore": ("The 3D view with the song list; everything else on the edges", {
        "library": ("left", 0.18), "across": ("pin-right",), "components": ("pin-right",),
        "song": ("pin-bottom",), "timelines": ("pin-bottom",), "states": ("pin-bottom",),
        "audition": ("pin-bottom",), "shadow": ("pin-bottom",), "walks": ("pin-bottom",), "stats": ("pin-bottom",), "map": ("pin-right",), "portraits": ("pin-right",), "side": ("pin-right",), "mixer": ("pin-right",)}),
    "3D only": ("Just the 3D view; all panels on the edges", {
        "library": ("pin-left",), "across": ("pin-right",), "components": ("pin-right",),
        "song": ("pin-bottom",), "timelines": ("pin-bottom",), "states": ("pin-bottom",),
        "audition": ("pin-bottom",), "shadow": ("pin-bottom",), "walks": ("pin-bottom",), "stats": ("pin-bottom",), "map": ("pin-right",), "portraits": ("pin-right",), "side": ("pin-right",), "mixer": ("pin-right",)}),
    "Inside a song": ("The playing song's timelines and structure under the 3D view, its meters beside it", {
        "library": ("left", 0.16), "timelines": ("bottom", 0.5), "song": ("bottom", 0.5),
        **METERS_GRID(0.36), "states": ("pin-bottom",), "across": ("pin-right",),
        "components": ("pin-right",), "audition": ("pin-bottom",), "shadow": ("pin-bottom",), "walks": ("pin-bottom",), "stats": ("pin-bottom",), "map": ("pin-right",), "portraits": ("pin-right",), "side": ("pin-right",), "mixer": ("pin-right",)}),
    "Across songs": ("Similar passages, song comparison and similar songs beside the 3D view", {
        "library": ("left", 0.16), "across": ("right", 0.4), "components": ("pin-right",),
        "song": ("pin-bottom",), "timelines": ("pin-bottom",), "states": ("pin-bottom",),
        "audition": ("pin-bottom",), "shadow": ("pin-bottom",), "walks": ("pin-bottom",), "stats": ("pin-bottom",), "map": ("pin-right",), "portraits": ("pin-right",), "side": ("pin-right",), "mixer": ("pin-right",)}),
    "Sound states": ("State usage and transitions under the 3D view (turn on its State map)", {
        "library": ("left", 0.16), "states": ("bottom", 0.45), "song": ("pin-bottom",),
        "timelines": ("pin-bottom",), "components": ("pin-right",), "across": ("pin-right",),
        "audition": ("pin-bottom",), "shadow": ("pin-bottom",), "walks": ("pin-bottom",), "stats": ("pin-bottom",), "map": ("pin-right",), "portraits": ("pin-right",), "side": ("pin-right",), "mixer": ("pin-right",)}),
    "Everything": ("All panels docked at once", {
        "library": ("left", 0.17), "across": ("right", 0.3), "components": ("right", 0.3), **METERS_TABS(0.3), "map": ("right", 0.3),
        "timelines": ("bottom", 0.4), "song": ("bottom", 0.4), "states": ("bottom", 0.4),
        "audition": ("bottom", 0.4), "shadow": ("bottom", 0.4), "walks": ("bottom", 0.4), "stats": ("bottom", 0.4),
        "portraits": ("views-right", 0.5), "side": ("views-right", 0.5), "mixer": ("right", 0.3)}),
    "Listen": ("Songs side by side by ear: the Audition decks under the 3D view, passages and meters beside it", {
        "library": ("left", 0.16), "audition": ("bottom", 0.38), "shadow": ("bottom", 0.38), "walks": ("bottom", 0.38),
        "across": ("right", 0.24), **METERS_GRID(0.32), "song": ("pin-bottom",), "timelines": ("pin-bottom",),
        "states": ("pin-bottom",), "stats": ("pin-bottom",), "components": ("pin-right",), "map": ("pin-right",), "portraits": ("pin-right",), "side": ("pin-right",), "mixer": ("pin-right",)}),
    "Songs map": ("Every song as a point beside the 3D view, the song list on the left, the decks below", {
        "library": ("left", 0.16), "map": ("right", 0.5), "audition": ("bottom", 0.3), "shadow": ("pin-bottom",), "walks": ("pin-bottom",),
        "across": ("pin-right",), "components": ("pin-right",),
        "song": ("pin-bottom",), "timelines": ("pin-bottom",), "states": ("pin-bottom",), "stats": ("pin-bottom",),
        "portraits": ("pin-right",), "side": ("pin-right",), "mixer": ("pin-right",)}),
    "Walks": ("As Everything, with the Timelines and the Walks panel side by side under the 3D view", {
        "library": ("left", 0.17), "across": ("right", 0.3), "components": ("right", 0.3), **METERS_TABS(0.3), "map": ("right", 0.3),
        "timelines": ("bottom", 0.45), "song": ("bottom", 0.45), "states": ("bottom", 0.45),
        "audition": ("bottom", 0.45), "shadow": ("bottom", 0.45), "stats": ("bottom", 0.45),
        "walks": ("bottom-right", 0.5), "portraits": ("views-right", 0.5), "side": ("views-right", 0.5), "mixer": ("right", 0.3)}),
}
DEFAULT = "Explore"
STATE_VERSION = 2   # 2: no central widget (the 3D views are panels)
VIEW_PREFIX = "view"
NEW_PANELS = ("timelines", "shadow", "walks", "stats", "portraits", "side", "mixer")   # panels newer than arrangements saved without "docks_panels"


def configure() -> None:
    """Global QtAds settings; must run before the dock manager is created."""
    flags = ads.CDockManager.eConfigFlag
    ads.CDockManager.setConfigFlags(ads.CDockManager.eConfigFlag.DefaultOpaqueConfig)
    for flag in (flags.FocusHighlighting, flags.DockAreaHasCloseButton, flags.AllTabsHaveCloseButton,
                 flags.DockAreaDynamicTabsMenuButtonVisibility, flags.MiddleMouseButtonClosesTab):
        ads.CDockManager.setConfigFlag(flag, True)
    ads.CDockManager.setAutoHideConfigFlags(ads.CDockManager.eAutoHideFlag.DefaultAutoHideConfig)


class Docking:
    def __init__(self, parent: QWidget):
        configure()
        self.manager = ads.CDockManager(parent)
        self.manager.setStyleSheet(self.manager.styleSheet() + _STYLE)
        self.docks: dict[str, ads.CDockWidget] = {}
        self.order: list[str] = []      # fixed panels, in layout order
        self.extras: list[str] = []     # extra copies of panels (Map 2, …), deleted when closed
        self.views: list[str] = []      # 3D views, in creation order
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
        d = self._dock(key, title, widget)
        self.order.append(key)
        self.manager.addDockWidget(A.LeftDockWidgetArea, d)   # placed properly by apply()
        return d

    def add_view(self, key: str, title: str, widget: QWidget, beside: bool = True) -> ads.CDockWidget:
        """A 3D view panel. All but the first are deleted when closed."""
        d = self._dock(key, title, widget)
        if self.views:
            d.setFeature(F.DockWidgetDeleteOnClose, True)
            d.closed.connect(lambda key=key: self._forget(key))
        self.views.append(key)
        first = self.docks[self.views[0]]
        if beside and first is not d and first.dockAreaWidget() is not None and not first.isClosed():
            self.manager.addDockWidget(A.RightDockWidgetArea, d, first.dockAreaWidget())
        else:
            self.manager.addDockWidget(A.CenterDockWidgetArea, d)
        return d

    def add_extra(self, key: str, title: str, widget: QWidget, beside: str) -> ads.CDockWidget:
        """An extra copy of a panel (e.g. a second Map): beside the panel `beside`, deleted when closed,
        recreated at start-up (`saved_extras`)."""
        d = self._dock(key, title, widget)
        d.setFeature(F.DockWidgetDeleteOnClose, True)
        d.closed.connect(lambda key=key: self._forget(key))
        self.extras.append(key)
        first = self.docks.get(beside)
        if first is not None and first.dockAreaWidget() is not None and not first.isClosed() \
                and not first.isAutoHide():
            self.manager.addDockWidget(A.RightDockWidgetArea, d, first.dockAreaWidget())
        else:
            self.manager.addDockWidget(A.RightDockWidgetArea, d)
        return d

    @staticmethod
    def saved_extras() -> list[str]:
        """The extra panels open when the last session ended (to recreate before `restore`)."""
        return str_list(QSettings().value("docks_extras"))

    def _dock(self, key: str, title: str, widget: QWidget) -> ads.CDockWidget:
        d = ads.CDockWidget(self.manager, title)
        d.setObjectName(key)
        # No scroll area around panels: they lay themselves out for any size (no stray scrollbars).
        d.setWidget(widget, ads.CDockWidget.eInsertMode.ForceNoScrollArea)
        self.docks[key] = d
        return d

    def show_beside_views(self, key: str, below: bool = False, fitted: bool = False) -> None:
        """Show a panel; if it is closed, dock it to the right of (or below) the 3D views, and if it is pinned, at its edge of the
        window. `fitted`: as wide then as it asks for."""
        d = self.docks[key]
        placed = d.isAutoHide() or d.isClosed()
        if d.isAutoHide():
            d.setAutoHide(False)
        if d.isClosed() or (not d.isFloating() and d.dockAreaWidget() is None):
            views = [self.docks[k] for k in self.views if not self.docks[k].isClosed()]
            area = A.BottomDockWidgetArea if below else A.RightDockWidgetArea
            if views and views[-1].dockAreaWidget() is not None:
                self.manager.addDockWidget(area, d, views[-1].dockAreaWidget())
            else:
                self.manager.addDockWidget(area, d)
        d.toggleView(True)
        d.setAsCurrentTab()
        if fitted and placed:
            QTimer.singleShot(0, lambda: self._fit(d.dockAreaWidget(), d.widget().sizeHint().width()))

    def _forget(self, key: str) -> None:
        self.docks.pop(key, None)
        if key in self.views:
            self.views.remove(key)
        if key in self.extras:
            self.extras.remove(key)

    # --- built-in layouts -------------------------------------------------------------

    def apply(self, name: str) -> None:
        """Arrange the panels as the built-in layout `name`."""
        _, spec = LAYOUTS[name]
        self.current = name
        # Clear the stage: every fixed panel pinned (out of the dock areas), views docked.
        for key in self.order:
            d = self.docks[key]
            d.toggleView(True)
            if d.isInFloatingContainer():
                # Back into the window first: QtAds cannot pin a panel that sits in a floating
                # window, and the broken state crashes later (segfault in toggleView).
                self.manager.addDockWidget(A.LeftDockWidgetArea, d)
            if not d.isAutoHide():
                d.setAutoHide(True, ads.SideBarLeft)
        views = [self.docks[k] for k in self.views]
        for i, d in enumerate(views):
            d.toggleView(True)
            if d.isAutoHide():
                d.setAutoHide(False)
            if i == 0:
                if d.isFloating() or d.dockAreaWidget() is None:
                    self.manager.addDockWidget(A.CenterDockWidgetArea, d)
            else:
                self.manager.addDockWidget(A.RightDockWidgetArea, d, views[0].dockAreaWidget())
        areas: dict[str, ads.CDockAreaWidget] = {}
        shares: dict[str, float] = {}
        # Beside the views first (it splits their row), then left/right, then bottom (which spans the width),
        # then the grid (full height, at the right).
        for side in ("views-right", "left", "right", "bottom", "grid", "bottom-right"):
            if side == "grid":
                grid = [self.docks[k] for k in spec if spec[k][0] == "grid"]
                if grid:
                    areas[side] = self._dock_grid(grid)
                    shares[side] = spec[next(k for k in spec if spec[k][0] == "grid")][1]
                continue
            for key in self.order:
                where = spec.get(key)
                if where is None or where[0] != side:
                    continue
                d = self.docks[key]
                d.setAutoHide(False)
                if side in areas:
                    self.manager.addDockWidgetTabToArea(d, areas[side])
                elif side == "views-right" and views and views[-1].dockAreaWidget() is not None:
                    areas[side] = self.manager.addDockWidget(A.RightDockWidgetArea, d, views[-1].dockAreaWidget())
                    shares[side] = where[1]
                elif side == "bottom-right" and "bottom" in areas:
                    areas[side] = self.manager.addDockWidget(A.RightDockWidgetArea, d, areas["bottom"])
                    shares[side] = where[1]
                else:
                    target = {"left": A.LeftDockWidgetArea, "right": A.RightDockWidgetArea,
                              "bottom": A.BottomDockWidgetArea, "bottom-right": A.BottomDockWidgetArea,
                              "views-right": A.RightDockWidgetArea}[side]
                    areas[side] = self.manager.addDockWidget(target, d)
                    shares[side] = where[1]
        for key in self.order:
            where = spec.get(key)
            d = self.docks[key]
            if where is None:              # not part of this layout: closed (docked, not pinned)
                d.setAutoHide(False)
                d.toggleView(False)
            elif where[0].startswith("pin-"):
                d.setAutoHide(False)                  # re-pin, possibly on another edge
                d.setAutoHide(True, EDGE[where[0][4:]])
        for side in areas:                   # the first panel listed in front
            if side not in shares:
                continue
            first = next(k for k in spec if spec[k][0] == side)   # as listed in the layout
            self.docks[first].setAsCurrentTab()
        grid = areas.pop("grid", None)
        QTimer.singleShot(0, lambda: (self._size(areas, shares), self._even_views(), self._size_pinned(),
                                      grid and self._size_grid(grid, shares["grid"])))

    # --- grids of panels -------------------------------------------------------------

    def _dock_grid(self, docks: list[ads.CDockWidget], beside=None,
                   columns: int = GRID_COLUMNS) -> list[ads.CDockAreaWidget]:
        """Dock panels in a grid, row by row, at the window's right (or right of the area `beside`);
        the top area of each column."""
        tops: list[ads.CDockAreaWidget] = []
        last: list = [None] * columns
        for i, d in enumerate(docks):
            d.setAutoHide(False)
            d.toggleView(True)
            c = i % columns
            if i == 0:
                area = (self.manager.addDockWidget(A.RightDockWidgetArea, d, beside) if beside is not None
                        else self.manager.addDockWidget(A.RightDockWidgetArea, d))
            elif i < columns:
                area = self.manager.addDockWidget(A.RightDockWidgetArea, d, tops[-1])
            else:
                area = self.manager.addDockWidget(A.BottomDockWidgetArea, d, last[c])
            if i < columns:
                tops.append(area)
            last[c] = area
        return tops

    def _size_grid(self, tops: list[ads.CDockAreaWidget], share: float) -> None:
        """The grid's columns share `share` of their row evenly; each column's panels, its height."""
        columns = []
        for area in filter(shiboken6.isValid, tops):        # (as in `_size`)
            w = area
            while w.parentWidget() is not None and isinstance(w.parentWidget(), QSplitter) \
                    and w.parentWidget().orientation() == Qt.Orientation.Vertical:
                w = w.parentWidget()
            if isinstance(w, QSplitter):         # a column of several panels: rows even
                n = w.count()
                w.setSizes([max(1, sum(w.sizes()) // n)] * n)
            columns.append(w)
        row = columns[0].parentWidget() if columns else None
        if not isinstance(row, QSplitter) or any(c.parentWidget() is not row for c in columns):
            return
        sizes = row.sizes()
        total = sum(sizes)
        idx = [row.indexOf(c) for c in columns]
        rest = total - sum(sizes[i] for i in idx)
        each = int(total * share / len(idx))
        others = total - each * len(idx)
        row.setSizes([each if j in idx else max(1, int(s * others / max(rest, 1)))
                      for j, s in enumerate(sizes)])

    def show_grid(self, keys: list[str], share: float = 0.36) -> None:
        """Dock these panels as a grid to the right of the 3D views (wherever they were)."""
        docks = [self.docks[k] for k in keys]
        for d in docks:                      # out of wherever they are, so the grid starts afresh
            if d.isAutoHide():
                d.setAutoHide(False)
            d.toggleView(False)
        views = [self.docks[k] for k in self.views if not self.docks[k].isClosed()]
        beside = views[-1].dockAreaWidget() if views else None
        tops = self._dock_grid(docks, beside)
        docks[0].setAsCurrentTab()
        QTimer.singleShot(0, lambda: self._size_grid(tops, share))

    def _size(self, areas: dict, shares: dict) -> None:
        """Give each docked side its share of the window (QtAds builds the splitters itself)."""
        for side, area in areas.items():
            if not shiboken6.isValid(area):         # (its panels have been moved meanwhile, and it is gone)
                continue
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

    @staticmethod
    def _fit(area, width: int) -> None:
        """Give an area this width, and its widest neighbour what is left of theirs; no more than half of it."""
        splitter = area.parentWidget() if area is not None else None
        if not isinstance(splitter, QSplitter) or splitter.orientation() != Qt.Orientation.Horizontal or splitter.count() < 2:
            return
        sizes, i = splitter.sizes(), splitter.indexOf(area)
        j = max((k for k in range(len(sizes)) if k != i), key=sizes.__getitem__)
        room = sizes[i] + sizes[j]
        sizes[i] = min(width, room // 2)
        sizes[j] = room - sizes[i]
        splitter.setSizes(sizes)

    def _size_pinned(self, keys: list[str] | None = None) -> None:
        """Pinned panels slide out at their share of the window (PIN_SHARE)."""
        w, h = self.manager.width(), self.manager.height()
        for key in keys or self.order:
            d = self.docks[key]
            container = d.autoHideDockContainer() if d.isAutoHide() else None
            share = PIN_SHARE.get(d.autoHideLocation())
            if container is None or share is None:
                continue
            container.setSize(int(share * (h if d.autoHideLocation() == ads.SideBarBottom else w)))

    def _even_views(self) -> None:
        """Side-by-side 3D views share their space equally."""
        areas = [self.docks[k].dockAreaWidget() for k in self.views if not self.docks[k].isClosed()]
        areas = [a for a in areas if a is not None]
        if len(areas) < 2:
            return
        splitter = areas[0].parentWidget()
        if not isinstance(splitter, QSplitter) or any(a.parentWidget() is not splitter for a in areas):
            return
        sizes = splitter.sizes()
        idx = [splitter.indexOf(a) for a in areas]
        each = sum(sizes[i] for i in idx) // len(idx)
        for i in idx:
            sizes[i] = each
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
            return
        # Panels added in a newer version than the saved arrangement: pinned to the edge they have in the default layout.
        known = s.value("docks_panels") or [k for k in self.order if k not in NEW_PANELS]
        for key in self.order:
            if key not in known:
                # Unknown to the saved state, so closed with no place: dock it first (showing it
                # could float it, and pinning a floating panel deletes it), then pin it.
                d = self.docks[key]
                self.manager.addDockWidget(A.BottomDockWidgetArea, d)
                d.setAutoHide(True, EDGE.get(LAYOUTS[DEFAULT][1][key][0].removeprefix("pin-"), ads.SideBarBottom))
                QTimer.singleShot(0, lambda key=key: self._size_pinned([key]))

    def save(self) -> None:
        s = QSettings()
        s.setValue("docks_views", self.views)
        s.setValue("docks_extras", self.extras)
        s.setValue("docks_panels", self.order)
        s.setValue("docks", self.manager.saveState(STATE_VERSION))
        s.setValue("docks_layout", self.current)

    def toggle_actions(self, keys: list[str] | None = None) -> list:
        return [self.docks[k].toggleViewAction() for k in (keys or self.order)]

    @staticmethod
    def saved_views() -> list[str]:
        """The 3D views open when the last session ended (to recreate before `restore`)."""
        return [v for v in str_list(QSettings().value("docks_views")) if v.startswith(VIEW_PREFIX)]


def str_list(value) -> list[str]:
    """A list of strings read from QSettings, which returns a one-item list as a plain string."""
    if not value:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


# Thinner splitters and a clearer focused tab than the QtAds default.
# QtAds colours an unselected tab's label with the palette's *Text*, meant for text fields. On KDE, labels
# get a palette of their own (from the desktop's colour scheme) whose *Text* can be dark on a dark window,
# leaving the label unreadable: the window text colour, as for the selected tab, reads in any scheme.
_STYLE = """
ads--CDockWidgetTab QLabel { color: palette(window-text); }
ads--CDockWidgetTab[focused="true"] QLabel { color: palette(highlighted-text); }
ads--CDockSplitter::handle { background: palette(mid); }
ads--CDockSplitter::handle:horizontal { width: 3px; }
ads--CDockSplitter::handle:vertical { height: 3px; }
"""
