"""What the components of the current space are made of.

Top: for each component, the share of its loadings per measure (stacked bars), with the
fraction of variance it explains. Bottom: correlation of each component with the scalar measures
(red positive, blue negative). Hover for details; click a component to show it on an axis.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF
from PySide6.QtGui import QAction, QColor, QCursor
from PySide6.QtWidgets import QLabel, QMenu, QToolTip, QVBoxLayout, QWidget

from ..embedding.axes import AxisSource
from ..embedding.measures import MEASURES, SCALARS
from .colorbar import ColorBar
from .plot_style import frame
from .state import AppState

# One colour per measure, stable across spaces.
MEASURE_COLORS = {
    "spectrum": "#4e9cf5", "harmony": "#f5a623", "timbre": "#5fd068",
    "loudness": "#f25f5c", "brightness": "#f7d046", "noisiness": "#b78af7", "onset": "#3dd6d0",
    "loudness_var": "#ff9f9d", "brightness_var": "#fbe79a", "noisiness_var": "#d9c6fb", "onset_var": "#9debe7",
    "modulation": "#e86fb0", "mod_depth": "#f29ccb", "mod_rate": "#c45a94",
}


def _measure_label(m: str) -> str:
    return MEASURES[m].label if m in MEASURES else "States around each beat" if m == "context" else m


class ComponentsPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.title = QLabel()
        self.title.setStyleSheet("color: gray;")

        self.bars = pg.PlotWidget(background="#121216")
        self.bars.setMouseEnabled(False, False)
        self.bars.setMenuEnabled(False)
        self.bars.hideButtons()
        self.bars.getAxis("left").setLabel("share")
        self.legend = QLabel()
        self.legend.setWordWrap(True)

        self.corr = pg.PlotWidget(background="#121216")
        self.corr.setMouseEnabled(False, False)
        self.corr.setMenuEnabled(False)
        self.corr.hideButtons()
        self.corr.getAxis("bottom").setLabel("component")
        for plot in (self.bars, self.corr):  # same left margin, so the columns line up
            plot.getAxis("left").setWidth(125)
            frame(plot)
        self.image = pg.ImageItem()
        diverging = pg.ColorMap([0.0, 0.5, 1.0], [QColor("#3a7bd5"), QColor("#1b1b22"), QColor("#e05a47")])
        self.image.setColorMap(diverging)
        self.corr_bar = ColorBar()
        self.corr_bar.set_scale(diverging, -1, 1, "correlation of the component with the measure",
                                lambda v: f"{v:+.1f}" if v else "0")
        self.image.setLevels((-1, 1))
        self.corr.addItem(self.image)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.title)
        layout.addWidget(self.legend)
        layout.addWidget(self.bars, 3)
        corr_title = QLabel("Correlation with the single measures (red +, blue −)")
        corr_title.setStyleSheet("color: gray;")
        layout.addWidget(corr_title)
        layout.addWidget(self.corr, 3)
        layout.addWidget(self.corr_bar)
        self.corr.setMinimumHeight(170)
        hint = QLabel("Hover for details · click a component to show it on an axis")
        hint.setStyleSheet("color: gray;")
        layout.addWidget(hint)

        for plot in (self.bars, self.corr):
            plot.scene().sigMouseMoved.connect(lambda pos, plot=plot: self._hover(plot, pos))
            plot.scene().sigMouseClicked.connect(lambda ev, plot=plot: self._click(plot, ev))
        state.embeddingChanged.connect(self._show)

    def _show(self, emb) -> None:
        self.bars.clear()
        k = emb.coords.shape[1]
        x = np.arange(1, k + 1)
        bottom = np.zeros(k)
        for i, m in enumerate(emb.measures):
            share = emb.composition[:, i]
            item = pg.BarGraphItem(x=x, height=share, y0=bottom, width=0.8, brush=MEASURE_COLORS.get(m, "#888"),
                                   pen=pg.mkPen("#121216"))
            self.bars.addItem(item)
            bottom += share
        self.legend.setText("  ".join(
            f'<span style="color:{MEASURE_COLORS.get(m, "#888")}">■</span>&nbsp;{_measure_label(m)}'
            for m in emb.measures))
        self.bars.setYRange(0, 1.05)
        ticks = [[(i + 1, str(i + 1)) for i in range(k)]]
        self.bars.getAxis("bottom").setTicks(ticks)

        self.image.setImage(emb.scalar_corr.astype(np.float32), levels=(-1, 1))
        self.image.setRect(0.5, -0.5, k, len(SCALARS))
        self.corr.getAxis("left").setTicks([[(j, MEASURES[s].label) for j, s in enumerate(SCALARS)]])
        self.corr.getAxis("bottom").setTicks(ticks)
        self.corr.setYRange(-0.5, len(SCALARS) - 0.5, padding=0)
        for plot in (self.bars, self.corr):
            plot.setXRange(0.5, k + 0.5, padding=0.01)
        evr = emb.explained_variance_ratio
        self.title.setText(f"Space '{emb.name}': {k} components explain {evr.sum():.0%} of the variation; "
                           f"PC1 {evr[0]:.0%}")

    def _component_at(self, plot: pg.PlotWidget, scene_pos: QPointF) -> int | None:
        emb = self.state.embedding
        if emb is None or not plot.sceneBoundingRect().contains(scene_pos):
            return None
        x = plot.getPlotItem().vb.mapSceneToView(scene_pos).x()
        k = int(round(x)) - 1
        return k if 0 <= k < emb.coords.shape[1] else None

    def _details(self, k: int) -> str:
        emb = self.state.embedding
        lines = [f"PC{k + 1}: {emb.explained_variance_ratio[k]:.1%} of the variation · {emb.component_label(k)}",
                 "Made of:"]
        for i in np.argsort(-emb.composition[k])[:4]:
            if emb.composition[k, i] >= 0.02:
                lines.append(f"  {_measure_label(emb.measures[i])}: {emb.composition[k, i]:.0%}")
        corr = emb.scalar_corr[k]
        strong = [j for j in np.argsort(-np.abs(corr)) if abs(corr[j]) >= 0.3][:3]
        if strong:
            lines.append("Rises with:" if corr[strong[0]] > 0 else "Correlates with:")
            lines += [f"  {MEASURES[SCALARS[j]].label}: {corr[j]:+.2f}" for j in strong]
        return "\n".join(lines)

    def _hover(self, plot, pos) -> None:
        k = self._component_at(plot, pos)
        if k is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(QCursor.pos(), self._details(k), plot)

    def _click(self, plot, event) -> None:
        k = self._component_at(plot, event.scenePos())
        if k is None:
            return
        name = self.state.embedding.name
        menu = QMenu(self)
        for axis, label in enumerate("XYZ"):
            action = QAction(f"Show PC{k + 1} of '{name}' on {label}", menu)
            action.triggered.connect(lambda _=False, axis=axis: self.state.axisRequested.emit(
                axis, AxisSource.pc(name, k).key()))
            menu.addAction(action)
        menu.exec(QCursor.pos())
