"""A closed frame around pyqtgraph plots: the top and right axes (and hidden bottom ones) as plain lines;
and an axis that writes a statistic's values in its unit."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg

TICK = -5   # pyqtgraph's default tick length
SLACK = 1 + 1e-6    # the limits of a square beside what just fits: a rounding error over them, and pyqtgraph cuts the data


class ValueAxis(pg.AxisItem):
    """An axis whose tick labels are a statistic's values in its unit (`fmt`), or plain numbers.

    The ticks are no finer than `fmt` can tell: with whole per cents none at 10.5 %, which would read 10 % too."""

    def __init__(self, orientation: str):
        super().__init__(orientation)
        self.fmt = None
        self.enableAutoSIPrefix(False)

    def tickValues(self, minVal, maxVal, size):  # noqa: N802, N803 - pyqtgraph API
        levels = super().tickValues(minVal, maxVal, size)
        if self.fmt is None or not levels:
            return levels
        told = [level for level in levels if self._tells(minVal, level[0])]
        if told:
            return told
        decade = 10.0 ** math.floor(math.log10(levels[0][0]))
        for step in (decade * k for k in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)):
            if step > levels[0][0] and self._tells(minVal, step):
                return [(step, np.arange(math.ceil(minVal / step - 1e-9), math.floor(maxVal / step + 1e-9) + 1) * step)]
        return []

    def _tells(self, start: float, step: float) -> bool:
        """Whether ticks `step` apart get a label each (–, no value, as for a tempo below 0, is not one)."""
        labels = [self.fmt((math.floor(start / step) + k) * step) for k in range(8)]
        labels = [label for label in labels if label != "–"]
        return len(set(labels)) == len(labels)

    def tickStrings(self, values, scale, spacing):  # noqa: N802 - pyqtgraph API
        if self.fmt is None:
            return super().tickStrings(values, scale, spacing)
        return [self.fmt(v) for v in values]


def bare(axis: pg.AxisItem) -> None:
    """An axis drawn as a line only: no ticks, no numbers, no label."""
    axis.setStyle(showValues=False, tickLength=0)
    axis.setLabel(None)
    axis.showLabel(False)


def frame(plot: pg.PlotItem | pg.PlotWidget, bottom: bool = True) -> None:
    """Close the plot's frame. `bottom=False`: the bottom axis is a bare line too (stacked plots
    that share the time axis of the last one)."""
    p = plot.getPlotItem() if isinstance(plot, pg.PlotWidget) else plot
    for side in ("top", "right"):
        p.showAxis(side)
        bare(p.getAxis(side))
    p.showAxis("bottom")
    if not bottom:
        bare(p.getAxis("bottom"))


def numbered(axis: pg.AxisItem) -> None:
    """Undo `bare`: ticks and numbers again."""
    axis.setStyle(showValues=True, tickLength=TICK)


def limit(plot: pg.PlotItem | pg.PlotWidget, x: tuple[float, float] | None = None,
          y: tuple[float, float] | None = None) -> None:
    """Keep panning and zooming within the data: the view cannot leave it, nor zoom out past it.

    With a locked aspect ratio the whole data only fits if the view may extend beyond it along one
    axis (a square matrix in a wide panel), so the limits then follow the view's shape."""
    vb = (plot.getPlotItem() if isinstance(plot, pg.PlotWidget) else plot).getViewBox()
    vb._data_limits = (x, y)
    _apply_limits(vb)
    if vb.state.get("aspectLocked") and not getattr(vb, "_limits_follow_shape", False):
        vb._limits_follow_shape = True
        vb.sigResized.connect(_reshaped)
        vb.sigRangeChangedManually.connect(lambda _axes: _note_zoom(vb))


def show_all(plot: pg.PlotItem | pg.PlotWidget) -> None:
    """All the data within the `limit`s, also when the plot later takes another shape, until the mouse zooms in."""
    vb = (plot.getPlotItem() if isinstance(plot, pg.PlotWidget) else plot).getViewBox()
    x, y = vb._data_limits
    vb._all_shown = True
    vb.setRange(xRange=x, yRange=y, padding=0)


def _note_zoom(vb: pg.ViewBox) -> None:
    """After the mouse has moved the view: does it still show all the data?"""
    vb._all_shown = all(span is None or (a <= span[0] + 1e-6 * (span[1] - span[0]) and b >= span[1] - 1e-6 * (span[1] - span[0]))
                        for span, (a, b) in zip(vb._data_limits, vb.state["viewRange"]))


def _reshaped(vb: pg.ViewBox) -> None:
    """Another shape. pyqtgraph has fitted the view to the limits of the old one, and may have cut the data."""
    _apply_limits(vb)
    if getattr(vb, "_all_shown", False):
        x, y = vb._data_limits
        vb.setRange(xRange=x, yRange=y, padding=0)


def _apply_limits(vb: pg.ViewBox) -> None:
    x, y = getattr(vb, "_data_limits", (None, None))
    if vb.state.get("aspectLocked") and x is not None and y is not None:
        sx, sy = x[1] - x[0], y[1] - y[0]
        ratio = max(vb.width(), 1.0) / max(vb.height(), 1.0) / float(vb.state["aspectLocked"])
        fx, fy = SLACK * max(sx, sy * ratio), SLACK * max(sy, sx / ratio)        # spans when everything fits
        x = ((x[0] + x[1] - fx) / 2, (x[0] + x[1] + fx) / 2)
        y = ((y[0] + y[1] - fy) / 2, (y[0] + y[1] + fy) / 2)
    kw = {}
    if x is not None and x[1] > x[0]:
        kw.update(xMin=x[0], xMax=x[1], maxXRange=x[1] - x[0])
    if y is not None and y[1] > y[0]:
        kw.update(yMin=y[0], yMax=y[1], maxYRange=y[1] - y[0])
    if kw:
        vb.setLimits(**kw)
        if vb.state.get("aspectLocked"):        # (pyqtgraph may then change the view without telling its axes)
            for changed, span in zip((vb.sigXRangeChanged, vb.sigYRangeChanged), vb.state["viewRange"]):
                changed.emit(vb, tuple(span))
