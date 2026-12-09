"""A closed frame around pyqtgraph plots: the top and right axes (and hidden bottom ones) as plain lines."""

from __future__ import annotations

import pyqtgraph as pg

TICK = -5   # pyqtgraph's default tick length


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
        vb.sigResized.connect(_apply_limits)


def _apply_limits(vb: pg.ViewBox) -> None:
    x, y = getattr(vb, "_data_limits", (None, None))
    if vb.state.get("aspectLocked") and x is not None and y is not None:
        sx, sy = x[1] - x[0], y[1] - y[0]
        ratio = max(vb.width(), 1.0) / max(vb.height(), 1.0) / float(vb.state["aspectLocked"])
        fx, fy = max(sx, sy * ratio), max(sy, sx / ratio)        # spans when everything fits
        x = ((x[0] + x[1] - fx) / 2, (x[0] + x[1] + fx) / 2)
        y = ((y[0] + y[1] - fy) / 2, (y[0] + y[1] + fy) / 2)
    kw = {}
    if x is not None and x[1] > x[0]:
        kw.update(xMin=x[0], xMax=x[1], maxXRange=x[1] - x[0])
    if y is not None and y[1] > y[0]:
        kw.update(yMin=y[0], yMax=y[1], maxYRange=y[1] - y[0])
    if kw:
        vb.setLimits(**kw)
