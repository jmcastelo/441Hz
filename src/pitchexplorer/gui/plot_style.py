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
