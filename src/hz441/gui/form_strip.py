"""A song's form drawn as lettered bands (the Song panel's Form strip, the Timelines' Form track):
each labelled part (`analysis.structure`) in its letter's colour, the letter where it begins.

Letters have fixed colours (A blue, B orange, C green…), the same in every song and in a song walk's
Parts track, so A B A reads at a glance and is not taken for sound states (whose palette is
another).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg

from ..analysis.similarity import time_grid
from ..analysis.structure import Structure
from .space_view import SILENT_RGBA

FORM_HEX = ("#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2", "#edc948", "#ff9da7")
FORM_RGBA = np.array([pg.mkColor(h).getRgbF() for h in FORM_HEX], np.float32)
MAX_COLUMNS = 4000


def form_rgba(values: np.ndarray) -> np.ndarray:
    """(n, 4) the colour of each value (a letter's number, A = 0; −1: no part, grey; −2: none)."""
    v = np.asarray(values)
    out = FORM_RGBA[np.maximum(v, 0) % len(FORM_RGBA)].copy()
    out[v == -1] = SILENT_RGBA
    out[v == -2] = (0, 0, 0, 0)
    return out


def draw_form(plot: pg.PlotItem, times: np.ndarray, values: np.ndarray, duration: float,
              names: list[str] | None = None) -> list:
    """Bands in `plot` (y from 0 to 1) from a value per beat starting at `times`, the letter (or
    `names[i]`) written where a run begins. Returns the items added."""
    items = []
    if not len(values):
        return items
    idx, _ = time_grid(np.asarray(times, np.float64), duration, MAX_COLUMNS)
    img = pg.ImageItem((form_rgba(np.asarray(values)[idx])[:, None, :] * 255).astype(np.uint8))
    img.setRect(0, 0, duration, 1)
    plot.addItem(img)
    items.append(img)
    v = np.asarray(values)
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    for i in starts:
        if v[i] < 0:
            continue
        name = names[i] if names is not None else chr(ord("A") + int(v[i]))
        text = pg.TextItem(name, color="#ffffff", anchor=(0, 0.5))
        text.setPos(float(times[i]), 0.5)
        plot.addItem(text)
        items.append(text)
    plot.setYRange(0, 1, padding=0)
    plot.getAxis("left").setTicks([[]])
    return items


def part_at(st: Structure, times: np.ndarray, t: float) -> int:
    """The index of the part playing at time t of the song (its beats start at `times`), or −1."""
    if not st.parts or not len(times) or t < 0:
        return -1
    beat = int(np.searchsorted(times, t, side="right")) - 1
    for i, p in enumerate(st.parts):
        if p.start <= beat < p.end:
            return i
    return -1


def part_bounds(st: Structure, times: np.ndarray, durations: np.ndarray, i: int) -> tuple[float, float]:
    """(start, end) in seconds of part i."""
    p = st.parts[i]
    return float(times[p.start]), float(times[p.end - 1] + durations[p.end - 1])


def describe_part(st: Structure, times: np.ndarray, durations: np.ndarray, i: int) -> str:
    """"part B (2nd of 3) · 0:45–1:20 · 32 beats"."""
    p = st.parts[i]
    same = st.of(p.label)
    k = same.index(p) + 1
    a, b = part_bounds(st, times, durations, i)
    nth = {1: "st", 2: "nd", 3: "rd"}.get(k if k < 20 else k % 10, "th")
    times_text = f"{k}{nth} of {len(same)}" if len(same) > 1 else "once"
    return f"part {p.label} ({times_text}) · {_fmt(a)}–{_fmt(b)} · {p.beats} beats"


def _fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"
