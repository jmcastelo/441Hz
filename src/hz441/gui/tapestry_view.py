"""Drawing tapestries and key paths (`analysis.tapestry`, `analysis.key_path`): one song large
(`TapestryView`, `KeyPathView`), or as the herbarium's thumbnails (`paint_weave_thumb`,
`paint_key_path`).

A tapestry is one or more **strands**, the same layout coloured by different measures, drawn side by
side as small multiples: each a grid of cells, one a beat, made as an image of one pixel a beat and
scaled up without smoothing (drawn as rectangles into SVG, so the file stays vector). By parts, a
margin carries each part's letter in the Form track's colour and thin lines separate the groups.
Hovering a beat outlines its cell in every strand; the playing beat is outlined too.

A key path is drawn inside the circle of fifths, the twelve places round the rim in their hues: one
line through the song's points, as wide as the beat is loud, coloured by part or by time; a dashed
circle marks where the seven notes of a key sounding equally would lie.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSettings, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QImage, QPaintEngine, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QMenu, QToolButton, QToolTip

from ..analysis import keys as K
from ..analysis import key_path as KP
from ..analysis import tapestry as T
from ..analysis.meters import format_value
from ..embedding.measures import MEASURES
from .form_strip import form_rgba
from .portrait_view import BACKGROUND, DIM, HAND, LEGEND_EDGE, LEGEND_FILL, TEXT, PortraitView, _point
from .space_view import state_palette

SILENT = (0.10, 0.10, 0.12)        # a silent beat's cell
NO_VALUE = (0.22, 0.22, 0.25)      # a beat without a value (no notes for the register, …)
HOVER = QColor(120, 220, 255)
LABEL_H = 18.0                     # a strand's name above it
GAP = 12.0                         # between strands
LEGEND_H = 34.0                    # the legend's strip at the bottom
KEY_COLOURS = {"parts": "Parts", "time": "Time"}
PATH_LEVELS = 6                    # widths a key path is drawn with
TIME_LEVELS = 24                   # colours of a key path by time
TRAIL = 16                         # beats behind the playhead drawn bright
_LUT: np.ndarray | None = None


def _inferno_lut() -> np.ndarray:
    global _LUT
    if _LUT is None:
        import pyqtgraph as pg

        _LUT = pg.colormap.get("inferno").getLookupTable(0.0, 1.0, 256)[:, :3].astype(np.float64) / 255
    return _LUT


def inferno_rgb(v: np.ndarray) -> np.ndarray:
    """(n, 3) the inferno colour map at v (0–1)."""
    return _inferno_lut()[(np.clip(np.nan_to_num(v), 0, 1) * 255).astype(int)]


def hsl_rgb(h: np.ndarray, s: np.ndarray, lightness: np.ndarray) -> np.ndarray:
    """(n, 3) HSL (each 0–1) to RGB."""
    h, s, lightness = (np.asarray(a, np.float64) for a in (h, s, lightness))
    c = (1 - np.abs(2 * lightness - 1)) * s
    hp = (h % 1.0) * 6
    x = c * (1 - np.abs(hp % 2 - 1))
    z = np.zeros_like(c)
    sector = hp.astype(int) % 6
    table = [(c, x, z), (x, c, z), (z, c, x), (z, x, c), (x, z, c), (c, z, x)]
    rgb = np.zeros((len(c), 3))
    for k, (r, g, b) in enumerate(table):
        m = sector == k
        rgb[m] = np.column_stack([r[m], g[m], b[m]])
    return rgb + (lightness - c / 2)[:, None]


# --- strands ---------------------------------------------------------------------------------------

class WeaveContext:
    """What a space's tapestries share, worked out once: the palette by sound and the space's scales."""

    def __init__(self, emb):
        self.emb = emb
        self._sound: np.ndarray | None = None
        self._scales: dict[str, tuple[float, float]] = {}

    def sound(self) -> np.ndarray:
        if self._sound is None:
            centres = self.emb.state_centers if self.emb.state_centers is not None else np.zeros((0, 1))
            self._sound = T.sound_palette(centres)
        return self._sound

    def scale(self, key: str) -> tuple[float, float]:
        if key not in self._scales:
            self._scales[key] = T.space_scale(self.emb, key)
        return self._scales[key]


@dataclass
class Strand:
    """One measure of a tapestry: its colours and raw values per beat."""
    key: str
    label: str                  # the name above the strand, with its scale
    rgb: np.ndarray             # (n, 3) 0–1
    raw: np.ndarray             # (n,) the values (ints for categories)
    clarity: np.ndarray | None  # (n,) for the key


@dataclass
class Weave:
    """One song's tapestry, ready to draw: its layout, strands and beats."""
    track_id: int
    times: np.ndarray
    durations: np.ndarray
    audible: np.ndarray
    parts: np.ndarray | None
    layout: T.Layout
    strands: list[Strand]
    scale: str                  # "song" or "space"
    grid: np.ndarray            # (rows, width) the beat in each cell, −1 none

    def beat_of(self, seconds: float) -> int:
        return int(np.clip(np.searchsorted(self.times, seconds, side="right") - 1, 0, len(self.times) - 1))


def _label(key: str) -> str:
    return T.CATEGORIES.get(key) or T.value_measures().get(key, key)


def _range_text(key: str, lo: float, hi: float) -> str:
    if key in ("clarity", "speed"):
        return f"{lo:.2f} to {hi:.2f}"
    return f"{format_value(key, lo)} to {format_value(key, hi)}"


def make_strand(ctx: WeaveContext, track_id: int, key: str, audible: np.ndarray, scale: str = "song") -> Strand:
    """The colours of one measure over a song's beats (`scale`: "song" or "space", for values)."""
    emb = ctx.emb
    raw = T.raw_values(emb, track_id, key)
    n = len(raw)
    clarity = None
    if key == "state":
        pal = state_palette(max(emb.n_states, 1))[:, :3].astype(np.float64)
        rgb = pal[np.clip(raw, 0, len(pal) - 1)]
        rgb[raw < 0] = NO_VALUE
        label = _label(key)
    elif key == "sound":
        pal = ctx.sound()
        rgb = pal[np.clip(raw, 0, max(len(pal) - 1, 0))] if len(pal) else np.tile(NO_VALUE, (n, 1))
        rgb[raw < 0] = NO_VALUE
        label = _label(key)
    elif key == "part":
        rgb = form_rgba(raw)[:, :3].astype(np.float64)
        rgb[raw < 0] = NO_VALUE
        label = _label(key)
    elif key == "key":
        places, clarity = T.song_key(emb, track_id)
        clarity = clarity.astype(np.float64)
        rgb = hsl_rgb(places / K.PLACES, 0.12 + 0.83 * clarity, np.full(n, 0.5))
        label = "Key (hue), clarity (saturation)"
    else:
        lim = ctx.scale(key) if scale == "space" else None
        v = T.unit(raw, audible & np.isfinite(raw), lim)
        lo, hi = lim if lim is not None else T.percentiles(np.asarray(raw, np.float64)[audible])
        rgb = inferno_rgb(v)
        rgb[~np.isfinite(raw)] = NO_VALUE
        label = f"{_label(key)}  {_range_text(key, lo, hi)}"
    rgb = np.array(rgb, np.float64)
    rgb[~audible] = SILENT
    return Strand(key=key, label=label, rgb=rgb, raw=raw, clarity=clarity)


def make_weave(ctx: WeaveContext, track_id: int, layout: T.Layout, keys: list[str], scale: str = "song") -> Weave:
    emb = ctx.emb
    sl = emb.rows(track_id)
    audible = ~np.asarray(emb.silent[sl], bool)
    parts = np.asarray(emb.parts[sl]) if getattr(emb, "parts", None) is not None else None
    grid = np.full((max(layout.rows, 1), max(layout.width, 1)), -1, np.int64)
    grid[layout.row, layout.col] = np.arange(len(layout.row))
    strands = [make_strand(ctx, track_id, k, audible, scale) for k in keys]
    return Weave(track_id=int(track_id), times=np.asarray(emb.times[sl], np.float64),
                 durations=np.asarray(emb.durations[sl], np.float64), audible=audible, parts=parts,
                 layout=layout, strands=strands, scale=scale, grid=grid)


# --- drawing a tapestry ----------------------------------------------------------------------------

@dataclass
class Geom:
    """Where a strand's grid lies: its top left, a cell's width and height, and the margin's left."""
    x: float
    y: float
    cw: float
    ch: float
    margin: float               # the margin's x (by parts), else the grid's x
    width: float = 0.0          # from the margin's x to the right of the strand's place, for its label


def grid_shape(weave: Weave, w: float, h: float, labels: bool = True) -> tuple[int, int]:
    """(columns, rows) of the strands in a (w, h) area: the arrangement whose cells come out largest
    (the smaller of a cell's width and height), ties going to the larger cells' area, then to fewer
    rows. One strand is one cell; several fill the area as a grid that follows its shape."""
    lay = weave.layout
    k = max(len(weave.strands), 1)
    top = LABEL_H if labels else 0.0
    best, shape = None, (k, 1)
    for cols in range(1, k + 1):
        rows = -(-k // cols)
        if (rows - 1) * cols >= k:                             # a whole empty row: not this one
            continue
        pw = (w - GAP * (cols - 1)) / cols
        ph = (h - GAP * (rows - 1)) / rows - top
        if lay.by_parts:
            cw = ch = min(pw / (lay.width + 1.5), ph / max(lay.rows, 1))
        else:
            cw, ch = pw / max(lay.width, 1), ph / max(lay.rows, 1)
        score = (min(cw, ch), cw * ch, -rows)
        if best is None or score > best:
            best, shape = score, (cols, rows)
    return shape


def strand_geoms(weave: Weave, x: float, y: float, w: float, h: float, labels: bool = True) -> list[Geom]:
    """The geometry of each strand in the rectangle (x, y, w, h): in a grid (`grid_shape`), in reading
    order, all at the same cell size, packed at their own size and the block centred across the area
    from its top."""
    lay = weave.layout
    k = max(len(weave.strands), 1)
    cols, rows = grid_shape(weave, w, h, labels)
    top = LABEL_H if labels else 0.0
    pw = (w - GAP * (cols - 1)) / cols
    ph = (h - GAP * (rows - 1)) / rows - top
    if lay.by_parts:
        cw = ch = _whole(max(0.5, min(pw / (lay.width + 1.5), ph / max(lay.rows, 1))))
        lead, sw = 1.5 * cw, cw * (lay.width + 1.5)            # the margin before the grid
    else:
        cw, ch = _whole(pw / max(lay.width, 1)), _whole(ph / max(lay.rows, 1))
        lead, sw = 0.0, cw * lay.width
    sh = ch * lay.rows
    left = x + (w - (cols * sw + GAP * (cols - 1))) / 2
    out = []
    for i in range(k):
        px = left + (i % cols) * (sw + GAP)
        py = y + (i // cols) * (sh + top + GAP) + top
        gx = _snap(px + lead, cw)
        out.append(Geom(x=gx, y=_snap(py, ch), cw=cw, ch=ch, margin=gx - lead, width=sw + GAP / 2))
    return out


def _whole(size: float) -> float:
    """A cell's size in whole pixels when it is at least one, so that every cell of the unsmoothed
    image is as wide as the others and its edges fall where an outline is drawn."""
    return float(math.floor(size)) if size >= 1 else size


def _snap(pos: float, size: float) -> float:
    return float(round(pos)) if size >= 1 else pos


def _gaps(lay: T.Layout, g: Geom) -> tuple[int, int]:
    """By parts, the widths of the dark lines between the groups and above a part's first row, in
    whole pixels (0: not drawn, the cells too small)."""
    if not lay.by_parts:
        return 0, 0
    lw = max(1, round(0.12 * g.cw)) if lay.group and g.cw >= 5 else 0
    lh = max(1, round(0.15 * g.ch)) if g.ch >= 4 else 0
    return lw, lh


def _image(weave: Weave, strand: Strand) -> QImage:
    lay = weave.layout
    bg = np.array([BACKGROUND.red(), BACKGROUND.green(), BACKGROUND.blue()], np.uint32)
    pix = np.tile(bg, (lay.rows * lay.width, 1)).reshape(lay.rows, lay.width, 3)
    c = np.clip(np.round(strand.rgb * 255), 0, 255).astype(np.uint32)
    pix[lay.row, lay.col] = c
    argb = (0xFF000000 | (pix[..., 0] << 16) | (pix[..., 1] << 8) | pix[..., 2]).astype(np.uint32)
    argb = np.ascontiguousarray(argb)
    return QImage(argb.data, lay.width, lay.rows, 4 * lay.width, QImage.Format.Format_RGB32).copy()


def paint_strand(p: QPainter, weave: Weave, strand: Strand, g: Geom) -> None:
    """One strand's cells, its margin and lines, at `g`."""
    lay = weave.layout
    if not lay.rows:
        return
    p.save()
    vector = p.paintEngine() is not None and p.paintEngine().type() == QPaintEngine.Type.SVG
    if vector:
        p.setPen(Qt.PenStyle.NoPen)
        col = QColor()
        for b in range(len(lay.row)):
            col.setRgbF(*[float(v) for v in strand.rgb[b]])
            p.fillRect(QRectF(g.x + lay.col[b] * g.cw, g.y + lay.row[b] * g.ch, g.cw, g.ch), col)
    else:
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        p.drawImage(QRectF(g.x, g.y, g.cw * lay.width, g.ch * lay.rows), _image(weave, strand))
    if lay.by_parts:
        lw, lh = _gaps(lay, g)
        if lw:                                                # thin lines between the groups
            for c in range(lay.group, lay.width, lay.group):
                p.fillRect(QRectF(g.x + c * g.cw - lw // 2, g.y, lw, lay.rows * g.ch), BACKGROUND)
        rows = [r for r, _ in lay.margins] + [lay.rows]
        colours = form_rgba(np.array([letter for _, letter in lay.margins]))
        for (r, _letter), r_next, c in zip(lay.margins, rows[1:], colours):
            top, bottom = g.y + r * g.ch, g.y + r_next * g.ch
            gap = min(2.0, 0.25 * g.ch)
            p.fillRect(QRectF(g.margin, top + gap / 2, 0.9 * g.cw, bottom - top - gap),
                       QColor.fromRgbF(*[float(v) for v in c[:3]]))
            if r and lh:                                       # a part's first row: a thin gap above
                p.fillRect(QRectF(g.x, top - lh // 2, lay.width * g.cw, lh), BACKGROUND)
    p.restore()


def cell_rect(weave: Weave, g: Geom, b: int) -> QRectF:
    lay = weave.layout
    return QRectF(g.x + lay.col[b] * g.cw, g.y + lay.row[b] * g.ch, g.cw, g.ch)


def beat_rect(weave: Weave, g: Geom, b: int) -> QRectF:
    """The part of a beat's cell that shows: its cell less the lines between groups and above parts."""
    lay = weave.layout
    r = cell_rect(weave, g, b)
    lw, lh = _gaps(lay, g)
    c, row = int(lay.col[b]), int(lay.row[b])
    if lw and c % lay.group == 0 and c:
        r.setLeft(r.left() + (lw - lw // 2))
    if lw and (c + 1) % lay.group == 0 and c + 1 < lay.width:
        r.setRight(r.right() - lw // 2)
    if lh:
        starts = {r0 for r0, _ in lay.margins}
        if row in starts and row:
            r.setTop(r.top() + (lh - lh // 2))
        if row + 1 in starts:
            r.setBottom(r.bottom() - lh // 2)
    return r


def outline_beat(p: QPainter, rect: QRectF, colour: QColor) -> None:
    """A crisp one-pixel frame round a beat: on its own edge pixels when it is large enough to keep
    its colour inside, else on the pixels just around it."""
    x, y = round(rect.left()), round(rect.top())
    w, h = max(1, round(rect.right()) - x), max(1, round(rect.bottom()) - y)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    p.setPen(QPen(colour, 0))
    p.setBrush(Qt.BrushStyle.NoBrush)
    if w >= 5 and h >= 5:
        p.drawRect(QRect(x, y, w - 1, h - 1))
    else:
        p.drawRect(QRect(x - 1, y - 1, w + 1, h + 1))
    p.restore()


def paint_weave(p: QPainter, weave: Weave, x: float, y: float, w: float, h: float, labels: bool = True) -> list[Geom]:
    """All strands of `weave` in a grid in (x, y, w, h); returns their geometry."""
    geoms = strand_geoms(weave, x, y, w, h, labels)
    for strand, g in zip(weave.strands, geoms):
        paint_strand(p, weave, strand, g)
        if labels:
            p.setPen(TEXT)
            left = g.margin if weave.layout.by_parts else g.x
            p.drawText(QRectF(left, g.y - LABEL_H, g.width, LABEL_H - 2),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(strand.label, Qt.TextElideMode.ElideRight, int(g.width)))
    return geoms


def paint_weave_thumb(p: QPainter, weave: Weave, cx: float, cy: float, radius: float) -> None:
    """A herbarium's thumbnail: the first strand in the square of side 2 radius round (cx, cy)."""
    paint_weave(p, weave, cx - radius, cy - radius, 2 * radius, 2 * radius, labels=False)


def describe_weave_beat(weave: Weave, b: int) -> str:
    """A beat's time, place and every strand's value, for a tooltip."""
    m, s = divmod(float(weave.times[b]), 60)
    lay = weave.layout
    lines = [f"{int(m)}:{s:04.1f}  row {int(lay.row[b]) + 1}, column {int(lay.col[b]) + 1}"]
    if weave.parts is not None and weave.parts[b] >= 0:
        lines[0] += f"  part {chr(ord('A') + int(weave.parts[b]))}"
    if not weave.audible[b]:
        return lines[0] + "  silence"
    for st in weave.strands:
        v = st.raw[b]
        if st.key in ("state", "sound"):
            text = f"State {int(v) + 1}" if v >= 0 else "–"
        elif st.key == "part":
            text = chr(ord("A") + int(v)) if v >= 0 else "–"
        elif st.key == "key":
            c = float(st.clarity[b]) if st.clarity is not None else 0.0
            text = f"{K.place_name(int(v)) if c >= K.CLEAR else 'unclear'} (clarity {c:.2f})"
        elif st.key in ("clarity", "speed"):
            text = f"{float(v):.2f}" if np.isfinite(v) else "–"
        else:
            text = format_value(st.key, float(v))
        lines.append(f"{_label(st.key)}: {text}")
    return "\n".join(lines)


def weave_legend(weave: Weave) -> list[str]:
    lay = weave.layout
    if lay.by_parts:
        first = (f"By parts: rows of {lay.width // max(lay.group, 1)} groups of {lay.group} beats, each part "
                 "(left margin, A B A …) on new rows; a beat keeps its place in the group")
    else:
        first = f"In sequence: {lay.width} beats a row, left to right and top to bottom"
    values = any(not T.is_category(s.key) for s in weave.strands)
    second = ("Values on the inferno map, dark to bright, from the "
              + ("song's" if weave.scale == "song" else "space's") + " 5th to 95th percentile; " if values else "")
    second += "silent beats dark; click a cell to play its beat, double-click to play on"
    return [first, second[0].upper() + second[1:]]


class TapestryView(PortraitView):
    """One song's tapestry, its strands in a grid that follows the view's shape; hovering a beat outlines it in every strand, the
    playing beat is outlined too; clicks, the legend and export as in the portrait."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.weave: Weave | None = None
        self.hover: int | None = None

    def set_weave(self, weave: Weave | None, title: str = "", message: str = "No song") -> None:
        self.weave, self.title, self.message = weave, title, message
        self.hover = None
        self._redraw()

    def _area(self, w: float, h: float) -> tuple[float, float, float, float]:
        bottom = LEGEND_H if self.legend else 6.0
        return 8.0, 30.0, w - 16.0, h - 30.0 - bottom

    def _geoms(self) -> list[Geom]:
        return strand_geoms(self.weave, *self._area(self.width(), self.height()))

    def render(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        if self.weave is None or not len(self.weave.times):
            p.setPen(DIM)
            p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        p.setPen(TEXT)
        p.drawText(QRectF(8, 4, w - 16, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideRight, int(w - 16)))
        paint_weave(p, self.weave, *self._area(w, h))
        if self.legend:
            font = QFont(p.font())
            font.setPointSizeF(8.5)
            p.setFont(font)
            p.setPen(DIM)
            fm = p.fontMetrics()
            y = h - LEGEND_H + 4
            for line in weave_legend(self.weave):
                p.drawText(QRectF(8, y, w - 16, fm.height()), Qt.AlignmentFlag.AlignLeft,
                           fm.elidedText(line, Qt.TextElideMode.ElideRight, int(w - 16)))
                y += fm.height()

    def _paint_playhead(self, p: QPainter, cx: float, cy: float, radius: float) -> None:
        pass                                    # drawn with the hover, in the overlay

    def _paint_overlay(self, p: QPainter) -> None:
        wv = self.weave
        if wv is None or not len(wv.times):
            return
        marks = []
        if self.playhead is not None:
            marks.append((wv.beat_of(self.playhead), HAND))
        if self.hover is not None:
            marks.append((self.hover, HOVER))
        if not marks:
            return
        for g in self._geoms():
            for b, colour in marks:
                outline_beat(p, beat_rect(wv, g, b), colour)

    def beat_under(self, x: float, y: float) -> int | None:
        wv = self.weave
        if wv is None or not len(wv.times):
            return None
        lay = wv.layout
        for g in self._geoms():
            c, r = math.floor((x - g.x) / g.cw), math.floor((y - g.y) / g.ch)
            if 0 <= c < lay.width and 0 <= r < lay.rows:
                b = int(wv.grid[r, c])
                return b if b >= 0 else None
        return None

    def describe(self, b: int) -> str:
        return describe_weave_beat(self.weave, b)

    def beat_span(self, b: int) -> tuple[int, float, float]:
        wv = self.weave
        return wv.track_id, float(wv.times[b]), float(wv.durations[b])

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        b = self.beat_under(event.position().x(), event.position().y())
        if b != self.hover:
            self.hover = b
            self.update()
        if b is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPosition().toPoint(), self.describe(b), self)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.hover is not None:
            self.hover = None
            self.update()
        super().leaveEvent(event)


# --- drawing a key path ----------------------------------------------------------------------------

def key_loudness(emb, track_id: int, scales) -> np.ndarray:
    """(n,) the beats' loudness on the portrait's scale (0–1), for a key path's width."""
    sl = emb.rows(track_id)
    v = scales.unit("loudness", np.asarray(emb.scalar("loudness")[sl], np.float64))
    return np.where(np.isfinite(v), v, 0.0)


def paint_key_path(p: QPainter, kp: KP.KeyPath, loud: np.ndarray, cx: float, cy: float, radius: float,
                   colour: str = "parts", labels: bool = True) -> None:
    """Draw `kp` inside the circle of fifths centred at (cx, cy), the rim at `radius` (pixels)."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(255, 255, 255, 40), 1.0))
    p.drawEllipse(QPointF(cx, cy), radius, radius)
    dash = QPen(QColor(255, 255, 255, 55), 1.0, Qt.PenStyle.DashLine)
    p.setPen(dash)
    rd = KP.DIATONIC / KP.REACH * radius
    p.drawEllipse(QPointF(cx, cy), rd, rd)
    dot = QColor()
    font = QFont(p.font())
    font.setPointSizeF(max(7.0, min(10.0, radius / 18)))
    p.setFont(font)
    for k in range(K.PLACES):                               # the places round the rim, in their hues
        a = 2 * math.pi * k / K.PLACES
        dot.setHslF(k / K.PLACES, 0.85, 0.55)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        r = max(1.5, 0.025 * radius)
        p.drawEllipse(_point(cx, cy, radius * 1.035, a), r, r)
        if labels:
            p.setPen(TEXT)
            q = _point(cx, cy, radius * 1.12, a)
            p.drawText(QRectF(q.x() - 16, q.y() - 9, 32, 18), Qt.AlignmentFlag.AlignCenter, K.TONICS[k])
    p.setBrush(Qt.BrushStyle.NoBrush)
    xy = kp.xy()
    n = len(xy)
    if n > 1:
        base = max(0.5, radius * 0.005)
        level = np.clip((loud * (PATH_LEVELS - 1)).round().astype(int), 0, PATH_LEVELS - 1)
        if colour == "time":
            idx = np.minimum((np.arange(n) / max(n - 1, 1) * TIME_LEVELS).astype(int), TIME_LEVELS - 1)
            pal = inferno_rgb(0.15 + 0.85 * np.arange(TIME_LEVELS) / (TIME_LEVELS - 1))
            tone = idx
        else:
            letters = kp.parts if kp.parts is not None else np.full(n, -1)
            pal = form_rgba(np.arange(8))[:, :3]
            tone = np.where(letters >= 0, letters % 8, -1)
        pts = [QPointF(cx + radius * float(a), cy + radius * float(b)) for a, b in xy]
        joined = kp.valid[1:] & kp.valid[:-1]
        i = 1
        while i < n:                                          # runs of one colour and one width
            if not joined[i - 1]:
                i += 1
                continue
            key = (int(tone[i]), int(level[i]))
            path = QPainterPath(pts[i - 1])
            while i < n and joined[i - 1] and (int(tone[i]), int(level[i])) == key:
                path.lineTo(pts[i])
                i += 1
            c = QColor(140, 140, 150) if key[0] < 0 else QColor.fromRgbF(*[float(v) for v in pal[key[0]]])
            c.setAlphaF(0.6)
            pen = QPen(c, base * (0.5 + 3.5 * key[1] / (PATH_LEVELS - 1)))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.drawPath(path)
    p.restore()


def key_summary(kp: KP.KeyPath) -> str:
    if not np.isfinite(kp.focus):
        return "No notes"
    return f"focus {kp.focus:.2f}; spread {kp.spread:.2f}; wandering {kp.wandering:.1f} a minute"


def describe_key_beat(kp: KP.KeyPath, b: int) -> str:
    m, s = divmod(float(kp.times[b]), 60)
    head = f"{int(m)}:{s:04.1f}"
    if kp.parts is not None and kp.parts[b] >= 0:
        head += f"  part {chr(ord('A') + int(kp.parts[b]))}"
    if not kp.valid[b]:
        return head + "  no notes"
    return f"{head}\nKey: {K.place_name(int(kp.places()[b]))}  (gathered {abs(kp.z[b]):.2f})"


def paint_key_legend(p: QPainter, kp: KP.KeyPath, scales, x: float, y: float, colour: str) -> QRectF:
    p.save()
    font = QFont(p.font())
    font.setPointSizeF(8.5)
    p.setFont(font)
    fm = p.fontMetrics()
    smooth = "chords" if kp.smooth <= KP.SMOOTHING["chords"] else "sections"
    rows = [
        "Angle: the key on the circle of fifths (a major key and its relative minor)",
        "Distance from the centre: how much the notes gather round it",
        f"Dashed: a key's seven notes sounding equally ({KP.DIATONIC:.2f})",
        f"Width: loudness {format_value('loudness', scales.low['loudness'])} to "
        f"{format_value('loudness', scales.high['loudness'])}",
        "Colour: the part (A B A …)" if colour == "parts" else "Colour: time, dark (start) to bright (end)",
        f"Averaged over {kp.smooth} beats ({smooth}); {key_summary(kp)}",
    ]
    pad = 8.0
    width = max(fm.horizontalAdvance(r) for r in rows) + 2 * pad
    height = 2 * pad + len(rows) * (fm.height() + 1)
    frame = QRectF(x, y, width, height)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(LEGEND_EDGE, 1.0))
    p.setBrush(LEGEND_FILL)
    p.drawRoundedRect(frame, 6, 6)
    p.setPen(TEXT)
    ty = y + pad
    for row in rows:
        p.drawText(QPointF(x + pad, ty + fm.ascent()), row)
        ty += fm.height() + 1
    p.restore()
    return frame


class KeyPathView(PortraitView):
    """One song's key path; the playhead a dot with its last beats drawn bright; hover, clicks, the
    legend and export as in the portrait."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.path: KP.KeyPath | None = None
        self.loud: np.ndarray | None = None
        self.colour = "parts"

    def set_path(self, path: KP.KeyPath | None, loud: np.ndarray | None, scales, title: str = "",
                 message: str = "No song") -> None:
        self.path, self.loud, self.scales, self.title, self.message = path, loud, scales, title, message
        self._redraw()

    def set_colour(self, colour: str) -> None:
        self.colour = colour
        self._redraw()

    def _frame(self, w: float, h: float) -> tuple[float, float, float]:
        cx, cy, radius = super()._frame(w, h)
        return cx, cy, radius * 0.86                         # room for the places' names

    def render(self, p: QPainter, w: float, h: float, chords: bool = True) -> None:
        p.fillRect(QRectF(0, 0, w, h), BACKGROUND)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.path is None:
            p.setPen(DIM)
            p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        cx, cy, radius = self._frame(w, h)
        loud = self.loud if self.loud is not None else np.zeros(len(self.path.times))
        paint_key_path(p, self.path, loud, cx, cy, radius, self.colour)
        p.setPen(TEXT)
        p.drawText(QRectF(8, 4, w - 16, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideRight, int(w - 16)))
        if self.legend and self.scales is not None:
            paint_key_legend(p, self.path, self.scales, 6, 30, self.colour)

    def _paint_playhead(self, p: QPainter, cx: float, cy: float, radius: float) -> None:
        kp = self.path
        if kp is None or not len(kp.times):
            return
        b = kp.beat_of(self.playhead)
        xy = kp.xy()
        lo = max(0, b - TRAIL)
        trail = QPainterPath()
        started = False
        for i in range(lo, b + 1):
            if not kp.valid[i]:
                started = False
                continue
            q = QPointF(cx + radius * xy[i, 0], cy + radius * xy[i, 1])
            if started:
                trail.lineTo(q)
            else:
                trail.moveTo(q)
                started = True
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 170), max(1.0, radius * 0.006)))
        p.drawPath(trail)
        if kp.valid[b]:
            p.setPen(QPen(HAND, 1.5))
            p.setBrush(QColor(255, 255, 255, 220))
            p.drawEllipse(QPointF(cx + radius * xy[b, 0], cy + radius * xy[b, 1]), 4.0, 4.0)

    def beat_under(self, x: float, y: float) -> int | None:
        kp = self.path
        if kp is None:
            return None
        cx, cy, radius = self._frame(self.width(), self.height())
        return kp.beat_near((x - cx) / radius, (y - cy) / radius, within=max(0.02, 8.0 / radius))

    def describe(self, b: int) -> str:
        return describe_key_beat(self.path, b)

    def beat_span(self, b: int) -> tuple[int, float, float]:
        kp = self.path
        return kp.track_id, float(kp.times[b]), float(kp.durations[b])


# --- choosing the measures --------------------------------------------------------------------------

MEASURE_GROUPS = {"dynamics": "Sound", "register": "Pitch", "harmony": "Harmony", "percussion": "Drums",
                  "modulation": "Texture"}


def measure_sections() -> list[tuple[str, list[tuple[str, str]]]]:
    """The measures a tapestry can show, (heading, [(key, label)]) in the menu's order."""
    sections: dict[str, list[tuple[str, str]]] = {"Categories": list(T.CATEGORIES.items())}
    for key, label in T.value_measures().items():
        if key == "clarity":
            group = "Harmony"
        elif key == "speed":
            group = "Movement"
        else:
            group = MEASURE_GROUPS.get(MEASURES[key].block, "Other")
        sections.setdefault(group, []).append((key, label))
    return list(sections.items())


class _StayOpen(QMenu):
    """A menu that stays open while its check boxes are ticked."""

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        action = self.activeAction()
        if action is not None and action.isEnabled() and action.isCheckable():
            action.trigger()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class MeasureChooser(QToolButton):
    """A button whose menu ticks the tapestry's measures, in groups; at least one stays ticked. The
    choice is kept in the setting `key` (the measures' keys, comma-separated). `changed(keys)` in the
    menu's order."""

    changed = Signal(list)

    def __init__(self, key: str = "portraits/measures", default: tuple[str, ...] = ("state",), parent=None):
        super().__init__(parent)
        self.key = key
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu_ = _StayOpen(self)
        self.actions_: dict[str, QAction] = {}
        for heading, items in measure_sections():
            self.menu_.addSection(heading)
            for k, label in items:
                act = QAction(label, self.menu_)
                act.setCheckable(True)
                act.toggled.connect(lambda on, k=k: self._toggled(k, on))
                self.menu_.addAction(act)
                self.actions_[k] = act
        self.setMenu(self.menu_)
        saved = QSettings().value(key)
        chosen = [k for k in str(saved).split(",") if k in self.actions_] if saved else []
        self._quiet = True
        for k in chosen or list(default):
            self.actions_[k].setChecked(True)
        self._quiet = False
        self._caption()

    def keys(self) -> list[str]:
        return [k for k, a in self.actions_.items() if a.isChecked()]

    def set_keys(self, keys: list[str]) -> None:
        self._quiet = True
        for k, a in self.actions_.items():
            a.setChecked(k in keys)
        self._quiet = False
        self._commit()

    def _toggled(self, k: str, on: bool) -> None:
        if self._quiet:
            return
        if not on and not self.keys():                   # the last one stays
            self._quiet = True
            self.actions_[k].setChecked(True)
            self._quiet = False
            return
        self._commit()

    def _commit(self) -> None:
        QSettings().setValue(self.key, ",".join(self.keys()))
        self._caption()
        self.changed.emit(self.keys())

    def _caption(self) -> None:
        keys = self.keys()
        first = self.actions_[keys[0]].text() if keys else "–"
        self.setText(first if len(keys) == 1 else f"{first} + {len(keys) - 1}")
        self.setToolTip("The measures, one tapestry each, in a grid: " +
                        ", ".join(self.actions_[k].text() for k in keys))
