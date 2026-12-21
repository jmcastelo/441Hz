"""Inside one song: self-similarity or recurrence, sound-state timeline, form, novelty and sections.

Shows the focused song (clicked in the song list, or played; else the first checked one) in the
current space, or the song a walk plays while the Walks panel's *Follow the walk* is on (a song
above `FOLLOW_RECURRENCE` audible beats then without its recurrence, which would hold up the walk).
Every view follows the playhead; clicking any of them plays from that moment. (Spectrograms and
other measures over time are in the Timelines panel.)

The *form* strip shows the song's labelled parts in the current space (A B A B C B:
`analysis.structure`, stored with the space): hovering names the part, its times and how often its
letter comes back; Shift+click on two parts puts them on the Audition decks, to hear a part beside
its return (or beside another part). The song's form measures (`analysis.form`) are in the line
above.

The matrix shows either the song's **self-similarity** (how alike every two moments sound) or its
**recurrence plot** (`analysis.recurrence`: the pairs of audible beats nearer than the song's own
threshold, 5 % of the pairs), each recurrent point in the colour of the part its column's beat
belongs to (the form strip's colours; white for a beat in no part): loops draw diagonal lines, held
sounds blocks. The plot is read with the **chord options** shared with the Portraits panel (its
**Chords** button; `chord_finder.ChordFinder`): drawn at their threshold, the recurrences they drop as
held sounds in grey, and the returns they find (the portrait's chords) outlined, the longest dashed.
The second line gives its *Repeats*, *Stays* and *Repeat length* and the repeat period, which stay
fixed (song statistics, compared across songs), and the longest return under the options, whose two
times play from there. In a context space the plot and its returns are the space's own, sections
coming back, while the portrait's chords are measured in its source.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QSplitter, QToolTip, QVBoxLayout,
                               QWidget)

from ..analysis.form import FORM_LABELS, FORM_MEASURES
from ..analysis.recurrence import MAX_BEATS, MIN_BEATS, song_rqa
from ..analysis.similarity import novelty, pool, section_boundaries, self_similarity, time_grid
from ..analysis.structure import track_structure
from ..audition import DeckSpec
from .chord_options import ChordForm, ChordsButton
from .form_strip import describe_part, draw_form, form_rgba, part_at, part_bounds
from .space_view import SILENT_RGBA
from .colorbar import attach, image_bar, set_levels
from .plot_style import frame, limit
from .persist import remember
from .state import AppState

MAX_SEGMENTS = 2000   # longer recordings are pooled before the self-similarity matrix
GRID_BINS = 1200      # time resolution of the images
FOLLOW_RECURRENCE = 2000   # audible beats above which a song followed in a walk gets no recurrence (0.14 s)
PLAYHEAD = pg.mkPen("#ffffff", width=1.5)
BOUNDARY = pg.mkPen("#f5a623", width=1, style=Qt.PenStyle.DashLine)
RETURN = pg.mkPen("#ffffff", width=1.5, style=Qt.PenStyle.DashLine)    # the longest return, outlined
OUTLINE = pg.mkPen((140, 220, 255, 200), width=1.2)    # the other returns the chord options find
HELD_RGBA = np.array([110, 110, 120, 140], np.uint8)   # a recurrence dropped as a held sound
NEAR_BEATS = 2                                         # hovering this near a return's line names it
WHITE = np.array([1.0, 1.0, 1.0, 1.0], np.float32)
SSM_TITLE = ("Self-similarity: bright = alike",
             "Each point compares two moments of the song (time across and down): bright where they "
             "sound alike.\nRepeated sections show as bright squares and diagonal stripes; the "
             "diagonal is each moment with itself.\nClick to play from that moment.")
REC_TITLE = ("Recurrence: where the song comes back",
             "A point where two beats of the song (time across and down) are nearer than its own threshold "
             "in the current space (5 % of the pairs of beats; those under 4 beats apart left out), in the "
             "colour of the part the beat across belongs to (white: no part); grey: dropped as a held "
             "sound.\nDiagonal lines are passages that come back as passages (loops, riffs, choruses); "
             "blocks and vertical lines, a sound that stays (held chords, drones).\nRead with the chord "
             "options (Chords): the blue lines outline the returns found (the portrait's chords), the "
             "dashed line the longest. Hover a line to name it; click to play from that moment.")
BG = "#121216"
TITLE = {"color": "#aaaab4", "size": "9pt"}
MARGINS = (2, 2, 14, 2)    # room around the time plots, so the last tick number is not cut


def _title(plot: pg.PlotItem, title: str, tip: str) -> None:
    """A short title over the plot; the tooltip explains how to read it."""
    plot.setTitle(title, **TITLE)
    # pyqtgraph sizes the title row to the whole text, which would push a narrow plot (and its colour
    # bar) out of its pane; let the title shrink instead (a narrow pane then clips it).
    label = plot.titleLabel
    update_min = label.updateMin            # recomputed on every resize and text change

    def height_only():
        update_min()
        label.setMinimumWidth(0)
        for hint in (Qt.SizeHint.MinimumSize, Qt.SizeHint.PreferredSize):
            label._sizeHint[hint] = (0, label._sizeHint[hint][1])
        label.updateGeometry()

    label.updateMin = height_only
    height_only()
    plot.setToolTip(tip)


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _plot(widget: pg.GraphicsLayoutWidget, row: int, label: str) -> pg.PlotItem:
    p = widget.addPlot(row=row, col=0)
    p.setMenuEnabled(False)
    p.hideButtons()
    p.getAxis("left").setWidth(48)
    p.setLabel("left", label)
    p.setMouseEnabled(x=True, y=False)
    frame(p)
    return p


class SongPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.track = -1
        self.duration = 0.0

        # --- controls ---
        self.title = QLabel("No song")
        self.title.setStyleSheet("font-weight: bold;")
        self.kernel = QDoubleSpinBox(prefix="Section scale: ", suffix=" s", minimum=2, maximum=60, value=10,
                                     decimals=0, singleStep=2)
        self.kernel.setToolTip("Width of the novelty kernel: how long a passage must be to count as a section")
        remember(self.kernel, "song/section_scale")
        self.kernel.valueChanged.connect(lambda _v: self._analyse())
        self.info = QLabel()
        self.info.setStyleSheet("color: gray;")
        self.form_info = QLabel()
        self.form_info.setStyleSheet("color: gray;")
        self.form_info.setToolTip("The song's form in the current space (its labelled parts in order) and its form "
                                  "measures:\nrepetition: the share of its 16-beat stretches that come back "
                                  "elsewhere in it (a sound that stays counts too);\nsounds used: how many sound "
                                  "states it uses (equally used ones that would be as varied);\nparts a minute: "
                                  "how often it changes section")
        self.matrix = QComboBox()
        self.matrix.addItem("Self-similarity", "similarity")
        self.matrix.addItem("Recurrence", "recurrence")
        self.matrix.setToolTip("The matrix: how alike every two moments sound (self-similarity), or where the "
                               "song comes back (its recurrence plot: loops as diagonal lines, held sounds as "
                               "blocks)")
        remember(self.matrix, "song/matrix")
        self.matrix.currentIndexChanged.connect(lambda _i: self._draw_matrix())
        self.finder = state.chords                # the chord options and returns, shared with the portrait
        self.chord_form = ChordForm(self.finder)
        self.chords_button = ChordsButton(self.chord_form)
        self.chords_button.setToolTip("How the returns outlined in the recurrence plot are found and drawn, the "
                                      "same options as the portrait's chords (a change here changes both): the "
                                      "threshold, held sounds, gaps, lengths, the lag between repeats, how many")
        self.returns = None                       # the finder's answer for the song (`chord_finder.Answer`)
        self.finder.answered.connect(self._on_answered)
        self.finder.optionsChanged.connect(lambda _new, _old: self._ask_returns())
        self.rec_info = QLabel()
        self.rec_info.setStyleSheet("color: gray;")
        self.rec_info.setTextFormat(Qt.TextFormat.RichText)
        self.rec_info.linkActivated.connect(lambda href: self._seek(float(href)))
        self.rec_info.setToolTip("How the song returns, in the current space (its recurrence plot):\nrepeats: "
                                 "the share of its recurrences on diagonal lines outside blocks (loops, riffs);"
                                 "\nstays: the share on vertical lines (held chords, drones);\nrepeat length: "
                                 "the mean diagonal line, in beats;\nrepeats every: the lag at which it comes "
                                 "back most (often a bar's multiple);\nlongest return: the longest passage "
                                 "played again, counted up to where its copy begins (click a time to play it)")
        top = QHBoxLayout()
        for w in (self.title, self.kernel):
            top.addWidget(w)
        top.addWidget(self.form_info)
        top.addStretch(1)
        top.addWidget(self.info)
        second = QHBoxLayout()
        second.addWidget(self.matrix)
        second.addWidget(self.chords_button)
        second.addWidget(self.rec_info)
        second.addStretch(1)

        # --- self-similarity ---
        self.ssm_plot = pg.PlotWidget(background=BG)
        self.ssm_plot.setAspectLocked(True)
        self.ssm_plot.setMenuEnabled(False)
        self.ssm_plot.hideButtons()
        self.ssm_plot.invertY(True)
        self.ssm_plot.setLabel("bottom", "time (s)")
        frame(self.ssm_plot)
        self.ssm_plot.getPlotItem().layout.setContentsMargins(2, 2, 2, 2)   # its colour bar has room
        _title(self.ssm_plot.getPlotItem(), *SSM_TITLE)
        self.ssm_img = pg.ImageItem()
        self.ssm_plot.addItem(self.ssm_img)
        self.ssm_bar = image_bar("inferno", "similarity (cosine)")
        attach(self.ssm_bar, self.ssm_img, self.ssm_plot.getPlotItem())
        self.rec_img = pg.ImageItem()
        self.ssm_plot.addItem(self.rec_img)
        self.outlines = pg.PlotDataItem(pen=OUTLINE, connect="finite")
        self.ssm_plot.addItem(self.outlines)
        self.return_line = pg.PlotDataItem(pen=RETURN, connect="finite")
        self.ssm_plot.addItem(self.return_line)
        self.recurrence = None                # the song's (`analysis.recurrence.Recurrence`), or None
        self._rqa_skipped = False             # not worked out: a long song followed in a walk
        self._ssm = None                      # (image, levels) of the self-similarity
        self._labels = np.zeros(0, int)       # each beat's part letter (A = 0; −1: none)
        self.cross_v = pg.InfiniteLine(angle=90, pen=PLAYHEAD)
        self.cross_h = pg.InfiniteLine(angle=0, pen=PLAYHEAD)
        for line in (self.cross_v, self.cross_h):
            self.ssm_plot.addItem(line)

        # --- time-aligned strips ---
        self.strips = pg.GraphicsLayoutWidget()
        self.strips.setBackground(BG)
        self.strips.ci.setContentsMargins(*MARGINS)
        self.state_plot = _plot(self.strips, 0, "state")
        self.state_img = pg.ImageItem()
        self.state_plot.addItem(self.state_img)
        self.state_plot.getAxis("left").setTicks([[]])
        _title(self.state_plot, "Sound states over time",
               "The sound state of every moment, in the state colours of the current space (grey: "
               "silence).\nDashed lines: section boundaries. Click to play from that moment.")
        self.form_plot = _plot(self.strips, 1, "form")
        _title(self.form_plot, "Form: parts that come back",
               "The song's labelled parts in the current space: the same letter where it sounds alike "
               "(A B A B C B).\nBlocks of similar sound, not literal repeats; each space has its own "
               "forms.\nHover to name a part; click to play from that moment; Shift+click two parts to "
               "put them on the Audition decks.")
        self.form_items: list = []
        self.structure = None
        self._picked: int | None = None           # a part Shift+clicked, waiting for a second
        self.nov_plot = _plot(self.strips, 2, "novelty")
        self.nov_plot.setLabel("bottom", "time (s)")
        self.nov_curve = self.nov_plot.plot(pen=pg.mkPen("#3dd6d0", width=1.5))
        _title(self.nov_plot, "Novelty: how much the sound changes",
               "High where the song turns into something different (measured on the self-similarity "
               "at the section scale).\nThe strongest peaks become section boundaries (dashed lines). "
               "Click to play from that moment.")
        self.strips.ci.layout.setRowStretchFactor(0, 1)
        self.strips.ci.layout.setRowStretchFactor(1, 1)
        self.strips.ci.layout.setRowStretchFactor(2, 3)
        self.playheads = []
        for p in (self.state_plot, self.form_plot, self.nov_plot):
            if p is not self.state_plot:
                p.setXLink(self.state_plot)
            line = pg.InfiniteLine(angle=90, pen=PLAYHEAD)
            p.addItem(line)
            self.playheads.append(line)
        self.boundary_lines: list[tuple[pg.PlotItem, pg.InfiniteLine]] = []

        splitter = QSplitter()
        splitter.addWidget(self.ssm_plot)
        splitter.addWidget(self.strips)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        remember(splitter, "song/splitter")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(top)
        layout.addLayout(second)
        layout.addWidget(splitter, 1)

        self.ssm_plot.scene().sigMouseClicked.connect(lambda ev: self._click(self.ssm_plot.plotItem, ev))
        self.ssm_plot.scene().sigMouseMoved.connect(self._hover_matrix)
        self.strips.scene().sigMouseClicked.connect(self._click_strips)
        self.strips.scene().sigMouseMoved.connect(self._hover_strips)
        state.embeddingChanged.connect(lambda _e: self._choose_track(force=True))
        state.stateColorsChanged.connect(lambda: self._choose_track(force=True))
        state.focusChanged.connect(lambda _t: self._choose_track())
        state.followChanged.connect(lambda _t: self._choose_track())
        state.currentTrackChanged.connect(lambda _t: self._move_playhead(self.state.position))
        state.shownChanged.connect(lambda _ids: self._choose_track())
        state.positionChanged.connect(self._move_playhead)

    # --- which song -------------------------------------------------------------------

    def _choose_track(self, force: bool = False) -> None:
        emb = self.state.embedding
        if emb is None:
            return
        tid = self.state.viewed_song()
        if tid != self.track or force or (self._rqa_skipped and tid != self.state.follow):
            self.track = tid
            self._analyse()

    # --- analysis and drawing ---------------------------------------------------------

    def _analyse(self) -> None:
        emb, tid = self.state.embedding, self.track
        for plot, line in self.boundary_lines:
            plot.removeItem(line)
        self.boundary_lines = []
        for item in self.form_items:
            self.form_plot.removeItem(item)
        self.form_items, self.structure, self._picked = [], None, None
        if emb is None or tid < 0:
            self.title.setText("No song: click one in the song list")
            for img in (self.ssm_img, self.state_img, self.rec_img):
                img.clear()
            self.return_line.setData([], [])
            self.outlines.setData([], [])
            self.nov_curve.clear()
            self.form_info.setText("")
            self.rec_info.setText("")
            self.recurrence, self._ssm, self.returns = None, None, None
            return
        rows = emb.rows(tid)
        times = emb.times[rows]
        self.duration = float(times[-1] + emb.durations[rows][-1])
        self.title.setText(self.state.label(tid))

        # Self-similarity in the current space (silent segments set apart), on a uniform time grid.
        x, t = pool(emb.coords[rows].astype(np.float64), times, MAX_SEGMENTS)
        ssm = self_similarity(x)
        idx, width = time_grid(t, self.duration, GRID_BINS)
        img = ssm[np.ix_(idx, idx)].astype(np.float32)
        self._ssm = (img, tuple(np.percentile(img, [5, 99.5])))
        limit(self.ssm_plot, (0, self.duration), (0, self.duration))
        self.ssm_plot.setRange(xRange=(0, self.duration), yRange=(0, self.duration), padding=0)

        # Novelty and sections.
        seg = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        k = max(4, int(round(self.kernel.value() / max(seg, 1e-3))) // 2 * 2)
        nov = novelty(ssm, kernel_size=k)
        self.nov_curve.setData(t, nov)
        bounds = section_boundaries(nov, t, min_gap=self.kernel.value())
        for b in bounds:
            for p in (self.state_plot, self.nov_plot):
                line = pg.InfiniteLine(pos=float(b), angle=90, pen=BOUNDARY)
                p.addItem(line)
                self.boundary_lines.append((p, line))

        # State timeline.
        if emb.states is not None:
            states = emb.states[rows]
            colors = self.state.state_palette(emb)[np.maximum(states, 0)]
            colors[states < 0] = SILENT_RGBA
            sidx, _ = time_grid(times, self.duration, GRID_BINS * 2)
            self.state_img.setImage((colors[sidx][:, None, :] * 255).astype(np.uint8))
            self.state_img.setRect(0, 0, self.duration, 1)
        else:
            self.state_img.clear()

        # Form: the labelled parts (stored with the space; labelled now if the space has none yet).
        self.structure = track_structure(emb, tid)
        labels = np.zeros(len(times), np.int64)
        for p in self.structure.parts:
            labels[p.start:p.end] = ord(p.label) - ord("A")
        self.form_items = draw_form(self.form_plot, times, labels, self.duration)
        self._show_form(emb, tid)
        self._labels = np.full(len(times), -1, np.int64)
        for p in self.structure.parts:
            self._labels[p.start:p.end] = ord(p.label) - ord("A")

        # Recurrence: its plot is drawn when chosen, its line always.
        audible = int((~emb.silent[rows]).sum())
        self._rqa_skipped = tid == self.state.follow and audible > FOLLOW_RECURRENCE
        self.recurrence = None if self._rqa_skipped else song_rqa(emb, tid)
        self.returns = None
        self._ask_returns()

        model = emb.settings.get("state_model", "?")
        self.info.setText(f"{len(bounds) + 1} sections · {len(times)} segments · space '{emb.name}' · "
                          f"states: {model}")
        for p in (self.state_plot, self.form_plot, self.nov_plot):
            limit(p, (0, self.duration))
        self.state_plot.setXRange(0, self.duration, padding=0)
        self._move_playhead(self.state.position)

    def _show_form(self, emb, tid: int, hovered: str = "") -> None:
        """The line above the strips: the form and its measures, or the part under the mouse."""
        if self.structure is None:
            self.form_info.setText("")
            return
        if hovered:
            self.form_info.setText(hovered)
            return
        text = f"form {self.structure.form}"
        if emb.form is not None and tid in emb:
            values = emb.form[emb._index[int(tid)]]
            fmt = {"repetition": "{:.2f}", "sounds": "{:.1f}", "parts_per_minute": "{:.1f}"}
            text += "".join(f" · {FORM_LABELS[k].lower()} {fmt[k].format(v)}"
                            for k, v in zip(FORM_MEASURES, values) if np.isfinite(v))
        self.form_info.setText(text)

    # --- returns under the chord options ---

    def _ask_returns(self) -> None:
        """The song's returns at the chord options, from the finder (else when it answers); the line and
        the plot redrawn either way (the plot from the fixed recurrence until the answer comes)."""
        emb, tid = self.state.embedding, self.track
        if emb is None or tid < 0 or self._ssm is None:
            return
        self.returns = self.finder.answer(tid, source=False, matrix=True)
        self._show_recurrence(emb, tid)
        self._draw_matrix()

    def _on_answered(self, key) -> None:
        if self.track >= 0 and self.state.embedding is not None and key == self.finder.key(self.track, source=False):
            self._ask_returns()

    def _bands(self) -> list:
        """The returns outlined (in the song's beats, longest first): none when shown off or not found yet."""
        a = self.returns
        if a is None or self.finder.options.show == "off":
            return []
        return a.found.bands

    def _longest(self, emb, tid: int):
        """(beats, first time, return time, under the options) of the longest return, or None: the longest
        band found under the chord options, else (shown off, or not found yet) M28's fixed rule."""
        bands = self._bands()
        times = emb.times[emb.rows(tid)]
        if bands:
            b = bands[0]
            return b.beats, float(times[b.a0]), float(times[b.b0]), True
        rec = self.recurrence
        if rec is None or rec.longest is None:
            return None
        ret = rec.longest
        return ret.beats, float(emb.times[rec.rows[ret.first]]), float(emb.times[rec.rows[ret.second]]), False

    def _show_recurrence(self, emb, tid: int) -> None:
        """The second line: the song's recurrence measures and repeat period (fixed), and its longest
        return (under the chord options)."""
        rec = self.recurrence
        if self._rqa_skipped:
            self.rec_info.setText("recurrence: not worked out while following a walk (a long song); click the "
                                  "song to see it")
            return
        if rec is None:
            audible = int((~emb.silent[emb.rows(tid)]).sum())
            self.rec_info.setText(f"recurrence: needs {MIN_BEATS} to {MAX_BEATS} audible beats ({audible})")
            return
        m = rec.measures
        text = f"repeats {m.rep:.2f} · stays {m.lam:.2f} · repeat length {m.length:.1f} beats"
        if rec.period is not None:
            text += f" · repeats every {rec.period} beats"
        text += " (fixed)"
        longest = self._longest(emb, tid)
        if longest is not None:
            beats, a, b, chosen = longest
            text += (f" · longest return: {beats} beats at <a href='{a}'>{_fmt_time(a)}</a> come back at "
                     f"<a href='{b}'>{_fmt_time(b)}</a>" + (" (chord options)" if chosen else ""))
        _space, source = self.finder.space(tid, source=True)
        if source:
            text += f" · the portrait's chords are measured in '{source}'"
        self.rec_info.setText(text)

    def _draw_matrix(self) -> None:
        """The self-similarity or the recurrence plot, as chosen."""
        emb, tid = self.state.embedding, self.track
        if self._ssm is None or emb is None or tid < 0:
            return
        recurrence = self.matrix.currentData() == "recurrence"
        title, tip = REC_TITLE if recurrence else SSM_TITLE
        self.ssm_plot.getPlotItem().setTitle(title, **TITLE)      # `_title` has made it shrink already
        self.ssm_plot.getPlotItem().setToolTip(tip)
        self.ssm_bar.setVisible(not recurrence)
        self.ssm_img.setVisible(not recurrence)
        self.rec_img.setVisible(recurrence)
        self.return_line.setVisible(recurrence)
        self.outlines.setVisible(recurrence)
        self.chords_button.setVisible(recurrence)
        if not recurrence:
            img, levels = self._ssm
            self.ssm_img.setImage(img, levels=levels)
            set_levels(self.ssm_bar, *levels)
            self.ssm_img.setRect(0, 0, self.duration, self.duration)
            return
        rec = self.recurrence
        if rec is None:
            self.rec_img.clear()
            self.return_line.setData([], [])
            self.outlines.setData([], [])
            return
        self.rec_img.setImage(self.recurrence_image(emb, tid), levels=(0, 255))
        self.rec_img.setRect(0, 0, self.duration, self.duration)
        sl = emb.rows(tid)
        t, end = emb.times[sl], emb.times[sl] + emb.durations[sl]

        def segments(spans):
            xs, ys = [], []
            for a0, a1, b0, b1 in spans:
                x0, x1, y0, y1 = float(t[a0]), float(end[a1 - 1]), float(t[b0]), float(end[b1 - 1])
                xs += [x0, x1, np.nan, y0, y1, np.nan]
                ys += [y0, y1, np.nan, x0, x1, np.nan]
            return xs, ys

        bands = self._bands()
        self.outlines.setData(*segments([(b.a0, b.a1, b.b0, b.b1) for b in bands[1:]]))
        if bands:
            b = bands[0]
            self.return_line.setData(*segments([(b.a0, b.a1, b.b0, b.b1)]))
        elif rec.longest is not None and (self.returns is None or self.finder.options.show == "off"):
            ret, start = rec.longest, sl.start
            first, second = rec.rows[ret.first] - start, rec.rows[ret.second] - start
            last1, last2 = rec.rows[ret.first + ret.beats - 1] - start, rec.rows[ret.second + ret.beats - 1] - start
            self.return_line.setData(*segments([(first, last1 + 1, second, last2 + 1)]))
        else:
            self.return_line.setData([], [])

    def recurrence_image(self, emb, tid: int) -> np.ndarray:
        """(bins, bins, 4) uint8 the recurrence plot on the panel's time grid (first axis across): each
        recurrent point in the colour of its column's part (white for none), grey where the chord options
        drop it as a held sound, transparent elsewhere. The plot at the options' threshold once found,
        else the fixed one."""
        a = self.returns
        if a is not None and a.r is not None and a.rows is not None:
            matrix, rows, held = a.r, a.rows, a.held
        else:
            matrix, rows, held = self.recurrence.matrix, self.recurrence.rows, None
        sl = emb.rows(tid)
        times = emb.times[sl]
        idx, _ = time_grid(times, self.duration, GRID_BINS)
        audible = np.full(len(times), -1)
        audible[rows - sl.start] = np.arange(len(rows))
        at = audible[idx]
        ok = at >= 0
        cells = np.ix_(np.maximum(at, 0), np.maximum(at, 0))
        hit = matrix[cells] & ok[:, None] & ok[None, :]
        labels = self._labels[idx] if len(self._labels) == len(times) else np.full(len(idx), -1)
        colors = form_rgba(labels)
        colors[labels < 0] = WHITE
        col8 = (colors * 255).astype(np.uint8)
        img = np.where(hit[:, :, None], col8[:, None, :], np.uint8(0))
        if held is not None:
            img[held[cells] & hit] = HELD_RGBA
        return img

    def return_at(self, x: float, y: float):
        """The outlined return under (x, y) seconds (a band, the longest first), or None."""
        emb, tid = self.state.embedding, self.track
        bands = self._bands()
        if emb is None or tid < 0 or not bands:
            return None
        t = emb.times[emb.rows(tid)]
        i, j = (int(np.clip(np.searchsorted(t, v, side="right") - 1, 0, len(t) - 1)) for v in (x, y))
        for b in bands:
            for p, q in ((i, j), (j, i)):
                if b.a0 <= p < b.a1 and b.b0 - NEAR_BEATS <= q < b.b1 + NEAR_BEATS \
                        and abs((q - b.b0) - (p - b.a0)) <= NEAR_BEATS:
                    return b
        return None

    def _hover_matrix(self, scene_pos) -> None:
        if self.matrix.currentData() != "recurrence" or not self.ssm_plot.sceneBoundingRect().contains(scene_pos):
            return
        at = self.ssm_plot.plotItem.vb.mapSceneToView(scene_pos)
        b = self.return_at(at.x(), at.y())
        if b is None:
            QToolTip.hideText()
            return
        t = self.state.embedding.times[self.state.embedding.rows(self.track)]
        text = f"{b.beats} beats at {_fmt_time(float(t[b.a0]))} come back at {_fmt_time(float(t[b.b0]))}"
        view = self.ssm_plot
        QToolTip.showText(view.mapToGlobal(view.mapFromScene(scene_pos)), text, view)

    def _move_playhead(self, seconds: float) -> None:
        here = self.track >= 0 and self.track == self.state.current_track
        for line in self.playheads + [self.cross_v, self.cross_h]:
            line.setVisible(here)
            line.setValue(seconds)

    # --- interaction ------------------------------------------------------------------

    def _seek(self, seconds: float) -> None:
        if self.track >= 0:
            self.state.request_seek(self.track, float(np.clip(seconds, 0, max(self.duration - 0.1, 0))))

    def _click(self, plot: pg.PlotItem, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not plot.sceneBoundingRect().contains(event.scenePos()):
            return
        self._seek(plot.vb.mapSceneToView(event.scenePos()).x())

    def _click_strips(self, event) -> None:
        if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier and event.button() == Qt.MouseButton.LeftButton
                and self.form_plot.sceneBoundingRect().contains(event.scenePos())):
            self._pick_part(self.form_plot.vb.mapSceneToView(event.scenePos()).x())
            return
        for p in (self.state_plot, self.form_plot, self.nov_plot):
            if p.sceneBoundingRect().contains(event.scenePos()):
                self._click(p, event)
                return

    def _part_at(self, seconds: float) -> int:
        emb = self.state.embedding
        if self.structure is None or emb is None or self.track < 0:
            return -1
        return part_at(self.structure, emb.times[emb.rows(self.track)], seconds)

    def _hover_strips(self, scene_pos) -> None:
        emb = self.state.embedding
        if emb is None or self.track < 0 or self.structure is None:
            return
        text = ""
        if self.form_plot.sceneBoundingRect().contains(scene_pos):
            i = self._part_at(self.form_plot.vb.mapSceneToView(scene_pos).x())
            if i >= 0:
                rows = emb.rows(self.track)
                text = describe_part(self.structure, emb.times[rows], emb.durations[rows], i)
                if self._picked is not None:
                    text += f" · Shift+click to put it on the decks beside part {self.structure.parts[self._picked].label}"
        self._show_form(emb, self.track, text)

    def _pick_part(self, seconds: float) -> None:
        """Shift+click on the form: the first part is remembered, the second puts both on the decks."""
        i = self._part_at(seconds)
        if i < 0:
            return
        if self._picked is None or self._picked == i:
            self._picked = i
            self.form_info.setText(f"part {self.structure.parts[i].label} picked: Shift+click another part to "
                                   "put both on the decks")
            return
        emb = self.state.embedding
        rows = emb.rows(self.track)
        cues = [part_bounds(self.structure, emb.times[rows], emb.durations[rows], j)[0] for j in (self._picked, i)]
        self._picked = None
        self.state.send_to_decks([DeckSpec(self.track, c) for c in cues], replace=True)
