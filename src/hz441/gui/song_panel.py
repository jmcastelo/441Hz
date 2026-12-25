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

The matrix (`song_matrix`) shows the song's **self-similarity** (how alike every two moments sound),
**what comes back** of each of its separated parts (`analysis.comes_back`) and of its tune, those that
are ticked (`part_ticks`), or its **recurrence plot** (`analysis.recurrence`: the pairs of audible beats nearer
than the song's own threshold, 5 % of the pairs), each recurrent point in the colour of the part its column's beat
belongs to (the form strip's colours; white for a beat in no part), the brighter the more of the pairs in
it recur where it has room for several: loops draw diagonal lines, held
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
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget

from ..analysis.comes_back import BEATS, TUNE, song_returns, song_tune
from ..analysis.form import FORM_LABELS, FORM_MEASURES
from ..analysis.recurrence import MAX_BEATS, MIN_BEATS, pairs, song_rqa
from ..analysis.similarity import novelty, pool, section_boundaries, self_similarity, time_grid
from ..analysis.structure import track_structure
from ..audition import DeckSpec
from ..features.part_notes import GROUPS, unread
from .chord_options import ChordForm, ChordsButton
from .controls import choice
from .form_strip import describe_part, draw_form, part_at, part_bounds
from .part_ticks import PartTicks
from .persist import remember
from .plot_style import frame, limit
from .song_matrix import BACKGROUND, GRID_BINS, PLAYHEAD, SongMatrix, set_title
from .song_squares import Beats, RecurrenceSquare, ReturnsSquare, clock, part_colours
from .space_view import SILENT_RGBA
from .state import AppState

MAX_SEGMENTS = 2000   # longer recordings are pooled before the self-similarity matrix
FOLLOW_RECURRENCE = 2000   # audible beats above which a song followed in a walk gets no recurrence (0.14 s)
BOUNDARY = pg.mkPen("#f5a623", width=1, style=Qt.PenStyle.DashLine)
MARGINS = (2, 2, 14, 2)    # room around the time plots, so the last tick number is not cut
MATRICES = {"similarity": "Self-similarity", "recurrence": "Recurrence", "returns": "What comes back"}
NOT_SEPARATED = "not separated into parts yet (Music → Separate into parts…)"
NOT_READ = "the notes of its parts have not been read yet (it is done in the background, once)"
TOO_LITTLE = "its parts play too little"
SKIPPED = "not worked out while following a walk (a long song); click the song to see it"


def _plot(widget: pg.GraphicsLayoutWidget, row: int, label: str) -> pg.PlotItem:
    p = widget.addPlot(row=row, col=0)
    p.setMenuEnabled(False)
    p.hideButtons()
    p.getAxis("left").setWidth(48)
    p.setLabel("left", label)
    p.setMouseEnabled(x=True, y=False)
    frame(p)
    return p


def _grey(tip: str = "") -> QLabel:
    text = QLabel()
    text.setStyleSheet("color: gray;")
    text.setToolTip(tip)
    return text


class SongPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.track = -1
        self.duration = 0.0

        self.returns = None                   # the chord finder's answer for the song (`chord_finder.Answer`)
        self.recurrence = None                # the song's (`analysis.recurrence.Recurrence`), or None
        self._rqa_skipped = False             # not worked out: a long song followed in a walk
        self._ssm = None                      # (image, levels) of the self-similarity
        self._labels = np.zeros(0, int)       # each beat's part letter (A = 0; −1: none)
        self._parts: tuple | None = None      # (the song, what comes back of its parts and its tune or None, who leads)

        lines = self._make_lines()
        self.square = SongMatrix()
        self._make_strips()
        splitter = QSplitter()
        splitter.addWidget(self.square)
        splitter.addWidget(self.strips)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        remember(splitter, "song/splitter")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        for line in lines:
            layout.addLayout(line)
        layout.addWidget(self.ticks)
        layout.addWidget(splitter, 1)
        self._connect()
        self._show_controls()

    def _make_lines(self) -> tuple[QHBoxLayout, QHBoxLayout]:
        """The controls and the texts over the pictures."""
        self.title = QLabel("No song")
        self.title.setStyleSheet("font-weight: bold;")
        self.kernel = QDoubleSpinBox(prefix="Section scale: ", suffix=" s", minimum=2, maximum=60, value=10,
                                     decimals=0, singleStep=2)
        self.kernel.setToolTip("Width of the novelty kernel: how long a passage must be to count as a section")
        remember(self.kernel, "song/section_scale")
        self.info = _grey()
        self.form_info = _grey("The song's form in the current space (its labelled parts in order) and its form "
                               "measures:\nrepetition: the share of its 16-beat stretches that come back "
                               "elsewhere in it (a sound that stays counts too);\nsounds used: how many sound "
                               "states it uses (equally used ones that would be as varied);\nparts a minute: "
                               "how often it changes section")
        self.matrix = choice(MATRICES, "The matrix: how alike every two moments sound (self-similarity), where the "
                             "song comes back (its recurrence plot: loops as diagonal lines, held sounds as "
                             "blocks), or where each of its separated parts plays the same again (what comes back)",
                             "song/matrix")
        self.finder = self.state.chords           # the chord options and returns, shared with the portrait
        self.chord_form = ChordForm(self.finder)
        self.chords_button = ChordsButton(self.chord_form)
        self.chords_button.setToolTip("How the returns outlined in the recurrence plot are found and drawn, the "
                                      "same options as the portrait's chords (a change here changes both): the "
                                      "threshold, held sounds, gaps, lengths, the lag between repeats, how many")
        self.rec_info = _grey("How the song returns, in the current space (its recurrence plot):\nrepeats: "
                              "the share of its recurrences on diagonal lines outside blocks (loops, riffs);"
                              "\nstays: the share on vertical lines (held chords, drones);\nrepeat length: "
                              "the mean diagonal line, in beats;\nrepeats every: the lag at which it comes "
                              "back most (often a bar's multiple);\nlongest return: the longest passage "
                              "played again, counted up to where its copy begins (click a time to play it)")
        self.rec_info.setTextFormat(Qt.TextFormat.RichText)
        self.ticks = PartTicks("{name}: {share} % of what is played comes back.\n"
                               f"Of its passages of {BEATS} beats, so many are played again somewhere else in the song.",
                               "song/returns_parts")
        first, second = QHBoxLayout(), QHBoxLayout()
        for w in (self.title, self.kernel, self.form_info):
            first.addWidget(w)
        first.addStretch(1)
        first.addWidget(self.info)
        for w in (self.matrix, self.chords_button, self.rec_info):
            second.addWidget(w)
        second.addStretch(1)
        return first, second

    def _make_strips(self) -> None:
        """The strips along time: the sound states, the form and the novelty."""
        self.strips = pg.GraphicsLayoutWidget()
        self.strips.setBackground(BACKGROUND)
        self.strips.ci.setContentsMargins(*MARGINS)
        self.state_plot = _plot(self.strips, 0, "state")
        self.state_img = pg.ImageItem()
        self.state_plot.addItem(self.state_img)
        self.state_plot.getAxis("left").setTicks([[]])
        set_title(self.state_plot, "Sound states over time",
                  "The sound state of every moment, in the state colours of the current space (grey: "
                  "silence).\nDashed lines: section boundaries. Click to play from that moment.")
        self.form_plot = _plot(self.strips, 1, "form")
        set_title(self.form_plot, "Form: parts that come back",
                  "The song's labelled parts: the same letter where it sounds alike (A B A B C B).\n"
                  "Each begins at the start of a bar; the form is the same in every space.\nHover to name a part; click to "
                  "play from that moment; Shift+click two parts to put them on the Audition decks.")
        self.form_items: list = []
        self.structure = None
        self._picked: int | None = None           # a part Shift+clicked, waiting for a second
        self.nov_plot = _plot(self.strips, 2, "novelty")
        self.nov_plot.setLabel("bottom", "time (s)")
        self.nov_curve = self.nov_plot.plot(pen=pg.mkPen("#3dd6d0", width=1.5))
        set_title(self.nov_plot, "Novelty: how much the sound changes",
                  "High where the song turns into something different (measured on the self-similarity "
                  "at the section scale).\nThe strongest peaks become section boundaries (dashed lines). "
                  "Click to play from that moment.")
        for row, stretch in enumerate((1, 1, 3)):
            self.strips.ci.layout.setRowStretchFactor(row, stretch)
        self.playheads = []
        for p in (self.state_plot, self.form_plot, self.nov_plot):
            if p is not self.state_plot:
                p.setXLink(self.state_plot)
            line = pg.InfiniteLine(angle=90, pen=PLAYHEAD)
            p.addItem(line)
            self.playheads.append(line)
        self.boundary_lines: list[tuple[pg.PlotItem, pg.InfiniteLine]] = []

    def _connect(self) -> None:
        self.kernel.valueChanged.connect(lambda _v: self._analyse())
        self.matrix.currentIndexChanged.connect(lambda _i: self._draw_matrix())
        self.ticks.changed.connect(self._draw_matrix)
        self.rec_info.linkActivated.connect(lambda href: self._seek(float(href)))
        self.square.pointed.connect(self._seek)
        self.strips.scene().sigMouseClicked.connect(self._click_strips)
        self.strips.scene().sigMouseMoved.connect(self._hover_strips)
        self.finder.answered.connect(self._on_answered)
        self.finder.optionsChanged.connect(lambda _new, _old: self._ask_returns())
        state = self.state
        state.embeddingChanged.connect(self._space_changed)
        state.stateColorsChanged.connect(lambda: self._choose_track(force=True))
        state.focusChanged.connect(lambda _t: self._choose_track())
        state.followChanged.connect(lambda _t: self._choose_track())
        state.currentTrackChanged.connect(lambda _t: self._move_playhead(self.state.position))
        state.shownChanged.connect(lambda _ids: self._choose_track())
        state.positionChanged.connect(self._move_playhead)
        state.partsChanged.connect(self._parts_changed)
        state.partNotesRead.connect(self._parts_changed)

    # --- which song -------------------------------------------------------------------

    def _space_changed(self, _emb) -> None:
        self._parts = None                    # (the songs may have been analysed again)
        self._choose_track(force=True)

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
            self.square.clear_pictures()
            self.state_img.clear()
            self.ticks.show_parts({})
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
        self.square.set_duration(self.duration)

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
            self.rec_info.setText(f"recurrence: {SKIPPED}")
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
            text += (f" · longest return: {beats} beats at <a href='{a}'>{clock(a)}</a> come back at "
                     f"<a href='{b}'>{clock(b)}</a>" + (" (chord options)" if chosen else ""))
        _space, source = self.finder.space(tid, source=True)
        if source:
            text += f" · the portrait's chords are measured in '{source}'"
        self.rec_info.setText(text)

    # --- the matrix ---

    def _beats(self) -> Beats:
        emb = self.state.embedding
        rows = emb.rows(self.track)
        return Beats(emb.times[rows], emb.times[rows] + emb.durations[rows], self.duration)

    def _show_controls(self) -> None:
        """The controls of the picture chosen."""
        self.chords_button.setVisible(self.matrix.currentData() == "recurrence")
        self.ticks.setVisible(self.matrix.currentData() == "returns")

    def _draw_matrix(self) -> None:
        """The picture chosen: the self-similarity, the recurrence plot or what comes back."""
        chosen = self.matrix.currentData()
        self._show_controls()
        if self._ssm is None or self.state.embedding is None or self.track < 0:
            return
        self.square.choose(chosen)
        if chosen == "similarity":
            self.square.similarity.draw(*self._ssm, self.duration)
        elif chosen == "recurrence":
            self._draw_recurrence()
        else:
            self._draw_returns()

    def _draw_recurrence(self) -> None:
        """The recurrence plot at the chord options' threshold once the finder has answered, else the fixed one."""
        rec, a = self.recurrence, self.returns
        if rec is None:
            self.square.recurrence.clear()
            return
        start = self.state.embedding.rows(self.track).start
        if a is not None and a.r is not None and a.rows is not None:
            matrix, rows, held = a.r, a.rows, a.held
        else:
            matrix, rows, held = rec.matrix, rec.rows, None
        longest = None
        if rec.longest is not None and (a is None or self.finder.options.show == "off"):
            ret = rec.longest
            first, second = rec.rows[ret.first] - start, rec.rows[ret.second] - start
            last1, last2 = rec.rows[ret.first + ret.beats - 1] - start, rec.rows[ret.second + ret.beats - 1] - start
            longest = (first, last1 + 1, second, last2 + 1)
        dropped = None if held is None else pairs(matrix & held, rows - start)
        square = RecurrenceSquare(self._beats(), pairs(matrix if held is None else matrix & ~held, rows - start),
                                  part_colours(self._labels), dropped)
        self.square.recurrence.draw(square, self._bands(), longest)

    def _draw_returns(self) -> None:
        """What comes back of the parts that are ticked, worked out when it is first asked for."""
        if self._rqa_skipped:
            self.square.returns.clear()
            self.ticks.show_parts({}, SKIPPED)
            return
        beats, tid, project = self._beats(), self.track, self.state.project
        if self._parts is None or self._parts[0] != tid:
            song = project.parts, tid, project.cfg, beats.times, beats.ends - beats.times
            try:
                found, tune = song_returns(*song), song_tune(*song)
            except (OSError, ValueError):       # removed meanwhile, or damaged
                found = tune = None
            if found and tune is not None:
                found[TUNE] = tune[0]
            self._parts = tid, found, tune and tune[1]
            why = "" if found else self._why_no_parts() if found is None else TOO_LITTLE
            self.ticks.show_parts({name: r.share for name, r in (found or {}).items()}, why)
        _tid, found, lead = self._parts
        self.square.returns.draw(ReturnsSquare(beats, {name: found[name] for name in self.ticks.ticked()} if found else {}, lead))

    def _why_no_parts(self) -> str:
        project = self.state.project
        if not project.parts.exists(self.track):
            return NOT_SEPARATED
        return NOT_READ if unread(project.parts, project.store, [self.track], GROUPS) else TOO_LITTLE

    def _parts_changed(self) -> None:
        """Songs were separated, or their notes read."""
        self._parts = None
        if self.matrix.currentData() == "returns":
            self._draw_matrix()

    def _move_playhead(self, seconds: float) -> None:
        here = self.track >= 0 and self.track == self.state.current_track
        for line in self.playheads:
            line.setVisible(here)
            line.setValue(seconds)
        self.square.move_playhead(seconds, here)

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
