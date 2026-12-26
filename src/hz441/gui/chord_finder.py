"""Chords found once for every panel: the chord options shared by the portrait and the Song panel, the
songs' kept distances, and what was found, worked out in one background thread.

The **options** (`analysis.chords.ChordOptions`) are the application's, not a panel's: each panel's
form (`chord_options.ChordForm`) proposes its edits here (`propose`), the finder applies them a pause
after the last one (so that dragging a spin box queues no work) and every form follows
(`optionsChanged`). They are remembered under `chords/…`.

A panel asks for a song's chords with `answer(track, source, matrix)`: the answer at the current
options when it is kept, else None, and the finder works it out and signals `answered(key)`.
`source` measures a context space's chords in its source space (the portrait: passages played again,
which a context space blurs into sections); the Song panel measures them in the space it draws. In any
other space both ask for the same song in the same space, so one answer serves both. `matrix` also
keeps the recurrence plot at the options' threshold and its held cells, for the Song panel to draw.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, QSettings, QTimer, Signal

from ..analysis import chords as C
from ..analysis import recurrence as R

KEY = "chords/"                # the options' settings
PAUSE_MS = 150                 # after an edit, before the options apply
DISTANCES_KEPT = 6             # songs whose beat-to-beat distances are kept
ANSWERS_KEPT = 64              # songs whose chords are kept
MATRICES_KEPT = 3              # … and whose recurrence plots


@dataclass
class Answer:
    """A song's chords at some options, in some space."""
    found: C.Found
    source: str                # the space measured, when not the current one ("" otherwise)
    period: int | None         # the song's repeat period (M28's, at 5 %)
    detection: C.ChordOptions  # the options the chords depend on
    rows: np.ndarray | None    # the audible beats' rows (None: the song was not measured)
    start: int = 0             # the song's first row
    r: np.ndarray | None = None      # with `matrix`: the recurrence plot at the options' threshold
    held: np.ndarray | None = None   # … and the recurrences dropped as held sounds


def saved_options() -> C.ChordOptions:
    """The options as last remembered (the defaults for those never set)."""
    s, d = QSettings(), C.ChordOptions()
    out = {}
    for name in ("show", "rate", "held", "gap", "line", "shortest", "lag", "tolerance", "most", "lighten",
                 "opacity"):
        v = s.value(KEY + name)
        default = getattr(d, name)
        if v is None:
            out[name] = default
            continue
        try:
            if name in ("rate", "lighten", "opacity"):
                out[name] = int(v) / 100                  # the forms' spin boxes keep percentages
            elif isinstance(default, int):
                out[name] = int(v)
            else:
                out[name] = str(v)
        except (TypeError, ValueError):
            out[name] = default
    return C.ChordOptions(**out).valid()


class _Relay(QObject):
    done = Signal(object, object)               # (job, Answer)


class ChordFinder(QObject):
    optionsChanged = Signal(object, object)     # (new, old) ChordOptions
    answered = Signal(object)                   # the key of a song whose answer is ready

    def __init__(self, state):
        super().__init__(state)
        self.state = state
        self.options = saved_options()
        self._proposed: C.ChordOptions | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(PAUSE_MS)
        self._timer.timeout.connect(self._apply)
        self._distances: dict[tuple, tuple] = {}     # key → (SongDistances or None, period); the worker writes
        self._lock = threading.Lock()                # … under this lock, so the next job finds them
        self._answers: dict[tuple, Answer] = {}
        self._matrices: list[tuple] = []             # keys whose answers keep their plot, oldest first
        self._pending: set[tuple] = set()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chords")
        self._relay = _Relay(self)
        self._relay.done.connect(self._done)
        state.embeddingChanged.connect(lambda _e: self.clear())

    # --- options ---

    def propose(self, options: C.ChordOptions) -> None:
        """A form's edit: applied a pause after the last one."""
        self._proposed = options.valid()
        self._timer.start()

    def set_options(self, options: C.ChordOptions) -> None:
        """Apply at once (remembered); the answers found at other detection options are dropped."""
        self._timer.stop()
        self._proposed = options.valid()
        self._apply()

    def _apply(self) -> None:
        new, self._proposed = self._proposed, None
        if new is None or new == self.options:
            return
        old, self.options = self.options, new
        s = QSettings()
        for name, v in vars(new).items():
            s.setValue(KEY + name, round(v * 100) if name in ("rate", "lighten", "opacity") else v)
        if new.detection() != old.detection():
            self._answers.clear()
            self._matrices.clear()
        self.optionsChanged.emit(new, old)

    # --- songs ---

    def space(self, track_id: int, source: bool = True):
        """(space, its name when not the current one) a song's chords are measured in: with `source`, a
        context space's source (the same beats, placed by their own sound); else the current space."""
        emb = self.state.embedding
        if not source or emb is None:
            return emb, ""
        info = self.state.project.space_info(emb.name, self.state.sel)
        name = (info.get("context") or {}).get("source")
        if name and name in self.state.space_names():
            try:
                src = self.state.get_embedding(name)
            except Exception:  # noqa: BLE001 - an unreadable source: the context space itself
                return emb, ""
            if track_id in src and src.rows(track_id).stop - src.rows(track_id).start == \
                    emb.rows(track_id).stop - emb.rows(track_id).start:
                return src, name
        return emb, ""

    def key(self, track_id: int, source: bool = True) -> tuple:
        space, _ = self.space(track_id, source)
        return (id(space), int(track_id))

    def answer(self, track_id: int, source: bool = True, matrix: bool = False) -> Answer | None:
        """The song's chords at the current options, when kept; else None, and they are worked out."""
        emb = self.state.embedding
        if emb is None or track_id < 0 or track_id not in emb:
            return None
        space, name = self.space(track_id, source)
        key = (id(space), int(track_id))
        opts = self.options
        a = self._answers.get(key)
        if a is not None and a.detection == opts.detection() and (not matrix or a.r is not None or a.rows is None):
            self._answers[key] = self._answers.pop(key)        # most recent last
            if matrix and key in self._matrices:
                self._matrices.remove(key)
                self._matrices.append(key)
            return a
        job = (key, opts.detection(), matrix)
        if job in self._pending:
            return None
        self._pending.add(job)
        relay = self._relay

        def work():
            try:
                with self._lock:
                    kept = self._distances.get(key)
                if kept is not None:
                    sd, period = kept
                else:
                    sd = C.song_distances(space, int(track_id))
                    period = R.repeat_period(R.threshold(sd.d)[0]) if sd is not None else None
                    self._keep(key, (sd, period))
                found = C.find(sd, opts, period)
                r = held = None
                if matrix and sd is not None:
                    r, _ = R.threshold(sd.d, opts.rate)
                    held = C.held_cells(r, opts.held)
                ans = Answer(found=found, source=name, period=period, detection=opts.detection(),
                             rows=None if sd is None else sd.rows, start=0 if sd is None else sd.start,
                             r=r, held=held)
            except Exception:  # noqa: BLE001 - a song the recurrence cannot measure: no chords
                self._keep(key, (None, None))
                ans = Answer(C.Found([], 0, 0.0, None), name, None, opts.detection(), None)
            relay.done.emit((key, opts.detection(), matrix), ans)

        self._pool.submit(work)
        return None

    def _keep(self, key: tuple, kept: tuple) -> None:
        with self._lock:
            self._distances.pop(key, None)
            self._distances[key] = kept
            while len(self._distances) > DISTANCES_KEPT:
                self._distances.pop(next(iter(self._distances)))

    def period(self, track_id: int, source: bool = True) -> int | None:
        """The song's repeat period, once worked out, else None."""
        with self._lock:
            kept = self._distances.get(self.key(track_id, source))
        return None if kept is None else kept[1]

    def measured(self, track_id: int, source: bool = True) -> bool:
        """Whether the song's distances (and repeat period) have been worked out and are kept."""
        key = self.key(track_id, source)
        with self._lock:
            return key in self._distances

    def _done(self, job, ans: Answer) -> None:
        key, detection, matrix = job
        self._pending.discard(job)
        if detection != self.options.detection():
            return                                  # found at options since changed: a newer job follows
        old = self._answers.get(key)
        if old is not None and old.detection == detection and old.r is not None and ans.r is None:
            ans.r, ans.held = old.r, old.held       # keep a plot already there
        self._answers.pop(key, None)
        self._answers[key] = ans
        while len(self._answers) > ANSWERS_KEPT:
            self._answers.pop(next(iter(self._answers)))
        if ans.r is not None:
            if key in self._matrices:
                self._matrices.remove(key)
            self._matrices.append(key)
            while len(self._matrices) > MATRICES_KEPT:
                gone = self._matrices.pop(0)
                if gone in self._answers:
                    self._answers[gone].r = self._answers[gone].held = None
        self.answered.emit(key)

    def clear(self) -> None:
        """Forget everything found (another space; its objects may be new)."""
        with self._lock:
            self._distances.clear()
        self._answers.clear()
        self._matrices.clear()
        self._pending.clear()

    def shutdown(self) -> None:
        """At quit: a song still being worked out is told to nobody, as the views may be gone."""
        self.blockSignals(True)
        self._pool.shutdown(wait=False, cancel_futures=True)
