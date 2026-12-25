"""The Portraits panel: the focused song in a picture, or the songs of the space as a herbarium.

The pictures (`pictures`):

- a portrait (`analysis.portrait`) draws a song round a circle, seven measures in their own visual channels. Of a song whose
  instruments were separated there is a second one, of who leads in it (`analysis.lead_portrait`), chosen by *Portrait of*;
- a rhythm wheel (`analysis.rhythm_wheel`) folds the song on groups of beats (as many as its rhythm takes to come round, or as
  chosen), one ring a group, each step as bright as the drums hit there;
- a tapestry (`analysis.tapestry`) weaves its beats in rows, by parts or in sequence, coloured by one or more measures;
- a key path (`analysis.key_path`) draws its harmony as a line inside the circle of fifths.

The herbarium lays out the songs of the space (all, the checked ones, an artist or an album) as a grid of small pictures, in an
order (`herbarium`), so songs, albums and artists compare at a glance. Every picture of a space is drawn on the same scale (the
space's 5th and 95th percentiles), so a quiet song looks quiet next to a loud one.

A click on a beat plays it, a double-click plays on from there (as in the 3D view); on the portrait's rings, a click plays the
part or the phrase, and it alone; the playhead is marked while the song plays. Repeats are drawn as chords once worked out (by the
application's `ChordFinder`, in the background, at the chord options shared with the Song panel). In a context space they are
measured in its source space: a context space places each beat by the states of the ±w beats around it, so its returns are
sections coming back (which the rim shows), not passages played again. Herbarium: a click focuses a song, a double-click plays it.

While a walk plays with the Walks panel's *Follow the walk* on, the picture is of the walk's song instead
(`AppState.viewed_song`), its playhead where the walk is in it.

The panel puts together what is made apart: the options (`picture_options`, `herbarium`), what a picture draws (`picture_data`)
and the pictures, which can put any song in any number of views.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QMessageBox, QStackedWidget, QVBoxLayout, QWidget

from .herbarium import HerbariumOptions, SongOrder
from .picture_data import PictureData
from .picture_options import ImageOptions, OptionsRow, PictureOptions, ViewOptions
from .pictures import pictures_of
from .portrait_view import HerbariumView
from .state import AppState


class PortraitsPanel(QWidget):
    def __init__(self, state: AppState, jobs=None, parent=None):
        super().__init__(parent)
        self.state = state
        self.track = -1                             # the song shown
        self.data = PictureData(state)
        self.choice, self.options = ViewOptions(), PictureOptions()
        self.image, self.songs = ImageOptions(state.chords), HerbariumOptions(state)
        self.row = OptionsRow(self.choice, *self.options.groups, self.image, self.songs)
        self.pictures = pictures_of(self.data, self.options)
        self.order = SongOrder(self.data, jobs, self._refill)
        self._filled = ""                           # the picture the herbarium was filled with ("": to be filled again)

        self.views = {name: picture.view() for name, picture in self.pictures.items()}
        self.herbarium = HerbariumView()
        self.stack = QStackedWidget()
        for view in (*self.views.values(), self.herbarium):
            self.stack.addWidget(view)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.row)
        layout.addWidget(self.stack, 1)

        self.choice.changed.connect(self._show)
        self.options.fold.changed.connect(self._fit_turn)
        self.songs.changed.connect(self._refill)
        self.image.save.clicked.connect(self._save)
        for name, picture in self.pictures.items():
            picture.changed.connect(partial(self._redrawn, name))
        for view in self.views.values():
            view.set_legend(self.image.legend.isChecked())
            self.image.legend.toggled.connect(view.set_legend)
            view.beatClicked.connect(lambda tid, t, d: state.request_excerpts([(tid, t, t + d)]))
            view.beatDoubleClicked.connect(state.request_seek)
        self.herbarium.songClicked.connect(state.set_focus)
        self.herbarium.songDoubleClicked.connect(lambda tid: state.request_seek(tid, 0.0))
        state.embeddingChanged.connect(lambda _e: self._on_space())
        for signal in (state.focusChanged, state.followChanged, state.shownChanged):
            signal.connect(lambda _x: self._choose())
        state.libraryChanged.connect(self._refill)
        state.currentTrackChanged.connect(lambda _t: self._mark())
        state.positionChanged.connect(lambda _s: self._move_playhead())
        self._on_space()

    # --- what is shown ---

    def _on_space(self) -> None:
        self._filled = ""
        self.track = self.state.viewed_song()
        self._show()

    def _choose(self) -> None:
        """Another song may be the one to show."""
        track = self.state.viewed_song()
        if track != self.track:
            self.track = track
            self._show()

    def _show(self) -> None:
        """The picture chosen, of the song or of every song, with the options that belong to it."""
        shown, small = self.choice.picture(), self.choice.small()
        self.row.refresh(shown, small)
        self._fit_turn()
        for name, view in self.views.items():
            if name == shown and not small:
                self.pictures[name].put(view, self.track)
            else:
                self.pictures[name].forget(view)
        self.pictures["tapestry"].offer(self.track if shown == "tapestry" and not small else -1)
        self.stack.setCurrentWidget(self.herbarium if small else self.views[shown])
        if small and self._filled != shown:
            self._refill()
        self._mark()

    def _fit_turn(self) -> None:
        """Turn goes once round the group of the song shown."""
        fold = self.options.fold
        if self.choice.picture() in fold.pictures:
            wheel = self.data.wheel(self.track, fold.group(), fold.turn())
            if wheel is not None:
                fold.fit(wheel.group)

    def _mark(self) -> None:
        self.herbarium.set_marks(self.track, self.state.current_track)
        self._move_playhead()

    def _move_playhead(self) -> None:
        playing = self.state.current_track
        at = self.state.position if playing >= 0 and playing == self.track else None
        for view in self.views.values():
            view.set_playhead(at)

    # --- the herbarium ---

    def _redrawn(self, name: str) -> None:
        """The small drawings of a picture are other ones."""
        if name == self.choice.small_picture():
            self._refill()

    def _refill(self) -> None:
        """Draw the herbarium again, now or when it is next shown."""
        if not self.choice.small():
            self._filled = ""
            return
        self._filled = self.choice.picture()
        ids = self.order.songs(self.songs.chooser.pool_ids(), self.songs.order.currentData() or "artist")
        make, paint = self.pictures[self._filled].thumbnail()
        self.herbarium.set_songs([(t, self.state.label(t)) for t in ids], make, self.songs.size.value(), paint)
        self._mark()

    # --- the image ---

    def _save(self) -> None:
        picture, view = self.pictures[self.choice.picture()], self.views[self.choice.picture()]
        if view.drawn is None:
            return
        name = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in self.state.label(self.track)).strip()
        name = f"{name} {picture.file}".strip() if name else "portrait"
        start = str(Path(QSettings().value("portraits/dir", str(Path.home()))) / f"{name}.png")
        path, _ = QFileDialog.getSaveFileName(self, f"Save {picture.name}", start, "PNG image (*.png);;SVG drawing (*.svg)")
        if not path:
            return
        if not path.lower().endswith((".png", ".svg", ".jpg", ".jpeg")):
            path += ".png"
        try:
            view.save(path)
        except OSError as exc:
            QMessageBox.warning(self, "Save portrait", str(exc))
            return
        QSettings().setValue("portraits/dir", str(Path(path).parent))
