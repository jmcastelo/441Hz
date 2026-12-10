"""The space and the songs a voice draws from (the Shadow and Walks panels): two combo boxes.

*Space*: the toolbar's (followed as it changes) or a chosen one of the selection. *Songs*: all songs
of the space, the checked ones, an artist or an album (as the 3D view's cloud). The choices are kept
in the settings under the given group. `changed` is emitted when the user picks something else, and
when what a choice stands for changes (the toolbar's space, the selection, the checked songs).
"""

from __future__ import annotations

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtWidgets import QComboBox

from .state import AppState


class SpacePool(QObject):
    changed = Signal()

    def __init__(self, state: AppState, group: str, what: str, parent=None):
        """`what`: how tooltips name what is drawn ("the shadow", "the walk")."""
        super().__init__(parent)
        self.state, self.group = state, group
        self._groups: dict[str, list[int]] = {}
        self.space = QComboBox()
        self.space.setToolTip(f"The space whose closeness picks the passages of {what}: the toolbar's, "
                              "or a chosen one")
        self.pool = QComboBox()
        self.pool.setToolTip(f"The songs {what} may come from")
        self.pool.setMinimumContentsLength(18)
        self.pool.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.refill(emit=False)
        self.space.currentIndexChanged.connect(self._on_space)
        self.pool.currentIndexChanged.connect(self._on_pool)
        state.embeddingChanged.connect(lambda _e: self.refill())
        state.selectionChanged.connect(lambda _s: self.refill())
        state.shownChanged.connect(lambda _ids: self.pool.currentData() == "checked" and self.changed.emit())

    # --- what is chosen ----------------------------------------------------------------------

    def embedding(self):
        """The chosen space (an `Embedding`), or None."""
        name = self.space.currentData()
        if not name:
            return self.state.embedding
        try:
            return self.state.get_embedding(name)
        except Exception:  # noqa: BLE001 - deleted or not fitted for this selection
            return self.state.embedding

    def pool_ids(self) -> list[int] | None:
        """The chosen songs' track ids; None for all songs of the space."""
        key = self.pool.currentData()
        if key == "checked":
            return list(self.state.shown)
        return self._groups.get(key)

    # --- filling -----------------------------------------------------------------------------

    def refill(self, emit: bool = True) -> None:
        """The toolbar's space or the selection changed: refill both choices, keeping them."""
        s = QSettings()
        current = self.space.currentData() or s.value(f"{self.group}/space", "")
        self.space.blockSignals(True)
        self.pool.blockSignals(True)
        self.space.clear()
        toolbar = self.state.embedding_name
        self.space.addItem(f"Toolbar's ({toolbar})" if toolbar else "Toolbar's", "")
        for n in self.state.space_names():
            self.space.addItem(n, n)
        i = self.space.findData(current) if current else 0
        self.space.setCurrentIndex(max(0, i))
        self._fill_pool(self.pool.currentData() or s.value(f"{self.group}/pool", "all"))
        self.space.blockSignals(False)
        self.pool.blockSignals(False)
        if emit:
            self.changed.emit()

    def _fill_pool(self, current: str) -> None:
        emb = self.embedding()
        self.pool.clear()
        self.pool.addItem("All songs in the space", "all")
        self.pool.addItem("Checked songs", "checked")
        self._groups = {}
        if emb is not None:
            tracks = self.state.project.tracks()
            artists, albums = {}, {}
            for t in emb.track_ids:
                tr = tracks.get(int(t))
                if tr is None:
                    continue
                if tr.artist:
                    artists.setdefault(tr.artist, []).append(int(t))
                if tr.album:
                    albums.setdefault((tr.artist or "", tr.album), []).append(int(t))
            self._groups = {"artist:" + a: ids for a, ids in artists.items()}
            self._groups.update({f"album:{ar}\x1f{al}": ids for (ar, al), ids in albums.items()})
            if artists:
                self.pool.insertSeparator(self.pool.count())
                for a in sorted(artists, key=str.lower):
                    self.pool.addItem(f"Artist: {a} ({len(artists[a])})", "artist:" + a)
            if albums:
                self.pool.insertSeparator(self.pool.count())
                for ar, al in sorted(albums, key=lambda k: (k[0].lower(), k[1].lower())):
                    self.pool.addItem(f"Album: {al}" + (f" – {ar}" if ar else "") + f" ({len(albums[ar, al])})",
                                      f"album:{ar}\x1f{al}")
        self.pool.setCurrentIndex(max(0, self.pool.findData(current)))

    def _on_space(self) -> None:
        self.pool.blockSignals(True)
        self._fill_pool(self.pool.currentData() or "all")
        self.pool.blockSignals(False)
        self._save()
        self.changed.emit()

    def _on_pool(self) -> None:
        self._save()
        self.changed.emit()

    def _save(self) -> None:
        s = QSettings()
        s.setValue(f"{self.group}/space", self.space.currentData() or "")
        s.setValue(f"{self.group}/pool", self.pool.currentData() or "all")
