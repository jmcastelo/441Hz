"""Songs that come after a space was fitted, placed in it as it is.

A space is a way to turn what was measured in a beat into a place, so it can place beats that it was not fitted on. Nothing changes
for the songs it has: their places, states and layouts stay. A new song gets all that the others have:

- its coordinates, by the space's model; and its states, by those that were fitted (`states.assign_states`);
- its parts, phrases and form, which are found within a song and so are as good as with a new fit;
- its places in the 3D layouts, among its nearest fitted beats, as every beat outside a layout's sample gets them
  (`layouts.Placement`). Here it loses the most: the layout was drawn without it.

`placed` says which songs these are. How well they lie, and when a new fit is worth it: How it works, Spaces.

No Qt here.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from ..analysis.form import form_measures
from ..analysis.structure import label_songs
from ..features.store import FeatureStore
from ..progress import Progress
from .context import embed_context
from .layouts import DIMS, LAYOUTS, Placement, sample_rows
from .model import DEFAULT_SILENCE_DB, Embedding, EmbeddingModel, embed_tracks
from .states import assign_states


def place_songs(space: Embedding, songs: Embedding, progress: Progress | None = None, seed: int = 0) -> Embedding:
    """`space` with these songs in it, which have their coordinates in it already (`song_places`, `context_places`)."""
    assign_states(space, songs)
    songs.parts, songs.phrases = label_songs(songs, progress)
    songs.form = form_measures(songs, progress)
    _place_in_layouts(space, songs, seed)
    return _together(space, songs)


def song_places(space: Embedding, model: EmbeddingModel, store: FeatureStore, track_ids: Sequence[int],
                progress: Progress | None = None) -> Embedding:
    """These songs' coordinates in a sound space, with what each beat is described by."""
    return embed_tracks(model, store, track_ids, space.name, silence_db=space.settings.get("silence_db", DEFAULT_SILENCE_DB),
                        progress=progress)


def context_places(space: Embedding, model: EmbeddingModel, source: Embedding, track_ids: Sequence[int]) -> Embedding:
    """The same in a context space, from its source, which has them already."""
    return embed_context(source.only(set(track_ids)), model, space.settings["context"]["window"], space.name)


def _place_in_layouts(space: Embedding, songs: Embedding, seed: int) -> None:
    """From the beats that the layouts were fitted on (as long as all those songs are still there). If none is left, since all have
    been analysed again, from those that were placed; and with nothing but silence, in the middle."""
    if not space.layouts:
        return
    placed = np.zeros(len(space.track_ids), bool) if space.placed is None else space.placed
    rows = sample_rows(space.silent | np.repeat(placed, np.diff(space.offsets)), seed=seed)
    rows = rows if len(rows) else sample_rows(space.silent, seed=seed)
    if not len(rows):
        songs.layouts = {name: np.zeros((songs.n_segments, places.shape[1]), np.float32) for name, places in space.layouts.items()}
        return
    d = min(DIMS, space.coords.shape[1])
    among = Placement(np.vstack([space.coords[rows, :d], songs.coords[:, :d]]), np.arange(len(rows)))
    for name, places in space.layouts.items():
        how = LAYOUTS[name].placement if name in LAYOUTS else "mean"
        songs.layouts[name] = among.place(places[rows], how, seed)[len(rows):]


def _together(space: Embedding, songs: Embedding) -> Embedding:
    """The space with these songs, in the order of their numbers, as a fit would put them. Songs that it had already are replaced."""
    space = space.only(set(space.track_ids.tolist()) - set(songs.track_ids.tolist()))
    space, songs = (dataclasses.replace(e, placed=p) for e, p in (
        (space, np.zeros(len(space.track_ids), bool) if space.placed is None else space.placed),
        (songs, np.ones(len(songs.track_ids), bool))))
    ids = np.concatenate([space.track_ids, songs.track_ids])
    order = np.argsort(ids)
    starts = np.concatenate([space.offsets[:-1], songs.offsets[:-1] + space.n_segments])
    lengths = np.concatenate([np.diff(space.offsets), np.diff(songs.offsets)])
    rows = np.concatenate([np.arange(starts[i], starts[i] + lengths[i]) for i in order])

    def both(name: str, order: np.ndarray) -> np.ndarray | None:
        a, b = getattr(space, name), getattr(songs, name)
        return None if a is None else np.concatenate([a, b.astype(a.dtype)])[order]

    return dataclasses.replace(
        space, track_ids=ids[order], offsets=np.concatenate([[0], np.cumsum(lengths[order])]),
        layouts={name: np.concatenate([y, songs.layouts[name].astype(y.dtype)])[rows] for name, y in space.layouts.items()},
        **{k: both(k, rows) for k in space._OF_ROWS}, **{k: both(k, order) for k in space._OF_SONGS})


__all__ = ["context_places", "place_songs", "song_places"]
