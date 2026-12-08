# GUI plan

The desktop explorer is a thin layer over the library code (`features`, `embedding`,
`analysis`). It never computes anything the CLI or a notebook couldn't, so every idea can be
prototyped in a notebook first and given a panel once it proves useful.

Stack: **PySide6** (Qt 6) for widgets and audio playback (`QMediaPlayer`, ffmpeg backend, so
every format plays), **pyqtgraph** for fast 2D plots and **pyqtgraph.opengl** for GPU 3D.
If 3D needs outgrow pyqtgraph.opengl (picking, millions of points, custom shaders), the
3D view can move to VisPy without touching the other panels.

## Architecture

```
gui/
  app.py           QApplication + MainWindow: docks panels, owns menus and toolbar
  state.py         AppState (QObject): the single source of truth, broadcast via signals
  player.py        Player: QMediaPlayer wrapper emitting smooth position updates (~30 Hz)
  library_panel.py track list with search; selection = tracks shown in the views
  space_view.py    3D view of the shared space: library cloud, trajectories, playhead
  transport.py     play/pause, seek slider, time, current track
  (later)          similarity_view.py, states_view.py, neighbours_panel.py, jobs.py ...
```

Panels never talk to each other directly. They read from and write to `AppState`, which emits:

| signal                         | emitted when                                  |
|--------------------------------|-----------------------------------------------|
| `embeddingChanged(Embedding)`  | a different embedding is loaded               |
| `selectionChanged(list[int])`  | the set of displayed tracks changes           |
| `currentTrackChanged(int)`     | the playing / focused track changes           |
| `positionChanged(float)`       | playback position (s) moves                   |
| `seekRequested(int, float)`    | any view asks to jump to (track, time)        |

This is the same idea as the signal wiring in the old C++ `MainWindow`, but centralised: adding a
panel means connecting it to `AppState`, not to every other panel.

Panels are `QDockWidget`s, so the layout is user-arrangeable and saved between sessions
(`QSettings`).

Heavy work (feature extraction, fitting, building the neighbour index) runs off the GUI thread
in a `QThreadPool`/`QProcess` job runner with progress reporting (milestone 6). Until then those
steps are done with the CLI.

## Milestones

Each milestone is usable on its own and adds to the previous ones.

### M1 – Explore the space (done)
- Load an embedding (combo box listing the saved ones).
- Library panel: searchable list of analysed tracks; selecting tracks draws their trajectories.
- 3D view: subsampled library point cloud, smoothed trajectories, start/end markers,
  choice of axes (any 3 PCs), smoothing slider, colour by track / by time.
- Playback of the current track (double-click in the list) with a moving playhead
  on its trajectory and a fading tail.

### M2 – Navigate by sound
- Click a point in the 3D view → play that track from that moment (ray picking).
- Hover tooltips (track, time).
- "Follow playhead" camera mode.
- Colour by state, loudness, brightness, onset strength (from the stored features).

### M3 – Inside one song
- Self-similarity matrix of the current track with a playhead crosshair; click to seek.
- Novelty curve and detected section boundaries; state timeline strip (the successor of the
  old cluster-button strip), click to seek.
- Mel spectrogram strip computed on demand.

### M4 – Across songs
- "Similar passages" panel: for the current moment, list the nearest passages in other songs
  (`PassageIndex`); click to audition, A/B toggle between source and match.
- Cross-similarity matrix between two chosen tracks, with DTW alignment path.
- "Similar songs" by state usage.

### M5 – The library as a whole
- State view: state centroids as nodes in 3D, edges from the transition matrix.
- Per-track state histograms; filter the cloud by artist/album/tag.
- Alternative projections (UMAP/t-SNE) as additional embeddings.

### M6 – Workflow in the GUI
- Add folders, run extraction and fitting from the GUI with progress and cancel.
- Choose feature view and parameters for new embeddings.
- Export current view (PNG, Plotly HTML), playlists of similar passages.

## Scale notes
- The library cloud is subsampled (default 30k points) – GPU point sprites handle far more,
  but a dense cloud hides the trajectories.
- Embedding files are loaded whole: ~16 floats × segments, i.e. ~64 MB per million segments.
  If libraries reach tens of millions of segments, switch to memory-mapped `.npy`.
- `PassageIndex` builds in seconds for ~1M segments; beyond that, swap sklearn for an ANN
  library (e.g. hnswlib / faiss) behind the same interface.
