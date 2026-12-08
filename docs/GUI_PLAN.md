# GUI plan

Pitch Explorer is a desktop application only: no command line, no notebooks. Everything — adding
music, extracting features, fitting spaces, exploring — happens in the GUI. The library code
(`library`, `features`, `embedding`, `analysis`) stays free of Qt so it can be tested on its own;
the GUI is a layer on top of it.

## Stack

- **PySide6** (Qt 6): windows, docks, widgets, settings; audio playback through `QMediaPlayer`
  (ffmpeg backend, so every format plays).
- **pygfx** (wgpu → Vulkan): the 3D view. Chosen over `pyqtgraph.opengl` after a side-by-side test
  (2026-12-08) because it has built-in GPU picking (object + vertex index under the pointer, ~0.1 ms),
  order-independent additive blending for the dense cloud, screen-space lines/markers/text, and
  headroom (1M cloud points ≈ 3 ms/frame, 3M ≈ 9 ms on the dev machine). It also renders
  off-screen, which makes screenshot tests possible. The API is still 0.x, so the version is
  pinned in `pyproject.toml` and upgraded deliberately.
- **pyqtgraph**: all 2D panels (similarity matrices, timelines, spectrograms, curves) — fast numpy
  drawing with axes, zoom and ROIs for free.

## Architecture

```
gui/
  app.py           QApplication + MainWindow: docks panels, owns menus and toolbar
  state.py         AppState (QObject): the single source of truth, broadcast via signals
  player.py        Player: QMediaPlayer wrapper emitting smooth position updates (~30 Hz)
  library_panel.py track list with search; selection = tracks shown in the views
  space_view.py    pygfx 3D view: library cloud, trajectories, playhead, picking
  transport.py     play/pause, seek slider, time, current track
  (planned)        jobs.py, sources_dialog.py, similarity_view.py, states_view.py,
                   neighbours_panel.py, ...
```

Panels never talk to each other directly. They read from and write to `AppState`, which emits:

| signal                         | emitted when                                  |
|--------------------------------|-----------------------------------------------|
| `embeddingChanged(Embedding)`  | a different embedding is loaded               |
| `selectionChanged(list[int])`  | the set of displayed tracks changes           |
| `currentTrackChanged(int)`     | the playing / focused track changes           |
| `positionChanged(float)`       | playback position (s) moves                   |
| `seekRequested(int, float)`    | any view asks to play (track, time)           |

Adding a panel means connecting it to `AppState`, not to every other panel. Panels are
`QDockWidget`s, so the layout is user-arrangeable and saved between sessions (`QSettings`).

Heavy work (scanning, extraction, fitting, building the neighbour index) never runs on the GUI
thread: a job runner executes it in a worker (thread for light jobs, process pool for extraction),
reports progress through signals and can be cancelled. Results are written to the data directory
and the GUI reloads what changed.

## Milestones

Each milestone is usable on its own and builds on the previous ones.

### M1 – Explore the space (done)
- Embedding chooser; searchable library list; selecting tracks draws their trajectories.
- 3D view: subsampled library cloud, smoothed trajectories, start/end markers, any 3 PCs as axes,
  smoothing, colour by track / by time.
- Playback (double-click a track) with a moving playhead and fading tail.
- **Hover** a trajectory or cloud point → tooltip with track and time;
  **click** (without dragging) → play that track from that moment. *(from M3, done with pygfx)*
- View → Reset camera.

### M2 – The pipeline in the GUI (next)
- **Sources**: add/remove music folders (stored in the catalog); rescan picks up new, changed and
  missing files.
- **Jobs**: scan → extract → fit as background jobs with a progress bar, ETA, cancel, and an error
  list (files that failed to decode). Extraction is resumable, so cancelling loses nothing.
- **Fit dialog**: feature view (all / spectrum / shape / harmony / timbre), number of components
  and sound states, embedding name.
- **Silence handling** in fitting: detect silent or near-silent segments (loudness threshold),
  leave them out of the PCA/state fit and mark them in the embedding so views can hide or dim
  them. Today silent intros/outros stretch the space.
- Status bar summary: tracks catalogued / extracted / in the current embedding.
- First-run experience: empty data directory → straight to "Add music folder".

### M3 – Navigate by sound
- "Follow playhead" camera mode.
- Colour by sound state, loudness, brightness, onset strength (from the stored features).
- Highlight the current track's neighbourhood in the cloud.
- Hide / dim silent segments (needs M2's silence marks).

### M4 – Inside one song
- Self-similarity matrix of the current track with a playhead crosshair; click to seek.
- Novelty curve and detected section boundaries; state timeline strip (the successor of the old
  C++ cluster-button strip), click to seek.
- Mel spectrogram strip computed on demand.

### M5 – Across songs
- "Similar passages" panel: for the current moment, list the nearest passages in other songs
  (`PassageIndex`); click to audition, A/B toggle between source and match.
- Cross-similarity matrix between two chosen tracks, with DTW alignment path.
- "Similar songs" by state usage.

### M6 – The library as a whole
- State view: state centroids as nodes in 3D, edges from the transition matrix.
- Per-track state histograms; filter the cloud by artist/album/tag.
- Alternative projections (UMAP/t-SNE) as additional embeddings.
- Export: screenshot of the 3D view, playlists of similar passages.

## Scale notes
- The library cloud is subsampled (default 30k points). pygfx handles millions, but a dense cloud
  hides the trajectories; the limit is a readability setting, not a performance one.
- Embedding files are loaded whole: ~16 floats × segments, i.e. ~64 MB per million segments.
  If libraries reach tens of millions of segments, switch to memory-mapped `.npy`.
- `PassageIndex` builds in seconds for ~1M segments; beyond that, swap sklearn for an ANN
  library (e.g. hnswlib / faiss) behind the same interface.
- Very long files (a whole album in one file, e.g. a 49-minute recording) produce very long
  trajectories; views should cope (smoothing, time windows), and a later option could split such
  files at detected silences.
