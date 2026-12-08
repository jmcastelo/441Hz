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
- **QtAds** (`PySide6-QtAds`, Qt Advanced Docking System) for the panels: drag anywhere with drop
  targets, tabs in any group, floating windows, panels pinned to the window edges (auto-hide),
  named layouts. Its wheels are built against one exact PySide6 version, so both are pinned
  together in pyproject.toml (5.1.1.1 ↔ 6.12.0); upgrade them together.
- **pyqtgraph**: all 2D panels (similarity matrices, timelines, spectrograms, curves) — fast numpy
  drawing with axes, zoom and ROIs for free.

## Architecture

```
gui/
  app.py           QApplication + MainWindow: panels, player bar, menus and toolbar
  layout.py        QtAds docking: built-in and saved layouts, session restore
  state.py         AppState (QObject): the single source of truth, broadcast via signals
  player.py        Player: QMediaPlayer wrapper emitting smooth position updates (~30 Hz)
  library_panel.py track list with search; selection = tracks shown in the views
  space_view.py    pygfx 3D view: library cloud, trajectories, playhead, picking
  transport.py     play/pause, seek slider, time, current track (fixed bar, not a panel)
  jobs.py          JobRunner: one background job at a time, progress, cooperative cancel
  job_bar.py       status-bar progress, ETA and Cancel
  dialogs.py       music folders, fit a space, failed files
  components_panel.py  composition and scalar correlations of the current space's components
  song_panel.py    inside one song: self-similarity, spectrogram, state strip, novelty, sections
  spectrogram3d.py the song's spectrogram as a pygfx surface
  across_panel.py  across songs: similar passages (A/B), compare two songs (DTW), similar songs
  states_panel.py  library-wide states: usage per song, transition matrix
  state_info.py    StateInfo: per-state shares, profiles, transitions, descriptions (cached in AppState)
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

Heavy work (scanning, extraction, fitting) never runs on the GUI thread: `JobRunner` runs one job
at a time in a worker thread with its own `Project` (SQLite connections are per thread; the
catalog uses WAL so the GUI can read meanwhile). Extraction fans out to a process pool. Jobs
report through `progress(stage, done, total)`, and cancelling makes the next progress call raise
`Cancelled`; finished work is kept. Results are written to the data directory and the GUI reloads
what changed.

Python 3.14 starts worker processes with *forkserver*, which re-imports `__main__`: every entry
script must guard its top level with `if __name__ == "__main__":`, or workers re-run it.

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

### M2 – The pipeline in the GUI (done)
- **Sources**: add/remove music folders (stored in the catalog); rescan picks up new, changed and
  missing files.
- **Jobs**: scan → extract → fit as background jobs with a progress bar, ETA, cancel, and an error
  list (files that failed to decode). Extraction is resumable, so cancelling loses nothing.
- **Spaces** (replaces the fixed list of five views): every segment is the concatenation of its
  measures; a space is a PCA over any subset of them.
  - Fitting automatically builds one space per multi-dimensional measure — *harmony* (chroma),
    *timbre* (MFCC), *spectrum* (mel shape) — plus the combined *all* space.
  - Fit dialog: tick any combination of measures to make a custom space; choose number of
    components and a name.
  - **Balanced weighting fix**: loudness, brightness, noisiness and onset form one *dynamics*
    group sharing a single group budget. Today each scalar counts as a full group, so 4 of 7
    budgets go to them and PC1–PC3 of *all* are ≈ brightness/noisiness, loudness, onset
    (measured 2026-12-08), while harmony and timbre only appear from PC4.
  - Each component stores its composition (share per measure, correlation with the scalar
    measures) for labelling in M3.
- **Optional extras per space**:
  - **UMAP** projection (on the space's top PCs) as an additional view for display only;
    fitted on a sample, the rest transformed. Axes are not interpretable and only local
    distances are meaningful, so passage search and states keep using the PCA coordinates.
  - **State model**: k-means (default, fast) or **GMM** (soft memberships, elliptical clusters,
    BIC to suggest the number of states; fitted on a sample). Memberships stored so views can
    show uncertainty.
- **Silence handling** in fitting: detect silent or near-silent segments (loudness threshold),
  leave them out of the PCA/state fit and mark them in the embedding so views can hide or dim
  them. Today silent intros/outros stretch the space.
- Status bar summary: tracks catalogued / extracted / in the current embedding.
- First-run experience: empty data directory → straight to "Add music folder".
- **Acceptance test**: delete the current data directory and rebuild the test library
  (`~/Music/pex`) entirely from the GUI. *Done 2026-12-08: 45 tracks analysed and 5 standard
  spaces fitted in 9 s; a custom harmony+timbre+spectrum space with 32 GMM states and UMAP in
  ~11 s (the very first UMAP run compiles code, ~1 min).*

### M3 – Navigate by sound (done)
- **Free axes**: X, Y, Z each choose a scalar measure, a component of any aligned space, or a
  UMAP axis (`embedding/axes.py`). One space's components share a scale (true proportions);
  mixed sources are centred and scaled per axis (median/MAD). Presets: PC1–3 of the current
  space, its UMAP, loudness · brightness · rhythmic activity, harmony · timbre · loudness,
  harmony PC1–3, timbre PC1–3. Choices persist between sessions; out-of-date spaces are listed
  but not selectable.
- **Readable components**: axis choosers show "PC2 · loudness (11%)"; the *Components* dock shows
  each component's composition per measure and its correlation with the scalar measures; hover
  for details, click to show a component on X/Y/Z.
- **Colour by**: track, time, sound state (grey = silence), GMM state confidence, speed (distance
  per segment in the full space; bright = section changes), or any scalar measure — on the
  trajectories and the cloud, with the range in the legend.
- **Similar sounds**: while playing, the 150 cloud points nearest to the current segment in the
  full space light up, wherever the projection puts them.
- **Follow playhead** camera; **hide silence** in trajectories; tooltips with state and colour value.
- Spaces now store the scalar values per segment (`Embedding.scalars`); older spaces get them
  from the feature cache on load.

### M4 – Inside one song (done)
The *Song* dock shows the playing track (or the first selected one) in the current space; every
view follows the playhead and clicking any of them plays from that moment.
- Self-similarity matrix on a true time axis (segments resampled to a uniform grid; recordings over
  2000 segments are pooled first), with a playhead crosshair.
- Novelty curve (vectorised Foote kernel) with section boundaries (prominent peaks at least one
  "section scale" apart; the scale is adjustable, default 10 s), drawn across all strips.
- Sound-state timeline strip in the same colours as the 3D view.
- Spectrogram strip: instant from the stored per-beat log-mel, or "detailed" (frame-level, decoded
  in the background); "3D surface" opens it as a pygfx surface following the playhead.
- **Sticky HMM states** (fit dialog: "Hidden Markov model", with a stay probability): GMM emissions
  plus a fixed sticky transition matrix, decoded per run of non-silent segments with Viterbi and
  forward-backward in O(N·K) (numba, `embedding/_sticky.py`, checked against a plain Viterbi).
  Chosen over hmmlearn after measuring on the test library: hmmlearn took 102 s for 64 states and
  only cut state switches by 28 %; the sticky HMM takes ~12 s (the GMM fit) and cuts them ~3×
  (12,315 → 4,405 at p = 0.9). Transition probabilities between states are counted from the
  decoded timelines (`Embedding.state_transitions`).

### M5 – Across songs (done)
The *Across songs* dock (tabbed with Components) has three tabs:
- **Similar passages**: the passages (~4 beats, first 12 components of the current space) closest
  to the playing moment, anywhere in the library (`PassageIndex`, built in a background thread when
  a space loads). Follows playback (searching again every 2 s of play), or on
  demand. Click a match to hear it (this pauses following, so the source stays put); **A/B**
  (key B) flips between source and match at the same offset; "Back to source". Matches appear in
  the 3D view as diamonds in their song's colour, the source as a white one
  (`AppState.markersChanged`).
- **Compare two songs**: cross-similarity of A and B in the current space, with the DTW alignment
  path (`analysis/align.py`, librosa DTW in a background thread, cached per pair). When one song is
  ≥1.8× longer, the shorter is located inside it (subsequence DTW), e.g. a song against an album
  file. Playhead lines on whichever song plays, a dashed line at the aligned moment of the other;
  **Jump to aligned** (key J) plays it. Click plays A, Ctrl+click plays B.
- **Similar songs**: songs closest in sound-state usage (Jensen-Shannon distance between state
  histograms, all histograms computed at once); play, show both in 3D, or send to Compare.

### M6 – The library as a whole (done)
- **State map** in the 3D view: each sound state a node at the mean position of its segments under
  the current axes (size = share of the library's time), linked to the states it most often moves
  on to ("Links", bright end = destination); a ring marks the playing state. Hover a node for a
  description (in words, e.g. "loud, bright, percussive", from the percentile of each scalar
  measure; share; songs; stay probability; songs that use it most; next states); click to hear it
  (in the playing song if it has it, else where it is used most).
- **States** dock (tabbed with Song): song × state usage heatmap (selected and playing songs, or
  all), and the state transition matrix (whole library or the playing song), states ordered by
  use, with the state colours on the edges. Click a usage cell to hear that state in that song, a
  transition cell to hear one state turn into the other.
- **Cloud filter**: the cloud (and the similar-sound highlights) from all songs, the selected
  songs, one artist or one album. Genre is not in the catalog (it would need a rescan).
- **Export**: View → Save 3D view as image (Ctrl+Shift+S); "Save playlist…" in Similar passages
  (M3U8 with VLC start/stop times, 20 s per passage) and Similar songs.
- t-SNE: not added; UMAP has been enough so far.

### After M6 – Panels with QtAds (done)
Not everything at once, and arranged at will:
- The 3D view is the fixed centre; Library, Across songs, Components, Song and States are QtAds
  panels. The player is a fixed bar under the docking area, outside the panel system.
- View → Layouts (Ctrl+1…6): *Explore* (default: library docked, the rest pinned to the edges),
  *3D only*, *Inside a song*, *Across songs*, *Sound states*, *Everything*. Pinned panels are tabs on
  the window edge that slide out when clicked. "Save current layout as…" keeps your own
  arrangements by name; the arrangement in use is restored on the next start.
- View → Panels shows or hides each panel.

## Decided
- Within-segment standard deviation of the scalar measures: stored (feature version 2).
- Melody pitch (`pyin`): not now; later as an optional extra group.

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
