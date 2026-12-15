# GUI plan

441Hz is a desktop application only: no command line, no notebooks. Everything — adding
music, extracting features, fitting spaces, exploring — happens in the GUI. The library code
(`library`, `features`, `embedding`, `analysis`) stays free of Qt so it can be tested on its own;
the GUI is a layer on top of it.

## Stack

- **PySide6** (Qt 6): windows, docks, widgets, settings; audio playback through `QMediaPlayer`
  (ffmpeg backend, so every format plays).
- **pygfx** (wgpu → Vulkan): the 3D view. Chosen over `pyqtgraph.opengl` after a side-by-side test
  (2026-12-08) because it has built-in GPU picking (object + vertex index under the pointer, ~0.1 ms),
  order-independent additive blending for the dense cloud, screen-space lines and markers, and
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

The library code has no Qt and is tested on its own:

```
config.py          FeatureConfig (extraction parameters, cache key), data directory
library.py         catalog (SQLite): music folders, files, tags, analysis status, selections
audio.py           decoding with ffmpeg (libsndfile as fallback)
features/          per-beat extraction (extract.py), the parallel batch (batch.py), the per-song
                   feature cache (store.py), per-frame analysis of one song (frames.py)
embedding/         measures and spaces (measures.py), PCA model, embeddings, states, UMAP (model.py),
                   sticky HMM decoding (_sticky.py), display axes (axes.py)
analysis/          self-similarity and novelty, passage search, DTW alignment, state statistics,
                   timelines, meters, song summaries (profiles.py) and the song map (songmap.py)
audition.py        decks, excerpts, loudness matching and the mixer of the Audition panel
playlist.py        M3U8 playlists of songs or passages
project.py         Project: catalog, feature cache and spaces per selection, in one entry point
```

The GUI is a layer on top:

```
gui/
  app.py           MainWindow: panels, player bar, menus, toolbar and status bar
  layout.py        QtAds docking: built-in and saved layouts, extra views and maps, session restore
  state.py         AppState (QObject): the single source of truth, broadcast via signals
  player.py        Player: QMediaPlayer wrapper emitting smooth position updates (~30 Hz)
  transport.py     play/pause, seek slider, time, volume, current song (fixed bar, not a panel)
  jobs.py          JobRunner: one background job at a time, progress, cooperative cancel
  job_bar.py       status-bar progress, ETA and Cancel
  dialogs.py       music folders, selections, fit a space, failed files
  frames.py        FrameCache: per-frame analyses of songs in background threads, shared by panels
  state_info.py    StateInfo: per-state shares, profiles, transitions, descriptions (cached in AppState)
  library_panel.py Songs: the selection's songs, a list or grouped in a tree; checkboxes = shown songs, click = focus
  space_view.py    a 3D view (pygfx; one per panel): its space, axes, cloud, trajectories, playhead,
                   state map, picking
  scene3d.py       Scene3D: a pygfx widget with camera, orbit, picking and rectangle selection (Map)
  labels3d.py      text labels of the 3D views, painted by Qt over each frame (pygfx's screen-space
                   text draws nothing on wgpu's OpenGL backend); optional labels that would overlap
                   are left out, so names stay readable
  components_panel.py  composition and scalar correlations of the current space's components
  song_panel.py    inside one song: self-similarity, state strip, novelty, sections
  timelines_panel.py   measures, components and states against time, one song or several
  spectrogram3d.py a vector measure over time as a pygfx surface (3D surface panel)
  meters_panel.py  the measures at the playing instant (levels, spectrum, harmony, space)
  audition_panel.py    decks and the audio engine (QAudioSink in its own thread)
  across_panel.py  across songs: similar passages (A/B), compare two songs (DTW), similar songs
  states_panel.py  selection-wide states: usage per song, transition matrix
  map_panel.py     Map: every song as one point (Map/Axes layouts, 2D, 3D, distance matrix)
  colorbar.py, plot_style.py, plot_names.py, flow_layout.py   shared widgets and plot helpers
  style.py         FitStyle on Fusion: drop-downs as wide as their longest entry, buttons and spin boxes as their text,
                   form fields at their natural width (text fields still stretch); long tooltips wrapped
  picker.py        PickerCombo: a drop-down for long lists, opening a search field over its entries in a tree;
                   it may narrow to about 14 characters rather than widen its panel
```

Panels never talk to each other directly. They read from and write to `AppState`, which emits:

| signal                         | emitted when                                          |
|--------------------------------|-------------------------------------------------------|
| `selectionChanged(int)`        | another selection of songs is explored                |
| `embeddingChanged(Embedding)`  | a different space is loaded                           |
| `shownChanged(list[int])`      | the songs checked in the Songs list change            |
| `focusChanged(int)`            | the focused song changes (the one-song panels follow) |
| `currentTrackChanged(int)`     | the song loaded in the player changes                 |
| `positionChanged(float)`       | playback position (s) moves                           |
| `seekRequested(int, float)`    | any view asks to play (track, time)                   |
| `axisRequested(int, str)`      | a panel asks to show a source on X, Y or Z            |
| `markersChanged(object)`       | passages to point out (source and matches)            |
| `deckRequested(object, bool)`  | songs are sent to the Audition decks                  |
| `decksChanged(object)`         | where the decks are and which one sounds              |
| `newSelectionRequested()`      | a panel asks for a selection of the checked songs     |

Adding a panel means connecting it to `AppState`, not to every other panel, and registering it
with `Docking` (`layout.py`), which makes it arrangeable and saves the arrangement between
sessions. Derived facts shared by several panels are computed once and cached in `AppState`
(e.g. `state_info()`).

Heavy work (scanning, extraction, fitting) never runs on the GUI thread: `JobRunner` runs one job
at a time in a worker thread with its own `Project` (SQLite connections are per thread; the
catalog uses WAL so the GUI can read meanwhile). Extraction fans out to a process pool. Jobs
report through `progress(stage, done, total)`, and cancelling makes the next progress call raise
`Cancelled`; finished work is kept. Extraction starts with one process, so numba's on-disk cache
(librosa) is written once, before the other workers read it; a song that crashes its worker is
recorded as failed and the run goes on (`features/batch.py`). Results are written to the data
directory and the GUI reloads what changed.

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
  description (in words from the space's own measures, e.g. "around A major", "warm, deep bass",
  "loud, percussive": see `analysis/state_names.py`; share; songs; stay probability; songs that
  use it most; next states); click to hear it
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

### M7 – Panels with QtAds (done)
Not everything at once, and arranged at will:
- The 3D view is the fixed centre; Library, Across songs, Components, Song and States are QtAds
  panels. The player is a fixed bar under the docking area, outside the panel system.
- View → Layouts (Ctrl+1…6): *Explore* (default: library docked, the rest pinned to the edges),
  *3D only*, *Inside a song*, *Across songs*, *Sound states*, *Everything*. Pinned panels are tabs on
  the window edge that slide out when clicked. "Save current layout as…" keeps your own
  arrangements by name; the arrangement in use is restored on the next start.
- View → Panels shows or hides each panel.

## After M7

The milestones from ideas gathered after M7, all done. Each started with the riskiest part as a
short spike, so a dead end would show up before the rest was built. Order: M8 is small and settles
the window; M9 changes how data is organised, so it comes before the views that live inside it;
M10 and M11 share the frame-level analysis of one song; M12 builds on M11's meters; M13 adds a
view of whole songs.

### M8 – The 3D view as a panel, and several 3D views (done)
- **Spike** (done first): pygfx canvases in QtAds panels survive floating, re-docking, tabbing,
  closing/reopening and auto-hide, on native Wayland and on XWayland (checked on screen).
- No central widget: the 3D views are panels like the others. **View → New 3D view** (Ctrl+N) adds
  "3D view 2", …; extra views are deleted when closed (their canvas is closed first, so no draw is
  left scheduled), the first one is only hidden. Open views are recreated at start-up before the
  layout is restored (`Docking.saved_views`).
- **Per-view base space**: each `SpaceView` has a *Space* chooser ("Toolbar" = follow the toolbar,
  or any space aligned with it) and reads its space through `SpaceView.emb`; axes, colours, cloud,
  state map and camera are per view; selection, playhead and passage markers are shared.
  `AppState.state_info(emb)` caches StateInfo per space. Settings are stored per view
  (`views/<key>/…`).
- The "active" 3D view (last focused or clicked) receives View → Reset camera, Save 3D view as image,
  and the Components panel's "show on axis".
- Built-in layouts place the views in the middle, side by side with equal widths, and close the
  panels they do not list. The Song panel's 3D surface is now the *Spectrogram 3D* panel, docked
  beside the views when opened.
- The 3D view's controls sit in a wrapping flow layout (`flow_layout.py`), so narrow views stay
  usable; the legend and render time moved to a status line under the canvas. Panels are no longer
  wrapped in scroll areas.
- Rows of controls in Across songs (all three tabs) and Audition are `wrap_row(...)` flows too, so a
  pinned panel's minimum width is that of its widest control, not of a whole row; a wrapping label
  in a flow stays on one line when there is room.
- Views connect to `AppState` with bound methods only: Qt drops those connections when a view is
  deleted, but not lambdas.

### M9 – Selections (done)
Today everything (spaces, states, statistics) covers all analysed songs. Instead, the user keeps
as many **selections** of songs as wanted and works in one at a time. ("Selection" rather than
"library": neutral, and it says what it is.)

**Design: one catalog, many selections.** Music folders and files stay in one catalog and every
file is analysed once; a selection is a named set of those songs, with its own spaces, states,
UMAP, passage index and statistics.
- Defined by **folders** (any subset of the music folders), by **rules** (artist, album, genre,
  year, path contains…, combined), or **by hand** (from the song list's selection:
  "Add to selection…"), plus the built-in *All music*. Folder and rule selections follow the
  catalog as files are added or removed.
- Naming in the window: the toolbar gets a **Selection** chooser next to **Space**; the *Library*
  panel becomes *Songs* (the songs of the current selection); the *Library* menu becomes *Music*
  (music folders, update, failed files). *Update* refits whatever is out of date in each selection.
- Storage: `embeddings/<config>/<selection>/<space>.*`. Existing spaces move to *All music*.
- **Tags**: the catalog adds genre, year, track number and duration (schema migration; a rescan
  reads tags without re-analysing audio, since tags do not change features).
- **Placing other songs in a selection's space** (M9b): a fitted space can project any analysed
  song (`EmbeddingModel.transform`, then states by `predict` for k-means and Gaussian mixtures, by
  decoding for the hidden Markov model). "Show songs from another selection here" puts, say, a
  new album into the space of a reference selection without refitting it.

**Standard spaces per selection** (decided): all five, fitted in the background in order, *all*
first, so the selection is usable as soon as *all* is ready; the other four follow as one
cancellable job. Fitting with k-means takes seconds for small selections and minutes for
~10,000 songs, so this stays affordable. The number of k-means states is capped by the
selection's size (about one state per 50 non-silent segments, at least 8, at most the setting),
so tiny selections do not get 64 states for 1,500 beats. UMAP is never automatic. A per-selection
setting can limit the standard spaces to *all* only.

**As built.** `selections` and `selection_tracks` tables (kinds *all*, *folders*, *rules*,
*manual*; rule fields artist, album, title, genre, year, path; operators contains, does not
contain, is, is not, is between), resolved against the catalog when needed. Spaces live in
`embeddings/<config>/s<id>/`; `Project.fit/update_spaces/embeddings/load_embedding/…` take `sel`.
`AppState.sel` plus `selectionChanged(int)`; the former `selectionChanged(list)` (songs picked in
the list) is now `shownChanged`, so "selection" means one thing in code and window. Choosing a
selection without spaces queues its *all* space and switches when it is ready; a second queued job
fits the other standard spaces. Selections menu: new, new from shown songs, edit, delete, add shown
songs to a hand-made selection, remove them. M9b (placing other selections' songs in a space) is
not built yet.

**Alternative considered: fully separate libraries** (one data folder each, switched like
profiles). Simpler to build, but songs in several libraries are analysed several times, nothing
can be compared across them, and nothing is gained, since fits are per selection in both designs.

### M10 – Time (done)
Time is so far only an implicit order along trajectories. Plots against time make it explicit.
- **Timelines** panel, with a shared time axis that follows the playhead (click to play):
  - *One song, several measures*: stacked tracks, each one a scalar measure (curve), a component of
    any space (curve), the state strip, a vector measure as an image (spectrum; harmony as 12
    pitch-class rows C…B; timbre), novelty or speed. Tracks can be added, removed and reordered;
    arrangements are saved as presets.
  - *One measure, several songs*: the selected songs overlaid (one curve per song, in the song
    colours) or stacked as rows of an image. Time in seconds, as a percentage of each song, or
    **aligned to a reference song** through the DTW path of M5, to compare two versions at
    matching moments.
  - Smoothing (seconds), and resolution: per beat (stored, instant) or per frame (about 43 values
    a second, from a background analysis of the song's audio; shared with M11 and the Song
    panel's detailed spectrogram).
- **Time as a 3D axis**: a new axis source *time* (seconds, or 0–1 of the song), so the 3D view
  can show, e.g., time × PC1 × PC2 (a song as a ribbon) or time × loudness × brightness.
- The 3D surface generalises to any vector measure over time (spectrum, harmony, timbre).
- The Song panel keeps self-similarity, novelty and sections; its strips become a Timelines preset.

**As built.**
- **Spike** (done first): a per-frame analysis of one song (`features/frames.py`) reuses the
  extraction code (`extract.frame_groups`, split out of `extract_features`), takes 0.3–0.7 s per
  song, and a space's fitted model transforms the frames directly (`*_var` as a rolling std over
  one beat). Frame coordinates averaged per beat correlate 0.97–0.99 with the stored ones, so
  components per frame are sound; M11's meters get them for free.
- `gui/frames.py`: `FrameCache` on `AppState.frames` (two worker threads, last six songs kept,
  `ready(track_id)`), plus `AppState.get_model`. Shut down in `closeEvent`. `prefetch(spans)`
  analyses excerpts (the Walks panel: the current piece and the next three) while a panel `follow`s
  the playing song (the Meters, while visible); `at(track, t)` gives the whole song's analysis or an
  excerpt covering `t`. Excerpts use the song-wide values stored with the beat features
  (`FeatureStore.frame_song`). `AppState.set_current_track(track, position)` sets the position before
  `currentTrackChanged`, so the Meters look up the right moment of a piece starting mid-song.
- `analysis/timeline.py`: track keys (`measure:…`, `spectrogram`, `pc:<space|@>:k`, `states`,
  `novelty`, `speed`), `song_series` → `Series` (curve / image / strip), `smooth`, `resample`.
- `gui/timelines_panel.py`: the two modes; presets built in and saved (`timelines/presets/…`);
  aligned time through `analysis.align` in a background thread, cached per (space, reference, song).
- The spectrogram, its detailed (per-frame) version and the 3D surface button moved from the Song
  panel to Timelines; the *Spectrogram 3D* panel is now *3D surface* and shows any vector measure.
- Time is an axis source (`AxisSource.time`, seconds or fraction of the song), with two presets.
- Layouts: Timelines in front of Song in *Inside a song*. Panels newer than a saved arrangement
  (`docks_panels`) are docked and then pinned to the bottom after restoring it (pinning a panel
  that QtAds left floating deletes it).

### M11 – Meters (done)
The measures at the playing instant, in the spirit of an amplifier's VU meters.
- **Meters** panel:
  - bars for the eight scalar measures, each shown as a **percentile of the library** (50 % =
    typical, so different units compare), with the real values (dB, Hz) on the scale; VU-like
    ballistics (fast rise, slow fall of about 300 ms) and peak-hold marks;
  - a spectrum analyser (64 mel bands);
  - harmony: 12 pitch-class bars, or a chroma wheel on the circle of fifths;
  - the space: centre-zero meters for the first components (0 = the library's average sound),
    and a state lamp (colour, number, description, confidence).
- **Data source, to decide**:
  - (a) *precomputed per frame*: when a song starts, its audio is analysed per frame in the
    background (about a second), and the meters read the arrays at the playhead. Every measure
    and component is available and consistent with the rest of the program.
  - (b) *live audio*: `QAudioBufferOutput` (available in our PySide6) delivers the samples being
    played, analysed as they come. Exactly what is heard, with no wait, but components and states
    need beat-level features that a 23 ms buffer does not give.
  - Decided: (a) for everything; (b) only if the spectrum analyser feels late.
- Meters per deck in M12.

**As built.**
- `analysis/meters.py` (no Qt): `LibraryScale` (sorted per-beat scalar values and component
  mean/spread of a space's non-silent segments: `percentile`, `value_at`, `standardise`),
  `SongMeters` (per-frame scalars, mel, chroma and coordinates via the space's model;
  `at(t)` averages the last 60 ms), `Ballistics` (rise/fall time constants, peak hold and drop,
  `settled`), `chroma_vector` (circle-of-fifths mean direction), `format_value`.
- `gui/meters_panel.py`: four QPainter meters (Levels, Spectrum, Harmony bars or wheel, Space with
  the state lamp) in a scroll area, one or two columns by the panel's shape. Reads
  `AppState.current_track` and `position`; asks `FrameCache` (owner "meters") only while visible.
  A 30 Hz timer runs while the position moves or a meter is still settling, then stops.
- The state lamp uses the stored per-beat state at the playhead (states are fitted per beat;
  per-frame coordinates are noisier and would flicker).
- Layouts: docked on the right in *Inside a song* and *Everything* (tab), pinned on the right in
  the others. Saved arrangements get it pinned at the bottom (the `docks_panels` rule of M10).

### M12 – Listening side by side (done)
Comparing two or more songs by ear at chosen moments.
- **Audition** panel with **decks** (up to about six): each holds a song, a cue point and
  optionally a loop length (seconds or beats). Decks are filled from anywhere:
  - Library and 3D view ("Send to deck");
  - Similar passages (the source and its matches);
  - Compare two songs (A and B, cue points kept aligned through the DTW path);
  - the State map (examples of one state in several songs);
  - Similar songs.
- Modes:
  - **Switch** (default): one deck sounds at a time; keys 1–6 switch instantly and seamlessly at
    the same offset from each cue (A/B generalised to n songs). For two aligned songs, the offset
    can follow the alignment path instead.
  - **Sequence**: each deck's excerpt in turn (n seconds each), looping.
  - **Mix**: decks sound together, each with volume, mute/solo and left/right pan (e.g. two
    versions, one per ear).
- **Loudness matching** on by default: every excerpt plays at the same loudness, since the louder
  of two otherwise tends to sound "better".
- **Engine**: excerpts (e.g. 30 s around each cue) decoded into memory with ffmpeg, mixed in numpy
  and streamed through `QAudioSink`. This gives sample-accurate switching and sync, with short
  crossfades (about 10 ms) against clicks. It is separate from the main player: starting the
  board pauses the player and vice versa.
- Every deck shows its moment in the views (markers) and has small meters (M11).
- A built-in layout *Listen*.
- Later, maybe: tempo matching by time-stretching, for mixing songs of different tempi.

**As built.**
- **Spike** (done first): `QAudioSink` in pull mode reading a Python `QIODevice` that renders numpy
  blocks runs at real-time rate. It calls `readData` from the thread that owns the sink. In the GUI
  thread, 120 ms stalls every 300 ms dropped delivery to 80 %. In a dedicated `QThread` it kept
  full rate even with the main thread holding the GIL in pure Python. Hence: sink and device live
  in an audio thread (`AudioEngine`); the window talks to it through queued signals; stopping is a
  blocking queued call, so the sink is deleted in its own thread at quit.
- `audition.py` (no Qt): `DeckSpec` (what panels send), `Deck`, `Mixer` (origins and ramped gains
  for all three modes, alignment by origin, loops, loudness gains, soft limiter, `snapshot`),
  `decode_excerpt`, `loudness_db`, `apply_pan`, `beat_loop`, `typical_moment`.
- `gui/audition_panel.py`: `AuditionPanel` with one `DeckRow` per deck; excerpts decoded by two
  worker threads. Keys 1–6 are application shortcuts enabled only while the board plays.
- Wiring: `AppState.send_to_decks` / `deckRequested(specs, replace)` from Songs (context menu),
  3D view (Shift+click a moment or a state node), Similar passages, Compare two songs (aligned
  pair: the path made monotonic in A), Similar songs and States (Shift+click). The panel shows
  itself below the views when filled.
- While playing, the sounding deck is published as `current_track`/`position` (so the playhead,
  Timelines and Meters follow it), and all decks via `AppState.decksChanged`. The 3D views draw
  squares at the deck moments. The decks' small meters are their RMS in the mixer.
- Exclusivity: the board pauses the player when it starts; `Player.playingChanged(True)` pauses the
  board; `Player.other` lets Space pause the board.
- The focus is left alone while decks switch (the one-song panels would otherwise redraw on every
  switch); the playhead and Meters follow the sounding deck.

### M13 – The song map (done)
Every other view follows songs beat by beat. The **Map** panel shows each song of the selection as
**one point**, placed by a **perspective** (the measures ticked), so songs that sound alike from
that perspective lie close together. Points are coloured by a statistic or a group, groups are
outlined by their convex hulls, and the map is used like the other views (focus, play, decks,
picking songs).

**Song summaries** (`analysis/profiles.py`). Each song is summarised once from its stored per-beat
features, weighted by beat duration, silent beats left out (the spaces' silence rule):
- the eight scalar measures: 10th percentile, median, 90th percentile (typical level and range);
- spectral shape: mean mel spectrum, its average level removed (as in the spaces);
- timbre: mean and spread of the MFCCs (without c0);
- harmony: mean chroma; a key-free version (rotated so the strongest pitch class comes first);
  tonal clarity (strength of the chroma average on the circle of fifths, as the Meters wheel);
- tempo (stored), duration and year (tags).

Every statistic has a label and unit ("Brightness, median (Hz)"), formatted like the Meters.
Summaries are stored once for the whole catalog (one file keyed by song, stamped with the feature
file's modification time), so selections cost nothing and switching is instant. Missing or stale
summaries are computed when asked for (about 2 ms a song, in a background job in the window), so
no extra step is added to the analysis.

**From perspective to positions** (`analysis/songmap.py`).
- Perspective: tick boxes for the measures (as for spaces), plus *Tempo* and *Sound states
  (current space)*. Statistics are standardised across the selection's songs, capped at ±4
  spreads (one odd song cannot take an axis), and weighted by block so every measure block has
  the same total variance (64 mel bands do not outvote three loudness values).
- Sound states: each song's share of time per state in the current space, square-rooted
  (Hellinger distance, close to the Jensen–Shannon distance of the Songs tab), so it joins the
  same pipeline.
- Two layouts:
  - **Axes**: x, y (and z in 3D) are statistics chosen by the user, in real units, with ticks in
    Hz, dB, BPM… Optional 10th–90th percentile whiskers per song, reference lines (planes in 3D)
    at the selection's medians, and the correlation of x and y in the status line. Positions
    use only the chosen statistics; the perspective still drives nearest songs and the matrix.
  - **Map**: PCA of the perspective vectors; axes are the main directions in which the songs
    differ, named from their strongest ingredients ("1st (41 %): louder, brighter ↔ quieter,
    darker"), signs fixed so the map does not flip when the perspective changes. Optional
    arrows (correlation biplot): each statistic points to where songs high in it lie, its
    length is how well the map shows it; only the longest ~10 are drawn. The status line gives
    the coverage ("this map shows 58 % of how these songs differ").
- PCA rather than MDS or UMAP: linear and explainable, cheap for 10,000 songs (a distance matrix
  would be ~800 MB), and the same method as the spaces.

**The panel** (`gui/map_panel.py`), with a **2D / 3D** switch sharing every setting.
- 2D (pyqtgraph): the usual frame, zoom limits and colour bar.
- 3D (pygfx, via a small shared `gui/scene3d.py`: canvas, camera, orbit, picking, image saving,
  closing the canvas first): perspective, optional drop lines to a floor grid with ticks,
  labels painted by Qt (`gui/labels3d.py`), buttons to look down each axis (looking down z is the 2D view of x and y),
  Home. The 3D views themselves are left as they are in M13.
- Points: coloured by a group or any statistic (colour bar); the focused song ringed, the playing
  one marked; songs shown in the Songs list stand out, the others dim; names on hover, for the
  focused song, and for all when there are few.
- **Groups and hulls**: group by none, artist, album, genre, decade or saved selection. A group of
  three songs or more gets a see-through convex hull in its colour (a closed surface in 3D,
  scipy `ConvexHull`), labelled at its centre; two songs a line, one song nothing; coplanar groups
  in 3D a flat outline. A legend list ticks which groups are outlined (all, or by default the
  focused song's group and those ticked). Clicking a hull or legend entry shows its songs.
- Interaction: hover for name and values; click focuses; double-click plays; Shift+click sends to
  the decks; Ctrl+drag a rectangle picks songs (in 3D, by projecting all songs, hidden ones
  included) → *Show these songs* or *New selection from these songs*.
- **Distance matrix**: song × song distances in the perspective, ordered by hierarchical
  clustering (optimal leaf order) so groups show as blocks; names on the axes; up to ~1,500 songs.
- **Nearest songs** to the focused song in the full perspective (not the 2–3 shown axes), with
  Play and Send to decks.
- Settings per panel. The panel joins the built-in layouts, plus a layout *Songs map* (Songs,
  Map, Audition). Later in M13: **View → New map**, more Map panels side by side (as M8's views).

**Order**:
1. **Spike**: summaries for the test library, Map and Axes scatters off-screen for a few
   perspectives (do albums and artists group sensibly?), load time for all feature files
   (projected to 10,000 songs), and translucent hull meshes in pygfx (a dozen groups with a few
   thousand points: clear, and fast to render?).
2. Summaries: storage, computing on demand, tests.
3. Perspective vectors, weighting, PCA, Hellinger, tests.
4. The panel in 2D: Axes, then Map with arrows.
5. Groups, hulls, legend, colour by statistic.
6. Interactions: focus, play, decks, rectangle picking, new selection.
7. 3D: canvas, both layouts, depth cues and fixed views; hull surfaces; rectangle picking.
8. Distance matrix and nearest songs; New map.
9. Docs and smoke tests.

**Spike results** (45 songs, four albums, 19,629 beats):
- Loading every feature file and summarising took 0.07 s, about 20 s for 10,000 songs, so
  summaries could even be recomputed on the fly; storing them still saves that wait.
- How well albums separate (mean distance to the album's centre ÷ mean distance between album
  centres; lower is better): dynamics 0.35, all measures 0.40, timbre 0.55, spectrum 0.84,
  key-free harmony 1.84 (no separation: these albums do not differ in kind of harmony). The
  Axes layout brightness × loudness alone gives 0.31. Coverage of the Map layout: 39–74 % in 2D,
  51–83 % in 3D, lowest for harmony and all measures, so 3D and the coverage figure both matter.
- Hulls follow the extreme songs: one atypical song stretches its album's hull (Felt Mountain in
  timbre). Outlines keep this honest, but the legend should allow outlining only chosen groups.
- pygfx: twelve translucent hull meshes with 3,000 points render in 2 ms a frame; clear for a few
  groups, muddy when a dozen overlap (so by default only chosen groups are outlined). Hull edges
  should be drawn only between faces that are not coplanar (scipy splits flat faces into
  triangles). In pyqtgraph, hulls are filled polygons (`QGraphicsPolygonItem`), not curve fills.

**As built.**
- `analysis/profiles.py`: `Stat`, `stat_columns`, `summarise` (153 columns: scalar percentiles,
  spectral shape, MFCC mean and spread, key shares, key-free shares, tonal clarity, tempo,
  duration), `Profiles`, `ProfileStore` (one `profiles.npz` per feature config, rows stamped with
  the feature file's mtime, signature of version, silence threshold and columns; computed on demand
  under a lock, written atomically, reloaded when another store wrote it). `Project.song_profiles`;
  a scan forgets removed songs. Summaries are computed directly for up to 100 stale songs, in a
  background job above that.
- `analysis/songmap.py`: items and presets, `perspective_matrix` (standardise, cap ±4, block
  weights, Hellinger for states), `song_map` (PCA by SVD, fixed signs, coverage, correlations,
  axis words, `arrows` one per `arrow_group`), `group_songs` (genre splitting, a group for missing
  tags), `outline` / `outline3d` (coplanar faces merged; flat and collinear groups handled),
  `distance_matrix` (average linkage, optimal leaf order, up to `MAX_MATRIX` = 1 500), `nearest`.
- `gui/map_panel.py`: `MapPanel` (Map/Axes × 2D/3D/Matrix, perspective menu that stays open while
  ticking, statistic axes with tick labels in units, arrows with labels placed apart on screen,
  ranges and medians, hulls with a legend, colour by group/plain/statistic with a colour bar,
  Ctrl+drag picking with *Show*, *Add*, *New selection…*, *Send to decks*, the matrix with a group
  strip, nearest songs). Settings are saved per panel key, so extra maps keep their own.
- `gui/scene3d.py`: `Scene3D`, a pygfx widget with Z up, orbit controls, click/double-click/hover
  signals, Ctrl+drag rectangle on a screen overlay, `home`, `look_along`, `project`. The 3D views
  were left on their own code; moving them onto `Scene3D` is a later refactor.
- Layout *Songs map* (Ctrl+8); the Map is pinned right in the other layouts. **View → New map**
  adds docks registered as layout extras (`Docking.add_extra`, saved as `docks_extras`), restored
  at start.
- Fixes on the way: a one-item list comes back from QSettings as a string (`layout.str_list`);
  pyqtgraph colormaps from `pg.colormap.get` are shared, so a reversed map is built anew, never
  reversed in place; with a locked aspect `setRange` is repeated after layout; rendercanvas's
  call-later thread is turned off (`_use_call_later_via_thread = False`), which removed an
  intermittent error at exit; `QMenu.exec` cannot be patched in PySide, so the panel opens menus
  through `_exec_menu` (tests replace it).
- Tests: summaries, perspectives, groups and outlines, outlines in 3D, the matrix order.

### M14 – Pitch across octaves (done)
Chroma folds every octave into 12 pitch classes, so register is lost: a bass line on A and a
violin on A count alike. It is also blurred in the bass: the STFT's bins are 10.8 Hz apart, which
is wider than a semitone below about 180 Hz (F3), so bass notes smear together. M14 adds pitch over
the whole range, both as **energy** per semitone (what sounds, overtones included) and as **note
estimates** (the notes that would explain it), and shows it in the measures, spaces, map, timelines
and meters. Every song is analysed again (feature version 3).

- **Analysis** (`features/pitch.py`, no Qt):
  - a variable-Q transform (`librosa.vqt`, ERB-like γ) from C1 (32.7 Hz) to B7 (3.95 kHz):
    7 octaves, 84 semitones, 3 bins a semitone (for tuning), on the frames of the other features
    (hop 512). Constant-Q windows are about 1.6 s long at C1; the variable-Q shortens the low ones;
  - **energy**: the power of each semitone (its three bins), in dB;
  - **notes**: the harmonic part of the VQT (harmonic–percussive separation by median filtering,
    so drums do not become notes); the magnitude with the broadband background removed (a running
    mean over 1½ octaves subtracted); then a non-negative fit to 84 note templates (12 partials,
    amplitude 0.6^(h−1), placed at 12·log₂h semitones on the fine grid), with a small sparsity
    term, all frames at once by multiplicative updates; then a 5-frame median in time;
  - stored per beat (beat means), as the groups `pitch` (energy, 84) and `notes` (84); the
    `chroma` group becomes the notes folded into one octave (clean bass);
  - the same, per frame, in `frames.py`, for the meters and timelines.
- **Measures** (`embedding/measures.py`):
  - **Pitch** (vector, its own block): the note estimates as shares of the beat's notes;
  - **Bass** (vector, its own block): the pitch classes of the notes below C3 (12), so the bass
    line's harmony counts on its own (root, inversions);
  - **Register** (scalar, shown as a note name): the weighted mean pitch of the notes. It differs
    from brightness, which noise and drums also raise;
  - **Pitch spread** (scalar, semitones): how widely the notes spread around the register;
  - a standard space *Pitch* (pitch and bass), fitted with the others.
- **Elsewhere**: summaries and the Map get register and spread (10th, 50th and 90th percentiles),
  octave shares and bass pitch classes, with words ("low register", "wide range", "bass on E");
  state names say the register and the bass; Timelines and the 3D surface show *Pitch energy* and
  *Notes* over time, like a piano roll.
- **Meters**: the Harmony meter's bars and wheel get two more modes, each showing energy or notes:
  - **Grid**: 12 pitch classes across, 7 octaves up: chords read as columns, register as rows;
  - **Spiral**: the chromatic circle with the octaves winding outwards, the low ones inside;
  - both mark the register and the lowest strong note. Register and pitch spread are new needles
    on the Levels meter, as scalar measures.

**Spike results** (five songs: bass-led rock, solo piano, harp, rock, orchestra):
- Per song: decoding 0.05–0.2 s; today's features 0.15–0.5 s; VQT 0.10–0.14 s (the CQT takes
  0.2–0.45 s, as its low windows are longer); harmonic–percussive separation 0.35–0.55 s; note
  fit 0.1 s. Analysis takes about twice as long as now.
- The VQT is sharper in time than the CQT in the lowest octaves, where the CQT smears a band
  over the whole song.
- Note estimates from the full spectrum turn drum hits into notes. From the harmonic part they show
  the bass riff of *Another One Bites The Dust* as a clean line near E1–A1, and Tatum's stride
  bass, chords and runs up to C7. Sparsity and the median remove most of the rest. In the lowest
  octave, the rumble of an old recording still leaves a faint smudge.
- Normalising each frame on its own makes quiet frames look like loud ones; normalise per song.

**Step 1 findings**:
- The fit works on linear magnitudes. On a log level a note's overtones flatten out and the fit
  explains them as extra notes: a lone A2 put 34 % of its weight on A3 and on E4 (log), 1 %
  (linear). On real songs the linear fit also removes the faint notes the log fit scattered over
  the upper octaves and the rumble of old recordings in the lowest octave. Notes are stored as
  magnitudes and shown through a square root.
- The harmonic–percussive mask computed per semitone instead of per fine bin: 3.5 times faster,
  nearly the same notes (correlation 0.96).
- Chroma folded from the notes against `chroma_stft`, on 19 songs of known key (Krumhansl–Kessler
  profiles): 10 keys found against 8, and a clearer fit in most songs (e.g. *Here Comes Your Man*
  0.95 against 0.83 for the best key's correlation). Folding the square root of the notes found
  the same keys less clearly. So `chroma` is now the folded notes.
- Cost: about 1 s of processor time per 4-minute song (0.6 s before); the pitch analysis about
  0.4 s of it, plus a one-off second for the first song in each process.

**Step 2 findings**:
- Register and pitch spread form a block of their own ("register"), not part of "dynamics": the
  *Dynamics* space and preset stay the eight measures of dynamics and texture.
- Pitch is the square root of each note's share (Hellinger, as the Map's sound states), so a few
  strong notes do not swamp the rest; bass is the notes below C3 folded, as shares of all the notes,
  so it carries both the bass's pitch classes and how much bass there is.
- The note fit leaves a few percent here and there; weighted by magnitude they pulled a lone A2's
  register to 45.9 (B♭2). Register and spread leave out notes below a tenth of the strongest.
- Segments without notes (drum breaks, noise) take the song's median register and spread.
- Chords give a small phantom root an octave below (3–7 % of their weight in synthetic tests), so a
  B♭3 chord adds a little B♭2 to the bass. "Bass on X" in state names needs the state's bass to be
  at least typical and one pitch class to hold 40 % of it.
- On 16 songs: registers from F♯2 (Noism, distorted) to D4 (Tatum's solo piano); the *Pitch* space's
  first components are register, pitch spread and bass; the Map's *Pitch* perspective shows 49 % of
  the differences in 2D.

**Step 3 findings**:
- Timelines: *Pitch energy* and *Notes* are image tracks of the stored groups (per beat) or of the
  per-frame analysis, one row per semitone with every other C named (all seven crowd a short
  track); notes are shown through a square root, with zero at the bottom of the scale; a *Pitch*
  preset (pitch energy, notes, bass, register). Register curves, alone or across songs, have note
  names on their axis. Several-songs mode compares curves only, so register and spread joined it
  as scalar measures, without changes.
- The 3D surface shows *Pitch energy* and *Notes*, with C1 … C7 along the band edge.
- A song's last beat can be long (the final chord ringing out, 4.9 s in *Tiger Rag*): its bass and
  notes are real, not a fade-out artefact.

**Step 4 findings**:
- The Harmony meter's modes: *Bars*, *Circle of fifths*, *Octaves: grid*, *Octaves: spiral*; a
  second menu (shown only for the octave modes) picks *Notes* or *Energy*. Ballistics switch
  between 12 and 84 values on their own (a new shape resets them).
- Scaling per song: notes through a square root over their 99.5th percentile; energy linear over
  the top 36 dB (50 dB lit nearly every semitone at once: overtones and reverberation fill the
  grid). Cells and dots take the circle-of-fifths hue, more saturated and opaque the stronger the
  note: the pastel colours of the wheel alone were too faint against a light background.
- Marks: the register (dashed line with its name on the grid, a diamond on the spiral) and the bass,
  the lowest note at least 0.3 of the strongest (outlined). In *Tiger Rag* at 40 s: bass E2,
  register E♭3. Register and pitch spread had already joined the Levels meter in step 2, as scalar
  measures.

**As built.**
- `features/pitch.py`: `vqt` (C1–B7, 3 bins a semitone, tuned per song with
  `librosa.estimate_tuning`), `semitone_db`, `templates`, `notes` (harmonic–percussive mask per
  semitone, background removed, template fit, median), `fold`, `pitch_groups`; the measure helpers
  `has_notes`, `register`, `spread`, `shares`, `bass_classes`; `note_name`, `note_labels`.
- `features/extract.py`: groups `pitch` and `notes`; `chroma` is the folded notes; feature version 3.
- `embedding/measures.py`: measures `pitch`, `bass`, `register`, `pitch_spread`; tuples `DYNAMICS`
  and `PITCH`; six standard spaces (all, harmony, timbre, spectrum, pitch, dynamics).
- `analysis/profiles.py`: summaries version 2, 179 columns (octave shares, bass amount and pitch
  classes, register and spread percentiles). `songmap.py`: the *Pitch* preset and its words.
  `state_names.py`: register, spread and bass words. `timeline.py`: the *Pitch* track group, the
  *Pitch energy* and *Notes* image tracks.
- `gui/timelines_panel.py`: the *Pitch* preset, note-name ticks; `gui/spectrogram3d.py`: the two
  new surfaces; `gui/meters_panel.py`: the octave modes of `HarmonyMeter` and the *Notes*/*Energy*
  menu (saved as `meters/pitch_source`); `gui/dialogs.py`: the fit dialog's register column.
- Tests: notes of synthetic harmonic tones across octaves, the pitch measures, summaries, state
  names in a pitch space, timeline series and meter readings that find the notes played.
- Libraries analysed before M14 need **Update library** (re-analysis and a refit of the spaces);
  the old feature and embedding folders can be deleted.

### M15 – Shadow voice (done)
While a song plays, a second voice plays stretches of *other* songs that are close to it in
a space, switching to a new match on a schedule and crossfading between pieces. You hear what
"similar" means in each space; at short blocks it becomes a collage, which is a sound of its own.

**Spike** (scratchpad `shadow/shadow.py`; the user's library, 316 songs; 60 s of *Slippery
People* and *Canto De Ossanha*; timbre and harmony; blocks of 1, 4 and 32 beats; shadow 8 dB
below the main song, panned right): interesting by ear, the 1-beat collage included. Timbre
matches are plausible (a harp piece finds other harp pieces; Talking Heads finds Talking Heads and
Queen); harmony matches come from many more songs. Rendering a minute takes about a second.

- **Matching** (`shadow.py`, no Qt): the playing song cut into **blocks**, each matched to an
  aligned passage of another song (block of n beats ↔ n consecutive beats, mean distance in the
  space's full coordinates; candidates from the nearest neighbours of a few beats of the block):
  - **switch every** 1, 2, 4, 8, 16 or 32 beats, or **at changes of sound state** (blocks follow
    the main song's states);
  - **space**: the toolbar's, or one chosen;
  - **pool**: the selection, the checked songs, an artist or an album (as the 3D cloud); optionally
    leave out the playing song's artist; other versions of the same title always left out;
  - **stickiness**: keep continuing the current shadow song while it is nearly as close as the best
    match (fewer cuts where the music allows);
  - **no repeats**: a song is not used again within the last N blocks;
  - **fit**: *cut and fill* (default): a piece plays only its matched beats, cut at the block's
    end if they are longer; if they are shorter, the gap is filled by the next-best match for the
    same main beats (gaps under about 60 ms let the piece run on instead); *free*: a piece plays
    the block's length from its matched moment, as in the spike.
  The whole song's plan is computed in the background (a few seconds) when the shadow is turned on
  or the song, space or options change.
- **From the walks (M16), added in step 1b**, in a matching engine shared by both (`matching.py`):
  - **smoothness (look back)**: a candidate is scored on two things, its closeness to the main block
    and how well it **joins the previous shadow piece** (its preceding beats against what the
    shadow just played, older beats weighing less, as the walks' junctions), with a weight between
    them; look back 0–8 beats is the smoothness knob. Replaces stickiness, which barely acted;
  - **adaptive blocks**: besides every N beats and at state changes, blocks of *min*–*max* beats,
    cut where the next match (and its join) is best within that window;
  - **variety**: pick among the best k matches, with a seed (a different shadow each time, still
    reproducible);
  - **presets** (Collage, Patchwork, Drift, DJ-like, Custom), as for the walks;
  - **crossfade in beats** as well as milliseconds, up to a beat;
  - **window search**: matches found by a nearest-neighbour search on whole windows of beats (the
    block's beats, and the look-back beats, stacked and weighted as one vector), not on a few probe
    beats scored afterwards, so long blocks and long look-backs match closely.
- **Sound**: each piece follows the main song's loudness block by block; a **balance** control
  sets the shadow against the song: from the middle towards the shadow it raises the shadow, and
  past a point also lowers the main player's volume (which it can do, though it cannot pan), as a
  song panned aside did in the spike. Pan (default fully right), crossfade (from a cut with a few
  ms against clicks, up to a beat). Default: the shadow as loud as the song, fully right: at 8 dB
  under, with the song centred (the live player cannot pan it), the shadow was hard to hear.
- **Live voice** (`gui/shadow_panel.py`): its own audio output (as the Audition decks), following the
  main player: pauses, seeks and stops with it; pieces decoded a few seconds ahead. The main song
  stays on the current player, which cannot pan, so only the shadow is panned; the two outputs are
  not sample-locked (tens of milliseconds of drift).
- **Shadow panel** (new dock) with the options, an on/off toggle also in the transport bar, and the
  **now playing** line (*Artist – Title @ 1:23*; click to play that song). The **3D view** marks the
  shadow's point beside the playhead. **Export** renders the playing song with its shadow to a WAV
  file, offline.
- Later: *stretch* fit (each piece time-stretched to the block's length, pitch kept, so the
  shadow keeps the main song's beat); the main song through our own mixer (panning both,
  sample-exact sync).

**Step 1 findings** (`shadow.py`; the user's library, *Slippery People*):
- A whole song is planned in 1–2 s (1-beat blocks: about 900 pieces); the neighbour index is built in
  hundredths of a second; a minute renders in about a second.
- Sound states change almost every beat, so switching *at state changes* was nearly switching every
  beat (714 pieces against 904). A change now starts a block only once the current block has lasted
  `min_block` beats (default 4; 233 pieces); shorter runs of other states join it.
- Silence always cuts a block and is never shadowed (a silent intro is one long segment, which a
  minimum block would otherwise merge into the music).
- *Cut and fill* fills 40–50 % of blocks: matched passages are often shorter than the main block (a
  slow song against faster ones).
- *No repeats* first searches wider for other songs (up to 1 280 neighbours per probe beat) and
  lets a recent song repeat only if nothing else matches.
- Stickiness 0.2 rarely continues a passage (about 1 % of blocks): the default may need raising
  once heard live.

**Step 1b findings** (`matching.py`, `shadow.py`; the user's library, *Slippery People*, timbre):
- Window search: a window is described by the means of up to 4 sub-windows (prefix sums), one table
  per window length (lengths rounded down to 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64; 3 tables
  cached, about 40 MB each), searched by brute force in float32. scikit-learn's brute-force search
  kept float64 copies and large temporaries (peak 720 MB); the own search, 16 queries at a time
  with tables built in chunks, peaks at about 410 MB including 190 MB for Python, the libraries and
  the space. Every preset plans a whole song in under a second.
- A strong join weight kept the shadow on one passage for good (the DJ preset stayed on one song for
  90 s: a continuation always joins perfectly). A **longest run** (`max_run`, 32 beats; DJ 64)
  makes the shadow move on.
- Presets, 60 s from 0:30 (DJ 90 s): Collage 177 pieces from 77 songs; Patchwork 48 from 28; Drift
  22 from 14 (5 continued); Sections 41 from 23 (8 continued); DJ 3 pieces of about 22 s from 3
  songs; Drift without look back 21 from 18 (none continued).

**Step 2 as built** (`shadow.py` `ShadowStream`, `gui/shadow_panel.py`):
- The live voice is a `ShadowStream` (no Qt): its own clock in the playing song's time, pieces
  decoded 6 s ahead by three threads (the same `piece_audio` as the offline render, which it
  matches sample for sample), pieces left 1 s behind forgotten. A piece not decoded in time is
  silent until it is, then fades in over 5 ms (as after a seek). Level changes ramp over a block.
  It plays through the Audition board's `AudioEngine` (any object with `render(n)`), in its own
  audio thread.
- It follows the main player only (the board publishes positions too, and leaves the current track
  on a deck's song): it sounds while the player plays the planned song and is moved to the player's
  position when they drift more than 0.15 s apart (seeks, tour excerpts). In the smoke the two kept
  within a few hundredths of a second.
- Plans are made in one background thread (cancelled when superseded), the matcher kept while the
  space and pool stay; a change of option replans after 0.3 s, and the old plan plays until the new
  one arrives (a new song silences it at once).
- **Balance** is a crossfader: in the middle both voices at full level (the shadow as loud as the
  song, the default); towards one end the other voice goes down by up to 30 dB, and is off at the
  end. The song goes down through the player's volume (`Player.duck`, under the user's volume);
  the shadow's output follows the user's volume too. Raising the shadow above the song, as first
  planned, would only push it into the soft clip, as its pieces already match the song's loudness.
- The panel: on/off (also in the transport bar), preset (Custom once an option differs; seed and
  "not its artist" kept across presets), space (the toolbar's or one chosen), songs (all, checked,
  an artist, an album, as the 3D cloud), blocks, every / min / max, fit, crossfade in ms or beats,
  look back and join, variety and seed (New), no repeats, longest run, balance, pan. All kept in
  the settings except on/off (off at start). Default preset: Patchwork.

**Step 3 as built**:
- `AppState.shadowChanged` publishes the shadow's song and moment (the piece at the player's
  position) while it sounds, None otherwise. Every 3D view marks it with a triangle in that
  song's colour, at its moment in the view's own space, tied to the playhead by a faint line.
- The **now playing** line: *Artist – Title* (in its colour) from where the passage starts, its
  distance, and whether it continues the previous passage or fills a block; clicking the song plays
  it in the player from the shadow's moment (it then gets a shadow of its own).
- **Export** (a menu: the song with its shadow, or the shadow alone) renders the plan heard, with
  the balance and pan as set, to a WAV file in the background (the folder is remembered; at quit
  an export is finished first). In the smoke, 2¼ minutes of Drift were saved within 5 s.

Order:
1. Matching and offline rendering (`shadow.py`): blocks, aligned passages, pool, stickiness, no
   repeats, cut and fill; tests on synthetic songs.
1b. The shared matching engine (`matching.py`): window search, junction scoring (look back), variety
   with a seed, the best cut within a window; the shadow uses it (smoothness instead of stickiness,
   adaptive blocks, crossfade in beats, presets); comparison renders.
2. Live voice and the Shadow panel; transport toggle.
3. The 3D mark, the now-playing line, Export.
4. Docs and smoke tests.

**As built.**
- `matching.py` (no Qt): `Corpus` (window descriptors, cached float32 tables, `candidates`,
  `aligned`, `junction`) and `pick`; shared with M16's walks.
- `shadow.py` (no Qt): `ShadowOptions`, `PRESETS`, `ShadowMatcher` (blocks, plan), `ShadowPlan`
  and `Piece`; `piece_audio`, `render_shadow`, `render`, `render_alone`, `write_wav`;
  `balance_gains`; `ShadowStream` (the live voice).
- `gui/shadow_panel.py`: the panel, its planner thread and export thread, the voice following the
  player; `Player.duck` and `Player.volumeChanged` (the Audition board now follows the user's volume,
  not the ducked one); `AppState.shadowChanged`; the 3D views' triangle and link; the transport
  bar's Shadow button; the Shadow dock in every layout (tabbed with Audition in *Listen*, pinned to
  the bottom elsewhere; arrangements saved before it pin it to the bottom).
- Tests: plans on synthetic songs (copy match, no repeats, joins, longest run, variety, state and
  adaptive blocks, cut and fill, presets, crossfade in beats, empty pool), offline renders and
  balance gains, and the live stream against the offline render (seeks, a cold start, level, pan).
  Off-screen smokes on a 16-song library: following the player (play, seek, pause, a new song,
  another space), presets and Custom, balance, the 3D mark, the now line and its click, both
  exports, every layout, and an arrangement saved before the panel existed.
- Not done: the *stretch* fit and the song through our own mixer (both under "Later" above).

### M16 – Walks: songs made of other songs (done)
From a starting beat, play on and keep **continuing with the most fitting beat of any song** of the
selection, so a new piece of music is stitched together from consecutive pieces of others (in the
spirit of concatenative synthesis, "musaicing", and of the Infinite Jukebox, here across songs and
steered through the space).

- **Continuation, not resemblance.** Jumping to the beat most similar to the *current* one circles
  inside a cluster (A → B → A, or ten near-identical beats) and loses any sense of moving on.
  Instead, at each beat the walk either carries on in its song or jumps to a beat of another song
  that is similar to **what would have come next** (the current song's next beat; better, its next
  few beats against the candidate's, as aligned passages), so a jump sounds like a continuation.
- **Junctions**: a candidate beat is scored on both sides of the cut, as a weighted mean of
  distances in the space:
  - **look ahead** (1, 2 or 4 beats): what would have come next against the candidate and its
    following beats;
  - **look back** (0, 1, 2, 4 or 8 beats): what was just played against the beats before the
    candidate in its own song;
  - each beat further from the cut weighs 0.75 of the previous one. Look back is the **smoothness**
    knob: longer is smoother but less varied (fewer candidates, more similar songs).
- **Piece length**:
  - *fixed*: a jump every 1, 2, 4 or 8 beats, whatever the junction;
  - *adaptive*: a piece lasts between *min* and *max* beats and is cut at the **best junction within
    that window** (looked over in advance). Waiting for the first junction that passes a threshold
    was worse: with strict settings nothing passed and every jump was forced at *max*. A threshold
    ("only the best X % of junctions") can still limit jumps to good ones.
- **Variety**: pick among the best k candidates (k = 1 is deterministic), with a **seed** so a good
  walk can be replayed. Greedy and random among the best few sounded alike in the spike, so they
  are one setting.
- **Crossfade** at jumps: from a few milliseconds to a beat (equal-power).
- **Presets** (and *Custom*):

  | Preset | Piece length | Look back / ahead | Crossfade |
  |---|---|---|---|
  | **Collage** | fixed 1 beat | 0 / 1 | 8 ms |
  | **Patchwork** | fixed 4 beats | 0 / 2 | 20 ms |
  | **Drift** | adaptive 4–16 | 4 / 2 | 40 ms |
  | **Wander** | adaptive 2–8 | 1 / 2 | 40 ms |
  | **DJ** | adaptive 16–64 | 8 / 4 | 1 beat |

  each with a space (the toolbar's by default; e.g. timbre to "stay with the sound").
- **Momentum** (later option): prefer candidates that keep the walk moving in the direction it has
  been heading in the space, so it travels rather than jitters.
- **Anchor** (later option): pull the walk back towards the starting song or a chosen region (a
  song, a state, a point in the 3D view), with a strength, so it does not drift away for good.
- **Guard rails**: no beat played twice; a song not reused within the last N pieces (6 in the
  spike); the pool (the selection, checked songs, an artist or an album; optionally other songs
  only); no dead ends: candidates need their look-back and look-ahead beats audible in their own
  song, and at a song's end or before silence the walk jumps.
- **Tempo**: beats at their own lengths (*free*, the default: preferred by ear), or **stretched to a
  common beat length** (pitch kept), the walk's tempo set or taken from the starting song.
- **Similarity by space**: junctions judged in one space, with optional compatibility from others
  later: key (harmony), tempo, loudness.
- **Start**: the playing moment, a beat, a sound state, or a click on an empty spot of the 3D view
  (its nearest beat).
- **Journeys**: walk *from song A to song B*: a shortest-path search over good junctions builds a
  bridge through intermediate songs (a DJ-like transition). Or waypoints clicked in the 3D view, the
  walk routed through them.
- **Seeing it**: the walk drawn live in the 3D view as a path hopping between songs (coloured per
  song), and a strip of its pieces (*song @ time*, length; click to play the original there).
- **Keeping it**: export a WAV; save the **recipe** (the list of pieces: small and exact); reload a
  recipe, re-roll from a chosen piece on, remove a piece; send the pieces to the Audition decks or
  make a playlist of the songs used.
- **Engine**: M15's shared matching engine (`matching.py`, step 1b): window search, junction
  scoring with look back and ahead, variety with a seed, the best cut within a window, presets,
  crossfades, offline rendering. The window search matters most here: in the spike, long contexts
  (look back 8) were matched loosely (the neighbours of one beat, scored afterwards) and sounded no
  smoother than look back 4. Playback is stitched audio, so it runs through
  our own mixer (as the Audition decks), which is also the step towards playing the main song
  through our mixer (left for later in M15).

**Spikes** (scratchpad `walk/`; the user's library, 316 songs, "all" space; 60 s walks, recipes
beside the WAVs):
- From *Slippery People*: jumping every beat (greedy, or random among the best 5) makes a collage
  of about 125 pieces from about 90 songs, interesting in itself; "carry on, then jump" made 4
  jumps, close to continuations but not seamless. Free beats were preferred to stretched ones
  (stretching short beats smears them); both are interesting.
- From *Here Comes Your Man*: fixed 1, 2 and 4 beats go from chopped to phrases; adaptive walks
  judged on both sides of the cut with a 40 ms crossfade join better. Look back: 2 starts sounding
  smoother, **4 is smoother and the most fun**, 8 not much smoother than 4 (the loose search
  above). Cutting at the best junction within the window sounded better than the first good
  enough one. DJ walks (pieces of about 45–64 beats, a 1-beat crossfade) work like DJ moves.

**Since M15**: the engine is in place (`matching.py`: window search, junctions with look back,
variety with a seed), and so is the live player of pieces (`shadow.ShadowStream`, decoding ahead
and crossfading). A walk is a list of pieces on its own timeline, which that stream plays as it
is, its clock then the master (no main song to follow). Look ahead, the "would have come next"
side of a junction, is new: an aligned comparison of the next beats of the song being left with
each candidate and its following beats, through the same window search.

Order:
1. **Walk planning** (`walk.py`, no Qt): options and presets; look ahead and look back; fixed and
   adaptive pieces (the best junction within the window, an optional "best X %" threshold);
   variety with a seed; guard rails (no beat twice, no recent songs, the pool, other songs only, no
   dead ends at a song's end or before silence); a walk of a given length from a start beat,
   planned in chunks so it can also go on endlessly. Pieces in the shadow's form, rendered by the
   same code. Tests on synthetic songs; comparison renders from the user's library (the spike's
   starting songs, every preset) to check by ear against the spike.
2. **Stretch** (shared with the shadow, in `piece_audio`): pieces time-stretched with the pitch
   kept; walks to a common beat (set, or the starting song's), the shadow to each block's length
   (so it keeps the song's beat). A short listening spike first, librosa's phase vocoder against
   Rubber Band (better, but a new dependency), on short and long beats; free stays the default.
3. **Walks panel and live walking**: a new dock with the preset and options, space and pool, the
   start (the playing moment, the focused song's typical moment, a sound state; a click in the 3D
   view comes in step 4), play / stop through its own output (the stream), length or endless
   (planned ahead as it plays). The walk, the player and the Audition board never play together;
   while a walk plays, its sounding piece is the program's current song and position (as the board
   does), so the 3D views, Timelines and Meters follow it. A strip of pieces (*song @ time*,
   length; the one playing highlighted; click to hear the original there), a now line.
4. **Seeing it**: the walk drawn in the 3D views as a path hopping between songs, each piece in its
   song's colour, growing as it plays; jumps as thin links. Start a walk from a click on the cloud,
   a path or an empty spot (its nearest beat).
5. **Keeping it**: Export to WAV; save and load **recipes** (the pieces and the options, JSON:
   small and exact, replayable while the songs stay analysed); re-roll from a chosen piece on;
   remove a piece; send pieces to the Audition decks; a playlist of the songs used.
6. **Steering**: *momentum* (prefer candidates continuing the walk's direction in the space),
   *anchor* (pull back towards the starting song, a state or a point, with a strength), and
   **journeys**: from song A to song B by a shortest path over good junctions, or through
   waypoints clicked in the 3D view.
7. Docs and smoke tests.

**Step 1 as built** (`walk.py`; the user's library, 316 songs, "all" space unless noted; 60 s,
DJ 90 s):
- `Walker` (one space and pool; search tables kept) starts `Walk`s; a walk keeps its state (beats
  played, recent songs, its random generator, where it stands), so `more(seconds)` plans on from
  where it stopped: an endless walk is the same walk as one planned at once (tested). Pieces are
  `shadow.Piece`s with their first row and beat count, on the walk's own timeline, in a
  `ShadowPlan` that can grow (`extend`); the shadow's renderer plays them unchanged.
- The window searched around a cut is the look-back beats and the next beats of the song being
  left, as one window: one search covers both sides of the junction; candidates are then scored
  exactly (decay 0.75 per beat from the cut, both sides).
- The song playing counts as recent: with *no repeats* a walk never jumps within its own song. In
  a first try it did, to a repeat of the same chorus, which joins better than anything else.
- The **threshold** calibrates itself on the walk: a window passes if its best jump is within the
  best X % of the windows this walk has seen (after 8). A threshold sampled once from songs as
  they are was too strict: within a walk, the look back spans several songs, so real jumps score
  worse than the sample, and pieces carried on for 65–115 beats.
- Planning a minute takes 0.1–0.3 s (every preset). Pieces and songs per minute, from *Here Comes
  Your Man* / *Slippery People*: Collage 125 / 127 pieces from 90 / 89 songs; Patchwork 32 / 33;
  Drift 14 / 14 (median 9 beats); Wander 28 / 26; DJ 4 / 6 in 90 s (median 46 / 30 beats).
  Median junction distance of Drift 1.14 / 0.94 (the spike's look back 4: 1.21); in timbre 0.27.

**Step 2 as built** (stretch):
- Listening spike (scratchpad `walk/m16/stretch/`): a Drift walk and a Collage stretched to the
  starting song's beat, and a Patchwork shadow stretched to its blocks, by librosa's phase vocoder,
  ffmpeg's `atempo`, ffmpeg's `rubberband` filter and the Rubber Band program's finer engine (R3).
  By ear: librosa not too bad; atempo smears (fast volume modulations). The project is to stay
  portable: ffmpeg's `rubberband` filter is missing from many builds and the Rubber Band program is
  a separate install, so **librosa**, already a dependency. A Rubber Band binding with wheels for
  the three systems exists (`pylibrb`), a possible optional extra later; its licence (GPLv2, the
  project's is GPLv3-or-later) and engine would need checking first.
- `Piece.source_length`: how long a piece lasts in its own song when stretched to `length`.
  `piece_audio` decodes it at its own length (margins scaled) and stretches it (`shadow.stretch`;
  by the intended ratio, so a song ending sooner is not stretched more); the live voice, renders
  and Export all get it. About 46 ms for a 2.3 s piece: the live voice keeps up easily.
- Shadow: a third fit, **Stretch**: each block's matched beats stretched to its length, no fills;
  beyond 2× either way the passage plays free (`MAX_STRETCH`).
- Walks: `tempo` *free* (default) or *stretch*, to `beat` (set, or the starting song's median
  beat), the ratio folded by factors of 2 into [1/√2, √2] (`fold`): stretch ratios 0.74–1.35 in a
  Drift walk from *Here Comes Your Man*. The crossfade in beats follows the common beat.
- librosa's numba code warns of a cast on numpy 2.5 (the result is finite) and of a repeated
  compilation when threads call it together the first time; both are filtered in `stretch`.

**Step 3 as built** (`gui/walks_panel.py`, `gui/space_pool.py`):
- The **Walks** panel: Play / Pause and New walk; preset (Custom once an option differs; seed,
  other songs only and the tempo kept across presets); space and songs (`SpacePool`, now shared
  with the Shadow panel); start (the playing moment, wherever it plays; the focused song's most
  typical moment; a long stretch of a chosen sound state, `StateInfo.where_to_hear`); length
  (endless, or 1–30 minutes); tempo (free or stretch, to a BPM or the starting song's); crossfade;
  pieces (fixed or adaptive, min / max, threshold); look back and ahead; variety and seed; no
  repeats. All kept in the settings. Options apply to the next walk (the status says so).
- A walk is planned 30 s at a time in one background thread (`Walk.more(extend=False)`: the GUI
  thread extends the plan the stream plays), whenever less than 20 s is planned ahead; a walk of a
  set length stops at its end. Its stream's clock is the master; its sounding piece is published
  as the current song and position (through a stretched piece's ratio), so the 3D views, Timelines,
  Meters and Across songs follow it.
- Sound sources take turns through `AppState.soundStarted` ("player", "board", "walk"): each pauses
  when another starts; `Player.others` (was `other`) lets Space pause whichever plays.
- The **strip**: one row per piece (where it starts in the walk, its song in its colour, where in
  the song, beats, ↔ when stretched, junction), the playing one selected and kept in view;
  double-click plays the original song from the piece's start (the walk then pauses, as the player
  starts). A double-click rather than the planned single click: selecting a row should not stop the
  walk. The **now** line names the piece, its number and its junction.
- Off-screen smoke on the 16-song library: a walk from the playing moment (the player pauses), its
  piece published as the current song, Space, resuming, taking turns with the board, a 1-minute
  walk planned to its end and stopping, an endless walk from a state planned on twice, a walk from
  the focused song, a double-click; the Walks dock in every layout and in an arrangement saved
  before it existed (pinned to the bottom).

**Step 4 as built**:
- `AppState.walk` (the walk's pieces as moments: song, start, end in song time) and `walk_index`
  (the piece playing), published by the Walks panel as the walk plays (`walkChanged`). Every 3D
  view draws the pieces played so far, mapped into its own space: each piece's beats in its song's
  colour, a dot where it starts, thin white links for the jumps; the last 400 pieces of an endless
  walk. A **Walk** switch per view (kept in its settings) hides it; the drawing stays after a walk
  ends, until the next one.
- **Ctrl+click** in a 3D view starts a walk from the beat clicked (a path or the cloud), or else the
  audible beat drawn nearest on screen (an empty spot), whatever the panel's start option
  (`AppState.walkRequested`); the Walks panel comes into view.
- Off-screen smoke: the first piece, the walk growing (5 pieces, 4 jumps), the switch, a second
  view in another space drawing the same walk, Ctrl+click on an empty spot starting from the
  nearest beat there, a plain click on nothing doing nothing.

**Step 5 as built**:
- `Walker.resume(pieces, options, avoid, attempt)` rebuilds a walk from kept pieces (re-timed from
  0; played beats, history and recent songs restored), then picks the jump after the last one
  anew (seeded by the seed, the pieces kept and the attempt; never to a row in `avoid` unless
  nothing else is left). `remove(pieces, i)` drops a piece; the one that followed it now has an
  unknown junction (NaN, shown as "—").
- **Strip** (now multi-selection; the playing piece is in bold on a tint and is not selected).
  Right-click offers: *Hear the original*; *Re-roll from here* (another jump into that piece,
  never one already tried after the same piece, and the walk planned on from there; the pieces
  before it are kept); *Remove* (the selected pieces; the walk moves up); *Send to the decks* (up to
  6, cued at the pieces' starts). The rebuilt walk replaces the one playing. The sound stays on its
  piece if that piece is kept, and otherwise goes to the start of whatever replaces it. Edits use
  the options the walk was made with.
- **Keep** menu:
  - *Export as WAV* (the walk as planned so far, rendered in the background);
  - *Save the recipe* (`*.walk.json`: options, space, pool, and pieces with track id, path and
    label, start, length, source length, gain, junction and beats);
  - *Load a recipe*: songs are found by id, or by path when the id no longer matches; rows are
    found again in the space; missing songs are left out and named; its space is chosen if this
    selection has it; its options become the panel's. A loaded walk plays as it was and is not
    planned on, until re-rolled;
  - *Save a playlist of its songs* (M3U, in walk order).
- Fixed: the walk played panned right (the stream kept the shadow's default pan); it is now centred.
- Off-screen smoke: two re-rolls (the pieces before kept, a third destination), removing one piece
  and then two (re-timed; the sound stays on its piece), three pieces sent to the decks, export,
  recipe and playlist saved, the recipe loaded back (same pieces, the panel's options restored,
  ends at its end), and a re-roll of the loaded walk planning on.

**Step 6 as built** (a spike on the user's library first, "all" space, 16 dimensions: best
junction ≈ 0.94, a cut's typical candidate ≈ 1.5; a random beat is about 1.55 from the nearest beat
of any song, so distance to a goal song barely guides a journey):
- **Momentum** and **Anchor** (`WalkOptions.momentum`, `anchor`, 0–1). Each adds a cost between 0
  and its strength, times the cut's median candidate score, to every candidate before the cut and
  the jump are chosen. The junction shown stays the plain one.
  - Momentum: the angle between the walk's heading (the previous piece's mean place → the playing
    piece's) and the candidate's next four beats.
  - Anchor: the distance from those beats to the anchor's beats (up to 256 kept), over a typical
    beat's distance.
  - Drift from *Here Comes Your Man*, 90 s, 3 seeds: anchor 100 % brings the median distance to the
    start song from 1.14 to 0.86 (junctions 1.09 → 1.08). Momentum 100 % takes net travel from 1.40
    to 1.74 (junctions 1.09 → 1.23).
- **Journeys** (`goals`: sets of beats, `song_rows` or `rows_near` a waypoint, ±16 beats) follow
  the walk's own preset and options: a Collage journey jumps every beat, a DJ one every 16–64
  beats. The route search is guided by a **map** (`walk_map.WalkMap`).
  - The map: songs cut into 16-beat regions (about 9,500 here). Edges are the best jump between
    each pair of regions, scored as the walk scores them (its look back and ahead; the cut's
    history is its own song's preceding beats), sampled from cuts every 8 beats. Within a song a
    walk plays on into later regions and leaves only after it has landed. Built once per space,
    pool and look back / ahead, in the planner thread (9–13 s here; the panel says "Preparing the
    map…"), then kept by the `Walker`.
  - `reach(goal)`: per region, the best worst junction with which the goal can be reached after
    landing there (one backward search per cap, 60 caps up to the edges' median). It is optimistic
    (it may wait in a song for as long as it likes), so it only guides.
  - The search: at each jump the 16 most promising routes go on (by their worst junction so far
    and the map's value where they land, plus time), each to its 4 best songs. The jump into the
    goal is scored exactly from every cut of every route at once (`Walker.jumps_into_many`, the
    same scores as `jumps` within float32 rounding), and may wait up to 3 windows of a piece. A
    route costs its worst junction plus 0.004 per second (≈ 0.03 per 16 beats). The search stops
    when routes 30 s longer find nothing better. Variety picks among the best routes.
  - With no route, the goal is given up and counted; after the last goal, 32 beats of it, then
    the end; re-roll and remove keep the goals not yet reached.

  Worst junction, from *Here Comes Your Man* unless noted (the first beam → the map-guided search):

  | To | Collage | Patchwork | Drift | DJ |
  |---|---|---|---|---|
  | *Bohemian Rhapsody* | 0.98 → 0.91 | 1.20 → 1.25 | 1.42 → 1.34 | 1.41 → 1.52 |
  | *Tiger Rag* | 2.08 → 1.53 | 2.38 → 2.01 | 2.31 → 1.72 | 2.45 → 1.76 |
  | *Slippery People* | 0.92 → 0.91 | 1.23 → 1.23 | 1.58 → 1.45 | 1.56 → 1.64 |
  | *Tiger Rag* → *Here Comes Your Man* | 1.98 → 0.99 | 2.05 → 1.15 | 2.01 → 1.26 | 2.46 → 1.66 |

  The first beam's DJ journeys waited minutes in a song (pieces of 186–328 beats); now their
  pieces stay within 16–64 beats. Planning takes 0.2–2.6 s.
  - Spikes on the way (scratchpad `walk/m16/steer/`): an exact shortest path over a *song* graph
    (best junction between songs) predicted much better routes than it could walk, because it did
    not know where in a song the walk lands and can leave; a *gradual* term (song distances from
    state histograms, squared) did not make journeys gradual, since those distances are all
    0.5–0.95, so it was dropped. The *region* graph's routes were walked exactly as predicted, but
    waited long in songs; used as a map for a search with the preset's pieces, it keeps most of
    the gain.
- **The map and steering**: every region is 2–4 good jumps from any song (a small world), so the
  map gives momentum nothing to steer by. For the anchor it adds a **tether**: a cost (times the
  anchor's strength) for landing where the way back to the anchor (`reach`) is much worse than
  usual (by up to 0.5). Drift, 120 s, 3 seeds, anchor 100 %:

  | From | Anchor | To the start song | In hard-to-return places | Junction |
  |---|---|---|---|---|
  | *Here Comes Your Man* | off | 1.14 | 12 % | 1.09 |
  | | distance | 0.86 | 5 % | 1.04 |
  | | distance + tether | 0.84 | 0 % | 1.02 |
  | *Slippery People* | off | 1.65 | 3 % | 1.03 |
  | | distance | 1.28 | 3 % | 1.04 |
  | | distance + tether | 1.31 | 0 % | 1.03 |

  An anchored walk therefore needs the map too (prepared on its first use).
- **Panel**: a steering row with Momentum, Anchor (to the starting song, the focused song, a sound
  state or the waypoints), Journey (Off, To the focused song, Through the waypoints, Waypoints then
  the focused song), the waypoint count and Clear. A journey ignores the walk's length and is
  planned whole, so the strip shows its route. The status line counts the goals reached and given
  up. Presets leave momentum and anchor as they are.
- **Waypoints**: Ctrl+Shift+click in a 3D view (the beat clicked or the nearest one drawn) adds one
  (`AppState.waypoints`, `waypointsChanged`). Every view marks them as yellow diamonds, joined in
  order by a faint line, under its Walk switch.
- Off-screen smoke:
  - a journey to the focused song arrives, ends and is over at its end;
  - a re-rolled journey still arrives;
  - three waypoints (one by Ctrl+Shift+click, which starts no walk) are drawn; a journey through
    them reaches all three; Clear clears them, and a journey with none says so;
  - anchor to a sound state and momentum: options set, the preset kept, an anchored walk plays;
  - a Collage journey keeps its one-beat pieces until it arrives, the map prepared first.

Compatibility from other spaces (key, tempo, loudness) stays under "later".

**Step 7 as built**: the user guide's *Walks* section (and the walk in *The 3D view*, *Audition*,
*The player*, the shortcuts, playlists and things to try); *How it works* §17 *Walks* (Storage and
Cost renumbered, with walks added to both); a line each in the README and the docs index.

**As built.**
- `walk.py` (no Qt): `WalkOptions`, `PRESETS` (Collage, Patchwork, Drift, Wander, DJ), `Walker`
  (`start`, `walk`, `resume`, `jumps`, `jumps_into`, `jumps_into_many`, `journey_map`), `Walk`
  (`more`; pieces, steering, journeys), `WalkPiece`, `fold`, `remove`, `song_rows`, `rows_near`,
  recipes (`to_recipe`, `recipe_options`, `from_recipe`), `describe`.
- `walk_map.py` (no Qt): `WalkMap` (regions, edges, `reach`), built once per space, pool and look
  back / ahead.
- `shadow.py`: stretched pieces (`Piece.source_length`, `stretch`, librosa's phase vocoder), the
  shadow's *Stretch* fit, `ShadowPlan.extend`.
- `gui/walks_panel.py`: the panel, its planner thread (start, plan on, resume; "Preparing the
  map…"), the walk playing through its own output (`ShadowStream`, centred), the strip and its menu,
  Keep (export, recipes, playlist), steering and journeys; `gui/space_pool.py` (space and songs,
  shared with the Shadow panel); `AppState` `walk`, `walk_index`, `walkRequested`, `waypoints`,
  `soundStarted` (the player, the board and a walk take turns), `Player.others`; the 3D views'
  walk drawing, waypoints, Ctrl+click and Ctrl+Shift+click; the Walks dock in every layout.
- Tests: walks on synthetic songs (look ahead, fixed and adaptive pieces, threshold, no repeats,
  endless planning, seeds, silent starts, presets, rendering), stretch, keeping (resume, re-roll,
  remove, recipes), steering (journeys to a song and through a waypoint, routes against going
  straight, preset pieces in journeys, batched scoring against one cut at a time, re-rolled
  journeys, anchor, momentum). Off-screen smokes on a 16-song library: playing and pausing, sources
  taking turns, set lengths and endless walks, the strip, the 3D drawing in two spaces, Ctrl+click,
  re-roll, removal, decks, export, recipes, playlists, journeys (focused song, waypoints, Collage),
  anchor and momentum, every layout.
- Left for later: compatibility from other spaces (key, tempo, loudness); journeys in recipes (a
  loaded journey plays as saved but is re-rolled as a plain walk).

### M17 – Layouts that can be trusted (done)
In use, the UMAP view separates clumps of similar sound clearly but its distances mean little; the
PCA view keeps distances but its clumps overlap. Two steps (new-ideas.md §9.3 and §9.2): **measure**
how much a layout distorts the space, then make a **UMAP that keeps distances better**, and choose
between layouts by the measures rather than by eye.

**Spike** (scratchpad `layouts*.py`; the user's library, "all" spaces of *Lemon Twigs*, 96 songs,
40 099 audible beats, and of *All music*, 1 991 songs, 1 103 797 audible beats; 8 cores):
- Measures: *neighbours kept*, the share of each beat's 10 nearest beats in the full space (16
  components) that are also among its 10 nearest in the layout (3 000 beats); *ρ*, the Spearman
  correlation between full-space and layout distances over all pairs of 2 000 beats, and over the
  far half of those pairs (*ρ far*: does the large-scale arrangement hold?).
- *Lemon Twigs* (the first three components carry 41 % of the space's variance):

  | Layout | Neighbours kept | ρ | ρ far | Time |
  |---|---|---|---|---|
  | PCA, PC1–3 | 3.8 % | 0.77 | 0.71 | — |
  | UMAP as now (spectral start), fitted on all beats | 24.8 % | 0.51 | 0.26 | 52 s |
  | UMAP, PCA start, all beats | 25.3 % | 0.52 | 0.30 | 5 s |
  | densMAP, PCA start, all beats | 20.6 % | 0.68 | 0.47 | 16 s |
  | UMAP as now, fitted on 20 000, the rest by `transform` | 15.6 % | 0.49 | 0.22 | 60 s |
  | UMAP, PCA start, 20 000, the rest by `transform` | 16.1 % | 0.49 | 0.23 | 9 s |
  | UMAP, PCA start, 20 000, the rest from their neighbours | 16.9 % | 0.50 | 0.24 | 3 s |
  | UMAP, PCA start, 100 neighbours, 20 000 + `transform` | 12.2 % | 0.48 | 0.20 | 6 s |
  | densMAP, PCA start, 20 000, the rest from their neighbours | 15.2 % | 0.65 | 0.47 | 10 s |

- *All music*, fitted on 50 000 (the first three components carry 44 %):

  | Layout | Neighbours kept | ρ | ρ far | Time |
  |---|---|---|---|---|
  | PCA, PC1–3 | 1.2 % | 0.76 | 0.65 | — |
  | UMAP, PCA start, the rest from their neighbours | 3.2 % | 0.58 | 0.31 | 39 s |
  | densMAP, PCA start, the rest from their neighbours | 3.1 % | 0.74 | 0.53 | 47 s |

- Findings:
  - **densMAP is the gain**: it keeps each region's density (a tight clump stays small, a diffuse
    one spread), and with it the distances: ρ far from 0.26–0.31 to 0.47–0.53, close to PCA's
    overall ρ, for a small loss of neighbours. On *All music* it is about as faithful to distances
    as PCA (0.74 against 0.76) with UMAP's neighbourhoods (3.1 % against 1.2 %).
  - **The PCA start is a speed gain, not a quality one**: the same measures as the spectral start,
    10–20 times faster (the spectral start took most of the 52–60 s).
  - **densMAP cannot place new points**: umap-learn's `transform` raises `NotImplementedError` for
    it. Placing each beat not fitted at the inverse-distance-weighted mean of the layout positions
    of its 8 nearest fitted beats (nearest in the full space) works as well as `transform` for plain
    UMAP (16.9 % against 16.1 %), is faster, and works for densMAP.
  - More UMAP neighbours (100) made things slightly worse.
  - *Neighbours kept* depends on the library's size (10 neighbours among 1.1 million beats are far
    finer than among 40 000, and only 50 000 beats are fitted): it must be measured at a fixed scale
    (below) to compare spaces and selections.

**Step 1 – Measuring a layout** (§9.3).
- `embedding/layout_quality.py` (no Qt): `layout_quality(full, layout, silent, seed=0) -> dict`:
  - a reference sample of up to 20 000 audible beats, the same for the full space and the layout,
    so that "neighbour" means the same at any library size;
  - *neighbours kept* (k = 10, over 2 000 query beats of the reference, nearest within it); *ρ* and
    *ρ far* over 2 000 beats (about 2 million pairs);
  - a few seconds for 1.1 million beats.
- Computed when a space is fitted, for its PCA layout (PC1–3) and its UMAP, and stored in the
  space's description (`layouts: {"pca": {...}, "umap": {...}}` in the `.json`), so nothing is
  recomputed to show them. Spaces fitted before have none until refitted (or their UMAP
  recomputed, step 2).
- Shown with the axes of a 3D view: when the axes are a stored layout (PC1–3 or UMAP 1–3 of one
  space), its measures in a short line ("neighbours kept 16 % · distances ρ 0.65, far 0.47"), with a
  tooltip explaining them; nothing for other axes. To decide: under the axis presets, or in the
  view's caption.
- Later, if useful: a per-beat *distortion* colour (the share of a beat's neighbours that are false),
  which needs each beat's neighbours in the full space (heavier: about a minute for 1.1 million beats).
- Tests: the identity layout of a 3-component space keeps everything (100 %, ρ = 1); a random
  layout keeps about nothing (neighbours near k/n, ρ near 0); a layout that swaps two clumps keeps
  neighbours but loses ρ far; silent beats are left out; the measures are stored and loaded with
  the space.

**Step 2 – UMAP that keeps distances** (§9.2).
- `fit_umap`:
  - starts from the space's first three components, scaled to UMAP's usual range (±10), instead of
    the spectral start: same layout quality, 10–20 times faster;
  - **densMAP** (`densmap=True`) by default, an option *keep density* to turn it off;
  - fitted on a sample of up to 50 000 audible beats as now; every other beat (the rest, and silent
    beats) placed from its 8 nearest fitted beats in the full coordinates, inverse-distance
    weighted, instead of `transform` (which densMAP does not support);
  - the layout centred on the median of the audible beats, as now; settings recorded
    (`umap: {"init": "pca", "density": true, "n_neighbors": 30, …}`), and the measures of step 1.
- **Compute a UMAP without refitting the space**: *Spaces → Compute UMAP of this space* (a job):
  loads the space, fits its UMAP, saves the `.npz` and updates the description. Components and states
  stay as they are (a refit would renumber the states). The Fit dialog keeps its UMAP checkbox, with
  *keep density* under it; `FIT_SETTINGS` gains `umap_density` (a space saved without it: on).
- Docs: How it works §10 (the start, densMAP, the placement, the measures, with the spike's numbers),
  the user guide (the Fit dialog, the new action, the measures by the axes); new-ideas.md §9.2/§9.3
  marked as built.
- Tests: on the synthetic project, a UMAP with and without density (every row finite, the sample's
  rows placed by the fit, the rest by neighbours, settings and measures stored); computing a UMAP
  alone leaves coordinates and states unchanged; a space saved before (no `umap_density`) loads
  with density on; the dialog's settings round-trip.

**Afterwards**: with the measures in place, §9.4 (the two-level layout from the state centres) and
§10 (context and transition spaces) can be judged by the same numbers.

**Spike, corrected while building.** The spike ran umap-learn's legacy 0.5 pipeline (its default
when `compatibility_layout` is not set), while `fit_umap` used the 0.6 one (`compatibility_layout=
False`: "recursive" start, Adam optimiser). Again on *Lemon Twigs*, 20 000 fitted, the rest placed:

| 0.6 pipeline unless said | Neighbours kept | ρ | ρ far | Time |
|---|---|---|---|---|
| UMAP as it was (recursive start, `transform`) | 12.9 % | 0.41 | 0.24 | 18 s |
| UMAP, recursive start, from neighbours | 16.2 % | 0.46 | 0.26 | 3 s |
| UMAP, PCA start, from neighbours | 16.1 % | 0.55 | 0.37 | 3 s |
| densMAP, recursive start | 15.9 % | 0.59 | 0.40 | 11 s |
| densMAP, PCA start | 16.4 % | 0.57 | 0.37 | 6 s |
| densMAP, PCA start, 0.5 pipeline | 15.0 % | 0.68 | 0.51 | 10 s |

On *All music* (50 000 fitted): UMAP as it was 1.2 % / 0.48 / 0.28 (48 s); 0.6 densMAP 3.2 % / 0.73 /
0.50 (44 s); 0.5 densMAP from PCA 2.8 % / 0.74 / 0.53 (47 s). So densMAP uses the 0.5 pipeline, and
plain UMAP the 0.6 one, with the PCA start for both. (The spike's neighbours, over the whole
library as reference, read low on *All music*; the built measure's fixed 20 000-segment reference
gives the old UMAP 9 %, not 1.2 %: placing by `transform` did not lose neighbours, as the spike
suggested.)

**As built.**
- `embedding/layout_quality.py` (no Qt): `layout_quality` (neighbours kept, ρ, ρ far; reference
  20 000, 10 neighbours over 2 000 queries, pairs of 2 000), `measure_layouts` (PC1–3 and UMAP of a
  space, in display coordinates), `describe` (the line the view shows).
- `embedding/model.py: fit_umap`: PCA start (`_pca_start`; a 2-component space gets a third axis of
  small noise), `density` (densMAP, 0.5 pipeline; plain UMAP on 0.6), the rest placed from 8
  neighbours (`UMAP_PLACE_NEIGHBOURS`); settings `init`, `density`, `layout`, `sample`.
- `project.py`: `fit(umap_density=True)`, `FIT_SETTINGS` with `umap_density`, the description's
  `layouts`; `compute_umap(name, sel, density=None)` (keeps components and states; a space without
  the setting gets densMAP).
- GUI: *Spaces → Compute UMAP of current space* (a job; off while busy); the Fit dialog's *Keep
  density (densMAP)* under the UMAP checkbox; the 3D view's `quality` label in the status line
  (PC1–3 or UMAP 1–3 of one space, in any order) and the measures beside those two presets
  (after a tab, so they line up on the right of the menu).
- Measured with the built code (How it works §10): on *All music*, PCA 4 % / 0.77 / 0.66, UMAP as it
  was 9 % / 0.48 / 0.26, UMAP 10 % / 0.57 / 0.36, densMAP 10 % / 0.74 / 0.54, 45 s.
- Tests: the measures on known layouts (identity, noise, a moved clump, silence left out, the text),
  UMAP with and without density (half the segments placed from neighbours, settings, centring),
  layouts stored at fit, `compute_umap` keeping coordinates and states and its density setting,
  an old description getting densMAP; the view's status line and presets, the Fit dialog's option.
- Left for later: the per-beat distortion colour; measures for other axis choices.

### M18 – Several layouts per space (done)
M17 gave each space one UMAP, a densMAP by default. Looking at the layouts side by side
(new-ideas.md §9.5, two spikes on the user's library), each shows the library differently and none
is less faithful than plain UMAP, so a space gets **any of four named layouts**, beside PCA:

| Layout | What it shows | Placing the rest | *All music*: neighbours · ρ · ρ far | Fit + place, *All music* |
|---|---|---|---|---|
| **UMAP** | the clearest clumps, evenly sized and spaced | mean of 8 | 10 % · 0.59 · 0.39 | ~40 s |
| **densMAP** | clumps with faithful sizes and distances | mean of 8 | 9 % · 0.74 · 0.54 | ~45 s |
| **PaCMAP** | a rounder body with arms | mean of 8 | 10 % · 0.59 · 0.34 | ~45 s |
| **t-SNE** | fine-grained local structure; with dof 0.5, many sharp islands | nearest + jitter | 16 % · 0.52 · 0.28 | ~220 s (dof 0.5: ~380 s) |

(PCA: 4 % · 0.77 · 0.67. Measured with the M17 measures, independent reference; 8 cores.)

**Decisions** (from the spikes and the user):
- **Dependencies**: `pacmap` (which brings `faiss-cpu`, 72 MB with its own OpenBLAS; `annoy` is only
  an extra of it, not needed) and `openTSNE` (12 MB) join the project's dependencies, not an
  optional extra. Imported lazily, when a layout is fitted. Licences: Apache-2.0, MIT, BSD-3-Clause.
  TriMap is left out (it needs PyTorch with CUDA).
- **One sample, placed once**: every layout of a space is fitted on the same sample (up to 50 000
  audible beats, seed 0, as `fit_umap` now), so the 8 nearest sampled beats of every other beat
  (27 s for 1.06 million) are found **once** per fitting job and used by every layout, instead of once
  per layout. Fitting all four on *All music* then takes about 4½ minutes instead of 6 (t-SNE most of it).
- **Placement per layout**: the weighted mean of the 8 (as now) keeps distances best; the nearest
  sampled beat plus a jitter (a quarter of the median gap between sampled beats in the layout)
  keeps more neighbours and keeps t-SNE's islands clean (the mean leaves stray beats between them
  when few beats are fitted). Mean for UMAP, densMAP and PaCMAP; nearest for t-SNE.
- **t-SNE settings**: exaggeration 1 by default (1–30: more exaggeration, denser clusters, a little
  more global structure; about 4 looks like UMAP, 12 like spokes), dof 1 by default, **any value
  from 0.1 to 10** (the heavy-tailed kernel of Kobak et al. 2019: below 1, finer clusters and
  islands; above 1, towards SNE, one crowded ball). On 10 000 beats of *Lemon Twigs*, all fitted:
  neighbours kept 19 % at 0.1, 27 % at 0.2, 33 % at 0.3, 41 % at 0.5, 44 % at 1, 45 % at 1.5, 38 % at
  3, 25 % at 10; the fit took 27 s at 1 (openTSNE's fast path) and 43–64 s at any other value (about
  1.6–2.4 times as long). openTSNE's Barnes–Hut method (its FFT method works in one or
  two dimensions only), perplexity 30, PCA start scaled to openTSNE's convention (sd 10⁻⁴).
- **PaCMAP settings**: its defaults (10 neighbours, mid-near ratio 0.5, far ratio 2), PCA start,
  `apply_pca=False` (the input is already the space's components).

**Step 1 – Named layouts in a space** (no Qt).
- `Embedding.layouts: dict[str, np.ndarray]` ((N, 3) float32 each), saved in the `.npz` as
  `layout_<name>`; replaces `Embedding.umap`.
- `embedding/layouts.py`: the registry `LAYOUTS` (name, label, placement, fit function) for `umap`,
  `densmap`, `pacmap`, `tsne`; `Placement` (the sample, each other beat's 8 nearest sampled beats and
  their weights; `mean(fitted)`, `nearest(fitted, rng)`); `fit_layouts(emb, names, options,
  progress)`: the sample, the placement once, then each layout fitted, placed and centred on the
  median of the audible beats. `fit_umap` goes (its body becomes the `umap` and `densmap` fits).
- **Existing spaces**: a stored `umap` array becomes `layouts["densmap"]` if its settings say
  `density: true` (M17), else `layouts["umap"]` (before M17); likewise its measures in the
  description (`layouts.umap` → `layouts.densmap`).
- **Axes**: a new axis kind `layout` (`layout:<space>:<name>:<i>`, caption "densMAP 1");
  `display_scales` treats it as UMAP axes are treated now (each axis centred and scaled on its
  own). A saved axis key `umap:<space>:<i>` (last session's axes) resolves to that space's `umap`
  layout, else its `densmap`.
- `measure_layouts`: every stored layout, under its name.
- Tests: a space with all four layouts (finite, centred, settings), the placement shared (computed
  once: counted), mean against nearest (nearest lands on a sampled beat's place within the jitter),
  t-SNE's exaggeration and dof passed through, a space saved by M17 (densMAP) and one saved before
  (plain UMAP) loading into the right names, old axis keys resolving.

**Step 2 – Fitting them** (`project.py`).
- `fit(..., layouts=(), tsne_exaggeration=1.0, tsne_dof=1.0)`; `FIT_SETTINGS` gains `layouts`,
  `tsne_exaggeration`, `tsne_dof`; old settings `umap` / `umap_density` read as
  `layouts=["densmap"]` or `["umap"]`.
- `compute_layouts(name, sel, names, tsne_exaggeration=None, tsne_dof=None, progress)`: fits the
  given layouts of a saved space, keeps its other layouts, components and states, updates the
  description (settings and measures). Replaces `compute_umap`.
- Each layout's own settings recorded (`emb.settings["layouts"][name]`: sample, placement, start,
  pipeline, exaggeration, dof…).

**Step 3 – GUI.**
- Fit dialog: *3D layouts*: four checkboxes with their typical time for the selection's size
  (from its audible beats, the table above scaled), and for t-SNE an exaggeration spin box (1–30)
  and a dof spin box (0.1–10, steps of 0.1, default 1; its tooltip: below 1 finer islands, above 1
  one crowded ball, any value but 1 about twice as slow); none ticked by default for a new space, a saved space's own when
  refitting.
- *Spaces → Compute layouts of current space…*: a small dialog with the same choices, the layouts
  already fitted marked (and their measures in the tooltip); fits the ticked ones in one job (the
  placement found once). It replaces *Compute UMAP of current space*.
- 3D view: the axis pickers list each layout of a space ("all · densMAP 1"), the Presets menu
  one entry per layout ("densMAP of 'all'") with its measures beside it, the status line as in M17
  for any layout shown. When the base space changes, layout axes follow to the same layout of the
  new space if it has it, else its components.
- Tests: the dialogs' settings round-trip, the presets and status line for each layout, axes
  following the base space.

**Docs**: How it works §10 (four layouts, the shared sample and placement, the two placements,
t-SNE's and PaCMAP's settings, the table with the measured numbers), user guide (UMAP views
becomes *Layouts*: what each shows, when to use which, the Fit dialog and Compute layouts),
new-ideas.md §9.5 marked built, README's dependency line.

**Costs**: 13 MB per layout per million beats on disk (four layouts on *All music*: about 53 MB
beside the space's 144 MB); memory the same when loaded.

**As built.**
- `embedding/layouts.py` (no Qt): `LAYOUTS` (name, label, placement, typical fit time, one line
  for tooltips), `sample_rows`, `pca_start`, `Placement` (the 8 nearest sampled segments and
  weights, found once; `place(fitted, "mean" | "nearest")`), the three fits (umap-learn for UMAP and
  densMAP, PaCMAP, openTSNE), `fit_layouts(emb, names, tsne_exaggeration, tsne_dof)` and
  `estimate_seconds` for the dialogs. `fit_umap` and `Embedding.umap` are gone.
- `Embedding.layouts`, saved as `layout_<name>`; a saved `umap` array loads as `densmap` (M17
  settings with `density: true`) or `umap`. Axis kind `layout` (`layout:<space>:<name>:<i>`);
  `saved_key_candidates` resolves last session's `umap:<space>:<i>`.
- `project.py`: `fit(layouts=…, tsne_exaggeration, tsne_dof)`, `compute_layouts(name, names, sel,
  …)`; `_upgrade_info` reads an older description (settings `umap` / `umap_density`, measures under
  `umap`) in the new terms, so *Update library* refits old spaces with their own layout.
- GUI: `LayoutChoice` (four checkboxes, t-SNE's two spin boxes, enabled with t-SNE, and the time
  estimate for the space's size, or the selection's *all* space for a new one) in the Fit dialog
  and in `LayoutsDialog` (*Spaces → Compute layouts of current space…*; fitted layouts marked, their
  measures in the tooltip; *Fit* off until one is ticked). The 3D view lists each layout's axes and
  preset, measures for any layout shown, and follows a layout to a new base space that has it.
- PaCMAP's notes about 3D and its neighbour search are silenced (logging), as expected.
- Tests: all four layouts on half the segments (finite, centred, settings, the neighbour search
  counted once, saved and loaded by name), mean against nearest placement, the estimate, too few
  audible segments; M17 and pre-M17 `.npz` and descriptions read under the right names, old axis
  keys; `fit` and `compute_layouts` keeping components, states and other layouts and the space's
  dof; the view's layout axes, preset and following; both dialogs.

### M19 – Context spaces: beats placed by the states around them (done)
new-ideas.md §10: every beat described by **the share of each sound state among the beats around
it**, a new space of the same beats. A beat's place then says what passage it is in, not only how
it sounds: paths become smooth and structural, a verse staying in one region and a chorus moving to
another; the section space of §2 as a moving window, beat by beat. The transition layout of §10 is
left out (tested: transitions here mostly mirror sound similarity, and the state links draw them).

**Spike** (new-ideas.md §10, *Lemon Twigs*, the "all" space and its 64 k-means states):

| ±8 beats unless said | Neighbours from the same song | Step (median, over spread) |
|---|---|---|
| Sound space ("all") | 33 % | 0.52 |
| Context, ±4 | 32 % | 0.15 |
| **Context** | **48 %** | **0.09** |
| Context, ±16 | 60 % | 0.05 |
| Soft state shares | 60–64 % | 0.07 |
| Moving mean of the sound | 80 % | 0.07 |

(Neighbours: 10 nearest, leaving out beats of the same song within ±16; computing a context: a
fraction of a second for 40 000 beats.)

**Decisions** (proposed; the user may change them before the build):
- **Representation**: hard state shares in a window of ±w audible beats of the same song, each beat
  weighted by its duration, square-rooted (so Euclidean distance is the Hellinger distance, as the
  Map's song summaries), then a PCA to 16 components, fitted on the audible beats. Soft shares and a
  moving mean of the sound were measured worse (songs isolated).
- **Window**: a setting, **2–32 beats each side, default 8** (about 8 s at 120 bpm). Below 4 the
  space is still close to the states themselves; from 16 each passage becomes its own strand.
- **What it is**: a space like the others (an `Embedding` aligned with its source: same tracks,
  segments, times and silence), so display axes, colours, highlighting, layouts and their
  measures, the State map and passage search work unchanged. Its states are fitted as usual (k-means
  by default): in a context space they are *kinds of passage*. It has no `EmbeddingModel` (nothing
  to project a new song's frames with), so the Meters' and Timelines' per-frame projections and
  anything else needing the model skip it (step 3 lists them). Its measures are `("context",)`; its
  components are labelled by their strongest states ("PC1 · states 12, 40 (9%)").
- **Name and source**: `<source> context ±<w>` by default (e.g. "all context ±8"), any name allowed.
  The description records `derived: {kind: "context", source, window}` and a **signature of the
  source's states** (hash of the state array).
- **Staleness**: when the source is refitted, its states change, so the context space is **out of
  date** (signature mismatch) and *Update library* refits it with its own settings, **after** its
  source (sources first in `spaces_to_fit`). Deleting a source leaves its context spaces usable but
  not refittable (a warning in the Fit dialog; *Update library* skips them).
- **Silence**: silent beats keep their source's silence flag (left out of states and searches); they
  get the context of their window (the audible beats around them), or the space's centre when the
  window holds no audible beat.
- **Layouts**: as any space (M18). Its PCA view holds only 13–17 % of the variance in three
  components (64 sparse shares), so a layout matters more here; densMAP draws sections as places,
  and a song alternating two sections jumps between two places, which is the structure.

**Step 1 – Context coordinates** (`embedding/context.py`, no Qt).
- `state_shares_window(emb, window)`: (N, K) duration-weighted shares over ±w audible beats of the
  same song (prefix sums per song), square-rooted; rows with no audible beat flagged.
- `fit_context(source, window, n_components=16, name)`: the shares, a PCA on the audible beats, an
  aligned `Embedding` (coords, silence and times from the source, `measures=("context",)`,
  `composition` empty, `scalar_corr` from the source's scalars, `settings["context"]`), component
  labels by strongest states.
- Tests: shares on a hand-made song (window edges, silence, durations), sums to one, aligned with
  the source, a window of 0 gives one state per beat, a song of all-silent beats.

**Step 2 – Fitting** (`project.py`).
- `fit_context_space(name, source, window=8, n_components=16, n_states, state_model, p_stay,
  layouts, tsne_*, sel)`: loads the source, `fit_context`, states, layouts and their measures, saves
  `.npz` and `.json` (no `.model.pkl`); `space_info` shows `derived`.
- `stale_spaces`: also a context space whose source's states signature changed; `spaces_to_fit`
  puts sources before derived spaces; `update_spaces` refits a context space with
  `fit_context_space` and its own settings, and skips one whose source is gone.
- `load_model` of a context space: None (callers check).
- Tests: fit, reload, aligned with the source; source refitted → stale → refitted after its source;
  a deleted source skipped; standard spaces unaffected.

**Step 3 – GUI.**
- Fit dialog: a choice at the top, **Sound** (as now) or **Context of a space**: then a source
  space (the selection's spaces that have states), the window (2–32 beats, default 8), components,
  states and layouts as for a sound space; the measures grid hidden. Refitting a context space
  opens it in that mode with its settings.
- The toolbar and the views' space pickers list context spaces as any space.
- Places that need the space's model, to check and make skip context spaces: the Meters panel's
  per-frame component meters, Timelines' per-frame projections (`SongContext`), the Map's summaries
  (song summaries come from features, so unaffected), state naming (`StateInfo`: names from the
  source's scalars instead of measures), the shadow voice and walks (they use the coordinates and
  features: to verify they run on a context space).
- Tests: the dialog's two modes round-trip; a context space in the 3D view with a layout; the
  panels that skip it do so without errors.

**Docs**: How it works (a new section after the sound states: context spaces, the spike's table),
user guide (Context spaces: what they show, window, how to fit one, what is unavailable on them),
new-ideas.md §10 marked built.

**Costs**: computing a context: under a second, also on *All music* (1.1 million beats: shares
0.5 s, PCA on 200 000 of them 0.1 s); the space then as any (states, layouts). Disk as a space without a model:
the coordinates (64 MB per million beats at 16 components) plus layouts.

**As built.**
- `embedding/context.py` (no Qt): `state_shares` (prefix sums per song; rows without an audible
  segment flagged), `fit_context` (PCA on up to 200 000 audible segments; a window clipped to 2–32;
  rows without context at the centre; scalar correlations from the source's scalars; component
  labels by strongest states, kept in `settings["context"]["components"]`, which
  `Embedding.component_label` uses), `states_signature`, `context_name`, `is_context`.
- `project.py`: `fit_context_space` (states and layouts through `_states_and_layouts`, shared with
  `fit`; no `.model.pkl`, a stale one of the same name removed; the description's `context` and
  `settings` with `source` and `window`); every sound space's description now records
  `states_signature` (a source fitted before M19 gets it when a context space is first fitted on
  it); `stale_spaces` compares it; `spaces_to_fit` adds the context spaces of a space due, puts
  context spaces last and leaves out those without a source; `update_spaces` refits them with
  `CONTEXT_SETTINGS`; `load_model` returns None for a context space.
- GUI: the Fit dialog's *Kind* (Sound / Context), *States of* and *Window* rows (shown by kind with
  `QFormLayout.setRowVisible`), the name following source and window until another is typed,
  *Suggest…* building an unsaved context in the background; the app fits either kind. Checked
  against a context space: the Components panel (its measure "States around each beat"),
  Timelines (components and speed per beat when the space has no model), Meters (no per-frame
  components, as for a space without a model before), state names (from the scalars, as without
  a model), the shadow and walks (coordinates only: unchanged).
- Measured with the built code on *Lemon Twigs*: context 0.1 s, 64 states 0.3 s, densMAP 20 s;
  PC1–3 17 % of the variance (16 components: 50 %); neighbours kept by PC1–3 20 %, by densMAP 39 %.
  On *All music* (1.1 million beats): context 1.0 s, 64 states 6.5 s, the same shares of variance.
- Tests: shares on a hand-made song (window edges at song ends, durations, a silent beat, a window
  of silence, window 0), the context space aligned and labelled, the window clipped; fitting,
  reloading, no model, out of date after its source is refitted and refitted after it, a deleted
  source skipped, its source's name refused; the dialog's two kinds, name following, a typed
  name kept; a context space in the main window with a layout and its measures; Timelines per
  beat.

### M20 – The circle of fifths and harmonic change (done)
new-ideas.md §5, reframed by its spike: the **Tonnetz** (each beat's pitch classes on the circles of
fifths, minor thirds and major thirds) adds nothing to the spaces (the harmony space holds it: R²
0.93), but its axes are ones no space shows (from the harmony space's first three components R²
0.19 at most): it becomes **six fixed display axes**, the circle of fifths in the 3D view.
**Harmonic change** (how far the Tonnetz moves from one beat to the next) mostly follows the Speed
colour in the harmony space (ρ 0.84), but as a **scalar measure** it is new: an axis, a colour, a
Meters reading, a Timelines curve, and in the song summaries how harmonically busy a song is.

**Decisions** (proposed; the user may change them before the build):
- **Tonnetz** from the stored notes, as the pitch measures: each beat's notes folded to pitch-class
  shares, projected on the three circles with librosa's radii (fifths 1, minor thirds 1, major
  thirds 0.5); 0 for a beat without notes. Per frame (Meters, Timelines) with the song's notes level,
  as `pitch.shares`. No re-analysis.
- **Not a measure of the spaces**: no new block, *all* and *harmony* unchanged, so **no space is
  refitted**. (Offering it as a measure for custom spaces would only reweight the harmony.)
- **Display axes**: an axis kind `tonnetz` with six fixed axes, *Fifths 1*, *Fifths 2*, *Minor
  thirds 1/2*, *Major thirds 1/2*, all on one scale (−1 to 1, not standardised, so the circles keep
  their shape and the centre means "no tonal direction"); ticks at the pitch classes' places on the
  circle (C, G, D… around the fifths). Presets: **Circle of fifths** (fifths 1 · fifths 2 · minor
  thirds 1) and **Circle of fifths over time** (time as a fraction · fifths 1 · fifths 2: a song
  turns as it modulates).
- **Harmonic change**: a scalar measure (`harmonic_change`): the Euclidean distance between a beat's
  Tonnetz and the previous beat's in the same song; 0 for the first beat and for a beat whose
  neighbour has no notes. Its block: **harmony**, but **not in any standard space** (*all* stays as
  it is: `STANDARD_SPACES["all"]` becomes an explicit list). Per frame it would measure a 1/25 of
  a beat's change, on another scale: Timelines and Meters show it **per beat** (as states and
  novelty).
- **Song summaries**: harmonic change's 10th, 50th and 90th percentiles join them (version 3,
  recomputed in seconds), and a **fifths** item for the Map: the song's mean position on the circle
  of fifths (two columns), so a Map perspective can order songs by key around the circle.
- **Existing spaces** hold the per-beat scalar values they were fitted with; the new column and the
  Tonnetz are computed on load from the stored notes when missing (about 2 s for *All music*, as
  spaces without stored scalars are now), and saved with the space at its next fit.

**Step 1 – Values** (no Qt).
- `features/pitch.py`: `tonnetz(notes, level=None)` (n, 6) and `harmonic_change(notes, level=None)`
  (n, 1).
- `embedding/measures.py`: `harmonic_change` (scalar, block "harmony", source "notes"), `TONNETZ`
  axis names; *all* listed explicitly.
- `Embedding.tonnetz` (N, 6), optional, saved; filled at fit (`embed_tracks`) and on load when missing
  (`Project.load_embedding`, with a scalars array lacking the new column).
- Tests: the Tonnetz of single notes and triads (C at angle 0 on the fifths circle, G one step
  clockwise, a C major triad's length), 0 without notes; harmonic change on a held chord (0) and a
  chord change; an old space loading with both filled.

**Step 2 – Axes, Map and summaries.**
- `embedding/axes.py`: kind `tonnetz` (`tonnetz:<i>`), values from `emb.tonnetz` of the base space,
  one shared scale for Tonnetz axes (as components of one space share theirs), ticks at the pitch
  classes; `describe` ("Fifths 1: the beat's pitch classes on the circle of fifths…").
- `analysis/profiles.py`: version 3, harmonic change's quantiles, the mean Tonnetz fifths pair.
  `analysis/songmap.py`: a *Fifths* item (the pair, a block of its own).
- Tests: Tonnetz axes keep a circle round (same scale), ticks; the summaries' new columns; a Map
  perspective with *Fifths* places two songs a fifth apart next to each other.

**Step 3 – GUI.**
- 3D view: the Tonnetz axes in the axis pickers (a group of their own), the two presets; colour by
  harmonic change (as any scalar).
- Meters: harmonic change among the scalar readings (per beat); Timelines: a *Harmonic change*
  curve (per beat only).
- Map: the *Fifths* item in the perspective editor.
- Tests: the presets, the pickers, Meters and Timelines showing the new measure.

**Docs**: How it works §5 (harmonic change; the Tonnetz and why it is not a measure of the spaces,
with the spike's numbers), §9 (Tonnetz axes), §15 (summaries, the Fifths item); user guide (axes,
presets, Meters, Timelines, Map); new-ideas.md §5 marked built.

**Costs**: computing both for *All music*: about 2 s (notes only); disk 24 MB per space per million
beats for the Tonnetz (float32; the same in every space of a selection) and 4 MB for the new scalar
column.

**As built.**
- `features/pitch.py`: `TONNETZ_BASIS`, `tonnetz`, `harmonic_change(notes, level, lag)`.
  `embedding/measures.py`: `harmonic_change` (scalar, block harmony, last in `SCALARS`, so older
  arrays are a prefix), *all* listed without it; per frame `measure_values` passes a lag of one beat
  (`FrameFeatures.beat_seconds`, new). **Changed from the plan**: per frame it is not left out but
  compares the mean Tonnetz of the beat ending at each frame with the beat before, so Meters and
  Timelines read it per frame on the per-beat scale.
- `Embedding.tonnetz` (saved; filled by `embed_tracks`; copied into context spaces).
  `Project.load_embedding` reads missing scalar columns (with their correlations to the components)
  and the Tonnetz from the stored notes, and **saves them with the space at once** (changed from
  "at its next fit": on *All music* that read takes 4.5 s, and the 3D view loads every space of
  the selection).
- `embedding/axes.py`: kind `tonnetz` (`TONNETZ_AXES`, `of_tonnetz`, `tonnetz_ticks`: places shared by
  more than four pitch classes get no tick), one scale centred on 0 for Tonnetz axes in
  `display_scales`. 3D view: a *Tonnetz (circle of fifths)* group in the pickers, the two presets.
- Song summaries version 3 (184 numbers): harmonic change's quantiles, `fifths.x`, `fifths.y`.
  Map: the *Circle of fifths (key)* item and preset, standardised with one spread for both columns;
  words for its axes and for harmonic change.
- Fit dialog: *Harmonic change (with harmony's weight)* among the vector measures.
- Measured with the built code: harmonic change on *Lemon Twigs* median 0.44 (90 %: 0.94), on *All
  music* 0.45 (0.95); loading *All music* the first time 4.5 s.
- Tests: the Tonnetz of notes and a triad, octaves alike, no notes; harmonic change at the start, a
  held chord, next to no notes, and per frame on the beat scale; Tonnetz axes keys, scale and
  ticks; an older space loaded with both filled and saved back; the summaries' and Map's columns;
  Timelines per beat and per frame (none from A3 to A5, a step from A to E); the presets and
  pickers.

### M21 – Song walks: walks with a form, a palette and a groove (done)
A walk joins pieces well but does not sound like a song. Measured on the library, a walk is as
smooth from beat to beat as a song, but **nothing comes back** and it **uses too many sounds**:
over minutes it becomes a medley of sound worlds. A **song walk** keeps what walks do well (each
part is the walk going on, blending its songs) and adds what songs have: a **form** (parts that
come back), a **palette** (a song's few sounds) and a steady **groove** (the rhythm inside the beat,
from a new percussive analysis). The user chooses the form by hand, from named forms, from the
starting song's own form, or leaves it to the walk.

A first version, with parts as real sections of other songs (one song per part, chosen for joins and
closeness), was spiked and dropped: it sounded like a medley of excerpts.

**Spike** (scratchpad `song/`; the user's library, *All music*, 270 songs, the "all" space, its
48 states and its context space ±8):
- **What a walk lacks** (new-ideas §7, measured on 360 beats of each):

  | | Sounds used (2^entropy of its states) | 16-beat stretches recurring in it | Songs |
  |---|---|---|---|
  | Real songs | 12 | 53 % | 1 |
  | Walks: Collage, Patchwork, Wander | 29–33 | 0 % | 60–170 |
  | Drift / DJ | 24 / 17 | 2 % / 28 % | 36 / 10 |

  State changes per beat and the spread of the sound around its mean are a song's in all of them.
- **Palette**: a jump costs more the more of its candidate's next 8 beats are in states the walk has
  not used, once it has used 12 (units of the cut's typical score, as momentum and anchor). At
  strength 1 the vocabulary falls to a song's (Patchwork 30 → 14 sounds, Drift 21 → 11) for a small
  cost in joins (Patchwork median 0.97 → 1.00, Drift 1.10 → 1.15); stronger changes little. The
  walk still visits 30–60 songs: they sound like one piece.
- **Bars cannot be read** (the downbeat as the beat of four with most harmonic change agrees
  between a song's halves for 43 % of songs; chance 25 %), so parts are counted in beats.
- **Labelled structure** (new-ideas §8.1): path-enhanced recurrence (`librosa.segment`) and the
  Laplacian segmentation (McFee & Ellis 2014) on the "all" coordinates, 3 labels, runs under 8
  beats merged: believable forms, e.g. *Cut My Hair* ABABABCB, *Ungolianth* ABACABAC (parts of
  65, 130, 62, 97 beats each time), *Fight* ABCABCAC; parts 15–64 beats (median 29). With 4–5
  labels forms fragment.
- **Song walks**: a part's first time is the walk going on (its length in beats); a part coming back
  replays its stretch, the part before it cut at the best of its last beats for the jump into the
  returning part's first beats. Joins (Drift look back and ahead; the walk's own jumps 1.10):

  | Form | Return joins (median) | Worst return in a song (median) |
  |---|---|---|
  | the host's form (3 labels), returns into the part's start ±2 | 1.81 | 2.29 |
  | …the part before a return walked as a journey to it | 1.84 | 2.28 |
  | fixed *A B A B C B C B* | 1.53 | 2.33 |
  | **flexible** *A B x x C x x x*: x the earlier part that joins best | 1.14 | 2.30 |
  | flexible, a part may come twice running, a new part instead of a poor return | **1.15** | **1.60** |

  (Cuts among the last 16 beats, landings among the first 12.) Song walks use 9–12 sounds, and
  85–93 % of their stretches recur: a little more than songs.
- **Groove** (new-ideas §6; separation of every song in the scratchpad: librosa's
  harmonic–percussive split of the STFT; per beat: the percussive onset envelope at 8 positions
  across the beat over its mean, and percussive loudness, share, onset and timbre). The groove is
  new: the "all" space explains R² 0.10 of it (percussive timbre 0.34, loudness/share/onset 0.61).
  Walk jumps break it: the groove changes by 1.71 (Drift) to 1.88 (Patchwork) across a jump,
  against 1.41 from one 4 beats to the next in a song (2.26 between random places). Judging jumps on
  the coordinates plus the percussive block (its variance a share of theirs):

  | Groove share | Groove change at jumps, Patchwork / Drift | Sound look-ahead distance |
  |---|---|---|
  | 0 | 1.87 / 1.57 | 0.99 / 1.08 |
  | **0.25** | **1.56 / 1.22** | 1.05 / 1.17 |
  | 0.5 | 1.41 / 1.20 | 1.11 / 1.22 |
  | 1 | 1.30 / 1.08 | 1.20 / 1.34 |

  At 0.25 a Drift jump keeps the groove better than a song does from bar to bar, for 6–8 % on the
  sound. The separation took 11 s a song on one core (full STFT, librosa's default kernels): far
  slower than today's analysis, so the build separates a cheaper spectrogram.
- **Entropy of each part** (new-ideas §7 per part; the same 3-label segmentation on songs and song
  walks; sounds used = 2^entropy of a part's states):

  | | Sounds per part | Sounds per song | Time a part spends in states another part never uses |
  |---|---|---|---|
  | Real songs | 7.7 | 14.3 | 24 % |
  | Song walks, Drift | 4.8 | 9.9 | 41 % |
  | Song walks, Patchwork | 7.0 | 10.4 | 39 % |

  Song walks' parts already contrast more than a song's (they share fewer sounds), so entropy is
  not needed to set parts apart; the palette is a little tight for a whole song (a song uses 12
  sounds in 360 beats, 14 over its length), and Drift's parts are a little poor.
- **A natural start and end**: a walk from a song's first beat, about 60 s free, then a journey to
  another song's last 32 audible beats (16 pairs of songs; the map built once, 11–12 s): every one
  arrived; the way there took 33 s (Drift) or 51 s (DJ), its worst junction 1.39 (Drift; its free
  jumps 1.09) or 1.57 (DJ; 1.27), planned in 1–2 s; it landed 18–26 beats before the song's end.
- Renders: scratchpad `song/renders2/` (host's form), `renders3_x/` (flexible),
  `renders3_groove0/` and `renders3_groove0.25/` (flexible, without and with the groove).
  Open in them: the flexible rules give runs like *C C C* (a part's fixed slot after it came early),
  and thresholds set on sound-only scores fire too often with the groove; songs of 8 parts of
  24–32 beats last 1–2 minutes.

**Decisions** (proposed; the user may change them before the build):
- **Palette**: a steering option of every walk (Walks panel, beside momentum and anchor; 0–1,
  default 0 for free walks, 1 for song walks); palette size 14 states (as built: the space's songs'
  median, or set), counted on the beats played (the history kept for it grows to the walk's length,
  not only the look back's 64). In a song walk, a small reward for states other parts already use, so parts share sounds as a song's do.
- **Per-part entropy as a check**: each part's sounds (2^entropy of its states) and the share of its
  time in states other parts never use, shown in the status line and tested; targets about 8 sounds
  a part and 25 % unshared, as in songs.
- **Groove**: a new feature group from a harmonic–percussive separation (feature version 5: every
  song analysed again). Stored per beat: the groove (8 positions) and percussive loudness, share,
  onset and timbre (MFCC 1–12). New measures: *Groove* (vector) and *Percussive* scalars (axes,
  colours, Meters, Timelines, Map). Not in the standard spaces' measures at first; walks and the
  shadow judge jumps on the space's coordinates plus the percussive block at a share (0.25 by
  default; an option). The separation on a reduced spectrogram (to be measured: n_fft 1024, or
  smaller median kernels) so the analysis stays within about twice today's time.
- **Song walk**: a walk with a **Form** (Walks panel): *Free walk* (as now), named forms, *Custom…*
  (typed: letters for parts, `x` for "the earlier part that joins best", an optional length in beats
  after a letter: `A32 B32 x x C24 x x x`), or *From the start's song* (its own labelled form, 3
  labels, part lengths clipped to 12–64 beats). Named forms proposed: *Flexible* (A B x x C x x x,
  the default), *Verse–chorus* (A B A B C B), *AABA*, *Rondo* (A B A C A). Default part length 32
  beats; the form's length sets the song's.
- **Tempo per part** (optional; the song's tempo is the start's beat): after a part's length,
  `@` and a tempo, in BPM or relative to the song's: `C24@96`, `B32@-10%`; `>` for a gradual change
  over the part (`O16@>80`: slowing to 80 by its end, a ritardando). Pieces are stretched to it
  with the pitch kept, as walks stretch to a common beat; a part coming back keeps its own tempo.
  Changes of about ±30 % sound natural; beyond, the folding of tempo ratios by 2 (a song felt at
  double or half the tempo) makes a half tempo sound like the song's, so half-time is not offered.
  **Speed** (tempo and pitch together, like a turntable's pitch control) as a later option: it
  resamples, so it has no stretching artefacts, but it transposes.
- **Parts**: the first time, the walk goes on for the part's length with the preset's pieces; after,
  the part replays exactly, except the cut before it (among the last 16 beats of the part before)
  and its landing (among its first 12 beats). In flexible slots a part may come twice running but not
  three times; when every return is poor (worse than the walk's own jumps by a margin set on its
  score scale), the next new part comes instead, and a later fixed slot for it becomes `x`.
- **Start at a song's beginning** (walks and song walks): *Start* gets *Beginning of the focused
  song*; the first piece plays from the song's very start (a quiet lead-in included) to its first
  jump. In a song walk the opening up to the song's first section boundary is an **intro**, played
  once, before the form (it does not come back with part A).
- **End at a song's end** (walks and song walks): an *End* choice, *Anywhere* (as now: the length
  decides) or *End of a song* (a song picker; the focused song by default). The walk goes on freely
  until about 30 s before its length, then journeys to the song's last 32 audible beats and plays
  on to the song's real end, its fade and trailing silence included; the ending keeps the level it
  starts at (no gain correction lifting a fade). A song walk's last part is followed by that journey
  as its **outro**. Without an end song, the last part ends where its stretch ends and its last 8
  beats fade out.
- **Strip and keeping**: the strip shows each piece's part ("B 2"); *Re-roll* on a part walks it
  again and changes it wherever it comes back; recipes keep the form and the parts; WAV and
  playlist as for walks.

**Steps**
1. **Palette** (`walk.py`, Walks panel): the option, the history for it, recipes; tests. Useful on
   its own for free walks.
2. **Natural start and end** (`walk.py`, Walks panel): *Beginning of the focused song* as a start,
   *End of a song* as an ending goal played to the song's end, *At the focused song* taken over from
   the journeys (which keep the waypoints; see *End and journeys* below), recipes; tests. Also for
   free walks.
3. **Percussive analysis** (feature version 5): a cheaper separation measured against the spike's,
   the new groups in `extract.py` and `frames.py` (Meters, Timelines), the measures, the walks' and
   shadow's percussive block; tests. The user analyses the library again.
4. **Structure** (`analysis/structure.py`, no Qt): labelled sections of a song (recurrence, path
   enhancement, Laplacian segmentation) for *From the start's song* (also a possible Song panel
   strip, later).
5. **Song walks** (`song.py`, no Qt): forms parsed (named, typed, from structure), the planner on
   `Walker` (parts walked, returns replayed, flexible slots), the plan with each piece's part,
   recipes; tests.
6. **Walks panel**: *Form* and *Custom…*, planned whole on the planner thread (as journeys), the
   strip's Part column, re-roll a part, status line (form, length, worst return); smoke test.
7. Docs: user guide (Walks → Song walks, the new measures), How it works (§17, the percussive
   analysis), this plan as built.

**Step 1 as built** (`walk.py`, `gui/walks_panel.py`):
- `WalkOptions.palette` (0–1, default 0) and `palette_size` (0: auto); `PALETTE_AHEAD = 8`. The
  walk counts the states of every audible beat it plays (`Walk.state_counts`, rebuilt by `resume`).
  Once the size is used, each candidate costs palette × the share of its next 8 beats (within its
  song, unknown states left out) in unused states, in units of the cut's median candidate score, as
  momentum and anchor.
- **Size**: first a fixed 14 (the spike's states per song). Measured on the user's 15 spaces, the
  distinct states a song plays (median) depend on the space: 12 of 48 (*all context ±8*), 21 of 32
  (*mix 01*), 27 of 48 (*all*), 61 of 96 (*harmony*); 2^entropy is about half that (13 in *all*,
  the spike's figure). So `palette_size` 0 (*auto*) takes the space's songs' median of distinct
  states (`song_states`, the same count the cost uses), and a number overrides it.
- Panel: *Palette* (0–100 %, off) and *Size* (auto, shown with its value for the space, or 1–256)
  in the steering row; kept across presets, saved with the other options and in recipes. The song
  walks' sharing reward is left for step 5.
- Tests: the auto size (the songs' median) and a set one; the cost (zero before the size; higher
  for a candidate going into unused states), fewer states with the palette on, counts equal to
  audible beats played, `resume` rebuilding them; the panel options kept across presets. On the
  test fixture (6 states, size 3) a walk of 81 beats uses 5 states free and 4 with palette 100 %.

**Step 3 as built** (feature version 5; `features/extract.py`, `features/frames.py`,
`embedding/measures.py`, `matching.py`):
- The separation measured against the spike's (full STFT, librosa's default kernels; 12 songs of
  2–4 minutes; today's analysis 0.77 s a song): full STFT with kernels 17: 3.2 s (0.93–0.99 per
  value); 128 mel bands: 0.38 s (groove 0.97, share 0.86, timbre 0.89); **192 mel bands, kernels
  31 × 17: 0.71 s, groove 0.98, loudness 0.97, share 0.93, onsets 0.98, timbre 0.93** (chosen: the
  analysis about twice as long; 192 = 3 × 64, so the percussive part folds into the 64 bands of
  `mel`); 256 bands: 0.95 s, a little closer.
- Groups `groove` (8; per frame read over the beat-long stretch from each frame), `p_rms`
  (loudness × √share, in loudness's units), `p_share`, `p_onset`, `p_mfcc` (13). Measures `groove`,
  `perc_timbre` (vector, blocks of their own), `perc_loudness`, `perc_share`, `perc_onset`
  (scalars, a "percussive" block): in no standard space; in the space dialog (a *Percussion*
  column), Timelines (*Percussion* group; the groove as an image, rows 0/8…7/8), Meters (three more
  levels), axes and colours (the scalars).
- `Embedding.percussive` (N × 23: `measures.percussive_block`), made at fit, copied into context
  spaces, filled in on load for a space without it. `matching.groove_coords`: the coordinates and
  the block, each column standardised on the audible beats, the block's total variance `share`
  times theirs (as the spike). `Corpus(…, groove)`, `Walker(…, groove)`, `ShadowMatcher(…, groove)`;
  `WalkOptions.groove`, `ShadowOptions.groove` (0.25), set in the panels (Walks: *Sound*; Shadow:
  beside Fit), kept across presets, part of the walker's and matcher's key.
- Fixed on the way: with variety, a walk that had run out of new songs could jump back into the
  piece it had just played (its beats were marked played only after the jump was chosen).
- Tests: the groove reads the test songs' click at each beat's start; the groups per beat and per
  frame; the block stored, filled in, scaled to its share; walks with and without the groove keep
  the rules; the panel's option.
- The user analyses the library again (a new feature cache) and fits the spaces again.
- *Then the standard spaces* (decided with the user, as every space is refitted anyway): **all**
  takes every measure (harmonic change with harmony's weight; the five percussive measures as one
  **percussion** block, so the drums weigh 1 of 8 blocks, not 3 of 10); a seventh standard space,
  **percussion** (the groove space left open below). Walks' and the shadow's groove share then adds
  to the groove already in *all*.
  A standard space fitted as the standard (its info's `standard`) follows the definition as it is
  now (`project.space_measures`): out of date when the definition changed, refitted with it, and
  shown with it in the Fit dialog (before, the dialog ticked the measures it had been fitted with).

**Step 4 as built** (`analysis/structure.py`, no Qt): `song_structure(x)` (a song's beats'
coordinates) and `track_structure(emb, track_id)` give a `Structure` of `Part(label, start, beats)`
in order, covering every beat; `form` ("ABABCB"), `labels`, `of(label)`. As the spike, with only the
first `LABELS` eigenvectors computed (`eigh(subset_by_index)`), a short first run joined to the
next, and songs under `MIN_BEATS` (24) one part. On 40 songs of the user's refitted *all* (now with
the percussion): 8 parts a song, parts of 10–102 beats (median 30), 96 % of a song in parts that
come back, 0.2 s a song (0.7 s for 1 252 beats); a few songs alternating short sections fragment
(*The Ballad of Ira Hayes*: 49 parts of 8–40 beats), which step 5's clipping of part lengths to
12–64 beats is for. Tests: a synthetic A B A B C B read as that form (boundaries within the
smoothing, ±2 beats), deterministic, short songs one part, every test song covered in order.

**The panel's arrangement** (before step 2; the panel had about 30 options in one wrapping flow,
with End, Form and the groove share to come): a **main bar** with what is chosen for each walk
(Play, New walk, Keep, Preset; Space, Songs; Start, Length; End and Form when they come) and
**sections** shown below it on demand, toggled by buttons at the bar's end, several open at once,
remembered (`walks/sections`): **Pieces** (pieces, min/max/every, threshold, look back and ahead,
variety, seed, no repeats, other songs only: what presets set), **Sound** (tempo, beat, crossfade;
the groove share in step 3), **Steering** (momentum, palette and size, anchor, journey, waypoints);
song walks add **Form** (step 6). Tabs (one open, always taking their height) and an options
window (a click away from the walk) were set aside. Built: `SECTIONS`, `_flow`; a test (hidden
until toggled, several open, remembered); off-screen screenshots at 900 and 520 px.
*Then, after step 2*, for a maximised (landscape) window, where a panel is much wider than tall:
the **strip on the left and the controls on the right** (`QSplitter`, sizes remembered,
`walks/splitter`), the controls being the main bar and **tabs** (`TABS`; the tab remembered,
`walks/tab`) in a scroll area (no control cut off in a short panel). The "Now" line above the strip
is hidden until a walk plays. Other panels were looked at: Shadow has no list, Across's control
rows are short, Timelines already has a splitter; none changed. Screenshots at 1600 × 320 and
1000 × 320 px.
*Then, as the user meant it*: no tabs; the options in **group boxes**, each a form (one labelled
control a line), nested where they belong: **Songs** (space, songs, other songs only), **Walk**
(start and state, length, journey and waypoints, end and its song), **Pieces** (the preset; *Cuts*
and *Jumps* nested), **Sound**, **Steering** (momentum; *Palette* and *Anchor* nested). Nested
groups sit side by side, so every group stays a few rows tall. The groups are placed as
**newspaper columns** (`flow_layout.ColumnFlowLayout`: top to bottom, then the next column when
the height runs out; never split; a column's groups share its width; the holder's minimum width
follows the columns, in a scroll area). Play, New walk and Keep in a row above. Rows shown or
hidden whole (`QFormLayout.setRowVisible`). Measured: Songs 212 × 112, Walk 283 × 199, Pieces
414 × 239, Sound 202 × 88, Steering 367 × 153 px; at 1600 × 420 all fit in three columns, at
320 px tall they make one row and scroll sideways.

**End and journeys** (decided for step 2): the journey *To the focused song* already ends near that
song, so the song goes to the main bar's **End**: *Anywhere* (the length decides), *At the focused
song* (as the journey now: it ends a little after arriving), *End of a song* (played to its real
end). The Steering section's **Journey** keeps only the waypoints: *None* or *Through the
waypoints*; with an end song, the waypoints come first. Old settings and recipes map over (*To the
focused song* → End *At the focused song*; *Waypoints, then the focused song* → both).

**Step 2 as built** (`walk.py`, `gui/walks_panel.py`):
- Beats cover each song from 0 s to the end of its audio (measured on the user's library: the
  first beat at 0 s, the last ending at the file's end), so the very start is the song's first row
  and the real end its last.
- `Walker.start(..., lead_in=True)`: the first piece from the song's first beat (silent ones
  included); the cut is chosen on the audible beats as before, so the walk then goes on as one
  started at the first audible beat.
- `Ending(rows, after)`, `song_end_rows` (the last `ENDING_BEATS` = 32 audible beats),
  `ENDING_LEAD` = 30 s. From `after` on (checked when each piece is planned) the ending is appended
  to the goals; while it is due, a journey's last waypoint does not end the walk. Reached, the
  arrival piece plays to the song's last beat (`_song_end`), its gain on its first `REF_BEATS`
  audible beats. Given up (no route), the walk ends as journeys do. `resume` (and `start`,
  `needs_map`) take the ending; a resumed walk adds it at the same point (the piece before each
  jump). Recipes keep the pieces as played (the lead-in from 0 s, the ending to the song's end).
- Panel: *Start* gets *The focused song's beginning*; the main bar gets **End** (*Anywhere*, *At
  the focused song*, *End of a song* with a song picker, *The focused song* first); *Journey*
  becomes *None* / *Through the waypoints*. Earlier settings map over (`OLD_JOURNEYS`). With an
  ending, the walk plans in chunks until the ending is due, then whole (as journeys); the status
  line says the ending is on its way.
- Tests: the lead-in (the first piece from 0 s, then the same walk); the ending (not before its
  time, reached, to the song's last beat, the gain on its entry), at once, after a waypoint,
  resumed before and after; the panel (beginning to another song's end, End's picker shown only
  for *End of a song*, the old journey settings mapped).
- In a panel too short for its controls (narrow and under about 450 px tall) the main bar is
  squeezed and its last line overlaps the open section: the strip's minimum height wins. Left as
  it is.

**Step 5 as built** (`song.py`, no Qt; small additions to `walk.py` and `shadow.py`):
- **Forms**: `parse_form` reads typed forms (`A32 B24@-10% x x C16@>96 x`: capital letters for
  parts, `x` for the part that joins best, spaces optional; a length of 4–128 beats and a tempo,
  30–300 BPM or −50 % to +100 %, `>` gradual, both at a part's first slot), with errors that say what
  is wrong; `Form.text` writes it back. `NAMED_FORMS` (Flexible, Verse–chorus, AABA, Rondo);
  `form_from_structure` (a song's labels in order, lengths of each label's first part clipped to
  12–64 beats, at most 16 slots).
- **Planner** (`song_walk(walker, row, form, options, lead_in, ending, cancelled)` → `SongWalk`): a
  new part is the walk resumed for its length (`cut_after`); a return replays the part's stretch
  (`bodies`), cutting what comes before among its last `CUTS` = 16 beats and landing among the part's
  first `HEAD` = 12 beats (or 2 before), both scored exactly (`jumps_into_many`, landing by landing).
  Changes from the spike, both measured on the library (12 songs × Drift/Patchwork × flexible and
  verse–chorus):
  - A return cuts **only the part just played**, keeping at least 8 beats of it (or half): with
    short parts the spike's cut could remove the part before entirely (the test fixture showed it).
  - Each beat a return cuts from the parts (the cut, plus a landing past the part's start) costs
    1 % (`TRIM_COST`): the worst tenth of returning parts keeps 66 % of its length instead of 59 %,
    the returns as good (1.31 × the walk's own jumps, median, against 1.28); 2 % keeps 78 %
    but worsens the worst return a song (1.83 against 1.75).
  - A poor return (over `POOR` = 1.4 × the walk's own jumps, median, after 4 jumps) brings the next
    part; its own later slot becomes `x` (the spike's *C C C* runs gone). In `x` slots no part
    comes three times running.
- **Sharing**: in parts after the first, a share `SHARE` = 0.1 of the palette's cost applies
  before the palette's size is reached (`Walk.palette_early`). Without it a part spends 31–33 % of
  its time in states no other part uses; with all of the cost (the palette counted full), 10–12 %
  and the whole song falls to 6–9 sounds. Measured on 30 songs, palette 100 % (songs: 7.7 sounds a
  part, 14 a song, 24 % unshared):

  | Share | Sounds a part, Drift / Patchwork | Unshared | Sounds a song | Return / own jumps |
  |---|---|---|---|---|
  | 0 | 6.0 / 8.4 | 31 / 33 % | 10.8 / 15.8 | 1.15 / 1.20 |
  | **0.1** | 5.6 / 7.7 | 26 / 29 % | 9.2 / 13.9 | 1.16 / 1.17 |
  | 0.25 | 5.1 / 6.3 | 19 / 22 % | 8.5 / 10.6 | 1.11 / 1.15 |

- **Tempo**: a form with tempos makes the walk stretch; a part's pieces are stretched to its beat,
  piece by piece, the ratio folded (`walk.fold`); a gradual one moves linearly in tempo from the
  tempo before it, by each piece's middle. A part coming back replays its stretch, its tempo with it.
  Folding makes some parts sound at half or double the asked tempo in beats counted, as walks do.
- **Intro, outro, fade**: with `lead_in` the start's song from its first beat to its first section
  boundary (`track_structure`; 4–32 beats, else no intro and part A starts at the song's first beat)
  is the intro (`Walk.play_to`); with `ending` (rows, `song_end_rows`) the outro is the journey
  there played to the song's end (the journey map built on first use, 10–20 s); without one, or if
  it is not reached, the last 8 beats fade out: `Piece.fade` (a fade's progress at the piece's start
  and end), applied by `piece_audio`, so playing, WAV and recipes agree.
- Each piece has its part and time (`WalkPiece.part`: "B2", "intro", "outro"); `SongWalk` keeps
  `order`, `bodies`, `returns` (part, junction), `worst_return`, `form_played`, `part_sounds(emb)`
  (sounds and unshared share per part).
- **Re-roll** (`reroll(walker, song, label)`): everything before the part's first time is kept as
  it is; the part is walked anew (another seed, its old beats avoided); the other parts keep their
  stretches and every later return and the outro are planned again.
- **Recipes**: `to_song_recipe` is a walk recipe with a `song` entry (the form, the order, the
  bodies, the ending's song); `song_from_recipe` reads it back (None for a plain walk's). Pieces in
  walk recipes keep `part` and `fade` when they have them (`walk.piece_data`, `pieces_from_data`).
- On the library ("all", groove 0.25, palette 100 %): planned in 0.1–1 s without an ending; forms
  like *A B C C B C C B* from the flexible form; returns about 1.15 × the walk's own jumps (fixed
  forms worse: verse–chorus returns up to 2–3 × in some songs). Renders in scratchpad `song5/renders/`.
- Tests: forms (parsing, text round trip, errors, from a structure); parts as the order, returns
  replaying their stretch, cuts within the part before, no part three times running, the fade (and
  its sound: silent at the end, (1 − u)² in the middle); a poor return bringing the next part; tempo
  stretching; intro and outro; the sharing cost; re-roll; recipes round trip.

**Step 6 as built** (`gui/walks_panel.py`; `song.py`: the anchor, `SongWalk.ended`):
- A **Form** group (under Walk): *Form* (*Free walk*, the named forms, *From the start's song*,
  *Custom…*) and *Parts* (a line with the form's text; read-only for named forms, typed for Custom,
  shown in red with the error in the status line when it cannot be read; the typed form is kept in
  the settings). Choosing a form with the Palette off turns it to 100 % (status line says so).
  Length, Journey and the waypoints are off for song walks; End stays (*Anywhere*: the fade-out;
  *At the focused song* and *End of a song*: an outro to that song's end).
- Planned whole on the planner thread (`_Planner.song`; *From the start's song* reads the
  structure there), the map prepared first when an ending or the anchor needs it. The anchor option
  works as for walks (`song_walk(anchor=…)`). The panel handles a `SongWalk` as a walk that has
  ended (its pieces all planned): playing, the 3D views' drawing, Meters' prefetch and export are
  unchanged.
- The strip gets a **Part** column (second; hidden for free walks), the part's later pieces in
  grey. Its menu: **Re-roll part B** (`_Planner.reroll_part`; played on from the same moment if
  it is kept, else from the part's first time); *Re-roll from here* and *Remove* are off in a song
  walk.
- Status line: *Song walk in all: intro, A B B C C B C C, ending with …, 2:33, 28 pieces from 9
  songs; worst return 2.65; sounds per part A 9, B 7, C 9 (unshared 44 %)*.
- Recipes: a song walk saves `to_song_recipe`; loading one restores the form in the Form group
  (named if it is one) and shows the song walk at once (no planning), its parts re-rollable.
- Tests: the panel test gains the Form group (palette turned on, Parts read-only or typed, errors,
  the typed form saved), a song walk planned (parts in the strip, status), a part re-rolled (what
  comes before kept), the recipe saved and loaded back as a song walk, and back to a free walk
  (Part column hidden). Off-screen smoke on a 16-song scratch library (Flexible from a song's
  beginning to another's end: planned in 1.2 s, played; re-roll; *From the start's song*;
  screenshot; exit 0, no warnings at closing).

**Step 7 as built** (docs): the user guide's *Song walks* (Walks), with the percussive measures in
*Measures*, Timelines, Meters and the Fit dialog (steps 3 and the standard spaces); How it works
§4 (the percussive part), §5 (the measures), §7 (the spaces), §12 (labelled structure), §17
(groove, palette, start and end, song walks), §19 (cost) and its diagram; the README; new-ideas.md
(§6 built, §7's vocabulary measured).

**Open**
- Returns are the weakest joins (as built: about 1.15–1.3 × the walk's own jumps, median; the worst
  in a song about 1.75 ×; fixed forms worse). If they show, try a longer search for the cut (the part
  before walked on a little); landing up to 2 beats before a part's stretch is built.
- Song length: more parts, longer parts, or a part coming back longer at the end.
- Varied returns (the second half of a part walked anew, as choruses change before a bridge).

### M22 – A walk's timeline (done)
Timelines shows songs; a walk is made of many. A third mode of the Timelines panel, **The walk**,
shows a walk (or song walk) on its own clock: every song track (measures, spectrogram, notes,
components, states) is the pieces' stretches of their songs laid end to end (a stretched piece
squeezed to the time it plays), and tracks only a walk has show how it is made. The playhead follows
the walk; clicking seeks it.

**Decisions**:
- **Song tracks on the walk's clock** (`analysis/walk_timeline.py`, no Qt): each piece takes its
  song's values from its start for its length in its own song (`source_length` when stretched),
  placed at its time in the walk. Novelty and speed are computed on the walk's own coordinates (they
  show how much the sound moves at each jump), not per song.
- **Walk tracks**: *Songs* (a band per piece in its song's colour), *Parts* (song walks: A/B/C
  bands, B2 = part B's second time), *Junctions* (a stem at each jump, its height the junction;
  returns marked apart), *Groove change* (at each jump, how much the groove changes from the beats
  before to the beats after), *Palette* (distinct sound states played so far), *Tempo* (the BPM
  each piece plays at) and *Gain* (its loudness correction).
- **The panel**: the mode beside *One song* and *Several songs*, its own track list (default: Songs,
  Parts, Junctions, spectrogram, states, novelty) and a *Walk* group in *Add track*; a *Walk*
  preset. The Walks panel publishes its pieces and its position on the walk's clock (`AppState`);
  Timelines redraws at most every second or two as an endless walk grows; hovering names the
  piece's song, the time in it and its part; a click seeks the walk. The 3D surface shows the
  walk's image tracks too.
- Per beat first (the stored values: instant). **Per frame** later: the frame analysis already
  analyses just a piece's stretch (as for the Meters); a 3-minute walk is 30–60 stretches.

**Steps**
1. `walk_timeline.py` (song tracks on the walk's clock, walk-only tracks), `AppState` (the walk's
   pieces, position, seek requests), the Walks panel publishing them; tests.
2. Timelines' *The walk* mode (tracks, presets, playhead, hover, click to seek, the surface); test
   and off-screen smoke.
3. Per frame; docs (user guide, How it works).

**Steps 1–2 as built** (`analysis/walk_timeline.py`, `gui/timelines_panel.py`, `gui/state.py`,
`gui/walks_panel.py`):
- `walk_series(key, pieces, context, emb, per_frame, cache)`: song tracks cut piece by piece
  (values whose times fall in the piece's stretch of its song, placed at `at + (t − start) ×
  length / source_length`); novelty and speed on the walk's coordinates; the walk tracks as above
  (`Series` kinds *bands* and *stems*, `Series.marks` for returns; groove change: the mean groove of
  the 4 beats before a jump against the 4 after). `piece_at`, `song_time` for the cursor;
  smoothing leaves bands and stems alone. Song series are cached per track, so a growing walk only
  loads its new songs.
- `AppState.walk_pieces` / `walkPlanChanged` (a copy of the plan's pieces, published as the walk is
  planned, rebuilt or cleared), `walk_time` / `walkTimeChanged` (from the Walks panel's clock),
  `walkSeekRequested` (Timelines → `WalksPanel.seek`).
- Timelines: *The walk* mode with its own tracks (`timelines/walk_tracks`; default `WALK_PRESET`),
  a *Walk* group first in *Add track* and a *Walk* preset; redrawn at once when a walk starts or
  ends, else at most every 1.2 s; playhead on the walk's clock; the cursor names song, song time,
  part and piece; a click seeks the walk; the 3D surface takes the walk's image tracks. A walk not
  in the toolbar's space is said so; Per frame shows per beat for now (said in the info line).
- Tests: on the synthetic project, every beat of a stretched walk at its place with its song's
  value, states, an image, novelty and speed, and each walk track (bands, junctions with the song
  walk's returns marked, groove change, palette non-decreasing to the distinct states, tempo and
  gain steps), `piece_at` and `song_time`; in the panel test, the pieces published, the walk mode's
  tracks and title, the playhead following `seek`, the cursor text, a click seeking, each mode
  keeping its own tracks, the redraw for a new walk and *No walk* after clearing. Off-screen smoke
  on the scratch library (a Flexible song walk with every walk track, an endless free walk growing;
  screenshots; exit 0).

**Step 3 as built** (`gui/frames.py`, `analysis/walk_timeline.py`, `gui/timelines_panel.py`):
- `FrameCache.excerpts(owner, spans)`: the analyses ready for these spans (an excerpt covering the
  span, or the whole song's), the others started; kept while the owner shows them (its last call's
  spans, the latest `WANT_EXCERPTS` = 240), beside the 32 the Meters' prefetch keeps. Timelines
  releases them when it leaves the walk mode or per frame.
- `walk_series(..., per_frame, frames_for)`: each piece from its analysis (`span_of(piece)`),
  cached by span; a piece without one keeps its per-beat values, or is blank in images whose
  per-frame rows are finer (spectrogram 128 bands against 64); speed from per-frame coordinates
  (the space's model), novelty and states per beat.
- Timelines: per frame in the walk mode asks for every piece, redraws (at most every 1.2 s) as they
  come, says how many are ready; per-frame images on a grid of frames (up to 4 000 columns), since
  stretched pieces make the frames uneven; the 3D surface too.
- Measured on the scratch library: the 28 pieces of a 2:33 song walk analysed in 4.8 s.
- Tests: per frame with three pieces analysed (frames there, beats elsewhere; blank image rows for
  the others; states unchanged); in the panel test, per frame until every piece is ready.
- Docs: How it works §12 (*A walk's timeline*), the user guide (Timelines: *The walk*).

### Remembered controls (done)
An audit of every control against what is saved at quit. Newly saved, through `gui/persist.py`
(`remember(widget, key)`: restores now, saves on each change; QCheckBox, QComboBox by item data,
spin boxes, sliders, QSplitter, QTabWidget):
- Each 3D view (`views/<key>/…`): State map, Links, Colour, Cloud and its size, the cloud's songs
  (`cloud_from`, restored when the space's list is filled), Hide silence, Similar sounds, Follow
  playhead.
- Timelines: the follow window and the list/plots splitter. Song: section scale, splitter. States:
  both combos, splitter. Across songs: the tab, the counts, Same song too, Alignment path.
  Audition: mode, "each … s", Match loudness (restored after the handlers, so the mixer follows).
  The transport volume.
- Left transient: the Songs search and opened groups, Audition decks, the shadow on/off switch,
  Across's Follow playback (auditioning a match switches it off), the songs to compare, and the
  Fit, Layouts and Selection dialogs (filled from the spaces and selections themselves).
- Test: a window's controls changed, closed, a new window shows them (and the mixer, the path and
  the player follow).

## Open

Left for later, from the milestones above:
- Placing songs of another selection in a selection's space (M9b): `EmbeddingModel.transform`
  already places any analysed song's segments; giving them states and showing them is not built.
- Tempo matching (time-stretching) on the Audition decks, for mixing songs of different tempi
  (the walks' `stretch` could serve).
- Walks: compatibility from other spaces (a jump judged in one space, checked for key, tempo or
  loudness in others); journeys saved in recipes.
- Moving the 3D views onto `Scene3D`, as the Map's 3D layout uses.
- Melody pitch (`pyin`) as an optional extra measure group.
- Timelines, *one track, several songs*: offer the image tracks too (spectrogram, harmony,
  timbre, spectral shape, pitch energy, notes, pitch, bass), not only curves and states; e.g. a
  small image per song, stacked, on the same time axis (seconds, % or aligned). Today
  `_draw_rows` stacks one value per song and time, so images need their own layout.
- 3D view, per-frame paths (looked into, not built): the per-frame analysis projected through a
  space's model is cheap (about 1 s of analysis, shared with Timelines; projection in milliseconds;
  PC and measure axes only, UMAP keeps no model) and consistent (a beat's frames average to the
  beat's point: correlation 1.00 in timbre and harmony, 0.89–0.99 in "all"). But frames jitter
  far more than beats: about 25 frames a beat, each step about half the song's spread, and a cloud
  1.2–1.6 times wider than the beats' (attacks, decays, drum hits). The beat is the honest average
  below which the sound itself jitters, and the unit of the cloud, states and distances, so paths
  stay per beat, unsmoothed. Smoothing in the full space first would change nothing for PCA and
  measures (linear) and be arbitrary for UMAP. The only per-frame option left: a playhead moving
  within the beat, which would jitter too.
- A **modulation** measure: how the sound fluctuates within about a second, per mel band: tremolo
  and vibrato (4–8 Hz), roughness (20–50 Hz), pulses within the beat. The four `*_var` measures are
  a one-number version of it. Try a modulation spectrum first (a Fourier transform of each band's
  envelope over about a second, pooled into a few rates and band groups); a wavelet scattering
  transform (`kymatio`) gives the same kind of information more completely, at the cost of a
  dependency, more computing and hundreds of coefficients to condense. Needs re-analysis (a new
  feature group). Wavelets elsewhere would add little: the VQT already is a wavelet-like
  transform for pitch, and the mel bands already merge the STFT's fine treble bins.
- A **scalogram** track in Timelines: a wavelet transform of a measure's curve over a whole song
  (loudness, novelty, a component), one image showing structure at the scales of beats, bars and
  sections together. A view, no re-analysis. Related: a time scale for the whole space (segments
  of 1 beat, 2 beats or a bar, refitted, so cloud, states, distances and paths share it); put
  aside, large (re-analysis and refit per scale).

## Decided
- Within-segment standard deviation of the scalar measures: stored (feature version 2).
- Melody pitch (`pyin`): not now (see Open).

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
