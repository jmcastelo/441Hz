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
  space_view.py    pygfx 3D view (one per panel): base space, cloud, trajectories, playhead, picking
  flow_layout.py   wrapping layout for panel controls
  transport.py     play/pause, seek slider, time, current track (fixed bar, not a panel)
  jobs.py          JobRunner: one background job at a time, progress, cooperative cancel
  job_bar.py       status-bar progress, ETA and Cancel
  dialogs.py       music folders, fit a space, failed files
  components_panel.py  composition and scalar correlations of the current space's components
  song_panel.py    inside one song: self-similarity, spectrogram, state strip, novelty, sections
  spectrogram3d.py the song's spectrogram as a pygfx surface (Spectrogram 3D panel)
  across_panel.py  across songs: similar passages (A/B), compare two songs (DTW), similar songs
  states_panel.py  library-wide states: usage per song, transition matrix
  state_info.py    StateInfo: per-state shares, profiles, transitions, descriptions (cached in AppState)
```

Panels never talk to each other directly. They read from and write to `AppState`, which emits:

| signal                         | emitted when                                  |
|--------------------------------|-----------------------------------------------|
| `embeddingChanged(Embedding)`  | a different embedding is loaded               |
| `selectionChanged(int)`        | another selection of songs is explored        |
| `shownChanged(list[int])`      | the songs picked in the song list change      |
| `currentTrackChanged(int)`     | the playing / focused track changes           |
| `positionChanged(float)`       | playback position (s) moves                   |
| `seekRequested(int, float)`    | any view asks to play (track, time)           |
| `axisRequested(int, str)`      | a panel asks to show a source on X, Y or Z    |
| `markersChanged(object)`       | passages to point out (source and matches)    |

Adding a panel means connecting it to `AppState`, not to every other panel, and registering it
with `Docking` (`layout.py`), which makes it arrangeable and saves the arrangement between
sessions. Derived facts shared by several panels are computed once and cached in `AppState`
(e.g. `state_info()`).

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

### M7 – Panels with QtAds (done)
Not everything at once, and arranged at will:
- The 3D view is the fixed centre; Library, Across songs, Components, Song and States are QtAds
  panels. The player is a fixed bar under the docking area, outside the panel system.
- View → Layouts (Ctrl+1…6): *Explore* (default: library docked, the rest pinned to the edges),
  *3D only*, *Inside a song*, *Across songs*, *Sound states*, *Everything*. Pinned panels are tabs on
  the window edge that slide out when clicked. "Save current layout as…" keeps your own
  arrangements by name; the arrangement in use is restored on the next start.
- View → Panels shows or hides each panel.

## Planned

The milestones from ideas gathered after M7. Each starts with the riskiest part as a short spike,
so a dead end shows up before the rest is built. Order: M8 is small and settles the window (done);
M9 changes how data is organised, so it comes before the views that will live inside it (done); M10 and
M11 share the frame-level analysis of one song; M12 builds on M11's meters.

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
  `ready(track_id)`), plus `AppState.get_model`. Shut down in `closeEvent`.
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
