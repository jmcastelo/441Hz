[Development notes (GUI plan)](index.md) › Stack and architecture

# Stack and architecture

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
library.py         catalog (SQLite): music folders, songs, their files and tags, which are in the library, analysis status,
                   selections
look.py            a look at the music folders: what is new, moved, retagged or gone (M54)
collection.py      all the songs in the music folders as a tree, and ticks that wait to be applied (M54)
dropped.py         folders, files and playlists dropped on a window: which songs of the collection they mean (M54)
song_tree.py       songs grouped by artist, album, genre or decade: for the Songs panel and the Library window
fingerprint.py     what a song is known by: a hash of its coded sound
music_files.py     finding audio files, reading their tags, guessing them from the path
versions.py        the libraries that analyse the songs, recorded with each analysis
old_analyses.py    caches left by other versions of the analysis: listed, and deleted on request
audio.py           decoding with ffmpeg (libsndfile as fallback)
features/          per-beat extraction (extract.py), the parallel batch (batch.py), the per-song
                   feature cache (store.py), per-frame analysis of one song (frames.py)
embedding/         measures and spaces (measures.py), PCA model and embeddings (model.py), states: fitted, given to new songs,
                   carried over (states.py, M54), sticky HMM decoding (_sticky.py), new songs in a space as it is (placing.py, M54),
                   context spaces (context.py), 3D layouts (layouts.py), display axes (axes.py)
due.py             what a saved space needs to hold its selection's songs: nothing, some of them placed, or a new fit (M54)
parts/             separating a song into its parts and instruments: the networks, in processes of their own (run.py, worker.py),
                   what is kept of each song (store.py), and whether it has backing voices (voices.py; M58)
chords/            the networks that hear chords, and what they heard
notes/             the network that hears the notes of the parts (dettato.py, dettato_model.py), over a song (song.py) and over
                   many (run.py), and which of the notes count (rules.py; M56)
analysis/          self-similarity and novelty, passage search, DTW alignment, state statistics,
                   timelines, meters, song summaries (profiles.py) and the song map (songmap.py);
                   of separated songs: who leads (lead.py), and the tune of one that is an instrument (top_line.py), the river,
                   what comes back of each part, the band wheel, two sides that take turns (turns.py), the painted
                   score (score.py), from the notes that Dettato heard or the program's own; which of those notes
                   a cut would break (held.py; M57), and how many of them two passages share (alike.py; M57); the rounds of
                   chords that songs go through, and the chords of their sections (song_rounds.py; M57), which chord mostly
                   follows which, and where some chords are heard (chord_habits.py; M57); whether two of them start their notes
                   together (in_time.py; M58)
audition.py        decks, excerpts, loudness matching and the mixer of the Audition panel
mix.py             a separated song as its sliders say: from the song and its parts, live or to a file
lanes.py           the lanes of a walk that mixes parts, and what each of them does (M58)
parts_walk.py      walks that mix the parts of several songs (M45), what they choose among (parts_choice.py), how long
                   their pieces are (parts_draft.py; M58), when the lanes beside the first four play, and whom they listen to
                   (parts_added.py; M58), and their sound (parts_sound.py)
wishes.py          what one wishes of such a walk, as marks (M57); how the planner goes by them (parts_wishes.py), and how they are
                   called (wish_words.py); how many songs can do what is asked for (who_can.py)
written_chords.py  chords as one writes them for such a walk (M57); which of them its harmony is asked for on which beat, and in which
                   key (wished_chords.py)
like_song.py       a song as wishes: what it does, bar by bar, written as marks, and how well others can follow it (M57); how loud its
                   sections are, and who rests (song_level.py); where a walk starts that may start anywhere (parts_start.py)
sections.py        its sections: the marks written out where a section comes back (M57); what a hand does to a mark that is seen in
                   several places (wish_marks.py), and the pieces that come back (parts_returns.py)
playlist.py        playlists: written as M3U8, of songs or passages, and read as M3U, PLS or XSPF
project.py         Project: catalog, feature cache and spaces per selection, in one entry point
```

The GUI is a layer on top:

```
gui/
  app.py           MainWindow: panels, player bar, menus, toolbar and status bar
  layout.py        QtAds docking: built-in and saved layouts, extra views and maps, session restore
  state.py         AppState (QObject): the single source of truth, broadcast via signals
  player.py        Player: what plays, from where, and smooth position updates (~30 Hz)
  sounds.py        the two ways it sounds, one in place of the other: a file (QMediaPlayer), a stream of ours
  mixer.py         My mix: which mix is in force, kept between sessions, and what the player plays of it
  mix_choice.py    the list of the ready-made mixes and My own
  mix_writer.py    writes a song as mixed to a WAV file, in the background
  mixer_dock.py    Mixer panel: the page of what plays, a song's or a walk's
  mixer_panel.py   the page of a song: a row for each of its parts, and for whoever leads
  lanes_panel.py   the page of a walk that mixes parts: a row for each of its lanes
  lane_mixer.py    how loud each lane of such a walk is heard, from full with every walk
  hands.py         what can be done by hand to the sliders of either
  mixer_rows.py    its rows: name, slider, what it stands at, Off and Alone
  fader.py         a mixer's slider, with a bar for how loud the part is right now
  audio_engine.py  the audio thread (QAudioSink) of the streams: board, shadow, walks, the player's mixes
  transport.py     play/pause, seek slider, time, volume, current song (fixed bar, not a panel)
  jobs.py          JobRunner: one background job at a time, progress, cooperative cancel
  rubbish.py       Rubbish: Python's collector run in the window's thread alone, the large collections once no sound is made
  job_bar.py       status-bar progress, ETA and Cancel
  dialogs.py       selections, fit a space, failed files
  library_window.py   the Library window: what to list of the collection, and its ticks; it puts together the files below
  collection_view.py  its tree: boxes to tick, circles for the work, what is about to change
  work_bar.py      the line over the tree: which songs are meant, the buttons for them, and the progress of a job in their place
  song_work.py     what the buttons do: asks, runs the job and says how it went
  parts_dialog.py, chords_dialog.py, notes_dialog.py, delete_work.py   what is asked before separating, hearing chords, reading notes
                   and deleting
  draft_line.py    the line below: what the ticks would do, how long it takes and how much room
  new_songs.py     the line above it: what songs get when they join the library, besides their analysis
  place_line.py    its title: how many songs there are, and where, shortened if there is no room
  drops.py         taking what is dropped on a window, and asking about what is in no music folder
  news.py          the button in the status bar for what a look at the music folders found
  preview.py       playing a song that may not be in the library, or a few seconds of one
  music_folders.py    adding and removing music folders
  refits.py        whether an update fits the spaces again or places new songs in them, and the button that says when a fit is worth it
  first_start.py   what is asked when there is no library yet
  folder_tree.py   the folders of the collection, to tick (selections)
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
  song_panel.py    inside one song: state strip, form, novelty, sections, and the matrix
  song_matrix.py   the matrix, a class for each picture: self-similarity, recurrence, what comes back of each part
  song_squares.py  what these pictures show and say, in any size: for the matrix and for songs side by side
  part_colours.py  one colour for each part and instrument, the same in every picture
  portraits_panel.py   Portraits: one picture of the focused song, large, or of every song, small (the herbarium);
                   it puts together the files below
  picture_options.py   its options, one class per group of controls, each made and tested alone
  picture_data.py  what a picture draws, for any song and any options, kept while the space is the same; no controls
  pictures.py      a class for each picture: it puts any song in any number of views, and draws them again
                   when its options change
  portrait_view.py, lead_view.py, rhythm_view.py, tapestry_view.py   the views that draw them
  herbarium.py     the herbarium's songs, and the orders they can be put in
  side_by_side.py  Side by side: the checked songs in several pictures at once; it puts together the files below
  picture_grid.py  square cells in rows and columns, whose names stay in sight; it knows nothing of songs
  side_names.py, side_options.py, side_image.py   the names of songs and pictures; the panel's controls; the grid as one drawing
  picture_keys.py  what the colours of a picture stand for, and what may be compared from song to song
  matrix_view.py, matrix_pictures.py   a song against itself, as pictures like those of Portraits
  band_wheel_view.py   the band wheel, large and small; legend_rows.py paints the legends made of coloured rows
  image_file.py    a drawing in a file, as PNG or SVG
  chart_image.py   a chart with its title as one drawing, for such a file (Timelines)
  song_shape.py    what the pictures along a song's time share: a shape drawn at any scale, as a track of Timelines, …
  shape_view.py    … or as a small picture
  river.py, talk.py, score.py   such shapes: the band as streams, question and answer, the painted score; as pictures
                   beside others in river_view.py, talk_view.py, score_view.py
  who_shape.py, image_shape.py, song_rows.py   *Who plays* and the image tracks as such shapes; the pictures of several songs, a row each
  sides_form.py    who is on each side of question and answer
  part_ticks.py    a song's parts and instruments as boxes to tick, each in its colour
  timelines_panel.py   measures, components and states against time, one song or several
  spectrogram3d.py a vector measure over time as a pygfx surface (3D surface panel)
  meters_panel.py  the measures at the playing instant (levels, spectrum, harmony, space)
  audition_panel.py    the decks and their panel
  across_panel.py  across songs: similar passages (A/B), compare two songs (DTW), similar songs
  stats_panel.py   Statistics: the songs chosen, the views beside their table
  stats_table.py, stats_columns.py   the table; which of its columns are shown (presets, and those ticked by hand)
  states_panel.py  selection-wide states: usage per song, transition matrix
  map_panel.py     Map: every song as one point (Map/Axes layouts, 2D, 3D, distance matrix)
  walks_panel.py   Walks: the walks made, the pieces' table and lanes, playing and saving them
  walk_controls.py the options of the Walks panel, one class per group of controls, each made and tested alone
  part_lanes.py    the lanes of a walk that mixes parts, and the ruler above them, which keep the axis of time for the strip as well;
                   how high the lanes and the rows above them are, by themselves or by hand (lane_height.py),
                   how much of the walk they show and how one moves along it (lane_zoom.py)
  wish_strip.py    the strip of wishes between the two (M57): its buttons and menu, and what it remembers
  wish_rows.py     its rows, clicked and dragged; how they are drawn, with what the walk did and how many songs can (wish_paint.py),
                   which are counted while one moves a mark (walk_advice.py)
  wish_card.py     what a right-click on a mark opens: its value, its place, the glide, here only, free, remove
  chords_editor.py the chords of a mark in that card: written, or taken from a list of rounds or from a song; where these come
                   from (walk_chords.py); what may come after the last one (next_chords.py), and hearing it (chord_examples.py)
  like_dialog.py   *Like a song…*: the song, what is taken over from it, what it plays itself (M57); the list of songs with their
                   sections (like_list.py), and how these are found out, some at a time (like_songs.py)
  controls.py      makers of controls in a line: a list to choose from, a number, a share, a tick box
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

Python's own rule for its collector is off while the program runs (`rubbish.py`): it runs in whichever thread has just made one object too
many, and a widget freed in another thread than the window's can crash Qt. A timer of the window's thread does the work instead. It leaves
the large collections for later while the program makes the sound itself, as nothing else in Python runs meanwhile.

Python 3.14 starts worker processes with *forkserver*, which re-imports `__main__`: every entry
script must guard its top level with `if __name__ == "__main__":`, or workers re-run it.

---

[Contents](index.md) · [Testing](testing.md) →
