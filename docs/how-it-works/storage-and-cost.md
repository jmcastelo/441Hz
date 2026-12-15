[How it works](index.md) › Storage, caching and cost

# Storage, caching and cost

Most of what 441Hz computes is expensive to compute and cheap to keep: analysing a song takes a
couple of seconds of processor time and fitting a space seconds to minutes (see [Cost](#cost)),
while reading either back is a matter of loading a file. The program therefore stores every result it can reuse, and the main difficulty of storage becomes knowing
**when a stored result is no longer valid**: when a file has changed, when the analysis has changed,
or when the songs a space was fitted on are no longer the selection's. Each store below answers that
question in its own way, always by comparing a small **fingerprint** kept with the result against
the current state, never by trusting that nothing has changed. The second part of the page gives
the cost of each step, as measured.

## Storage and caching

Everything lives in one data folder: `~/.local/share/441hz` by default (under `$XDG_DATA_HOME` when
that is set), or the folder named by the `HZ441_DATA` environment variable. The music files
themselves are only ever read.

### The catalog

The **catalog** (`library.py`) is an SQLite database, `library.sqlite`. It holds the music folders;
the files, each with its size, modification time and tags (title, artist, album, genre, year, track
number, duration; read with mutagen); the analysis status and errors; and the selections (each
definition as JSON, and the members of hand-made ones).

**When a file has changed.** A file counts as changed when its size or its modification time differs
from the catalog's record; changed files are analysed again. Comparing these two numbers costs one
`stat` per file, so a rescan of thousands of files is quick, and it never needs to read the audio.
Tags added in a newer version of the program are read once on the next scan, without analysing the
audio again.

**Guessed tags.** Many files lack some tags, or carry placeholders instead ("Track 05", "Pista 05",
"Unknown artist"). Title, artist, album, year and track number missing from a file in this way are
guessed from the folders below the music folder and the file name (`path_tags`), which understands
the usual layouts:

- folders `Artist/Artist - Year - Album/[CD n/]NN - Title`, `Artist/Album`, `Year - Album`,
  `Album (Year)`;
- file names `Artist - Title` and `Artist - Album - NN`.

The guesses are stored with the tags and listed in the track's `guessed` column, so the program can
show which tags are guesses; the files are never written to.

### Features

The **features** (`features/store.py`) are kept as one compressed NumPy file (`.npz`) per song: the
beats' times and durations, the song's duration, tempo and segmentation, the per-beat groups of
features (`g_<group>`), and the song-wide values its per-frame analysis depends on (`frame_song`,
see *Excerpts* in [Inside one song](inside-one-song.md)), which walks need to analyse their pieces.
Files are spread over sub-folders of a thousand songs each (`0000/`, `0001/`, …, by track id), so that
no folder holds tens of thousands of files, and each is written to a temporary file first and then
renamed, so a crash never leaves a half-written one.

**When the analysis has changed.** The files sit under a folder named after a hash of all the
extraction parameters (`config.py`): the first 10 hexadecimal digits of the SHA-1 of the parameters
written as JSON, which include a version number bumped whenever the extracted feature set changes
(now 7, since the modulation spectrum was added). The parameters are also saved beside the files, as
`config.json`. Changing any parameter therefore starts a separate cache instead of mixing
incompatible features, and the old cache stays usable if the parameters are set back.

### Spaces

**Spaces** are stored under `embeddings/<config>/s<selection id>/`, per feature configuration and per
selection. Each space has three files:

- `.npz`: for every segment, the coordinates, times, durations, silence flags, states (with their
  centres, confidences and transitions), the scalar measures, the Tonnetz, the percussive block, the
  letter of its song's part (one byte) and the 3D layouts; for every song, its three
  [form measures](inside-one-song.md#form-measures); plus the space's description of its components;
- `.model.pkl`: the fitted model (the standardisation, the block weights and the PCA), which
  places new material in the space (the per-frame views use it; a context space has none);
- `.json`: a description with the settings and a **signature** of the songs it was fitted on.

**When the songs have changed.** The signature is the first 16 hexadecimal digits of the SHA-1 of the
sorted ids of the songs fitted on. When the selection's analysed songs change, the signature computed
from them no longer matches, and *Update library* refits the space with its own settings. Two other
cases make a space out of date: a standard space fitted as the standard whose definition has changed
since (it follows the definition as it is now), and a [context space](sound-states.md#context-spaces)
whose source's states have changed since (the description keeps a signature of the source's states).
Spaces saved before selections existed are moved into *All music* (`s1`) when the program starts.
A space saved before song forms gets them at start-up, in the background, or from *Update library*
(the description records the way its forms were made: `"forms": 1`), without being refitted.

### Song summaries

The **song summaries** of the [Map](songs-as-points.md) are kept in one file for the whole catalog,
`features/<config>/profiles.npz`, one row per song. Each row is **stamped** with its feature file's
modification time: a missing song, or one whose feature file has a different time (it was analysed
again), is summarised again when the Map next needs it, which is cheap enough (about 2 ms a song)
that no separate step is needed. The file also keeps a signature of the summary rules: a version
number (now 4, since the modulation spectrum joined), the silence threshold and the list of columns. A change of any of them recomputes
every summary.

### Walks and the shadow

**Walks** store nothing unless asked: recipes, WAVs and playlists are files you save. What is
expensive to build is kept **in memory** until the program quits:

- the shadow's and the walks' search tables (one per window length, the three most recently used;
  see [the window search](shadow-voice.md#window-search)), per space, pool and groove share;
- the [map of joins](walks.md#the-map-of-joins), per space, pool, groove share and look back / ahead.

## Cost

Measured on the development machine (20 cores). Where a figure was measured on the development
library, that library had 316 songs, about 150 000 beats.

### Analysis and spaces

- **Analysis**: about 1.9 s of processor time per 4-minute song (0.6 s before pitch across octaves
  was added, 1 s before the percussive part, 1.7 s before the modulation spectrum, which takes
  about 0.25 s of it), about 12 songs per second in parallel. The feature files grew by 11 % with
  the modulation spectrum (84 to 93 MB for 161 songs). A library of
  thousands of songs is thus analysed in minutes, once; afterwards only new or changed files are.
- **Fitting a space**: seconds for thousands of songs. The standardisation and the PCA are fitted
  out of core, on a sample of non-silent segments from each song streamed through them, and the
  sampling keeps the time nearly independent of the library's size. Gaussian-mixture and
  hidden-Markov states take longer (about 12 s for 64 states on 20 000 segments): with full
  covariances, each step of their fit costs $`O(K d^2)`$ per segment for $`K`$ states in $`d`$
  dimensions, against $`O(K d)`$ for k-means. 3D layouts take the longest (t-SNE about 3½ minutes for a million
  segments).
- **Song forms**: every song's [labelled parts](inside-one-song.md#labelled-structure) and form
  measures, when a space is fitted: about 8 s a space for 161 songs (0.024 s a song for the parts,
  with one BLAS thread, and 0.005 s for the measures), so about 14 minutes for the eight standard
  spaces of 2 000 songs.
- **Drawing**: the 3D view renders a 1-million-point cloud in about 3 ms per frame.

### The shadow voice

Planning a whole song takes under a second on a library of 316 songs (about 150 000 beats), every
preset included. Memory is dominated by the search tables. A table holds one descriptor per window,
$`Q \cdot d`$ float32 numbers ($`Q = 4`$ sub-windows of $`d`$ columns), so for $`N`$ windows it takes

```math
N \cdot Q \cdot d \cdot 4 \ \text{bytes} \approx 150\,000 \times 4 \times 16 \times 4 \ \text{bytes} \approx 38 \ \text{MB}
```

for a 16-component space: the "about 40 MB each" measured. With the percussive block appended
($`d = 16 + 23 = 39`$), the same formula gives about 94 MB a table. The search tables took up to about
220 MB at the peak, as measured before the block was added (a peak of about 410 MB for the whole
process, of which 190 MB were Python, the libraries and the space). Rendering a minute of the song
with its shadow takes about a second.

### Walks

- **Planning**: a minute of walk takes 0.1–0.3 s, so an endless walk planned 30 s at a time keeps far
  ahead of what plays.
- **The map of joins**: about 10 s for 316 songs (9–13 s measured), once per space and look back /
  ahead. It is small, under 10 MB: about 700 000 edges, each two region numbers and a score (three
  4-byte numbers, about 8.4 MB in all).
- **Journeys**: once the map exists, a journey takes 0.2–2.6 s to plan.
- **Stretching**: a 2-second piece takes about 50 ms, well within what the live voice needs.
- **Song walks**: a song's labelled structure takes 0.2 s; a whole song walk (2–3 minutes) 0.1–1 s,
  plus the outro's journey when it ends at a song's end.

### Song summaries

About 2 ms a song (a few seconds for a library of thousands, once). A map of thousands of songs then
takes milliseconds, and the distance matrix of 1 500 songs, about 1.1 million pairs
($`1500 \times 1499 / 2`$), under half a second.

---

← [Walks](walks.md) · [Contents](index.md)
