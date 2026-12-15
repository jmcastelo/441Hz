[How it works](index.md) › Storage, caching and cost

# Storage, caching and cost

## Storage and caching

- **Catalog** (`library.py`, SQLite): music folders, files with size, modification time and tags
  (title, artist, album, genre, year, track number, duration; read with mutagen), analysis status
  and errors, and the selections (definition as JSON, members of hand-made ones). A file counts as
  changed when its size or modification time changes; changed files are analysed again. Tags
  added in a newer version are read once on the next scan, without analysing the audio again.
  Title, artist, album, year and track number missing from a file (or placeholders such as "Track
  05", "Pista 05", "Unknown artist") are guessed from the folders below the music folder and the
  file name (`path_tags`: `Artist/Artist - Year - Album/[CD n/]NN - Title`, `Artist/Album`,
  `Year - Album`, `Album (Year)`, `Artist - Title`, `Artist - Album - NN`), stored with the tags
  and listed in the track's `guessed` column; the files are never written to.
- **Features** (`features/store.py`): one compressed NumPy file per song, under a folder named
  after a hash of all extraction parameters (`config.py`). Changing a parameter therefore starts a
  separate cache instead of mixing incompatible features. Each file also keeps the song-wide values
  its per-frame analysis depends on (`frame_song`, see *Excerpts* in [Inside one song](inside-one-song.md)), for walks.
- **Spaces** (`embeddings/<config>/s<selection id>/`): for each space the coordinates, times, silence, states and 3D layouts of
  every segment (`.npz`), the fitted model (`.model.pkl`) and a description with the settings and
  a signature of the songs it was fitted on (`.json`). When the selection's analysed songs
  change, the signature no longer matches, and *Update library* refits the space with its own
  settings. Spaces from before selections existed are moved into *All music* (`s1`).
- **Song summaries** (`features/<config>/profiles.npz`): one file for the whole catalog, each
  song's row stamped with its feature file's modification time; a missing or changed song is
  summarised again when the Map next needs it, and a change of the summary rules (a version
  number, the silence threshold, the list of columns) recomputes them all.
- **Walks**: nothing is stored unless asked (recipes, WAVs and playlists are files you save); the
  map of joins is kept in memory per space, pool and look back / ahead until the program quits.

## Cost

Measured on the development machine (20 cores):

- analysis: about 1.7 s of processor time per 4-minute song (0.6 s before pitch across octaves, 1 s
  before the percussive part), about 12 songs per second in parallel;
- fitting a space: seconds for thousands of songs (sampling keeps it nearly independent of the
  library size); Gaussian-mixture and hidden-Markov states take longer (about 12 s for 64 states
  on 20 000 segments); 3D layouts the longest (t-SNE about 3½ minutes for a million segments);
- the 3D view renders a 1-million-point cloud in about 3 ms per frame;
- the shadow voice: planning a whole song takes under a second on a library of 316 songs (about
  150 000 beats), the search tables up to about 220 MB; rendering a minute of the song with its
  shadow about a second;
- walks: planning a minute takes 0.1–0.3 s; the map of joins about 10 s for 316 songs (once per
  space and look back / ahead; under 10 MB), a journey then 0.2–2.6 s; stretching a 2-second piece
  about 50 ms; a song's labelled structure 0.2 s; a whole song walk (2–3 minutes) 0.1–1 s, plus
  the outro's journey when it ends at a song's end;
- song summaries: about 2 ms a song (a few seconds for a library of thousands, once); a map of
  thousands of songs then takes milliseconds; the distance matrix of 1 500 songs under half a second.

---

← [Walks](walks.md) · [Contents](index.md)
