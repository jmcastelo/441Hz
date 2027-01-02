[How it works](index.md) › Storage, caching and cost

# Storage, caching and cost

Most of what 441Hz computes is expensive to compute and cheap to keep: analysing a song takes a
couple of seconds of processor time and fitting a space seconds to minutes (see [Cost](#cost)),
while reading either back is a matter of loading a file. The program therefore stores every result it can reuse, and the main difficulty of storage becomes knowing
**when a stored result is no longer valid**: when a file has changed, when the analysis has changed,
or when the songs a space was fitted on are no longer the selection's. Each store below answers that
question in its own way, always by comparing a small **signature** kept with the result against
the current state, never by trusting that nothing has changed. The second part of the page gives
the cost of each step, as measured.

## Storage and caching

Everything lives in one data folder: `~/.local/share/441hz` by default (under `$XDG_DATA_HOME` when
that is set), or the folder named by the `HZ441_DATA` environment variable. The music files
themselves are only ever read.

### The catalog

The **catalog** (`library.py`) is an SQLite database, `library.sqlite`. It holds the music folders; the songs, each with its
fingerprint and tags (title, artist, album, genre, year, track number, duration; read with mutagen); the files they lie in, each with
its size and modification time; the analysis status and errors; and the selections (each definition as JSON, and the members of
hand-made ones).

**The order of the songs.** Folders are scanned in name order, so that new songs are numbered alike on
every computer; the disk's own order differs from one to another. Songs already in the catalog keep
their numbers.

**A song is known by its sound.** Files are renamed, moved, copied and given better tags, and none of this changes the music. If a
song were known by its file, each of these would cost it its analysis, its chords and its separated parts, which take from seconds to
hours to make again. So a song is known by the **fingerprint** of its sound (`fingerprint.py`), and its file is only the place where it
lies.

A music file stores its sound as a row of small coded packets, some tens of milliseconds each, with the tags beside them. `ffmpeg` can
hand over the packets without decoding them, each with a hash (`-c copy -f framemd5`). With $`h_i`$ the hash of packet $`i`$ of
$`n`$ (MD5, 32 hexadecimal digits), the fingerprint is

```math
F = \mathrm{SHA256}\left(h_1 \, h_2 \cdots h_{n-1}\right)
```

the hash of all of them in a row, except the last. The last packet is left out because it is not always sound: in 9 of the 321 MP3s of
the development PC, `ffmpeg` takes the lyrics stored at the end of the file for a last packet, and the fingerprint would change with
them. A file cut by less than one packet at its very end therefore passes for the same, and there the work still fits.

Tried on copies of all 680 files of that library (352 FLAC, 321 MP3, 7 WAV):

| | |
|---|---|
| Different fingerprints | 680 of 680 |
| The same after a new title and a volume note | 680 of 680 |
| The same after all tags were removed | 680 of 680 |
| Time, eight files at once | 7 s |

It does change with the sound: after 10 ms cut from the start, 1 dB less, or the same music coded at another rate. So an MP3 and a
FLAC of the same recording are two songs. Fingerprints of the sound *as heard*, such as Chromaprint, which also match across codings,
were not taken: they are alike rather than equal, so there would be a threshold below which another take of a song, or a remaster,
inherits work that does not fit it. They also need the whole file decoded.

Another version of `ffmpeg` might cut the sound into other packets. So the version is stored with each fingerprint, and when it has
changed, the fingerprints of three songs of each file type are made again. If they are the same, all are taken over; if not, all are
made again. This is done only for files that have not been written to since, as only of these is it known that they still hold their
song.

**The collection and the library.** Every song in the music folders is in the catalog: that is the **collection**. The **library** is
what was chosen from it, and only its songs are analysed, listed and played. Listing a song takes reading its tags, a fraction of a
millisecond, while analysing it takes seconds and separating it more, so the one can be done with all the music there is and the other with what is
wanted. Each song has a tick that says whether it is in the library (`chosen`). A song whose tick is taken away is **set aside**: it
leaves the lists, the selections, the spaces and the walks, and keeps all its work for when the tick comes back.

Folders have ticks too, and they say one thing only: **what a new file gets**. The innermost folder with a tick of its own counts, and
where there is none, a new file is only listed. Ticking a folder also gives its tick to every song that is in it now and to the folders
inside it.

So the disk never changes what was chosen:

- A song keeps its tick wherever its file is moved, be the new folder ticked or not.
- A file that takes the place of a song of the library, such as a FLAC under the name of an MP3, joins the library, as that song was in
  it. (It has another sound, so it is a new song.)
- A song that is not in the library only because its folder is not ticked joins it when its file is moved to a folder that is, or a
  copy of it is put there. One that was set aside within a ticked folder does not.

A music folder that is added has no tick, so its songs are listed and nothing more. The first start asks whether all are wanted, and
ticks the folder if so.

**Choosing from the collection** (`collection.py`; shown in the [Library window](../user-guide/library.md)). One click can mean
thousands of songs and hours of work, so the window has to say what would come of a tick before anything happens. The ticks are
therefore kept as a list of steps, such as "this folder on" and "these songs off". The steps are followed on a copy of the catalog in memory, by
the same rules as the catalog's, and from that copy comes everything the window says. *Apply* has the catalog take the same steps. If
the catalog changes meanwhile, for instance because an analysis has ended, they are followed again on a new copy.

The analysis of the songs to add is expected to take

```math
T = \frac{1}{v}\,\max\left(\frac{1}{w}\sum_i t_i,\ \max_i t_i\right)
```

where $`t_i`$ is the length of song $`i`$, $`w`$ the number of processes, one less than the computer's threads, and $`v`$ how many times faster than
the music one process is. Each song is analysed by one process, so the whole cannot end before its longest song: that is the second
term. $`v`$ is 35 until the computer has been measured (it was 34 on an i3-10105 and 41 on an i5-14600K), and then what the last large analysis
gave. Large means at least $`2w`$ songs, so that every process was busy. On the disk each second of music takes 7 kB, 2.4 of them for the
features and 4.7 for the eight spaces, which makes 25 MB an hour.

After *Apply*, an analysis starts only if a song that was added has not been analysed yet, and the spaces are brought up to date only if one is
missing from them. A song that was set aside and comes back before the next fit needs neither.

**New** songs are those that came to a music folder in the last 30 days, after that folder was listed for the first time (`looked` in the table
`sources`). Without the second condition everything would be new in a folder just added.

The window was tried with 20 000 made-up songs. It opens in 0.19 s. Changing the view takes from 0.01 s (folders) to 0.16 s (decades),
a search up to 0.15 s, and a tick, also one for everything, 0.02 s.

**What new songs get** (`gui/new_songs.py`, `gui/song_work.py`; ticked in the [Library window](../user-guide/library.md#what-songs-get-when-they-join)).
The analysis of new songs is part of every update. Their chords and parts need a tick, as they take longer and more room. To know which
songs are new in this sense, comparing dates or asking what a song lacks would not do: a song whose parts were deleted on purpose
would get them back. So the catalog has a list of those that have joined the library and not been seen to yet (table `joined`), with
a line for the chords and one for the parts. The database itself adds the lines whenever a tick goes on, by whatever way, and takes
them out when it goes off. After an update,

- the analysed songs on the list get what is ticked, and leave it once they have it;
- if the work is cancelled, those that are left stay on the list, and their turn comes after the next update;
- a song leaves it too if its kind of work is not ticked, if the user declines the question, or if the work failed for it.
  Otherwise every update would try again.

At first a kind is ticked if at least half of the library's analysed songs have it, leaving out those on the list.

**Songs that are dropped on the window** (`dropped.py`, `playlist.py`; shown in the [Library
window](../user-guide/library.md#dropping-folders-files-and-playlists)). A playlist names files by their paths, which may be of another computer or of
another time. An entry is taken for a song of the collection by the first of these that holds:

1. The song has a file at that very path.
2. It has a file of the same name, and of all files with that name its path agrees with the entry's in the most steps, counted from
   the end: the file, then the folder of the album, then that of the artist.
3. It has the same artist and title.

For 2 and 3 the lengths must agree within 3 s, if the playlist gives one, and there must be only one such song. If two are equally
good, the entry counts as not found: a wrong song in the library would be harder to notice than a missing one. Capitals make no
difference, and neither do the kinds of dash. All 94 entries of eight playlists on the development PC were found.

**A look at the music folders** (`look.py`) is taken when the program opens, and with every update. It compares what is on the disk with
the catalog:

1. **Listing** every audio file, with its size and modification time. A file with the same two numbers as in the catalog counts as
   unchanged, and is not opened. This costs one `stat` per file: 0.01 s for the 680 songs.
2. **Files that are gone** are marked as such. A song that has lost all its files is *not found*, and keeps everything.
3. **New and changed files** of the library get their fingerprint. If the catalog knows it, the file is another place of that song, or
   the same place with new tags. If not, it is a new song.
4. **Those of the rest of the collection** are listed with their tags. A fingerprint takes reading a file to its end: for
   10 000 files of 30 MB, on a disk that reads 150 MB a second, about half an hour. So they get theirs when they are chosen, or in
   the next step.
5. **Songs that are not found** may lie in files that were only listed: a song was moved to a folder without a tick, or it was deleted
   and there is a copy. Those that have the size and the date of its file are asked for their fingerprint first, as a file that is
   moved keeps both. If the song is still missing, those as long as it (to 0.05 s) that have its title or its file name are asked,
   each only once. One that is called otherwise is recognised when it is chosen.
6. If a new or changed file was written to within the last two seconds, the look waits 0.2 s before it takes them in. A file that has changed
   since it was listed is still being copied, and is left for the next look.

A song with several files keeps the one it has while that is there, and wears its tags. If two songs turn out to have one sound, they
become one, with both files, unless both have work. Nothing in a look deletes work. A song that is not found leaves the catalog by
itself only if nothing was worked out about it, its tick is its folder's, and its music folder is there: if that is missing as a whole,
it is most likely a disk that is not plugged in.

With a made-up collection of 20 000 small files, the first look took 2.8 s, and each later one 0.4 s. With one of 12 000, and 240 of
them in the library:

| What happened | Time | Fingerprints made |
|---|---|---|
| an artist of the library, 40 songs, was renamed | 0.46 s | 40 |
| another was deleted | 0.30 s | none |
| an artist that was only listed was renamed | 0.31 s | none |

Asking by length alone would have been simpler. But in a trial with 20 000 files that were nearly all as long as each other, renaming
one artist then took 83 s, as all of them were read. And with an unplugged disk, almost any file is as long as some song that is
missing.

Before December 2026 the catalog knew songs by their files. Such a catalog is converted when the program first opens it, in some
milliseconds, and a copy is kept beside it as `library-before-sounds.sqlite`. The first look then makes the fingerprints (9 s for the
680 songs). The songs keep their numbers, and with them their work.

**Guessed tags.** Many files lack some tags, or carry placeholders instead ("Track 05", "Pista 05",
"Unknown artist"). Title, artist, album, year and track number missing from a file in this way are
guessed from the folders below the music folder and the file name (`path_tags` in `music_files.py`), which understands
the usual layouts:

- folders `Artist/Artist - Year - Album/[CD n/]NN - Title`, `Artist/Album`, `Year - Album`,
  `Album (Year)`;
- file names `Artist - Title` and `Artist - Album - NN`.

The guesses are stored with the tags and listed in the track's `guessed` column, so the program can
show which tags are guesses; the files are never written to.

### Features

The **features** (`features/store.py`) are kept as one compressed NumPy file (`.npz`) per song: the
beats' times and durations, the song's duration, tempo and segmentation, the per-beat groups of
features (`g_<group>`), the song-wide values its per-frame analysis depends on (`frame_song`,
see *Excerpts* in [Inside one song](inside-one-song.md)), which walks need to analyse their pieces,
and the song's ten [scaling exponents](analysis.md#scaling-exponents) (`scaling`, in the metadata).
Files are spread over sub-folders of a thousand songs each (`0000/`, `0001/`, …, by track id), so that
no folder holds tens of thousands of files, and each is written to a temporary file first and then
renamed, so a crash never leaves a half-written one.

**When the analysis has changed.** The files sit under a folder named after a hash of all the
extraction parameters (`config.py`): the first 10 hexadecimal digits of the SHA-1 of the parameters
written as JSON, which include a version number bumped whenever the extracted feature set changes
(now 10, since the beats start at their hits; 9 made them follow a tempo that may change). The parameters are also saved beside the files, as
`config.json`. Changing any parameter therefore starts a separate cache instead of mixing
incompatible features, and the old cache stays usable if the parameters are set back. Old caches are
kept until deleted with *Music → Remove old analyses…* (`old_analyses.py`), which removes the
`features/` and `embeddings/` folders of the chosen parameters and then their rows in the catalog, so
that an interrupted deletion is still listed. It never offers the cache in use, and only considers
folders named like such a hash.

**When the libraries have changed.** The key covers our parameters, not the libraries that compute
the features: another version of librosa can place the beats elsewhere or measure the sound a little
differently, and songs analysed before and after an upgrade would then share a cache. So the catalog
records, with each song's analysis, the versions that made it (`versions.py`: librosa, numba, NumPy,
SciPy, soundfile, soxr, and ffmpeg, the decoder). When songs were analysed with a librosa other than
the one installed, the window says how many and offers to analyse them again
([Keeping the library up to date](../user-guide/spaces.md#keeping-the-library-up-to-date)); nothing is
discarded by itself. Only librosa's version is compared, since it holds the algorithms (beat tracking,
onsets, tuning, the transforms and their defaults); the others do its arithmetic or decode the audio,
and their versions are kept to trace a difference. For songs analysed before versions were recorded,
a library's version is taken as the installed one if it was installed before the analysis, and is
otherwise unknown; unknown versions count as different once the version of any song is known.

### Spaces

**Spaces** are stored under `embeddings/<config>/s<selection id>/`, per feature configuration and per
selection. Each space has three files:

- `.npz`: for every segment, the coordinates, times, durations, silence flags, states (with their
  centres, confidences and transitions, and for mixtures their weights and covariances, 136 numbers a state in 16 dimensions), the scalar measures, the Tonnetz, the pitch-class shares
  (twelve 2-byte numbers, about 7 MB for 300 000 beats; walks [hold their key](walks.md#holding-the-key)
  from them), the percussive block, the letter of its song's part (one byte) and the 3D layouts; for every song, its three
  [form measures](inside-one-song.md#form-measures), and whether it was [placed](spaces.md#songs-that-come-later) after the fit; plus the space's description of its components;
- `.model`: the fitted model, which places new material in the space (the per-frame views use it, but not that of a
  context space, which places only whole songs): a NumPy archive with the means and deviations of the standardisation, the
  block weights, and the centre and axes of the PCA. They are plain arrays, so the file opens with any
  version of scikit-learn, and opening it cannot run code, as opening a pickle can. Models pickled by
  earlier versions (`.model.pkl`) are converted when the program starts;
- `.json`: a description with the settings and a **signature** of the songs it was fitted on.

**When the songs have changed.** The signature is the first 16 hexadecimal digits of the SHA-1 of the
sorted ids of the songs fitted on. When the selection's analysed songs change, the signature computed
from them no longer matches, and *Update library* [places the new songs in the space](spaces.md#songs-that-come-later), or
refits it with its own settings if *Refit after every update* is on. The
description also records when the newest of those analyses was made: a song analysed again since (with
another librosa) makes the space out of date too, although the songs are the same. A
space whose model is missing or cannot be read is also refitted. For a space that takes songs as it is, it matters which ones it
lacks: the program compares its songs with those of the selection, and the date of the newest analysis that it holds with the date of each
song's own. A song set aside that has been analysed again is placed anew too, or the space would hold its old places when it comes
back. Two other
cases make a space out of date: a standard space fitted as the standard whose definition has changed
since (it follows the definition as it is now), and a [context space](sound-states.md#context-spaces)
whose source's states have changed since (the description keeps a signature of the source's states).
A space saved before song forms gets them at start-up, in the background, or from *Update library*
(the description records the way its forms were made: `"forms": 3`), without being refitted.
Values added to spaces since (scalar measures, the Tonnetz, the percussive block, the pitch-class
shares) are read from the analysis when a space without them is first opened, and saved with it.

**Songs set aside, or forgotten,** are left out of a space as soon as it is loaded (`Embedding.only`), before it is fitted without them:
their beats and their values go, and the places, states and layouts of the others stay. That takes some hundredths of a second for the
680 songs. The space on the disk still has them, so they are back at once if their tick comes back before the next fit. The space is
out of date meanwhile, as its songs are others.

### Song summaries

The **song summaries** of the [Map](songs-as-points.md) are kept in one file for the whole catalog,
`features/<config>/profiles.npz`, one row per song. Each row is **stamped** with its feature file's
modification time: a missing song, or one whose feature file has a different time (it was analysed
again), is summarised again when the Map next needs it, which is cheap enough (about 7 ms of one core a song)
that no separate step is needed. The file also keeps a signature of the summary rules: a version
number (now 5, since the ten scaling exponents joined as columns, 239 in all), the silence threshold
and the list of columns. A change of any of them recomputes
every summary.

The [song statistics](song-statistics.md) are not stored: they are computed from a space's stored
beats and the song summaries whenever the Statistics panel or the Map first needs them in a session, and kept in memory for
the last four spaces.

### Separated parts

The songs that have been [separated into parts](parts.md) have a folder each in `parts/v1/` (`parts/store.py`), spread like the features in sub-folders of a thousand:

- `drums.ogg`, `bass.ogg`, `rest.ogg` and `voice.ogg`: the sound, in Vorbis at about 340 kbit/s for the four together, 42 kB for each second of music. Compressed so, they give the
  same levels, tune and bass note as uncompressed;
- `levels.npy`: the mean square of the four parts and of the mix in every 0.1 s, 5 rows of 4-byte numbers, about 50 kB for a 4-minute song;
- `notes-<config>.npz`: the note estimates and the energy per semitone of the bass, the rest and the voice over each beat, in half precision, about 1.3 kB for each second of music; and [the hits of the drums](parts.md#the-hits-of-the-drums), 0.1 kB more. For the other parts also [where they start their notes](parts.md#the-starts-of-the-notes) and [their notes at quarters of a beat](parts.md#the-notes-at-quarters-of-a-beat), with the line of each: some 0.1 kB a second for each part. The lead and the backing voices have all of these too, in a song that has both: 0.8 kB a second for the two;
- `played-1.npz`, only if a network has read [the notes of the parts](notes.md): for each part a table of whole numbers with a column for each note, in the order of their starts. It holds the time since the start of the note before and how long it lasts, both in hundredths of a second, its pitch, and how sure the network is, in hundredths. Compressed, that is some 130 bytes for each second of music, 30 kB for the median song;
- `info.json`: the engine that separated it, the SHA-256 of the network's file and the song's length.

A song separated into its [instruments](instruments.md) has besides:

- a sound for each, such as `saxophone.ogg`, and `left.ogg` for what is left of the rest: 25 kB for each second of music on average;
- `instruments.npy`: their mean squares, as in `levels.npy`;
- in the same file of notes, those of each instrument, so that it takes 2.4 kB a second, and who [leads](instruments.md#who-leads) at each beat, in one byte. It takes 33 ms a song to work out, too long to ask again for a whole library at every start, so it is kept until the notes change;
- `voices.npy`: the mean squares of the lead and of the [backing voices](instruments.md#lead-and-backing-voices), if the song has any, and `backing voices.ogg`, 5 kB for each second of music. If it has none the table is empty, and says that they were looked for;
- in `info.json`, the instruments, which of the network's outputs make each of them, and the SHA-256 of the second network.

They are kept apart from the features, with a version of their own (the `v1`), because the two change for different reasons: a new analysis must not throw away hours of separating, and need
not, since the levels are on a grid of time and not of beats. Only the program's own notes follow the beats: their file is named after the analysis it belongs to, and when a song is analysed again they are read again from the stored sound. Those that a network has read go by the clock, and outlive an analysis. They go when the song is separated again, as they belong to the sound that was heard. A folder is written under another name and renamed when it is complete, so a song is separated whole or not at all. Parts
go when their song is forgotten, or when they are ticked in *Delete work…* in the Library window. The networks' files are in `models/`.

### Chords heard

What the [networks](chords.md#the-networks) hear is in `chords/v1/` (`chords/store.py`), a file for each song and network, `123-btc.npz` and `123-tsumugi.npz`, in sub-folders of a thousand. It is the logarithm of the chance of each of the 121 chords against time, 10.8 times a second for BTC and 12.5 for Tsumugi (every two of its answers
averaged). Tsumugi has a second file, `123-lowest.npz`, with the chance of each of the 12 notes, and of none, to [lie under the chord](chords.md#the-note-under-the-chord). They are kept small in three steps:

- in units of ⅛, and nothing under −15, so that a number takes one byte;
- each instant as its difference from the one before, which is mostly 0;
- compressed.

That makes about 1.3 kB for each second of music, a thirtieth of the separated sound: 86 MB for BTC, 120 MB for the chords of Tsumugi and some 17 MB for its lowest notes in the development library (680 songs, 52 hours). Read back, the chord is the same in 99.8 % of the beats. The chords themselves are not stored: they are [worked out](chords.md#from-chances-to-chords) when a song is
shown, so a better way of joining the networks needs no new listening. Like the parts, they have a version of their own and outlive an analysis, and they go when the song is forgotten, or by *Delete work…*.

### Walks and the shadow

**Walks** store nothing unless asked: recipes, WAVs and playlists are files you save. What is
expensive to build is kept **in memory** until the program quits:

- the shadow's search tables (one per window length, the three most recently used; see [the window
  search](shadow-voice.md#window-search)), per space, pool and groove share;
- the walks' [blocks](walks.md#blocks) (the nine blocks of measures of every beat, reduced: about
  33 MB for 88 513 beats, 115 MB for 300 000), per selection, and their search tables, per pool and
  weighting (the last two weightings; three window lengths each, about 115 MB each for *Present* on
  300 000 beats), so that a Drift walk on 300 000 beats takes about 0.7 GB, and up to 1.6 GB with
  three window lengths;
- the [map of joins](walks.md#the-map-of-joins), per space, pool, weights and look back / ahead;
- what [walks that mix parts](mixed-walks.md) choose from (the chances of the chords, the notes and the levels of every part and instrument, where a cut would break a note, the groove, who leads): about 250 MB for the 396 000 beats of 680 songs, read when the first such walk is asked for. How alike two passages sound is read from the walks' blocks, above;
- the voice at the edges of the beats, for [*Singers finish*](walks.md#singers-finish): 4 MB, read when a walk first asks for it;
- the analysis of such a walk's own sound, while Timelines shows it: the 120 stretches of 32 beats nearest the playhead, about 1 MB each.

## Cost

Times depend on the processor, so they are given as **processor time on one core** of a reference
processor: an Intel Core i3-10105 (a desktop processor of 2020: 4 cores, 8 threads, 3.7–4.4 GHz),
measured on a library of 161 songs (705 minutes of music, 88 513 beats). To estimate them on
another machine:

- **One core's work** (the song forms, the song summaries, the shadow, the walks) takes about as
  stated: these run on one core whatever the machine has. A recent desktop core is up to about
  twice as fast, an older or a laptop's power-saving core slower.
- **The analysis** runs in parallel processes, one per processor thread but one, so its time
  divides by about the number of **physical** cores: on the reference processor, 7 workers on its
  4 cores ran 3.1 times as fast as one, since the second thread of each core adds little. The
  wall-clock time is then, roughly,

  $`\displaystyle t \approx \frac{c \cdot M}{P},`$

  for $`M`$ minutes of music, $`c`$ the seconds of one core per minute of music, and $`P`$ the
  physical cores (less a little, for the core the program keeps free and for the shared memory).
- **The 3D layouts and placing the segments** use all threads at once, but not all of their work
  divides: each is given both with the reference's 8 threads and on one, and the Fit dialog's
  estimate scales them to the machine's threads by Amdahl's law (Amdahl 1967). With $`t_1`$ the time
  on one thread and $`t_8`$ with eight, the parallel part is
  $`p = (t_1 - t_8) / (1 - 1/8)`$, the serial part $`t_1 - p`$, and on $`n`$ threads

  $`\displaystyle t_n = (t_1 - p) + \frac{p}{n} .`$

  The second thread of a core is counted as a thread, as on the reference, whose 8 threads are
  4 cores.

### Analysis and spaces

- **Analysis**: about **0.7 s of one core per minute of music** (0.68–0.72 s measured), so about 3 s
  for a 4-minute song. Of each minute, the percussive part takes 0.27 s, pitch across octaves
  0.27 s (with the tuning estimate), the STFT, mel bands, cepstrum and scalars 0.06 s, the
  modulation spectrum 0.05 s, and onsets and beats 0.02 s; decoding by ffmpeg adds about 0.06 s,
  in its own process. On the reference processor the 705 minutes took 166 s with 7 workers (508 s of
  one core): a library of 10 000 songs, some 650 hours of music, is thus about 8 hours of one core,
  about 2½ hours on 4 cores and an hour on 8, once; afterwards only new songs are
  analysed. The feature files grew by 11 % with the modulation spectrum (84 to 93 MB for 161
  songs). The ten scaling exponents add about 15 ms of one core a song (and a few numbers to each
  file); at feature version 8 the 161 songs took 180 s with 7 workers, and refitting every space 93 s. The per-frame analysis of Meters and Timelines takes about 0.8 s of one core per minute
  of music.
- **Fitting a space**: about 5 s of one core with k-means states (on the 88 513 beats). The
  standardisation and the PCA are fitted out of core, on a sample of non-silent segments from each
  song streamed through them, and the sampling keeps the time nearly independent of the library's
  size. Gaussian-mixture and hidden-Markov states take longer, about 60 s of one core on the same
  beats for 64 states: with full covariances, each step of their fit costs $`O(K d^2)`$ per segment
  for $`K`$ states in $`d`$ dimensions, against $`O(K d)`$ for k-means.
- **Bringing the spaces up to date** with 30 new songs, in the development library (680 songs, 396 000 beats, the eight standard spaces, an
  i5-14600K): 71 s to fit all of them again, and 4 s to [place the songs](spaces.md#songs-that-come-later). The first
  grows with the library, the second hardly. To carry the states over takes 0.2 s for k-means and 5 to 6 s for a mixture, less than to find them
  anew.
- **3D layouts** take the longest. Each is fitted on a sample of 50 000 beats, then every other
  beat is placed from its neighbours:

  | Layout | 8 threads | one thread |
  |---|---|---|
  | UMAP | 7 s | 36 s |
  | densMAP | 15 s | 73 s |
  | PaCMAP | 17 s | 21 s |
  | t-SNE | 158 s | 640 s |
  | Placing a million beats (once for all) | 11 s | 40 s |

  PaCMAP gains little from more threads (its serial part is about 16 s of the 21), densMAP and
  t-SNE gain most. A million beats on the reference's 8 threads thus take about half a minute each
  for UMAP, densMAP or PaCMAP and 3 minutes for t-SNE; on one thread, 1–2 minutes each and
  11 minutes. (t-SNE at any dof other than 1 takes about 1.8 times as long; the first run of UMAP
  or PaCMAP also compiles code, about a minute.)
- **Context spaces**: about 1 s of one core for a million beats, since the state shares over each
  window are computed from cumulative sums (see [Context spaces](sound-states.md#context-spaces)).
- **Song forms**: every song's [labelled parts](inside-one-song.md#labelled-structure) and form
  measures, when a space is fitted. The parts are the same in every space, so they are found once a session: about
  0.05 s of one core a song, six songs at once (7 s for the 542 songs of the development PC's library; under half a minute
  for 2 000). The measures take 0.005 s a song in each space.
- **Drawing**: the 3D view renders a 1-million-point cloud in about 3 ms per frame (measured on the
  development machine; this is the graphics card's work, not the processor's).

### The shadow voice

Planning a whole song takes a median 0.3–0.9 s of one core, depending on the preset (Patchwork and
Sections the fastest, Drift and DJ the slowest), and up to about 2 s for a long song. Memory is dominated by the
search tables. A table holds one descriptor per window, $`Q \cdot d`$ float32 numbers
($`Q = 4`$ sub-windows of $`d`$ columns), so for $`N`$ windows it takes

```math
N \cdot Q \cdot d \cdot 4 \ \text{bytes} \approx 150\,000 \times 4 \times 16 \times 4 \ \text{bytes} \approx 38 \ \text{MB}
```

for a 16-component space on a library of 150 000 beats: the "about 40 MB each" measured. With the
percussive block appended ($`d = 16 + 23 = 39`$), the same formula gives about 94 MB a table. The
search tables took up to about 220 MB at the peak, as measured before the block was added (a peak
of about 410 MB for the whole process, of which 190 MB were Python, the libraries and the space).
Rendering a minute of the song with its shadow takes about 0.15 s of one core, plus decoding the
pieces with ffmpeg (about half a second in all).

### Walks

- **The blocks**: about 2 s of one core for 161 songs (reading 1.1 s, reducing 0.8 s, the scales
  0.2 s), 6–7 s for 300 000 beats, once per selection and session; a weighting's search table
  0.1–0.3 s.
- **Planning**: planning two pieces ahead (the default), 90 s of walk takes 7–12 s of one core, a
  30 s chunk 2.5–4 s and a new walk's first 10 s about 1.3 s, so an endless walk planned 30 s at a
  time keeps ahead of what plays; greedily, about a fifth of that.
- **The map of joins**: about 7.5 s of one core for 161 songs, more for a larger library, once per
  space and look back / ahead. It is
  small, under 10 MB: on a library of 316 songs, about 700 000 edges, each two region numbers and a
  score (three 4-byte numbers, about 8.4 MB in all).
- **Journeys**: once the map exists, a journey takes 0.3–2 s of one core to plan.
- **The key track** (a walk holding its key): about 1.5 s of one core for 300 000 beats, once per
  space and session (0.6 s to read the pitch classes when a space is first opened without them,
  0.9 s for the key track, 0.15 s for the holds; on the development PC).
- **Stretching**: a 2-second piece takes about 6 ms of one core, well within what the live voice
  needs.
- **Song walks**: a song's form is read from the space; a whole song walk (2–3
  minutes) about 0.2 s, or up to about 4 s with the outro's journey when it ends at a song's end.
- **Walks that mix parts** (680 songs with their instruments, on the development PC): 1.1 s to read what they choose from, once, after the [chords](#hearing-chords) if nothing has asked for these yet. A minute is planned in 1 to 2 s
  (patchwork) or 0.7–0.9 s (handover) and rendered in 0.8 s. A piece changed for another takes 0.1 s. Where a song's [finer notes](notes.md) have been read, they are read with the rest, which adds half a second once. Timelines renders and analyses the walk itself in about 4 s a
  minute.
- **[Shaping them](shaping-walks.md)** (277 songs, the same PC): three minutes are planned in 2.8 s with many wishes instead of 2.0, and in 1.3 s if sections come back. With chords to follow, 170 s take 3.3 s instead of 1.4, as pieces of several lengths are tried. Planning again takes a tenth of a second for one lane and up to a second for all.
  How many songs can do what the strip asks for is counted in 0.1 s, and how well each song can be followed in 7 s for 334 songs, ten at a time, so a walk plays on meanwhile.

### Recurrence

A song's [recurrence plot](inside-one-song.md#recurrence-plots) with its measures, repeat period and
longest return takes about 0.13 s of one core for 1 500 audible beats and 1.35 s for 5 000 (the
distances and the plot grow as the square of the beats: about 100 MB at 5 000, in float32); the
windowed measures of the Timelines tracks take 0.11 s and 0.31 s more. The Song panel measures the
focused song in 0.07–0.08 s on the reference library. Nothing is stored; a walk's reading is
measured again in the background whenever the walk has grown by a chunk.

### Song summaries

About 7 ms of one core a song (just over a minute for 10 000 songs, once). A map of thousands of songs
then takes milliseconds, and the distance matrix of 1 500 songs, about 1.1 million pairs
($`1500 \times 1499 / 2`$), under a tenth of a second.

### Song statistics

The [song statistics](song-statistics.md) take about 20 ms of one core a song, most of it the three
recurrence statistics: 4.6 s for the 161 songs of the reference library (5.3 s as the Statistics
panel's background job). Without them, on the development PC, 535 songs (302 212 beats) took 2.1 s:
1.9 s for the two key tracks (each the evidence and a Viterbi pass over 12 places) and 0.2 s for the
rest; 0.7 s more to read the pitch classes for a space stored before it kept them. Above 40 songs the
statistics are computed in a background job. Pooling the 5 359 sections takes 0.01 s. A song separated into its instruments
takes 31 ms more on the development PC: 23 to find who leads, for *Tune pitch*, and 8 for how much of the tune and of the bass comes back.

### Song layouts

The Map's neighbour layouts ([Songs as points](songs-as-points.md#neighbour-layouts)) were timed
on one core of the development PC, an Intel Core i5-14600K, not the reference processor: one of its
cores is among the "recent desktop cores up to about twice as fast" above, so on the reference
expect up to about twice these times. For the 517 songs of its library, 2D / 3D:

| Layout | 517 songs | 4 983 sections |
|---|---|---|
| PCA | 0.01 s | under 0.01 s |
| PaCMAP | 0.08 / 0.10 s | 0.73 / 0.91 s |
| UMAP | 0.34 / 0.36 s | 3.1 / 3.2 s |
| densMAP | 0.53 / 0.55 s | 4.8 / 5.0 s |
| t-SNE | 0.70 / 1.15 s | 11.3 / 22.4 s |

The time grows a little faster than the number of points ($`O(n \log n)`$ per iteration for
t-SNE's Barnes–Hut, about linear for the others). t-SNE runs on one thread below 2 000 points:
with all 20 threads the 517 songs took 3 s, the threads costing more than they save. Up to 300
points a layout is placed at once; above, in a background job (meanwhile the map keeps its last picture of the same points, or is
empty for new ones),
and so is the session's first UMAP or densMAP, for which umap-learn loads its compiled code and compiles the rest (about 1 s for UMAP, 2 s for densMAP; longer the very first time, as it then compiles all of it). The
last 8 layouts are kept in memory. The measures of the status line take milliseconds for a few
hundred points (the PCA map's are computed at once up to 2 000).

### Separating into parts

By far the heaviest step, and the only optional one. Measured on the development PC (a Radeon RX 9070 XT with 16 GB; an i5-14600K, 20 threads), from the song's file to the stored parts:

| | Speed | 41.3 hours of music (542 songs) | Memory |
|---|---|---|---|
| Graphics card, two songs at once | 110 × real time | about 22 minutes | 1.2 GB of the card for the network |
| Processor, on 12 of its threads | 10 × real time | about 4 hours | 3.5 GB for each song at once |
| Graphics card, with the [instruments](instruments.md) too, two songs at once | 30 × real time | about 1 hour 25 minutes | 2.8 GB of the card for each song at once |

On the processor, one thread separates a little less than a second of music a second, so on another computer the time is about the length of the music divided by the threads put to work, 60 % of what it
has. The dialog guesses so the first time, and then goes by the speed it measured. On the card, encoding the four parts takes as long as separating them, so each piece is encoded while the next one is separated.

On the disk, 42 kB a second make 150 MB an hour, about 10 MB a song and 6 GB for the 542 songs, against 0.6 MB a song for its features. The instruments add 25 kB a second, 90 MB an hour. The 680 songs of the library as it is now, 52 hours, took 1 hour 45 minutes with their instruments and fill 12 GB: 6.9 the four parts, 4.7 the instruments and 0.5 the notes. Reading the levels of a song takes well under a millisecond.

**The backing voices** come with the instruments at no cost in time, and take 18 MB for an hour of the songs that have them. In songs separated before there were any, only they are made, in 0.4 of the time of a whole separation: 66 × real time, which makes some 25 minutes for 355 songs (27 hours of music).

**The notes of the parts** are read afterwards, in the background and at a lower priority than other programs: when a separation ends, when an analysis has changed the beats, and at the start for what is left. On the development PC a song of
four minutes takes about 2 s of one core. With 19 processes, 41 songs (3 hours 47 minutes) took 42 s, 320 × real time, which makes some 8 minutes for the 542 songs, once, and 190 MB. With the instruments there are more parts to read: the 680 songs took 12 minutes, 250 × real time. Reading a song's chords, tune and bass note from them, and drawing them, takes 0.04 s, and finding who leads some 25 ms more. Who leads is kept with the notes: for songs whose notes were read before it was, it is worked out once in the background, some 45 s of work for the library.

The hits of the drums are read at the same time, a third of a second a song, and so are the starts and the notes at quarters of a beat of the other parts, 0.05 % of the song's length for each part. If something is missing, as in songs whose notes were read before 441Hz knew of it, only that is read, by itself when the program starts: the notes at quarters of a beat took 15 minutes for the 680 songs, as every part has to be decoded and gone through once more, and the starts and hits alone take 5. The notes of the lead and the backing voices take 0.7 % of a song's length on one core, and some 0.2 MB. The 147 songs of the library that have both, 10 hours of music, took a minute with 14 processes.

**The pictures of the parts** store nothing. Of a song, [the portrait of who leads](portraits.md#the-portrait-of-who-leads) takes 20 ms, [the band wheel](portraits.md#the-band-wheel) 8, [the river](parts.md#the-river-of-the-band) 10, [question and answer](parts.md#question-and-answer) 3, [the painted score](parts.md#the-painted-score) 30, and [what comes back](inside-one-song.md#what-comes-back-of-each-part) 12 ms for half of the songs and 0.6 s for the longest, of 32 minutes. All twelve pictures that can stand [side by side](portraits.md#songs-side-by-side) take less than 0.19 s together for half of the songs, and less than 0.32 s for nine in ten.

### Reading the finer notes

Optional, and only on a graphics card. The network goes through [the notes of the parts](notes.md) in processes of its own, as the separation does. Its cost follows the length of the parts and not of the song, five of them in the median song, since each is listened to by itself; stretches in which a part is silent, nearly a quarter in all, are skipped. On the development PC (Radeon RX 9070 XT):

| | Speed | The library, 14.1 hours of music (181 songs, 74 hours of parts) | Memory of the card |
|---|---|---|---|
| Two songs at once | 78 × real time for the parts, 16 × for the songs | about 52 minutes | 7 GB |

On that processor one part takes longer than it lasts, so a song of four minutes would keep it busy for nearly half an hour. The [lead and the backing voices](instruments.md#lead-and-backing-voices), in a song that has them, add a third to its time, and if all else has been read, only they are (55 × real time). On the disk it is 6.4 MB for these 181 songs. Reading the notes back and choosing [those that count](notes.md#which-notes-count) takes 1.6 ms in the median song and 10 ms in the longest.

### Mixing the parts

A [mix](mixing.md) stores nothing but its sliders, with the program's other settings. Making it takes 3 ms for each second of music, on the development PC. Opening a song takes 3 ms, 2 of them to find out who leads, and the first sound after a click is there in 29 ms (median). In memory it keeps three stretches of 4 s of the song and of each of its players, about 30 MB for half of the songs and 47 MB at most.
A song of three minutes is written to a WAV file in half a second.

### Hearing chords

Optional too, and much lighter. BTC goes through as many songs at once as there are threads but one, and Tsumugi runs in processes of their own, as the separation does. On the same computer, decoding and storing included:

| | Speed | The library, 52 hours of music (680 songs) | Memory |
|---|---|---|---|
| BTC, on 19 processes | 2000 × real time | 1½ minutes | |
| Tsumugi, on the graphics card, two songs at once | 240 × real time | 13 minutes | 1.7 GB of the card |
| Tsumugi, on the processor, three songs at once with 4 threads each | 11 × real time | about 5 hours (worked out from 24 songs) | 1.9 GB for each song at once |

Making chords of what is stored takes about 10 ms a song when it is shown, and 4 s for the whole library, once, when a walk or a search by chords first asks for them.

---

← [Portraits](portraits.md) · [Contents](index.md)
