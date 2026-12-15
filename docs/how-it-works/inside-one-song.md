[How it works](index.md) › 12. Inside one song

# 12. Inside one song

`analysis/similarity.py`, shown in the Song panel.

**Self-similarity.** The song's coordinates (in the current space) are centred on the song's
mean, normalised to unit length, and compared by **cosine similarity**: S(i, j) = zᵢ·zⱼ. Songs
longer than 2000 segments are first averaged in groups of consecutive segments. The matrix is
then resampled on a uniform time grid (beats are not evenly spaced), so its axes are true time.

**Novelty** (Foote's method). A checkerboard kernel, Gaussian-tapered, is slid along the
diagonal of the self-similarity matrix: high where the past is self-similar, the future is
self-similar, and the two differ, i.e. at a change of section. The kernel width is the
**section scale** (default 10 s, converted to segments with the song's median segment length).
The curve is normalised to [0, 1].

**Sections.** Section boundaries are novelty peaks with prominence ≥ 0.12 and at least one
section scale apart.

**Labelled structure** (`analysis/structure.py`; used by song walks). Sections are boundaries;
structure also says which parts are *the same section* coming back (A B A B C B). From the
song's beats in a space: a recurrence matrix (each beat's nearest beats elsewhere in the song, as
affinities, ignoring the 3 beats around it), sharpened along diagonals over 15 beats so repeated
passages stand out (`librosa.segment.path_enhance`), joined with the links between consecutive
beats (weighted so neither dominates); the first three eigenvectors of its normalised Laplacian,
median-filtered over 9 beats, normalised and clustered by k-means into **3 labels** (McFee & Ellis
2014). Runs under 8 beats join the part before them; parts are lettered by first appearance. On
40 songs of the library in *all*: 8 parts a song (median), parts of 10–102 beats (10th–90th
percentile, median 30), 96 % of a song in parts that come back; 0.2 s a song (0.7 s for 1 250
beats). E.g. *Drowned* ABABCBABABC, *The Fool On The Hill* ABABCBCBC, *Wave of Mutilation*
ABCBCBAB; a song alternating two short sections (*The Ballad of Ira Hayes*) fragments into dozens.
With 4–5 labels forms fragment more. Songs under 24 beats are one part.

**Per-frame values** (`features/frames.py`, used by the Timelines panel). The stored features are
per beat. For a closer look, the song is decoded again and analysed per frame (about 43 frames a
second) with the same feature code as the stored analysis (`features/extract.py: frame_groups`),
so every measure has the same units. The variation measures (`*_var`, a spread *within* a beat)
become a rolling standard deviation over a window of the song's median beat length. A space's
fitted model (scaler, weights, PCA) then places every frame in the space, so components are
available per frame too: averaged back over each beat, they match the stored per-beat coordinates
(correlation above 0.97 on test songs). States and novelty stay per beat. One to three seconds per
song; the last six songs are kept in memory, nothing is stored.

**Excerpts.** A walk plays pieces of songs, so the Meters need only those pieces: each is decoded
on its own (ffmpeg seeks to it) and analysed with 2 s of audio on each side, so the transforms'
windows (the VQT's longest filters reach about 0.8 s) do not see the cut. A few things are song-wide,
though: the tuning, the level of notes that decides which frames have notes (2 % of the song's 90th
percentile), the register and spread that frames without notes take (the song's medians) and the
tops the pitch meter is scaled to. The beat analysis computes them on the song's frames and stores
them with its features (`frame_song`, feature version 4), and an excerpt uses them, so its frames read
exactly as the whole song's would: identical spectra and loudness, the same notes, register and bass.
A 16-beat piece of a 9-minute song takes 0.2 s instead of 2.7 s. The Walks panel asks for the
current piece and the next three while the Meters show; the last 32 excerpts are kept.

**Timelines of several songs** (`analysis/timeline.py`). Each song's values are drawn against a
common axis: seconds, the percentage of the song, or the reference song's time. For the last, the
song is aligned with the reference by DTW in the current space (see [Compare two songs](across-songs.md#13-across-songs));
the alignment path, a list of matching (reference time, song time) pairs, maps song times to the
reference by linear interpolation, and back for clicks. Outside the aligned stretch there is no
value. *Rows* resamples every song on a grid of 1200 points along that axis. *Speed* is the
distance between consecutive coordinates divided by the time between them; *smoothing* is a moving
average over the given number of seconds.

**A walk's timeline** (`analysis/walk_timeline.py`). A walk is a row of pieces, each a stretch of
a song placed at a time in the walk. Any song track becomes a walk track by taking, for each piece,
the song's values whose times fall in its stretch (from its start, for its length in its own song)
and placing them at `piece time + (song time − piece start) × played length / length in its song`,
so a stretched piece is squeezed or spread to the time it plays. Novelty (a 10 s checkerboard over
the walk's self-similarity) and speed are computed on the walk's own coordinates, so a jump that
changes the sound shows as a peak. Tracks only a walk has: each piece's song and part; its junction
(the jump's score, §17); the **groove change** across each jump (the distance between the mean
groove of the 4 beats before it and of the 4 after it); the **palette** (distinct sound states among
the beats played so far); the tempo each piece plays at (60 × its beats / its played length) and its
gain. Per frame, each piece is an excerpt (above), analysed in the background (28 pieces of a
2½-minute song walk: about 5 s); until a piece's excerpt is ready, its curves show the per-beat
values and its images are blank (per-frame spectrograms have finer bands). Timelines keeps the
latest 240 excerpts of the walk it shows.

**Time as an axis** (`embedding/axes.py`): a segment's start time, or that time divided by the
song's duration.

**Meters** (`analysis/meters.py`). At each redraw (about 30 a second while playing) the per-frame
values of the last 60 ms before the playhead are averaged. Scalar measures are shown as their
percentile among the non-silent segments of the current space's selection (the per-beat values
stored with the space; per-frame values vary more, so extremes are reached more often). The
spectrum is the per-frame mel spectrum in dB, mapped linearly from −60 to +30 dB. Components are
standardised by the selection: (value − mean) / standard deviation over its non-silent segments,
shown over ±3. The state lamp shows the stored per-beat state of the segment under the playhead
(and its probability for Gaussian-mixture and hidden-Markov states). The circle-of-fifths arrow is
the weighted mean of the twelve unit vectors placed on the circle, weighted by the chroma; its
length is 0 for a flat chroma and 1 for a single pitch class. The octave modes read the per-frame
pitch energy, mapped linearly from 36 dB below the song's loudest semitones (its 99.5th
percentile) to them, or the notes through a square root, divided by the song's 99.5th percentile;
the register is the per-frame Register measure; the bass is the lowest semitone at least 0.3 of
the strongest (scaled) note, shown only while there are notes. Meter motion: values approach a
rising target with a time constant of 10 ms and a falling one with 300 ms (250 ms for harmony;
components take 50 ms away from zero and 150 ms back); peaks are held for a second (0.6 s for
harmony; components have none), then fall.

---

← [11. Sound states](sound-states.md) · [Contents](index.md) · [Across songs and state statistics (§13–14)](across-songs.md) →
