# How it works

What Pitch Explorer computes, step by step, with the parameters it uses. The
[user guide](user-guide.md) explains how to use the results; this page explains where they come
from. File names point to the code (under `src/pitchexplorer/`).

```
audio file ─► decode ─► frames ─► beats ─► segments ─► measures ─┬─► space (PCA) ─► coordinates
 (ffmpeg)     22 050 Hz  ~23 ms    librosa   one per beat          │    per space        of every segment
              mono                                                  │                       │
                                                                    └─ silence              ├─► sound states
                                                                                            ├─► UMAP view
                                                                                            └─► similarity, novelty,
                                                                                                passages, alignment
```

1. [Decoding](#1-decoding)
2. [Frames](#2-frames)
3. [Segments](#3-segments)
4. [Features](#4-features)
5. [Measures](#5-measures)
6. [Silence](#6-silence)
7. [Spaces](#7-spaces)
8. [Reading the components](#8-reading-the-components)
9. [Display axes](#9-display-axes)
10. [UMAP](#10-umap)
11. [Sound states](#11-sound-states)
12. [Inside one song](#12-inside-one-song)
13. [Across songs](#13-across-songs)
14. [State statistics](#14-state-statistics)
15. [Storage and caching](#15-storage-and-caching)
16. [Cost](#16-cost)

## 1. Decoding

`audio.py`. Every file is decoded by ffmpeg to **mono, 22 050 Hz, 32-bit float** (first audio
stream only, so embedded cover art is ignored). Without ffmpeg, libsndfile is used and the signal
resampled by librosa. 22 050 Hz keeps everything up to 11 kHz, which holds the information about
pitch, harmony and timbre, at half the cost of CD rate.

## 2. Frames

`features/extract.py`. The signal is analysed in overlapping windows with a short-time Fourier
transform: **2048 samples (93 ms) per window, a new window every 512 samples (23 ms)**, so about
43 frames per second. From the magnitude spectrum of each frame:

| Feature | Computation | Size |
|---|---|---|
| log-mel spectrum | power spectrum on **64 mel bands from 30 Hz to 11 kHz**, in dB relative to an absolute reference (not to each song's maximum, so levels compare across songs), floored at −100 dB | 64 |
| chroma | energy per pitch class (C, C♯, … B), folded over all octaves | 12 |
| MFCC | 20 mel-frequency cepstral coefficients of the log-mel spectrum | 20 |
| RMS | root-mean-square amplitude | 1 |
| spectral centroid | the spectrum's centre of mass, in Hz | 1 |
| spectral flatness | geometric / arithmetic mean of the spectrum: near 1 for noise, near 0 for tones | 1 |
| onset strength | rise of energy across mel bands from one frame to the next (how much "starts" here) | 1 |

## 3. Segments

Frames are too short and too many to compare songs with, and their timing depends on tempo.
Frames are therefore grouped into **segments, one per beat**:

- the beats are tracked by librosa (`beat_track`) on the onset strength;
- beats shorter than **0.2 s** are merged with the next one (tempo doubling on fast songs);
- if fewer than one beat every 3 s is found (ambient music, speech, noise), the song is cut
  instead into **fixed 0.5 s segments**.

Beat segments make the analysis tempo-invariant: the same riff played faster gives the same
sequence of segments, only shorter. A 4-minute song at 120 beats per minute gives about 480
segments.

## 4. Features

For each segment, each frame feature is **averaged** over the segment's frames. For the four
single-number features, the **standard deviation within the segment** is stored too, measured on
the same scale as the measure uses (dB for RMS, log₂ Hz for the centroid, log₁₀ for flatness).
It separates a held chord (steady) from an arpeggio or a drum fill (fluctuating) that average to
the same values.

## 5. Measures

`embedding/measures.py`. The stored features are turned into **measures**, the units a space is
built from:

| Measure | From | Transform | Size |
|---|---|---|---|
| Spectral shape | log-mel | each segment's mean level subtracted, so it describes the shape of the spectrum, not its loudness | 64 |
| Harmony (chroma) | chroma | — | 12 |
| Timbre (MFCC) | MFCC | first coefficient dropped (it is essentially loudness) | 19 |
| Loudness | RMS | 20 log₁₀(rms), in dB | 1 |
| Brightness | centroid | log₂(Hz): one unit per octave | 1 |
| Noisiness | flatness | log₁₀ | 1 |
| Rhythmic activity | onset strength | — | 1 |
| Loudness / Brightness / Noisiness / Rhythmic variation | within-segment standard deviations (section 4) | — | 1 each |

Spectral shape, harmony and timbre are **vector measures**; the eight others are **scalar
measures**, which can also be used directly as display axes.

## 6. Silence

A segment whose loudness is below **−50 dB** (music typically sits around −20 dB) is **silent**.
Silent segments are kept in the trajectories (so time stays continuous) but left out of fitting,
of the sound states (their state is "silence"), of the correlations, and of every similarity
search: all silences sound alike, so they would only match each other and pull components
towards "is it silent?". The threshold is a per-space setting.

## 7. Spaces

`embedding/model.py`. A **space** is a principal component analysis (PCA) over a chosen set of
measures:

1. The columns of all chosen measures are concatenated (e.g. 64 + 12 + 19 + 8 = 103 for *all*).
2. Each column is **standardised** (mean 0, standard deviation 1 over the library).
3. Columns are **weighted so that every block gets the same total variance**. Each vector measure
   is a block; the eight scalar measures together form one "dynamics" block. A block of n columns
   gets weight 1/√n per column. Without this, the 64-column spectrum would dominate the space just
   by its size, and with one block per scalar, four 1-number measures would dominate the first
   components.
4. **PCA** keeps the first **16 components** (directions of largest variance, uncorrelated with
   each other).

The fit uses a sample of up to **300 non-silent segments per song**, so long recordings don't
dominate and the memory used does not grow with the library: the scaler and the PCA are fitted
incrementally in batches (`IncrementalPCA`), reading one song's features at a time. Then **every**
segment of every song is projected, giving 16 coordinates per segment.

Coordinates are centred on the library's average sound, so the origin is "a typical moment of
your music" and a direction is a way of departing from it.

**Standard spaces**, fitted automatically:

| Space | Measures |
|---|---|
| all | every measure |
| harmony | harmony |
| timbre | timbre |
| spectrum | spectral shape |
| dynamics | the eight scalar measures |

All spaces of a selection describe the same segments in the same order, so their components can
be mixed on the display axes.

**Selections.** Spaces are fitted per **selection**: a named set of analysed songs (folders, rules
on the tags, or picked by hand; `library.py`). Every song is analysed once, whatever selections it
belongs to; a selection only decides which songs a space is fitted on, so standardisation, the
components and the states describe *that* set. *All music* is the built-in selection of every
song. A new selection gets its *all* space first, then the other standard spaces (or *all* only,
a per-selection setting).

## 8. Reading the components

The Components panel shows two descriptions of each component:

- **Composition**: the share of the component's squared loadings belonging to each measure (the
  loadings are the weights of the original columns in the component; their squares sum to 1). It
  says which measures the component is built from.
- **Correlation with the scalar measures**: Pearson correlation, over all non-silent segments,
  between the component's coordinate and each scalar measure. It says what the component
  *follows*, even when it is built from vector measures (a spectrum-made component can track
  loudness).

A component's short label (e.g. "noisiness") is the scalar measure it correlates with if
|r| ≥ 0.6, else its main measures (e.g. "spectrum + timbre"). The percentage is the share of the
space's variance it explains.

## 9. Display axes

`embedding/axes.py`. X, Y and Z each take any per-segment value: a component of any space, a
UMAP axis, or a scalar measure.

- If all three are components of the same space, they are divided by **one common scale** (the
  standard deviation of the most varied of the three), keeping the true proportions between them.
- Otherwise each axis is **centred on its median and divided by its median absolute deviation**
  (over non-silent segments), because dB and a dimensionless component share no unit. Median
  and MAD are used instead of mean and standard deviation so a few outliers cannot squash the
  picture.

**Smoothing** of trajectories is a moving average of the display coordinates over a window of
segments (default 8). **Speed** colour is the distance moved from one segment to the next in the
full 16-dimensional space (not just the three shown); its peaks mark changes of section.
**Similar sounds** are the 150 cloud points nearest to the playing segment, again in the full
space (Euclidean distance).

## 10. UMAP

Optional per space. UMAP (uniform manifold approximation and projection) builds a 3D layout in
which each segment keeps its nearest neighbours close. It is fitted on a sample of up to 50 000
non-silent segments, using their 16 components, with 30 neighbours and minimum distance 0.1;
then every segment is placed in the layout. It shows clumps of similar sound clearly, but
distances between clumps and the directions are not meaningful, so it is for viewing only:
all searches use the space's components.

## 11. Sound states

`embedding/model.py`. The non-silent segments are grouped into a vocabulary of **K states**
(default 64), in the space's 16 dimensions. States are numbered by population (state 0 is the most
common sound). Three models:

Standard spaces fitted automatically cap K by the selection's size: at most one state per 50
non-silent segments, at least 8 (`n_states_used` in the space's description). A few songs thus
get a vocabulary they can fill, instead of 64 states for 1,500 beats.

**k-means** (mini-batch). Each state is a centre; each segment belongs to the nearest one. Fast,
but beat-to-beat noise makes timelines flicker between neighbouring states.

**Gaussian mixture.** Each state is a Gaussian with its own full covariance (an ellipsoid of any
shape and orientation), fitted by expectation–maximisation on a sample of up to 200 000 segments.
Each segment gets the most probable state and that probability, the **confidence**.
**Suggest…** fits mixtures of 8 to 128 states on 30 000 segments and proposes the size with the
lowest BIC (Bayesian information criterion: fit quality penalised by the number of parameters).

**Sticky hidden Markov model.** Music stays in a sound for a while, so the state of a beat depends
on its neighbours. The model:

- *emissions*: the Gaussian mixture above (how well each state explains each segment);
- *transitions*: from one beat to the next, stay in the same state with probability
  **p_stay** (default 0.9), else move to any other state with probability (1 − p_stay)/(K − 1).

The most probable state sequence is found with the **Viterbi** algorithm, separately for every run
of consecutive non-silent segments, and the **confidence** of each segment is the posterior
probability of its state from the **forward–backward** algorithm. Because all "move" transitions
are equal, each step costs O(K) instead of O(K²) (`embedding/_sticky.py`, compiled with numba).
On the development library it cut state changes about threefold compared with k-means. Raising
p_stay gives longer, steadier states.

Transition probabilities between different states are then counted from the decoded timelines.

## 12. Inside one song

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

**Per-frame values** (`features/frames.py`, used by the Timelines panel). The stored features are
per beat. For a closer look, the song is decoded again and analysed per frame (about 43 frames a
second) with the same feature code as the stored analysis (`features/extract.py: frame_groups`),
so every measure has the same units. The variation measures (`*_var`, a spread *within* a beat)
become a rolling standard deviation over a window of the song's median beat length. A space's
fitted model (scaler, weights, PCA) then places every frame in the space, so components are
available per frame too: averaged back over each beat, they match the stored per-beat coordinates
(correlation above 0.97 on test songs). States and novelty stay per beat. About a second per song;
the last six songs are kept in memory, nothing is stored.

**Timelines of several songs** (`analysis/timeline.py`). Each song's values are drawn against a
common axis: seconds, the percentage of the song, or the reference song's time. For the last, the
song is aligned with the reference by DTW in the current space (see [Compare two songs](#13-across-songs));
the alignment path, a list of matching (reference time, song time) pairs, maps song times to the
reference by linear interpolation, and back for clicks. Outside the aligned stretch there is no
value. *Rows* resamples every song on a grid of 1200 points along that axis. *Speed* is the
distance between consecutive coordinates divided by the time between them; *smoothing* is a moving
average over the given number of seconds.

**Time as an axis** (`embedding/axes.py`): a segment's start time, or that time divided by the
song's duration.

**Meters** (`analysis/meters.py`). At each redraw (about 30 a second while playing) the per-frame
values of the last 60 ms before the playhead are averaged. Scalar measures are shown as their
percentile among the non-silent segments of the current space's selection (the per-beat values
stored with the space; per-frame values vary more, so extremes are reached more often). The
spectrum is the stored mel spectrum in dB, mapped linearly from −60 to +30 dB. Components are
standardised by the selection: (value − mean) / standard deviation over its non-silent segments,
shown over ±3. The state lamp shows the stored per-beat state of the segment under the playhead
(and its probability for Gaussian-mixture and hidden-Markov states). The circle-of-fifths arrow is
the weighted mean of the twelve unit vectors placed on the circle, weighted by the chroma; its
length is 0 for a flat chroma and 1 for a single pitch class. Meter motion: values approach a
rising target with a time constant of 10 ms and a falling one with 300 ms (250 ms for harmony;
components take 50 ms away from zero and 150 ms back); peaks are held for a second, then fall.

## 13. Across songs

**Similar passages** (`analysis/neighbors.py`). A passage is **4 consecutive segments**; its
vector is the concatenation of their first **12 components** (48 numbers), so a match must agree
on a short sequence, not a single isolated beat. Passages that touch silence are excluded. All
passages of the library are indexed for nearest-neighbour search (Euclidean distance; the index
takes a fraction of a second for a few tens of thousands of passages, a search a few
milliseconds). From the nearest candidates, the list keeps at most *Max per song* matches per
song, merges matches less than 8 s apart in the same song, and excludes the source song unless
*Same song too* is on (then matches must be at least 8 s from the source).

**Cross-similarity and alignment** (`analysis/align.py`). For two songs A and B (each averaged
down to at most 1500 segments if longer), the image is the cosine similarity between every
segment of A and every segment of B. Coordinates are *not* re-centred on the two songs here: they
are already centred on the library, and re-centring would exaggerate the differences between two
similar songs. The **alignment** is a **dynamic time warping** (DTW) path through the matrix of
Euclidean distances: the monotonic path from start to end with the lowest total distance, allowing
either song to linger or rush. If one song has at least **1.8 times** as many segments as the
other, **subsequence DTW** is used: the shorter song may start and end anywhere in the longer
one, which locates a song inside an album-length recording. The reported **alignment cost** is the
mean distance along the path divided by the median distance in the whole matrix. Since the path
is the cheapest one, it is below 1 even for unrelated songs: on the development library (120
random pairs) the median was 0.9, whether or not the songs shared an artist, with 80 % of pairs
between about 0.7 and 1. It therefore flags shared material (clearly lower values), not style. *Jump to aligned* interpolates the path to find the
moment of the other song matching the current one.

**Similar songs** (`analysis/states.py`). Each song's **state histogram** is the fraction of its
non-silent time spent in each state (weighted by segment duration). Songs are compared by the
**Jensen–Shannon distance** between histograms (base 2, from 0 = identical to 1 = no state in
common), and *Similarity* = 1 − distance. It ignores order and tempo: two songs are similar if
they are made of the same sounds in the same proportions.

**Listening side by side** (`audition.py`). Each deck's excerpt (from 2 s before the cue to two
minutes after it) is decoded by ffmpeg to 44.1 kHz stereo and kept as 16-bit samples. A mixer
renders blocks of about 50 ms on demand for the audio device. It runs in its own thread, so a busy
window cannot starve the sound; the device holds 80 ms, which is also how late a switch is heard.
Every deck has an *origin*: the block count at which its offset from the cue was zero. The deck
plays its excerpt at `cue + (now − origin)`, wrapped by its loop. Modes only move origins and gains:

- Switch gives the new deck the old one's origin (same offset from each cue). For aligned decks,
  the origin is set so the new deck resumes at the time the DTW path matches with the old one's.
- Sequence sets a deck's origin when its turn starts.
- Mix leaves them all at zero.

Audio is never resampled to follow an alignment (that would change the pitch). Gains move linearly
over 10 ms (a crossfade on every switch). Loops and the excerpt's end fade over 4 ms against
clicks. The sum passes a soft limiter (unchanged below 0.8, bent smoothly towards 1 above).

*Loudness* of an excerpt is measured over its loop, or the first 30 s from the cue. It is the mean
power of 0.4 s blocks, leaving out blocks below −70 dB and then blocks 10 dB below the average:
EBU R128's gating, without its K-weighting filter. Matching brings every deck to −20 dB, with gains
limited to −24…+12 dB.

*Beat loops* use the song's stored beat segments: the cue snaps to the start of the segment it
falls in, and the loop ends n segments later. *Most typical moment*: the non-silent segment
nearest to the song's mean coordinates in the current space, within the middle 80 % of the song.

## 14. State statistics

`gui/state_info.py`, shown in the State map and the States panel.

- **Share**: fraction of the library's non-silent time in each state.
- **Profile**: for each scalar measure, the mean percentile rank (0 = lowest in the library,
  1 = highest) of the state's segments. Percentiles make measures with different units
  comparable. The description uses words for clear cases: above 0.7 → "loud", "bright", "noisy",
  "percussive", "pulsing"; below 0.3 → "quiet", "dark", "tonal", "smooth", "steady"; otherwise
  "middling".
- **Stays**: fraction of a state's beats followed by the same state.
- **Moves on to**: counts of changes from one state to another, excluding repeats, silence and
  song boundaries, normalised per row: of the times the state changed, how often it went to each
  other state. This is the transition matrix of the States panel and the links of the State map.
- **State map positions**: the mean display position (under the current axes) of each state's
  segments; node size ∝ √share.
- **Hearing a state**: the start of the longest stretch of that state in a song (for a transition,
  the longest stretch of the first state directly followed by the second, starting 4 s before the
  change).

## 15. Storage and caching

- **Catalog** (`library.py`, SQLite): music folders, files with size, modification time and tags
  (title, artist, album, genre, year, track number, duration; read with mutagen), analysis status
  and errors, and the selections (definition as JSON, members of hand-made ones). A file counts as
  changed when its size or modification time changes; changed files are analysed again. Tags
  added in a newer version are read once on the next scan, without analysing the audio again.
- **Features** (`features/store.py`): one compressed NumPy file per song, under a folder named
  after a hash of all extraction parameters (`config.py`). Changing a parameter therefore starts a
  separate cache instead of mixing incompatible features.
- **Spaces** (`embeddings/<config>/s<selection id>/`): for each space the coordinates, times, silence, states and UMAP of
  every segment (`.npz`), the fitted model (`.model.pkl`) and a description with the settings and
  a signature of the songs it was fitted on (`.json`). When the selection's analysed songs
  change, the signature no longer matches, and *Update library* refits the space with its own
  settings. Spaces from before selections existed are moved into *All music* (`s1`).

## 16. Cost

Measured on the development machine (20 cores):

- analysis: about 0.6 s of processor time per 4-minute song, about 30 songs per second in
  parallel;
- fitting a space: seconds for thousands of songs (sampling keeps it nearly independent of the
  library size); Gaussian-mixture and hidden-Markov states take longer (about 12 s for 64 states
  on 20 000 segments); UMAP the longest;
- the 3D view renders a 1-million-point cloud in about 3 ms per frame.
