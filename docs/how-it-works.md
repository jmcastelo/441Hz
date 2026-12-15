# How it works

What 441Hz computes, step by step, with the parameters it uses. The
[user guide](user-guide.md) explains how to use the results; this page explains where they come
from. File names point to the code (under `src/hz441/`).

```mermaid
flowchart TB
    file(["Audio file"])
    file -->|"ffmpeg: mono, 22 050 Hz"| frames["Frames every 23 ms<br/>spectrum, mel bands, MFCC, onsets"]
    file --> pitch["Pitch<br/>notes C1–B7 (variable-Q)"]
    frames --> segments["Segments<br/>one per beat (librosa)"]
    pitch --> segments
    frames --> perc["Percussive part<br/>groove, drums' timbre and level"]
    perc --> segments
    segments --> measures["Measures<br/>spectrum, harmony, pitch, bass,<br/>timbre, dynamics, register, percussion"]
    measures -.->|"below −50 dB"| silence["Silence<br/>left out of fits and searches"]
    measures --> space["Space<br/>weighted PCA of chosen measures"]
    measures --> summaries["Song summaries"]
    space --> coords(["Coordinates of every segment"])
    summaries --> map["Songs as points (Map)"]
    coords --> states["Sound states"]
    coords --> layouts["3D layouts<br/>UMAP, densMAP, PaCMAP, t-SNE"]
    coords --> compare["Similarity, novelty,<br/>passages, alignment"]
    coords --> shadow["Shadow voice"]
    coords --> walks["Walks and song walks"]
    coords --> structure["Labelled structure<br/>(A B A B C B)"]
    structure --> walks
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
10. [3D layouts](#10-3d-layouts)
11. [Sound states](#11-sound-states)
12. [Inside one song](#12-inside-one-song)
13. [Across songs](#13-across-songs)
14. [State statistics](#14-state-statistics)
15. [Songs as points](#15-songs-as-points)
16. [The shadow voice](#16-the-shadow-voice)
17. [Walks](#17-walks)
18. [Storage and caching](#18-storage-and-caching)
19. [Cost](#19-cost)

## 1. Decoding

`audio.py`. Every file is decoded by ffmpeg to **mono, 22 050 Hz, 32-bit float** (first audio
stream only, so embedded cover art is ignored). Without ffmpeg, libsndfile is used and the signal
resampled by librosa. 22 050 Hz keeps everything up to 11 kHz, which holds the information about
pitch, harmony and timbre, at half the cost of CD rate.

## 2. Frames

`features/extract.py`. The signal is analysed in overlapping windows with a short-time Fourier
transform (STFT, explained [below](#the-stft-mel-bands-and-the-cepstrum)): **2048 samples (93 ms)
per window, a new window every 512 samples (23 ms)**, so about 43 frames per second. From the
magnitude spectrum of each frame:

| Feature | Computation | Size |
|---|---|---|
| log-mel spectrum | power spectrum on **64 mel bands from 30 Hz to 11 kHz**, in dB relative to an absolute reference (not to each song's maximum, so levels compare across songs), floored at −100 dB | 64 |
| pitch energy | power per semitone from C1 to B7, in dB (see below) | 84 |
| notes | note estimates from C1 to B7 (see below) | 84 |
| chroma | the notes folded into one octave: per pitch class (C, C♯, … B), the strongest 1 | 12 |
| MFCC | 20 mel-frequency cepstral coefficients of the log-mel spectrum | 20 |
| RMS | root-mean-square amplitude | 1 |
| spectral centroid | the spectrum's centre of mass, in Hz | 1 |
| spectral flatness | geometric / arithmetic mean of the spectrum: near 1 for noise, near 0 for tones | 1 |
| onset strength | rise of energy across mel bands from one frame to the next (how much "starts" here) | 1 |

### The STFT, mel bands and the cepstrum

Three ideas behind the table above, in the order they are applied.

**STFT (short-time Fourier transform).** A Fourier transform says how much of each frequency a
signal contains, but over the whole signal, so a song would give one spectrum with no notion of
time. The STFT cuts the signal into short overlapping windows and transforms each one, giving a
spectrum per moment: a spectrogram. Here:
- each window is 2048 samples (93 ms), tapered to zero at both ends (a Hann window), because a
  sharp cut would add frequencies that are not in the sound;
- each spectrum has 1025 *bins* from 0 to 11 025 Hz, 10.8 Hz apart (22 050 Hz ÷ 2048), each with an
  amplitude (its magnitude; its square is the power) and a phase, which is not used;
- windows start every 512 samples (23 ms), so consecutive windows share 75 % of their samples.

The window length is a trade-off. A longer window separates close frequencies better but blurs
when things happen; a shorter one is sharp in time and coarse in frequency. 93 ms resolves drum
hits and note changes, and separates semitones from about 180 Hz (F3) up. That is why pitch, which
needs semitones in the bass, uses its own transform (below).

**Mel bands.** Hearing does not resolve pitch evenly in hertz. From 100 to 200 Hz is a whole
octave, while from 1 600 to 1 700 Hz is about a semitone. The *mel scale* follows hearing instead:
roughly even in hertz below 1 kHz and logarithmic (even in musical intervals) above it. The
spectrum is grouped into **64 bands evenly spaced on that scale**, from 30 Hz to 11 kHz:
- each band is a triangular filter that sums the power of the bins under it, overlapping its
  neighbours by half;
- the bands are narrow in the bass (a few bins each) and wide in the treble (hundreds of hertz);
- the 64 sums, in dB, are the *log-mel spectrum*.

It describes the spectrum's broad shape the way the ear groups it: how much energy is low, middle
or high, and where it peaks. It is not fine enough to tell notes apart in the treble, which is
not its job. The log-mel spectrum gives the *Spectral shape* measure, the onset strength, the
MFCCs, and the spectrograms in Timelines and the 3D surface.

**Cepstrum and MFCCs.** *Cepstrum* is an anagram of *spectrum*: the "spectrum of a spectrum". Read a
frame's 64 log-mel levels as a curve running from low to high frequency, and break that curve
into a sum of cosine waves of increasing ripple (a discrete cosine transform). The weight of each
wave is one *mel-frequency cepstral coefficient* (MFCC):
- **c0**: the curve's average height, i.e. the overall level (loudness);
- **c1**: one half-wave across the range, the tilt: more bass than treble or the reverse (dark or
  bright);
- **c2, c3, …**: bends and humps, finer as the number grows.

Keeping the first 20 keeps the smooth outline of the spectrum, its *envelope*: the resonances that
make a voice, a trumpet or a distorted guitar sound like themselves whatever note they play. The
fast ripples are dropped, and they are mostly the individual harmonics, i.e. the pitch. MFCCs
therefore describe **timbre** while largely ignoring the note. They are also compact (20 numbers
for 64 bands) and nearly uncorrelated with each other. The *Timbre* measure drops c0, so that
loudness is left to the *Loudness* measure.

**Pitch across octaves** (`features/pitch.py`). The STFT's bins are 10.8 Hz apart, wider than a
semitone below about 180 Hz (F3), so it cannot tell bass notes apart. Pitch is measured instead
with a **variable-Q transform**: bins spaced in semitones, 3 per semitone, from C1 (32.7 Hz) to B7
(3.95 kHz), tuned to the song (the recording's offset from A = 440 Hz, estimated from the
spectrum's peaks), with windows long enough to separate semitones in the bass yet shorter there
than a constant-Q transform's (about 1.6 s at C1), so the bass stays sharp in time.

- **Pitch energy**: the power of each semitone, in dB. It shows what sounds, overtones included: a
  single A2 also lights A3, E4, A4, C♯5…
- **Notes**: the notes that would explain what sounds.
  1. The harmonic part only: a harmonic–percussive separation (median filters along time keep
     sustained tones; along frequency they keep broadband hits), its mask computed per semitone, so
     drum hits do not become notes.
  2. The broadband background removed: each bin minus the mean of the 1½ octaves around it.
  3. A non-negative fit to 84 note templates, each a note with 12 overtones at 12·log₂h semitones
     above it, of amplitude 0.6^(h−1), for every frame at once (multiplicative updates, 60
     iterations), with a penalty on the total, relative to the frame's level, that prefers a few
     notes to many faint ones. On linear magnitudes: on a log scale the overtones flatten out and
     come back as extra notes an octave or a twelfth up.
  4. A median over 5 frames (0.1 s).
  
  The values are magnitudes above the background, so they follow loudness. On synthetic tones the
  fit finds a lone A2 as A2 (its octave gets about 1 % of its weight), and a chord E1, G♯3, B4 as
  those three notes.
- **Chroma** is the notes folded into one octave. Its bass is clean, and a note's overtones (its
  fifth and third) do not count as pitch classes. On 19 songs of known key, the Krumhansl–Kessler
  key profiles (as in state names) found 10 keys from it, against 8 from the STFT chroma used
  before (`chroma_stft`), and fitted the key more clearly in most songs.

The pitch analysis costs about 0.4 s per 4-minute song, more than the rest of the frame analysis.

## 3. Segments

Frames are too short and too many to compare songs with, and their timing depends on tempo.
Frames are therefore grouped into **segments, one per beat**:

- the beats are tracked by librosa (`beat_track`) on the onset strength;
- beats shorter than **0.2 s** are merged with the next one (tempo doubling on fast songs);
- if fewer than 4 beats, or fewer than one beat every 3 s, are found (ambient music, speech, noise), the song is cut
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

**The percussive part** (`features/extract.py: percussive_groups`; feature version 5). The STFT
power is summed into a mel spectrogram of 192 bands (three per band of the log-mel) and split into a
harmonic and a percussive part by median filtering (Fitzgerald 2010, librosa's `hpss`; medians over
31 frames for the harmonic part, 17 bands for the percussive one). From the percussive part, folded
into the 64 bands: its **onset strength**, its **MFCC**, its **share** of the energy, and its
**loudness** (the loudness times the square root of the share, so it reads in the units of
loudness). Per beat, the **groove**: the percussive onset strength at the middle of each eighth of
the beat, over their mean (8 numbers, all 1 when the beat is even; a kick on the beat reads as a
peak at the first). Per frame (Meters, Timelines) it is read over the beat-long stretch from each
frame. Separating the full STFT took seven times as long (5 s a song) and agreed with this to
0.98 (groove), 0.97 (loudness), 0.93 (share), 0.98 (onsets) and 0.93 (timbre); this costs about as
much again as the rest of the analysis (0.7 s a song, against 0.8).

**Running the analysis** (`features/batch.py`). Songs are analysed in worker processes, one per
processor core but one, each using a single thread for its numerical libraries. librosa compiles
parts of its code with numba the first time they run and caches the result on disk; since several
processes writing that cache at once can corrupt it, songs are analysed one at a time until the
first one succeeds, and only then by all the workers. If that first process crashes, the cache is
taken to be corrupt: librosa's cached code is deleted and the song retried (three songs crashing
before any succeeds stop the run: the installation is then suspect). Later, a song that crashes
its worker breaks the pool: the songs that were in progress are rerun one at a time, the one that
crashes is recorded as failed ("the analysis process crashed on this file"), and a new pool goes
on with the rest. Files shorter than about 0.4 s fail with "audio too short". Every song's result
is recorded as soon as it arrives, so a cancelled run resumes where it stopped.

## 5. Measures

`embedding/measures.py`. The stored features are turned into **measures**, the units a space is
built from:

| Measure | From | Transform | Size |
|---|---|---|---|
| Spectral shape | log-mel | each segment's mean level subtracted, so it describes the shape of the spectrum, not its loudness | 64 |
| Harmony (chroma) | chroma | — | 12 |
| Pitch (notes over octaves) | notes | each note's share of the segment's notes, square-rooted (so distances are Hellinger distances between note distributions, and a few strong notes do not swamp the rest); 0 without notes | 84 |
| Bass (pitch classes) | notes | the notes below C3 folded into one octave, as shares of all the segment's notes: which pitch classes the bass plays, and how much bass there is | 12 |
| Timbre (MFCC) | MFCC | first coefficient dropped (it is essentially loudness) | 19 |
| Loudness | RMS | 20 log₁₀(rms), in dB | 1 |
| Brightness | centroid | log₂(Hz): one unit per octave | 1 |
| Noisiness | flatness | log₁₀ | 1 |
| Rhythmic activity | onset strength | — | 1 |
| Loudness / Brightness / Noisiness / Rhythmic variation | within-segment standard deviations (section 4) | — | 1 each |
| Register | notes | the mean pitch of the notes (MIDI number, shown as a note name), each weighted by its magnitude, notes weaker than a tenth of the strongest left out | 1 |
| Pitch spread | notes | the standard deviation of the notes' pitch around the register, in semitones | 1 |
| Harmonic change | notes | how far the segment's Tonnetz (below) moved from the previous segment's (Euclidean distance); 0 at a song's start and next to a segment without notes; in *all*, sharing harmony's weight | 1 |
| Groove (rhythm in the beat) | groove (section 4) | — | 8 |
| Percussive timbre (MFCC) | percussive MFCC | first coefficient dropped | 12 |
| Percussive loudness | percussive RMS | 20 log₁₀, in dB | 1 |
| Percussive share | percussive share of the energy | — (0–1) | 1 |
| Percussive activity | percussive onset strength | — | 1 |

Spectral shape, harmony, pitch, bass, timbre, groove and percussive timbre are **vector
measures**; the fourteen others are **scalar measures**, which can also be used directly as display
axes. The five percussive measures share one weight (the *percussion* block), so in *all* the drums
count as much as the eight dynamics measures together, not three times as much; they make the
*percussion* space, and walks and the shadow also add them to any space's coordinates (§16, §17). A segment "has notes" when
their total reaches 2 % of the song's 90th percentile; register and spread of a segment without
notes (a drum break, noise, silence) take the song's median, so they do not jump to some arbitrary
pitch.

**The Tonnetz** (`features/pitch.py: tonnetz`; Harte, Sandler & Gasser 2006). Each segment's notes
folded into one octave, as shares of its notes, are placed on three circles: of **fifths** (pitch
class *l* at angle 7π*l*/6: C, G, D… one step apart), **minor thirds** (3π*l*/2) and **major thirds**
(2π*l*/3, radius ½ as in librosa): six numbers, 0 without notes. A single pitch class lies on the
rims; a chord or a scale inside, towards what its notes share, so a song's mean position on the
circle of fifths orders songs by key (on 96 songs it lay one fifth, sometimes two, above the key
the chroma suggested: a scale's centre of mass lies between tonic and dominant).

It is **not a measure of the spaces**: it is a linear function of the pitch-class shares, so a
space with harmony holds it already (on 96 songs the harmony space's 16 components predicted each
of its six numbers with R² 0.92–0.94). But not in its first components (R² 0.19 at most from
PC1–3), so the circle of fifths is nowhere in the 3D view: the Tonnetz is offered as six **display
axes** (§9) instead.

**Harmonic change** follows the change of the harmony: on the same songs its rank correlation
with the *Speed* colour in the harmony space was 0.84 (0.61 in *all*). As a measure it can be an
axis, a Meters reading, a Timelines curve and a song statistic. It was kept out of the standard
spaces at first, so adding it refitted none; since the percussive analysis (which refits every
space anyway) it is in *all*, with harmony's weight. Per frame (Meters, Timelines) it compares the mean Tonnetz of
the beat ending at each frame with the beat before it (the song's typical beat), so per-frame
values have the per-beat scale. Spaces fitted before it existed get its values, and the Tonnetz,
from the stored notes when first loaded (about 4 s for a million segments), saved with the space.

## 6. Silence

A segment whose loudness is below **−50 dB** (music typically sits around −20 dB) is **silent**.
Silent segments are kept in the trajectories (so time stays continuous) but left out of fitting,
of the sound states (their state is "silence"), of the correlations, and of the searches for
similar sounds and passages: all silences sound alike, so they would only match each other and
pull components towards "is it silent?". (Self-similarity, novelty and the alignment of two songs
use every segment, so their time axes stay whole.) The threshold is a per-space setting; song
summaries always use the default.

## 7. Spaces

`embedding/model.py`. A **space** is a principal component analysis (PCA) over a chosen set of
measures:

1. The columns of all chosen measures are concatenated (e.g. 64 + 12 + 84 + 12 + 19 + 8 + 2 = 201
   for *all*).
2. Each column is **standardised** (mean 0, standard deviation 1 over the library).
3. Columns are **weighted so that every block gets the same total variance**. Each vector measure
   is a block; the eight scalar measures of dynamics and texture together form one "dynamics"
   block, register and pitch spread a "register" block. A block of n columns
   gets weight 1/√n per column. Without this, the 64-column spectrum would dominate the space just
   by its size, and with one block per scalar, four 1-number measures would dominate the first
   components.
4. **PCA** keeps the first **16 components** by default (directions of largest variance,
   uncorrelated with each other); a space can keep 2 to 64, and never more than it has columns
   (harmony has 12, dynamics 8).

The fit uses a sample of up to **300 non-silent segments per song**, so long recordings don't
dominate and the memory used does not grow with the library: the scaler and the PCA are fitted
incrementally in batches (`IncrementalPCA`), reading one song's features at a time. Then **every**
segment of every song is projected, giving one coordinate per component (16 by default) per
segment.

Coordinates are centred on the library's average sound, so the origin is "a typical moment of
your music" and a direction is a way of departing from it.

**Standard spaces**, fitted automatically:

| Space | Measures |
|---|---|
| all | every measure (harmonic change with harmony's weight, the percussion one block) |
| harmony | harmony |
| timbre | timbre |
| spectrum | spectral shape |
| pitch | pitch, bass, register and pitch spread |
| dynamics | the eight scalar measures of dynamics and texture |
| percussion | groove, percussive timbre, loudness, share and activity |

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

`embedding/axes.py`. X, Y and Z each take any per-segment value: a component of any space, an
axis of a 3D layout (§10), an axis of the Tonnetz (§5), or a scalar measure.

- If all three are components of the same space, they are divided by **one common scale** (the
  standard deviation of the most varied of the three), keeping the true proportions between them.
- **Tonnetz axes** are centred on 0 (no tonal direction) and share one scale (the root mean square
  of the most varied of them), so its circles stay round; their ticks name the pitch classes at
  each place ("G F" on *Fifths 1*). Presets: *Circle of fifths* (fifths 1, 2 and minor thirds 1)
  and *Circle of fifths over time*.
- Otherwise each axis is **centred on its median and divided by its median absolute deviation**
  (scaled by 1.4826 to match a standard deviation; over non-silent segments), because dB and a dimensionless component share no unit. Median
  and MAD are used instead of mean and standard deviation so a few outliers cannot squash the
  picture.

Trajectories are **not smoothed**: an average of several segments is a point no real sound
occupies, it cuts corners, and it turns a jump between sections into a slide. (Smoothing in the full
space first would not help: for components and measures the projection is linear, so the result is
the same; a 3D layout would only place the averaged points near real ones, arbitrarily.) **Speed** colour is the distance moved from one segment to the next in the
full space, all its components (not just the three shown); its peaks mark changes of section.
**Similar sounds** are the 150 cloud points nearest to the playing segment, again in the full
space (Euclidean distance).

## 10. 3D layouts

`embedding/layouts.py`. Optional per space, any of four (in the fit, or later on their own:
*Compute layouts*, which leaves the components, states and other layouts as they are). Each builds a
3D layout in which similar segments lie close, and each shows the library differently:

| Layout | What it shows | Placing the rest |
|---|---|---|
| **UMAP** (umap-learn) | the clearest clumps, evenly sized and spaced | mean of 8 |
| **densMAP** (umap-learn) | clumps with faithful sizes, and distances | mean of 8 |
| **PaCMAP** | near, mid-near and far pairs: a rounder body with arms | mean of 8 |
| **t-SNE** (openTSNE) | the finest local structure; dof below 1: many sharp islands | nearest + jitter |

1. **One sample.** Every layout of a space is fitted on the same sample of up to **50 000
   non-silent segments** (seed 0), using their first 16 components (or all, if fewer).
2. **A PCA start.** Each starts from the space's first three components, scaled to ±10 (for t-SNE
   to openTSNE's convention, a standard deviation of 10⁻⁴), rather than from its own start (UMAP's
   spectral layout took most of a minute on 20 000 segments, and was no better).
3. **The fits.**
   - *UMAP*: 30 neighbours, minimum distance 0.1, umap-learn's 0.6 pipeline.
   - *densMAP*: UMAP evens out density (a tight clump and a diffuse one come out the same size, and
     the space between them means little); densMAP adds a term that keeps each segment's local
     radius as in the space, and with it distances hold far better. Laid out by umap-learn's 0.5
     pipeline (`compatibility_layout`), which kept distances best with it.
   - *PaCMAP*: its defaults (10 neighbours, mid-near ratio 0.5, far ratio 2), without its own PCA
     (the input is the space's components already).
   - *t-SNE*: Barnes–Hut (openTSNE's FFT method works in one or two dimensions only), perplexity 30.
     **Exaggeration** (1–30, default 1) pulls neighbours closer: clusters pack tighter and lie
     further apart (about 4 looks like UMAP). **dof** (0.1–10, default 1), the degrees of freedom
     of its heavy-tailed kernel (Kobak et al. 2019): below 1 clusters split into finer islands,
     above 1 they merge towards one crowded ball. On 10 000 segments of 96 songs, all fitted,
     neighbours kept were 19 % at dof 0.1, 41 % at 0.5, 44 % at 1, 45 % at 1.5, 25 % at 10. dof 1
     has a fast path: any other value takes 1.6–2.4 times as long.
4. **Placed once.** Every other segment (the rest of the library, and silent segments) is placed
   from its **8 nearest sampled segments** in the space's coordinates, found once for all the
   layouts fitted together (27 s for a million segments): at the **inverse-distance-weighted mean**
   of their places (UMAP, densMAP, PaCMAP: keeps distances best; densMAP cannot place new points
   itself, and for UMAP this keeps as many neighbours as its `transform`), or at the **nearest**
   one's place plus a small jitter, a quarter of the median gap between sampled segments (t-SNE:
   keeps more neighbours, and leaves no stray segments between its islands).
5. Each layout is centred on the median of the non-silent segments, and its settings are recorded
   in the space (`settings["layouts"][name]`).

Their axes have no meaning, so they are for viewing only: all searches use the space's components.

**How faithful a layout is** (`embedding/layout_quality.py`). When a space is fitted (or given
layouts), its stored layouts, the first three components and each 3D layout, are compared with the
space's full coordinates, as the 3D view shows them (display axes, §9), on a reference sample of
**20 000 non-silent segments** (the same for all, so that "nearest" means the same at any library
size; drawn with a seed of its own, so that it is never the very sample a layout was fitted on,
which would leave out the segments placed afterwards and flatter the layout):

- **neighbours kept**: for 2 000 segments of the sample, the share of their **10 nearest** in the
  full space (within the sample) that are also among their 10 nearest in the layout;
- **ρ**: the Spearman rank correlation between full-space and layout distances over all pairs of
  2 000 segments (about 2 million pairs); **ρ far**: the same over the far half of those pairs, i.e.
  whether the large-scale arrangement holds.

They are stored in the space's description and shown by the 3D view. On the development library
("all" spaces; the first three components carry 41–44 % of the variance of 16):

| Selection | Layout | Neighbours kept | ρ | ρ far | Fit |
|---|---|---|---|---|---|
| 96 songs, 40 099 segments (all fitted) | PCA, PC1–3 | 5 % | 0.78 | 0.71 | — |
| | UMAP | 27 % | 0.56 | 0.38 | 10 s |
| | densMAP | 21 % | 0.67 | 0.45 | 16 s |
| | PaCMAP | 24 % | 0.51 | 0.28 | 14 s |
| | t-SNE | 41 % | 0.49 | 0.18 | 168 s |
| 1 991 songs, 1.1 million segments (50 000 fitted) | PCA, PC1–3 | 4 % | 0.77 | 0.67 | — |
| | UMAP | 10 % | 0.59 | 0.39 | 13 s |
| | densMAP | 9 % | 0.74 | 0.54 | 18 s |
| | PaCMAP | 10 % | 0.59 | 0.34 | 18 s |
| | t-SNE | 16 % | 0.52 | 0.28 | about 190 s (dof 0.5: 350 s) |

(8 cores, t-SNE at exaggeration 1 and dof 1; on the large library, placing the other million
segments adds about 30 s, once for all the layouts fitted together; the first UMAP or PaCMAP run
also compiles code, about a minute. A layout built from the state centres was measured too and
did no better: see new-ideas.md §9.4–9.5.) The PCA view keeps distances but few neighbours: its
three components are under half the space. UMAP and PaCMAP keep more neighbours; densMAP keeps as
many with distances nearly as faithful as PCA's; t-SNE keeps the most neighbours (with few
segments, by far) and the large-scale arrangement the least.

## 11. Sound states

`embedding/model.py`. The non-silent segments are grouped into a vocabulary of **K states**
(default 64), using all the space's components. States are numbered by population (state 0 is the most
common sound). Three models (k-means unless chosen otherwise):

Standard spaces fitted automatically (when first created) cap K by the selection's size: at most one state per 50
non-silent segments, at least 8 (`n_states_used` in the space's description). A few songs thus
get a vocabulary they can fill, instead of 64 states for 1,500 beats.

**k-means** (mini-batch). Each state is a centre; each segment belongs to the nearest one. Fast,
but beat-to-beat noise makes timelines flicker between neighbouring states.

**Gaussian mixture.** Each state is a Gaussian with its own full covariance (an ellipsoid of any
shape and orientation), fitted by expectation–maximisation on a sample of up to 200 000 segments.
Each segment gets the most probable state and that probability, the **confidence**.
**Suggest…** fits mixtures of 8 to 128 states on 30 000 segments and proposes the size with the
lowest BIC (Bayesian information criterion: fit quality penalised by the number of parameters),
on the space as the dialog sets it: the saved one if it matches, else one built for the purpose
(`Project.preview_space`: the fit's model and coordinates, nothing saved).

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

### Context spaces

`embedding/context.py`. A space of the same segments as another space with states (its *source*),
in the same order, so it mixes with it on the display axes. Each segment is described by **the
share of each of the source's states among the audible segments within ±w segments of it** in the
same song (w = 8 by default, 2–32), each weighted by its duration, square-rooted (so Euclidean
distance is the Hellinger distance between two shares, as for song summaries, §15), then reduced
by a **PCA** to 16 components (fitted on up to 200 000 audible segments). A segment whose window
holds no audible segment sits at the centre; silent segments keep the source's silence flag, and
get the context of the audible segments around them.

A segment's place then says **what passage it is in**, not only how it sounds: paths are smooth
(the step from one beat to the next is about a sixth of the sound space's), a song wanders from
region to region, and passages that use the same states meet across songs. Its own states, fitted
as for any space, are *kinds of passage*. Components are labelled by their strongest states
("states 12, 40").

Measured on 96 songs (40 099 segments; "all" space, 64 k-means states), with the 10 nearest
neighbours of 2 000 segments, leaving out those of the same song within ±16 segments:

| ±8 segments unless said | Neighbours from the same song | Step (median, over the median distance) |
|---|---|---|
| The sound space itself | 33 % | 0.52 |
| Context, ±4 | 32 % | 0.15 |
| **Context** | **48 %** | **0.09** |
| Context, ±16 | 60 % | 0.05 |
| Soft state shares (Gaussian on the distance to each centre) | 60–64 % | 0.07 |
| Moving mean of the sound coordinates | 80 % | 0.07 |

A moving mean of the sound gives each song its own average and isolates it; hard shares let windows
meet wherever songs use the same states. With 64 sparse shares the first three components carry
little of the variance, so a 3D layout (§10) shows a context space better than its PCA: sections
become places, and a song alternating two sections jumps between two places.

A context space has **no model**: nothing places a new song's frames in it, so per-frame views
(the Meters' components, Timelines per frame) use its values per beat. Its description records its
source, window and a **signature of the source's states**; when the source is refitted the
signature no longer matches, and *Update library* refits the context space after its source.
Computing it takes under a second, also for a million segments.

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
song is aligned with the reference by DTW in the current space (see [Compare two songs](#13-across-songs));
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

## 13. Across songs

**Similar passages** (`analysis/neighbors.py`). A passage is **4 consecutive segments**; its
vector is the concatenation of their first **12 components** (48 numbers; fewer for spaces with
fewer components), so a match must agree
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
  1 = highest) of the state's segments (shown in the tooltips as "Percentile").
- **Name** (`analysis/state_names.py`): what sets the state apart, in the terms of its own space.
  A state's centre is mapped back through the space's model (PCA, weights, standardisation) to
  the measures the space was built from, and each kind of measure is put into words:
  - *spectral shape*: the mean level, relative to the other states, of five frequency regions
    (below 150 Hz, 150–500 Hz, 500 Hz–2 kHz, 2–5 kHz, above 5 kHz): "deep bass" / "little bass",
    "warm" / "lean", "mid-heavy" / "hollow", "forward" / "mellow", "airy" / "muffled";
  - *timbre*: the same regions, from the spectral envelope the MFCCs describe (they are a cosine
    transform of the log-mel spectrum; c0, the level, is not part of the measure, so the inverse
    transform gives the envelope's shape);
  - *harmony*: the key whose Krumhansl–Kessler profile correlates best with the state's mean
    chroma, if the correlation is at least 0.6 ("around A major"; a state averages many beats, so
    its profile looks like a key more than a chord), and "clear harmony" / "blurred harmony" from
    the ratio of the strongest pitch class to the mean;
  - *pitch*: the state's note distribution (its centre squared back into shares) gives a register
    and a spread: "low register" / "high register", "narrow range" / "wide range";
  - *bass*: how much bass, "light bass" / "heavy bass"; and "bass on E" when the state has at
    least the space's typical amount of bass and one pitch class holds 40 % of it;
  - *scalar measures*: "quiet" / "loud", "dark" / "bright", "tonal" / "noisy", "smooth" /
    "percussive", "steady" / "pulsing", and for the variations "even" / "shifting tone", "even" /
    "shifting texture", "even" / "uneven rhythm", and "low register" / "high register", "narrow
    range" / "wide range" (the same words as from pitch, so the two merge).

  Each description is standardised across the states (weighted by their share of the time), so a
  word means "more than the space's other states". Up to three words at least 0.8 standard
  deviations from the others, strongest first (the key and the bass note, if any, lead); failing any, "rather"
  and the strongest above 0.5; else "middling". Spectral shape and timbre speak of the same
  regions; in a space with both, their scores are averaged into one word. Without the space's
  model file, states are named from the scalar profile instead (above 0.7 → "loud"…, below 0.3 →
  "quiet"…).
- **Stays**: fraction of a state's beats followed by the same state.
- **Moves on to**: counts of changes from one state to another, excluding repeats, silence and
  song boundaries, normalised per row: of the times the state changed, how often it went to each
  other state. This is the transition matrix of the States panel and the links of the State map.
- **State map positions**: the mean display position (under the current axes) of each state's
  segments; node size ∝ √share.
- **Hearing a state**: the start of the longest stretch of that state in a song (for a transition,
  the longest stretch of the first state directly followed by the second, starting 4 s before the
  change).

## 15. Songs as points

The Map panel shows each song as one point. Three steps: summarise every song, turn the summaries
chosen by the perspective into one vector per song, and place the vectors.

**Summaries** (`analysis/profiles.py`). From the song's stored per-beat features, each beat
weighted by its duration and silent beats left out (the rule of [Silence](#6-silence); a song that
is all silence keeps every beat):

- the eleven single-number measures (the eight of dynamics and texture, register, pitch spread and
  harmonic change: how harmonically busy the song is):
  10th percentile, median and 90th percentile, in the measure's units (the median is the song's
  typical value, the percentiles its range);
- spectral shape: the mean of the 64 mel bands, each beat's average level removed (as in the
  spaces);
- timbre: mean and spread of MFCC 1–19;
- key: the mean chroma, normalised to sum 1 (12 pitch-class shares);
- harmony: the same shares rotated so the strongest comes first (key-free), and **tonal clarity**,
  the length of the chroma's mean direction on the circle of fifths (0 for all twelve equally, 1
  for a single pitch class or a few close fifths apart; as the Meters key wheel);
- fifths: the song's mean position on the circle of fifths (the Tonnetz's first two numbers, over
  the beats with notes);
- pitch: the share of the notes in each octave (C1–B1 … C7–B7), over the beats with notes;
- bass: the share of the notes below C3 (how much bass), and how the bass shares out among the
  12 pitch classes;
- tempo (BPM) and duration.

That is 184 numbers a song, about 2 ms to compute; they are computed when first needed and kept
(see [Storage](#18-storage-and-caching)).

**Perspective** (`analysis/songmap.py`). The ticked items select columns: a measure brings its
statistics, *key* the 12 shares, *circle of fifths* its two columns (standardised with one
spread for both, so the circle stays round), *tempo* one column, *sound states* the share of the song's time in
each state of the current space. Then:

1. a missing value (a song without a year, a failed tempo) takes the column's median;
2. every column is standardised across the selection's songs (mean 0, spread 1) and capped at ±4
   spreads, so one odd song cannot take an axis alone;
3. columns are weighted by **block**, as in the spaces: every block present gets the same total
   variance. The eight single measures of dynamics and texture and tempo form one block,
   *dynamics*; register and pitch spread form *register*; every other item is a block of its own.
   So the 64 spectrum bands weigh as much as loudness, brightness, noisiness, rhythmic activity,
   their variations and tempo together;
4. sound states: the square root of each share (so that Euclidean distance becomes the Hellinger
   distance between the two songs' state distributions, close to the Jensen–Shannon comparison of
   *Similar songs*), centred but not standardised, then weighted as a block.

**Placing.** *Map* layout: PCA of those vectors (by singular value decomposition), three axes, the
sign of each fixed so its strongest column increases along it. Each axis's percentage is its share
of the total variance, and the status line gives the share of the shown axes together. For every
column the **correlation** with each axis is computed: the arrows of the biplot are those
correlations (an arrow of length 1 means the axes shown carry that column fully). The longest
arrows are drawn (up to ten in 2D, six in 3D, none shorter than 0.3), one per measure (its
percentiles usually point the same way), spectrum region, timbre coefficient or the timbre spreads
together, leaving out any whose tip nearly coincides with a longer one's. An axis is named after
the columns most correlated with it, in words for each end: a measure's name with *high/low*, a spectrum band's
region (*deep bass* below 80 Hz, *bass*, *low mids*, *mids*, *upper mids*, *highs* above 6 kHz),
a key-free harmony share as the interval above the strongest pitch class (*fifth*, *minor third*…),
a timbre spread as *changing/steady timbre*.

*Axes* layout: the chosen statistics directly, in their units; no PCA.

**Nearest songs**: Euclidean distance between the full vectors (all ticked items, not only the axes
shown).

**Groups.** Artist, album and decade (from the year tag) are read from the tags; genre tags are
split at `;`, `/` and `,` and compared ignoring case, so a song can be in several genres.
*Selection* groups are your other selections (not *All music*). Songs without the tag form a group
of their own, listed last. A group's **outline** is the convex hull of its songs (`scipy.spatial`,
Qhull): in 2D a polygon (a segment for two songs or songs in a line); in 3D a surface, drawn with
the edges between faces that do not lie in one plane. Groups with exactly the same songs share one
outline.

**Distance matrix**: the distances between all songs in the perspective, ordered by hierarchical
clustering (average linkage, with the optimal leaf order, which puts neighbouring leaves as close as
possible), so groups of similar songs show as bright square blocks on the diagonal. It is limited to
1 500 songs (2 million cells, and the ordering grows with the cube of the number of songs).

## 16. The shadow voice

A song is cut into **blocks** of beats, and each block is matched to an **aligned passage** of
another song: a block of n beats against n consecutive beats, at the mean of the n distances
between corresponding beats, in the chosen space's full coordinates (not the three axes shown).
The whole song is planned at once, in the background, then played or rendered.

**Window search** (`matching.py`). Comparing every block with every passage of the library would
be slow, so candidates are found first. Every window of m consecutive beats is described by the
means of up to four sub-windows (so it keeps its shape over time, coarsely), computed from prefix
sums. One table per window length holds these descriptors for every window that lies inside one
song, in the pool, with at least half its beats audible. Window lengths are rounded down to 1, 2,
3, 4, 6, 8, 12, 16, 24, 32, 48 or 64 beats, so a few tables serve every block length; three are kept
in memory. A brute-force search in float32 (squared distances by matrix products, 16 queries at a
time) returns the nearest 100 windows of each block, searching further when too few come from
usable songs. The candidates are then scored exactly, beat by beat over the block's full length.

**Blocks** (`shadow.py`). *Every N beats*: a fixed grid. *At state changes*: a change of sound
state starts a block once the current one has lasted the minimum (states often change from beat
to beat), and blocks longer than the maximum are split. *Adaptive*: for every beat, the distance of
the best match of the minimum length starting there; from each block's start, the cut goes where
that is lowest between the minimum and the maximum. Silent beats always cut blocks and are never
matched.

**Score.** Each candidate gets *(1 − join) × closeness + join × junction*. The **junction**
compares the beats preceding the candidate in its own song with the last *look back* beats the
shadow played, each beat further back weighing 0.75 times less; a candidate at its song's start is
compared by its first beat with the last beat played. The natural continuation of what was just
played has a junction of 0, so it is always a candidate (unless it has run longer than the
*longest run*). **No repeats** removes candidates from songs picked in the last N blocks
(continuations excepted), first searching wider for other songs, and allowing a repeat only if
nothing else is left. **Variety** picks among the k best scores with probabilities proportional
to exp(−(score − best) / 0.1), from a random generator seeded with the *seed*.

**Fit.** The matched passage spans its own beats, which may be longer or shorter than the block's.
*Cut and fill*: if longer, it is cut at the block's end; if shorter by at least 60 ms, the rest of
the block is matched again (the main beats it covers, against passages of other songs) and filled
with the best. *Free*: the passage plays for the block's length from its start. *Stretch*: the matched beats
are time-stretched to the block's length (librosa's phase vocoder, pitch kept), if that takes no
more than doubling or halving them; otherwise the passage plays free. A stretched piece is
decoded at its own length, crossfade margins included, and stretched as a whole (about 50 ms for a
2-second piece).

**Gain.** Each piece is brought to the loudness of the main block (the mean of the stored per-beat
loudness over its audible beats, minus the passage's), within −24…+12 dB.

**Sound.** Each piece is decoded by ffmpeg with half a crossfade on each side and faded in and
out over it (equal power: the square root of a linear ramp), so consecutive pieces cross-fade
around their cut. A crossfade in beats uses the playing song's median beat. Live, the pieces
sounding within the next 6 s are decoded by three threads; a mixer keeps its own clock in the
song's time and sums the pieces in blocks for the audio device, in its own thread (as the
Audition decks, with 80 ms buffered). A piece not decoded in time is silent until it is, then
fades in over 5 ms, as after a seek. The main song stays on the player, which cannot pan it; the
shadow is panned and passes the soft limiter. The two outputs are not sample-locked: whenever the
shadow's clock (less the 80 ms buffered) and the player's position differ by more than 0.15 s,
the shadow jumps to the player's position. The **balance** b (−1…1) sets linear gains: the shadow
at 10^(−30·|b|/20) for b < 0, the song (through the player's volume) the same way for b > 0, each
off at the end. **Export** renders the same plan offline, the song decoded whole and the shadow
summed as above.

## 17. Walks

A walk (`walk.py`) is a list of **pieces**, each a run of consecutive beats of one song, played one
after another on the walk's own timeline; between two pieces the walk **jumps**. Pieces are the
shadow's pieces (§16), so the same code decodes, stretches, crossfades and mixes them, live or
offline; the walk's own clock is the master (there is no song to follow).

**Judging a jump.** After a cut at beat q, a candidate beat c (of another song, or elsewhere in the
same one) is scored as a weighted mean of distances in the space's full coordinates:

- **look ahead** (a beats): the beats that would have come next in the song being left (q+1 …
  q+a) against c and its next beats, beat by beat;
- **look back** (b beats): the last beats played (across pieces and songs) against the beats
  preceding c in its own song, as the shadow's junction.

Each beat further from the cut weighs 0.75 times less. Candidates are found by the window search of
§16 on the whole context around the cut (the b beats before it and the a after it, as one window),
60 per cut, then scored exactly. The score is the **junction** the strip shows.

**Pieces.** *Fixed*: a cut every N beats. *Adaptive*: every cut between *min* and *max* beats from
the piece's start is judged, and the walk cuts where the best jump is best. With a **threshold**
(a share s), a window whose best jump is not within the best s of the windows this walk has seen so
far (a quantile of its own history, after its first 8 windows) lets the piece carry on into the
next window, for at most 8 windows. The threshold calibrates itself on the walk because jumps
judged after other jumps (the look back spanning several songs) score worse than jumps sampled from
songs as they are. **Variety** picks among the best k jumps as in §16, seeded.

**Guard rails.** No beat is played twice; a piece ends at its song's end, before silence or before
a beat already played; a song is not jumped to within the last *no repeats* pieces (the song
playing counts, so repeats of a chorus, which would join too well, are not used); *other songs
only* also excludes other versions (titles compared without "(Live)", "- Remastered" and the like).
With nowhere new to go, recent songs are allowed again.

**Sound.** Each piece is brought to the loudness of the walk's first 8 audible beats, within ±12 dB.
*Stretch*: a piece of n beats lasting L seconds is stretched by r = beat × n / L, folded by
factors of two into [1/√2, √2] (a song felt at double tempo keeps its feel), unless |r − 1| < 0.001.

**Endless walks.** A walk keeps its state (beats played, the last 64 beats, recent songs, its random
generator, where the next piece starts), so it is planned in 30-second chunks in a background
thread, more whenever less than 20 s is planned ahead of where it plays; a walk planned in chunks
is the same walk as one planned at once. Planning a minute takes 0.1–0.3 s.

**Keeping.** A re-roll or a removal rebuilds the walk from the pieces kept (re-timed from 0, their
beats marked played, their songs recent), then picks the jump after the last one again, with a
seed of its own and never to a beat already tried there. A **recipe** is JSON: the options, the
space and pool, and per piece its song (id, file path and label), start, length, stretched length,
gain, junction and beats; loading finds each song by id, or by path when the id no longer matches,
and its beats again in the space.

**The groove.** Jumps (and the shadow's matches) are judged on the space's coordinates with the
**percussive block** appended (`matching.groove_coords`): the groove, the percussive timbre,
loudness, share and activity of each beat (23 numbers, kept with the space), each standardised on
the audible beats, the block scaled so its total variance is a share of the coordinates' (the
**Groove** option, 25 % by default; off: the coordinates alone). In the M21 spike (the "all" space,
which explains only R² 0.10 of the groove), jumps changed the groove by 1.57 (Drift) to 1.87
(Patchwork), against 1.41 from one 4 beats to the next within a song; at 25 % by 1.22 and 1.56,
for 6–8 % more distance in the sound alone.

**Steering.** Each costs, for every candidate, between 0 and its strength (0–1) times the cut's
median candidate score, added before the cut and the jump are chosen (the junction shown stays
the plain one):

- **momentum**: (1 − cos θ) / 2, with θ the angle between the walk's heading (the previous piece's
  mean place → the playing piece's) and the step to the mean of the candidate's next four beats;
- **anchor**: the distance from those beats to the nearest anchor beat (up to 256 kept), over a
  typical beat's distance (the median over 512 beats of the space), clipped to 0–2 and halved;
  plus the **tether**: how much worse than usual the way back to the anchor is from where the
  candidate lands (the map's `reach`, below), (back − median) / 0.5, clipped to 0–1.
- **palette**: once the walk has played the palette's size in sound states (counted on every
  audible beat played, not only the look back; by default the median number of states the space's
  songs play), the share of the candidate's next eight beats (within its song) whose
  states it has not played; 0 before that.

Drift from *Here Comes Your Man*, 90–120 s, three seeds: anchor 100 % brings the median distance to
the starting song from 1.14 to 0.84, and the share of pieces in hard-to-return places from 12 % to
0 %, with no worse junctions; momentum 100 % takes the net travel from 1.40 to 1.74.
In the M21 spike (five presets, 60 s), palette 100 % cut the states a walk uses from 17–33 to
11–14, for a small rise in the junctions.

**The map of joins** (`walk_map.py`). Songs are cut into regions of 16 beats. From cuts every 8
beats, the 60 best jumps each (scored as the walk scores them, with the cut's own song as its
history) give edges between regions; the best per pair of regions is kept (about 700 000 for 316
songs). Nodes come in two layers, *landed* and *may leave*: a walk plays on from a region into the
next ones of its song and leaves only after it has landed. **reach(goal)**: for 60 caps (quantiles
of the edges' scores up to their median), one breadth-first search backwards from the goal over
the edges within the cap; each region gets the lowest cap from which the goal is reachable after
landing there: the best possible worst junction on the way. It is optimistic (a route may wait in
a song for as long as it likes), so it guides and never decides. In this library every region is
2–4 good jumps from any song, and most return to a song with the same worst junction (the entry
into that song): the map says little about direction, which is why momentum does not use it, but it
does flag the 10–25 % of places from which getting back is much worse.

**Journeys.** The goals are sets of beats: a song's audible beats, or a waypoint's ±16 beats in
its song. The route to the next goal is searched with the walk's own pieces (a Collage journey
jumps every beat):

- at each jump, the 16 most promising routes go on, ordered by max(their worst junction so far,
  the map's value where they land) + 0.004 per second they take; each tries the 4 best songs to
  jump to (from up to 8 cuts of its piece's window);
- the jump into the goal is scored exactly from every cut of every route at once (all goal beats,
  distances by `cdist`, the same scores as one cut at a time), and may wait up to 3 windows of a
  piece for its best moment;
- a route costs its worst junction + 0.004 per second (about 0.03 per 16 beats); the search stops
  when routes 30 s longer than when it last improved find nothing better; variety picks among the
  best routes found.

The walk then plays the route's cuts and ends 32 beats into the last goal; a goal with no route is
given up. Worst junction from *Here Comes Your Man* to *Tiger Rag* (a solo piano piece), Drift: straight
there 2.7; with a first search that tried only a few songs between, 2.08 (Collage) to 2.45 (DJ);
with the map, 1.53 (Collage, 46 one-beat pieces) to 1.76 (DJ). Planning a journey takes
0.2–2.6 s.

Two other routings were tried and left: an exact shortest path over a graph of *songs* (the best
junction between each pair) promised much better routes than could be walked, because it did not
know where in a song the walk lands and can leave; exact routes over the *regions* were walked as
predicted but waited minutes in some songs, whatever the walk's pieces.

**A natural start and end.** A walk from a song's *beginning* plays its first piece from the song's
first beat (beats cover each song from 0 s to the end of its audio), its quiet lead-in included; the
cut is chosen on the audible beats as usual. An **ending** (`Ending`) is a song's last 32 audible
beats: from 30 s before the walk's length (at once if endless) it is the journey's last goal (after
any waypoints left; reaching a waypoint does not end the walk then), and the piece landing in it
plays to the song's last beat, fade and trailing silence included. Its gain is set on its first
8 audible beats, so the fade is not lifted. In the M21 spike (16 pairs of songs, 60 s free first)
every ending was reached: the way there took 33 s (Drift) or 51 s (DJ), its worst junction 1.39 or
1.57, planned in 1–2 s, landing 18–26 beats before the song's end.

**Song walks** (`song.py`). A walk with a **form**: slots of parts (letters) and `x`, "the earlier
part that joins best" (`A32 B32 x x C24 x x x`; a length in beats and a tempo after a letter). A
part's first time is the walk going on for its length; after, it replays that stretch exactly,
except the cut before it and its landing: the cut among the last 16 beats of the part just played
(at least 8 beats, or half, of it kept), the landing among the returning part's first 12 beats (or
2 before), the pair with the best junction (scored as walks score jumps), each beat cut from the
parts costing 1 % more. In `x` slots no part comes three times running; a return worse than 1.4 ×
the walk's own jumps (median) brings the next part of the form instead, and that part's own slot
becomes an `x`. A part with a tempo is stretched to it piece by piece (a gradual one moves in tempo
over the part), ratios folded by 2 as walks fold them. The palette counts the states of the whole
song walk, and in later parts a tenth of its cost applies before its size is reached, so parts share
sounds about as a song's do (on the library: 26–29 % of a part's time in states no other part uses,
24 % in songs; 31–33 % without it). From a song's beginning, its opening up to its first section
boundary (§12, at most 32 beats) is an **intro**, played once; the end is an **outro** (the journey
to an ending, above) or a fade-out of the last 8 beats (each piece carries the fade's progress at
its start and end; the sound is scaled by (1 − progress)²). A form can also come from a song's own
structure (§12: its labels in order, parts clipped to 12–64 beats). Re-rolling a part keeps
everything before its first time, walks it anew and plans every later return again.

## 18. Storage and caching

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
  its per-frame analysis depends on (`frame_song`, see Excerpts in §12), for walks.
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

## 19. Cost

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
