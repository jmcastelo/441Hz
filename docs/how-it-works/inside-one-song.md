[How it works](index.md) › Inside one song

# Inside one song

A space describes every beat of a song by a point, and a song by the path its beats trace through
the space. That path holds the song's **form**: a verse that returns sounds like itself, a chorus
like itself, and a change of section is a change of sound. This page describes how 441Hz reads that
form from the coordinates alone, without any knowledge of the lyrics or the score: first by comparing
every moment of a song with every other (the *self-similarity matrix*), then by finding where the
sound changes (*novelty* and *sections*), and finally by deciding which parts are the same section
coming back (*labelled structure*). The second half of the page describes the views that follow a
song in time: the per-frame analysis behind them, the Timelines of one or several songs and of a
walk, and the Meters.

The methods are those of music structure analysis, surveyed by Paulus, Müller & Klapuri (2010) and
Nieto et al. (2020); Müller (2021) gives a textbook account. The notation is that of the
[contents page](index.md#notation): a song has $`n`$ segments (beats) with coordinates
$`\mathbf{x}_1, \dots, \mathbf{x}_n`$ in the current space and start times $`t_1 < \dots < t_n`$.

## Self-similarity

`analysis/similarity.py`, shown in the Song panel.

The **self-similarity matrix** (Foote 1999) compares every beat of a song with every other. It is
an $`n \times n`$ image whose pixel $`(i, j)`$ is bright when beats $`i`$ and $`j`$ sound alike. A
song's form then becomes visible: a passage that sounds homogeneous is a bright square on the
diagonal, and a passage that comes back later is a bright stripe parallel to the diagonal, offset
by the time between the two occurrences.

The comparison is the **cosine similarity** after **centring on the song**. The song's mean
coordinates $`\bar{\mathbf{x}} = \frac1n \sum_i \mathbf{x}_i`$ (an unweighted mean over its
segments) are subtracted from every beat, each centred vector is scaled to unit length, and two
beats are compared by the dot product of their unit vectors:

```math
\mathbf{u}_i = \frac{\mathbf{x}_i - \bar{\mathbf{x}}}{\lVert \mathbf{x}_i - \bar{\mathbf{x}} \rVert},
\qquad
S_{ij} = \mathbf{u}_i^{\top} \mathbf{u}_j = \cos \theta_{ij} \in [-1, 1],
```

where $`\theta_{ij}`$ is the angle between the two centred vectors. The centring matters. The
space's coordinates are centred on the whole library's average sound, and every beat of one song
tends to lie in the same region of the space, on the same side of that average; without
centring, almost every pair of beats would point the same way and the whole matrix would be bright.
Measured from the song's own average, the vectors say how each beat *departs from the rest of the
song*, and the matrix shows the song's internal contrasts. Only the direction of the departure
counts, not its size: a quiet passage and a loud repeat of it that depart from the average in the
same way remain alike.

Two practical steps make the image usable:

- Songs (or long recordings) of more than **2000** segments are first **pooled**: groups of
  $`f = \lceil n / 2000 \rceil`$ consecutive segments are averaged (a last, shorter group too), and
  each group takes the start time of its first segment. The matrix then has at most 2000 × 2000
  cells.
- Beats are not evenly spaced in time, so a matrix indexed by segment would distort the time axis
  wherever the tempo changes. The matrix is therefore **resampled on a uniform time grid**: for a
  song of duration $`T`$, $`B = \min(1200, \lceil T / 0.25\,\text{s} \rceil)`$ bins of width
  $`T / B`$ (never finer than a quarter of a second), each showing the segment that is playing at
  the bin's centre (`time_grid`). The axes of the image are thus true time. Its colour scale runs
  from the 5th to the 99.5th percentile of the values shown.

## Novelty

A change of section is a moment where the recent past is homogeneous, the near future is
homogeneous, and the two differ from each other. On the self-similarity matrix, such a moment is a
point on the diagonal where two bright squares meet corner to corner, flanked by two dark
rectangles (past against future). Foote's method (Foote 2000) detects exactly this pattern by
sliding a **checkerboard kernel** along the diagonal.

The kernel is a $`k \times k`$ matrix, $`k = 2h`$ even, indexed by offsets
$`a, b \in \{-h, \dots, h-1\}`$ from the current beat. It is the product of a sign pattern and a
Gaussian taper:

```math
K_{ab} = \sigma_a \, \sigma_b \, g_a \, g_b,
\qquad
\sigma_a = \begin{cases} -1 & a < 0, \\ +1 & a \ge 0, \end{cases}
\qquad
g_a = \exp\!\bigl(-2 u_a^2\bigr),
\quad u_a = \frac{2(a + h)}{k - 1} - 1 .
```

The sign $`\sigma_a \sigma_b`$ is $`+1`$ in the past–past and future–future quadrants and $`-1`$ in
the two past–future quadrants. The coordinate $`u_a`$ runs from $`-1`$ to $`1`$ across the kernel,
so the taper $`g_a`$ is a Gaussian of standard deviation $`\tfrac12`$ in those units (a quarter of
the kernel's width), falling to $`e^{-2} \approx 0.14`$ at its edges. The taper gives the beats
close to the candidate boundary more say than those far from it, which makes the curve smoother and
its peaks better placed than with a flat checkerboard. The **novelty** of beat $`i`$ is the
correlation of the kernel with the block of the matrix centred on $`(i, i)`$:

```math
\nu_i = \sum_{a=-h}^{h-1} \sum_{b=-h}^{h-1} K_{ab} \, S_{i+a,\, i+b},
```

with $`S`$ taken as 0 outside the song (so near the song's start and end, the part of the kernel
that falls outside sees nothing). $`\nu_i`$ is large when the two same-side quadrants are similar
within themselves (positive terms) and the cross quadrants are dissimilar (negative terms). The
curve is finally rescaled to $`[0, 1]`$:

```math
N_i = \frac{\nu_i - \min_j \nu_j}{\max_j \nu_j - \min_j \nu_j} .
```

The kernel's width sets the time scale of the changes it finds: a narrow kernel reacts to every new
bar, a wide one only to changes between long passages. It is set in seconds, as the **section
scale** $`L`$ (10 s by default, 2 to 60 s in the Song panel), and converted to segments with the
song's median segment spacing $`\Delta`$ (the median gap between consecutive start times, after
pooling):

```math
k = \max\Bigl(4,\; 2 \Bigl\lfloor \tfrac12 \operatorname{round}(L / \Delta) \Bigr\rfloor\Bigr),
```

that is, $`L / \Delta`$ rounded to an even number of segments, at least 4. The kernel thus spans
about $`L`$ seconds, $`L/2`$ on each side of the candidate boundary.

## Sections

**Section boundaries** are the peaks of the novelty curve that stand out clearly. A peak is kept if
its **prominence** is at least **0.12** and it lies at least one section scale (round($`L / \Delta`$)
segments) from any higher kept peak (`section_boundaries`, through `scipy.signal.find_peaks`). The
prominence of a peak measures how far it rises above its surroundings rather than above zero: from
the peak, walk left until the curve rises above the peak or the song ends, and take the lowest value
met; do the same to the right; the prominence is the peak's height above the *higher* of those two
minima. A small bump on the flank of a large peak therefore has little prominence, however high it
sits. Since the curve is normalised to $`[0, 1]`$, the threshold of 0.12 is a fraction of the song's
largest change. A song with $`b`$ boundaries is shown as $`b + 1`$ sections.

## Labelled structure

`analysis/structure.py`; stored with every space, and shown by the Song panel's Form strip and the
Timelines' Form track; used by song walks ([Walks](walks.md)), the [form measures](#form-measures)
and [sections as points](songs-as-points.md#sections-as-points).

Sections are boundaries only: they say where the sound changes, not *what* comes after. A song's
form also says which parts are **the same section coming back**, as in A B A B C B (verse, chorus,
verse, chorus, bridge, chorus). Finding it is a clustering problem with a twist: the beats of one
section do not all sound alike (a chorus has its own internal variety), yet a section's second
occurrence repeats its first beat by beat. The method followed is McFee & Ellis (2014), as in
librosa's example: build a graph whose nodes are the song's beats and whose edges join beats that
*recur* (sound alike elsewhere in the song) or *follow* each other, and cut the graph into a few
groups by spectral clustering. It works on the beats' coordinates in a space.

### The recurrence matrix

Each beat is linked to the beats elsewhere in the song that sound most like it. With
$`d_{ij} = \lVert \mathbf{x}_i - \mathbf{x}_j \rVert`$, the **recurrence matrix** (as
`librosa.segment.recurrence_matrix` makes it in affinity mode; built here as a dense matrix, with
the same links and affinities) is

```math
R_{ij} = \begin{cases}
\exp\!\bigl(-d_{ij} / \varepsilon\bigr) & \text{if } |i - j| \ge 3 \text{ and } i, j \text{ are mutual } k\text{-nearest neighbours}, \\
0 & \text{otherwise.}
\end{cases}
```

Beats less than 3 apart are never linked: they are near each other simply because the sound
changes little from one beat to the next, which says nothing about repetition. *Mutual* means that
each of the two beats is among the other's $`k`$ nearest, which keeps only links both ends agree on;
librosa's default $`k = 2 \lceil \sqrt{n - 5} \rceil`$ grows slowly with the song's length (about 32
for a song of 250 beats). The bandwidth $`\varepsilon`$ is the median, over the beats, of the
distance to their farthest remaining neighbour (at most the $`k`$-th), so that the affinities are
on a scale set by the song itself.

### Sharpening along diagonals

A single pair of similar beats may be chance; a *run* of pairs along a diagonal, beat $`i`$ like
beat $`j`$, $`i + 1`$ like $`j + 1`$ and so on, is a repeated passage. Following Müller & Kurth
(2006), the matrix is smoothed along its diagonals (`librosa.segment.path_enhance`) over **15**
beats: in essence,

```math
\tilde R_{ij} = \sum_{l} w_l \, R_{i + l,\; j + l},
```

with Hann-window weights $`w_l`$ over 15 beats (a symmetric window, normalised to sum 1), the matrix
reflected at its edges as `scipy.ndimage.convolve` does. Isolated links fade, and links that belong
to a repeated passage reinforce each other.

librosa's `path_enhance` applies the same filter along **seven** slopes, for tempo ratios from ½
to 2, and keeps the largest response at each cell: in a matrix of *frames*, a repeat played a
little faster than the original is a diagonal of another slope. Here the rows and columns are
*beats*, so a tempo change is already absorbed by the beat tracking, and a repeat is a diagonal of
slope 1 whatever its tempo. Only that filter is applied (it is librosa's filter of slope 1 exactly),
as a sum of 15 shifted copies of the matrix rather than a two-dimensional convolution. On the
user's library (161 songs, M23's spike) this takes about a twelfth of the time: a median
**0.027 s** a song instead of **0.31 s** on the development machine (today about 0.05 s of one core
of the reference processor, see [Cost](storage-and-cost.md#cost)), and the forms agree with the seven-slope ones: adjusted Rand
index between the two labellings a median **0.96** (25th percentile 0.88), 73 % of songs at 0.9 or
above. The time is spent in the eigen-decomposition and the clustering below, on matrices the size
of one song; with several BLAS threads, their start-up costs more than the work (six times as long
with 8 threads), so the library is labelled with one.

### Joining with the sequence links

The recurrence graph says which beats repeat each other, but nothing ties a beat to the next one: a
section would only be found if every one of its beats had a repetition. The second ingredient is
therefore a **sequence graph** linking consecutive beats, more strongly when the sound changes
little between them:

```math
\Delta_{i,i+1} = \Delta_{i+1,i} =
\exp\!\Bigl( - \frac{\lVert \mathbf{x}_{i+1} - \mathbf{x}_i \rVert^2}{\operatorname{median}_j \lVert \mathbf{x}_{j+1} - \mathbf{x}_j \rVert^2} \Bigr),
```

and 0 for all other pairs. The two graphs are combined as $`A = \mu \tilde R + (1 - \mu) \Delta`$.
The weight $`\mu`$ balances them so that neither dominates: with the **degrees**
$`d^R_i = \sum_j \tilde R_{ij}`$ and $`d^\Delta_i = \sum_j \Delta_{ij}`$ (the total weight of each
beat's links in either graph),

```math
\mu = \frac{\langle \mathbf{d}^\Delta,\; \mathbf{d}^\Delta + \mathbf{d}^R \rangle}{\lVert \mathbf{d}^\Delta + \mathbf{d}^R \rVert^2},
```

which is the least-squares solution of $`\mu \, \mathbf{d}^R \approx (1 - \mu) \, \mathbf{d}^\Delta`$:
on average, each beat then receives as much weight from its repetitions as from its neighbours in
time (McFee & Ellis 2014).

### Spectral clustering

The graph is cut into groups by **spectral clustering** (Shi & Malik 2000; Ng, Jordan & Weiss
2002; von Luxburg 2007 gives the clearest introduction). With $`D`$ the diagonal matrix of the
combined degrees, $`D_{ii} = \sum_j A_{ij}`$, the **normalised Laplacian** of the graph is

```math
\mathcal{L} = I - D^{-1/2} A \, D^{-1/2} .
```

Its eigenvalues lie between 0 and 2. If the graph fell apart into $`c`$ groups with no edges
between them, $`\mathcal{L}`$ would have the eigenvalue 0 exactly $`c`$ times, with eigenvectors
that, once divided entrywise by $`\sqrt{D_{ii}}`$, are constant within each group; when the groups
are only weakly connected, the eigenvectors of the $`c`$ smallest eigenvalues are close to that. The
eigenvectors of the **three** smallest eigenvalues are computed, giving every beat three numbers
$`\mathbf{y}_i \in \mathbb{R}^3`$, in which beats of the same section lie close together. These
coordinates are **median-filtered** over **9** beats along time, so that a label holds for a while
rather than flickering, each row is scaled to unit length ($`\mathbf{y}_i / \lVert \mathbf{y}_i \rVert`$, as in Ng, Jordan & Weiss 2002), and **k-means** (ten starts) groups the rows into
**3 labels**.

### From labels to parts

Every beat now has one of three labels; consecutive beats with the same label form a **run**. Runs
shorter than **8** beats join the run before them (a short first run joins the one after it), and
neighbouring runs that end up with the same label merge. The resulting **parts** are lettered by
first appearance, so the first is always A. Songs under **24** beats are one part, and so is a song
whose beats are too alike for the eigenvectors to be computed.

### Stored with the space

Every song's parts are computed when a space is fitted (after its states), context spaces
included, and stored with it as one number per beat, the letter of its part (`Embedding.parts`,
A = 0); the parts are read back as the runs of equal letters. A space fitted before song forms
gets them from Update library, or at start-up in the background (`Project.add_forms`); its
description records how its forms were made (`"forms": 1`), so a change of method can redo them.
A song takes about 0.06 s of one core a space (0.05 s for its parts, 0.005 s for its form
measures, on the reference processor of [Cost](storage-and-cost.md#cost)), and the songs are
labelled one after another on one core: about 9 s a space for 161 songs, 70 s for the eight
standard spaces, and about 15 minutes for the eight spaces of 2 000 songs, once.

A form is a form **in a space**: each space has its own notion of sounding alike, so the same song
is split differently in each. Against the forms in *all* (M23's spike, median over the songs;
label agreement by the adjusted Rand index, boundaries within ±4 beats by the F-measure):

| Space | Label agreement | Boundaries agree | Parts a minute (median) | Songs over 4 parts a minute |
|---|---|---|---|---|
| all, another k-means seed | 1.00 | 1.00 | 2.3 | 14 % |
| harmony | 0.31 | 0.36 | 3.9 | 47 % |
| timbre | 0.37 | 0.40 | 1.9 | 14 % |
| context ±8 | 0.37 | 0.29 | 1.9 | 2 % |

The labelling is deterministic (another seed gives the same form for every song), harmony splits
songs most finely, and a context space, whose beats already summarise their surroundings, least.

### On the library

In *all* (161 songs): **9** parts a song (median; 90th percentile 16), parts of a median **31**
beats (10th percentile 11, 90th 115), **2.3** parts a minute. *Hell on Wheels* gives ABACBACACACA.
The most fragmented songs are short ones (*Medac*: 7 parts in a minute) and a few that alternate
sounds quickly (*Horse Tears*: 30 parts in 5 minutes). On the earlier, larger library: *Drowned*
ABABCBABABC, *The Fool On The Hill* ABABCBCBC, *Wave of Mutilation* ABCBCBAB, and a song alternating
two short sections (*The Ballad of Ira Hayes*) fragmenting into dozens of parts, since its sections
are shorter than the smoothing can hold together. With 4–5 labels forms fragment more, which is why
three are used.

The labels mark **blocks of similar sound**, not literal repeats: the share of a song in parts
whose letter comes back is a median 0.98 (0 for about 10 % of songs), and it hardly follows how
much of the song actually recurs (Spearman ρ 0.14 with the repetition below).

## Form measures

`analysis/form.py`; per song in a space, computed with its parts and stored with it
(`Embedding.form`); shown in the Song panel's line, and in the Map as a perspective item and as
statistics ([Songs as points](songs-as-points.md#form)).

New ideas proposed measuring how a song is *built* (§7). Most of the obvious candidates turned out
to say nothing on the library (M23's spike, 161 songs): the number of labels used is always 3; the
share of a song in parts that come back saturates at a median 0.98; and a share of 16-beat
stretches that have a near stretch elsewhere in the song, *near* meaning closer than the closest 5 %
of distances between stretches of two different songs, is a median 1.00 (10th percentile 0.93),
since nearly every stretch has a near one within its own song. Three measures remain.

**Repetition.** Let the song have $`n`$ beats with coordinates
$`\mathbf{x}_1, \dots, \mathbf{x}_n`$. A **stretch** is $`W = 16`$ consecutive beats, one starting every 2 beats, at
$`a \in S = \{0, 2, 4, \dots\}`$. The distance between the stretches starting at $`a`$ and
$`b`$ is the mean distance of their beats in step,

```math
\delta(a, b) = \frac{1}{W} \sum_{t=0}^{W-1} \lVert \mathbf{x}_{a+t} - \mathbf{x}_{b+t} \rVert ,
```

computed for all pairs at once from cumulative sums along the diagonals of the distance matrix.
Only pairs at least $`W`$ beats apart count (two overlapping stretches are alike trivially). With
the song's **typical distance** $`\tilde\delta`$, the median of $`\delta(a, b)`$ over those pairs,
and each stretch's closest other stretch $`\delta^*(a) = \min_{|a-b| \ge W} \delta(a, b)`$,

```math
\text{repetition} = \frac{1}{|S|} \, \Bigl|\bigl\{ a \in S : \delta^*(a) < \tfrac{1}{2} \, \tilde\delta \bigr\}\Bigr| ,
```

the share of stretches that come back, nearer than half the song's own typical distance. 0: nothing
returns; 1: everything does. A song too short for two stretches 16 beats apart has none (a song
over 3 000 beats is sampled at about 1 500 stretches). Since it is relative to the song's own
spread, a sound that **stays**, or drifts slowly, for longer than a stretch counts as coming back:
a steady drift scores 1, random walks 0.4–0.9, and Aindulmedir's ambient pieces, the most
repetitive songs of the library, 0.91–0.99. Median **0.27** (10th percentile 0, 90th 0.75); by
artist, Carl Orff 0.58, Goldfrapp 0.57, Björk 0.48, The Lemon Twigs 0.45, The Who 0.44, Nils Frahm
0.22, Queen 0.15, Wes Montgomery 0.07, Melody Gardot 0.05, Henry Purcell 0; the least repetitive
songs are Muriel Grossmann's improvisations, Nils Frahm's *Sonar*, *God Save The Queen* and *Lazing
On A Sunday Afternoon* (all 0). The threshold ½ is where the measure spreads the songs best: at 0.3
its median is 0, at 0.6 it is 0.58.

**Sounds used.** With $`p_s`$ the share of the song's audible beats in state $`s`$, and
$`H = -\sum_s p_s \log_2 p_s`$ its entropy in bits,

```math
\text{sounds used} = 2^{H} ,
```

the number of equally used states that would be as varied (a song in one state uses 1; one spread
evenly over four, 4). Median **12.4** (10th percentile 4.3, 90th 20.4), from 1–2 (Aindulmedir,
*Sonar*) to 31 (*Bohemian Rhapsody*). It is the vocabulary song walks report per part
([Walks](walks.md)).

**Parts a minute.** The number of labelled parts over the song's length in minutes: how often it
changes section. Median **2.3**.

The three are nearly independent of one another (Spearman $`|\rho| \le 0.04`$ between every two),
and they are new information: a ridge regression (5-fold cross-validated) from 73 numbers describing
the song's sound (the mean and spread of its beats on the 16 components, the median and 10–90 %
range of each scalar measure, and its length) predicts them with $`R^2`$ of −0.20 (repetition),
0.26 (sounds used) and −0.47 (parts a minute): they describe how a song is built, not how it
sounds. They depend on the space, so they are stored with it, not with the song summaries.

## Per-frame values

`features/frames.py`, used by the Timelines panel.

The stored features are **per beat**: one value per segment, which is what spaces, states and
searches need. A closer look at one song needs more detail: a drum hit, a held note's decay, the
moment a chord changes inside a beat. For that, the song is decoded again and analysed **per
frame**, at $`22\,050 / 512 \approx 43`$ frames a second, with the same feature code as the stored
analysis (`features/extract.py: frame_groups`), so every measure has the same units as its per-beat
version.

A few measures need care, because per beat they describe a whole segment. The **variation**
measures (`*_var`) are a spread *within* a beat. Per frame they become a rolling standard deviation
over a centred window of $`W`$ frames, the length of the song's median beat
($`W = \max(2, \operatorname{round}(43 \times \text{beat seconds}))`$):

```math
\sigma_t = \sqrt{\overline{v^2}_t - \bigl(\overline{v}_t\bigr)^2},
```

where $`\overline{v}_t`$ and $`\overline{v^2}_t`$ are the means of the measure and of its square
over the window around frame $`t`$. A per-frame value thus has the same scale as a per-beat one.
Likewise the **groove**, a pattern within a beat, is read over the beat-long stretch from each
frame.

A space's fitted model (its scaler, block weights and PCA) then places every frame in the space,
so the components are available per frame too. Averaged back over each beat, they match the stored
per-beat coordinates (correlation above 0.97 on test songs). States and novelty stay per beat: they
are properties of beats in the library, not of the sound at an instant. A song takes one to three
seconds to analyse; the last six songs are kept in memory besides those shown, and nothing is
stored.

## Excerpts

A walk plays pieces of songs, so the Meters need only those pieces, not whole songs. Each piece is
decoded on its own (ffmpeg seeks to it) and analysed with **2 s** of audio on each side (its start
snapped to the song's frame grid), so the transforms' windows (the VQT's longest filters reach about
0.8 s) do not see the cut. An excerpt's frames are trusted over its span and up to half that margin
beyond it, where a crossfade may still read them.

A few things are **song-wide**, though, and an excerpt alone would get them wrong: the tuning; the
level of notes that decides which frames have notes (2 % of the song's 90th percentile); the
register and spread that frames without notes take (the song's medians); and the tops the pitch
meter is scaled to. The beat analysis computes them on the song's frames and stores them with its
features (`frame_song`, stored since feature version 4), and an excerpt uses them, so its frames
read exactly as the whole song's would: identical spectra and loudness, the same notes, register
and bass. A 16-beat piece of a 9-minute song takes about a thirteenth of the time of the whole song. The Walks panel asks for
the current piece and the next three while the Meters show; the last 32 excerpts are kept.

## Timelines of several songs

`analysis/timeline.py`.

The Timelines panel draws any measure, component, state strip or novelty curve of several songs on
**one time axis**, so that their courses can be compared. Each song's values are drawn against a
common axis, in one of three ways:

- **seconds**: the song's own time, unchanged;
- **percentage of the song**: $`x = 100\, t / T`$ for a song of duration $`T`$, so that beginnings
  and endings line up whatever the lengths;
- **the reference song's time**: the focused song is the reference, and every other song is
  **aligned** with it by dynamic time warping in the current space (see
  [Compare two songs](across-songs.md#across-songs)).

The alignment path is a list of matching pairs $`(r_m, s_m)`$, a time in the reference and a time
in the song, both increasing. A song time $`t`$ is placed at the reference time obtained by linear
interpolation along the path,

```math
x(t) = r_m + \frac{t - s_m}{s_{m+1} - s_m} \,(r_{m+1} - r_m)
\qquad \text{for } s_m \le t \le s_{m+1},
```

and a click at reference time $`x`$ is mapped back to the song in the same way, with the roles
exchanged. Outside the aligned stretch (before the path's first pair or after its last) the song has
no value. While an alignment is being computed, the panel says so and draws the song when it is
ready.

*Rows* resamples every song on a grid of **1200** points along that axis, $`x_g = (g + \tfrac12) X / 1200`$ for an axis of length $`X`$, one image row per song: a curve is interpolated linearly
between its values, a state strip or an image takes the value in force at each point. The colours
of a curve's rows share one scale, from the 2nd to the 98th percentile of all the values shown.

Two tracks are computed from the coordinates rather than read from the features. **Speed** is the
distance between consecutive coordinates divided by the time between them,

```math
v_i = \frac{\lVert \mathbf{x}_i - \mathbf{x}_{i-1} \rVert}{\max(t_i - t_{i-1},\; 1\,\text{ms})},
```

(the first value repeats the second), so a sudden change of sound is a peak. **Novelty** is the
curve described above, per beat, with a fixed 10 s kernel. **Smoothing** is a moving average over
the given number of seconds, converted to values with the track's median spacing (a track is left
unsmoothed if that is fewer than two values).

## A walk's timeline

`analysis/walk_timeline.py`.

A walk ([Walks](walks.md)) is a row of **pieces**, each a stretch of a song placed at a time in the
walk. Its timeline shows what the walk plays as if it were one song. Any song track becomes a walk
track by cutting, from each piece's song, the values that fall in its stretch and moving them to
where the piece plays. For piece $`p`$, which starts at $`s_p`$ in its song, lasts $`\lambda_p`$
seconds there and plays for $`\ell_p`$ seconds from walk time $`a_p`$ (a piece brought to another
tempo is stretched, so $`\ell_p`$ may differ from $`\lambda_p`$), a song value at time $`t`$, with
$`s_p \le t < s_p + \lambda_p`$, is placed at

```math
t_{\text{walk}} = a_p + (t - s_p) \, \frac{\ell_p}{\lambda_p},
```

so a stretched piece is squeezed or spread to the time it plays (`piece time + (song time − piece
start) × played length / length in its song`).

Novelty (the 10 s checkerboard over the walk's self-similarity) and speed are computed on the walk's
**own** coordinates, the pieces' coordinates placed end to end, so a jump that changes the sound
shows as a peak.

Some tracks only a walk has:

- each piece's **song** and **part** (for a song walk, the part of the form it plays, such as B2 for
  part B's second time);
- its **junction**: the jump's score (see [Walks](walks.md)), as a stem at each jump, with the
  returns of a song walk's parts marked;
- the **groove change** across each jump: the distance between the mean groove of the 4 beats before
  it and of the 4 after it, $`\bigl\lVert \frac14 \sum_{\text{last 4}} \mathbf{g} - \frac14 \sum_{\text{first 4}} \mathbf{g} \bigr\rVert`$, where $`\mathbf{g}`$ is a beat's groove vector;
- the **palette**: the number of distinct sound states among the beats played so far;
- the **tempo** each piece plays at, 60 × its beats / its played length (in BPM), and its **gain**
  (dB).

Per frame, each piece is an excerpt (above), analysed in the background (about 0.8 s of one core per minute
of music, as for a whole song, so a few seconds for a 2½-minute song walk of 28 pieces). Until a piece's excerpt is ready, its curves show the per-beat values and its
images are blank (per-frame spectrograms have finer bands, so the per-beat rows would not fit).
Timelines keeps the latest 240 excerpts of the walk it shows.

## Time as an axis

`embedding/axes.py`. Time can also be one of the [display axes](spaces.md#display-axes): a
segment's start time $`t_i`$ in seconds, or that time divided by its song's duration, $`t_i / T`$,
from 0 at the start of every song to 1 at its end. Plotted against a component, it unrolls each
song's path along its length.

## Meters

`analysis/meters.py`. The Meters show the playing instant: how loud, bright, noisy and so on the
sound is now, its spectrum, its chroma on the circle of fifths, the notes sounding, and where it
lies in the space.

### Reading the instant

At each redraw (about 30 a second while playing), the per-frame values of the last **60 ms** before
the playhead (about three frames) are averaged. During a walk the values come from the playing
piece's excerpt.

### Scaling

Each kind of value is put on a scale that makes songs comparable:

- **Scalar measures** are shown as their **percentile** among the non-silent segments of the current
  space's selection: for a value $`v`$ and the selection's $`N`$ per-beat values $`v_1, \dots, v_N`$ (stored with the space), $`p(v) = \bigl|\{ j : v_j \le v \}\bigr| / N`$, so 50 % is a
  typical moment of the selection. (Per-frame values vary more than per-beat ones, so the extremes
  are reached more often.) The value in its unit is shown too.
- The **spectrum** is the per-frame mel spectrum in dB, mapped linearly from −60 to +30 dB,
  $`\operatorname{clip}\bigl((L + 60) / 90,\; 0,\; 1\bigr)`$, on a fixed absolute scale.
- **Components** are standardised by the selection, $`(c_k - m_k) / s_k`$, with $`m_k`$ and
  $`s_k`$ the mean and standard deviation of component $`k`$ over its non-silent segments, and
  shown over ±3.
- The **state lamp** shows the stored per-beat state of the segment under the playhead (and its
  probability for Gaussian-mixture and hidden-Markov states; see [Sound states](sound-states.md)).

The **circle-of-fifths arrow** is the weighted mean of twelve unit vectors placed around the circle
of fifths (C, G, D, …, F), each weighted by its pitch class's chroma value $`c`$. Written as a
complex number, with pitch class $`7m \bmod 12`$ at the $`m`$-th position of the circle,

```math
r = \frac{\sum_{m=0}^{11} c_{7m \bmod 12} \; e^{2\pi i m / 12}}{\sum_{m=0}^{11} c_{7m \bmod 12}} .
```

Its direction points at the tonal centre of what sounds; its length $`|r|`$ is 0 for a flat chroma
and 1 for a single pitch class, and a few pitch classes close together on the circle (a chord, a
scale) give a long arrow.

The **octave** modes read the per-frame **pitch energy**, mapped linearly from 36 dB below the
song's loudest semitones (its 99.5th percentile, $`P_{\text{top}}`$) to them,
$`\operatorname{clip}\bigl((P - P_{\text{top}} + 36) / 36,\; 0,\; 1\bigr)`$, or the **notes** through
a square root, $`\sqrt{n}`$ divided by the song's 99.5th percentile of $`\sqrt{n}`$ (the root shows
quieter notes too). Both tops are song-wide (see *Excerpts*). The **register** is the per-frame
Register measure; the **bass** is the lowest semitone at least 0.3 of the strongest (scaled) note,
shown only while there are notes.

### Meter motion

Raw readings jump from frame to frame; a meter that followed them would be unreadable. Each meter
therefore moves like a physical needle (`Ballistics`): its displayed value $`v`$ approaches the
reading $`y`$ exponentially, at each redraw after $`\Delta t`$ seconds,

```math
v \leftarrow v + (y - v)\bigl(1 - e^{-\Delta t / \tau}\bigr),
\qquad
\tau = \begin{cases} \tau_{\uparrow} & \text{if } |y| > |v|, \\ \tau_{\downarrow} & \text{otherwise.} \end{cases}
```

A rising target is followed with a time constant $`\tau_\uparrow`$ of 10 ms and a falling one with
$`\tau_\downarrow`$ = 300 ms (250 ms for harmony); components, centred on zero, take 50 ms away from
zero and 150 ms back. Fast rise and slow fall make attacks visible and keep levels readable. Peaks
are marked and **held** for a second (0.6 s for harmony; components have no hold), then fall at 0.6
of the meter's range per second until they meet the value.

---

← [Sound states](sound-states.md) · [Contents](index.md) · [Across songs and state statistics](across-songs.md) →
