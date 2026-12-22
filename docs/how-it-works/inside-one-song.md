[How it works](index.md) › Inside one song

# Inside one song

A space describes every beat of a song by a point, and a song by the path its beats trace through
the space. That path holds the song's **form**: a verse that returns sounds like itself, a chorus
like itself, and a change of section is a change of sound. This page describes how 441Hz reads that
form from the coordinates alone, without any knowledge of the lyrics or the score: first by comparing
every moment of a song with every other (the *self-similarity matrix*), then by finding where the
sound changes (*novelty* and *sections*), by deciding which parts are the same section coming back
(*labelled structure*), and finally by measuring how much of the song comes back (*form measures*)
and whether it does so as loops or by staying in one sound (*recurrence plots*). The second half of
the page describes the views that follow a song in time: the per-frame analysis behind them, the Timelines of one or several songs and of a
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
k = \max\Bigl(4,\; 2 \Bigl\lfloor \tfrac12 \mathrm{round}(L / \Delta) \Bigr\rfloor\Bigr),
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
\exp\!\bigl(-d_{ij} / \varepsilon\bigr) & \text{if } |i - j| \ge 3 \text{ and } i, j \text{ are mutual } k\text{-nearest neighbours}, \\ 0 & \text{otherwise.}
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
\exp\!\Bigl( - \frac{\lVert \mathbf{x}_{i+1} - \mathbf{x}_i \rVert^2}{\mathrm{median}_j \lVert \mathbf{x}_{j+1} - \mathbf{x}_j \rVert^2} \Bigr),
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
spread, a sound that **stays**, or drifts slowly, for longer than a stretch counts as coming back
(the [recurrence plots](#recurrence-plots) below tell the two apart):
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

## Recurrence plots

`analysis/recurrence.py`; per song (or walk) in a space, computed when needed and not stored; shown
in the Song panel (its *Recurrence* view and line), as the Timelines tracks *Repeats* and *Stays*, as
three [song statistics](song-statistics.md#recurrence), and on a walk's beats in the Walks panel
([Walks read as songs](walks.md#walks-read-as-songs)).

The self-similarity matrix shows how alike every two beats are, in shades; *repetition* counts the
stretches that come back. Neither tells a **loop** from a sound that **stays**: a held chord is
alike to itself for as long as it lasts, so it lights a square of the matrix and counts as coming
back, as a riff played four times does. The theory of dynamical systems has a standard way to tell
the two apart. A song in a space is a **trajectory**, one point a beat; its **recurrence plot**
(Eckmann, Kamphorst & Ruelle 1987) marks the moments at which it comes back near where it was, and
**recurrence quantification analysis** (RQA; Zbilut & Webber 1992; Webber & Zbilut 1994; reviewed
by Marwan, Romano, Thiel & Kurths 2007) reads the plot's texture: a loop draws diagonal lines in it,
a held sound vertical ones. The choices below were made in two spikes, on the reference library
(161 songs) and on the development PC's (535 songs), and are argued in
[New ideas §12](../new-ideas/dynamical-systems.md).

### The plot

For a song's audible beats $`\mathbf{x}_1, \dots, \mathbf{x}_n`$ in order (silent beats left out),
with $`d_{ij} = \lVert \mathbf{x}_i - \mathbf{x}_j \rVert`$ the Euclidean distance on the space's
full coordinates, a threshold $`\varepsilon`$ and a **Theiler window** $`w`$,

```math
R_{ij} = [\, d_{ij} \le \varepsilon \,]\,[\, |i - j| \ge w \,] ,
```

with $`[\cdot]`$ 1 when the condition holds and 0 otherwise. $`R`$ is symmetric. Pairs closer in
time than $`w = 4`$ beats (`THEILER`) are never recurrent: a sound that simply continues is near
itself trivially, which says nothing about returning (Theiler 1986 introduced the window for the
same reason in dimension estimates).

**The threshold is chosen per song**, as the 5 % quantile (`RATE`) of $`d_{ij}`$ over the pairs
with $`|i - j| \ge w`$, so that 5 % of those pairs recur: the **recurrence rate**

```math
\mathrm{RR} = \frac{\sum_{i,j} R_{ij}}{|\{(i, j) : |i - j| \ge w\}|} = 0.05
```

is the same in every song, every plot has the same density, and the measures below read how the
recurrences are *arranged*, not how spread out the song is. A threshold fixed for the whole library
(the median of the songs' own, 1.23 in *all*) was tried too: its measures correlate with the per-song
ones at ρ 0.78–0.80 but depend on how varied a song's sound is, so the per-song threshold is used.
Because it adapts to each space's scale, the same parameters serve every space.

This plot is not the [recurrence matrix](#the-recurrence-matrix) of the labelled structure. That
one links each beat to its mutual nearest neighbours, with affinities, as the graph that spectral
clustering cuts into parts; this one is a plain threshold at a fixed rate, whose lines are counted.

A song is measured when it has at least **64** audible beats (`MIN_BEATS`; fewer give too few lines
to count) and at most **5 000** (`MAX_BEATS`). The whole matrix is kept, not a coarser one of pooled
beats, so that lengths stay in beats; its distances are float32, about 100 MB for 5 000 beats. The
longest of the development PC's 535 songs has 3 934 audible beats.

### Lines: repeats and stays

A **diagonal line** of length $`l`$ is a maximal run $`R_{i+m,\, j+m} = 1`$ for
$`m = 0, \dots, l - 1`$, with $`j > i`$ (the upper triangle; the lower one mirrors it): a passage of
$`l`$ beats that sounds again, beat by beat, $`j - i`$ beats later. A **vertical line** of length
$`v`$ is a maximal run $`R_{i+m,\, j} = 1`$, $`m = 0, \dots, v - 1`$: $`v`$ consecutive beats all
near one beat $`j`$, a stretch that stays in a sound heard elsewhere. Lines count from
$`l_{\min} = v_{\min} = 4`$ beats (`LMIN`, a bar of 4/4). With $`P(l)`$ the number of diagonal
lines of length $`l`$ in the upper triangle and $`P(v)`$ the number of vertical lines of length
$`v`$ in the whole matrix, the classical measures are

```math
\mathrm{DET} = \frac{\sum_{l \ge 4} l\, P(l)}{\tfrac12 \sum_{i,j} R_{ij}}, \qquad
L = \frac{\sum_{l \ge 4} l\, P(l)}{\sum_{l \ge 4} P(l)}, \qquad
\mathrm{LAM} = \frac{\sum_{v \ge 4} v\, P(v)}{\sum_{i,j} R_{ij}} :
```

the **determinism**, the share of the recurrences that lie on diagonal lines; the **mean diagonal
length**, how long a repeat stays a repeat before the two passages part; and the **laminarity**, the
share on vertical lines. A loop draws short parallel diagonals, one at each multiple of its period
(high DET, low LAM); music that never comes back draws scattered points (both low). A held sound
draws a **filled block**: its columns are vertical lines, but its diagonals are lines too, so DET
counts held sounds as determinism, and DET rises with LAM.

**REP.** A measure of loops alone keeps the recurrences on diagonal lines that are not also on a
vertical or a horizontal line. With $`\mathcal{D}`$ the recurrent points of the upper triangle on
diagonal lines of at least 4 beats, and $`\mathcal{V}`$ those on vertical lines of at least 4 or on
horizontal ones (the vertical lines of $`R^\top`$),

```math
\mathrm{REP} = \frac{|\mathcal{D} \setminus \mathcal{V}|}{\tfrac12 \sum_{i,j} R_{ij}} ,
```

the share of the recurrences on diagonals outside blocks. On synthetic series
([New ideas §12.3.6](../new-ideas/dynamical-systems.md#1236-checks-on-a-second-library)):

| Series | DET | LAM | REP |
|---|---|---|---|
| a loop (16 states repeated, with noise) | 0.85 | 0.00 | 0.85 |
| five held sounds, per-song 5 % | 0.06 | 0.17 | 0.04 |
| five held sounds, a fixed $`\varepsilon`$ | 0.98 | 0.97 | 0.00 |
| a random walk (a slow drift) | 0.90 | 0.94 | 0.00 |
| noise | 0.00 | 0.01 | 0.00 |

DET calls held sounds and a drift deterministic; REP gives them nothing. On the development PC's
library DET and LAM correlate at ρ +0.45 while REP runs against LAM (−0.51), and the artist explains
more of REP than of DET ($`\eta^2`$ 0.47 against 0.39, as defined in
[Song statistics](song-statistics.md#which-statistics-say-what)). Songs whose DET is high but whose
REP is near 0 are held sounds: Orff's *Carmina Burana* 14 (DET 0.62, LAM 0.68, REP 0.03), Miles
Davis's *Yellow*, Holst's *Neptune*. So the program uses **REP** as *Repeats*, **LAM** as *Stays*
and **$`L`$** as *Repeat length*; DET is computed for the tests and these docs only.

**How REP and LAM split repetition.** The form measure *repetition* counts a stretch that comes back
and a stretch that stays alike. On ranks it follows REP and LAM with weights of the **same sign**:
0.85 and 0.51 ($`R^2`$ 0.55) on the development PC's library, 0.69 and 0.39 ($`R^2`$ 0.53) on the
reference library. Where repetition lumps loops and stays together, REP and LAM tell them apart.
$`L`$ is the mean over every diagonal line, as classically defined: it is independent of LAM
(ρ 0.01), whereas the mean over REP's lines alone is not (−0.21). It is the least reliable of the
three (the two halves of a song agree on it at ρ 0.31–0.43, depending on the space; REP's at 0.70
in *all*), being a mean over a song's few long lines, but it shows a song walk's copied returns
best ([Walks read as songs](walks.md#walks-read-as-songs)).

**Computing the lines.** The run lengths come from one vectorised pass, with no loop over lines: the
matrix is padded with a gap after every column, flattened, and the starts and ends of its runs found
from the differences of consecutive cells, each cell then given its run's length. Vertical lines run
along the columns of $`R`$; diagonal lines along the columns of the upper triangle **sheared** by a
strided view, $`S_{ik} = R_{i,\, i+k}`$, whose column $`k`$ is the diagonal at lag $`k`$.

### The repeat period

The **recurrence rate by lag** is the share of the pairs of beats $`\tau`$ apart that recur,

```math
\mathrm{RR}(\tau) = \frac{1}{n - \tau} \sum_{i=1}^{n-\tau} R_{i,\, i+\tau} ,
```

an autocorrelation of the trajectory read through its recurrence plot. A loop of $`p`$ beats makes
it peak at $`p`$ and its multiples. Each lag's **prominence** is its excess over the running median
of the 17 lags around it (`PERIOD_MEDIAN`),

```math
e(\tau) = \mathrm{RR}(\tau) - \mathrm{median}\{\mathrm{RR}(\tau') : |\tau' - \tau| \le 8,\ \tau' \ge 4\} ,
```

and the **repeat period** is the most prominent lag, $`\tau^* = \arg\max e(\tau)`$ over
$`4 \le \tau \le \min(128, n/3)`$, or none if no lag stands above its median. A loop recurs equally
at every multiple of its period, and the plain maximum may land on one of them (an 8-beat loop
recurs at 8, 16, 24… beats). So, as pitch trackers avoid octave errors, the shortest **divisor**
$`d \ge 4`$ of $`\tau^*`$ whose prominence is at least 0.9 times as high (`FUNDAMENTAL`),
$`e(d) \ge 0.9\, e(\tau^*)`$, is the period instead. On drifting synthetic loops of 8 and 16 beats
it finds the period in 30 runs of 30, where the plain maximum slipped to 32 or 48 beats in 3 of the
16-beat ones; on the reference library it moves 5 of 161 songs to a shorter period.

**The bar shows.** Over the development PC's library the median $`\mathrm{RR}(\tau)`$ peaks at the
multiples of four: 0.171 at 4 beats, 0.160 at 8, 0.143 at 16, 0.103 at 32, against 0.06–0.10 at
the lags between. 73 % of the songs' periods are multiples of 4, and the commonest are 16 beats
(116 songs), 8 (78) and 32 (52), in *all*; the reference library's classical, ambient and jazz
pieces return at the bar more often (4 beats for 44 songs, 8 for 19, 16 for 16). The period reads as
music: Talking Heads' *Once in a Lifetime* 8 beats, The Black Keys' *Money Maker* 16, *Bohemian
Rhapsody* 32. But a song's two halves give the same period (±1 beat) for only 44 % of the songs, or
one a multiple of the other for 64 %: it is a **reading** of one song, shown in the Song panel, not
a statistic. Its peak's strength relative to the mean rate (the *periodicity*) is the most
reliable measure of the spikes (halves ρ 0.76, artist $`\eta^2`$ 0.52), but REP and LAM explain most
of it ($`R^2`$ 0.65 on ranks), so it is left out.

### The longest return

The longest diagonal line points at the longest passage the song plays again, but it is often a
**vamp**, a riff repeated bar after bar: such a line at a short lag overlaps its own copy (*Light My
Fire*: 73 beats copied 2 s later, the organ solo's riff). The **longest return** therefore takes,
on each diagonal at lag $`\tau`$, the runs of REP's points (on diagonal lines of at least 4 beats,
off the blocks) and counts each only up to its lag, $`\min(\text{run}, \tau)`$: the part of the
passage before its copy begins. The longest such count is the return, with the beats where its two
copies start. On the development PC's library it is 6 / 12 / 24 beats (10th / median / 90th
percentile), its two copies 5 / 31 / 144 s apart: *Money Maker* brings back 47 beats of 0:46 at
1:41, The Black Keys' *Gold On The Ceiling* 62 beats of 0:50 at 1:57, Summoning's *Dor Daedeloth*
its opening 70 beats at 3:53, and *Light My Fire* now 28 beats of 1:52 at 2:22. As a statistic it
adds nothing (ρ 0.65 with $`L`$ and 0.64 with REP); as a pointer it finds passages worth playing.

### Along the song

The measures over the whole song say how much it returns and stays; the **windowed** measures say
where. REP and LAM are computed over 64-beat windows (`WINDOW`) of the song's plot, one starting
every 4 beats (`WINDOW_STEP`; the last window ends at the song's last beat), each window the square
$`R_{s..s+63,\; s..s+63}`$ of the whole song's plot, at the song's own threshold. Each value is
placed at its window's centre and interpolated linearly to every beat; silent beats have none. A
5 000-beat song's windows take 0.31 s of one core (1 500 beats: 0.11 s). These are the Timelines
tracks **Repeats** and **Stays**, drawn on a fixed 0–1 scale so the two compare: they follow a
song's sections (as in *Bohemian Rhapsody*), and a walk lingering in one region.

### In the Song panel

The Song panel's matrix offers **Self-similarity** or **Recurrence**. The recurrence view draws the
song's plot on the same time grid, each recurrent point in the form strip's colour of the part its
column's beat belongs to (white for a beat in no part, silent beats empty): a loop shows as a
lattice of short diagonals in one colour, held chords as stripes, a part's return as a diagonal in
its colour. The plot is read with the [chord options](portraits.md#parts-and-repeats) the
portrait uses (M33): it is drawn at their threshold, the recurrences they drop as held sounds are
grey, and the returns they find, the portrait's chords, are outlined in light blue on both sides of
the main diagonal, the longest dashed white (hovering one names it). The panel's line adds the song's measures and its repeat period, marked *fixed* (they are song
statistics, compared across songs, and do not follow the options), and its longest return
("repeats 0.22 · stays 0.00 · repeat length 9.9 beats · repeats every 16 beats · longest return: 31
beats at 1:23 come back at 1:38", from The Lemon Twigs' *The One*), whose two times play from
there. The longest return is the longest band the options find (with *Show: Off*, M28's fixed rule
below). On the development PC's library (every fifth song, 107) it grows from 13 beats at the median
song under the fixed rule (5–24) to 32 under the options' defaults (12–65), longer in 97 % of songs:
The Black Keys' *Run Right Back*, which holds its chords, from 13 beats to 144. The returns outlined
cover 68 % of the median song's beats (29–83 %), against 18 % under the fixed rule. In a context
space the plot and its returns are the space's own (sections coming back), and the line says where
the portrait's chords are measured. The song is measured when it is focused, in 0.07–0.08 s on the reference library, up to about
1.4 s for a 5 000-beat song.

### On the library

In *all*, 10th / median / 90th percentiles over the songs, and the artist's share of the variation
($`\eta^2`$ on ranks, over the development PC's 26 artists with at least 8 songs):

| Measure | Reference library (161 songs) | Development PC's (535 songs) | Artist $`\eta^2`$ |
|---|---|---|---|
| REP (*Repeats*) | 0.02 / 0.05 / 0.12 | 0.02 / 0.06 / 0.15 | 0.47 |
| LAM (*Stays*) | 0.05 / 0.19 / 0.39 | 0.02 / 0.12 / 0.32 | 0.31 |
| $`L`$ (*Repeat length*, beats) | 4.7 / 5.4 / 6.9 | 4.7 / 5.5 / 6.9 | 0.31 |
| DET | 0.05 / 0.13 / 0.28 | 0.04 / 0.12 / 0.25 | 0.39 |

The extremes sort songs as they sound. **Loops**: The Doors' *L'america* (REP 0.49), Bob Dylan's
*Sarah Jane* and Summoning's *Soul Wandering* (0.39), *Money Maker* (0.35), *Once in a Lifetime*
(0.30); on the reference library *The One* (0.22, LAM 0.00) and Aindulmedir's *Hidden Pillars*. By
artist (medians), Pixies (0.15), The Doors (0.10) and Talking Heads (0.08) loop most; Art Tatum,
Henry Purcell and Queen least (0.01). **Stays**: Purcell's anthems, sustained choral chords whose
repetition is 0.00 (*O, I'm sick of life*, *A double verse in G*), Orff's and Holst's held
orchestral sounds. **Neither**: Wes Montgomery's trio (*The Breeze And I*, *Days Of Wine And
Roses*). On the reference library REP and LAM correlate at ρ −0.19.

**In each space.** The measures work in whichever space they are given, with the same parameters.
On the development PC's library ([New ideas §12.3.7](../new-ideas/dynamical-systems.md#1237-other-spaces-and-other-measures);
reliability is the agreement, Spearman ρ, between the measures of a song's two halves):

| Space | REP: halves ρ | $`\eta^2`$ | ρ with *all* | LAM: halves ρ | $`\eta^2`$ | ρ with *all* |
|---|---|---|---|---|---|---|
| all | **0.70** | 0.47 | 1 | 0.66 | 0.31 | 1 |
| dynamics | 0.50 | 0.45 | 0.59 | 0.51 | 0.27 | 0.65 |
| harmony | 0.61 | 0.33 | 0.78 | **0.70** | 0.29 | 0.78 |
| modulation | 0.54 | 0.44 | 0.59 | 0.56 | 0.27 | 0.56 |
| percussion | 0.56 | **0.48** | 0.60 | 0.61 | **0.35** | 0.65 |
| pitch | 0.59 | 0.42 | 0.86 | 0.60 | 0.30 | 0.85 |
| spectrum | 0.58 | 0.43 | 0.74 | 0.59 | 0.29 | 0.62 |
| timbre | 0.59 | 0.39 | 0.72 | 0.60 | 0.35 | 0.66 |

*All* is the most reliable for REP and follows the notes (*harmony* and *pitch*) more than the sound.
Each space reads its own aspect: in *harmony*, REP finds chord loops (*Money Maker*, Dorothy Ashby's
*Just Had To Tell Somebody*, 0.28) and LAM held harmony (*Carmina Burana* 14, 0.74; Purcell's *Thou
knowest, Lord*, 0.63); in *percussion*, REP finds groove loops (*Soul Wandering* 0.30, Meshuggah's
*Obsidian*), and Art Tatum's solo piano has none.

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
($`W = \max(2, \mathrm{round}(43 \times \text{beat seconds}))`$):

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

Four tracks are computed from the coordinates rather than read from the features. **Speed** is the
distance between consecutive coordinates divided by the time between them,

```math
v_i = \frac{\lVert \mathbf{x}_i - \mathbf{x}_{i-1} \rVert}{\max(t_i - t_{i-1},\; 1\,\text{ms})},
```

(the first value repeats the second), so a sudden change of sound is a peak. **Novelty** is the
curve described above, per beat, with a fixed 10 s kernel. **Repeats** and **Stays** are the
windowed REP and LAM of the [recurrence plot](#along-the-song), per beat. **Smoothing** is a moving average over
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

Novelty (the 10 s checkerboard over the walk's self-similarity), speed, and the windowed Repeats and
Stays (the recurrence plot of the walk's audible beats in play order) are computed on the walk's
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
sound is now, its spectrum, its chroma on the circle of fifths or the chromatic circle, the notes
sounding, the bass, the timbre of the sound and of its drums, the groove, the modulation, and where
it lies in the space. Every measure of more than one number has a meter of its own, drawn in the form
that suits it; the scalar measures share the *Levels*. Each meter is a dock panel of its own
(`MeterPanel` in `gui/meters_panel.py`), but one object (`Meters`) reads the song for all of them:
it follows the song's per-frame analysis while any meter panel is shown, takes one reading per
redraw and hands each shown meter its part, so the song is read once however many meters are shown
(a meter behind another's tab is not drawn).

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
  $`\mathrm{clip}\bigl((L + 60) / 90,\; 0,\; 1\bigr)`$, on a fixed absolute scale.
- **Components** are standardised by the selection, $`(c_k - m_k) / s_k`$, with $`m_k`$ and
  $`s_k`$ the mean and standard deviation of component $`k`$ over its non-silent segments, and
  shown over ±3. The frame's $`c_k`$ comes from placing its values in the space with the space's
  fitted model. A [context space](sound-states.md#context-spaces) has none: its coordinates are
  the shares of the states around each beat, which one frame's sound cannot give, so there
  $`c_k`$ is the playing beat's stored coordinate, and the meters move once a beat.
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
$`\mathrm{clip}\bigl((P - P_{\text{top}} + 36) / 36,\; 0,\; 1\bigr)`$, or the **notes** through
a square root, $`\sqrt{n}`$ divided by the song's 99.5th percentile of $`\sqrt{n}`$ (the root shows
quieter notes too). Both tops are song-wide (see *Excerpts*). The **register** is the per-frame
Register measure; the **bass** is the lowest semitone at least 0.3 of the strongest (scaled) note,
shown only while there are notes.

The **chromatic circle** places the twelve pitch classes in order of pitch, C at the top and each
semitone 30° further clockwise, coloured as on the circle of fifths. It draws, on the rim, the
polygon of the pitch classes at least half as strong as the strongest (`chord_shape`; when the
strongest fills at least 15 % of the meter). On this circle transposing a chord turns its polygon
without changing it, so a chord's kind is its shape: a major triad, pitch classes $`\{r, r + 4,
r + 7\}`$, is always the same triangle, a minor triad its mirror image, a diminished seventh a square,
an augmented triad an equilateral triangle, a whole-tone scale a hexagon. The circle of fifths, which
the same pitch classes visit in the order $`7m \bmod 12`$, shows instead how near in key they are.

The **bass** meter reads the Bass measure: the notes below C3 folded into one octave, as shares of
all the notes sounding (`pitch.bass_classes`), so it says both which pitch classes the bass plays and
how much bass there is (their sum, printed above the meter). It is full at a share of 0.6 in one pitch
class (`BASS_FULL`): on the reference library (85 742 audible beats) the strongest bass pitch class
is a median 20 % of the notes and 52 % at the 95th percentile.

The **timbre** meter shows what the timbre measures encode. The MFCCs $`c_0, \dots, c_{K-1}`$ of a
frame are the orthonormal type-II discrete cosine transform of its log-mel spectrum $`L_m`$
($`M = 64`$ bands, in dB), and the timbre measures drop $`c_0`$, which is the level. Inverting the
transform with $`c_0 = 0`$ and the coefficients beyond $`K`$ at zero gives the spectrum's **outline**
about its mean level (`timbre_envelope`),

```math
E_m = \sqrt{\tfrac{2}{M}} \sum_{k=1}^{K-1} c_k \cos\Bigl(\frac{\pi k (2m + 1)}{2M}\Bigr), \qquad m = 0, \dots, M - 1,
```

the mel spectrum smoothed across frequency, its fine detail (the separate partials) removed. With
$`K = 20`$ for the whole sound it follows $`L_m - \bar L`$ at a correlation of 0.98 on the reference
library; the percussive part's 13 coefficients give the drums' outline. Both are drawn on a fixed
scale of ±40 dB (`TIMBRE_DB`), where the library's 1st and 99th percentiles lie at −39 and +39 dB
(the percussive part's at −36 and +35). A bright sound rises to the right, a dark one falls; humps are
resonances and formants.

The **groove** meter is the song's [rhythm wheel](portraits.md#rhythm-wheels) for one group of
beats, per beat as stored with the space: $`8L`$ places round the circle, each as long as the
strength $`s_{b,k}`$ of the hits there. Each place shows the beat that last filled it
(`groove_targets`): with the playhead in beat $`b_0`$ at place $`q_0`$ of its group and step $`k_0`$
of the beat, place $`(q, k)`$ shows beat

```math
b(q, k) = \begin{cases} b_0 - (q_0 - q) & \text{if } q < q_0 \text{ or } (q = q_0 \text{ and } k \le k_0), \\ b_0 - (q_0 - q) - L & \text{otherwise,} \end{cases}
```

so the group is filled in as the hand passes. Each place is drawn centred on its angle, a beat's first
on the beat's number, so $`k_0`$ is the step nearest the hand, $`\lfloor 8f + \tfrac12 \rfloor`$ with
$`f`$ the share of the beat gone by; from the last sixteenth of a beat on it is the next beat's first
step. That is also when its hit sounds: the beats' boundaries lie about a sixteenth of a beat after it
([Rhythm wheels](portraits.md#rhythm-wheels)). Over the bars, the song's
groove signature (the mean of $`s`$ at each place) is drawn as a faint outline.

The **modulation** meter is the modulation spectrum (6 frequency bands × 5 rates, the log₁₀ power of
the modulation depth; see [the modulation spectrum](analysis.md#the-modulation-spectrum)) as a heat
grid, mapped linearly from −3.0 to −0.4 (`MOD_RANGE`), the library's 5th and 99th percentiles.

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
$`\tau_\downarrow`$ = 300 ms (250 ms for harmony and bass); components, centred on zero, take 50 ms away from
zero and 150 ms back; the timbre outlines rise in 30 ms and fall in 200 ms, the groove's places in
20 and 250 ms, the modulation's cells in 50 and 300 ms. Fast rise and slow fall make attacks visible
and keep levels readable. Peaks are marked and **held** for a second (0.6 s for harmony and bass;
components, timbre, groove and modulation have no hold), then fall at 0.6 of the meter's range per
second until they meet the value.

---

← [Sound states](sound-states.md) · [Contents](index.md) · [Across songs and state statistics](across-songs.md) →
