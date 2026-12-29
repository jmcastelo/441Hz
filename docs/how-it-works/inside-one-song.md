[How it works](index.md) › Inside one song

# Inside one song

A space describes every beat of a song by a point, and a song by the path its beats trace through
the space. That path holds the song's **form**: a verse that returns sounds like itself, a chorus
like itself, and a change of section is a change of sound. This page describes how 441Hz reads that
form from the sound alone, without any knowledge of the lyrics or the score: first by comparing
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

The sections above are boundaries only: they say where the sound changes, not *what* comes after. A song's
form also says which parts are **the same section coming back**, as in A B A B C B (verse, chorus,
verse, chorus, bridge, chorus). So there are two questions: where does a section begin, and which sections
are alike?

Musicians answer the first with a strong rule: a section begins on the first beat of a bar. In 20 Beatles songs
with published annotations, 90 % of the sections do, at the first beats 441Hz finds
([Where the bar starts](portraits.md#rhythm-wheels)). So only those beats are asked, and the question becomes: *does a
section begin at this bar?*

### The clues

No single sign answers it: a chorus may enter with louder drums, with new chords, or with neither. As for the bars,
several **clues** are weighed together. They are read from what every space stores of a beat: its shares of
the 12 pitch classes, its percussive measures (23) and its scalar measures (loudness, brightness, density of
onsets…), each standardised over the song.

- **How much the music changes there.** For the harmony, the drums and the scalar measures, with $`\mathbf{v}_b`$ the
  values at beat $`b`$, the distance between the mean of the $`k`$ beats from $`b`$ on and that of the $`k`$ before,

  $`\displaystyle c_k(b) = \Bigl\lVert \frac{1}{k} \sum_{i=0}^{k-1} \mathbf{v}_{b+i} - \frac{1}{k} \sum_{i=1}^{k} \mathbf{v}_{b-i} \Bigr\rVert, \qquad k = 4, 8, 16, 32,`$

  and the same for the loudness alone, with $`k = 1, 4, 8, 16`$. A short span catches a sudden entry, a long one a
  change of scene.
- **Where the returns begin and end.** A verse that comes back 100 beats later does so from its first beat to its last.
  Where the set of returns changes, a section has probably begun. The next two headings say how this is read.

That makes 20 clues. Each is standardised over the song (less its median, over its spread, clipped at ±4).

### The recurrence matrix

Each beat is linked to the beats elsewhere in the song that sound most like it. With $`d_{ij}`$ the distance between
beats $`i`$ and $`j`$ in all the values above, side by side, the three kinds weighing the same, the **recurrence matrix** (as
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

### Where the returns change

A passage that returns $`\ell`$ beats later links beat $`i`$ with $`i + \ell`$, $`i + 1`$ with $`i + 1 + \ell`$, and so on. Written
by beat and **lag**, $`L_{i,\ell} = R_{i,\,(i + \ell) \bmod n}`$, it is a straight stripe at the height $`\ell`$, as long as the
passage. Serrà et al. (2014) noticed that a section's edges are then the places where the whole column of stripes
changes at once. The matrix is smoothed, over about $`k`$ beats in time and 1.5 in lag (a Gaussian), and each column compared with
another across the beat:

```math
r_k(b) = \lVert \tilde L_{b + k,\,\cdot} - \tilde L_{b - k,\,\cdot} \rVert, \qquad k = 2, 4, 8 .
```

A fourth clue is $`r_2`$ of the matrix **sharpened along its diagonals**: following Müller & Kurth
(2006), $`R`$ is averaged along them over 15 beats with a Hann window, so that isolated links fade and those of a
repeated passage reinforce each other. (It is `librosa.segment.path_enhance`'s filter of slope 1. Its other
slopes allow for a repeat at another tempo, which the beats have already absorbed.)

The returns are the most telling clues. Without them the boundaries found agree with the annotated
ones at F 0.42 instead of 0.52, and the letters are no better than those of the method used before.

### From clues to sections

At the first beat of bar $`j`$, each clue $`x_{c,j}`$ counts twice: as it is, and less the mean of the two bars beside it,
since a section begins where a bar **stands out**. Weighed together they give a probability,

```math
p_j = \sigma\Bigl( w_0 + \sum_c w_c\, x_{c,j} + \sum_c w'_c \bigl( x_{c,j} - \tfrac12 (x_{c,j-1} + x_{c,j+1}) \bigr) \Bigr), \qquad \sigma(z) = \frac{1}{1 + e^{-z}} .
```

The 41 weights are a logistic regression fitted once to the 20 annotated Beatles songs (Mauch et al. 2009) and written in the code.
Sections are then taken from the likeliest down, as long as $`p_j \ge 0.2`$, leaving at least **4 bars** between two of
them (2 in groups of 10 or 14 beats, which are two bars or more) and 2 bars at either end of the song.
Songs under **24** beats are one part. Expected lengths (8 bars, 16…) were tried as a further clue and did not help.

### Which sections are alike

Three distances are measured between every two sections:

- of their **sound**: between the means of all their values;
- of their **drums**: between the means of their percussive measures;
- of their **harmony**: the two are laid side by side, beat against beat, for up to 64 beats, and the distance is 1 less the mean cosine
  of their pitch classes (less the song's mean), at the best of the shifts by 4 beats. Two sections with the same chords in
  another order are then different, as they should be.

Each says something. For two annotated sections, one with the same letter is nearer than one with another in 91 %
(sound), 87 % (drums) and 93 % (harmony) of cases. Each is divided by its typical value
(0.148, 0.605, 0.934) and the three are averaged into $`D_{PQ}`$. For two neighbours, $`0.25\,p`$ is added, with $`p`$ the
probability of the boundary between them: a clear boundary is itself a sign that its sides differ.

Sections are then joined from the nearest up, by average linkage (Sokal & Michener 1958), as long as they are nearer than

```math
\theta = 0.9 \, \Bigl( \tfrac12 + \tfrac12 \, \mathrm{median}_{P \ne Q} \, D_{PQ} \Bigr).
```

Half of the limit is the same for all songs and half follows the song's own median distance. With a fixed limit, a song that
keeps one sound throughout had one letter; with one wholly its own, every song would be split whether it changes or not. The groups are
lettered by first appearance, so the first part is always A, and neighbours with the same letter are one
part. There may be as many letters as the song needs (26 at most; past the eighth, colours come round again, in 3 % of songs).

### Phrases

A section is not the smallest unit one hears. A verse is sung in lines, and a listener asked where something begins often answers "a new
phrase, but not a section": of the 60 starts judged by ear below, 29 times. The portrait's [inner ring](portraits.md#parts-and-repeats)
shows these phrases.

They are in the same evidence. Within a song, the log-odds $`z_j = \ln \frac{p_j}{1 - p_j}`$ of the bars follow a rhythm of their own: their
autocorrelation is positive at **4** bars (0.14), 8 (0.11), 12 (0.08) and 16 (0.09), and negative at 3, 5 and 7 (medians over the 343 songs
with clear bars of 4 beats). One bar says little, so again the whole is asked. A section of $`n`$ bars is divided into phrases of
$`L_1, L_2, \dots`$ bars, beginning at the bars $`j_1, j_2, \dots`$ after its first, so as to maximise

```math
\sum_i \ln \pi(L_i) + \sum_i z^*_{j_i} ,
```

with $`z^*`$ the log-odds standardised over the song and $`\pi(L)`$ the chance of a phrase of $`L`$ bars. Dynamic programming finds the best division. The chances
were learnt from the library itself, without any annotation (expectation–maximisation: divide with the chances so far, count
the lengths, repeat; a hidden semi-Markov model):

| Bars | 1–2 | 3 | 4 | 5 | 6 | 7–8 |
|---|---|---|---|---|---|---|
| $`\pi`$ | 0.002 | 0.19 | **0.62** | 0.10 | 0.075 | 0.009 |

Lengths under 3 bars are held down on purpose: left free, the division settles on pairs of bars, which are there, but are too short to be
phrases. (Bars of 10 or 14 beats count as two.) With the bars of each section shuffled, 4 gets 0.46 instead of 0.62, so the evidence does say
something; but the preference for 4 weighs a good deal, and where nothing stands out phrases of 4 bars are simply counted from the section's
start. Two sections with the same letter are divided at the same places more often than two others (agreement F 0.47 against 0.39).

A song has **31** phrases (median; 10th to 90th percentile 16–60), 3 in a part. A section always begins a phrase, also where its neighbour
has the same letter and they are drawn as one part. The boundaries inside sections have **not** been judged by ear yet.

### One form for every space

Nothing here is a space's own: the pitch classes, drums and scalar measures are the same in *timbre* as in *harmony*. So
**a song has one form, the same in every space**. (Before M40 each space cut the song by its own coordinates.)
Clues from the coordinates of *all* were compared, and were no better: F 0.55 against 0.52 for the boundaries, and
0.65 against 0.66 for the letters.

The parts are stored with each space as one number per beat, the letter of its part (`Embedding.parts`,
A = 0), and read back as the runs of equal letters; the phrases as their number in the song (`Embedding.phrases`). The space's description records how its forms were
made (`"forms": 3`): a space with older ones gets them again at start-up, in the background, or from Update library
(`Project.add_forms`), without being refitted. A song takes about 0.05 s of one core; the
542 songs of the development PC's library take 7 s on six threads, once for all the spaces done in the same session. When a space is fitted
again after an update, the forms it holds are taken over, so that only those of new songs have to be found.

### How good is it

Against the annotated Beatles songs, each judged by weights fitted to the other 19. A boundary is
right within the time given, F is the harmonic mean of the share found and the share right, and *letters* is the F of the pairs
of beats that share a letter:

| | Boundaries, F within 0.5 s | within 3 s | Letters, F |
|---|---|---|---|
| Spectral clustering of the coordinates (before M40) | 0.10 | 0.31 | 0.60 |
| **Clues at the bars' first beats** | **0.37** | **0.46** | **0.69** |
| …with every bar moved by 1 to 3 beats | 0.01–0.16 | 0.35–0.40 | 0.62–0.65 |

The last line is what happens in a song whose bars are not found (3 in 10): the sections begin a beat or two off, but the
form is still better than before. (The settings were chosen on these songs too, so expect a little less elsewhere.)

*By ear*, on 12 songs by other artists, 60 clips each with a click where a section was thought to begin: at 21 a section
did begin, at 29 a new phrase, at 4 it began close by, and at 6 nothing did. The method as built keeps a boundary at 14 of the 21
and at 11 of the 29; the one before had one at 6 and at 2.

*On the library* (542 songs, *all*): **7** parts a song (10th to 90th percentile 3–13) and **4** letters (3–7), parts of a median **44**
beats, about 20 s (16–169 beats), **1.7** parts a minute. A letter comes back in 83 % of the songs (71 % before), and 40 % of the parts between
the first and the last take a multiple of 4 bars (8 % before). *Bohemian Rhapsody* reads A B C B C D E C F A: the choir (A),
the ballad (C, with B its link), the opera from 3:06 (D, E), the rock, and the sound of the beginning back at the end.

*Where it fails.* Sections that differ by the tune alone keep one letter: nothing here follows the voice (the [separated parts](parts.md) do, but the form does not read them yet). *Burning Down the House*
has its verses and choruses in one long B, over one groove. Music that moves in
phrases more than in sections (Kala Ramnath's *Lingashtakam*, 20 parts) is cut all the same.

## Form measures

`analysis/form.py`; per song in a space, computed with its parts and stored with it
(`Embedding.form`); shown in the Song panel's line, and in the Map as a perspective item and as
statistics ([Songs as points](songs-as-points.md#form)).

New ideas proposed measuring how a song is *built* (§7). Most of the obvious candidates turned out
to say nothing on the library (M23's spike, 161 songs, with the parts of that time): the number of labels used was always 3; the
share of a song in parts that come back saturated at a median 0.98; and a share of 16-beat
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
changes section. Median **1.7** (10th percentile 0.9, 90th 2.9; 542 songs).

The three are nearly independent of one another (Spearman $`|\rho| \le 0.09`$ between every two, on 542 songs),
and they are new information: a ridge regression (5-fold cross-validated) from 73 numbers describing
the song's sound (the mean and spread of its beats on the 16 components, the median and 10–90 %
range of each scalar measure, and its length) predicts them with $`R^2`$ of 0.28 (repetition),
0.59 (sounds used) and 0.08 (parts a minute): the first and the last describe how a song is built more than how it
sounds. The first two depend on the space, so all are stored with it, not with the song summaries.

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
one links each beat to its mutual nearest neighbours, with affinities, to see where the returns
change; this one is a plain threshold at a fixed rate, whose lines are counted.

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

The Song panel's matrix offers **Self-similarity**, **Recurrence** or, for separated songs, [**What comes
back**](#what-comes-back-of-each-part) of the tune or of each part. The recurrence view draws the
song's plot over the same time axes, each recurrent point in the form strip's colour of the part its
column's beat belongs to (white for a beat in no part, silent beats empty): a loop shows as a
lattice of short diagonals in one colour, held chords as stripes, a part's return as a diagonal in
its colour.

**Many beats, few points.** The plot has a cell for each pair of beats, and the picture seldom has
room for them: with 1 000 beats on 270 pixels, 14 pairs fall on each. To draw one of them and drop the
others, as was done at first, loses the thin diagonals, which are what one looks for: the theme at both ends
of *So What* almost vanished. To light a point if any of its pairs recurs keeps them, but floods a long song,
where a third of the points have such a pair by the mere number of them. So a point shows the **share** of its pairs that recur. With
$`B_i`$ the beats whose middle falls in column $`i`$ of the picture,

```math
s_{ij} = \frac{1}{|B_i|\,|B_j|} \sum_{a \in B_i} \sum_{b \in B_j} R_{ab} ,
\qquad
v_{ij} = \min\left(1,\ \frac{s_{ij}}{0.5}\right)^{0.6} ,
```

and the point is $`v_{ij}`$ of the way from the background to its colour. Half of the pairs give all of the
colour, and the exponent lifts what is faint: a single diagonal through a point of 4 × 4 pairs has a quarter
of them, and two thirds of the colour. The theme of *So What* then stands out as four squares, one near each
corner.

As 5 % of the pairs recur in every song, the mean share is nearly the same in all of them. The lift undoes a
little of that. Over the 680 songs of the development library, at 270 points a side, the mean brightness is

| | Shortest tenth of the songs | Longest tenth |
|---|---|---|
| Any pair lights its point | 0.05 | 0.36 |
| The share $`s`$, lifted: $`v`$, as drawn | 0.05 | 0.15 |

so a long song still looks somewhat fuller than a short one. The picture is to be read for *where* a song comes
back; for how much, there are the measures *Repeats* and *Stays*.

The picture has as many points as there are pixels, and is worked out anew after a zoom, up to 1 200 points for the
length of the song (`shares` in `analysis/recurrence.py`; `RecurrenceSquare` in `gui/song_squares.py`, drawn
[side by side](portraits.md#songs-side-by-side) as well).

The plot is read with the [chord options](portraits.md#parts-and-repeats) the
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

## What comes back of each part

`analysis/comes_back.py`; *What comes back* in the Song panel's matrix (`gui/song_matrix.py`) and for [songs side by side](portraits.md#songs-side-by-side), both drawn by `gui/song_squares.py`, and the song statistics *Tune comes back* and *Bass comes back*.

The recurrence plot asks where the whole sound returns. But a song hardly ever repeats itself as a whole. The bass goes round the same riff from beginning to end while the singer tells a story, and in a jazz record the theme comes back once, at the end, and the solos never do. With the song [separated into its parts](parts.md), the question can be put to each of them.

**A passage.** At each beat $`b`$, let $`\mathbf{x}(b)`$ be what a part plays: its [notes](parts.md#the-tune-and-the-bass-note) added up by pitch class (12 numbers), so that a tune an octave higher is the same tune; or, for the drums, [their hits](parts.md#the-hits-of-the-drums) (36 numbers). It is scaled to length 1 and the part's mean is taken away,

```math
\mathbf{f}(b) = \frac{\mathbf{x}(b)}{\max(\lVert \mathbf{x}(b) \rVert,\ q)} - \bar{\mathbf{f}} ,
```

with $`q`$ the length below which the softest fifth of its beats lie: those stay shorter, so that a note that dies away does not weigh as much as one that is played. Without the mean, two passages are not alike merely because both are in the key of the song. The passage $`\mathbf{p}(i)`$ is then the **8** beats from $`i`$ on, one after another in one long vector, and two of them are as alike as the cosine of their angle,

```math
s(i, j) = \frac{\mathbf{p}(i) \cdot \mathbf{p}(j)}{\lVert \mathbf{p}(i) \rVert \, \lVert \mathbf{p}(j) \rVert} .
```

**It comes back** if some passage that shares no beat with it is more alike than a limit $`\theta`$. How much a part comes back is the share of its passages that do:

```math
R = \frac{1}{|\mathcal{W}|} \, \Bigl| \bigl\{\, i \in \mathcal{W} : \max_{j \in \mathcal{W},\ |i - j| \ge 8} s(i, j) > \theta \,\bigr\} \Bigr| ,
```

where $`\mathcal{W}`$ are the passages in which the part plays for at least 6 of the 8 beats.

**The limit** was set by chance. In passages of *another* song nothing really comes back, so what is found there is found by chance, and it should be little. In 226 songs, each compared with itself and with another:

| | $`\theta`$ | Comes back in its own song | Found in another song |
|---|---|---|---|
| Bass | 0.7 | 77 % | 4 % |
| Voice | 0.7 | 48 % | 1 % |
| Drums, with the limit of notes | 0.7 | 27 % | 0.1 % |
| **Drums** | **0.5** | **66 %** | **2 %** |

Hits are never as alike as notes, since each falls a little early or late, now louder and now softer. With the limit of notes, 18 % of the drum machine of Goldfrapp's *Fly Me Away* came back; with its own, 91 % does.

**What it says.** Of the 680 songs of the development library, the medians of those that have each part, from what is repeated most to least:

| Bass | Drums | Acoustic guitar | Electric guitar | Voice | Piano | Saxophone | Trumpet |
|---|---|---|---|---|---|---|---|
| 82 % | 74 % | 66 % | 55 % | 47 % | 33 % | 26 % | 21 % |

So those who accompany repeat themselves and those who improvise do not. In *Lonely Boy* by The Black Keys 100 % of the bass comes back, and 0 % of Charlie Parker's saxophone in the second take of *Embraceable You*. Where people have marked the themes and the solos of 37 jazz records, the difference can be measured:

| | Comes back in the themes | Comes back in the solos |
|---|---|---|
| **Who leads** | 36 % | 8 % |
| The bass | 58 % | 47 % |

Whoever leads repeats the theme more than the solos in 33 of the 37. The bass hardly tells them apart, as it walks on under both.

**The tune** can be asked as well: what is compared are then the notes of [whoever leads](instruments.md#who-leads) at each beat, so that a theme that the trumpet begins and the saxophone takes over has come back. That, and the bass, are two [song statistics](song-statistics.md#recurrence). The tune is known for 676 of the 680 songs, whoever plays it, so it is also what compares best from song to song. Of three records of *Body and Soul*, 44 % of the tune comes back in Benny Goodman's, 4 % in Coleman Hawkins's, and nothing in the third, by Gene Norman's Just Jazz, where four soloists follow each other.

**The picture.** As in the recurrence plot, both axes are time, and a tune that is played again draws a diagonal. Each part shows in [its colour](instruments.md#a-colour-for-each), with the strength

```math
v = \operatorname{clip}\left( \frac{s / \theta - 0.36}{0.64},\ 0,\ 1 \right)^{1.3} ,
```

so that all that is above the limit has the full colour and what is somewhat below still shows faintly. If several parts are shown, a point has the mixture of the colours of those that repeat themselves there, weighted by $`v`$, and it is the brighter the more of those who play do: with $`n`$ of them, the colour is $`(\sum v / n)^{0.7}`$ of the way from the background. Where none of them plays the ground is darker. The tune is no part of its own, so it takes the colour of whoever leads at the moment across: where the trumpet's theme is taken up by the saxophone, the line is yellow on one side of the main diagonal and red on the other.

Each point of the picture stands for several passages, those that begin at a beat whose middle is in it, and shows the most alike of them. That would flood the recurrence plot, of which 5 % of all pairs are lit by definition, but not this one, as hardly any two passages pass the limit by chance. Drawn larger and then made smaller, thin diagonals such as those of *So What* were lost.

**Percussion** is asked only in songs that it leads somewhere, as a vibraphone does: else its notes mean nothing.

**Where it fails.**

- A low value does not always mean that something is made up. The voice of *Burning Down the House* comes back in 8 %: it is half spoken, and its notes are never quite the same.
- Nor does a high one mean that it is not. The bass of *So What* is improvised, and 85 % of it comes back, as it walks up and down the same few notes.
- A tune that returns in another key is another tune here.

**Cost.** Half of the songs take 12 ms, 99 in 100 less than 0.3 s and the longest, of 32 minutes, 0.6 s. Nothing is stored.

## The tune

`analysis/tune.py`; shown as the *Tune* track of Timelines and as the song statistic *Tune pitch*.

The **tune** is the line a listener would hum: one pitch at each beat, that of the voice or of the instrument that leads.
It is read from what is already stored for every beat, the [note estimates](analysis.md#pitch-across-octaves) and the energy
of each semitone, so no song is analysed again. For a song [separated into parts](parts.md) the Timelines read it from the **voice** instead, in the same way but with weights of its own, and are right much more often
([The tune and the bass note](parts.md#the-tune-and-the-bass-note)); and if its instruments are separated too, from whoever [leads](instruments.md#who-leads) at each beat, the singer or an instrument. Of an instrument whose notes a [network](notes.md) has read, the line is then [the highest of them](instruments.md#from-the-finer-notes). What follows is how it is read from the mix.

The obvious reading, the strongest note of each beat, often gives the accompaniment: a piano's chord can be louder than the
singer above it. So every semitone $`q`$ from D3 to D6, the range of most voices and leads, is weighed at every beat
$`t`$ by several clues together. Let $`n_t(q)`$ be the note's estimated strength, as a share of the song's level of notes,
with everything below 0.003 taken as equally faint; $`a_t(q) = \ln n_t(q)`$; and $`e_t(q)`$ the energy of the
semitone, in units of 20 dB. The **clues** are:

| Clue | Value | Weight |
|---|---|---|
| How strong the note is | $`a_t(q) - \max_r a_t(r)`$ | 1.40 |
| How much energy it has | $`e_t(q) - \max_r e_t(r)`$ | 2.92 |
| Energy a semitone below, above | $`e_t(q-1) - e_t(q)`$, $`e_t(q+1) - e_t(q)`$ | 1.89, 1.67 |
| Notes a semitone below, above | $`a_t(q-1)`$, $`a_t(q+1)`$ | 0.16, 0.24 |
| Its second partial, an octave up | $`e_t(q+12) - e_t(q)`$ | 1.22 |
| Its height $`h`$, in octaves from A♭4 | $`h(q)`$, $`h(q)^2`$ | 0.14, −0.91 |

(The strongest note is sought within the range, the strongest energy over all semitones.) The semitones on
each side are what tells a voice from a piano: a voice glides and trembles, so its energy spreads over the neighbours of
the note it sings, while a struck string stays on its own. The second partial asks for sound an octave above, which a
true fundamental has and an overtone mistaken for a note often lacks. The height keeps the line, gently, near the middle of the range.

With $`\mathbf{f}_t(q)`$ the nine clues and $`\mathbf{w}`$ their weights, the chance that the tune is on $`q`$ is that of a
**conditional logistic regression** (McFadden 1974), a choice of one among the semitones offered:

```math
p_t(q) = \frac{\exp\bigl(\mathbf{w} \cdot \mathbf{f}_t(q)\bigr)}{\sum_r \exp\bigl(\mathbf{w} \cdot \mathbf{f}_t(r)\bigr)} .
```

The weights were fitted once, to 110 songs sung by 19 amateur singers whose pitch is annotated (MIR-1K; Hsu & Jang
2010), each mixed with its accompaniment at three levels and each also transposed, so that the weights do not learn the range of
those singers.

A tune also moves mostly by small steps, so the beats are not judged one by one. The line is the path that maximises

```math
\sum_t \ln p_t(q_t) - c \sum_t \min\bigl(\max(|q_t - q_{t-1}| - 1,\, 0),\, 12\bigr) ,
```

found by dynamic programming (Viterbi 1967). A repeated note or a step of a semitone is free, a wider one costs $`c`$ for
each semitone more, and past an octave nothing further. Between beats $`c = 0.1`$, hardly a restraint; between frames,
where a tune rarely leaps from one instant to the next, $`c = 1`$. Where even the strongest note in the range is below
5 % of the song's level of notes there is no tune, and the line breaks: about a quarter of the beats of the reference
library.

**How good it is.** On annotated music that was not used to fit it, the line is within a semitone of the annotation on this
share of the beats with a tune:

| Music | The strongest note | The tune |
|---|---|---|
| Karaoke songs (MIR-1K, by singers left out of the fit; 12 729 beats) | 66 % | **73 %** |
| … the voice 5 dB below the accompaniment | 52 % | **61 %** |
| … as loud as it | 66 % | **74 %** |
| … 5 dB above it | 81 % | **83 %** |
| 32 public clips: pop, jazz, opera, synthesised (ADC2004, MIREX05) | 76 % | **78 %** |
| Real mixes: 136 pop and rock songs (MUSDB18; Rafii et al. 2017), where someone sings | 48 % | **58 %** |

It gains most where it is needed, with the voice under the accompaniment, and full mixes are the hardest: there the line is
right a little more often than not. (The shares are of the line before its breaks; in the real mixes 12 % of the sung beats, rap and
faint voices, fall in one.) Among the public clips, a synthesised voice
(96 %) and jazz (88 %) do best and opera sung by men worst (28 %; the strongest note 24 %). Tunes played by
synthesisers are the one kind where the strongest note does clearly better (85 % against 68 %), as they neither glide nor
tremble. How it was fitted and compared is in [New ideas §13.6](../new-ideas/instruments.md#136-spike-the-tune).

**What it does not know.** The line does not tell whether anyone sings. Where nobody does, it follows what is most like
a lead: a guitar solo, a violin, the top of a piano part. In a full mix it falls now and then to
the accompaniment, as in Queen's *Love Of My Life*, where it goes back and forth between the voice and the piano. It is a line
to look at beside the notes, not a transcription. In the *Tune* of a separated song most of this is gone: the line breaks where the voice stops, or passes to [the instrument that leads](instruments.md#the-tune-of-who-leads). The statistic *Tune pitch* reads the mix too, except in songs separated into their instruments, where it follows whoever leads. Voices under D3 are out of its range on purpose: a line allowed lower follows the bass and the
guitars more often than it finds a low voice.

**In Timelines** it is drawn as steps on an axis of note names, one step a beat, or one a frame (43 a second), where
glides and vibrato show. Smoothing averages the beats that have a tune and leaves the gaps where they are.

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

`analysis/timeline.py`, `gui/song_rows.py`, `gui/image_shape.py`; shown in *Timelines*, *One track, several songs*.

The Timelines panel draws any measure, component, image, state strip or picture of the band of several songs on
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
between its values, a state strip or the chords take the value in force at each point. The colours
of a curve's rows share one scale, from the 2nd to the 98th percentile of all the values shown.

The **images** (the spectrogram, the notes, harmony and the other tracks with many rows) are not resampled, as a grid of 1200 points would be too coarse as soon as one zooms in. Each song's image is made anew for the pixels it has on the screen. That raises two questions: what a pixel shows when many values fall in it, and which colour a value has.

*What a pixel shows.* A song of four minutes analysed per frame has some 10 000 moments of up to 128 rows, for about 1000 pixels by 50 in a stack of twelve songs. Taking one value of each group would drop short notes and thin lines at random, and they would flicker while one zooms. So a pixel shows the **mean** of what it covers. Let $`v_{bi}`$ be the value of row $`i`$ of $`R`$ at the beat or frame $`b`$, and $`B_j`$ the beats that begin within the pixel column $`j`$, or the one that sounds there if none begins. In an image $`m`$ pixels high, with $`m < R`$, the pixel $`(j, k)`$ is

```math
p_{jk} = \sum_{i=0}^{R-1} w_{ki} \, \frac{1}{\lvert B_j \rvert} \sum_{b \in B_j} v_{bi},
\qquad
w_{ki} = m \, \Bigl\lvert \Bigl[\tfrac{i}{R}, \tfrac{i+1}{R}\Bigr] \cap \Bigl[\tfrac{k}{m}, \tfrac{k+1}{m}\Bigr] \Bigr\rvert,
```

where $`w_{ki}`$ is the share of the pixel's height that row $`i`$ takes, so that the weights of a pixel add up to 1. Where there is room, a beat fills several pixels and a row several more, with sharp edges.

*Which colour a value has.* All the songs have one scale. A scale for each would make every song use all the colours, and hide that one is louder than another. The scale goes from the lowest to the highest of the ends that each song would have alone, its 2nd and 99.5th percentiles. The percentiles of all the values together would be simpler, but then a loud song among eleven quiet ones would be one flat patch of the brightest colour. As for one song, the spectrogram goes **70 dB** down from the bright end and the pitch energy **60 dB**, and the notes start at 0.

The names at the right are those of up to **7** rows for each song, at least **13** pixels apart: the C's among the notes, each band once in the modulation spectrum, any rows evenly spread in the others.

Reading and drawing twelve songs per beat takes some 40 ms, and six per frame 55 ms, once they are analysed (9 s for those six, which last 25 minutes). Moving along them takes 5–20 ms a step.

The **pictures of the band**, that is *Who plays*, the [river](parts.md#the-river-of-the-band) and its shares, [question and answer](parts.md#question-and-answer) and the [painted score](parts.md#the-painted-score), are not resampled either. On a grid their edges would be coarse and their names lost. Each knows its beats and draws itself in pixels for any size, so here only the beats move. Let the beats of a song begin at $`t_1, \dots, t_B`$ and the last one end at $`t_{B+1}`$. The picture is drawn with

```math
x_b = x(t_b), \qquad b = 1, \dots, B + 1,
```

in their place, where $`x`$ is the way from the song's time to the common axis: one of the three above. The notes of a score begin and end between beats, and move in proportion. Then:

- **Only the beats that have a place are drawn.** An aligned song may begin after the reference, or end before it, and a note that is cut there is drawn up to the cut. What was measured on the whole song stays so: the width that fills the height of a river, and whether two sides take clear turns.
- **Beats may have no length.** The alignment moves in whole beats, so where a song lingers and the reference does not, several of its beats fall on one moment. In 59 pairs of songs that have nothing to do with each other this happened to 11 % of the beats in the median pair, and to all of them in the worst. The softness of a river's edges is counted in beats of the median length, or of the mean if the median is none.
- **Each song has its own parts and instruments** in its row, as they are shown for one song, but without *The rest* where its instruments are there. One set of lanes for all would be thin and mostly empty. The colours and the order, from the drums at the foot to the voice, are the same in all, and a list beside the rows names those that are there.
- **One range of notes** for all the scores, from the lowest note of any to the highest, so that heights compare. In a low row only every second or third C is named, at least **12** pixels apart.

What a picture is made from is kept while the same songs and track are shown, so another axis or more smoothing does not read it again. Drawing twelve songs takes 15–20 ms, and moving the playhead over them less than 5 ms.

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

A walk that mixes the parts of several songs has no song to cut its values from; how it is shown is told in [its own page](mixed-walks.md#its-timeline).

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
beats (its [group](portraits.md#rhythm-wheels), chosen from the rhythm), per beat as stored with the space: $`8L`$ places round the circle, each as long as the
strength $`s_{b,k}`$ of the hits there. Each place shows the beat that last filled it
(`groove_targets`): with the playhead in beat $`b_0`$ at place $`q_0`$ of its group and step $`k_0`$
of the beat, place $`(q, k)`$ shows beat

```math
b(q, k) = \begin{cases} b_0 - (q_0 - q) & \text{if } q < q_0 \text{ or } (q = q_0 \text{ and } k \le k_0), \\ b_0 - (q_0 - q) - L & \text{otherwise,} \end{cases}
```

so the group is filled in as the hand passes. Each place is drawn centred on its angle, a beat's first
on the beat's number, so $`k_0`$ is the step nearest the hand, $`\lfloor 8f + \tfrac12 \rfloor`$ with
$`f`$ the share of the beat gone by; from the last sixteenth of a beat on it is the next beat's first
step. Over the bars, the song's groove signature (the mean of $`s`$ at each place) is drawn as a faint outline.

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

← [Sound states](sound-states.md) · [Contents](index.md) · [A song in four parts](parts.md) →
