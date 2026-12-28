[How it works](index.md) › Spaces, axes and layouts

# Spaces, axes and layouts

The analysis describes every segment of every song (a beat, usually) by a set of
[measures](analysis.md#measures): 257 numbers in all, from the 64 values of the spectral shape to
single numbers such as loudness. These numbers are what the program knows about a sound, but they
are not yet a place where sounds can be compared. They come in different units (decibels, octaves,
shares, cepstral coefficients), in blocks of very different sizes (from 1 to 84 columns), and many
of them say nearly the same thing (neighbouring mel bands rise and fall together). Measuring how
different two beats sound by the plain distance between their 257 numbers would let the largest
units and the largest blocks decide everything.

This page describes how the program turns the measures into a **space**: a coordinate system of
a few dimensions (16 by default) in which every beat is a point, distance means "sounding
different", and each axis is a direction along which the music of the selection varies most. It then
describes how three numbers per beat are chosen and scaled for the 3D view (the **display axes**),
and how **3D layouts** draw a whole space in three dimensions when three of its axes are not enough.

## Spaces

`embedding/model.py`, `embedding/measures.py`. A **space** is a principal component analysis
(PCA; Pearson 1901, Hotelling 1933; Jolliffe 2002 for a textbook account) of a chosen set of
measures, made after the measures have been put on a common footing. Four steps lead from the
measures to the coordinates: the columns are gathered, standardised, weighted by block, and
projected on their principal components.

### Columns and standardisation

The columns of all the chosen measures are first concatenated, in the registry's order, into one
row per segment. For the *all* space this gives

```math
\underbrace{64}_{\text{spectral shape}} + \underbrace{12}_{\text{harmony}} + \underbrace{84}_{\text{pitch}} + \underbrace{12}_{\text{bass}} + \underbrace{19}_{\text{timbre}} + \underbrace{8}_{\text{dynamics}} + \underbrace{2}_{\text{register, spread}} + \underbrace{1}_{\text{harmonic change}} + \underbrace{8 + 12 + 3}_{\text{percussion}} + \underbrace{30 + 2}_{\text{modulation}} = 257
```

columns. Write $`x_{ij}`$ for the value of column $`j`$ in segment $`i`$. Each column is then
**standardised**: its mean is subtracted and the result divided by its standard deviation,

```math
z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j},
```

where $`\mu_j`$ and $`\sigma_j`$ are the mean and the (population) standard deviation of column
$`j`$ over the fitting sample described below. After this step every column has mean 0 and variance
1, whatever its unit: a decibel and a share of energy now count alike. A column that is constant
over the sample ($`\sigma_j = 0`$) is divided by 1 instead, so it stays at 0 and plays no part.
A column counts as constant, too, if it varies less than a millionth as much as the column of the same measure that varies most. Such is a note that
none of the songs plays: rounding gives it a spread of $`10^{-16}`$ or less, and after the division this noise would weigh as much as the notes that are played.

### Block weights

Standardisation makes every *column* equally important, which is not yet what is wanted: a measure
of 64 columns would then carry 64 times the variance of a measure of one, and would dominate the
space merely by its size. The columns are therefore grouped into **blocks**, and weighted so that
**every block present gets the same total variance**. Each vector measure is a block of its own;
the eight scalar measures of dynamics and texture together form one "dynamics" block; register and
pitch spread form a "register" block; harmonic change joins harmony's block; and the five
percussive measures (groove, percussive timbre, loudness, share and activity) form one "percussion"
block, and the three modulation measures (the modulation spectrum, its depth and its rate) one
"modulation" block (`space_weights`).

A block $`b`$ with $`n_b`$ columns in the space gives each of its columns the weight

```math
w_j = \frac{1}{\sqrt{n_b}} \qquad (j \in b), \qquad \tilde z_{ij} = w_j \, z_{ij}.
```

Since each standardised column has variance 1, the weighted columns of block $`b`$ have total
variance

```math
\sum_{j \in b} \mathrm{Var}(\tilde z_{j}) = \sum_{j \in b} w_j^2 \cdot 1 = n_b \cdot \frac{1}{n_b} = 1,
```

the same for every block. A space of $`B`$ blocks thus has total variance $`B`$. In *all* the
weights are:

| Block | Measures | Columns $`n_b`$ | Weight per column $`1/\sqrt{n_b}`$ |
|---|---|---|---|
| spectrum | spectral shape | 64 | 0.125 |
| harmony | harmony, harmonic change | 13 | 0.277 |
| pitch | pitch | 84 | 0.109 |
| bass | bass | 12 | 0.289 |
| timbre | timbre | 19 | 0.229 |
| dynamics | loudness, brightness, noisiness, rhythmic activity and their four variations | 8 | 0.354 |
| register | register, pitch spread | 2 | 0.707 |
| percussion | groove (8), percussive timbre (12), percussive loudness, share and activity | 23 | 0.209 |
| modulation | modulation spectrum (30), modulation depth and rate | 32 | 0.177 |

(The columns: how many numbers the block holds in *all*; the weight: the factor each of its
standardised columns is multiplied by.) The weights depend only on which measures the space holds:
in the *pitch* space, for instance, pitch, bass and register are three blocks of 84, 12 and 2
columns. In a space of a single block every column gets the same weight, which rescales the space
as a whole and changes neither its components nor their shares of the variance.

Why blocks, and not one share per measure? With one block per scalar measure, four 1-number
measures would together weigh as much as four whole vector measures, and they dominated the first
components. Grouping the scalars keeps the drums, for example, at 1 of the 9 blocks of *all*, as
much as the eight dynamics measures together, rather than 3 of 10. Weighting blocks of variables
before a joint PCA is the idea of multiple factor analysis (Escofier & Pagès 1994; Abdi, Williams &
Valentin 2013), which divides each block by its own largest singular value; here each block's
*total* variance is equalised instead, which needs no separate analysis of each block.

### Principal components

The weighted rows $`\tilde z_i`$ still have many dimensions, and much of their variation is shared
between columns. PCA finds the directions along which the rows vary most. Let $`m`$ be the mean of
the weighted rows over the sample, and $`C`$ their covariance matrix,

```math
C = \frac{1}{n-1} \sum_{i=1}^{n} (\tilde z_i - m)(\tilde z_i - m)^{\mathsf T}.
```

The first principal component is the unit vector $`v_1`$ that maximises the variance of the rows
projected on it, $`v^{\mathsf T} C v`$ subject to $`\lVert v \rVert = 1`$; the second maximises the
same among the unit vectors orthogonal to $`v_1`$, and so on. The solutions are the eigenvectors of
$`C`$, taken in order of decreasing eigenvalue,

```math
C \, v_k = \lambda_k \, v_k, \qquad \lambda_1 \ge \lambda_2 \ge \dots,
```

and the eigenvalue $`\lambda_k`$ is the variance of the segments along component $`k`$. A segment's
**coordinates** are its projections on the first $`K`$ components,

```math
y_{ik} = v_k^{\mathsf T} (\tilde z_i - m), \qquad k = 1, \dots, K,
```

which are uncorrelated with one another. The **explained variance ratio** of a component is its
share of the total variance of all the weighted columns, not only of the components kept:

```math
r_k = \frac{\lambda_k}{\mathrm{tr}\, C} \approx \frac{\lambda_k}{B},
```

since the total variance is (very nearly, the sample being the same for both steps) the number of
blocks $`B`$. The ratios of the kept components sum to less than 1; what is missing is the variance
the space leaves out.

A space keeps the first **16 components** by default, and can keep 2 to 64 (the Fit dialog), but
never more than it has columns: the *harmony* space has 12, the *dynamics* space 8
(`n_components = min(n_components, columns)`).

The coordinates are centred on $`m`$, the average of the fitting sample, which stands for the
library's average sound. The origin is thus "a typical moment of your music", and a direction is a
way of departing from it.

### Fitting on a sample, incrementally

A large library holds over a million segments, and a long recording thousands of them (an hour at
120 beats per minute is about 7 200 beats). Fitting on every segment would let long recordings
dominate the space, and would need all the rows in memory at once. The fit therefore uses a
**sample of up to 300 non-silent segments per song** (all of them, for a shorter song; chosen at
random with seed 0; [silent](analysis.md#silence) segments, quieter than −50 dB, and rows with a
missing value are left out), and reads the library one song at a time, in batches of about 50 000
rows. It makes two passes over the same sample:

1. **Scaling.** The means $`\mu_j`$ and standard deviations $`\sigma_j`$ are accumulated batch by
   batch (scikit-learn's `StandardScaler.partial_fit`, a running mean and variance).
2. **PCA.** Each batch is standardised and weighted, and passed to an **incremental PCA**
   (scikit-learn's `IncrementalPCA`, the method of Ross et al. 2008), in pieces of at least 1 000
   rows (and at least as many as the components kept).

The incremental PCA never holds the covariance matrix or all the rows. After each piece it keeps
only the current components (the rows of $`V^{\mathsf T}`$, where the columns of $`V`$ are the
$`v_k`$), their singular values $`s`$, the running mean and the
count. A new piece $`X_b`$ of $`n_b`$ rows, with mean $`\bar x_b`$, is merged by a singular value
decomposition of the stacked matrix

```math
\begin{bmatrix} \mathrm{diag}(s)\, V^{\mathsf T} \\ X_b - \bar x_b \\ \sqrt{\dfrac{n\, n_b}{n + n_b}}\; (\mu - \bar x_b) \end{bmatrix},
```

where $`n`$ is the number of rows seen before and $`\mu`$ their mean. The first block summarises the
rows seen so far, the second is the new piece, and the last row corrects for the shift between the
old mean and the new piece's mean. The leading right singular vectors of this small matrix are the
updated components. Because only the first $`K`$ components are carried from piece to piece, the
result is a close approximation of the PCA of the whole sample rather than an exact one; its memory
does not grow with the library.

Then **every** segment of every song is projected, silent ones included, giving one coordinate per
component (16 by default) per segment: $`y_i = V^{\mathsf T}(W (x_i - \mu) / \sigma - m)`$, with
$`W`$ the diagonal matrix of block weights and the division by $`\sigma`$ taken column by column
(a missing raw value is replaced by 0, and no column counts as more than 100 standard deviations from its mean). The silent segments are marked, and left out
of the states, searches and layouts that follow.

### Standard spaces

Eight spaces are fitted automatically for every selection (or *all* only: see
[Selections](#selections)):

| Space | Measures | Columns | Blocks |
|---|---|---|---|
| all | every measure (harmonic change with harmony's weight, the percussion one block, the modulation one block) | 257 | 9 |
| harmony | harmony | 12 | 1 |
| timbre | timbre | 19 | 1 |
| spectrum | spectral shape | 64 | 1 |
| pitch | pitch, bass, register and pitch spread | 98 | 3 |
| dynamics | the eight scalar measures of dynamics and texture | 8 | 1 |
| percussion | groove, percussive timbre, loudness, share and activity | 23 | 1 |
| modulation | the modulation spectrum, its depth and its rate | 32 | 1 |

(Columns: the length of the row a segment contributes; blocks: how many equal shares of variance
those columns are divided into.) *all* is the general-purpose space; each of the others isolates
one aspect of the sound, so that "similar harmony" and "similar timbre" can be asked separately.

All spaces of a selection describe the same segments in the same order, so their components can
be mixed on the display axes: the harmony space's first component on one axis and the timbre
space's on another, for instance.

### Selections

Spaces are fitted per **selection**: a named set of analysed songs (folders, rules on the tags, or
picked by hand; `library.py`). Every song is analysed once, whatever selections it belongs to; a
selection only decides which songs a space is fitted on, so the standardisation, the components
and the states describe *that* set. The same song therefore has different coordinates in the *all*
space of two selections: each space measures departures from its own selection's average. *All
music* is the built-in selection of every song. A new selection gets its *all* space first, then
the other standard spaces (or *all* only, a per-selection setting).

### Songs that come later

`embedding/placing.py`, `due.py`; chosen with [Refit after every update](../user-guide/spaces.md#new-songs-in-the-spaces). When songs join a
selection, its spaces can be fitted again on all of them. That takes the longer the more songs there are, and it moves everything: the axes
turn a little, and with them every song. But a space is also a rule, the mean, the weights and the axes above, which turns what was measured
in a beat into a place. The rule can be applied to beats that it was not fitted on. The new songs are then **placed**, and nothing changes
for the others. This is what an update does, unless *Refit after every update* is ticked.

A placed song gets all that the others have:

- its **coordinates**, by the space's own $`\mu`$, $`\sigma`$, $`W`$, $`m`$ and $`V`$, as in the formula of
  [Fitting on a sample](#fitting-on-a-sample-incrementally);
- its **sound states**, by the states as they were fitted ([Songs that come and go](sound-states.md#songs-that-come-and-go));
- its **places in the 3D layouts**, from its 8 nearest beats among those of the fitted songs, like
  every beat outside a layout's sample ([below](#placing-the-other-segments)), or among those of placed songs if no fitted one is left;
- its parts, phrases and form, which are found within the song and do not depend on the space.

In a [context space](sound-states.md#context-spaces), a song is placed after it has been in the source space, since the context is
made of its states there. The space keeps which of its songs were placed (`Embedding.placed`), so that they never serve as neighbours for others: their
places are only worked out themselves.

**How well placed songs lie.** The spaces were fitted without some of the 680 songs of the development PC's library, these were placed, and
the result was compared with the space fitted on all. The numbers are the share of the 10 nearest beats that stay the same, over
beats of the songs left out. In brackets stands what two fits on the same songs give, which differ only in their
random sample. A placing cannot be expected to do better than that, and where it seems to, it is by chance.

| Left out | *all* | *timbre* | *spectrum* | *pitch* | *percussion* |
|---|---|---|---|---|---|
| 5 % of the artists | 0.87 (0.87) | 0.96 (0.98) | 0.86 (0.83) | 0.93 (0.91) | 0.91 (0.96) |
| **10 %** | **0.85 (0.88)** | **0.94 (0.98)** | **0.81 (0.84)** | **0.90 (0.91)** | **0.83 (0.96)** |
| 20 % | 0.83 (0.88) | 0.91 (0.98) | 0.75 (0.83) | 0.82 (0.92) | 0.78 (0.96) |
| 30 % | 0.67 (0.88) | 0.90 (0.98) | 0.72 (0.84) | 0.78 (0.91) | 0.76 (0.96) |
| 50 % | 0.58 (0.88) | 0.82 (0.98) | 0.65 (0.84) | 0.76 (0.91) | 0.59 (0.96) |
| all the classical music (11 % of the songs) | 0.65 (0.88) | 0.91 (0.99) | 0.71 (0.84) | 0.74 (0.88) | 0.70 (0.96) |
| all the jazz (18 %) | 0.68 (0.88) | 0.92 (0.99) | 0.74 (0.85) | 0.84 (0.91) | 0.78 (0.96) |
| all the metal (6 %) | 0.90 (0.90) | 0.96 (0.99) | 0.92 (0.90) | 0.93 (0.94) | 0.92 (0.97) |

*Harmony*, *dynamics* and *modulation* lose less than any of these: they keep 0.97 to 0.99 with a tenth left out, and 0.87 to 0.97 with half. Three things follow.

- **Up to about a tenth, a new fit gains little.** By their mean places, 0.93 of the songs nearest to a new one are the same in *all*,
  against 0.94 after a new fit.
- **It gets worse from a fifth on**, and in *all* first, because it keeps the smallest part of its measures' variance in its 16 components.
- **What counts is also how different the songs are.** All the classical music at once is a tenth of the library, and is placed like a third
  of mixed songs.

So the program says that a new fit is **worth it** when more than a **tenth** of the songs that a space was fitted on have come or gone since
(`due.WORTH`). It would be better to tell from the new songs themselves whether the space suits them. Two such signs were tried, how
much of their variance the 16 components lose and how far they lie from the centres of the states. Neither tells good cases from bad
ones: in *timbre*, metal songs lie nearer to the centres than the average song, although the states of a space without them suit them the least of all. The limit is therefore a plain count, low enough that even a whole kind of music is not placed badly for long.

**When the first songs are few**, a later one may bring something that hardly occurred in them, such as a very low note, and one column
alone could then throw its beats far out of the space. That is what the limit of 100 standard deviations is for. In spaces fitted on five songs taken at random, the rest of
the library reaches 90 to 300, in the space of all 680 songs nothing lies farther than 56, so there it changes nothing.

**In the 3D layouts more is lost.** With a tenth of the songs left out, a placed beat keeps 9 % of its neighbours in a layout, and 15 % after a
new one (UMAP, PaCMAP and densMAP alike). In a layout made without them, a kind of song that
was not there has no region of its own, but lies on those it resembles most. Placing from all fitted beats instead of the sample of
50 000 changed nothing.

## Reading the components

A component is a direction in a space of up to 257 dimensions: a vector of 257 loadings, one per
weighted column. That vector is exact but unreadable. The Components panel therefore summarises
each component in two complementary ways: what it is **built from**, and what it **follows**.

**Composition.** The loadings $`v_{kj}`$ of component $`k`$ are the weights of the columns in it;
since $`v_k`$ is a unit vector, their squares sum to 1, and each square is the share of the
component's direction that column accounts for. Summing the squares over the columns of each
measure $`M`$ gives that measure's share (`EmbeddingModel.composition`):

```math
c_{kM} = \frac{\sum_{j \in M} v_{kj}^2}{\sum_{j} v_{kj}^2} = \sum_{j \in M} v_{kj}^2, \qquad \sum_M c_{kM} = 1.
```

The shares are per measure, not per block: within the dynamics block, loudness and brightness get
shares of their own. Because the loadings act on the weighted columns, the shares already reflect
the block weights.

**Correlation with the scalar measures.** The composition says which measures a component is made
of, but not what it means in terms one can hear: a component made from the spectral shape can rise
and fall with loudness. So each component's coordinate is also compared with each of the sixteen
scalar measures $`s`$ (loudness in dB, brightness in octaves, and so on, in their own units) by the
Pearson correlation over all non-silent segments of the selection (not only the fitting sample):

```math
r_{ks} = \frac{\mathrm{cov}(y_k, s)}{\sigma_{y_k}\, \sigma_s}.
```

It is computed in the same pass that projects the segments, from running sums of $`y_k`$,
$`y_k^2`$, $`s`$, $`s^2`$ and $`y_k s`$. It says what the component *follows*, even when it is built
from vector measures.

**The short label.** A component's short label (e.g. "noisiness") is chosen from these two
descriptions (`Embedding.component_label`), in the spirit of the named axes of a biplot
(Gabriel 1971). Let $`s^*`$ be the scalar measure with the largest $`|r_{ks}|`$:

- if $`|r_{ks^*}| \ge 0.6`$, the label is that measure's name;
- otherwise it names the component's main measures: of the two measures with the largest shares
  $`c_{kM}`$, those with a share of at least 0.25, joined by "+" (e.g. "spectrum + timbre");
- if no measure reaches 0.25, the label is "mixed".

(A [context space](sound-states.md#context-spaces) labels its components by the states that weigh
most in them instead.) The percentage shown beside a component is its explained variance ratio
$`r_k`$, the share of the space's variance it explains.

## Display axes

`embedding/axes.py`. The 3D view needs three numbers per segment, one for each of X, Y and Z. Each
can come from any source that gives one value per segment:

- a **component** of any space of the selection;
- an axis of a [3D layout](#3d-layouts) of any space;
- an axis of the [Tonnetz](analysis.md#measures);
- a **scalar measure** (loudness, brightness, …);
- **time**: seconds from the start of the song, or the fraction of the song (0 at its start, 1 at
  its end: the segment's start time divided by the end time of the song's last segment).

Because all spaces of a selection hold the same segments in the same order, any mixture of sources
gives consistent trajectories. The sources, though, have no common unit: a component is
dimensionless, loudness is in decibels, time in seconds. Each axis is therefore shown as

```math
u_i = \frac{v_i - c}{s},
```

where $`v_i`$ is the source's value for segment $`i`$, and the centre $`c`$ and spread $`s`$ are
chosen by one of three rules (`display_scales`). All three are computed over the non-silent segments.

**Components of one space.** If all three axes are components of the same space, they share **one
common scale**, and no centre is subtracted (the components are centred already):

```math
c = 0, \qquad s = \max_{a \in \{X, Y, Z\}} \mathrm{sd}(y_a).
```

The scale is the standard deviation of the most varied of the three. Dividing all three by the same
number keeps the true proportions between them: a component that varies half as much as another
looks half as wide, as it should.

**Tonnetz axes.** The six Tonnetz axes place a segment's pitch classes on three circles (fifths,
minor thirds and major thirds; see [Measures](analysis.md#measures)). Their 0 has a meaning (no
tonal direction), and the two axes of a circle must be scaled alike for the circle to stay round.
So Tonnetz axes are centred on 0 and share one scale, the root mean square of the most varied of
them:

```math
c = 0, \qquad s = \max_{a \,\in\, \text{Tonnetz axes shown}} \sqrt{\mathrm{mean}(t_a^2)}.
```

Their ticks name the pitch classes at each place: pitch class $`l`$ lies at
$`(\cos 7\pi l/6, \sin 7\pi l/6)`$ on the circle of fifths, so the tick "G F" on *Fifths 1* marks
where G and F, alone, would lie (both at $`\cos(\pm\pi/6) \approx 0.87`$). Places shared by more than
four pitch classes (on the thirds' axes) get no tick. Two presets use them: *Circle of fifths*
(fifths 1, fifths 2 and minor thirds 1) and *Circle of fifths over time* (time as a fraction of the
song, fifths 1 and fifths 2, so a song turns as it modulates).

**Everything else.** Otherwise each axis is **centred on its median and divided by its median
absolute deviation** (MAD), scaled to match a standard deviation:

```math
c = \mathrm{med}(v), \qquad s = 1.4826 \cdot \mathrm{med}\bigl(|v - c|\bigr).
```

The factor 1.4826 is $`1/\Phi^{-1}(3/4)`$: for normally distributed values, 1.4826 × MAD equals the
standard deviation, so the result reads in familiar units. The median and the MAD are used instead
of the mean and the standard deviation because a few outliers (a burst of noise, a click) can
inflate a standard deviation and squash the rest of the picture, while they hardly move a median.
(If more than half the values are equal, the MAD is 0, and the standard deviation is used.) This
rule covers measures, time, components of different spaces, and the axes of a 3D layout, each
scaled on its own. When some axes are Tonnetz axes and others are not, the Tonnetz axes keep their
shared scale and the others are scaled by this rule.

### Trajectories, speed and similar sounds

Trajectories are **not smoothed**: an average of several segments is a point no real sound
occupies, it cuts corners, and it turns a jump between sections into a slide. Smoothing in the full
space first would not help either. For components and measures the display is a linear function
of the coordinates, $`u = A y + b`$, and a weighted average commutes with it:

```math
A \Bigl(\sum_t \omega_t\, y_t\Bigr) + b = \sum_t \omega_t \,(A y_t + b) \qquad \Bigl(\sum_t \omega_t = 1\Bigr),
```

so the result would be the same; a 3D layout would only place the averaged points near real ones,
arbitrarily.

The **Speed** colour is the distance moved from one segment to the next in the full space, over
all its components (not just the three shown):

```math
d_i = \lVert y_i - y_{i-1} \rVert.
```

The first segment of a song takes the value of the second (there is no step between songs), and
silent segments get 0. Its peaks mark changes of section. **Similar sounds** are the 150 cloud
points nearest to the playing segment, again in the full space (Euclidean distance between the
coordinates $`y`$).

## 3D layouts

`embedding/layouts.py`. The simplest 3D picture of a space is its first three components. It is
honest about distances, but it shows only part of the space: on the development library the first
three components carry 41–44 % of the variance held by all 16 (28–29 % of the
standardised measures' total variance), and two segments that differ along the
other thirteen can lie on top of each other. Of each segment's 10 nearest segments in the full
space, only about 5 % are also among its 10 nearest in the PCA view (table below). Clumps of similar
sound overlap, and the view cannot show them apart.

A **3D layout** takes the other approach: it places every segment in three dimensions so that
segments which are near in the full space are near in the picture, bending the large-scale
geometry where it must. The methods used, *neighbour embeddings*, all work in the same way: they
describe the space by a graph of near (and sometimes far) pairs of segments, and move points in 3D
to match it. Their axes have no meaning, so layouts are for viewing only: all searches use the
space's components.

Layouts are optional per space, any of four, fitted with the space or later on their own
(*Compute layouts*, which leaves the components, states and other layouts as they are). Each shows
the library differently:

| Layout | What it shows | Placing the rest |
|---|---|---|
| **UMAP** (umap-learn) | the clearest clumps, evenly sized and spaced | mean of 8 |
| **densMAP** (umap-learn) | clumps with faithful sizes, and distances | mean of 8 |
| **PaCMAP** | near, mid-near and far pairs: a rounder body with arms | mean of 8 |
| **t-SNE** (openTSNE) | the finest local structure; dof below 1: many sharp islands | nearest + jitter |

(*What it shows*: the character of the picture each one gives; *placing the rest*: how the segments
outside the fitted sample are placed, described [below](#placing-the-other-segments).)

### One sample, and a PCA start

Every layout of a space is fitted on the **same sample of up to 50 000 non-silent segments**
(chosen at random with seed 0; all of them in a smaller selection), using their **first 16
components** (or all, if the space has fewer). Neighbour embeddings cost much more than a PCA per
segment, and 50 000 points are enough to give a layout its shape; the rest are placed afterwards.

Each layout starts from the space's **first three components**, scaled by one common factor so
that the largest of them reaches ±10 (UMAP's usual range). For t-SNE the start is rescaled to
openTSNE's convention instead: divided by the standard deviation of its first axis and multiplied
by $`10^{-4}`$, so the first axis has a standard deviation of $`10^{-4}`$ and the others keep their
proportions to it. (A space of two components gets a third axis of small noise.) The methods'
own starts were not better: UMAP's spectral start took most of a minute on 20 000 segments and gave
the same layout quality. Kobak & Linderman (2021) show more generally that a PCA start helps both
t-SNE and UMAP keep the large-scale arrangement.

### UMAP

UMAP (McInnes, Healy & Melville 2018; the umap-learn package of McInnes et al. 2018) first builds a
weighted graph of neighbours. For each sampled segment $`i`$, with its $`k = 30`$ nearest
neighbours at distances $`d_{ij}`$, the distance to its nearest neighbour $`\rho_i`$ and a scale
$`\sigma_i`$ define how strongly $`i`$ is connected to $`j`$:

```math
v_{j|i} = \exp\!\Bigl(-\frac{d_{ij} - \rho_i}{\sigma_i}\Bigr), \qquad \sigma_i \text{ such that } \sum_j v_{j|i} = \log_2 k.
```

The two directions are combined as a fuzzy union, $`v_{ij} = v_{j|i} + v_{i|j} - v_{j|i}\,v_{i|j}`$.
In the layout, two points at distance $`\delta_{ij}`$ have the similarity

```math
w_{ij} = \bigl(1 + a\, \delta_{ij}^{2b}\bigr)^{-1},
```

with $`a`$ and $`b`$ fitted so that $`w`$ stays near 1 up to the **minimum distance** (0.1) and
then falls off. The layout minimises the cross-entropy between the two graphs,

```math
\mathcal{L}_{\text{UMAP}} = \sum_{i \ne j} \Bigl[ v_{ij} \log \frac{v_{ij}}{w_{ij}} + (1 - v_{ij}) \log \frac{1 - v_{ij}}{1 - w_{ij}} \Bigr],
```

whose first term pulls neighbours together and whose second pushes non-neighbours apart; it is
optimised by stochastic gradient descent, sampling the pairs to push. Settings: **30 neighbours,
minimum distance 0.1**, umap-learn's 0.6 pipeline.

Note what $`\sigma_i`$ does: every segment's neighbourhood is normalised to the same total weight
$`\log_2 k`$, whether its neighbours are very close or far. This is what makes UMAP's clumps clear,
but it also evens out density: a tight clump and a diffuse one come out the same size, and the
space between clumps means little.

### densMAP

densMAP (Narayan, Berger & Cho 2021) adds back the information UMAP discards. It measures each
segment's **local radius**, the weighted mean squared distance to its neighbours, both in the space
($`R_o`$) and in the layout ($`R_e`$):

```math
R_o(i) = \frac{\sum_j v_{ij}\, d_{ij}^2}{\sum_j v_{ij}}, \qquad R_e(i) = \frac{\sum_j w_{ij}\, \delta_{ij}^2}{\sum_j w_{ij}},
```

and adds to UMAP's objective a term that rewards their agreement, the correlation of their
logarithms over the segments:

```math
\mathcal{L}_{\text{densMAP}} = \mathcal{L}_{\text{UMAP}} - \lambda \, \mathrm{Corr}\bigl(\log R_o, \log R_e\bigr).
```

A tight clump must then stay small and a diffuse one spread, and with the sizes the distances
between clumps hold far better (ρ far 0.45–0.54 against UMAP's 0.38–0.39, below). densMAP uses
umap-learn's defaults for $`\lambda`$ and is laid out by its 0.5 pipeline
(`compatibility_layout`), which kept distances best with it; same neighbours and minimum distance
as UMAP.

### PaCMAP

PaCMAP (Wang et al. 2021) keeps both clusters and the large-scale arrangement by using three kinds
of pairs for each segment: **near pairs** (its nearest neighbours), **mid-near pairs** (for each,
the second nearest of six segments drawn at random: near-ish, but not neighbours) and **far pairs**
(segments drawn at random). With $`\tilde d_{ij} = 1 + \delta_{ij}^2`$ in the layout, it minimises

```math
\mathcal{L}_{\text{PaCMAP}} = w_{\text{NB}} \sum_{\text{near}} \frac{\tilde d_{ij}}{10 + \tilde d_{ij}} + w_{\text{MN}} \sum_{\text{mid-near}} \frac{\tilde d_{ij}}{10\,000 + \tilde d_{ij}} + w_{\text{FP}} \sum_{\text{far}} \frac{1}{1 + \tilde d_{ij}}.
```

The first two terms attract (strongly at short range for near pairs, gently over long range for
mid-near ones), the third repels. The weights change over the optimisation: mid-near pairs first
weigh heavily, shaping the global arrangement, and then fade, leaving the near pairs to form the
local structure. The result is typically a rounder body with arms. Settings: its defaults,
**10 neighbours, mid-near ratio 0.5, far ratio 2** (5 mid-near and 20 far pairs per segment),
without its own PCA (`apply_pca=False`: the input is the space's components already).

### t-SNE

t-SNE (van der Maaten & Hinton 2008; here openTSNE, Poličar, Stražar & Zupan 2024) compares
probabilities of being neighbours. In the space, segment $`i`$ picks $`j`$ with a Gaussian
probability,

```math
p_{j|i} = \frac{\exp\bigl(-d_{ij}^2 / 2\sigma_i^2\bigr)}{\sum_{l \ne i} \exp\bigl(-d_{il}^2 / 2\sigma_i^2\bigr)}, \qquad p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n},
```

where $`\sigma_i`$ is set so that the **perplexity** $`2^{H(p_{\cdot|i})}`$, the effective number of
neighbours, is 30 (openTSNE computes these among the $`3 \times 30 = 90`$ nearest neighbours; in a
sample of $`n \le 91`$ segments the perplexity is lowered to $`(n-1)/3`$). In the layout,
similarities follow a heavy-tailed kernel with $`\alpha`$ degrees of freedom (**dof**; Kobak et al.
2019),

```math
w_{ij} = \Bigl(1 + \frac{\delta_{ij}^2}{\alpha}\Bigr)^{-\alpha}, \qquad q_{ij} = \frac{w_{ij}}{\sum_{k \ne l} w_{kl}},
```

and the layout minimises the Kullback–Leibler divergence $`\mathrm{KL}(P \,\Vert\, Q) = \sum_{i \ne j} p_{ij} \log (p_{ij} / q_{ij})`$.
Up to a constant this is an attraction between neighbours and a repulsion between all points, and
**exaggeration** $`\varrho`$ multiplies the attraction (Böhm, Berens & Kobak 2022):

```math
\mathcal{L}_{\text{t-SNE}} = -\varrho \sum_{i \ne j} p_{ij} \log w_{ij} + \log \sum_{k \ne l} w_{kl}.
```

- **Exaggeration** (1–30, default 1) pulls neighbours closer: clusters pack tighter and lie further
  apart, with a little more global structure (about 4 looks like UMAP, 12 like spokes). It applies
  to the main phase of the fit, after openTSNE's usual early phase.
- **dof** (0.1–10, default 1). At $`\alpha = 1`$ the kernel is the Cauchy kernel of standard
  t-SNE; as $`\alpha \to \infty`$, $`(1 + \delta^2/\alpha)^{-\alpha} \to e^{-\delta^2}`$, the Gaussian
  of the older SNE. Below 1 the tails are heavier: moderately distant points repel less, and
  clusters split into finer islands; above 1 they merge towards one crowded ball. On 10 000
  segments of 96 songs, all fitted, neighbours kept were 19 % at dof 0.1, 27 % at 0.2, 33 % at 0.3,
  41 % at 0.5, 44 % at 1, 45 % at 1.5, 38 % at 3 and 25 % at 10. dof 1 has a fast path: any other
  value takes 1.6–2.4 times as long.

The repulsion involves every pair of points. It is approximated by the **Barnes–Hut** method
(van der Maaten 2014), which groups distant points in an octree and costs $`O(n \log n)`$ per
iteration; openTSNE's faster FFT-based method (Linderman et al. 2019) works in one or two
dimensions only. Settings: **perplexity 30**, exaggeration and dof as chosen. Below 2 000 points it runs on one thread, as more would cost more than they save.

### Placing the other segments

Only the sample is laid out; every other segment (the rest of the library, and the silent
segments) is then **placed** from its **8 nearest sampled segments** in the space's coordinates
(the same first 16 components). These neighbours are found once for all the layouts fitted
together (about 11 s for a million segments with the 8 threads of the reference processor of
[Cost](storage-and-cost.md#cost), 40 s on one). Write $`n_1, \dots, n_8`$ for the neighbours of segment
$`i`$, $`d_m`$ for their distances to it, and $`Y_{n_m}`$ for their places in the layout. Two
placements are used:

- **Mean** (UMAP, densMAP, PaCMAP): the inverse-distance-weighted mean of their places (a distance
  below $`10^{-6}`$ counts as $`10^{-6}`$). It keeps distances best; densMAP cannot place new points
  itself, and for UMAP this keeps as many neighbours as its own `transform`.
- **Nearest** (t-SNE): the nearest one's place plus a small random jitter, a quarter of the median
  gap between sampled segments in the layout. It keeps more neighbours, and leaves no stray segments
  between t-SNE's islands (a mean of neighbours on two islands would fall in the gap between them).

In formulas:

```math
Y_i^{\text{mean}} = \frac{\sum_{m=1}^{8} Y_{n_m} / d_m}{\sum_{m=1}^{8} 1 / d_m}, \qquad Y_i^{\text{nearest}} = Y_{n_1} + \varepsilon_i, \quad \varepsilon_i \sim \mathcal N\bigl(0, \gamma^2 I_3\bigr), \quad \gamma = \tfrac14 \mathrm{med}_{s} \min_{s' \ne s} \lVert Y_s - Y_{s'} \rVert,
```

where the median runs over the sampled segments $`s`$, each with its distance to the nearest other
sampled segment in the layout.

Finally each layout is **centred on the median** of its non-silent segments, axis by axis, and its
settings are recorded in the space (`settings["layouts"][name]`: components used, sample size,
start, placement, the method's own settings and the time taken).

### How faithful a layout is

`embedding/layout_quality.py`. A layout always distorts the space, and how much cannot be judged by
eye. So when a space is fitted (or given layouts), its stored layouts, the first three components
and each 3D layout, are compared with the space's full coordinates (all its components). Each
layout is measured as the 3D view shows it ([display axes](#display-axes): a layout's axes each
scaled on its own, the components on one common scale).

The comparison uses a **reference sample of 20 000 non-silent segments**, the same for all
layouts, so that "nearest" means the same at any library size: among a million segments, the 10
nearest are far finer neighbours than among forty thousand. It is drawn with a seed of its own
(20 241, not 0), so that it is never the very sample a layout was fitted on, which would leave out
the segments placed afterwards and flatter the layout. Write $`X`$ for the full coordinates and
$`Y`$ for the layout, both restricted to the reference sample.

**Neighbours kept.** For a set $`Q`$ of 2 000 segments of the reference, let $`N_k^X(i)`$ be the
**10 nearest** segments to $`i`$ in the full space (within the reference, $`i`$ itself left out)
and $`N_k^Y(i)`$ its 10 nearest in the layout. The measure is the average share they have in
common:

```math
\text{neighbours kept} = \frac{1}{|Q|} \sum_{i \in Q} \frac{\bigl|N_k^X(i) \cap N_k^Y(i)\bigr|}{k}, \qquad k = 10.
```

It is 100 % for a perfect layout, and about $`k/(n-1) = 10/19\,999 \approx 0.05\,\%`$ for a random
one. It says whether the *local* structure survives.

**ρ.** For another 2 000 segments of the reference, all their pairwise distances are computed in
both, $`d^X_{ab}`$ and $`d^Y_{ab}`$ ($`\binom{2000}{2}`$, about 2 million pairs), and compared by the
Spearman rank correlation (Spearman 1904): the Pearson correlation of their ranks,

```math
\rho = \mathrm{Corr}\bigl(\mathrm{rank}(d^X), \mathrm{rank}(d^Y)\bigr).
```

Ranks, not values, are compared, so a layout that stretches distances without reordering them is
not penalised. **ρ far** is the same over the far half of the pairs, those with
$`d^X_{ab}`$ above its median: whether the large-scale arrangement holds, which the many short
distances would otherwise mask.

These measures follow the rank-based criteria of the literature (Venna & Kaski 2001; Lee &
Verleysen 2009; Venna et al. 2010), of which neighbours kept is the simplest. They are stored in
the space's description and shown by the 3D view. On the development library ("all" spaces; the
first three components carry 41–44 % of the variance held by all 16):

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

(Columns: the selection and how many of its segments the layouts were fitted on; the layout; the
three measures above; the time to fit the layout on its sample, with 8 threads of the
development machine. t-SNE at exaggeration 1 and dof 1; on the large library, placing the other
million segments comes on top, once for all the layouts fitted together; the first UMAP or PaCMAP
run also compiles code, about a minute. The times on the reference processor, with its 8 threads
and on one, are in [Cost](storage-and-cost.md#cost). A
layout built from the state centres was measured too and did no better: see
[New ideas §9.4–9.5](../new-ideas/trustworthy-layouts.md).)

The PCA view keeps distances but few neighbours: its three components are under half the space.
UMAP and PaCMAP keep more neighbours; densMAP keeps as many with distances nearly as faithful as
PCA's; t-SNE keeps the most neighbours (with few segments, by far) and the large-scale arrangement
the least.

---

← [Analysis: from audio to measures](analysis.md) · [Contents](index.md) · [Sound states](sound-states.md) →
