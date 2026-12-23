[How it works](index.md) › Songs as points

# Songs as points

The spaces place beats; the Map panel places **songs**, each as one point, so that a whole library
can be seen at once and songs that are alike lie together. A song is thousands of beats, though,
and there is no single right way to reduce it to one point: two songs may be alike in tempo and
loudness and unlike in harmony. The Map therefore works in three steps. First every song is
**summarised** by a fixed set of statistics (its *profile*). Then a **perspective**, the set of
aspects the user ticks, selects some of those statistics and turns them into one vector per song,
standardised and weighted so that each aspect counts fairly. Finally the vectors are **placed**:
by a principal component analysis that shows the main ways the songs differ (*Map* layout), by a
**neighbour layout** that keeps each song beside its nearest songs (UMAP, densMAP, PaCMAP, t-SNE),
or directly on chosen statistics (*Axes* layout). Distances between the same vectors give the
nearest songs and the distance matrix. The same placing also serves for **sections** of songs, each
labelled part as a point of its own ([Sections as points](#sections-as-points)).

Describing songs by statistics of their frames and comparing them is an old idea in music
information retrieval (Logan & Salomon 2001; Pampalk 2006, who also studies which summaries make
similarity work), and so is drawing a library as a map on which similar songs lie together (Pampalk
2001; *Every Noise at Once*, McDonald, maps genres in the same spirit).

## Summaries

`analysis/profiles.py`.

A song's **summary** is computed from its stored per-beat features. Each beat is weighted by its
duration $`\tau_i`$, so a song's statistics describe its time rather than its count of beats, and
silent beats are left out (the rule of [Silence](analysis.md#silence), with the default threshold;
a song that is all silence keeps every beat). With $`S`$ the song's audible beats and
$`W = \sum_{i \in S} \tau_i`$, a mean is

```math
\langle v \rangle = \frac{1}{W} \sum_{i \in S} \tau_i \, v_i ,
```

and a **weighted quantile** $`Q(q)`$ is read from the sorted values $`v_{(1)} \le \dots \le v_{(N)}`$, placing each value at the middle of its share of the total weight and interpolating
linearly between these points:

```math
c_j = \frac{1}{W}\Bigl(\sum_{l \le j} \tau_{(l)} - \tfrac12 \tau_{(j)}\Bigr),
\qquad
Q(q) = \text{the linear interpolation of the points } (c_j, v_{(j)}) \text{ at } q .
```

The summary holds, for each aspect of the sound:

| Item | Statistics | Columns |
|---|---|---|
| The sixteen scalar measures (the eight of dynamics and texture, register, pitch spread, harmonic change, percussive loudness, share and activity, and modulation depth and rate) | 10th percentile, median and 90th percentile, in the measure's units | 16 × 3 = 48 |
| Spectral shape | the mean of each of the 64 mel bands, each beat's average level removed (as in the spaces) | 64 |
| Timbre | mean and spread of MFCC 1–19 | 2 × 19 = 38 |
| Key | the mean chroma, normalised to sum 1 (12 pitch-class shares) | 12 |
| Harmony | the same shares rotated so the strongest comes first (key-free), and tonal clarity | 12 + 1 |
| Fifths | the song's mean position on the circle of fifths | 2 |
| Pitch | the share of the notes in each octave (C1–B1 … C7–B7) | 7 |
| Bass | the share of the notes below C3 (how much bass), and how the bass shares out among the 12 pitch classes | 1 + 12 |
| Modulation | the mean of each of its 30 values (the log power of the depth, per band and rate; shown as the rms depth it amounts to) | 30 |
| Tempo, duration | BPM, and seconds | 1 + 1 |
| Jitter | how far the beats fall from where their neighbours say they were due, in ms (not a perspective item; a [song statistic](song-statistics.md#tempo)) | 1 |
| Tune | the median pitch of the [tune](inside-one-song.md#the-tune), as a MIDI number (not a perspective item; a [song statistic](song-statistics.md#sound-harmony-tune-and-parts)) | 1 |
| Scaling | the short-scale [scaling exponents](analysis.md#scaling-exponents) of ten frame series, computed at analysis time (not a perspective item; two are [song statistics](song-statistics.md#sound-harmony-tune-and-parts)) | 10 |

That is **241** numbers a song, about 7 ms of one processor core to compute; they are computed when first needed and kept
(see [Storage](storage-and-cost.md#storage-and-caching)), and recomputed when a song's features
change.

Some of these deserve a word of explanation.

- For a scalar measure, the **median** is the song's typical value and the 10th and 90th
  percentiles its range: a song that is mostly quiet with a few loud bursts and one that is
  evenly moderate may share their mean, but not these three numbers. The **spread** of an MFCC is
  its weighted standard deviation, $`\sqrt{\langle v^2 \rangle - \langle v \rangle^2}`$, which says
  how much the timbre changes during the song.
- The **key** shares depend on the key a song is in; the **harmony** shares do not: rotated so that
  the strongest pitch class comes first, the second share is that of the pitch class a minor second
  above it, and so on, which describes the *kind* of harmony (how much of a fifth, of a minor third)
  whatever the key.
- **Tonal clarity** is the length of the mean direction of the chroma on the circle of fifths, as in
  the Meters key wheel ([Inside one song](inside-one-song.md)): with the mean shares $`c`$ placed on
  the circle, pitch class $`7m \bmod 12`$ at angle $`2\pi m / 12`$,
  $`\bigl| \sum_m c_{7m \bmod 12} \, e^{2\pi i m/12} \bigr| / \sum_m c_m`$. It is 0 for all twelve
  equally, and 1 for a single pitch class; a few pitch classes close together on the circle (a
  few fifths apart, as in a scale) give a high value.
- **Fifths** is the song's mean position on the circle of fifths, the first two numbers of the
  Tonnetz (see [Measures](analysis.md#measures)), averaged over the beats with notes. Its two
  columns point towards C (against F♯) and towards A (against E♭), and the angle orders songs by key
  around the circle.
- **Pitch** and **bass** are averaged over the beats with notes. The bass shares are the bass's
  pitch classes as shares of *all* the notes, so their sum is how much bass there is; divided by
  that sum, they say on which pitch classes the bass plays.

A statistic that cannot be computed is missing: the pitch, bass and fifths of a song without notes,
the tempo of a song whose tempo was not found.

## Perspective

`analysis/songmap.py`.

The ticked items of the perspective select columns: a scalar measure brings its three statistics,
*spectral shape* its 64, *key* the 12 shares, *harmony* the 12 key-free shares and tonal clarity,
*circle of fifths* its two columns, *tempo* one column, *sound states* the share of the song's
time in each state of the current space (its [state histogram](across-songs.md#across-songs)), and
*form* the song's three [form measures](inside-one-song.md#form-measures) in the current space. The
groove and percussive timbre, vector measures of the spaces, have no summary statistics, so they add
nothing here. Raw statistics cannot be put together as they are: they come in different units (dB,
Hz, BPM, shares), and some aspects have many columns and others one. The selected columns of a
matrix $`X`$, one row per song of the selection, are therefore prepared in four steps.

### Missing values, standardising and capping

**Step 1.** A **missing value** (a song without notes, a failed tempo) takes the median of its
column over the selection's songs, a neutral value that puts the song in the middle of that column.

**Step 2.** Every column $`j`$ is **standardised** across the selection's songs, to mean 0 and
spread 1, and **capped** at ±4 spreads:

```math
x'_{sj} = \mathrm{clip}\Bigl( \frac{x_{sj} - m_j}{\sigma_j},\; -4,\; 4 \Bigr),
```

where $`m_j`$ and $`\sigma_j`$ are the column's mean and standard deviation over the songs $`s`$ (a
column that is the same for every song is set to 0). Standardising puts all units on one footing.
The cap is there because a PCA, the next step, follows variance: one odd song, ten spreads away on a
single statistic (a forty-minute recording, a track of noise), would otherwise take a whole axis to
itself. The two **circle of fifths** columns are standardised with *one* spread for both,
$`\sigma = \sqrt{(\sigma_x^2 + \sigma_y^2)/2}`$, so that the circle stays round and the angle keeps
its meaning.

### Block weights

**Step 3.** Columns are **weighted by block**, as in the [spaces](spaces.md#spaces), so that every
block present gets the same total variance (in the spirit of multiple factor analysis: Escofier &
Pagès 1994; Abdi, Williams & Valentin 2013). Each block $`B`$ is divided by the square root of its
total variance after the previous steps,

```math
\tilde{\mathbf{x}}_{B} = \frac{\mathbf{x}'_{B}}{\sqrt{\sum_{j \in B} \mathrm{Var}(x'_j)}},
\qquad \text{so that} \qquad \sum_{j \in B} \mathrm{Var}(\tilde x_j) = 1 .
```

For a block of $`n`$ standardised columns this is the spaces' weight $`1/\sqrt{n}`$; dividing by
the actual variance also accounts for the cap and for the state shares, which are not standardised.
The blocks are those of the spaces, with tempo added to the first:

| Block | Items |
|---|---|
| dynamics | the eight scalar measures of dynamics and texture, and tempo |
| register | register and pitch spread |
| harmony | harmony (key-free shares and tonal clarity) and harmonic change |
| percussion | percussive loudness, share and activity |
| one block each | spectral shape, timbre, key, circle of fifths, pitch, bass, sound states, form |

So the 64 spectrum bands weigh as much as loudness, brightness, noisiness, rhythmic activity, their
variations and tempo together, and as much as the two circle-of-fifths columns. Without the
weights, a perspective with the spectrum would be a map of the spectrum, just by its number of
columns.

### Sound states and the Hellinger distance

**Step 4.** The **sound states** block is treated differently. Its columns are the shares
$`h_s(k)`$ of each song's time in each state, a probability distribution per song. Instead of
steps 1 and 2, they are **square-rooted** and centred (not standardised); they are then weighted as
a block as in step 3.

The square root makes Euclidean distance meaningful for distributions: for two songs with state
shares $`p`$ and $`q`$,

```math
\Bigl\lVert \sqrt{p} - \sqrt{q} \Bigr\rVert = \sqrt{\sum_k \bigl(\sqrt{p_k} - \sqrt{q_k}\bigr)^2} = \sqrt 2 \, H(p, q),
```

where $`H`$ is the **Hellinger distance** (Hellinger 1909; see also
[context spaces](sound-states.md#context-spaces)), bounded between 0 and 1. Like the Jensen–Shannon
distance of *Similar songs* ([Across songs](across-songs.md#across-songs)) it compares the two
distributions as wholes, gives weight to small shares, and reaches its maximum for songs with no
state in common, so the Map's distances in this block are close to that comparison. Standardising the shares would
undo this, blowing up rarely used states to the same spread as the common ones, which is why they
are only centred.

### Form

The **form** item brings three columns, the song's repetition, sounds used and parts a minute in the
current space ([form measures](inside-one-song.md#form-measures)), standardised and capped as in
step 2 and weighted as a block of their own. Since the three are nearly independent, a map of form
alone spreads the songs in three directions of about equal weight: on the library its first two
axes show about 70 % of how the songs differ (100 % with three), the first *more repetitive, fewer sounds*
↔ *less repetitive, more sounds*, the second *more sections* ↔ *fewer sections*. The measures belong
to the current space, so the item follows the space chosen in the toolbar (and is unavailable while
a space's forms are being added); the same three are offered as statistics of the Axes layout and
as colours.

## Placing

### The Map layout: PCA

The *Map* layout places the songs by a **principal component analysis** (Pearson 1901; Hotelling
1933; Jolliffe 2002) of the perspective vectors. With $`\tilde X`$ the $`n \times p`$ matrix of the
vectors (one row per song), centred column by column, the singular value decomposition

```math
\tilde X = U \Sigma V^{\top},
\qquad \Sigma = \mathrm{diag}(s_1 \ge s_2 \ge \dots),
```

gives the **axes**, the columns of $`V`$: orthogonal directions in the space of statistics, in
order of decreasing variance of the songs along them. Song $`i`$ is placed at its first three
coordinates $`y_{ik} = U_{ik} s_k`$ ($`k = 1, 2, 3`$), its projection on the first three axes. Each
axis's percentage is its share of the total variance,

```math
e_k = \frac{s_k^2}{\sum_l s_l^2},
```

and the status line gives the share of the shown axes together ($`e_1 + e_2`$ in 2D, $`e_1 + e_2 + e_3`$ in 3D): how much of the way the songs differ (in this perspective) the map can show. A PCA
axis has no inherent sign, so the sign of each is fixed so that its most correlated column (below)
increases along it. With fewer than four songs, or fewer than three columns, the axes that cannot
be computed are zero.

### Correlations and the biplot arrows

To read the map, every column $`j`$ is correlated with every axis $`k`$ over the songs:

```math
r_{jk} = \frac{\frac1n \sum_i \tilde x_{ij} \, y_{ik}}{\mathrm{sd}(\tilde x_j) \, \mathrm{sd}(y_k)},
```

(both centred). The arrows of the **biplot** (Gabriel 1971) are those correlations: column $`j`$ is
drawn as an arrow from the centre to $`(r_{j1}, r_{j2})`$ in 2D, $`(r_{j1}, r_{j2}, r_{j3})`$ in 3D.
Because the axes are uncorrelated with each other, the squared length of the arrow,
$`r_{j1}^2 + r_{j2}^2`$, is the share of that column's variance carried by the axes shown (the
$`R^2`$ of predicting the column from them); an arrow of length 1 means the axes shown carry that
column fully, a short arrow that the column varies along directions the map does not show. Songs
lying in the direction of an arrow tend to have high values of that statistic.

Not every arrow is drawn: the longest are, up to ten in 2D and six in 3D, none shorter than 0.3.
They are chosen one per **group**, so that one measure does not fill the map with near-identical
arrows: a scalar measure (its three percentiles usually point the same way), a spectrum region, a
timbre coefficient, or the timbre spreads together, each give one arrow; and an arrow is left out if
its tip lies within 0.07 (in correlation units) of a longer one's.

### Axis names

An axis is named after the columns most correlated with it, in words for each end ("1st (41 %):
louder, brighter ↔ quieter, darker"). The columns are taken in order of $`|r_{jk}|`$, as long as it
is at least 0.4, and each gives a word for the end it points to and its opposite for the other, up
to two distinct words for each end ("mixed" when no column reaches 0.4). The words are a measure's
name with *high/low* (*louder*, *brighter*, *faster*…), a spectrum band's region (*deep bass* below
80 Hz, *bass*, *low mids*, *mids*, *upper mids*, *highs* above 6 kHz), a key-free harmony share as
the interval above the strongest pitch class (*fifth*, *minor third*…), a timbre spread as
*changing/steady timbre*.

On a spike of 45 songs from four albums (19 629 beats; with an earlier, shorter summary), how well
albums separated in the perspective (mean distance to the album's centre ÷ mean distance between
album centres; lower is better) was 0.35 for dynamics, 0.40 for all measures, 0.55 for timbre, 0.84
for the spectrum and 1.84 for key-free harmony (no separation: these albums do not differ in kind
of harmony); the Axes layout of brightness against loudness alone gave 0.31. The Map layout showed
39–74 % of the variance in 2D and 51–83 % in 3D, lowest for harmony and all measures, which is why
the coverage is shown and 3D is offered.

## Neighbour layouts

`analysis/songmap.py: layout_points`; the Map's *Layout* choice (*UMAP*, *densMAP*, *PaCMAP*,
*t-SNE*), for songs and for sections, in 2D and 3D.

The PCA map is a linear projection: it keeps the **large** distances, so the main ways the songs
differ lie along its axes, but two or three directions out of tens or hundreds cannot keep each
song's **nearest** songs. On the development library (517 songs; the *Everything* perspective,
214 columns), only **20 %** of each song's 10 nearest songs in the full perspective are among its
10 nearest on the 2D PCA map, and among a song's nearest on the map those by the same artist are
half as many as in the full perspective (23 % against 46 %): what the *Nearest* list says is not what
the map shows. The neighbour embeddings that the 3D view uses for beats
([3D layouts](spaces.md#3d-layouts), where their objectives are given in full) make the opposite
choice: they place every point so that its neighbours stay near, bending the large-scale geometry
where they must. The same four are offered for songs, so the Map can show either kind of truth. Their
axes have no meaning of their own, and the nearest songs and the distance matrix are unchanged:
they use the full vectors.

### Fitting on the full perspective

The layouts are fitted on the full perspective vectors $`\tilde{\mathbf x}_1, \dots, \tilde{\mathbf x}_n \in \mathbb R^p`$,
so the neighbours they keep are those of the Euclidean distances
$`d_{ij} = \lVert \tilde{\mathbf x}_i - \tilde{\mathbf x}_j \rVert`$, the distances of the *Nearest*
list. It is common to reduce such vectors to their first $`k`$ principal components first, to save
time and drop noise. For songs that loses neighbours and saves nothing worth having: on *Everything*,
the 10 nearest songs in the first 16 components agree with the full ones for only 72 % of them
(77 % of the variance kept), and t-SNE fitted on those 16 components keeps 0.45 of the full
neighbours, no more than on all 214 columns; with 8 components, 0.40. On *Sound states* 16
components lower UMAP's neighbours kept from 0.46 to 0.43 and t-SNE's from 0.51 to 0.47. A few
hundred or thousand songs cost under a second either way. **Sections** are placed by their mean
coordinates in the space ([Sections as points](#sections-as-points)), already the space's
components, as for the 3D view's beats.

### Settings for a few hundred points

A library has hundreds or thousands of songs where a space has a million beats, so the layouts are
fitted on every point (no sample, nothing placed afterwards) with smaller neighbourhoods. With
$`n`$ points:

| Layout | Neighbourhood | Other settings |
|---|---|---|
| UMAP | $`\min(15, n-1)`$ neighbours | minimum distance 0.1; umap-learn's 0.6 pipeline |
| densMAP | $`\min(15, n-1)`$ neighbours | minimum distance 0.1; the 0.5 pipeline, which keeps distances a little better |
| PaCMAP | $`\min(10, n-3)`$ neighbours, at least 2 | mid-near ratio 0.5, far ratio 2 |
| t-SNE | perplexity $`\min\bigl(30, (n-1)/3\bigr)`$ | exaggeration 1, dof 1; Barnes–Hut; one thread below 2 000 points |

Each starts from the **PCA map** (its first two or three coordinates, scaled so that the largest
reaches ±10; for t-SNE, openTSNE's convention of a first axis with standard deviation
$`10^{-4}`$), as the 3D view's layouts start from the first components (Kobak & Linderman 2021:
a PCA start helps both keep the large-scale arrangement), and with a **fixed seed**, so the same
perspective gives the same map every time. With fewer than **10** points a neighbourhood is most
of the set and the PCA map is shown instead, with a note. On the development library UMAP's 0.6
pipeline kept slightly more neighbours on songs than the 0.5 one (0.43 against 0.42 on
*Everything*) and densMAP's 0.5 pipeline kept the far distances slightly better on *Timbre* and
*Sound states* (ρ far 0.68 and 0.64 against 0.63 and 0.60): differences of a few hundredths, which
agree with the 3D view's choice.

### Turning onto the PCA map

A neighbour layout is defined only up to a rotation, a reflection and a scale: its objective
depends on distances between points alone. Started from the PCA map it lands roughly in its
orientation, but its axes may swap or flip, and its scale is its own. So that switching between
layouts keeps the songs on about the same side, each layout is **turned onto the PCA map** by
orthogonal Procrustes analysis (Schönemann 1966; Gower & Dijksterhuis 2004). With $`Y`$ the
layout and $`P`$ the PCA map ($`n \times m`$, $`m`$ = 2 or 3), both centred column by column
($`\tilde Y`$, $`\tilde P`$), the rotation or reflection $`R`$ and the scale $`s`$ that bring the
layout closest to the map,

```math
(\hat R, \hat s) = \arg\min_{R^{\top} R = I,\; s > 0} \bigl\lVert s\, \tilde Y R - \tilde P \bigr\rVert_F^2 ,
```

come from the singular value decomposition $`\tilde Y^{\top} \tilde P = U \Sigma V^{\top}`$:

```math
\hat R = U V^{\top}, \qquad \hat s = \frac{\mathrm{tr}\, \Sigma}{\lVert \tilde Y \rVert_F^2} ,
```

and the map shown is $`\hat s\, \tilde Y \hat R + \bar{\mathbf p}`$, with $`\bar{\mathbf p}`$ the
PCA map's centre. Rotating, reflecting and scaling change no distance ratio, so the layout's
neighbours and measures are those of the fitted one. After alignment the layouts still differ from
the PCA map in shape (the residual $`\lVert \hat s \tilde Y \hat R - \tilde P \rVert_F^2 / \lVert \tilde P \rVert_F^2`$
is 0.38–0.50 on *Everything*), as they should: that difference is what they show.

### Reading a neighbour map

The status line says how faithful the map shown is, for the PCA map too, with the measures of the
3D view ([How faithful a layout is](spaces.md#how-faithful-a-layout-is)): **neighbours kept**
(of each point's 10 nearest in the full vectors, the share also among its 10 nearest on the map),
and **ρ** and **ρ far**, the Spearman correlation between full and map distances over all pairs
and over the far half of them. They are computed on the points themselves, exactly up to 2 000
points (and on samples above).

A neighbour map's axes are titled by the layout (*t-SNE 1*, *t-SNE 2*), with no variance share: its
axes carry no ordered part of the variance. The words beside them and the **arrows** are computed
as for the PCA map, each column's correlation $`r_{jk}`$ with each coordinate $`y_{\cdot k}`$ of the
map ([Correlations and the biplot arrows](#correlations-and-the-biplot-arrows)); but on a map that
is not a linear projection, $`r_{j1}^2 + r_{j2}^2`$ is only the share of column $`j`$ that a linear
function of the map's coordinates can explain. How much of each column the two coordinates hold
was measured on *Everything*: linearly, the 20 best-held columns 0.79 on the PCA map and 0.70–0.75 on
the neighbour maps; locally (predicting each column from its 10 nearest points on the map,
cross-validated), 0.76 and 0.72–0.76, and over all columns 0.35 on the PCA map against 0.37–0.43.
So the arrows still point the way the strongest statistics grow, a little less faithfully, and a
statistic is read best on a neighbour map by **colouring** the points by it.

### On the library

On the development library (517 songs by 25 artists, feature version 7; the "all" space with 64
states for *Sound states*), in 2D; each cell gives neighbours kept / ρ far / the same-artist share
among each song's 10 nearest on the map, and the second column that share in the full perspective:

| Perspective | Full | PCA | UMAP | densMAP | PaCMAP | t-SNE |
|---|---|---|---|---|---|---|
| Everything | 0.46 | 0.20 / 0.73 / 0.23 | 0.42 / 0.38 / 0.43 | 0.35 / 0.45 / 0.38 | 0.38 / 0.38 / 0.43 | 0.45 / 0.49 / 0.44 |
| Dynamics | 0.37 | 0.31 / 0.88 / 0.22 | 0.53 / 0.36 / 0.33 | 0.48 / 0.58 / 0.32 | 0.49 / 0.34 / 0.32 | 0.59 / 0.50 / 0.35 |
| Timbre | 0.39 | 0.20 / 0.82 / 0.19 | 0.37 / 0.52 / 0.34 | 0.34 / 0.65 / 0.31 | 0.34 / 0.31 / 0.33 | 0.43 / 0.48 / 0.39 |
| Spectrum | 0.34 | 0.33 / 0.95 / 0.19 | 0.46 / 0.74 / 0.31 | 0.42 / 0.82 / 0.29 | 0.44 / 0.81 / 0.29 | 0.51 / 0.66 / 0.33 |
| Harmony | 0.12 | 0.17 / 0.44 / 0.09 | 0.41 / 0.16 / 0.11 | 0.34 / 0.51 / 0.11 | 0.38 / 0.13 / 0.11 | 0.45 / 0.26 / 0.12 |
| Sound states | 0.37 | 0.16 / 0.63 / 0.20 | 0.46 / 0.64 / 0.33 | 0.40 / 0.65 / 0.33 | 0.42 / 0.62 / 0.34 | 0.51 / 0.63 / 0.35 |
| Modulation | 0.36 | 0.33 / 0.82 / 0.20 | 0.50 / 0.58 / 0.34 | 0.47 / 0.69 / 0.31 | 0.48 / 0.51 / 0.32 | 0.55 / 0.58 / 0.34 |

The neighbour layouts keep 1.4–3 times as many neighbours as the PCA map, and a song's nearest on
the map are then by its own artist about as often as in the full perspective. The price is the
large-scale arrangement, ρ far falling from 0.44–0.95 to 0.13–0.82: least for densMAP (whose
density term keeps the sizes of regions, and with them distances) and t-SNE, most for UMAP and
PaCMAP. *Sound states* is the exception: its PCA map keeps the far distances no better than the
neighbour maps, so they cost nothing there. **t-SNE** keeps the most neighbours in every
perspective, **densMAP** the far distances best among the four; in 3D every method gains a little in
the same order (*Everything*: PCA 0.30 / 0.80 / 0.27, t-SNE 0.50 / 0.51 / 0.47). **Sections** gain
the most: on the PCA map a section keeps 8 % of its neighbours (16 coordinates shown in 2), so how
a song's and an artist's sections gather cannot be seen; t-SNE keeps 53 %, and the shares of the
same song (0.31) and the same artist (0.56) among a section's nearest on the map are those of the
space (0.31 and 0.57).

Three further findings shaped the choices:

- **Small selections.** On random subsets (the perspective recomputed on each; neighbours kept among
  5), the PCA map keeps the most with 12 songs (0.80 against 0.63–0.77) and as many with 25; from
  50 songs the neighbour layouts gain (t-SNE 0.58 against 0.43 at 50, 0.52 against 0.32 at 100).
  The status line's measures show which is the case for the selection at hand.
- **Stability.** A seeded layout is reproducible. Between seeds t-SNE gives the same map (started
  from the PCA map), UMAP and PaCMAP share about two thirds of each song's 10 nearest, densMAP half.
  When the perspective changes, a neighbour map is redrawn rather than adjusted: ticking *Sound
  states* beside *Everything* changes 8 % of the songs' nearest in the full vectors and 11 % on the
  PCA map, but a third to a half on the neighbour maps.
- **What was not added.** Metric multidimensional scaling (Kruskal 1964; Borg & Groenen 2005),
  which New ideas proposed (§3.5), minimises
  the stress $`\sum_{i<j} \bigl(d_{ij} - \lVert \mathbf y_i - \mathbf y_j \rVert\bigr)^2`$, a sum that
  the large distances dominate, which is what PCA keeps already: on the library its maps kept
  neighbours within 0.06 of the PCA map's and far distances within 0.03 (except *Harmony*, ρ far
  0.44 → 0.65). Nor the Jensen–Shannon distance between state histograms, proposed with it: the
  *Sound states* item's square-root shares give $`\sqrt 2`$ times the Hellinger distance, which on
  the 517 songs agrees with the Jensen–Shannon distance at Spearman ρ 0.998 and gives the same 10
  nearest songs for 92 % of them.

## Axes layout

The *Axes* layout places the songs on chosen statistics directly, in their units, with no PCA: any
scalar measure's median, 10th or 90th percentile, tonal clarity, the strongest pitch class's share,
tempo, duration, the year from the tags, or a form measure in the current space. It answers a precise question (are the faster songs
also the louder ones?) where the Map layout shows the main ways the songs differ.

## Nearest songs

The **nearest songs** to a song are those at the smallest Euclidean distance between the full
perspective vectors $`\tilde{\mathbf{x}}`$, with all ticked items and not only the axes shown:
the map is a projection that may put far-apart songs side by side, the distance is not.

## Point size

The Map's points were 8 pixels across whatever their number. On the library that crowds them. In a
map of 900 × 600 pixels, the median gap from each song to its nearest neighbour on screen is 9 pixels
on the PCA map and on t-SNE, but 3.3 pixels on UMAP, which packs neighbours tightly. So 43 % of the
songs touch a neighbour on PCA and t-SNE, and 85 % on UMAP. The 4 983 sections are 1–2 pixels apart
in every layout, and 97–99 % of them touch.

A size from the number of points, such as $`c\sqrt{A/n}`$ for a plot of area $`A`$, cannot tell UMAP's
517 songs from t-SNE's: the same $`n`$, three times as crowded. **Auto** therefore sizes the points by
the gaps themselves. With $`g_i`$ the distance in pixels from point $`i`$ to its nearest neighbour,
among the points inside the view,

```math
s = \mathrm{clip}\bigl(0.6 \cdot \mathrm{median}_i\, g_i,\; 3,\; 8\bigr)\ \text{pixels},
```

found with a k-d tree (`scipy.spatial.cKDTree`; milliseconds for thousands of points). Points touch
when their gap is below $`s`$, so with $`s = 0.6\,\tilde{g}`$ for the median gap $`\tilde{g}`$, well
under half of them touch whenever the gaps are evenly spread. On the library, 23–24 % of the songs touch on PCA and t-SNE (5.3 pixels), and 44 % on UMAP (held at 3 pixels).
Sections stay crowded at 3 pixels (73–96 %) until you zoom in. Because only the points in view
count, zooming in widens the gaps and the points grow, up to 8 pixels. In 3D the gaps are measured
between the projected points on screen, again after each turn or zoom. Checked songs are drawn
3 pixels larger. The size is recomputed 120 ms after the view stops moving, and only redrawn when
it changes by a quarter of a pixel or more.

Code: `auto_point_size` in `gui/map_panel.py`. Shown: the Map's **Size** box, *Auto* or 1–16 pixels.

## Groups

Artist, album and decade (from the year tag) are read from the tags; genre tags are split at `;`,
`/` and `,` and compared ignoring case, so a song can be in several genres. *Selection* groups are
your other selections (not *All music*). Songs without the tag form a group of their own, listed
last. A group's **outline** is the convex hull of its songs (`scipy.spatial`, Qhull), the smallest
convex shape that contains them all: in 2D a polygon (a segment for two songs or songs in a line);
in 3D a surface, drawn with the edges between faces that do not lie in one plane. Groups with
exactly the same songs share one outline. A hull follows the extreme songs, so one atypical song can
stretch its group's outline a long way.

## Distance matrix

The **distance matrix** shows the distances between all songs in the perspective, $`d_{ab} = \lVert \tilde{\mathbf{x}}_a - \tilde{\mathbf{x}}_b \rVert`$, as an image. In an arbitrary order it
would be noise; the songs are therefore **ordered** so that groups of similar songs are adjacent and
show as bright square blocks on the diagonal.

The order comes from **hierarchical clustering** with **average linkage** (UPGMA; Sokal &
Michener 1958). Starting with every song as its own cluster, the two closest clusters are merged
repeatedly, the distance between two clusters $`A`$ and $`B`$ being the mean distance between their
members,

```math
d(A, B) = \frac{1}{|A|\,|B|} \sum_{a \in A} \sum_{b \in B} d_{ab},
```

until one cluster remains: a binary tree whose leaves are the songs. Any order of the leaves in which
each cluster's songs are contiguous is consistent with the tree, and there are $`2^{n-1}`$ of them
(each merge can put either side first). The **optimal leaf ordering** (Bar-Joseph, Gifford &
Jaakkola 2001) chooses, among those, the one that puts neighbouring leaves as close as possible,
minimising

```math
\sum_{l=1}^{n-1} d_{o_l \, o_{l+1}}
```

over the orders $`o_1, \dots, o_n`$ allowed by the tree. The matrix is limited to 1 500 songs (2
million cells, and the ordering grows with the cube of the number of songs).

## Sections as points

`analysis/form.py: song_sections`; the Map's *Points* choice.

A song's summary blurs its parts together: a song with a quiet verse and a loud chorus is, on
average, moderately loud. New ideas proposed placing **sections** of songs instead (§2), so that a
chorus can be found near another song's chorus even when the two songs differ as wholes. The
sections are the song's [labelled parts](inside-one-song.md#labelled-structure), the same in every
space, each with at least **8** audible beats (4 129 sections of 542 songs, about 8 a
song). A section is named "Song [B2]": its song, its letter, and, for a letter that comes back, the
time it plays (B2 is part B's second time), as in song walks.

A section is described in one of two ways. Its **sound** is the mean of its audible beats'
coordinates in the space,

```math
\mathbf{m}_P = \frac{1}{|P|} \sum_{i \in P} \mathbf{x}_i ,
```

over the audible beats $`i`$ of part $`P`$. Its **role** is that sound relative to its song's, the
mean $`\bar{\mathbf{x}}`$ of all the song's audible beats,

```math
\mathbf{r}_P = \mathbf{m}_P - \bar{\mathbf{x}} ,
```

which says how the section stands out from the rest of its song (louder, brighter, busier…)
whatever the song sounds like. The points are centred and placed as songs are in the Map layout
(PCA, in 2D, 3D or the distance matrix), with no further standardising or weighting: the space's
coordinates are already standardised and weighted by block ([Spaces](spaces.md#spaces)), so
distances between sections are distances in the space. The axes are named from the space's
components, the arrows are its components, and the nearest sections are the nearest in the space's
16 coordinates. The Axes layout is not offered for sections: its statistics are per song, and would
stack a song's sections on one point. Sections take their song's groups (artist, album…), and two
groupings are added: by song and by part letter.

Other descriptions were compared in M23's spike: for each section, its 10 nearest sections, the
share from the same song (by chance 0.8 %), the share of those with the same letter, and among the
others the share from the same artist (by chance 7.1 %). The parts were those of that time, with three letters:

| Description of a section | Same song | …of which same letter | Same artist (other songs) | First section of another song (median rank) |
|---|---|---|---|---|
| Mean of its beats' coordinates (*sound*) | 35 % | 75 % | 47 % | 2 |
| Mean and spread | 35 % | 75 % | 49 % | 2 |
| √ shares of its states | 28 % | 74 % | 42 % | 1 |
| Mean of its context coordinates | 29 % | 64 % | 45 % | 1 |
| Mean minus its song's mean (*role*) | 14 % | 97 % | 18 % | 1 |

Adding the spread, or describing a section by its states or its context, changes little, so the
mean is kept. Sections do not form islands of their own songs: the nearest section of another song
is usually the first or second neighbour. By their sound, sections gather by artist, 6–7 times
chance (Wes Montgomery's *Besame Mucho* with its second take and with *Canadian Sunset*, Purcell's
anthems with each other and with *Carmina Burana 03*). By their role they gather far less by artist
(18 %, 2.5 times chance), since the song's own sound is taken out, while the same song's sections
with the same letter still find each other (97 %): the role is a property of the section within its
song, shared across songs and artists.

With M40's forms, on 542 songs, the picture is the same: by sound 21 % of the nearest are from the same song (chance 0.2 %) and 31 %
of the others from the same artist (chance 3.6 %); by role 6 % and 11 %.

---

← [Across songs and state statistics](across-songs.md) · [Contents](index.md) · [Song statistics](song-statistics.md) →
