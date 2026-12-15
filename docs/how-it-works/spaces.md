[How it works](index.md) › Spaces, axes and layouts

# Spaces, axes and layouts

## Spaces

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

## Reading the components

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

## Display axes

`embedding/axes.py`. X, Y and Z each take any per-segment value: a component of any space, an
axis of a [3D layout](#3d-layouts), an axis of the [Tonnetz](analysis.md#measures), or a scalar measure.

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

## 3D layouts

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
space's full coordinates, as the 3D view shows them ([display axes](#display-axes)), on a reference sample of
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
did no better: see [New ideas §9.4–9.5](../new-ideas/trustworthy-layouts.md).) The PCA view keeps distances but few neighbours: its
three components are under half the space. UMAP and PaCMAP keep more neighbours; densMAP keeps as
many with distances nearly as faithful as PCA's; t-SNE keeps the most neighbours (with few
segments, by far) and the large-scale arrangement the least.

---

← [Analysis: from audio to measures](analysis.md) · [Contents](index.md) · [Sound states](sound-states.md) →
