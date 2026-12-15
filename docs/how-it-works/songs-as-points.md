[How it works](index.md) › 15. Songs as points

# 15. Songs as points

The Map panel shows each song as one point. Three steps: summarise every song, turn the summaries
chosen by the perspective into one vector per song, and place the vectors.

**Summaries** (`analysis/profiles.py`). From the song's stored per-beat features, each beat
weighted by its duration and silent beats left out (the rule of [Silence](analysis.md#6-silence); a song that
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
(see [Storage](storage-and-cost.md#18-storage-and-caching)).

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

---

← [Across songs and state statistics (§13–14)](across-songs.md) · [Contents](index.md) · [16. The shadow voice](shadow-voice.md) →
