[How it works](index.md) › Across songs and state statistics

# Across songs and state statistics

## Across songs

The previous page looked inside one song. This one compares songs with each other, at three
scales. At the smallest, a **passage** of a few beats is looked for anywhere in the library
(*Similar passages*), by its sound or by its chords. In between, two whole songs are laid side by side, moment against moment, and
the best way to match their courses is found (*Compare two songs*). At the largest, a song is
reduced to the mixture of sound states it is made of, ignoring order, and songs with similar
mixtures are listed (*Similar songs*). The Audition decks then let the results be heard side by
side, which needs some care so that the comparison is fair (*Listening side by side*). The second
part of the page describes the statistics computed for the sound states of a space.

All comparisons work in the current space, on the coordinates $`\mathbf{x}_i`$ of the segments
(see the [notation](index.md#notation)); the background is in Müller (2021) and, for comparing songs
by their sound, Knees & Schedl (2016).

### Similar passages

`analysis/neighbors.py`.

Comparing single beats is unreliable: one isolated chord or drum hit can sound like a beat of almost
any song with the same instruments. A match is more meaningful if it holds for a short sequence. A
**passage** is therefore **4 consecutive segments**, and its vector is the concatenation of their
first **12 components** (fewer for spaces with fewer components): for the passage starting at
segment $`i`$,

```math
\mathbf{p}_i = \bigl(\mathbf{x}_i^{(12)},\, \mathbf{x}_{i+1}^{(12)},\, \mathbf{x}_{i+2}^{(12)},\, \mathbf{x}_{i+3}^{(12)}\bigr) \in \mathbb{R}^{48},
```

where $`\mathbf{x}^{(12)}`$ keeps the first 12 components. The squared Euclidean distance between
two passages is then the sum of the squared distances between their beats, taken in order,

```math
\lVert \mathbf{p}_i - \mathbf{p}_j \rVert^2 = \sum_{r=0}^{3} \bigl\lVert \mathbf{x}^{(12)}_{i+r} - \mathbf{x}^{(12)}_{j+r} \bigr\rVert^2 ,
```

so two passages are close only if they agree beat by beat over the whole sequence. The first 12
components carry most of a space's variance, and leaving out the rest keeps the vectors short.

Passages that touch silence are excluded from the index: all silences sound alike, so they would
only match each other (see [Silence](analysis.md#silence)). Passages starting at every segment of
every song (overlapping) are indexed for **nearest-neighbour search** by Euclidean distance
(scikit-learn's `NearestNeighbors`, which picks a tree or brute force; the search is exact). The
index takes a fraction of a second for a few tens of thousands of passages, and a search a few
milliseconds. The query is the passage starting at the segment playing (or clicked), within its
song; it may contain silence.

From the nearest candidates, the list is filtered, in order of increasing distance, so that it
shows variety rather than one song many times over:

- it keeps at most *Max per song* matches per song (2 by default);
- a candidate less than **8 s** from a match already kept in the same song is skipped, so one
  passage found at several neighbouring beats counts once (the closest of them is kept);
- the source song is excluded unless *Same song too* is on, and then its matches must be at least
  8 s from the source.

The candidates fetched are the nearest $`\max(50 \times \text{shown}, 500)`$; if filtering leaves
fewer matches than asked for (15 by default), the search is widened fourfold, up to 200 000
candidates.

### The same chords

`analysis/same_chords.py`.

Songs that sound nothing alike can go through the same chords: a motet by Vivaldi and *Mr. Bojangles*, for instance. The search above cannot tell, as
it compares sound, and in one key. For songs whose [chords](chords.md) are known, heard by networks or read from their separated parts, *Similar passages* can go by these instead.

A passage is here **16 beats**, about four bars, since chords change every four beats or so. Reading them is unsure, and comparing their names would treat a guess like a certainty. So what is compared
is the chance $`p_b(c)`$ of each of the 25 chords $`c`$ at beat $`b`$, given the whole song. If the first passage is moved up by $`r`$ semitones, beat $`b`$ of the one and $`b'`$ of the other have the same chord with the chance

```math
a_r(b, b') = \sum_{c} p_b(c - r)\, p_{b'}(c) ,
```

where $`c - r`$ is the same chord $`r`$ semitones lower ("no chord" stays as it is). It is near 1 where both are sure of the same chord, and low where they differ or where one of them is unsure. The **agreement** of the passages starting at
$`i`$ and $`j`$ is the mean of it along their 16 beats, in the key that suits them best:

```math
A(i, j) = \max_{r}\ \min\Bigl( \sum_{k=0}^{15} u_k\, a_r(i + k, j + k),\ \sum_{k=0}^{15} v_k\, a_r(i + k, j + k) \Bigr) .
```

The weights $`u_k`$ and $`v_k`$ are one over the number of beats that the chord of the first and of the second passage lasts there (at least 2, as a chord of one beat is often a slip), made to add up to 1. Every chord thus counts
the same. In a plain mean, eight beats of G among C, D and G would be matched by anything that stays on G; the lower of the two sums keeps this from happening either way round.

- All passages of all these songs of the space are compared, one by one, in the twelve keys: 0.08 s for 309 000 passages. The chords are worked out from what is stored when first asked for (4 s for 680 songs), and kept while the program runs.
- The list is thinned out like the other one: *Max per song*, 8 s apart.
- A passage on a single chord is not searched for: it has no sequence, and anything that holds a chord would match.

**How far to trust it.** On 22 songs with published chords, the first match has the right sequence in 33 % of the passages for which another song has it at all; comparing the pitch classes of the mix finds 10 %. That was with the chords read from the notes of the parts; the networks' are better (below). By ear, over eight sung passages, the
voice fitted the accompaniment of the match in seven, and that of a random passage in one ([New ideas §13.9](../new-ideas/instruments.md#139-spike-chords-from-the-parts)). Those eight had an agreement of 55 % or more, and most passages have no such match: about a third of the sung
ones reach **60 %**, and under that the list shows its matches in grey. For the same song in another recording, the search by sound is the better one: tune and playing are alike there too.

What the chords are read from matters more than anything else here. The first match is right, when a right one exists, in ([M46](../gui-plan/m46.md)):

| Chords | Pop and rock, 22 songs | Jazz, 65 recordings |
|---|---|---|
| From the notes of the parts | 29 % | 4 % |
| Heard by BTC | 38 % | 11 % |
| **Heard by Tsumugi and BTC** | **48 %** | **19 %** |

The passages are more than in the first trial, 1184 and 1479, and the published chords are read with more kinds, so the first row is not quite its 33 %. BTC learnt from some of the pop songs, which flatters it there. The passages are compared by what is heard in each of them, without the [help of the song's other rounds](chords.md#with-the-other-rounds): that makes a chord right more often, but the first match no better, 43 % in pop and 19 % in jazz. In jazz one match in five is right, so listen before believing it. Matches of 60 % or more are twice as many with
the networks: over random passages of the development library, 33 % have one, against 16 %.

### Compare two songs

`analysis/align.py`.

Comparing two whole songs raises a question the passage search avoids: *which moment of one song
corresponds to which moment of the other?* Two versions of a song, or two songs built alike, follow
the same course at different speeds, with sections of different lengths, an extra verse or a longer
intro. The comparison therefore has two parts: an image of how every moment of A resembles every
moment of B, and a path through that image that matches the two courses.

#### Cross-similarity

For two songs A and B, each first averaged down to at most **1500** segments if longer (consecutive
segments pooled, as for the self-similarity matrix), the **cross-similarity** image is the cosine
similarity between every segment $`\mathbf{a}_i`$ of A and every segment $`\mathbf{b}_j`$ of B
(Foote 1999; Serrà et al. 2008 use it for cover songs):

```math
C^{\text{sim}}_{ij} = \frac{\mathbf{a}_i^{\top} \mathbf{b}_j}{\lVert \mathbf{a}_i \rVert \, \lVert \mathbf{b}_j \rVert} .
```

Unlike the self-similarity matrix, the coordinates are **not** re-centred on the two songs: they are
already centred on the library, so the cosine measures how two moments depart from the library's
average sound in the same direction. Re-centring on two similar songs would subtract what they have
in common and exaggerate the differences that remain. A section that A and B share shows as a
bright stripe, parallel to the diagonal when they share it at the same tempo.

#### Dynamic time warping

The **alignment** is a **dynamic time warping** (DTW) path (Sakoe & Chiba 1978; Müller 2007), found
on the matrix of Euclidean distances between the segments,

```math
c_{ij} = \lVert \mathbf{a}_i - \mathbf{b}_j \rVert ,
\qquad 1 \le i \le n, \; 1 \le j \le m .
```

A **warping path** is a sequence of cells $`(i_1, j_1), \dots, (i_L, j_L)`$ that starts at
$`(1, 1)`$, ends at $`(n, m)`$ and moves by one of three steps, $`(1, 1)`$, $`(1, 0)`$ or
$`(0, 1)`$: both songs advance, or only one of them does while the other lingers. It is therefore
monotonic (neither song ever goes back) and continuous (no moment is skipped). DTW finds the path
with the lowest total distance $`\sum_l c_{i_l j_l}`$ by dynamic programming: the accumulated cost

```math
D_{ij} = c_{ij} + \min\bigl(D_{i-1,\,j-1},\; D_{i-1,\,j},\; D_{i,\,j-1}\bigr),
\qquad D_{11} = c_{11},
```

is computed for every cell (with $`D = \infty`$ outside the matrix), and the path is traced back from
$`(n, m)`$ by following, at every cell, the predecessor that achieved the minimum
(`librosa.sequence.dtw` with its default steps and weights). This costs $`O(nm)`$ time, about
2 million cells for two songs of 1500 segments.

#### Subsequence DTW

Ordinary DTW must match the whole of A with the whole of B. That is wrong when one recording
*contains* the other: a song against a whole album in one file, or a single edit against an
extended version. If one song has at least **1.8 times** as many segments as the other,
**subsequence DTW** (Müller 2007) is used instead: the shorter song, say of $`n`$ segments, may
start and end anywhere in the longer one, of $`m`$. The recursion is the same, but starting is free
along the longer song (its first row is not accumulated) and the path ends wherever the full
shorter song is matched most cheaply:

```math
D_{1j} = c_{1j} \quad (1 \le j \le m),
\qquad
j^{*} = \arg\min_{j} D_{nj} .
```

The path traced back from $`(n, j^{*})`$ locates the shorter song inside the longer recording.

#### Alignment cost

A DTW total grows with the path's length, which depends on the songs' lengths, so it cannot be
compared between pairs. The reported **alignment cost** is instead the mean distance along the path,
relative to the typical distance between the two songs, the median of the whole matrix:

```math
\text{cost} = \frac{\frac{1}{L} \sum_{l=1}^{L} c_{i_l j_l}}{\mathrm{median}_{i,j} \, c_{ij}} .
```

Since the path is the cheapest one, the cost is below 1 even for unrelated songs. Over all 12 880
pairs of a 161-song library (15 artists, the *all* space), its median was 0.88, whether or not the
songs shared an artist (0.86 and 0.88), with 10 % of pairs below 0.67 and 10 % above 0.96.

The cost says **how closely the path fits**, not whether the songs share material. Only the
strongest shared material stands out: an opening chorus and its reprise in the same work scored
0.39, the lowest of all pairs. Alternate takes of three jazz tunes scored 0.67–0.73 and two
versions of one march 0.69, between the 10th and the 22nd percentile, among unrelated pairs. Asked
to find each version's partner among the 160 other songs, the cost ranked it between 2nd and 47th.
A path must cross both songs whole, so a few shared bars are diluted by everything around them,
and two songs with a narrow range of sounds have a cheap path whatever they play. Cross-recurrence
(which beats of A are among the nearest of B's and the other way round, and how long those
matches run along a diagonal) found every one of these versions first; see
[New ideas §12.3.5](../new-ideas/dynamical-systems.md#1235-cross-recurrence-of-two-songs).

The path is a list of matching times (in A, in B). *Jump to aligned* interpolates it linearly to
find the moment of the other song matching the current one; outside the aligned stretch (in the
part of a long recording the shorter song was not matched to) there is no match. The Timelines use
the same path to draw several songs on a reference song's time
([Inside one song](inside-one-song.md)).

### Similar songs

`analysis/states.py`.

The coarsest comparison ignores time altogether: a song is reduced to the **proportions** of the
sounds it is made of. With the sound states of the space ([Sound states](sound-states.md)), each
song $`s`$ gets a **state histogram**, the fraction of its non-silent time spent in each state,
every segment weighted by its duration $`\tau_i`$:

```math
h_s(k) = \frac{\sum_{i \in s,\; z_i = k} \tau_i}{\sum_{i \in s,\; z_i \ge 0} \tau_i},
\qquad k = 0, \dots, K-1 .
```

This is the "bag of frames" view of a song (Aucouturier & Pachet 2002; Aucouturier, Defreville &
Pachet 2007), with states as the vocabulary. Two histograms $`p`$ and $`q`$ are compared by the
**Jensen–Shannon divergence** (Lin 1991), the average Kullback–Leibler divergence of each from their
mixture $`m = \tfrac12 (p + q)`$, here in bits:

```math
\mathrm{JSD}(p, q) = \tfrac12 \sum_k p_k \log_2 \frac{p_k}{m_k} + \tfrac12 \sum_k q_k \log_2 \frac{q_k}{m_k},
\qquad
d_{\mathrm{JS}}(p, q) = \sqrt{\mathrm{JSD}(p, q)} ,
```

with $`0 \log 0 = 0`$. Unlike the Kullback–Leibler divergence itself, it is symmetric and finite
even when one song uses a state the other never does. With base-2 logarithms it lies between 0
(identical histograms) and 1 (no state in common), and its square root, the **Jensen–Shannon
distance**, is a true metric (Endres & Schindelin 2003). The list shows the songs nearest by that
distance (20 by default), with *Similarity* = $`1 - d_{\mathrm{JS}}`$.

The comparison ignores order and tempo: two songs are similar if they are made of the same sounds in
the same proportions, wherever those sounds occur in them. Sending the list to the decks cues the
song and the first five similar songs each at its most typical moment (below).

### Listening side by side

`audition.py`.

Numbers say that two songs or passages are close; only listening says whether they *sound* alike.
The Audition decks play several songs from chosen moments (cues), and let one switch between them
instantly, hear them in turn, or mix them. Three things make such comparisons fair: a switch must
land at the corresponding moment of the other song, it must not click, and the louder of two
excerpts must not win just by being louder.

#### Decks and the mixer

Each deck's excerpt (from 2 s before the cue to two minutes after it) is decoded by ffmpeg to
44.1 kHz stereo and kept as 16-bit samples. A mixer renders blocks of samples on demand, as the
audio device asks for them. It runs in its own thread, so a busy window cannot starve the sound; the
device holds 80 ms, which is also how late a switch is heard.

Every deck has an **origin** $`o`$: the sample count at which its offset from the cue was zero.
At sample count $`t`$ (since the last restart), at the rate $`F = 44\,100`$ Hz, the deck plays its
excerpt at the song time

```math
\text{song time} = \text{cue} + \Bigl(\frac{t - o}{F} \bmod \text{loop}\Bigr),
```

the modulo applying only when the deck loops. The three modes only move origins and gains:

- **Switch** gives the new deck the old one's origin, so it resumes at the same offset from its own
  cue. For aligned decks, the origin is set so the new deck resumes at the time the DTW path
  matches with the old one's current time.
- **Sequence** plays each deck in turn (8 s each by default), and sets a deck's origin when its turn
  starts, so each turn starts at the cue.
- **Mix** plays all decks together, each with its volume, pan, mute and solo, and leaves the origins
  at zero.

Audio is never resampled to follow an alignment, since that would change the pitch: the alignment
only decides where a deck resumes. Gains move linearly over 10 ms, which makes every switch a short
crossfade; loops and the excerpt's end fade over 4 ms against clicks. The sum passes a **soft
limiter**, unchanged below 0.8 and bent smoothly towards 1 above:

```math
y = \begin{cases} x & |x| \le 0.8, \\ \mathrm{sgn}(x)\Bigl(0.8 + 0.2 \tanh\dfrac{|x| - 0.8}{0.2}\Bigr) & |x| > 0.8, \end{cases}
```

so several decks mixed together never exceed full scale.

#### Loudness matching

Listeners tend to prefer the louder of two otherwise similar sounds, so decks are brought to the
same **loudness**. An excerpt's loudness is measured over its loop, or over the first 30 s from the
cue, with the gating of EBU R128 / ITU-R BS.1770 but without its K-weighting filter. The two
channels are averaged, the signal is cut into blocks of 0.4 s (consecutive, not overlapping), and
each block's mean power $`P_b`$ and level $`\ell_b = 10 \log_{10} P_b`$ are computed. Two gates
then leave out the quiet blocks: an absolute one, keeping the set $`J_1`$ of blocks above −70 dB,
and a relative one, keeping the set $`J_2 \subseteq J_1`$ of blocks above a level 10 dB below the
average of $`J_1`$:

```math
\Gamma = 10 \log_{10}\Bigl(\frac{1}{|J_1|} \sum_{b \in J_1} P_b\Bigr) - 10,
\qquad
J_2 = \{ b \in J_1 : \ell_b > \Gamma \},
\qquad
\text{loudness} = 10 \log_{10}\Bigl(\frac{1}{|J_2|} \sum_{b \in J_2} P_b\Bigr) .
```

The gates keep pauses and fades from lowering the figure, so that it describes the music while it
plays. *Match loudness* brings every deck to −20 dB, with a gain of $`-20 - \text{loudness}`$ dB,
limited to −24…+12 dB.

#### Beat loops and the most typical moment

*Beat loops* use the song's stored beat segments: the cue snaps to the start of the segment it
falls in, and the loop ends $`n`$ segments later (past the song's last beat, the median beat length
is used). The **most typical moment** of a song is the non-silent segment nearest to the song's mean
coordinates in the current space, both taken within the middle 80 % of the song (so that intros and
fades are left out): the moment that sounds most like the song as a whole.

## State statistics

`gui/state_info.py`, shown in the State map and the States panel.

A space's sound states ([Sound states](sound-states.md)) are numbered, not named. To make them
useful, the program computes, once per space and selection, a few statistics that describe each
state: how much of the music it covers, what it sounds like, how it continues, and where to hear
it. They are shared by the views (State map, States panel, tooltips). Throughout, $`z_i`$ is the
state of segment $`i`$ ($`-1`$ for silence) and $`\tau_i`$ its duration.

### Share

The **share** of state $`k`$ is the fraction of the selection's non-silent time spent in it:

```math
\pi_k = \frac{\sum_{i : z_i = k} \tau_i}{\sum_{i : z_i \ge 0} \tau_i} .
```

The tooltips also give the number of songs that spend more than 1 % of their time in the state, and
the three songs that use it most (by their state histograms, above).

### Profile

The **profile** of a state places it on six scalar measures (loudness, brightness, noisiness,
rhythmic activity, loudness variation and register), each as a **mean percentile rank**. Over the
non-silent segments of the selection, $`N`$ of them, each segment's value of a measure gets its rank
$`r_i \in \{0, \dots, N - 1\}`$ from lowest to highest, scaled to $`[0, 1]`$; the state's profile is
the mean over its segments (each counting once, whatever its duration):

```math
\text{profile}_k = \frac{1}{|\{i : z_i = k\}|} \sum_{i : z_i = k} \frac{r_i}{N - 1} .
```

It is near 0 when the state's segments are among the lowest of the selection, near 1 when they are
among the highest, and 0.5 is typical. Ranks make measures in different units comparable. The tooltips show it as
"Percentile".

### Stays and moves on to

The states of consecutive segments are counted: $`c_{kj}`$ is the number of times a segment in state
$`k`$ is directly followed by one in state $`j`$, counting only pairs within one song and both not
silent (changes into or out of silence and across song boundaries are left out). Then:

**Stays** is the fraction of a state's segments followed by the same state,
$`c_{kk} / \sum_j c_{kj}`$: how long the state tends to last. **Moves on to** is the distribution of
the *changes*, repeats excluded: of the times the state changed, how often it went to each other
state,

```math
P(k \to j) = \frac{c_{kj}}{\sum_{j' \ne k} c_{kj'}}, \qquad j \ne k .
```

This is the transition matrix of the States panel and the links of the State map. Separating the two
matters: most segments are followed by their own state, so a matrix with the repeats included would
be dominated by its diagonal and hide where states go.

### Name

`analysis/state_names.py`. A **name** says what sets a state apart, in the terms of its own space
(for example "around A major, warm, loud"). A state's centre is a point in the space, and a space is
a projection of some measures. So the centre maps back to the measures the space was built from, by
undoing the projection, the block weights and the standardisation in turn: with the centre's
coordinates $`\mathbf{c}`$ (padded with zeros to the PCA's components), the PCA's inverse
$`\mathrm{PCA}^{-1}`$ (which adds back the PCA's mean), the column weights $`w`$, and the columns'
means $`\mu`$ and standard deviations $`\sigma`$,

```math
\mathbf{z} = \frac{\mathrm{PCA}^{-1}(\mathbf{c})}{w},
\qquad
\mathbf{v} = \mathbf{z} \, \sigma + \mu ,
```

entrywise: $`\mathbf{z}`$ are the standardised values of the space's columns at the state's centre,
$`\mathbf{v}`$ the values in the measures' units. Each kind of measure is then put into words by one
or more **descriptors**, a number per state with a word for each end:

- *spectral shape*: the mean standardised level of five frequency regions, from the mel bands whose
  centres fall in them (below 150 Hz, 150–500 Hz, 500 Hz–2 kHz, 2–5 kHz, above 5 kHz): "deep bass" /
  "little bass", "warm" / "lean", "mid-heavy" / "hollow", "forward" / "mellow", "airy" / "muffled";
- *timbre*: the same regions, from the spectral envelope the MFCCs describe. The MFCCs are a cosine
  transform of the log-mel spectrum, so the inverse transform of the state's coefficients relative
  to the space's average (an orthonormal type-II inverse DCT over 64 mel bands) gives the shape of
  the envelope; c0, the level, is not part of the measure, so only the shape is described;
- *harmony*: the key, and "clear harmony" / "blurred harmony" from the ratio of the strongest pitch
  class to the mean of the twelve, $`\max_l v_l / \frac{1}{12}\sum_l v_l`$ (on the chroma clipped at
  0);
- *pitch*: the state's note distribution (its centre squared back into shares, since the measure is
  their square root, and renormalised) gives a register and a spread, the mean and standard
  deviation of the MIDI pitch $`m`$ under those shares $`n_m`$:
  $`\bar m = \sum_m n_m m`$ and $`\sqrt{\sum_m n_m m^2 - \bar m^2}`$, worded "low register" /
  "high register", "narrow range" / "wide range";
- *bass*: how much bass (the sum of the bass's pitch-class shares), "light bass" / "heavy bass";
  and "bass on E" when the state has at least the space's typical amount of bass (the share-weighted
  mean over the states) and one pitch class holds at least 40 % of it;
- *scalar measures*: the standardised value, worded "quiet" / "loud", "dark" / "bright", "tonal" /
  "noisy", "smooth" / "percussive", "steady" / "pulsing", and for the variations "even tone" /
  "shifting tone", "even texture" / "shifting texture", "even rhythm" / "uneven rhythm", and "low
  register" / "high register", "narrow range" / "wide range" (the same words as from pitch, so the
  two merge).

**The key.** A state averages many beats, so its pitch profile looks like a key more than a chord.
Its mean chroma $`\mathbf{v}`$ (clipped at 0) is compared with the 24 major and minor key profiles
of Krumhansl & Kessler (1982), the ratings of how well each pitch class fits a key, as in the
Krumhansl–Schmuckler key-finding method (Krumhansl 1990; Temperley 1999). For C major and C minor
the profiles are

| | C | C♯ | D | E♭ | E | F | F♯ | G | A♭ | A | B♭ | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| major | 6.35 | 2.23 | 3.48 | 2.33 | 4.38 | 4.09 | 2.52 | 5.19 | 2.39 | 3.66 | 2.29 | 2.88 |
| minor | 6.33 | 2.68 | 3.52 | 5.38 | 2.60 | 3.53 | 2.54 | 4.75 | 3.98 | 2.69 | 3.34 | 3.17 |

and the other keys are their rotations. For each key profile $`\mathbf{t}`$, the Pearson correlation
with the chroma is

```math
\rho(\mathbf{t}, \mathbf{v}) = \frac{(\mathbf{t} - \bar t)^{\top} (\mathbf{v} - \bar v)}{\lVert \mathbf{t} - \bar t \rVert \, \lVert \mathbf{v} - \bar v \rVert},
```

and the best key is named ("around A major") if its correlation is at least **0.6**.

**Scoring the descriptors.** Words should say what sets a state apart *in this space*: "loud" means
louder than the space's other states, not loud in absolute terms. So each descriptor $`v_k`$ is
standardised across the states, weighted by their shares $`\pi_k`$:

```math
\bar v = \sum_k \pi_k v_k,
\qquad
s^2 = \sum_k \pi_k (v_k - \bar v)^2,
\qquad
\text{score}_k = \frac{v_k - \bar v}{s} .
```

Spectral shape and timbre speak of the same regions; in a space with both, their scores for a region
are averaged into one. A state's name then takes the key and the bass note, if any, first, and fills
up to **three** words with the descriptors whose score is at least **0.8** in absolute value,
strongest first (the word for the end the score points to). Failing any, it says "rather" and the
strongest word, if its score is above **0.5**; else "middling".

Without the space's model file, states are named from the six-measure profile instead: the words of
every measure above 0.7 ("loud", "bright", "noisy", "percussive", "pulsing", "high register") or
below 0.3 ("quiet", "dark", "tonal", "smooth", "steady", "low register"); failing any, "rather" and
the word of the measure furthest from 0.5, if at least 0.08 from it; else "middling".

### State map positions

The State map draws each state as a node at the **mean display position** (under the current axes)
of its non-silent segments, with a size growing with the square root of its share,
$`6 + 16 \sqrt{\pi_k / \max_j \pi_j}`$ pixels, so that areas, not diameters, follow the shares.
Links join each state to the states it most often moves on to.

### Hearing a state

Clicking a state plays the start of its **longest stretch**: in the playing song if it has one,
otherwise in the song that uses the state most. For a transition, the longest stretch of the first
state directly followed by the second is chosen, starting 4 s before the change (or at the stretch's
start, if it is shorter). The States panel's tours play every stretch of a state in a song (leaving
out blips under 1 s), or the longest stretch in each of up to six songs, or every change from one
state to another, from 4 s before the change to 4 s after it. With Shift, examples from several
songs go to the Audition decks instead.

---

← [Chords](chords.md) · [Contents](index.md) · [Songs as points](songs-as-points.md) →
