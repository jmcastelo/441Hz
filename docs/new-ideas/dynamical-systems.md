[New ideas](index.md) › 12. Songs as dynamical systems

# 12. Songs as dynamical systems

> **Status: spiked on 2026-12-16; partly built as
> [M28](../gui-plan/m28.md)** (recurrence plots and their measures, the repeat period and the longest
> return, the short-scale scaling exponents of ten frame series, *Repeats*, *Stays*, *Repeat length*
> and the loudness and brightness smoothness as song statistics, the song-likeness of walks; see
> [How it works: Recurrence plots](../how-it-works/inside-one-song.md#recurrence-plots) and
> [Scaling exponents](../how-it-works/analysis.md#scaling-exponents)). The rest of the tools below
> were judged in the same spikes and are kept here, with their numbers, for later (12.4).

## 12.1 The Idea

Every song in 441Hz is already a **trajectory**. In a space, each beat is a point
$`\mathbf{x}_t \in \mathbb{R}^{k}`$ ($`k = 16`$ components by default), so a song of $`n`$ audible
beats is a path of a few hundred to about 1 500 points; alongside it run scalar series (loudness,
brightness and the other measures, per beat and, in the per-frame analysis, 43 times a second; the
beat lengths) and a **symbol sequence**, the sound states $`s_t \in \{0, \dots, K-1\}`$. These are
exactly the objects that the theory of dynamical systems studies: an orbit in a state space, an
observable along it, and its symbolic dynamics. The question is which of that field's tools say
something about music that the program does not already say.

Some of it is already in place. The Song panel's **self-similarity matrix** is an unthresholded
recurrence plot (Foote 1999); the labelled structure starts from a **recurrence matrix** of each
beat's nearest beats ([How it works: Labelled structure](../how-it-works/inside-one-song.md#labelled-structure));
and the [form measures](../how-it-works/inside-one-song.md#form-measures) count how much of a song
comes back. But the *repetition* measure has a known blind spot, written into its own definition: a
sound that **stays** for longer than a stretch counts as coming back, so a drone and a loop look
alike. Telling the two apart is the first thing recurrence analysis does.

## 12.2 The Tools

### 12.2.1 Recurrence plots and recurrence quantification

A **recurrence plot** (Eckmann, Kamphorst & Ruelle 1987) marks the pairs of moments at which the
trajectory comes back near where it was. With a threshold $`\varepsilon`$ and a **Theiler window**
$`w`$ (pairs closer in time than $`w`$ beats are left out, since a sound that simply continues is
trivially near itself),

```math
R_{ij} = \begin{cases} 1 & \lVert \mathbf{x}_i - \mathbf{x}_j \rVert \le \varepsilon \ \text{and}\ |i - j| \ge w \\ 0 & \text{otherwise.} \end{cases}
```

The threshold is chosen either per song, so that a fixed share of the pairs recur (the
**recurrence rate** $`\mathrm{RR}`$, here 5 %), or once for the whole library. The plot's texture is
read by **recurrence quantification analysis** (RQA; Zbilut & Webber 1992; Webber & Zbilut 1994;
the review of Marwan, Romano, Thiel & Kurths 2007). Let $`P(l)`$ be the number of diagonal lines of
exactly $`l`$ recurrent points (runs of $`R_{i+m,\, j+m} = 1`$, $`m = 0, \dots, l-1`$) and $`P(v)`$
that of vertical lines of length $`v`$ (runs of $`R_{i+m,\, j} = 1`$), with minimum lengths
$`l_{\min}`$ and $`v_{\min}`$:

| Measure | Definition | In a recurrence plot | Musically |
|---|---|---|---|
| Determinism | $`\mathrm{DET} = \sum_{l \ge l_{\min}} l\, P(l) \big/ \sum_{i,j} R_{ij}`$ | share of recurrences on diagonal lines | passages that come back *as passages*: loops, choruses |
| Mean diagonal | $`L = \sum_{l \ge l_{\min}} l\, P(l) \big/ \sum_{l \ge l_{\min}} P(l)`$ | how long diagonals run | how long a repeat stays a repeat before it parts |
| Longest diagonal | $`L_{\max}`$ | the longest repeat | the longest passage played again |
| Entropy of diagonals | $`-\sum_l p(l) \log_2 p(l)`$, $`p(l)`$ the share of lines of length $`l`$ | the variety of repeat lengths | riffs and whole sections mixed, or one length only |
| Laminarity | $`\mathrm{LAM} = \sum_{v \ge v_{\min}} v\, P(v) \big/ \sum_{i,j} R_{ij}`$ | share of recurrences on vertical lines | **staying** in a sound: drones, pedals, held chords |
| Trapping time | $`\mathrm{TT} = \sum_{v \ge v_{\min}} v\, P(v) \big/ \sum_{v \ge v_{\min}} P(v)`$ | mean vertical length | how long the song lingers in one sound |

A loop draws short parallel diagonals (high DET, low LAM); a held sound draws a filled block whose
columns are vertical lines (high LAM, and DET too, since a filled block also holds diagonals);
music that never returns draws scattered points (both low).

Variants:
- **Windowed RQA** along the song (DET and LAM over, say, 64-beat windows, at the song's
  $`\varepsilon`$): where a song locks into a loop and where it moves on.
- **Cross-recurrence** of two songs, $`R_{ij} = 1`$ when beat $`i`$ of one is near beat $`j`$ of the
  other: its diagonals are shared passages, and its RQA has been used to find cover versions
  (Serrà, Serra & Andrzejak 2009). A companion to the alignments of
  [Across songs](../how-it-works/across-songs.md).
- **Joint recurrence** of two blocks of one song (Romano, Thiel, Kurths & von Bloh 2004): the
  pairs that recur in timbre *and* in harmony. Does a song repeat its chords over changing sounds,
  or its sounds over changing chords?
- **Recurrence networks** (Donner et al. 2010): the recurrence matrix read as a graph, with
  clustering and path lengths as measures.

### 12.2.2 Return maps

A **return map** plots a scalar series against itself a lag later, $`(s_t, s_{t+\tau})`$. A steady
quantity sits on the diagonal, an alternation draws a loop, noise a cloud; a crescendo is a run of
points along the diagonal and a fade a tail below it. For music:

- **loudness or brightness** at lag 1 and at lag 4 (about a bar);
- **beat lengths**, the classic use in the study of performance timing: metronomic playing is a
  point, rubato a spread, an accelerando a slide along the diagonal. The spread is measured by the
  Poincaré plot's axes $`\mathrm{SD1}`$ and $`\mathrm{SD2}`$ (across and along the diagonal;
  Brennan, Palaniswami & Kamen 2001, from the study of heart rate);
- **novelty or a component**: how a song moves between calm and change.

A **Poincaré section** of the trajectory (the points where it crosses a plane in the space) is the
other classic construction; for music it is hard to say which plane would mean anything (but see
12.5.3).

### 12.2.3 Predictability and entropy

On the **state sequence**:

- the **entropy rate**, estimated as $`H(S_{t+1} \mid S_t)`$ in bits, or on the sequence of
  changes alone (repeats collapsed), which asks how predictable the *next new sound* is. *Sounds
  used* ($`2^H`$ with $`H`$ the entropy of the state shares) is how many sounds a song uses; the
  entropy rate is whether it uses them in an order;
- the **Lempel–Ziv complexity** (Lempel & Ziv 1976): the number of new phrases in an exhaustive
  parsing of the sequence, $`c(n)`$, normalised as $`c(n) \log_K n / n`$ (about 1 for a random
  sequence over $`K`$ symbols, near 0 for a periodic one);
- the **excess entropy** or **predictive information** (Crutchfield & Feldman 2003; Bialek,
  Nemenman & Tishby 2001): how much of the future the past informs. Music cognition measures
  expectation and surprise the same way (Abdallah & Plumbley 2009; Pearce's IDyOM).

On **scalar series**: the **permutation entropy** (Bandt & Pompe 2002), the entropy of the ordinal
patterns of $`m`$ consecutive values over $`\log_2 m!`$, and the **sample entropy** (Richman &
Moorman 2000). On the **trajectory**: the **largest Lyapunov exponent** (Rosenstein, Collins & De
Luca 1993), how fast two nearby moments part.

### 12.2.4 Fluctuation scaling

**Detrended fluctuation analysis** (DFA; Peng et al. 1994; Kantelhardt et al. 2001) asks how a
series' fluctuations grow with the time scale. The series $`x_1, \dots, x_N`$ is integrated into
its profile $`Y(k) = \sum_{i=1}^{k} (x_i - \bar x)`$, the profile is cut into windows of $`s`$
values, a straight line is fitted in each and removed, and $`F(s)`$ is the root mean square of what
is left. When $`F(s) \propto s^{\alpha}`$, the **scaling exponent** $`\alpha`$ says what kind of
fluctuation it is: 0.5 for white noise (no memory), 1 for $`1/f`$ noise, 1.5 for a random walk
(Brownian). Music's loudness and pitch fluctuate as $`1/f`$ (Voss & Clarke 1975), and so do the
timing of human rhythm (Hennig et al. 2011) and the rhythms of composed music (Levitin, Chordia &
Menon 2012).

### 12.2.5 Phase-space reconstruction

**Delay embedding** (Takens 1981) rebuilds a state space from one series, with the false nearest
neighbours to choose its dimension, and the **correlation dimension** (Grassberger & Procaccia
1983) estimates how many dimensions the orbit fills. The spaces already give each beat a
16-dimensional state, so there is nothing to rebuild; and dimension estimates on a few hundred
points are not reliable.

### 12.2.6 Beyond describing songs

- **Judging walks**: are walks and song walks dynamically like songs? The same measures on a walk's
  beats, in play order, against the library's songs.
- **Song statistics**: the measures that survive join the [Statistics panel](../how-it-works/song-statistics.md)
  and, through it, the Map.

## 12.3 Spike

Scratchpad `dyn/` (`dyn.py`, the measures; `spike1.py`, per song; `spike_walks.py`, walks;
`spike2.py`, pictures), on the reference machine's library: 161 songs by 15 artists (one album
each), feature version 7, the *all* space (and *timbre* and *harmony* for comparison). Settings:
Theiler window $`w = 4`$ beats, $`l_{\min} = v_{\min} = 4`$ (a bar), $`\mathrm{RR} = 5\,\%`$ per song,
or a library-wide $`\varepsilon`$ (the median of the songs' own, 1.23); silent beats left out. Each
candidate was judged as M27 judged the song statistics: its spread, the share of its variation the
artist explains ($`\eta^2`$ on ranks), and its strongest Spearman correlation with the 22 song
statistics and the 3 form measures.

**Synthetic checks.** A loop (16 states repeated, with noise) gives DET 0.85 and LAM 0.00; noise
0.00 and 0.01; a random walk 0.90 and 0.94 (a slow drift is laminar). DFA gives 0.54 for white
noise and 1.53 for a random walk; the normalised LZ complexity 0.93 for a random sequence and 0.05
for a periodic one. One lesson: at a fixed 5 % recurrence rate, a song made of five held sounds of
equal length gave LAM only 0.17, since its plateaus are all equally recurrent and the threshold
keeps a random 5 % of their pairs. Hence the second, library-wide threshold, under which a static
song recurs more.

### 12.3.1 Measures per song

| Measure | 10th / median / 90th | Artist $`\eta^2`$ | Most like (existing) | Verdict |
|---|---|---|---|---|
| DET | 0.05 / 0.13 / 0.28 | 0.56 | repetition, 0.65 | **kept** |
| LAM | 0.05 / 0.19 / 0.39 | 0.44 | harmonic change, 0.56 | **kept** |
| $`L`$ (beats) | 4.7 / 5.4 / 6.9 | 0.38 | repetition, 0.63 | **kept** |
| $`L_{\max}`$ (beats) | 8 / 18 / 48 | 0.27 | repetition, 0.67 | no ($`L`$ says it) |
| Entropy of diagonals | 1.5 / 2.1 / 2.8 | 0.41 | repetition, 0.72 ($`L`$: 0.88) | no ($`L`$ says it) |
| TT (beats) | 4.3 / 5.1 / 6.2 | 0.29 | harmonic change, 0.37 | no (little spread) |
| DET, LAM at the library-wide $`\varepsilon`$ | 0.03 / 0.14 / 0.40; 0.03 / 0.18 / 0.53 | 0.62; 0.53 | harmonic change, 0.60, 0.67 | no (ρ 0.80 and 0.78 with the per-song ones) |
| Entropy of the states | 1.9 / 3.6 / 4.4 bits | 0.56 | sounds used, 1.00 | no (it *is* sounds used) |
| $`H(S_{t+1} \mid S_t)`$ | 1.2 / 2.2 / 2.7 bits | 0.59 | state changes a minute, 0.83 | no |
| Share of beats staying in their state | 0.27 / 0.41 / 0.65 | 0.64 | state changes a minute, 0.83 | no |
| Entropy rate of the changes | 1.5 / 2.3 / 2.8 bits | 0.46 | sounds used, 0.70 | later |
| LZ complexity of the changes | 0.53 / 0.62 / 0.68 | 0.28 | sounds used, 0.49 | later (weak) |
| Permutation entropy (order 4) of loudness, brightness, PC1 | 0.92–0.95 / 0.96–0.98 / 0.99 | 0.31–0.36 | brightness, 0.42–0.53 | no (no spread: per beat, these series look random at this order) |
| Lag-1 and lag-4 autocorrelation of loudness | 0.49 / 0.77 / 0.93; 0.21 / 0.54 / 0.84 | 0.36, 0.41 | harmonic change, 0.43 | no (DFA says it: ρ 0.70) |
| SD1, SD2 of beat lengths (over the median beat) | 0.04 / 0.15 / 1.11 | 0.26 | drift, 0.48 | **no**: the 90th percentile above a whole beat is the beat tracker switching between the tempo and its double or half |
| Lag-1 autocorrelation, DFA of beat lengths | −0.02 / 0.07 / 0.35; 0.23 / 0.64 / 0.82 | 0.21, 0.24 | 0.32, 0.25 | no (the same tracker errors) |
| **DFA $`\alpha`$ of loudness** (43 Hz) | 0.84 / 1.06 / 1.19 | 0.51 | dynamic range, 0.57 | **kept** |
| **DFA $`\alpha`$ of brightness** (43 Hz) | 0.85 / 0.98 / 1.16 | 0.56 | onsets, 0.67 | **kept** |

**DET and LAM.** They correlate at ρ 0.70 (0.79 at the library-wide threshold): a song that returns
tends also to stay. What sets them apart sorts songs as they sound. *Loops* (DET high in the song,
LAM low): Aindulmedir's *Hidden Pillars* (0.33 / 0.01) and *Celestial Studies* (0.26 / 0.08), The
Lemon Twigs' *The One* (0.22 / 0.00), Goldfrapp's *Utopia* (0.17 / 0.03), Björk's *Five Years*
(0.14 / 0.01). *Stays*: Purcell's anthems, *O, I'm sick of life* (0.05 / 0.21), *O God, thou art my
God* (0.04 / 0.17), *A double verse in G* (0.11 / 0.31), sustained choral chords whose repetition is
0.00; Muriel Grossmann's *Gratitude* (0.03 / 0.14), Queen's *Good Company* (0.04 / 0.17).
*Neither*: Wes Montgomery's *The Breeze And I* (0.03 / 0.03), *Days Of Wine And Roses*, *Besame
Mucho*, Deya Dova's *The Basket Makers*. The existing *repetition* behaves like DET with a little
LAM taken off: on ranks, repetition ≈ 0.92 DET − 0.38 LAM, $`R^2`$ 0.50. So the two RQA measures
do add the distinction repetition lacks, though not independently of it.

**In different spaces.** DET in *all* correlates at 0.81 with DET in *timbre* and 0.67 with DET in
*harmony*; timbre's and harmony's DET at only 0.52 (LAM in *all* and *harmony*: 0.73). A song can
repeat its chords without repeating its sounds, which is the case for joint recurrence (12.2.1).

**DFA.** Per frame, loudness and brightness are close to $`1/f`$ (medians 1.06 and 0.98), as Voss and
Clarke found. The exponent runs from Wes Montgomery's trio, whose loudness varies mostly over short
spans (*The Trick Bag*, take 6: 0.68; *The Breeze And I* 0.73), to the orchestral swells of Orff's
*Carmina Burana* (1.27–1.31) and Holst's *Uranus* (1.36). The two exponents correlate at 0.64.
Computed instead on the per-beat values already stored, the exponents agree with the per-frame ones
at ρ 0.81 (brightness) but only 0.64 (loudness), with medians 0.95 and 0.99: per beat there are
only about 1.5 decades of scale.

Per artist (medians; RR 5 %):

| Artist | DET | LAM | $`L`$ | Entropy rate of changes | DFA loudness | Repetition |
|---|---|---|---|---|---|---|
| Aindulmedir | 0.30 | 0.37 | 6.5 | 0.69 | 1.07 | 0.92 |
| Carl Orff | 0.28 | 0.35 | 5.8 | 2.22 | 1.16 | 0.60 |
| Gustav Holst | 0.26 | 0.44 | 5.5 | 2.50 | 1.25 | 0.21 |
| Goldfrapp | 0.18 | 0.29 | 5.5 | 2.10 | 1.07 | 0.58 |
| Nils Frahm | 0.18 | 0.33 | 5.0 | 2.01 | 1.14 | 0.19 |
| Lambert | 0.16 | 0.08 | 6.3 | 1.79 | 0.99 | 0.37 |
| Björk | 0.14 | 0.11 | 5.8 | 2.51 | 1.07 | 0.48 |
| The Who | 0.13 | 0.20 | 5.6 | 2.34 | 0.99 | 0.44 |
| Deya Dova | 0.12 | 0.10 | 5.5 | 1.93 | 1.01 | 0.54 |
| Henry Purcell | 0.10 | 0.23 | 4.8 | 2.00 | 1.08 | 0.00 |
| Queen | 0.10 | 0.21 | 5.1 | 2.62 | 1.10 | 0.17 |
| The Lemon Twigs | 0.10 | 0.11 | 6.1 | 2.55 | 1.03 | 0.47 |
| Melody Gardot | 0.07 | 0.12 | 5.0 | 2.54 | 1.04 | 0.05 |
| Muriel Grossmann | 0.05 | 0.05 | 4.9 | 2.64 | 1.04 | 0.19 |
| Wes Montgomery | 0.05 | 0.06 | 5.3 | 2.57 | 0.79 | 0.08 |

### 12.3.2 Walks against songs

Twelve starts (random audible beats, seed 4) in *all*; free walks of 3 minutes with the *Drift* and
*DJ* presets, and song walks in the forms *Verse–chorus* and *Flexible* with the *Drift* and *DJ*
options; the same measures on each walk's beats in the order played. Song walks are short (about
180–230 beats), so songs were also measured on random 200-beat stretches of themselves: DET 0.12,
LAM 0.13, $`L`$ 5.3, LZ 0.67 (400-beat stretches: 0.11, 0.17, 5.3, 0.63), as for whole songs, so the
differences below are not a matter of length.

| | Beats | DET | LAM | $`L`$ | Entropy of states | Entropy rate of changes | LZ |
|---|---|---|---|---|---|---|---|
| Songs (median) | 464 | 0.13 | 0.19 | 5.4 | 3.6 | 2.3 | 0.62 |
| Drift walk | 386 | 0.23 (81st) | 0.41 (90th) | 5.3 | 4.5 (96th) | 2.0 | 0.66 |
| DJ walk | 403 | 0.22 (79th) | 0.39 (89th) | 5.7 | 4.3 (88th) | 2.3 | 0.66 |
| Song walk, Verse–chorus | 179 | 0.41 (98th) | 0.41 (90th) | 7.4 (93rd) | 3.4 | 1.3 (6th) | 0.49 (9th) |
| the same, DJ | 182 | 0.27 (89th) | 0.26 | 9.3 (98th) | 3.1 | 1.5 (11th) | 0.48 (7th) |
| Song walk, Flexible | 232 | 0.34 (96th) | 0.39 (89th) | 8.8 (98th) | 3.3 | 1.1 (5th) | 0.42 (4th) |
| the same, DJ | 233 | 0.29 (91st) | 0.27 | 8.6 (98th) | 3.2 | 1.5 (11th) | 0.42 (4th) |

(Medians; in brackets, the percentile among the songs.) **Song walks are two to three times as
deterministic as songs**, their repeats half as long again, their sequence of sounds far more
predictable: a part's return replays its first time exactly, so its diagonals are long, clean and
one beat wide, which no real song's are (real repeats are approximate). This is a measurable form of
what [§11](key-plans.md) heard: copied returns are recognisable as copies. **Free walks linger and
roam**: more laminar than 90 % of songs (they jump to sounds like the one they leave, so they stay in
a region) and using more sounds than 88–96 % of them.

### 12.3.3 Pictures

Rendered with pyqtgraph (the program's own plotting) for six songs and two walks: the
self-similarity matrix; the recurrence plot at 5 %, each recurrent point coloured by the part of the
beat; DET and LAM over 64-beat windows; return maps of loudness at lags 1 and 4 and of beat
lengths, coloured by time.

- *Hidden Pillars* (Aindulmedir): a lattice of short diagonals, DET about 0.3 along the song, LAM
  near 0; the return maps a tight cloud with the fade-out as a tail.
- *O God, thou art my God* (Purcell): horizontal and vertical stripes, no diagonals; LAM above DET
  throughout, both falling in the second half.
- *Bohemian Rhapsody*: the windowed curves rise and fall with its sections (a peak of both around
  beats 250–300, low through the opera section's changes).
- The *Verse–chorus* song walk: long, clean, single-width diagonals between the parts' blocks: the
  copies.
- The *Drift* walk: a dense block (DET and LAM about 0.6) for its first 230 beats, staying in one
  region of the space, then both low.
- **Beat-length return maps do not work**: beat lengths are whole numbers of 512-sample frames
  (23 ms), so the points fall on a grid, and a single tracker error (a 16-second "beat" in the
  Purcell) squashes the plot. Loudness return maps are readable but say little beyond the
  windowed curves: most songs are a cloud along the diagonal.

### 12.3.4 Cost

On one core of the reference processor: RQA and the symbolic measures about 0.05 s a song from what
a space stores (the spike's loops; a vectorised RQA should take a few milliseconds); DFA 1.6 ms for a
4-minute song's 11 000 frames, but the 43 Hz series exist only during the analysis (decoding and an
STFT again: about 0.7 s of one core a song).

### 12.3.5 Cross-recurrence of two songs

Spiked after M28 was planned, on the same library (scratchpad `dyn/`: `cross.py` and `cross2.py`
compute, `cross_eval.py` evaluates, `cross_pics.py` draws). Each of the 12 880 pairs of songs was
compared in the *all*, *timbre* and *harmony* spaces, silent beats left out.

**Cross-recurrence.** A fixed threshold suits two songs badly: a quiet song is near everything in
a loud one, or near nothing. Following Serrà, Serra & Andrzejak (2009), a pair of beats recurs when
each is among the other's **mutual nearest neighbours**: with $`\mathbf{a}_1, \dots, \mathbf{a}_n`$
the beats of song A, $`\mathbf{b}_1, \dots, \mathbf{b}_m`$ those of B, and $`\kappa = 5\,\%`$,

```math
R_{ij} = 1 \iff \mathbf{b}_j \in N_{\kappa m}(\mathbf{a}_i) \ \text{and}\ \mathbf{a}_i \in N_{\kappa n}(\mathbf{b}_j),
```

where $`N_k(\mathbf{x})`$ is the set of the $`k`$ beats of the other song nearest to $`\mathbf{x}`$.
There is no Theiler window, since $`i`$ and $`j`$ belong to different songs. A diagonal line of
$`R`$ is then a passage of A played again in B; its slope is 1 because both songs are counted in
beats, whatever their tempos.

**Delay embedding.** With each beat alone, two takes of the same jazz tune gave a dotted grid
instead of diagonals: swung beats alternate (long, short, long…), so beat $`i`$ of one take is near
every other beat of the other's matching passage, and the mutual neighbours pick the wrong half.
Stacking each beat with the next $`d - 1`$ (a delay embedding; Takens 1981),

```math
\tilde{\mathbf{a}}_i = \frac{1}{\sqrt{d}} \left( \mathbf{a}_i, \mathbf{a}_{i+1}, \dots, \mathbf{a}_{i+d-1} \right), \qquad i = 1, \dots, n - d + 1,
```

compares short phrases instead of beats, which the swing no longer splits. Serrà et al. embed their
chroma features the same way. The divisor keeps distances on the scale of single beats.

**Measures.** The cross-recurrence RQA of Zbilut, Giuliani & Webber (1998) and Marwan & Kurths
(2002): DET, the mean diagonal $`L`$ and the longest $`L_{\max}`$ over all diagonals
$`k = -(n-1), \dots, m-1`$, with $`l_{\min} = 4`$. To these the spike added **cover**: the share of
A's beats lying on a diagonal at least 8 beats long (two bars), averaged with the same share of B's,

```math
\mathrm{cover}(A, B) = \tfrac{1}{2} \left( \frac{|\{ i : i \in \text{a diagonal of } R,\ l \ge 8 \}|}{n} + \frac{|\{ j : j \in \text{a diagonal of } R,\ l \ge 8 \}|}{m} \right),
```

where the second term comes from the cross-recurrence of B against A (mutual neighbours make
$`R`$ symmetric up to rounding of $`\kappa n`$ and $`\kappa m`$). Cover reads as "how much of the
two songs they share". The baselines were the alignment cost of
[Across songs](../how-it-works/across-songs.md#alignment-cost) (the DTW path's mean distance over
the matrix's median), and the Jensen–Shannon distance between the two songs' state histograms
(Lin 1991), which compares which sounds the songs use, not in what order.

**Ground truth.** Four pairs are versions of one piece: two takes each of Wes Montgomery's *Besame
Mucho*, *Fried Pies* and *The Trick Bag*, and Purcell's funeral march for Queen Mary as procession
and recession. A control pair shares a text but not the music: Purcell's two settings of *Thou
knowest, Lord, the secrets of our hearts*. For each song of a pair, the rank of its partner among
the 160 other songs (1 = found first) was taken, and summarised by the mean reciprocal rank
$`\mathrm{MRR} = \frac{1}{8} \sum 1 / \mathrm{rank}`$ over the eight songs (1 = every partner
first). To see whether a measure finds shared material or shared style, the
**same-artist AUC** is the probability that a random pair by one artist scores closer than a random
pair by two (0.5 = no separation).

| Space, embedding $`d`$ | Measure | Versions MRR | Same-artist AUC |
|---|---|---|---|
| all, 1 | DET | 0.48 | 0.56 |
| all, 1 | $`L_{\max}`$ | 0.59 | 0.57 |
| all, 1 | cover | 0.92 | 0.51 |
| timbre, 1 | cover | 0.92 | – |
| harmony, 1 | cover | 0.92 | 0.51 |
| all, 4 | DET | 0.40 | 0.59 |
| all, 4 | $`L_{\max}`$ | 0.72 | 0.61 |
| **all, 4** | **cover** | **1.00** | 0.65 |
| all, 8 | cover | 1.00 | 0.72 |
| harmony, 4 | cover | 0.83 | 0.56 |
| harmony, 8 | cover | 0.77 | 0.57 |
| all | alignment cost | **0.13** | 0.55 |
| – | state histograms (JS) | 1.00 | **0.85** |

- **Cover in the *all* space with $`d = 4`$ finds every version first.** The control pair ranks 1
  and 8: the two settings share a few passages (the same voices in the same mode), not a piece.
  DET does poorly throughout: a pair of unrelated songs can have a few short diagonals and
  nothing else, so a high share of diagonals says little without their extent.
- **Cover measures shared material, the histograms style.** The state histograms find the versions
  too, but they separate the artists far more (AUC 0.85 against 0.65): any two Wes Montgomery
  tracks are close in them. $`d = 8`$ drifts towards style (0.72), since long phrases of one band
  resemble each other.
- **Harmony alone confuses.** With $`d = 8`$, its top pairs mix artists: Queen's *The Prophet's
  Song* with Holst's *Jupiter* (cover 0.85), Purcell's *Jehova, quam multi sunt hostes* with
  *Jupiter*, *The Prophet's Song* with Björk. Long sustained chords in a few keys recur anywhere.
- **The alignment cost does not find versions.** It ranks the partners between 2nd and 47th (the control pair 36th and 92nd), and
  its Spearman correlation with every cross-recurrence measure lies between −0.02 and +0.13 over
  all pairs. Over the 12 880 pairs its median is 0.88 (same artist 0.86, other artists 0.88), with
  10 % of pairs below 0.67. The takes score 0.67–0.73 (10th to 22nd percentile), the marches 0.69,
  the control pair 0.84. Only the strongest shared material stands out: Carmina Burana 01 and 15
  score 0.39, the lowest of all. A DTW path must cross both songs whole, so a few shared bars are
  diluted by everything around them, and the median of the matrix makes a cheap path likely
  between any two songs with a narrow range of sounds.

**Top pairs** by cover ($`d = 4`$, *all*), none of them given to the spike:

| Pair | Cover |
|---|---|
| Carl Orff, *Carmina Burana* 01 (*O Fortuna*) and 15 (very likely the reprise of *O Fortuna*) | 0.735 |
| Wes Montgomery, *Besame Mucho* and its take 2 | 0.714 |
| Wes Montgomery, *Fried Pies* and its take 1 | 0.515 |
| Nils Frahm, *A Shine* and *A Shimmer* | 0.453 |
| The Who, the two versions of *Mary Anne With The Shaky Hand* | 0.444 |
| Henry Purcell, *Rejoice in the Lord alway* and *My Beloved Spake* | 0.417 |
| Gustav Holst, *Neptune* and *Venus*; *Venus* and *Saturn*; *Mars* and *Jupiter* | 0.34–0.35 |
| Queen, *Bohemian Rhapsody* and *The Prophet's Song* | 0.330 |

Over all pairs, cover's median is 0.02, its 99th percentile 0.17 and its 99.9th 0.29: the first
five pairs are far out. The Trick Bag's takes (0.16) and the marches (0.18) are within the top
1.5 %, and so is the control pair (0.16).

**Pictures.** The cross-recurrence plots with the DTW path drawn over them show what the numbers
say. *The Trick Bag*'s takes, without the embedding: blocks where the head is played in and out,
a dotted grid between them, and a straight DTW path. Queen against Purcell: scattered points
(DET 0.03).

**Cost.** One pair takes about 0.07–0.08 s of one core of the reference processor (two
cross-recurrence matrices and their diagonals; 121–163 s wall on 7 cores for each space's 12 880
pairs), the DTW alignment about 0.17 s. A search "songs sharing passages with this one" over 160
songs would take about 13 s of one core, and over 2 000 songs about 2.5 minutes, so the
library-wide table of all pairs is a background job, but one song against the rest is interactive
on a few cores.

### 12.3.6 Checks on a second library

M28's choices rested on the reference machine's library, where each of the 15 artists had one
album. They were checked on the development PC's (scratchpad `m28/`; *All music*, 535 songs, 519 of
them by the 26 artists with at least 8 songs, most with several albums; the *all* space, feature
version 7; read only), with the settings of 12.3.

**Loops apart from blocks.** A held sound draws a filled block, and a filled block is full of
diagonals, so DET counts held sounds as determinism (12.2.1 says so) and rises with LAM. A measure
of loops alone keeps the recurrences on diagonal lines that are not also on a vertical or a
horizontal line: with $`\mathcal{D}`$ the recurrent points of the upper triangle on diagonal lines
of at least $`l_{\min}`$ and $`\mathcal{V}`$ those on vertical lines of at least $`v_{\min}`$ or on
horizontal ones,

```math
\mathrm{REP} = \frac{|\mathcal{D} \setminus \mathcal{V}|}{\tfrac12 \sum_{i,j} R_{ij}} .
```

| Series | DET | LAM | REP |
|---|---|---|---|
| a loop (16 states repeated, with noise) | 0.85 | 0.00 | 0.85 |
| five held sounds, per-song 5 % | 0.06 | 0.17 | 0.04 |
| five held sounds, fixed $`\varepsilon`$ | 0.98 | 0.97 | 0.00 |
| a random walk | 0.90 | 0.94 | 0.00 |
| noise | 0.00 | 0.01 | 0.00 |

| Measure | 10th / median / 90th | Artist $`\eta^2`$ | Most like (existing) |
|---|---|---|---|
| DET | 0.04 / 0.12 / 0.25 | 0.39 | repetition, 0.65 |
| LAM | 0.02 / 0.12 / 0.32 | 0.31 | harmonic change, 0.45 |
| $`L`$ (beats) | 4.7 / 5.5 / 6.9 | 0.31 | repetition, 0.59 |
| REP | 0.02 / 0.06 / 0.15 | 0.47 | repetition, 0.68 |
| $`L`$ over REP's lines | 4.4 / 5.3 / 6.7 | 0.29 | repetition, 0.51 |

DET and LAM correlate at only 0.45 here (0.70 on the first library); REP runs against LAM (−0.51).
On ranks, *repetition* follows REP and LAM with weights of the same sign (0.85 and 0.51, $`R^2`$
0.55): it counts loops and stays alike, which REP and LAM now tell apart. REP's top songs are loops:
The Doors' *L'america* (0.49), Bob Dylan's *Sarah Jane* and Summoning's *Soul Wandering* (0.39),
The Black Keys' *Money Maker* (0.35), Talking Heads' *Once in a Lifetime* (0.30). The songs whose DET
is high but REP near 0 are held sounds: Orff's *Carmina Burana* 14 (DET 0.62, LAM 0.68, REP 0.03),
Miles Davis's *Yellow*, Holst's *Neptune*. By artist (medians), Pixies (0.15), The Doors (0.10) and
Talking Heads (0.08) loop most; Art Tatum, Henry Purcell and Queen least (0.01). $`L`$ over every
diagonal is independent of LAM (ρ 0.01), $`L`$ over REP's lines less so (−0.21), so the usual $`L`$
is kept. Three songs have more than 2 000 audible beats (the longest 3 934); a full matrix is
affordable for all of them. The 535 songs take 9.6 s together with partly looped code.

**Scaling exponents on short and long scales.** DFA was run on every song's audio (decoded again,
6 processes, 40 s in all), with 40 scales from 8 frames to a quarter of the song.

- A single line fits $`\log F(s)`$ against $`\log s`$ with a median error of 0.163 (loudness),
  two lines with a breakpoint 0.098; the breakpoint lies anywhere from 1.2 to 19 s (10th–90th
  percentile, median 6 s). Over the library the median local slope is close to 1 at every scale from
  0.5 s to 95 s, but within one song the slopes below 2 s and above 4 s are **unrelated** (ρ −0.01
  for loudness, −0.01 for brightness). A single exponent mixes two numbers.
- Below 0.37 s the local slope is steep (1.27 at 0.19 s, 1.18 at 0.26 s): the 2 048-sample window,
  four hops long, smooths neighbouring frames.
- Reliability (the exponents of a song's two halves, Spearman ρ) and distinctiveness:

| Scales | Loudness: halves ρ | $`\eta^2`$ | Brightness: halves ρ | $`\eta^2`$ |
|---|---|---|---|---|
| 8 frames (0.19 s) to a quarter of the song (the first plan) | 0.61 | 0.30 | 0.66 | 0.30 |
| 0.37–2 s | **0.66** | **0.40** | **0.75** | **0.38** |
| 0.37–4 s | 0.61 | 0.38 | 0.73 | 0.38 |
| 0.37–8 s | 0.61 | 0.36 | 0.70 | 0.37 |
| 4 s to a quarter | 0.29 | 0.20 | 0.31 | 0.18 |
| 8 s to a quarter | 0.20 | 0.19 | 0.18 | 0.14 |

- The short-scale exponent (0.37–2 s) runs 0.77 / 0.97 / 1.24 for loudness and 0.75 / 0.95 / 1.15
  for brightness. Highest for smooth swells: Purcell's *Thou knowest, Lord* and Kala Ramnath's
  alaps (*Rageshri*, *Bihagada*), 1.48–1.58; lowest for choppy, punchy songs: Pixies' *Vamos* and
  *Dead*, Goldfrapp's *Ride A White Horse* and *Number 1*, 0.59–0.65. Its closest existing columns
  are the dynamic range (0.63) among the song statistics and, among the song summaries, the
  percussive share (0.62) and the modulation spectrum (0.65 for brightness): new information.
- Rests barely matter: silent frames are 0.2 % of a song's frames (median; 2.7 % at the 90th
  percentile), and clipping the loudness at −50 dB or dropping them changes the exponents' ranks
  little (ρ 0.99 and 0.96).

**Walks** (the scratch library of 30 songs, six starts each, as 12.3.2):

| | Beats | DET | LAM | REP | $`L`$ |
|---|---|---|---|---|---|
| Songs (median) | | 0.13 | 0.12 | 0.03 | 5.5 |
| Drift walk | 363 | 0.15 (60th) | 0.32 (83rd) | 0.01 (23rd) | 4.9 (17th) |
| DJ walk | 385 | 0.17 (70th) | 0.32 (83rd) | 0.01 (23rd) | 5.3 (43rd) |
| Song walk, Verse–chorus | 180 | 0.31 (93rd) | 0.40 (97th) | 0.08 (87th) | 9.7 (97th) |
| Song walk, Flexible | 230 | 0.31 (93rd) | 0.40 (97th) | 0.07 (80th) | 13.2 (100th) |

Free walks stay in a region (LAM) without looping (REP); song walks' copied returns show most in the
length of their repeats.

**Cross-recurrence of versions** (12.3.5's cover, *all*, $`d = 4`$; each song against all 534
others, 152 s on 6 processes for 20 songs). Ten pairs matched by title:

| Pair | Cover | Partner's rank |
|---|---|---|
| Queen, *Liar* and its 1991 remix | 0.957 | 1, 1 |
| Carl Orff, *Carmina Burana* 01 and 15 | 0.737 | 1, 1 |
| Queen, *Keep Yourself Alive* and its re-take | 0.671 | 1, 1 |
| Art Tatum, *Sweet Emalina, My Gal*, takes A and B | 0.253 | 1, 1 |
| The Beatles, *Sgt. Pepper's Lonely Hearts Club Band* and its reprise | 0.201 | 1, 1 |
| Art Tatum, two *Poor Butterfly* | 0.139 | 1, 1 |
| Henry Purcell, the funeral march (procession, recession) | 0.100 | 1, 2 |
| Purcell, *Thou knowest, Lord*, 1st and 2nd settings (control) | 0.175 | 8, 1 |
| The Black Keys, *Remember When* (side A, side B) | 0.024 | 244, 240 |
| Art Tatum, two *Hallelujah* | 0.000 | 109, 173 |

Over the songs' pairs, cover's median is 0.00 and its 99th percentile 0.16. Every pair that shares
music is found first (the march once second); the last two share none by this measure (to be
checked by ear). The control behaves as on the first library.

### 12.3.7 Other spaces and other measures

The same library and settings (scratchpad `m28/`: `spike_spaces.py`, `spike_dfa3.py`, `eval3.py`).
Reliability is again the agreement (Spearman ρ) between a song's two halves; it also falls when a
song's halves differ in earnest, so it is a lower bound.

**Recurrence in each space.** REP, LAM and $`L`$ in all eight spaces of the library:

| Space | REP: halves ρ | $`\eta^2`$ | ρ with *all* | LAM: halves ρ | $`\eta^2`$ | ρ with *all* | $`L`$: halves ρ |
|---|---|---|---|---|---|---|---|
| all | **0.70** | 0.47 | 1 | 0.66 | 0.31 | 1 | 0.43 |
| dynamics | 0.50 | 0.45 | 0.59 | 0.51 | 0.27 | 0.65 | 0.37 |
| harmony | 0.61 | 0.33 | 0.78 | **0.70** | 0.29 | 0.78 | 0.37 |
| modulation | 0.54 | 0.44 | 0.59 | 0.56 | 0.27 | 0.56 | 0.41 |
| percussion | 0.56 | **0.48** | 0.60 | 0.61 | **0.35** | 0.65 | 0.31 |
| pitch | 0.59 | 0.42 | 0.86 | 0.60 | 0.30 | 0.85 | 0.38 |
| spectrum | 0.58 | 0.43 | 0.74 | 0.59 | 0.29 | 0.62 | 0.40 |
| timbre | 0.59 | 0.39 | 0.72 | 0.60 | 0.35 | 0.66 | 0.36 |

- The spaces fall into two families. *Harmony* and *pitch* (the notes) follow *all* closely (REP
  0.78 and 0.86); *dynamics*, *percussion*, *modulation*, *spectrum* and *timbre* (the sound)
  correlate with each other at 0.6–0.9 and with *harmony* at only 0.42–0.60. *All* is closer to the
  notes.
- *All* is the most reliable for REP, as reliable as any for LAM, and the artist explains as much
  of it as of any space's, so it stays the default; the other spaces add readable views through the
  Statistics panel's **Space** chooser. In *harmony*, REP finds chord loops (The Black Keys' *Money
  Maker*, Dorothy Ashby's *Just Had To Tell Somebody*, 0.28) and LAM held harmony (Orff's *Carmina
  Burana* 14, 0.74; Purcell's *Thou knowest, Lord*, 0.63). In *percussion*, REP finds groove loops
  (Summoning's *Soul Wandering* 0.30, Meshuggah's *Obsidian*), and Art Tatum's solo piano has none.
- $`L`$ is the least reliable measure in every space (halves 0.31–0.43): a mean over a song's few
  long lines is noisy. It is kept for M28 because it shows song walks' copies best (12.3.6).

**Joint recurrence of timbre and harmony** (each at its own 5 %): a median 14 % of a song's timbre
recurrences are also harmony recurrences (10th–90th percentile 9–24 %, against 5 % if the two were
unrelated); $`\eta^2`$ 0.31, halves 0.57, most like repetition (0.43). REP on the joint matrix is
REP in *harmony* again (0.76). The recurrences in only one of the two (chords repeating over
changing sounds, or sounds over changing chords) are small (median REP 0.01) and unreliable (halves
0.41–0.43); their extremes read plausibly (*Money Maker* repeats its chords over changing sounds,
Meshuggah's *Obsidian* its sounds over changing chords) but they are not ready to be statistics.
Joint recurrence stays later.

**Short-scale DFA of more series** (0.37–2 s, from the program's own frame analysis, decoded again:
610 s on 6 processes for the 535 songs):

| Series | 10th / median / 90th | $`\eta^2`$ | Halves ρ | Most like (song summaries) | ρ with loudness's, brightness's |
|---|---|---|---|---|---|
| loudness | 0.77 / 0.96 / 1.22 | 0.39 | 0.64 | percussive share, 0.65 | 1, 0.61 |
| brightness | 0.75 / 0.94 / 1.16 | 0.38 | 0.75 | modulation spectrum, 0.66 | 0.61, 1 |
| noisiness | 0.71 / 0.90 / 1.11 | 0.40 | 0.74 | onset variation, 0.71 | 0.65, **0.91** |
| onset strength | 0.22 / 0.33 / 0.52 | 0.43 | 0.76 | percussive share, 0.62 | 0.67, 0.66 |
| percussive loudness | 0.58 / 0.74 / 0.98 | 0.43 | 0.72 | percussive share, 0.63 | **0.86**, 0.66 |
| percussive share | 0.49 / 0.66 / 0.86 | 0.48 | 0.85 | modulation spectrum, **0.74** | 0.71, 0.62 |
| percussive onsets | 0.21 / 0.31 / 0.44 | 0.33 | 0.75 | onset variation, 0.58 | 0.59, 0.59 |
| register | 1.04 / 1.16 / 1.30 | 0.36 | 0.64 | timbre spread, 0.51 | 0.52, 0.52 |
| pitch spread | 0.99 / 1.09 / 1.18 | 0.22 | 0.50 | percussive share, 0.47 | 0.43, 0.40 |
| chroma change | 0.48 / 0.57 / 0.67 | 0.31 | 0.66 | harmonic change, 0.49 | 0.22, 0.14 |

- The level and texture series are one family: noisiness repeats brightness (0.91), percussive
  loudness loudness (0.86), percussive onsets onset strength (0.95), and all of them correlate at
  0.6–0.9 with loudness's and brightness's exponents. They measure one thing, how choppy or smooth
  the sound is within a bar or two, which loudness and brightness already cover; the percussive
  share's exponent, the most reliable (0.85), is close to the modulation spectrum (0.74).
- Onset strength is anti-persistent (median 0.33): an onset envelope is spiky, a peak followed by a
  drop. Its exponent is high for music without attacks (Kala Ramnath's alaps 0.88–0.92) and low for
  the steadiest beats (Summoning's *Orthanc* 0.10, Pixies' *Vamos* 0.15).
- Only **chroma change** (one minus the cosine of consecutive frames' chroma) is a different axis
  (at most 0.27 with the others), anti-persistent too (0.57); but its extremes do not read as
  anything yet (Orff's *Carmina Burana* 07 and Kala Ramnath's *Rageshri* high, Hiromi and Purcell's
  *Canzona* low). Register and pitch spread add little.

So M28 keeps loudness and brightness, and its recurrence statistics follow the panel's space.

### 12.3.8 The repeat period and the longest return

Two tools of 12.5.2, checked on the same library in all eight spaces (scratchpad `m28/`:
`spike_rr.py`, `eval_rr.py`, `eval_rr2.py`; 100 s on 6 processes; read only). The **recurrence
rate by lag** $`\mathrm{RR}(\tau)`$ (12.5.2) for $`\tau`$ from 4 to 192 beats; the **repeat
period** $`p`$ its most prominent peak in $`4 \le \tau \le \min(128, n/3)`$, prominence being the
excess over a running median of 17 lags; and the **periodicity**, that excess relative to the mean
rate,

```math
P = \frac{\mathrm{RR}(p) - \tilde{\mathrm{RR}}(p)}{\overline{\mathrm{RR}}} ,
```

with $`\tilde{\mathrm{RR}}`$ the running median and $`\overline{\mathrm{RR}}`$ the mean over the
lags searched.

**The bar shows.** Over the library, the median $`\mathrm{RR}(\tau)`$ peaks at the multiples of
four: 0.171 at 4 beats, 0.160 at 8, 0.143 at 16, 0.103 at 32, against 0.06–0.10 at the lags in
between. 73 % of the songs' periods are multiples of 4 (a quarter of the lags searched are) and
half of them are 8, 16, 32 or 64 beats; the commonest are 16 (116 songs), 8 (78) and 32 (52), in
*all*.

| Space | Period: 10th / median / 90th (beats) | Halves: the same period (±1), or a multiple | Periodicity: $`\eta^2`$ | Halves ρ | ρ with REP, LAM |
|---|---|---|---|---|---|
| all | 8 / 24 / 96 | 0.44, 0.64 | **0.52** | **0.76** | 0.78, −0.44 |
| dynamics | 8 / 16 / 88 | 0.29, 0.52 | 0.42 | 0.61 | 0.58, −0.37 |
| harmony | 8 / 24 / 96 | 0.39, 0.59 | 0.48 | 0.76 | 0.69, −0.44 |
| modulation | 8 / 21 / 92 | 0.34, 0.58 | 0.45 | 0.66 | 0.63, −0.32 |
| percussion | 8 / 16 / 88 | 0.32, 0.54 | 0.40 | 0.62 | 0.52, −0.42 |
| pitch | 8 / 24 / 96 | 0.39, 0.58 | 0.53 | 0.76 | 0.70, −0.47 |
| spectrum | 8 / 20 / 88 | 0.41, 0.61 | 0.43 | 0.66 | 0.70, −0.44 |
| timbre | 8 / 23 / 96 | 0.37, 0.58 | 0.39 | 0.66 | 0.67, −0.42 |

- **The period reads as music**: Talking Heads' *Once in a Lifetime* 8 beats (both halves 8), The
  Doors' *L'america* and *Light My Fire* 8, The Black Keys' *Money Maker* 16, *Bohemian Rhapsody*
  32. The spaces hear different periods in the same song (*L'america*: 8 in *all*, 16 in
  *harmony* and *percussion*), and agree with *all* on 50–71 % of the songs, *harmony* and *pitch*
  most. A song's two halves give the same period for 44 % of the songs, or one a multiple of the
  other for 64 %: a reading for one song, which the Song panel can show, rather than a statistic.
- **The periodicity is the most reliable and distinctive measure yet** (halves 0.76, artist
  $`\eta^2`$ 0.52, against REP's 0.70 and 0.47): high for songs built on one cycle (Bob Dylan's
  *Sarah Jane* 10.2, Talking Heads' *Crosseyed and Painless*, Summoning's *Soul Wandering*, Pixies'
  *Tame*), low for music that does not cycle (Miles Davis's *Yellow* and *Green* 0.2, Holst's
  *Mars* and *Venus*, Hiromi's *Rhapsody in Blue*). But REP and LAM explain most of it on ranks
  ($`R^2`$ 0.65; what is left has $`\eta^2`$ 0.27, most like the quietest loudness, 0.36), so it
  is mostly *Repeats* again, said in another way.
- **On the loops alone** (RR of the points REP counts) the periods are much the same, but the
  periodicity is not reliable (halves 0.28–0.46): the loop points are few, and in songs with almost
  none (Art Tatum's) a single line makes a huge peak.

**The longest return.** The longest diagonal line among the loop points is 6 / 12 / 27 beats
(10th / median / 90th, *all*), correlated with $`L`$ (0.65) and REP (0.64), $`\eta^2`$ 0.29: as a
statistic it adds nothing, as 12.5.1 said. As a pointer it needs one change: the longest line is
often a **vamp**, a riff repeated bar after bar (*Light My Fire*: 73 beats copied 2 s later, the
organ solo's riff), a line at a short lag that overlaps itself. Counting only the part of a line
before its copy begins (at most $`\tau`$ beats), the longest **return** is 6 / 12 / 24 beats, with
its two copies 5 / 31 / 144 s apart: Summoning's *Dor Daedeloth* brings back its opening 70 beats at
3:53, The Black Keys' *Gold On The Ceiling* 62 beats at 0:50 and 1:57, *Money Maker* 47 beats at
0:46 and 1:41, *Light My Fire* now 28 beats at 1:52 and 2:22, Hiromi's *Kaleidoscope* 52 beats at
1:18 and 5:23. Something to name and play.

### 12.3.9 Bursts and complexity of the loudness

Items 4 and 5 of 12.5.2, on the 161 songs of the reference library (2026-12-22): the loudness 43 times a second, in dB, without
the silence at the ends; the usual questions, whether a song's two halves agree, how much the artist explains, and how much the ten
exponents and ten other known measures already say.

| Measure | Halves (ρ) | Artist $`\eta^2`$ | $`R^2`$ from known measures | Closest |
|---|---|---|---|---|
| Multifractal width, $`h(-2) - h(2)`$ | 0.25 | 0.19 | 0.11 | |
| … $`h(-3) - h(3)`$ | 0.20 | 0.17 | 0.05 | |
| Permutation entropy (order 5, delay 5 frames) | 0.86 | 0.48 | 0.53 | noisiness 0.60 |
| Statistical complexity (the same patterns) | 0.86 | 0.48 | 0.50 | noisiness 0.59 |
| **Attack skew**: the skewness of the changes over 0.1 s | 0.68 | 0.40 | 0.28 | harmonic change 0.25 |
| Range of those changes | 0.85 | 0.47 | 0.93 | loudness variation 0.94 |

- **The multifractal width is not a property of the song**: its halves disagree. A few minutes of frames are too few, as feared.
- **Entropy and complexity are reliable**, but they are one measure here, not two (every song lies along one curve of the plane), half of it
  known already, and nobody could say what it sounds like: Montgomery's trios low, Gardot's ballads high, but one of
  Montgomery's ballads beside them.
- **The attack skew asks the question the bursts were meant to answer**, more simply: does the level jump up and fall slowly (struck, plucked:
  Nils Frahm's piano, The Who), or does it
  rise as gently as it falls (Purcell's anthems, *All Is Full of Love*, near 0)? Half of the songs lie between 0.6 and 1.4. It is reliable, new and easy to say. It needs
  the frames, so it would come with the next new analysis, together with swing (12.5.4).

## 12.4 Verdicts

| Tool | Verdict |
|---|---|
| Recurrence plot (per-song 5 %, coloured by part) in the Song panel | **M28** |
| DET, LAM and mean repeat length as song statistics | **M28**, with REP (loops apart from blocks) in place of DET (12.3.6) |
| Windowed REP and LAM as a Timelines track | **M28** |
| DFA exponents of loudness and brightness, from the audio at analysis time | **M28** (feature version 8), on the short scales, 0.37–2 s (12.3.6) |
| DFA of other frame series (noisiness, onsets, the percussive part, register, chroma change) | Not as statistics: they repeat loudness's and brightness's (12.3.7), and chroma change differs but does not read yet; but **M28** stores all ten exponents and puts them in the song summaries, so that a later choice needs no re-analysis |
| Recurrence measures in spaces other than *all* | Through the Statistics panel's Space chooser (M28 needs nothing more); *all* is the most reliable (12.3.7) |
| RQA of walks against the songs (song-likeness) | **M28** |
| Cross-recurrence of two songs, cover of shared passages (*all*, $`d = 4`$) | Later, after M28: in Across songs, a "Shares passages with" search and the plot in Compare two songs; spiked (12.3.5), every version found first |
| The alignment cost as a sign of shared material | No: it does not find versions (12.3.5); [How it works](../how-it-works/across-songs.md#alignment-cost) corrected |
| Joint recurrence of two blocks (timbre and harmony) | Later: the spike's 0.52 between timbre's and harmony's DET says there is something to see, but the recurrences in only one of the two are small and unreliable (12.3.7) |
| Entropy rate and LZ complexity of the state changes | Later: some new information (entropy rate ρ 0.70 with sounds used), not enough to add now |
| Loudness return maps | Later, perhaps as a small view; the windowed curves say most of it |
| Using RQA to tune song walks' returns (§11) | Later, with §11 |
| Beat-length return maps, Poincaré SD1 / SD2, DFA of beat lengths | No, until beat lengths are robust to the tracker's double and half tempo. **Tried again** with beats at their hits: *Jitter* became a statistic ([M37](../gui-plan/m37.md)), the map still no (12.5.1) |
| Permutation entropy, sample entropy | No: no spread per beat |
| Conditional entropy of states, share staying | No: state changes a minute already |
| Entropy of diagonals, $`L_{\max}`$, TT | No as statistics: $`L`$ says the same, or little spread |
| The longest return (its copies not overlapping) and where it is | **M28**, as a pointer in the Song panel (12.3.8) |
| The repeat period, from $`\mathrm{RR}(\tau)`$ | **M28**, as a reading in the Song panel (12.3.8); not a statistic (the halves agree on 44 % of the songs) |
| The periodicity (the period's peak strength) | Not now: the most reliable measure yet, but mostly REP and LAM again ($`R^2`$ 0.65; 12.3.8) |
| Library-wide $`\varepsilon`$ | No: ρ 0.78–0.80 with the per-song threshold, whose plots all have the same density |
| Lyapunov exponent, delay embedding, correlation dimension | No: unreliable on a few hundred beats, and the space is the state already |
| Recurrence networks | No: they restate RQA (12.5.1) |
| Poincaré sections | Later, speculative: a stroboscopic section a bar, or a plane across a song's main path (12.5.3) |
| Multifractal DFA | No: a song's halves disagree (12.3.9) |
| Permutation entropy at 43 Hz, the complexity–entropy plane | No: reliable, but half known already and without a meaning to a listener (12.3.9) |
| Attack skew (does the loudness jump up, or rise as gently as it falls) | **Yes, with the next new analysis** (12.3.9) |
| Recurrence-time entropy, transfer entropy | Later, as spikes (12.5.2) |

## 12.5 A second look at the tools

The verdicts above were reached on the first spike. After the checks on the second library
(12.3.6–12.3.7), each tool that was turned down was looked at again, and the theory was searched
for tools the brainstorm had missed. None of this is planned; it is kept so that the next spike
starts from it.

### 12.5.1 The tools turned down, again

| Turned down | The reason given | A second look |
|---|---|---|
| Beat-length return maps, Poincaré $`\mathrm{SD1}`$ / $`\mathrm{SD2}`$, DFA of beat lengths | The tracker's double and half tempos; beat lengths on a 23 ms grid | Half right. The tempo errors could be folded away (each ratio of consecutive beat lengths brought into one octave, as `walk.fold` does for tempo ratios), but the grid cannot: one frame, 512 samples at 22 050 Hz, is 23 ms, about 5 % of a beat at 120 bpm, more than expressive timing moves a beat (1–2 %; Hennig et al. 2011). Beat times refined below a frame (from the onset envelope's peak shape) would be needed, and a re-analysis |
| Permutation entropy, sample entropy | No spread: per-beat series look random at order 4 | Worth one more try in another form. Per beat, with no delay, an ordinal pattern of 4 values spans 4 beats, which neighbouring beats' noise dominates; on the 43 Hz series with a delay of about a quarter beat it would describe the shape of the level within a beat, which the short-scale DFA found to be distinctive. See the complexity–entropy plane below |
| Conditional entropy of the states, the share staying | The same as *State changes* (ρ 0.83) | Agreed |
| Entropy of diagonals, $`L_{\max}`$, trapping time | $`L`$ says the same, or there is little spread | Agreed as statistics, but $`L_{\max}`$ has another use: **where** the longest repeat is ("48 beats at 1:20 come back at 3:05") is something to point at and play, in the Song panel's line (12.3.8) |
| The library-wide threshold | ρ 0.78–0.80 with the per-song one | Agreed |
| Lyapunov exponent, correlation dimension, delay embedding | Unreliable on a few hundred beats; the space is the state already | Agreed for the first two; delay embedding helped cross-recurrence (12.3.5), where it compares phrases rather than moments |
| Poincaré sections, recurrence networks | No musical reading found | Recurrence networks: agreed, they restate RQA as graph measures (Donner et al. 2010). Poincaré sections: perhaps, if the section is chosen musically (12.5.3) |

**Beat-length return maps, tried again** (M37's second spike, 463 songs). Since [M36](../gui-plan/m36.md)
beats lie at their hits, to a few milliseconds, so the maps can be drawn. They are readable now, and show
three things:

- a **tilt** against the diagonal for programmed music, where a late beat is followed by a short length
  because the next one is on time again (Goldfrapp's *Number 1*), and along it where the tempo
  moves (Hiromi's *Kung-Fu World Champion*). As the robust correlation of successive lengths,
  $`(\mathrm{SD2}^2 - \mathrm{SD1}^2) / (\mathrm{SD2}^2 + \mathrm{SD1}^2)`$, it runs from −0.67 to +0.68 (5th and 95th
  percentiles). But it is one number, the halves of a song agree on it less (ρ 0.66) than on *Jitter*
  (0.87), and once *Jitter* and *Unsteadiness* are taken away, at 0.42. Errors in the hits also push it towards −0.5, as
  a clock does;
- one **cloud per tempo** along the diagonal (The Who's *A Quick One*), which is plainer as a tempo
  against time;
- small **side clouds** about a sixth of a beat off (Miles Davis's *Jilli*), probably beats placed on a hit of
  another layer: the analysis, not the music.

As a test of whether the picture holds more than the numbers, each first half of a song was matched with
all the second halves: by the maps its own came first for 9 % of 445 songs (median rank 46), by *Jitter* and
*Unsteadiness* alone for 5 % (median rank 37). So the map is not built.

Left for later in the verdicts: the entropy rate and Lempel–Ziv complexity of the state changes,
joint recurrence (12.3.7), cross-recurrence (12.3.5) and loudness return maps.

### 12.5.2 New tools, most promising first

1. **Recurrence rate by lag** (Marwan et al. 2007, where it is the $`\tau`$-recurrence rate): the
   share of the pairs of beats $`\tau`$ apart that recur,

   $`\displaystyle \mathrm{RR}(\tau) = \frac{1}{n - \tau} \sum_{i=1}^{n-\tau} R_{i,\,i+\tau} ,`$

   the space's version of the autocorrelation. Its highest peak gives the song's **repeat period**:
   an 8-beat riff, a 32-beat verse. It comes almost free from the matrix M28 computes anyway, and it
   reads as music. Checked in 12.3.8: the bar shows, and the period is a reading for one song.
2. **The longest repeat and where it is** ($`L_{\max}`$ with its two places), as a pointer rather
   than a statistic (12.5.1). Checked in 12.3.8: counting returns, not vamps, it finds passages to
   play.
3. **The entropy rate of the sound changes**, already left for later: how predictable the next new
   sound is. It held some new information (ρ 0.70 with *Sounds used*), and it could become a target
   for song walks, whose sound sequence was far more predictable than any song's (12.3.2).
4. **The complexity–entropy plane** (Rosso et al. 2007): the permutation entropy of a 43 Hz series
   against a statistical complexity (the entropy's distance from the uniform distribution times
   the entropy), which separates noise, chaos and periodic signals in the literature. A speculative
   spike, the frame-rate form of the permutation entropy above. Checked in 12.3.9: reliable, but it says nothing a listener could name.
5. **Multifractal DFA** (Kantelhardt et al. 2002): DFA with the windows' fluctuations raised to a
   range of powers $`q`$, whose exponents $`h(q)`$ differ when a series has bursts; the width
   $`h(-q) - h(q)`$ would say how bursty the loudness is (sudden hits against even swells). It
   builds on the one scale range that proved reliable; the risk is reliability on a few minutes of
   frames. Checked in 12.3.9: unreliable; the skewness of the loudness changes does it better.
6. **Recurrence-time entropy** (RPDE; Little et al. 2007): the entropy of the times between a
   moment and its returns, regular for strophic songs, spread for through-composed ones. Probably
   close to RR(τ)'s peak strength.
7. **Transfer entropy between blocks** (Schreiber 2000): whether one aspect leads another, such as
   percussion changing before harmony. Interesting, but likely noisy on a few hundred beats a song.
8. **Sliding-window persistent homology** (Perea & Harer 2015): finds periodic loops in a
   trajectory from its topology. It overlaps with RR(τ) and is far heavier; not worth it here.

### 12.5.3 Poincaré sections

A **Poincaré section** replaces a flow by a map: it keeps only the moments when the trajectory
crosses a chosen surface, and studies how each crossing leads to the next (Strogatz 2015, §8.7). A
periodic orbit crosses at one point (or a few), a quasi-periodic one along a closed curve, a chaotic
one over a fractal set. The tool is not a musical one, and the first brainstorm found no plane that
would mean anything (12.2.2); but two choices of section might:

- **A stroboscopic section, one point a bar.** For a system driven by a periodic force, the
  natural section samples the state once a period of the force. A song is driven by its metre: the
  state at every bar's first beat,
  $`\mathbf{x}_{b},\, \mathbf{x}_{b+p},\, \mathbf{x}_{b+2p},\, \dots`$ with $`p`$ beats a bar (or the repeat period of 12.3.8) and the phase $`b`$ the one that
  makes the points tightest. A loop locked to the bar collapses onto a few points, a phrase of four
  bars onto a cycle of four, and music that shifts against the bar (or a wrong $`p`$) smears; the
  spread of the section, against that at the other phases, would say how bar-locked a song is.
  The program tracked beats but not downbeats when this was written, so the phase had to come from the section itself;
  most songs' bars are known now (12.5.5).
- **A plane across the song's main path.** The hyperplane through the song's centroid
  $`\bar{\mathbf{x}}`$ normal to its first principal direction $`\mathbf{u}`$, crossed when
  $`(\mathbf{x}_t - \bar{\mathbf{x}}) \cdot \mathbf{u}`$ changes sign: often the passage
  between two regions, such as verse and chorus. The times between crossings are return times;
  the scatter of the crossing points in the plane says whether the song takes the same way across
  each time (the same transition every time) or a new one. A user-drawn line in the Map, crossed by
  the song's path, would be the interactive version: "when, and how, does this song go from here to
  there?".

Both are untested: something for a spike once M28 is built, with the walks as a check (a song
walk replays its transitions exactly, so its crossings should cluster; a free walk's should not).

### 12.5.4 Return maps of rhythm

The beat-length map (12.5.1) had little to show because beats are nearly equal by definition; a rhythm
is in what happens between them. The next spike therefore mapped the gaps between **all the hits**, in beats:
every clear attack in the audio (the peaks of the rise that places the beats, [M36](../gui-plan/m36.md)), each gap
$`d_i`$ against the next. Straight eighths fall at (½, ½), swung ones at (⅔, ⅓) and (⅓, ⅔), a dotted figure at (¾, ¼) and
(¼, ¾), a clave on a closed path. Phase space plots of this kind are used in the study of
rhythm (Ravignani & Norton 2017).

- **The hits land where they should.** On synthetic drums over a chord every pattern was found in its
  places, to 2.5 ms. On songs, the straight ones read as straight and steady shuffles as shuffles.
- **As a picture: no.** It is clear for steady songs and a fog for busy ones, and holds no more than the wheel.
  Matching the halves of 535 songs, a half's own other half comes first in 27 % by the map and in 31 % by the mean
  groove the wheel already draws. The places of the hits within the beat alone give 30 %: *which gap follows
  which*, the part only a return map has, adds nothing.
- **Swing: yes, one day.** Where the off-beat falls between two beats, as a share: 0.50 in *Ride a White
  Horse*, 0.65 in *With a Little Help from My Friends*, 0.67 in *When I'm Sixty-Four*, 0.69 in *Ooh La La*. In the 251
  songs with such an off-beat in at least a fifth of their beats, the halves agree on straight or swung (above 0.57)
  in 95 %. It needs the audio (0.6 s a song), so it would come with the next new analysis.
- **Every $`k`$-th gap: the cycle, but counted in beats.** At the lag of a pattern's length every point falls on
  the diagonal. Counted in hits this works on synthetic drums (a clave closes at 5, a gallop at 3) and fails on songs,
  where one missed hit shifts all that follow. Counted in beats, with each beat's rhythm as the state, it finds
  *Mars* at 5, Roopak taal at 14 and Jhaptal at 10. This is **built**: the [rhythm wheel's
  group](../how-it-works/portraits.md#rhythm-wheels) ([M38](../gui-plan/m38.md)).

The last is also half of the stroboscopic section of 12.5.3: the period of the metre. Its phase, where the bar
starts, came next.

### 12.5.5 Where the bar starts

One clue at a time had failed: harmonic change agreed between a song's halves in 43 % of songs
([M21](../gui-plan/m21.md)), and the strongest beat, which turned the rhythm wheels, is as often the snare. A
trained downbeat tracker seemed the only way, for a dependency and a model file. The spike asked whether **all the clues
together** would do, and needed songs whose bars are known: the public annotations of the Beatles' albums (Mauch
et al. 2009). They were timed on other releases, so each song was matched to its annotation by a speed and an offset, and
checked against the marked chords; 20 of 24 matched beyond doubt.

First beats right (F above 0.7), of 20 songs, each judged by weights fitted to the others:

| Clue | Mean F | Songs right |
|---|---|---|
| The strongest beat (as it was) | 0.23 | 2 |
| Strongest kick | 0.66 | 10 |
| Chord change over 2 beats | 0.74 | 11 |
| Drums, weighed together | 0.77 | 12 |
| Harmony, weighed together | 0.69 | 12 |
| 18 clues, the drums' from the audio | 0.80 | 14 |
| **11 clues from what a space stores, 2 beats of context** | **0.86** | **17** |

- **Nothing new to analyse.** What the spaces store does as well as the attacks read again from the audio, and the shorter
  context (2 beats on each side, not 4) does better, having less to learn from 20 songs.
- **Beyond the Beatles** there is nothing to check against, so two judges were compared, one hearing only the
  drums and one only the harmony. They agree in 50 % of the songs, chance 25 %; where the evidence is
  clearest (103 songs), in 84 %.
- **By ear**, 12 excerpts by other artists with a click on every first beat: 11 right. The twelfth, Meshuggah's *Obsidian*, had been given
  the lowest confidence. Heard, "every other bar starts a bit soon": its rhythm comes round best at 14 beats, which
  bars of 8 and 6 would explain and the 7 and 7 chosen would not.
- **Walks lose the bar.** Of 455 jumps between songs whose bars are clear on both sides, 34 % land on the beat of the bar
  that was due, chance about 25 %. A cost for losing it puts this right for slightly rougher joins
  ([Keeping the bar](../how-it-works/walks.md#keeping-the-bar)).

This is **built** in the [rhythm wheel](../how-it-works/portraits.md#rhythm-wheels), the tapestry, the Groove meter and
walks ([M39](../gui-plan/m39.md)). The stroboscopic section, one point a bar, can be tried now.

---

← [11. Key plans and returns in song walks](key-plans.md) · [Contents](index.md) · [13. Instruments and voice](instruments.md) →
