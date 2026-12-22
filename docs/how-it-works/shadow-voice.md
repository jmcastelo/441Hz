[How it works](index.md) › The shadow voice

# The shadow voice

The spaces say which beats of the library sound alike, but a distance is an abstract thing: it is
hard to tell, from a number, what "0.9 apart in the timbre space" sounds like. The **shadow voice**
makes the space audible. While a song plays, a second voice plays stretches of *other* songs that
are close to it in the chosen space, moving on to a new match every few beats, so that one hears
what the space considers similar at each moment of the song. At long blocks it is an accompaniment
from another record; at one-beat blocks it becomes a collage, which is a sound of its own.

The idea is that of **musical mosaicing** (Zils & Pachet 2001), which rebuilds a target song from
pieces of other recordings, and more generally of **corpus-based concatenative synthesis**
(Schwarz 2006, 2007): new sound is assembled from *units* of a corpus, each unit chosen by two
costs, a **target cost** (how close the unit is to what it should replace) and a **concatenation
cost** (how well it joins the unit before it). Here the corpus is the library's songs, cut at
their beats; the target is the playing song; the target cost is the *closeness* of a passage to
the block it shadows, and the concatenation cost is its *junction* with what the shadow has just
played. Both are defined below.

The work is done in `shadow.py`, on top of the matching engine `matching.py`, which the
[walks](walks.md) share. The playing song is cut into **blocks** of beats, and each block is matched
to an **aligned passage** of another song. The whole song is planned at once, in the background
(`ShadowMatcher.plan`), as a list of **pieces** (where each starts in the playing song, how long it
lasts, which song it comes from and where, its gain); the plan is then played live by a stream that
follows the player, or rendered offline to a file.

## Aligned passages

The first question is what "close" means for a stretch of music rather than for a single beat.
Matching each beat on its own would ignore order: a block whose sound rises from quiet to loud
would match equally well a passage that falls from loud to quiet, as long as the same sounds occur.
The shadow therefore compares passages **aligned**, beat by beat. A block of $`n`$ beats starting
at segment $`b`$ of the playing song is compared with the $`n`$ consecutive beats starting at
segment $`j`$ of another song, and their distance is the mean of the $`n`$ distances between
corresponding beats:

```math
D(b, j; n) = \frac{1}{n} \sum_{k=0}^{n-1} \bigl\lVert \mathbf{x}_{b+k} - \mathbf{x}_{j+k} \bigr\rVert .
```

The coordinates $`\mathbf{x}_i`$ are the space's **full coordinates** (all its components, 16 by
default, not only the three shown in a 3D view), with the percussive block appended as described
under [the groove](#the-groove) below (`matching.groove_coords`; the share is the **Groove**
option, 25 % by default). The aligned distance is computed by `Corpus.aligned`. Beats are not
stretched against one another: beat $`k`$ of the block faces beat $`k`$ of the passage, whatever
their durations, so a passage of a slower song covers more time than the block (see
[fitting a passage](#fitting-a-passage-into-its-block) below).

**The pool.** Passages come from the songs of the pool (the selection, the checked songs, an
artist or an album, as for the 3D cloud), never from the playing song itself, nor from **another
version** of it: titles are compared once what tells versions apart is cut off (everything from
" (", " - " or " [" on, so "(Live)", "- 2011 Remaster" and "[Demo]" go), case ignored. Optionally
the playing song's artist is left out too.

### The groove

A space describes how a beat sounds, but few spaces describe its **groove**, the rhythm inside the
beat. Measured on the development library, the "all" space explains only $`R^2 = 0.10`$ of the
groove, and jumps judged on the space broke it: in walks the groove changed across a jump by 1.57
(Drift) to 1.87 (Patchwork), against 1.41 from one 4 beats to the next within a song (and 2.26
between random places). The shadow's matches are therefore judged on the space's coordinates with
the **percussive block** appended (`matching.groove_coords`): the groove, the percussive timbre,
loudness, share and activity of each beat (8 + 12 + 1 + 1 + 1 = 23 numbers, kept with the space;
see [Features](analysis.md#features) for the percussive part, Fitzgerald 2010).

The block's columns have different units, and the block should weigh a chosen share of the
distances, whatever the space. Let $`\mathbf{X}`$ be the space's coordinates and $`\mathbf{P}`$ the
raw percussive block. Each column of $`\mathbf{P}`$ is standardised on the audible beats,

```math
\mathbf{Z} = \frac{\mathbf{P} - \boldsymbol{\mu}}{\boldsymbol{\sigma}} ,
```

($`\boldsymbol{\mu}`$, $`\boldsymbol{\sigma}`$ the columns' means and standard deviations over the
audible beats; a constant column is left unscaled), and the block is scaled so that its **total
variance** (the sum of its columns' variances) is a share $`\gamma`$ of the coordinates' total
variance. With $`V_X = \sum_j \mathrm{Var}(\mathbf{X}_{\cdot j})`$ and
$`V_Z = \sum_j \mathrm{Var}(\mathbf{Z}_{\cdot j})`$, both over the audible beats,

```math
\tilde{\mathbf{X}} = \Bigl[\, \mathbf{X},\; \alpha \mathbf{Z} \,\Bigr], \qquad \alpha = \sqrt{\gamma\, \frac{V_X}{V_Z}} ,
```

so that $`\mathrm{Var}(\alpha \mathbf{Z})`$ sums to $`\gamma V_X`$. The share $`\gamma`$ is
the **Groove** option, 25 % by default; at 0 (or for a space without the block) the coordinates
are used alone. Since squared distances add over columns, at $`\gamma = 0.25`$ the groove makes up
on average a fifth of the squared distance between two random beats ($`0.25 / 1.25`$).

Measured on the development library with the walks of the time, which judged their jumps the same
way until M34 (the groove change at jumps, and the look-ahead distance in the sound alone,
for Patchwork / Drift):

| Groove share | Groove change at jumps | Sound look-ahead distance |
|---|---|---|
| 0 | 1.87 / 1.57 | 0.99 / 1.08 |
| **0.25** | **1.56 / 1.22** | 1.05 / 1.17 |
| 0.5 | 1.41 / 1.20 | 1.11 / 1.22 |
| 1 | 1.30 / 1.08 | 1.20 / 1.34 |

At 25 %, a Drift jump kept the groove better than a song does from one 4 beats to the next (1.22
against 1.41), for 6–8 % more distance in the sound alone. Walks now judge jumps on [blocks of
measures](walks.md#blocks) instead, percussion being one of them; their *Present* score weighs it
to rank jumps as this share did.

## Window search

The aligned distance is exact but expensive. A library of 316 songs holds about 150 000 beats;
comparing every block of a song with every possible starting beat $`j`$ would cost, for blocks of
$`n`$ beats in $`d`$ dimensions, about $`150\,000 \times n \times d`$ operations per block, and a
song has hundreds of blocks. Candidates are therefore found first by a cheaper, approximate
search, and only those are scored exactly (`matching.py`, `Corpus.candidates`). This two-stage
design, a coarse index followed by exact re-ranking, is the usual one for nearest-neighbour search
in large collections.

### Window descriptors

Every window of $`m`$ consecutive beats is summarised by a short vector, its **descriptor**: the
means of the coordinates over up to four consecutive sub-windows. With $`Q = \min(m, 4)`$
sub-windows, the boundaries are $`o_q = \mathrm{round}(q\,m/Q)`$ for $`q = 0, \dots, Q`$, and
the descriptor of the window starting at segment $`r`$ is the concatenation

```math
\boldsymbol{\delta}_m(r) = \Bigl[\, \bar{\mathbf{x}}_{r+o_0 : r+o_1},\; \bar{\mathbf{x}}_{r+o_1 : r+o_2},\; \dots,\; \bar{\mathbf{x}}_{r+o_{Q-1} : r+o_Q} \Bigr] \in \mathbb{R}^{Q d},
```

where $`\bar{\mathbf{x}}_{a:c}`$ is the mean of $`\mathbf{x}_a, \dots, \mathbf{x}_{c-1}`$. A
descriptor thus keeps the window's shape over time, coarsely (its beginning, two middles and end),
while having a fixed size whatever $`m`$. The means come from **prefix sums**: with
$`\mathbf{S}_t = \sum_{i<t} \mathbf{x}_i`$ computed once for the whole library (in float64),

```math
\bar{\mathbf{x}}_{a:c} = \frac{\mathbf{S}_c - \mathbf{S}_a}{c - a},
```

so any descriptor costs $`O(Qd)`$ operations, however long the window.

### The tables and the search

One **table** per window length holds the descriptors of every window that may be a candidate: a
window whose first beat is in the pool and audible, that lies inside one song, and with at least
half of its beats audible. Window lengths are rounded down to one of 1, 2, 3, 4, 6, 8, 12, 16, 24,
32, 48 or 64 beats (`BUCKETS`): a block of $`n`$ beats is searched with the largest
$`m \le n`$ in that list, using the descriptor of its first $`m`$ beats, so a dozen tables serve
every block length. Tables are built on first use and the three most recently used are kept in
memory (about 40 MB each for 150 000 beats, measured before the percussive block was appended,
which makes the descriptors about 2.4 times wider: 16 + 23 columns instead of 16).

The search is a brute-force one, in float32. The squared distance between a query descriptor
$`\mathbf{q}`$ and a table row $`\mathbf{y}`$ expands as

```math
\lVert \mathbf{q} - \mathbf{y} \rVert^2 = \lVert \mathbf{q} \rVert^2 - 2\, \mathbf{q} \cdot \mathbf{y} + \lVert \mathbf{y} \rVert^2 ,
```

and since $`\lVert \mathbf{q} \rVert^2`$ is the same for every row it can be dropped from the
ranking; the squared norms of the rows are stored with the table, and the products
$`\mathbf{q} \cdot \mathbf{y}`$ for 16 queries at a time are one matrix product. The search first
asks for $`3k`$ neighbours ($`k`$ = 100 for the shadow) and keeps those from usable songs whose
whole $`n`$-beat passage fits inside the song; when fewer than $`k`$ remain (the pool is small, or
*no repeats* excludes much of it), it asks again for four times as many, up to 3 200. An earlier
version used scikit-learn's brute-force search, which kept float64 copies and large temporaries
(a peak of 720 MB); this one peaks at about 410 MB, of which 190 MB are Python, the libraries and the
space.

### Exact scores

The candidates (up to 100 per block) are then scored exactly by $`D(b, j; n)`$ over the block's
full length. All blocks of the same length are searched together, one search per distinct length.

## Blocks

How the playing song is cut decides the character of the shadow: short blocks give a collage,
long ones an accompaniment. Three ways are offered (`ShadowMatcher.blocks`):

- **Every N beats**: a fixed grid of $`N`$ beats from the song's start.
- **At state changes**: a change of [sound state](sound-states.md) starts a new block, but only once
  the current one has lasted the minimum (states often change from one beat to the next, so cutting
  at every change would be nearly cutting at every beat: in the development library 714 pieces
  against 904 for one-beat blocks, and 233 with a minimum of 4). Blocks longer than the maximum are
  split into pieces of the maximum.
- **Adaptive**: blocks of between *min* and *max* beats, each cut where the *next* block will find
  its best match.

The adaptive rule needs a measure of how well a block starting at a given beat can be matched. For
every beat $`s`$ of a run of audible beats, the 20 nearest candidates of a block of the minimum
length $`n_{\min}`$ starting there are scored exactly, and the best is kept:

```math
\mathcal{Q}(s) = \min_{j \in \mathcal{C}(s)} D(s, j; n_{\min}).
```

From the start $`s`$ of each block, the cut $`c`$ goes where that is lowest within the allowed
window,

```math
c = \arg\min_{\,s + n_{\min} \;\le\; c \;\le\; \min(s + n_{\max},\; e - n_{\min})} \mathcal{Q}(c),
```

where $`e`$ is the end of the run; the window's upper end keeps room for a last block of at least
the minimum. When at most $`n_{\max}`$ beats remain, they form the last block.

In all three, **silence** (see [Silence](analysis.md#silence)) always cuts blocks and is never
matched: the grid or the cuts are laid over each run of audible beats separately, and silent beats
get no shadow.

## Scoring a candidate

### Closeness and junction

A candidate that is close to its block but does not follow on from the previous piece makes the
shadow jump about at every block. Each candidate $`j`$ is therefore scored on two things: its
**closeness** $`D(b, j; n)`$, and its **junction** $`J(j)`$, how well it would join what the shadow
has just played. The junction compares the beats that precede the candidate *in its own song*
with the last beats the shadow played, the most recent pairs weighing most. Let $`h_{-1}, h_{-2}, \dots`$ be the beats the shadow has played, the latest first, $`L`$ the **look back** (0–8 beats;
fewer while fewer have been played),
and $`\lambda = 0.75`$ the decay (`DECAY`). Then

```math
J(j) = \frac{\sum_{i=1}^{L} \lambda^{\,i-1}\, v_i \, \bigl\lVert \mathbf{x}_{j-i} - \mathbf{x}_{h_{-i}} \bigr\rVert}{\sum_{i=1}^{L} \lambda^{\,i-1}\, v_i},
```

where $`v_i`$ is 1 when beat $`j - i`$ is still in the candidate's song and 0 otherwise.
Each beat further back thus weighs 0.75 times the one after it: 1, 0.75, 0.56, 0.42, … A candidate
at its song's very start, with no beat before it, is compared instead by its own first beat with
the last beat played, $`\lVert \mathbf{x}_j - \mathbf{x}_{h_{-1}} \rVert`$ (`Corpus.junction`).

The two are mixed by the **join** weight $`w`$ (0–1):

```math
\mathrm{score}(j) = (1 - w)\, D(b, j; n) + w\, J(j),
```

lower being better. With a look back of 0, or before anything has been played, $`w`$ is taken as 0
and only closeness counts.

**The natural continuation.** The passage that simply continues the one just played (the beat after
the last one played, in the same song) has as its preceding beats exactly the beats just played, so
its junction is 0. It is therefore always added to the candidates when it is usable (inside its
song for the whole block, audible, in the pool), and with a strong join weight it wins whenever it
is also reasonably close: this is the shadow's **smoothness** knob. Left alone, though, a strong
join weight keeps the shadow on one song for good (in development the DJ preset stayed on one song
for 90 s). A **longest run** (*max run*, 32 beats by default) limits it: once a passage has been
continued for $`R`$ beats and the next block of $`n`$ beats would take it past the limit
($`R + n`$ greater than *max run*), the continuation is removed from the candidates and the shadow
moves on.

### No repeats

Without a rule, the same few close songs would come back block after block. **No repeats** removes
the candidates from the songs picked in the last $`N`$ blocks (4 by default; continuations do not
count as picks and are never removed). If that leaves nothing, the search is run again, wider,
among the other songs only; only if still nothing is left are the recent songs allowed again.

### Variety

Taking the best score every time makes the shadow deterministic: the same song always gets the same
shadow. **Variety** $`k`$ picks among the $`k`$ best scores instead, at random but weighted towards
the best (`matching.pick`). With the candidates sorted so that $`s_1 \le s_2 \le \dots \le s_k`$,
candidate $`i`$ is picked with probability

```math
P(i) = \frac{\exp\bigl(-(s_i - s_1)/T\bigr)}{\sum_{l=1}^{k} \exp\bigl(-(s_l - s_1)/T\bigr)}, \qquad T = 0.1,
```

a softmax with temperature $`T`$ (`TEMPERATURE`), in units of distance in the space: a candidate
0.1 worse than the best is $`e^{-1} \approx 0.37`$ times as likely, one 0.3 worse about 0.05 times.
The random generator is seeded with the **seed**, so a shadow can be heard again exactly; $`k = 1`$
always takes the best.

## Fitting a passage into its block

A passage of $`n`$ beats from another song rarely lasts as long as the $`n`$ beats of the block:
the two songs have different tempos. Let $`L`$ be the block's duration (from its first beat's start
to its last beat's end) and $`M`$ the matched passage's. Three **fits** handle the difference:

- **Cut and fill** (the default) plays only the matched beats. If $`M \ge L`$, the passage is cut
  at the block's end. If it is shorter by more than 60 ms (`MIN_FILL`; smaller gaps let the
  passage run on), the rest of the block is matched again: the main beats from the one in which the
  gap begins to the block's end are matched against passages of other songs (not the song just
  used), 20 candidates scored exactly, and the best fills the gap, starting as far into its passage
  as the gap starts into its beat. With nothing to fill with, the passage runs on. Matched passages
  are often shorter than the block (a slow song against faster ones): in development, 40–50 % of
  blocks were filled.
- **Free** plays the block's duration from the matched moment, whatever the beats do.
- **Stretch** time-stretches the matched beats to the block's duration, pitch kept, so the shadow
  keeps the playing song's beat. The stretch ratio $`\rho = M/L`$ must lie in
  $`[1/2, 2]`$ (`MAX_STRETCH`); beyond, the passage plays free. A difference under 1 ms is not
  stretched.

Stretching uses librosa's **phase vocoder** (`librosa.effects.time_stretch`; Flanagan & Golden 1966,
Laroche & Dolson 1999): the short-time spectrum is resampled in time and the phases are advanced
consistently, so the duration changes while the pitch does not. A stretched piece is decoded at its
own length, crossfade margins included (scaled by $`\rho`$), and stretched as a whole; this takes
about 6 ms of one processor core for a 2-second piece (see [Cost](storage-and-cost.md#cost)).
Phase vocoders smear sharp attacks a little (Driedger & Müller 2016), which is why *cut and fill*
stays the default.

## Loudness

The songs of a library are mastered at very different levels, so a matched passage may be much
louder or quieter than the block it shadows. Each piece gets a **gain** that brings its stored
loudness to the main block's (`ShadowMatcher._gain`). With $`\ell_i`$ the stored per-beat
loudness (dB) of segment $`i`$, and $`\mathcal{A}`$ the audible beats of the block,

```math
g = \mathrm{clip}\Bigl( \tfrac{1}{|\mathcal{A}|} \textstyle\sum_{i \in \mathcal{A}} \ell_i \;-\; \tfrac{1}{n} \sum_{k=0}^{n-1} \ell_{j+k},\; -24,\; +12 \Bigr) \ \mathrm{dB}.
```

The limits keep a nearly silent passage from being raised into noise. Since every piece is matched
to the song's loudness, the shadow at full level is as loud as the song.

## Sound

### Crossfades

A cut lies where a beat starts, 8 ms before its hit ([Segments](analysis.md#segments)). A crossfade
centred on it would let the end of one piece sound over the next one's hit and bring that hit in half
faded, so the crossfade comes **before** the cut: its middle is half a crossfade early (20 ms at most, `EARLY`), and
one of up to 40 ms is over as the new piece's first hit sounds whole. Each piece is decoded by ffmpeg
with that extra audio before it, and faded in and out, so consecutive pieces overlap by one crossfade.
Longer crossfades, as *DJ*'s of a beat, stay almost centred: there both songs' hits fall together. The fades are
**equal-power**: over a crossfade of $`X`$ samples the fade-in is
$`\sqrt{t/X}`$ and the fade-out $`\sqrt{1 - t/X}`$, so the sum of their squares, the power of two
uncorrelated signals mixed, stays 1 through the overlap. The crossfade is set in milliseconds or in
beats; in beats, it uses the playing song's median beat.

### The live voice

Live, the plan is played by a `ShadowStream`. It keeps its own clock in the playing song's time.
The pieces sounding within the next 6 s are decoded ahead by three threads (the same `piece_audio`
as the offline render, so live and exported sound agree sample for sample), and pieces left more
than 1 s behind are forgotten. A mixer sums the pieces in blocks for the audio device, in its own
thread (as the Audition decks, with 80 ms buffered). A piece not decoded in time is silent until it
is, then fades in over 5 ms, as after a seek; changes of level ramp over one block.

The main song stays on the player, which cannot pan it; the shadow is panned (fully right by default)
and passes the **soft limiter**: below a knee $`\kappa = 0.8`$ the signal is unchanged, and above it
a sample $`x`$ becomes

```math
\mathrm{sign}(x) \Bigl( \kappa + (1 - \kappa) \tanh \frac{|x| - \kappa}{1 - \kappa} \Bigr),
```

which never exceeds 1. The two outputs are not sample-locked: whenever the shadow's clock (less the
80 ms buffered) and the player's position differ by more than 0.15 s (`RESYNC`; a seek, for
instance), the shadow jumps to the player's position. In use the two keep within a few hundredths of
a second.

### Balance

The **balance** $`\beta \in [-1, 1]`$ is a crossfader between the two voices (`balance_gains`). In the
middle both play at full level; towards one end the *other* voice goes down, by up to 30 dB
(`BALANCE_DB`), and is off at the end. As linear gains,

```math
g_{\text{shadow}} = \begin{cases} 10^{-30\,|\beta|/20} & \beta < 0 \\ 1 & \beta \ge 0 \end{cases}, \qquad
g_{\text{song}} = \begin{cases} 1 & \beta \le 0 \\ 10^{-30\,\beta/20} & \beta > 0 \end{cases},
```

each set to 0 at $`|\beta| = 1`$. The song goes down through the player's volume.

### Export

**Export** renders the same plan offline: the song decoded whole, the shadow summed as above, both
mixed with the balance and pan as set, and the result written to a WAV file (or the shadow alone).

## Presets

The options combine into a few useful characters (`PRESETS`):

| Preset | Blocks | Look back | Join | Other | Crossfade |
|---|---|---|---|---|---|
| Collage | every 1 beat | 0 | 0 | variety 3 | 8 ms |
| Patchwork | every 4 beats | 1 | 0.3 | | 20 ms |
| Drift | adaptive 4–16 | 4 | 0.4 | | 40 ms |
| Sections | at state changes, 4–32 | 2 | 0.3 | | 60 ms |
| DJ | adaptive 16–64 | 8 | 0.5 | fit free, longest run 64 | 1 beat |

The remaining options keep their defaults (no repeats 4, longest run 32, variety 1, cut and fill,
groove share 25 %). Measured when the presets were introduced (before the groove share existed), on 60 s of *Slippery People* from 0:30 (DJ 90 s), they give Collage
177 pieces from 77 songs; Patchwork 48 from 28; Drift 22 from 14 (5 of them continuations); Sections
41 from 23 (8 continued); DJ 3 pieces of about 22 s from 3 songs. Drift without look back gives 21
pieces from 18 songs, none continued: the look back is what lets the shadow stay with a passage.
Every preset plans a whole song in a median 0.3–0.9 s of one processor core (see
[Cost](storage-and-cost.md#cost)).

---

← [Song statistics](song-statistics.md) · [Contents](index.md) · [Walks](walks.md) →
