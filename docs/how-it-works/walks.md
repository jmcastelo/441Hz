[How it works](index.md) › Walks

# Walks

The shadow voice follows a song; a **walk** has no song to follow. From a starting beat it plays on
in that song for a while, then **jumps** to a beat of another song (or elsewhere in the same one)
that continues what was playing, plays on there, jumps again, and so on, so that a new piece of
music is stitched together from consecutive pieces of the library's songs. The idea belongs to the
family of concatenative synthesis (Schwarz 2006, 2007) and of resynthesis from beat-synchronous
segments (Jehan 2005); its closest ancestor is *The Infinite Jukebox* (Lamere 2012), which plays one
song endlessly by jumping between beats that sound alike. A walk does the same across a whole
library, and can be steered through the space.

A walk (`walk.py`) is a list of **pieces**, each a run of consecutive beats of one song, played one
after another on the walk's own timeline; between two pieces the walk jumps. Pieces are the
shadow's pieces ([the shadow voice](shadow-voice.md)), so the same code decodes, stretches,
crossfades and mixes them, live or offline; the walk's own clock is the master (there is no song to
follow). Candidates are found by the shadow's window search and scored with the same distances.

**Continuation, not resemblance.** The obvious rule, jumping to the beat most similar to the
*current* one, does not work: it circles inside a cluster of near-identical beats (A → B → A) and
loses any sense of moving on. A walk instead jumps to a beat that resembles **what would have come
next** in the song being left, and whose own past resembles **what has just been played**. A jump
then sounds like a continuation from both sides.

## Judging a jump

Suppose the walk is playing a piece and considers cutting it after beat $`q`$. A candidate beat
$`c`$ (the first beat of the next piece, in another song or elsewhere in the same one) is judged on
both sides of the cut:

- **look ahead** ($`a`$ beats, 1, 2 or 4 in the presets): the beats that would have come next in
  the song being left, $`q+1, \dots, q+a`$, against $`c`$ and its next beats, beat by beat;
- **look back** ($`b`$ beats, 0 to 8): the last beats played, across pieces and songs, against the
  beats preceding $`c`$ in its own song: the shadow's [junction](shadow-voice.md#closeness-and-junction)
  $`J(c)`$.

In both, each beat further from the cut weighs $`\lambda = 0.75`$ times less. Only the next beats of
the song being left that exist and are audible are used; call their number $`a' \le a`$. Of the look
back, at most as many beats as have been played count, $`b' \le b`$ (and when no next beat exists at
all, $`a' = 0`$, at least one beat of look back is used). With the weights

```math
W_a = \sum_{k=0}^{a'-1} \lambda^k, \qquad W_b = \sum_{i=0}^{b'-1} \lambda^i ,
```

the **jump score** is the weighted mean of the two sides (`Walker._score`):

```math
S(c) = \frac{\displaystyle\sum_{k=0}^{a'-1} \lambda^k \,\bigl\lVert \mathbf{x}_{c+k} - \mathbf{x}_{q+1+k} \bigr\rVert \;+\; W_b\, J(c)}{W_a + W_b} .
```

Lower is better: a score of 0 would be a seamless continuation. The two sides weigh in proportion to
their lengths; with Drift's look back 4 and look ahead 2, $`W_b = 2.73`$ and $`W_a = 1.75`$, so the
past counts for about 61 % of the score. The coordinates are the space's full coordinates with the
percussive block appended ([the groove](#the-groove)). The score is the **junction** the strip
shows. For scale, on the development library ("all" space, 16 dimensions) the best jump from a cut
scores about 0.94 and a cut's typical candidate about 1.5.

**Candidates.** The geometry of the score suggests the search: the $`b'`$ beats before the cut and
the $`a'`$ after it form one window of $`b' + a'`$ beats, starting at $`q - b' + 1`$, and a good
candidate is one whose own surroundings (its $`b'`$ preceding beats and itself with its next
$`a' - 1`$) form a similar window. The shadow's [window search](shadow-voice.md#window-search) is
therefore run on that whole context, so one search covers both sides of the junction; the 60
nearest windows per cut (`CANDIDATES`) give the candidates, which are then scored exactly by
$`S(c)`$. A candidate must lie inside its song, be audible and not played already, and may not be
$`q + 1`$ itself (carrying on is not a jump).

## Pieces

Where to cut is as important as where to go: a cut in the middle of a phrase, into a good candidate,
can still sound worse than a cut a few beats later into a merely decent one. Two kinds of pieces are
offered:

- **Fixed**: a cut every $`N`$ beats, whatever the junction.
- **Adaptive**: every cut between *min* and *max* beats from the piece's start is judged, and the
  walk cuts where the best jump is best.

For the adaptive kind, a piece starting at beat $`s`$ may be cut after any $`q`$ in the window
$`s + n_{\min} - 1 \le q \le s + n_{\max} - 1`$. Each cut gets its candidates and their scores
$`S_q(c)`$ (with the steering costs added, see [Steering](#steering)), and the walk takes the pair

```math
(q^*, c^*) = \arg\min_{q,\; c} S_q(c),
```

then picks the jump after $`q^*`$ with variety (below). In development, cutting at the best junction
within the window sounded better than cutting at the first junction good enough.

Either kind ends earlier at its song's end, before silence or a beat already played, and, when the
walk [holds its key](#holding-the-key), before its key changes.

### The threshold

Even the best cut of a window may be a poor one. With a **threshold** (a share $`p`$, e.g. 0.3), the
walk jumps only where it joins well: it remembers the best score of every window it has seen,
$`\beta_1, \beta_2, \dots`$, and once it has seen 8 windows (`THRESHOLD_WARMUP`) a window passes
only if its best score is within the best share $`p`$ of them,

```math
\min_{q,\,c} S_q(c) \;\le\; \tau = \mathrm{quantile}_p\bigl(\beta_1, \beta_2, \dots\bigr).
```

A window that does not pass lets the piece carry on into the next window (each of
$`n_{\max} - n_{\min} + 1`$ further cuts), for at most 8 windows (`CARRY_LIMIT`) and as long as its
song lasts; if none passes, the walk cuts at the best cut of all the windows seen. The threshold
**calibrates itself** on the walk because jumps judged after other jumps (the look back then spans
several songs) score worse than jumps sampled from songs as they are: a threshold sampled once from
the songs was too strict, and pieces carried on for 65–115 beats.

### Variety

Variety picks among the best $`k`$ jumps of the chosen cut exactly as in
[the shadow voice](shadow-voice.md#variety), with probabilities proportional to
$`\exp(-(S - S_{\text{best}})/0.1)`$ and a seeded random generator (3 by default; 1 always takes
the best).

### Presets

| Preset | Pieces | Look back / ahead | Crossfade | Key |
|---|---|---|---|---|
| Collage | fixed, 1 beat | 0 / 1 | 8 ms | off |
| Patchwork | fixed, 4 beats | 0 / 2 | 20 ms | off |
| Drift | adaptive, 4–16 | 4 / 2 | 40 ms | off |
| Wander | adaptive, 2–8 | 1 / 2 | 40 ms | off |
| DJ | adaptive, 16–64 | 8 / 4 | 1 beat | held (100 %) |

The other options keep their defaults (variety 3, no repeats 6, free tempo, no threshold, groove
share 25 %). Measured before the groove share existed, on 60 s from *Here Comes Your Man* and from *Slippery People* (DJ 90 s), they
gave (DJ without the key): Collage 125 / 127 pieces from 90 / 89 songs; Patchwork 32 / 33; Drift 14 / 14 (median 9
beats); Wander 28 / 26; DJ 4 / 6 (median 46 / 30 beats). Drift's median junction was 1.14 / 0.94.

## Guard rails

A few rules keep a walk from going round in circles:

- **No beat is played twice.** A piece ends at its song's end, before silence or before a beat
  already played; the walk then jumps. A jump never lands back in the piece just played.
- **No repeats.** A song is not jumped to within the last *no repeats* pieces (6 by default). The
  song playing counts, so with no repeats the walk never jumps within it: in a first try it did, to
  a repeat of the same chorus, which joins better than anything else.
- **Other songs only** also excludes the playing song and its other versions (titles compared
  without "(Live)", "- Remastered" and the like, as for the shadow).
- With nowhere new to go, recent songs are allowed again.

## Sound

**Loudness.** Each piece is brought to the loudness of the walk's start: with $`\ell_i`$ the stored
per-beat loudness (dB), $`\ell_{\text{ref}}`$ the mean over the first 8 audible beats from the
starting beat (`REF_BEATS`), and $`\mathcal{A}`$ the audible beats of the piece, its gain is

```math
g = \mathrm{clip}\Bigl( \ell_{\text{ref}} - \tfrac{1}{|\mathcal{A}|} \textstyle\sum_{i \in \mathcal{A}} \ell_i ,\; -12,\; +12 \Bigr) \ \mathrm{dB}.
```

**Tempo.** Beats play at their own lengths (*free*, the default, preferred by ear: stretching short
beats smears them), or every piece is **stretched**, pitch kept, so that its beats last the walk's
beat $`\theta`$ (set as a BPM, or the starting song's median beat). A piece of $`n`$ beats lasting
$`L`$ seconds in its song would need the ratio $`r = \theta n / L`$. Songs are often felt at double
or half the tempo of their beat track, though, and stretching a song felt at double tempo to twice
its length would not keep its feel; the ratio is therefore **folded** by factors of two into
$`[1/\sqrt{2}, \sqrt{2}]`$ (`fold`):

```math
r_{\text{folded}} = r \cdot 2^{-k}, \qquad k = \mathrm{round}(\log_2 r),
```

and the piece plays for $`r_{\text{folded}} L`$ seconds, unless $`|r_{\text{folded}} - 1| < 0.001`$.
In a Drift walk from *Here Comes Your Man* the ratios ranged over 0.74–1.35. Stretching is the
shadow's [phase vocoder](shadow-voice.md#fitting-a-passage-into-its-block) (Laroche & Dolson 1999):
about 6 ms of one processor core for a 2-second piece. A crossfade set in beats follows the common beat.

## Endless walks

A walk keeps its state: the beats played, the last 64 beats (its history, for the look back), the
recent songs, its random generator, the sound states it has played, and where the next piece
starts. It can therefore be planned on and on (`Walk.more`): live, it is planned in 30-second chunks
in a background thread, more whenever less than 20 s is planned ahead of where it plays. A walk
planned in chunks is the same walk as one planned at once. Planning a minute takes about 0.25 s of
one processor core (see [Cost](storage-and-cost.md#cost)).

## Keeping a walk

**Re-rolling and removing.** A re-roll or a removal rebuilds the walk from the pieces kept
(`Walker.resume`): they are re-timed from 0, their beats marked played, their songs recent, their
states counted. The jump after the last kept piece is then picked again, with a random generator
seeded by the seed, the number of pieces kept and the attempt, and never to a beat already tried
there. After a removal, the piece that followed the removed one joins another piece now, so its
junction is unknown (shown as "—").

**Recipes.** A **recipe** is JSON (`to_recipe`): the options, the space and pool, and per piece its
song (id, file path and label), where it starts in its song, its length on the walk's timeline, its
length in its own song when stretched, its gain, junction and number of beats (and a song walk's
part and fade, below). Loading one finds each song by id, or by path when the id no longer matches
(the library may have been rescanned), and its beats again in the space; songs no longer there are
left out and named.

## The groove

A space describes how a beat sounds, but few spaces describe its **groove**, the rhythm inside the
beat. Measured on the development library, the "all" space explains only $`R^2 = 0.10`$ of the
groove, and walk jumps broke it: the groove changed across a jump by 1.57 (Drift) to 1.87
(Patchwork), against 1.41 from one 4 beats to the next within a song (and 2.26 between random
places). Jumps (and the shadow's matches) are therefore judged on the space's coordinates with the
**percussive block** appended (`matching.groove_coords`): the groove, the percussive timbre,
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

Measured on the development library (the groove change at jumps, and the look-ahead distance in
the sound alone, for Patchwork / Drift):

| Groove share | Groove change at jumps | Sound look-ahead distance |
|---|---|---|
| 0 | 1.87 / 1.57 | 0.99 / 1.08 |
| **0.25** | **1.56 / 1.22** | 1.05 / 1.17 |
| 0.5 | 1.41 / 1.20 | 1.11 / 1.22 |
| 1 | 1.30 / 1.08 | 1.20 / 1.34 |

At 25 %, a Drift jump keeps the groove better than a song does from one 4 beats to the next (1.22
against 1.41), for 6–8 % more distance in the sound alone.

## Steering

Left to itself, a walk goes wherever the best jumps lead. Four options steer it, each a **cost**
added to every candidate's score before the cut and the jump are chosen (`Walk._steer`); the
junction shown stays the plain one. The costs are measured in units of the cut's **typical
candidate score**, the median $`\tilde S_q`$ of the scores of the cut's candidates, so that a
strength means the same thing in any space and with any look back. With strengths $`\mu`$
(momentum), $`\alpha`$ (anchor), $`\pi`$ (palette) and $`\kappa`$ (key), all 0–1, the steered score is

```math
S'_q(c) = S_q(c) + \tilde S_q \,\Bigl[ \mu\, C_{\text{mom}}(c) + \alpha \bigl( C_{\text{anc}}(c) + C_{\text{teth}}(c) \bigr) + \pi\, C_{\text{pal}}(c) + \kappa\, C_{\text{key}}(c) \Bigr],
```

each cost $`C`$ lying between 0 and 1, except the key's (see [holding the key](#holding-the-key)). Where a candidate goes is described by the mean of its next
four beats in its song, $`\bar{\mathbf{y}}_c`$ (beats past its song's end replaced by its last).

### Momentum

**Momentum** prefers jumps that carry on in the direction the walk is heading, so that it travels
rather than jitters. The heading $`\mathbf{h}`$ goes from the previous piece's mean place to the
playing piece's, $`\bar{\mathbf{x}}_{\text{here}}`$, and the step from the playing piece to the
candidate's next beats is $`\boldsymbol{\Delta}_c = \bar{\mathbf{y}}_c - \bar{\mathbf{x}}_{\text{here}}`$.
With $`\theta`$ the angle between them,

```math
C_{\text{mom}}(c) = \frac{1 - \cos\theta}{2}, \qquad \cos\theta = \frac{\mathbf{h} \cdot \boldsymbol{\Delta}_c}{\lVert \mathbf{h} \rVert \, \lVert \boldsymbol{\Delta}_c \rVert},
```

0 straight ahead, 1 straight back. On Drift from *Here Comes Your Man* (90 s, three seeds), momentum
100 % took the net travel from 1.40 to 1.74, for junctions 1.09 → 1.23.

### Anchor and tether

The **anchor** keeps the walk from drifting away for good: it pulls towards a set of beats
$`\mathcal{A}`$ (the starting song by default, or the focused song, a sound state or the waypoints;
up to 256 of them kept, evenly spaced). The distance from a candidate's next beats to the anchor is
taken to its nearest anchor beat, $`d_{\mathcal{A}}(\mathbf{y}) = \min_{i \in \mathcal{A}} \lVert \mathbf{y} - \mathbf{x}_i \rVert`$, and compared with a typical beat's: the median
$`\sigma_{\mathcal{A}}`$ of $`d_{\mathcal{A}}`$ over 512 beats spread evenly over the space. Then

```math
C_{\text{anc}}(c) = \tfrac{1}{2} \mathrm{clip}\Bigl( \frac{d_{\mathcal{A}}(\bar{\mathbf{y}}_c)}{\sigma_{\mathcal{A}}},\; 0,\; 2 \Bigr).
```

Closeness alone is not everything: some places are near the anchor but hard to come back from
smoothly. The **tether** adds a cost for landing where the way back to the anchor is much worse
than usual, read from the [map of joins](#the-map-of-joins) below: with $`R(r)`$ the best worst
junction with which the anchor can be reached from region $`r`$ (`WalkMap.reach`), and
$`\mathrm{median}(R)`$ its median over all regions,

```math
C_{\text{teth}}(c) = \mathrm{clip}\Bigl( \frac{R(r_c) - \mathrm{median}(R)}{0.5},\; 0,\; 1 \Bigr),
```

where $`r_c`$ is the candidate's region: a way back worse than usual by 0.5 (`TETHER_SPAN`) or more
costs the most. The anchor's two costs together reach up to twice its strength. On Drift (120 s,
three seeds, anchor 100 %):

| From | Anchor | Distance to the start song | Pieces in hard-to-return places | Junction |
|---|---|---|---|---|
| *Here Comes Your Man* | off | 1.14 | 12 % | 1.09 |
| | distance | 0.86 | 5 % | 1.04 |
| | distance + tether | 0.84 | 0 % | 1.02 |
| *Slippery People* | off | 1.65 | 3 % | 1.03 |
| | distance | 1.28 | 3 % | 1.04 |
| | distance + tether | 1.31 | 0 % | 1.03 |

An anchored walk therefore needs the map, which is prepared on its first use.

### Palette

A song uses few sounds; a free walk uses two or three times as many, and over minutes it becomes a
medley of sound worlds. Measured on 360 beats of each, songs use about 12 sounds (2 to the entropy of
their [sound states](sound-states.md); Shannon 1948), Collage, Patchwork and Wander walks 29–33,
Drift 24 and DJ 17. The **palette** keeps a walk to a song's few sounds. The walk counts the states
of every audible beat it plays (not only those of the look back). Once it has played $`P`$ distinct
states, the palette's size, a jump costs more the more of its candidate's next 8 beats
(`PALETTE_AHEAD`, within its song) are in states it has not played:

```math
C_{\text{pal}}(c) = \omega \cdot \frac{\#\{\, k < 8 : z_{c+k} \ge 0,\ z_{c+k} \text{ not played} \,\}}{\#\{\, k < 8 : z_{c+k} \ge 0 \,\}},
```

with $`\omega = 1`$ once $`P`$ states have been played and $`\omega = 0`$ before (song walks use a
small $`\omega`$ before too, see [sharing sounds](#sharing-sounds)). By default $`P`$ is the median
number of distinct states the space's songs play (`song_states`; 27 of 48 in the "all" space), or
a size set by hand. In the development measurements (five presets, 60 s), palette 100 % cut the
states a walk uses from 17–33 to 11–14, for a small rise in the junctions (Patchwork median
0.97 → 1.00, Drift 1.10 → 1.15); stronger costs changed little.

### Holding the key

A jump that joins well in the space may still land in a distant key. Harmony is one block of the
space among several, and its chroma and notes count the pitch classes two beats share, not how
their keys relate: G major and E minor share six notes and sound close, C major and F♯ major share
two and clash, yet a jump scores on all the other blocks too. A piece may also modulate on its own
before the walk jumps. So a walk moves through keys as a collage does, where a song moves by steps:
to the dominant or the subdominant, to the relative minor, and back. DJs call joining tracks in
neighbouring keys *harmonic mixing*, and lay the keys out for it on the circle of fifths. Holding
the key (`WalkOptions.key`) makes a walk do the same.

**Places on the circle.** A key and its relative minor use the same seven notes (C major and
A minor: the white keys), and key estimation from audio confuses them more than any other pair.
Each beat is therefore given one of 12 **places** on the circle of fifths ($`j`$ = 0 for C, 1 for
G, 2 for D, …, 11 for F), each a major key with its relative minor (`analysis/keys.py`). Two
neighbouring places share six of their seven notes; places $`i`$ and $`j`$ lie
$`d(i,j) = \min(|i-j|,\ 12-|i-j|)`$ steps apart, from 0 to 6 (the tritone).

**Evidence.** With $`\mathbf{p}_t`$ beat $`t`$'s pitch-class shares (its notes folded into one
octave; `Embedding.pitch_classes`), $`\bar{\mathbf{p}}_t`$ their mean over the $`W`$ beats centred on
it (within its song), $`\mathbf{a}`$ and $`\mathbf{b}`$ the Krumhansl–Kessler profiles of C major and
C minor (Krumhansl & Kessler 1982), $`\mathbf{a}^{(k)}`$ a profile turned to tonic $`k`$ and $`\rho`$
Pearson's correlation, place $`j`$'s evidence is the better of its major key's and its relative
minor's:

```math
e_{t,j} = \max\bigl(\rho(\bar{\mathbf{p}}_t, \mathbf{a}^{(7j)}),\ \rho(\bar{\mathbf{p}}_t, \mathbf{b}^{(7j-3)})\bigr),
```

tonics counted in semitones mod 12 (place 1's major tonic is $`7 \cdot 1`$ = G, its minor's
$`7 - 3`$ = E). This is key-finding by profile correlation (Krumhansl 1990; Temperley 1999) on a
short window, and alone it is jittery: on the library on the development PC (517 songs, 287 037
beats), the best of the 24 keys on 16 beats wins by a median margin of only 0.087 in correlation;
the next window has the same key 46 % of the time, but a key within one step of the circle 70 %,
which is why places, not keys, are followed.

**The key track.** A hidden Markov model over the 12 places (Rabiner 1989), decoded along each
song by the Viterbi algorithm (Viterbi 1967), as Noland & Sandler (2006) follow keys: emission
log-probabilities $`\beta\, e_{t,j}`$ on $`W = 8`$ beats with $`\beta = 12`$, and transitions that
mostly stay, now and then move one step and rarely leap,

```math
A_{ij} = \begin{cases} 1 - 2\epsilon - \varphi & d(i,j) = 0, \\ \epsilon & d(i,j) = 1, \\ \varphi / 9 & \text{otherwise,} \end{cases}
```

with $`\epsilon = 0.002`$ and $`\varphi = 0.0005`$ a beat. The track $`k_t`$ still changes about 27
times a song (a median run of 12 beats), 59 % of the changes by one step: much of it is chord
motion between neighbours, such as tonic and dominant, which the tolerance of one step below
absorbs. Its **clarity** reads the place's evidence on 16 beats,

```math
c_t = \mathrm{clip}\Bigl( \frac{e^{(16)}_{t,k_t} - 0.5}{0.3},\ 0,\ 1 \Bigr),
```

0 for a silent beat or one without notes; a beat is **clear** from $`c_t \ge 0.5`$ on, 58 % of the
audible beats (median clarity 0.62). The places are scales rather than tonics: in Kala Ramnath's
album, all on a tonic of D, *Rageshri* lies at D, *Bihagada* at A (its C♯ pulls the major profile a
step up) and *Bhairavi* at F, the place of D minor, four steps from Bihagada.

**Holds.** From each beat, the **hold** $`h_t`$ counts the beats (itself included) before the first
clear beat $`u`$ more than one step from its place ($`d(k_u, k_t) > 1`$), a silent beat or its song's
end, up to 64 (`keys.holds`). Unclear beats (drums, noise, chromatic runs) never break a hold. On
the library the median hold is 57 beats; 97 % of beats hold at least 4, 82 % at least 16 and 47 %
the full 64.

**The two rules.** With the key on, at any strength, a piece starting at beat $`s`$ ends by beat
$`s + h_s - 1`$ (`Walk._run_end`): it never plays past a change of key. And a landing $`c`$ after
that piece costs, in the steering above,

```math
C_{\text{key}}(c) = \max\bigl(d(k_s, k_c) - 1,\ 0\bigr)\, c_c + \frac{\max(m - h_c,\ 0)}{m},
```

where $`m`$ is the shortest piece (*Min*, or *Every* for fixed pieces): each step beyond one from
the key the piece held, times the landing's clarity, and up to one more for landing where the key
will not hold for a shortest piece. A tritone costs 5 typical scores at full strength, so it is
taken only when nothing else is near.

The reference is the key the piece *started* in, not the one at the cut: compared at the cut, the
walk could creep a step per piece. Each jump thus modulates at most to a neighbouring place. On the
development PC's library (60 walks of 90 s from random clear beats, in *all*; the landings
counted where both beats are clear; the timbre and loudness steps from the beat cut after to the
beat landed on):

| | Pieces holding their key | Piece beats (median) | Landing within a step of the held key | Timbre step | Loudness step | Junction |
|---|---|---|---|---|---|---|
| Drift | 94 % | 8 | 52 % | 0.71 | 2.62 dB | 1.52 |
| Drift, key held | 100 % | 8 | 100 % | 0.70 | 2.25 dB | 1.55 |
| DJ | 72 % | 31 | 48 % | 0.80 | 3.22 dB | 1.65 |
| DJ, key held | 100 % | 27 | 100 % | 0.79 | 2.34 dB | 1.79 |

At random a landing would be within a step 25 % of the time (3 places of 12). Drift's short pieces
rarely drift by themselves; held, the key the walk carries moves a step at a time. DJ's long pieces
drift out of their key 28 % of the time; held, they are a little shorter and their junctions 8 %
worse, which is why the *DJ* preset holds the key and the others do not. A key-compatible
candidate is nearly always among the good ones already: even a quarter of the strength makes every
clear landing compatible, and the loudness steps even shrink. Beats with no clear key neither break
a hold nor cost as landings, so passages without one join anything.

**Why not a Tonnetz space.** Placing beats by their Tonnetz (the [circles of fifths and
thirds](spaces.md#display-axes); Harte, Sandler & Gasser 2006), whose circles are the Fourier
components of the pitch-class distribution that carry harmonic function (Quinn 2006; Yust 2015;
Amiot 2016), was tried first. Its walks join more smoothly in the Tonnetz itself (Drift steps 0.74
against 1.24 in *all*), but a beat's ten Tonnetz neighbours are no closer in key than its ten
chroma neighbours (1.94 against 1.97 steps on the circle), and by ear the walks stayed collages:
what was missing was not *which pieces sound alike* but *which moves between keys sound natural*.

The key track is computed when a walk first needs it, from the space's pitch classes (about a
second for 300 000 beats); a space saved before them reads them from the analysis when it is first
opened.

## The map of joins

Momentum and the anchor look one jump ahead. Getting somewhere, to a chosen song for instance,
needs a view of the whole library: which places lead, in a few good jumps, to the goal. Distance in
the space barely helps (a random beat is about 1.55 from the nearest beat of *any* song, as far as a
typical candidate), so the walk uses a **map of joins** (`walk_map.py`), a graph of where good jumps
exist.

**Regions and edges.** Every song is cut into **regions** of 16 beats (about 9 500 regions for 316
songs). From cuts every 8 beats (those whose look-back beats and next beat are audible), the 60 best
jumps each are found and scored as the walk scores them (those to other songs are kept), the cut's history being its
own song's preceding beats. Each gives an **edge** from the cut's region to the landing's region,
and the best edge per pair of regions is kept: about 700 000 for 316 songs. The map is built once per
space, pool, groove share and look back / ahead (about 7.5 s of one core for 161 songs), then kept
in memory.

**Two layers.** A walk does not leave a region the moment it lands there: it plays on into the next
regions of its song and leaves only after it has landed. The graph therefore has two nodes per
region $`r`$: *landed* $`\mathrm{L}_r`$ and *may leave* $`\mathrm{M}_r`$, with arcs

```math
\mathrm{L}_r \to \mathrm{M}_{r+1}, \qquad \mathrm{M}_r \to \mathrm{M}_{r+1} \quad \text{(playing on in the song)}, \qquad \mathrm{M}_u \to \mathrm{L}_v \quad \text{(a jump, scored } s_{uv}\text{)}.
```

**Reach.** For a goal (a set of beats, hence of regions $`G`$), the quantity wanted for each region is
the **best worst junction** with which the goal can be reached after landing there: over all paths,
the smallest possible value of the path's worst jump,

```math
R(r) = \min_{\text{paths } \mathrm{L}_r \rightsquigarrow G} \;\max_{(u, v) \in \text{path}} s_{uv} ,
```

with $`R = 0`$ in the goal. This is a **bottleneck** (or widest-path) problem (Pollack 1960): a route
is as good as its worst join, as a chain is as strong as its weakest link. `reach` solves it by
thresholds: for 60 caps $`\kappa_1 < \dots < \kappa_{60}`$ (quantiles of the edges' scores, from the
0.05 % quantile up to the median; worse jumps are no way to go), one breadth-first search backwards
from the goal over the edges with $`s_{uv} \le \kappa_k`$ finds every region from which the goal is
reachable within that cap, and each region keeps the lowest such cap:

```math
R(r) \approx \min \{\, \kappa_k : G \text{ reachable from } \mathrm{L}_r \text{ using edges with } s_{uv} \le \kappa_k \,\}.
```

Regions from which even the highest cap does not reach the goal get that cap plus 1. Each search is
linear in the size of the graph, so a goal's 60 searches take little time once the map exists.

**What it tells.** $`R`$ is optimistic: a route on the map may wait in a song for as long as it likes,
which the walk's pieces may not. It therefore guides and never decides. In this library every region
is 2–4 good jumps from any song, and most return to a song with the same worst junction (the entry
into that song): the map says little about direction, which is why momentum does not use it, but it
does flag the 10–25 % of places from which getting back is much worse.

## Journeys

A **journey** routes the walk through goals in order: a song's audible beats (a journey to a song), or
a waypoint's ±16 beats in its song (`rows_near`). The route to the next goal is searched with the
walk's own pieces, so a Collage journey jumps every beat and a DJ one every 16–64 beats
(`Walk._find_route`). The search is a **beam search** guided by the map. Each route under
consideration has its worst junction so far $`W`$, the region where it last landed, and the time
$`t`$ it has taken; it is ordered by

```math
\kappa(\text{route}) = \max\bigl(W,\; R(r_{\text{landing}})\bigr) + 0.004\, t ,
```

that is, by the worst junction it would have if the map's optimism were right, plus a small cost per
second (`TIME_COST`; about 0.03 per 16 beats) so that short routes are preferred among equals. At
each jump:

- the 16 most promising routes go on (`BEAM`); each tries the 4 best songs to jump to (`BRANCH`),
  from up to 8 cuts of its piece's window (`BRIDGE_CUTS`), a song's value being
  $`\max(W, S, R(r_c))`$ for its best candidate; the goal's songs are not used as bridges;
- the jump **into the goal** is scored exactly from every cut of every route at once (all the goal's
  audible beats not yet played, distances by SciPy's `cdist`, the same scores as one cut at a time;
  `Walker.jumps_into_many`), and may wait up to 3 windows of a piece (`INTO_WINDOWS`) for its best
  moment;
- a finished route costs $`\max(W, S_{\text{into}}) + 0.004\, T`$, $`T`$ its whole duration; routes
  whose ordering value is already no better than the best finished route are dropped.

The search stops when routes 30 s longer than when it last improved find nothing better
(`STALL_SECONDS`), after 96 jumps at most, or when no route is left; variety picks among the best
routes found. The walk then plays the route's cuts and ends 32 beats into the last goal. A goal with
no route is given up (and counted). Planning a journey takes 0.3–2 s of one core.

Worst junction of the journey, from *Here Comes Your Man* unless noted, with a first beam search
that tried only a few songs between (left) and with the map (right):

| To | Collage | Patchwork | Drift | DJ |
|---|---|---|---|---|
| *Bohemian Rhapsody* | 0.98 → 0.91 | 1.20 → 1.25 | 1.42 → 1.34 | 1.41 → 1.52 |
| *Tiger Rag* | 2.08 → 1.53 | 2.38 → 2.01 | 2.31 → 1.72 | 2.45 → 1.76 |
| *Slippery People* | 0.92 → 0.91 | 1.23 → 1.23 | 1.58 → 1.45 | 1.56 → 1.64 |
| *Tiger Rag* → *Here Comes Your Man* | 1.98 → 0.99 | 2.05 → 1.15 | 2.01 → 1.26 | 2.46 → 1.66 |

*Tiger Rag* is a solo piano piece, far from the rest; going straight there with Drift costs a
junction of 2.7. With the map, Collage gets there with a worst junction of 1.53 (in 46 one-beat
pieces), DJ with 1.76. The first beam's DJ journeys waited minutes in a song (pieces of 186–328
beats); with the map their pieces stay within 16–64 beats.

Two other routings were tried and left. An exact shortest path over a graph of *songs* (the best
junction between each pair) promised much better routes than could be walked, because it did not know
where in a song the walk lands and can leave. Exact routes over the *regions* were walked as
predicted but waited minutes in some songs, whatever the walk's pieces; used as a map for a search
with the preset's pieces, the region graph keeps most of the gain.

## A natural start and end

**A natural start.** A walk from a song's *beginning* plays its first piece from the song's first beat
(beats cover each song from 0 s to the end of its audio), its quiet lead-in included; the cut is
chosen on the audible beats as usual, so the walk then goes on as one started at the first audible
beat.

**A natural end.** An **ending** (`Ending`) is a song's last 32 audible beats (`ENDING_BEATS`). From
30 s before the walk's length (`ENDING_LEAD`; at once if the walk is endless) it is the journey's
last goal, after any waypoints left (reaching a waypoint does not end the walk then). The piece
landing in it plays to the song's last beat, fade and trailing silence included. Its gain is set on
its first 8 audible beats, so the song's own fade-out is not lifted by the loudness correction. In
the development measurements (16 pairs of songs, about 60 s free first, the map built once) every
ending was reached: the way there took 33 s (Drift) or 51 s (DJ), its worst junction 1.39 or 1.57
(against free jumps of 1.09 and 1.27), planned in 1–2 s of one core, landing 18–26 beats before
the song's end.

## Song walks

A walk joins pieces well but does not sound like a song. Measured on the library, a walk is as
smooth from beat to beat as a song, but **nothing comes back** (0–2 % of a Collage, Patchwork, Wander
or Drift walk's 16-beat stretches recur in it, against 53 % in songs) and it **uses too many sounds**.
A **song walk** (`song.py`) keeps what walks do well, each part being the walk going on and blending
its songs, and adds what songs have: a **form** of parts that come back, a palette, and a steady
groove. A first version, with parts taken whole from other songs' sections, was tried and dropped: it
sounded like a medley of excerpts.

### Forms

A **form** is a row of slots: a letter is a part, and `x` means "the earlier part that joins best".
After a letter, its first time, may come a length in beats (4–128; 32 by default) and a tempo
(below), for example `A32 B32 x x C24 x x x`. Named forms are *Flexible* (`A B x x C x x x`, the
default), *Verse–chorus* (`A B A B C B`), *AABA* (`A A B A`) and *Rondo* (`A B A C A`). A form can
also come from a song's own structure ([labelled structure](inside-one-song.md#labelled-structure), McFee & Ellis 2014,
as stored with the space):
its labels in order, at most 16 slots, each part's length that of its label's first section clipped
to 12–64 beats. Bars cannot be read reliably from the beats (a downbeat estimate agreed between a
song's two halves for only 43 % of songs, against 25 % by chance), so parts are counted in beats.

### Parts and returns

A part's **first time** is the walk going on for its length, with the walk's own pieces (resumed from
the pieces so far, and cut at exactly the part's length). After that, a part **returns** by replaying
that stretch exactly, except for two things: the **cut** before it and its **landing**. These are
searched together, so the return joins as well as it can:

- the cut is among the last beats of the part just played: with $`\ell`$ its length in beats, up to
  $`n_{\text{cut}} = \max\bigl(1, \min(16,\ \ell - \min(8, \lfloor \ell/2 \rfloor) + 1)\bigr)`$
  positions, so at least 8 beats of it (or half, if shorter) are kept;
- the landing is among the returning part's first 12 beats (within its first piece), or up to 2
  beats before them in their song (`HEAD`, `LAND_BEFORE`).

Each pair (cut $`j`$ beats back, landing $`g`$) is scored exactly as a walk's jump,
$`S(j, g)`$ (`jumps_into_many`, the history being what was played up to the cut). Cutting beats
from the parts shortens them, so each beat cut costs 1 % more (`TRIM_COST`): with $`r_0`$ the
part's first beat, the pair chosen minimises

```math
\mathrm{cost}(j, g) = S(j, g)\,\Bigl(1 + 0.01\,\bigl(j + \max(g - r_0, 0)\bigr)\Bigr).
```

Measured on the library, this 1 % made the worst tenth of returning parts keep 66 % of their length
instead of 59 %, with returns as good (1.31 times the walk's own jumps, median, against 1.28); 2 %
kept 78 % but worsened the worst return in a song (1.83 against 1.75).

### Flexible slots

In an `x` slot, every part already played is a candidate and the best return is taken, but no part
comes three times running. Fixed forms have no such freedom, and their returns join worse (in the
development measurements, median return joins of 1.53 for a fixed *A B A B C B C B* against 1.15 for
the flexible form). When even the best return is **poor**, worse than 1.4 times the walk's own jumps
(their median; `POOR`, judged once the walk has made 4 jumps), and a part of the form is still to
come, that part comes instead, and its own later slot becomes an `x`. With these rules the worst
return in a song fell from about 2.3 to 1.60 (median over songs).

### Tempo per part

After a part's length, `@` and a tempo set its tempo: in BPM (30–300, `C24@96`), relative to the
song's (−50 % to +100 %, `B32@-10%`), or gradual (`O16@>80`, reaching 80 BPM by the part's end, a
ritardando). The song's beat $`\theta_0`$ is the walk's (set, or the starting song's median beat),
and a part's target beat is

```math
\theta^* = \frac{60}{\text{BPM}} \quad \text{or} \quad \theta^* = \frac{\theta_0}{1 + p/100} \ \ (\text{relative, } p \text{ in } \%).
```

A form with tempos makes the whole walk stretch. A part's pieces are stretched to its beat piece by
piece, each ratio folded by 2 as walks fold them (so some parts may sound at half or double the tempo
asked, in beats counted). A gradual tempo moves **linearly in tempo** (not in beat length) from the
tempo before the part, $`\theta_{\text{before}}`$, to the target, evaluated at each piece's middle: for
a piece whose middle lies a fraction $`f`$ of the way through the part's beats,

```math
\theta(f) = \Bigl( \frac{1 - f}{\theta_{\text{before}}} + \frac{f}{\theta^*} \Bigr)^{-1} .
```

A part coming back replays its stretch, its tempo with it. Phase-vocoder stretching has its limits
(phasiness, smeared drums; Driedger & Müller 2016): changes of about ±30 % sound natural.

### Sharing sounds

The palette counts the states of the whole song walk. Parts, though, should share sounds about as a
song's parts do, neither each a world of its own nor all the same. In parts after the first, a tenth
of the palette's cost (`SHARE`; $`\omega = 0.1`$ in the formula of the [palette](#palette)) already
applies before the palette's size is reached, drawing later parts to the sounds earlier parts use.
Measured on 30 songs with palette 100 % (songs: 7.7 sounds a part, 14 a song, 24 % of a part's time
in states no other part uses):

| Share | Sounds a part, Drift / Patchwork | Unshared | Sounds a song | Return / own jumps |
|---|---|---|---|---|
| 0 | 6.0 / 8.4 | 31 / 33 % | 10.8 / 15.8 | 1.15 / 1.20 |
| **0.1** | 5.6 / 7.7 | 26 / 29 % | 9.2 / 13.9 | 1.16 / 1.17 |
| 0.25 | 5.1 / 6.3 | 19 / 22 % | 8.5 / 10.6 | 1.11 / 1.15 |

A part's "sounds" are $`2^{H}`$, $`H`$ the entropy (in bits) of its beats' states (Shannon 1948): the
number of equally used states that would be as varied (`SongWalk.part_sounds`).

### Intro, outro and fade-out

From a song's beginning, its opening up to its first section boundary
([labelled structure](inside-one-song.md#labelled-structure), at most 32 beats, and at least 4) is an **intro**, played
once before the form (it does not come back with part A). The end is an **outro**, the journey to an
[ending](#a-natural-start-and-end) played to its song's end (planned for up to 240 s, and kept only if
the ending is reached), or else a **fade-out** of the last 8 beats. Each piece carries the fade's
progress $`u`$ at its start and end (0 before the fade, 1 at the end of the last beat, linear in
time in between), and its sound is scaled by

```math
(1 - u)^2 ,
```

which falls smoothly to silence; playing, WAV export and recipes agree on it.

### Re-rolling a part

Re-rolling a part keeps everything before its first time as it is, walks the part anew (another seed,
its old beats avoided), keeps the other parts' stretches, and plans every later return (cuts and
landings) and the outro again. A song walk's recipe is a walk recipe with a `song` entry: the form,
the parts as played, each part's stretch, and the song it ends with.

On the library ("all" space, groove 25 %, palette 100 %), a song walk is planned in about 0.2 s of one
core without an ending, and up to about 4 s with the outro's journey to one, and the flexible form gives forms like
*A B C C B C C B*, with returns about 1.15 times the walk's own jumps.

## Walks read as songs

`analysis/recurrence.py`, `analysis/song_stats.py: song_likeness`; shown in the Walks panel's status
line.

Is a walk dynamically like a song? A walk's beats in the order played are a trajectory in the space
like a song's, so the [recurrence plot](inside-one-song.md#recurrence-plots) measures it the same way:
its audible beats, a threshold of its own at a 5 % recurrence rate, the Theiler window of 4 beats,
lines from 4 beats. Its *Repeats* (REP), *Stays* (LAM) and *Repeat length* ($`L`$) are then placed
among the same [statistics](song-statistics.md#recurrence) of the space's songs. With
$`x_1, \dots, x_N`$ the songs' values and $`v`$ the walk's, the **mid-rank percentile**

```math
P = \frac{100}{N} \Bigl( \bigl|\{i : x_i < v\}\bigr| + \tfrac{1}{2} \bigl|\{i : x_i = v\}\bigr| \Bigr)
```

is said as "more than in $`P`$ % of the songs" at or above the middle and "less than in
$`100 - P`$ %" below it ("longer" and "shorter" for the length); a walk without any diagonal line has
"no repeats yet" in place of a length. The whole reading, for walks and song walks alike, follows
the status line: "Read as a song: repeats 0.12, more than in 92 % of the songs; stays 0.14, less
than in 60 %; repeats last 33.0 beats, longer than in 100 %." It is computed in a worker thread of
the panel's own once the walk has 64 audible beats (up to 5 000), again whenever the walk has grown
by a chunk (the last reading of the same walk shown meanwhile). The percentiles appear only when the
walk's space has its song statistics computed already (by the Statistics panel or the Map); the
Walks panel does not compute them for this.

**What the spikes found.** The two spikes of M28 measured walks against songs
([New ideas §12.3.2](../new-ideas/dynamical-systems.md#1232-walks-against-songs) and
[§12.3.6](../new-ideas/dynamical-systems.md#1236-checks-on-a-second-library)), with the percentile
among the songs in brackets. On the reference library (twelve starts, *all*; medians; songs measured
also on random 200-beat stretches of themselves, which gave the same values, so the differences are
not a matter of length):

| | Beats | DET | LAM | $`L`$ |
|---|---|---|---|---|
| Songs (median) | 464 | 0.13 | 0.19 | 5.4 |
| Drift walk | 386 | 0.23 (81st) | 0.41 (90th) | 5.3 |
| DJ walk | 403 | 0.22 (79th) | 0.39 (89th) | 5.7 |
| Song walk, Verse–chorus | 179 | 0.41 (98th) | 0.41 (90th) | 7.4 (93rd) |
| the same, DJ | 182 | 0.27 (89th) | 0.26 | 9.3 (98th) |
| Song walk, Flexible | 232 | 0.34 (96th) | 0.39 (89th) | 8.8 (98th) |
| the same, DJ | 233 | 0.29 (91st) | 0.27 | 8.6 (98th) |

and on a scratch library of 30 songs (six starts each), with REP:

| | Beats | DET | LAM | REP | $`L`$ |
|---|---|---|---|---|---|
| Songs (median) | | 0.13 | 0.12 | 0.03 | 5.5 |
| Drift walk | 363 | 0.15 (60th) | 0.32 (83rd) | 0.01 (23rd) | 4.9 (17th) |
| DJ walk | 385 | 0.17 (70th) | 0.32 (83rd) | 0.01 (23rd) | 5.3 (43rd) |
| Song walk, Verse–chorus | 180 | 0.31 (93rd) | 0.40 (97th) | 0.08 (87th) | 9.7 (97th) |
| Song walk, Flexible | 230 | 0.31 (93rd) | 0.40 (97th) | 0.07 (80th) | 13.2 (100th) |

**Free walks linger without looping**: more laminar than most songs (they jump to sounds like the
one they leave, so they stay in a region) but with almost no loops. **Song walks' returns are
copies**: a part's return replays its first time exactly, so its diagonals are long, clean and one
beat wide, which no real song's are (real repeats are approximate), and their repeats last longer
than in nearly every song. This is a measurable form of what [New ideas §11](../new-ideas/key-plans.md)
heard: copied returns are recognisable as copies. On the reference library at version 8 (*The One*
as the start, statistics computed), a Drift walk at 0:31 has no repeats yet and stays 0.20 (the 53rd
percentile); a Verse–chorus song walk of 1:30 repeats 0.12 (the 92nd) and its repeats last 33 beats,
longer than in every song. Using these readings as targets for song walks' returns is left for
later, with §11.

---

← [The shadow voice](shadow-voice.md) · [Contents](index.md) · [Storage, caching and cost](storage-and-cost.md) →
