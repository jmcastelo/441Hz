[New ideas](index.md) › 16. Tuning walks: the options as an optimisation

# 16. Tuning walks: the options as an optimisation

> **Status: spiked** (2026-12-18/19, after [M33](../gui-plan/m33.md)): the quality knobs against a
> fixed referee, separate costs against the joined distance, and a prototype walk (separate costs,
> a piece length in seconds, a temperature) planned greedily and by a beam, and blind listening
> pairs (16.7); parallel passages between songs as longer transitions, and their length by the percussive share, listened to (16.9). Its proposals are gathered, with what would change in the code, in [§17](walk-redesign.md).
> Built in [M34](../gui-plan/m34.md): separate costs (as weighted blocks of measures), one length in
> seconds with an optional regularity, a relative temperature, the beam for every walk two pieces
> ahead (it joins better in every preset, and the sound states fall by 2–5, not by half), and a cost
> for quiet landings. The threshold and the groove share are gone from walks.

## 16.1 The Idea

A walk has many options: the groove's share in judging jumps, look back and look ahead, the
lengths of the pieces, the threshold, variety, momentum, anchor, palette, key and more
([How it works: Walks](../how-it-works/walks.md)). Each was given a default and a place in the
presets by ear and by a spike of its own, one at a time. But the options act together, and what a
listener hears depends on all of them at once. That makes the choice of options look like a
**multivariate optimisation**: a point in a space of about ten parameters, with a cost function
given by how good the walk's junctions are.

The idea makes sense, but it covers two different problems, and the cost function is where it
can go wrong:

- **Choosing the options** (16.3): search the parameter space for the settings that make the best
  walks. This is an optimisation *over* walks, done offline on the library, whose result is better
  presets or a simpler control.
- **Planning each walk better** (16.4): for given options, choose the jumps by looking further
  ahead than one jump. This is an optimisation *within* a walk, done while it plans.

A third route makes both smaller: reshaping the costs, the groove and the walk's structure so that
the problem simplifies (16.6). The spike (16.7) found that it does: of the options that only affect
how well a walk joins, one has no effect, one is a matter of taste and two are a single axis. Planning
a few pieces ahead makes the seams smoother, but by ear that helps only walks of short pieces: once
seams are song-like, the ear prefers a walk that drifts through more kinds of music.

## 16.2 What a Walk Optimises Now

A walk already minimises a cost, one jump at a time. At a cut after beat $`q`$ each candidate
$`c`$ has its jump score $`S_q(c)`$, the weighted distance of what would have come next and of what
was just played against the candidate's surroundings
([Judging a jump](../how-it-works/walks.md#judging-a-jump)). The steering options add costs, in
units of the cut's typical candidate score $`\tilde S_q`$
([Steering](../how-it-works/walks.md#steering)):

```math
S'_q(c) = S_q(c) + \tilde S_q \,\Bigl[ \mu\, C_{\text{mom}}(c) + \alpha \bigl( C_{\text{anc}}(c) + C_{\text{teth}}(c) \bigr) + \pi\, C_{\text{pal}}(c) + \kappa\, C_{\text{key}}(c) \Bigr].
```

This is already a multi-objective cost, *scalarised* by a weighted sum: the strengths $`\mu`$,
$`\alpha`$, $`\pi`$ and $`\kappa`$ are its weights, and moving a slider picks another trade-off
between a smooth junction and the walk's direction, place, sounds and key. The groove share $`g`$
(0.25 by default, `matching.GROOVE_SHARE`) is a weight of another kind: it sets how much the
percussive block counts inside the distance $`S_q`$ itself.

The other options are not weights but **structure**: how long pieces are (fixed, or adaptive between
`min_piece` and `max_piece`), how many beats either side of a cut are compared (look back $`b`$,
look ahead $`a`$), when a piece carries on past a poor window (the threshold), how many of the best
candidates are drawn from (variety) and which songs are barred (`no_repeat`, other songs only).

The search over that cost is **greedy**: each jump is the best (or one of the `variety` best) at
its cut, with no thought for the jumps that follow. Only journeys look further: they keep the
`BEAM` = 16 most promising routes, each tried towards its `BRANCH` = 4 best songs, and pay a route's
worst junction plus `TIME_COST` per second ([Journeys](../how-it-works/walks.md#journeys)).

## 16.3 Choosing the Options

### The cost function is the trap

If the options were chosen to minimise the junction scores alone, the answer would be degenerate.
Long pieces, a high threshold, variety 1 and every steering strength at 0 each make junctions easier
to find, because the walk jumps less often, waits longer for a good moment and answers to nothing
else. An optimiser would learn to "jump rarely and stay put", which is not what sounding better means.

A second trap is the ruler. The groove share and look back and look ahead change the very distance
$`S_q`$ that scores a junction. Comparing walks planned with $`g = 0.1`$ and $`g = 0.5`$ by their
own scores compares two rulers, not two walks. The walks must be judged by a **referee** that stays
the same whatever options planned them.

### A fixed referee

The referee takes the walk as played, a sequence of beats $`\mathbf{x}_1, \dots, \mathbf{x}_N`$ in
one fixed set of coordinates (the space's full coordinates with the percussive block at the default
share), and measures what happens at each cut against what happens inside songs. M26's spike used
such a referee already: walks planned in different spaces were compared by the step from the beat
cut after to the beat landed on, in common units (Tonnetz, chroma, timbre, loudness), whatever
space had planned them ([M26](../gui-plan/m26.md)). At a cut between beats $`t`$ and $`t+1`$ of
the walk:

- **Seam**: the change across the cut, $`\delta_t = \lVert \mathbf{x}_{t+1} - \mathbf{x}_t \rVert`$,
  and over a few beats, the distance between the means of the $`w`$ beats either side,

  $`\displaystyle \Delta_t = \Bigl\lVert \frac{1}{w} \sum_{k=1}^{w} \mathbf{x}_{t+k} - \frac{1}{w} \sum_{k=0}^{w-1} \mathbf{x}_{t-k} \Bigr\rVert ,`$

  each as a percentile among the same quantities at every beat of the space's songs. A seam at the
  50th percentile is as ordinary a change as a song makes from one beat to the next; one at the
  99th is a jolt. Unlike $`S_q`$, these are not zero for a song playing on, so songs give them a
  natural scale.
- **Groove and tempo**: the same seam in the percussive block alone, and the tempo ratio at the
  cut, $`\lvert \log_2 \mathrm{fold}(r) \rvert`$ (0 for the same tempo or a doubled one).
- **Key**: the steps round the circle of fifths between the keys either side of the cut, weighed
  by their clarity (`analysis.keys`).
- **Variety**: songs visited a minute, and the walk's vocabulary of sound states, $`2^{H}`$ with
  $`H`$ the entropy of the states it plays (songs use about 12, free walks 17–33, measured in M21).
- **Shape**: how much the walk reads as a song, REP, LAM and $`L`$ as percentiles among the
  space's songs ([Walks read as songs](../how-it-works/walks.md#walks-read-as-songs)).

How often the walk jumps (the median piece in seconds) is better taken as a **constraint** than an
objective: a Collage and a DJ walk are different things, not one better than the other. The search
would be run within bands of piece length (about 1, 2–4, 4–8 and 16 or more seconds).

Walks are random (their start and seed), so each measure is an expectation, estimated as the
median over a set of walks from the same starts for every setting, with its spread.

### Many objectives: the Pareto front

The measures pull against each other: smoother seams against more variety, the key held against
more places to go. So there is no single best setting. With the measures $`f_1, \dots, f_m`$
written so that lower is better, a setting $`\theta`$ **dominates** $`\theta'`$ when

```math
f_i(\theta) \le f_i(\theta') \ \text{for every } i, \quad f_j(\theta) < f_j(\theta') \ \text{for some } j ,
```

and the settings no other setting dominates form the **Pareto front**
([Miettinen 1999](references.md#walks-as-an-optimisation-16)). The front is the useful result: the
presets can be chosen on it, and if it is roughly a curve, a single control could move along it
(from *seamless* to *adventurous*), setting several options together.

### The search

About ten parameters are worth searching: $`g`$, $`b`$, $`a`$, the piece lengths, the threshold,
variety, $`\mu`$, $`\pi`$, $`\kappa`$ and `no_repeat`. The anchor is left out, since it says *where*
the walk should go, not how well. With so few dimensions and an objective that costs about a
second, a quasi-random design is enough: a few hundred points of a Sobol sequence
([Sobol' 1967](references.md#walks-as-an-optimisation-16), `scipy.stats.qmc`, already a
dependency), which covers the space more evenly than random points, and random search is known to
do well when few of the parameters matter much
([Bergstra and Bengio 2012](references.md#walks-as-an-optimisation-16)). Bayesian optimisation
([Snoek et al. 2012](references.md#walks-as-an-optimisation-16)) would take fewer evaluations,
but needs a new dependency and suits one objective better than a front.

**Cost, measured** (development library, "all", 302 212 beats in 535 songs; ten 3-minute walks per
preset from random starts, one core, no audio; `scratchpad/m34/timing.py`):

| Preset | Pieces in 3 min | Planning time (median) | Per jump |
|---|---|---|---|
| Patchwork | 95 | 0.40 s | 4 ms |
| Wander | 84 | 1.17 s | 15 ms |
| Drift | 43 | 1.03 s | 25 ms |
| DJ | 13 | 1.02 s | 78 ms |

A 3-minute walk plans in about a second, whatever the preset. A search of 300 settings with 20
walks each is then 6 000 walks, about 1.7 hours on one core and a quarter of an hour in eight
processes, with the space loaded once. That is affordable offline, and nothing of it needs to run
in the program.

## 16.4 Searching the Walk, Not the Jump

A greedy walk can paint itself into a corner: a fine jump into a song from which every way out is
poor. Concatenative speech and music synthesis meet the same problem, and solve it by minimising
the sum of a *target cost* and a *join cost* over the whole sequence of units with the Viterbi
algorithm ([Hunt and Black 1996](references.md#walks-as-an-optimisation-16);
[Schwarz 2007](references.md#walks-as-an-optimisation-16)). A free walk has no target and no end,
so a whole-sequence search is impossible. A receding horizon is not: at each cut, search the next
$`K`$ jumps with a beam, take only the first, and search again from there (the idea of model
predictive control). With $`S'_1, \dots, S'_K`$ the steered scores of a route's jumps, a route
costs

```math
C_{\text{route}} = \max_{k} S'_k \quad \text{or} \quad \frac{1}{K} \sum_{k=1}^{K} S'_k ,
```

the worst junction (as journeys already use) or their mean. Journeys' beam search and their map of
joins (`walk_map.WalkMap`) are the parts to reuse.

The cost grows with the beam: with 4 routes, each tried at 4 candidates, over $`K = 3`$ jumps, about
16 times the scoring of a greedy walk, that is some 15–20 s for 3 minutes of walk on the timings
above. That is still about ten times faster than playing, and endless walks plan ahead of
playback anyway. Whether it is *heard* is the open question: a corner the greedy walk paints
itself into shows as an occasional bad junction, which the referee's 90th percentile of seams
should catch.

## 16.5 The Ear as the Judge

Every measure above is a proxy. Before a front or a beam is built into the program, a blind
listening test should say whether the referee agrees with the ear: pairs of walks from the same start,
one from each setting (a point of the front against the current preset; greedy against beam),
played in random order, the listener choosing the better or "no difference". Ten to twenty pairs
are enough to tell a clear preference from none; with more, a Bradley–Terry model ranks several
settings from paired choices ([Bradley and Terry 1952](references.md#walks-as-an-optimisation-16)).
§11's spike was parked on exactly this point: its numbers were good, but the ear did not settle it
([§11.6](key-plans.md#116-why-it-is-parked)).

## 16.6 Simplifying the Problem

Much of what makes 16.3 hard comes from how walks are built, not from the music. Four changes
would make the problem smaller before any search is run.

**1. A sum of separate costs.** The groove is a block of the coordinates, scaled to its share,
and a jump is scored on the length of the difference over sound and groove together. The share
therefore changes the ruler itself, and changing it means building the Walker's search again.
Scored apart and added,

```math
S'_q(c) = S^{\text{sound}}_q(c) + w\, S^{\text{groove}}_q(c) + \tilde S_q \,\bigl[ \mu\, C_{\text{mom}} + \alpha\, (C_{\text{anc}} + C_{\text{teth}}) + \pi\, C_{\text{pal}} + \kappa\, C_{\text{key}} \bigr],
```

every option becomes the weight of a cost measured on a fixed scale. Each cost averaged over a
walk is then its own referee, and choosing the weights picks a point among them. Two caveats:
candidates must be fetched on something fixed (the sound alone, say), and a weighted sum reaches
only the convex part of a front.

**2. Intent against quality.** Some options say what the walk should be: how often it jumps, its
anchor, palette, key and momentum, how random it is, the guard rails. These are the listener's to
choose, and nothing is to be optimised in them. Others only say how well a walk joins: the groove
share (if it is not a matter of taste), look back, look ahead and the candidates fetched per cut.
Only these need tuning, once and offline: three or four knobs, not ten.

**3. Fewer structure knobs.** The pieces' `every`, `min_piece`, `max_piece`, `threshold` and
`CARRY_LIMIT` could become one target piece length in seconds, met by a share of the best
junctions that adjusts itself to the rate (as the threshold already calibrates itself on the
walk). Variety could become a temperature $`T`$ over the steered scores,
$`P(c) \propto \exp\bigl(-S'_q(c) / (T \tilde S_q)\bigr)`$, greedy at $`T = 0`$
(`matching.pick` already weighs the `variety` best this way, at a fixed temperature).

**4. A standard planning problem.** With additive costs and a cost for pieces far from the target
length, a whole walk is a shortest path, and the receding-horizon beam of 16.4 is the textbook way
to plan it. Journeys, holding the key and endings could share it.

**Cost.** Walks would change: the presets need setting again by ear, and saved recipes would plan
differently. `walk.py` has about 1 050 lines, and journeys, the map of joins and song walks all go
through the score, so this is a milestone of its own. Holding the key also ends pieces early and
would have to become a cost or a constraint.

## 16.7 Spike

The spike (2026-12-18/19; development library, "all", 302 212 beats in 535 songs; `scratchpad/m34/`,
`spike1.py`, `spike2.py`, `spike3.py` and `listen.py`, read-only, 20 processes) asked first the two questions that decide
how much of 16.3 is needed: how much do the quality knobs move a fixed referee, and does a sum of
separate costs choose the same jumps as the joined distance?

### Part 1: the quality knobs against a fixed referee

200 walks of 90 s from the same random starts for every setting, Drift and Patchwork changed one
knob at a time around their presets, and as the worst case walks with pieces of the same lengths
jumping to random beats. The referee is that of 16.3 in the "all" space with the percussive block at
0.25: the step across each cut as a percentile of songs' own steps between consecutive beats (50 =
an ordinary change in a song), over the joined coordinates (*seam*), the sound and the percussive
block alone, and between the means of the 4 beats either side (*window*); the key's steps round the
circle of fifths times the lower clarity; the tempo ratio folded. *Seam* is the median over walks of
each walk's median cut (95 % bootstrap interval); the others are medians over all cuts, the key a
mean. Variety and piece lengths, as medians over walks, barely move with these knobs (Drift 12.4–13.1
songs a minute, 16.5–19.3 sound states, pieces 4.3–4.5 s), so they are left out of the table:

| Setting | Seam | 90th pct | Sound | Groove | Window | Key |
|---|---|---|---|---|---|---|
| Drift, random jumps | 98.0 | 99.8 | 97.9 | 87.0 | 98.5 | 0.97 |
| **Drift preset** (groove 0.25, back 4, ahead 2, 60 candidates) | **33.7** (32.6–35.5) | 66.9 | 39.4 | 35.6 | 47.4 | 0.72 |
| groove 0 | 39.7 | 72.7 | 36.7 | 54.3 | 51.8 | 0.70 |
| groove 0.125 | 34.7 | 67.2 | 36.3 | 40.9 | 46.8 | 0.69 |
| groove 0.5 | 31.9 | 65.8 | 40.4 | 28.4 | 47.5 | 0.78 |
| groove 1.0 | 34.3 | 68.0 | 45.2 | 23.5 | 50.6 | 0.80 |
| look back 0 | 46.0 | 85.1 | 51.2 | 40.7 | 64.8 | 0.71 |
| look back 1 | 28.4 | 61.4 | 33.3 | 33.4 | 56.1 | 0.71 |
| look back 2 | 29.9 | 63.7 | 35.2 | 34.4 | 51.4 | 0.68 |
| look back 8 | 36.5 | 69.8 | 41.8 | 38.0 | 47.3 | 0.80 |
| look ahead 1 | 32.1 | 62.9 | 37.5 | 33.8 | 50.1 | 0.75 |
| look ahead 4 | 35.3 | 68.0 | 41.1 | 36.0 | 43.2 | 0.71 |
| 20, 120 or 240 candidates | 33.5–33.7 | 66.3–67.4 | 38.8–39.2 | 35.3–35.7 | 47.3–47.5 | 0.72–0.74 |
| Patchwork, random jumps | 97.8 | 99.8 | 97.9 | 86.9 | 98.6 | 0.99 |
| **Patchwork preset** (groove 0.25, back 0, ahead 2) | **51.9** (50.9–53.2) | 87.3 | 55.1 | 44.0 | 63.0 | 0.74 |
| groove 0 | 59.9 | 90.2 | 56.2 | 63.0 | 68.6 | 0.72 |
| groove 1.0 | 50.9 | 86.6 | 58.2 | 36.9 | 63.9 | 0.85 |
| look back 2 | 40.3 | 77.1 | 44.6 | 39.2 | 52.4 | 0.77 |
| look back 4 | 40.9 | 74.5 | 46.0 | 38.7 | 48.2 | 0.78 |
| look ahead 1 | 52.9 | 89.0 | 56.8 | 47.4 | 72.6 | 0.78 |
| look ahead 4 | 45.0 | 80.6 | 50.2 | 38.1 | 50.4 | 0.80 |
| 20, 120 or 240 candidates | 51.9 | 87.2–87.3 | 55.2–55.3 | 44.0–44.4 | 63.1–63.2 | 0.72–0.74 |

What it says:

- **The referee works.** Random jumps sit at the 98th percentile, Drift at the 34th (its junctions
  smoother than a song's typical beat-to-beat change), Patchwork at the 52nd (as ordinary as a song's
  change, with a jump every 1.9 s). The settings differ well beyond the intervals.
- **Candidates per cut do not matter.** From 20 to 240 nothing moves: 60 is more than enough, and 20
  would plan faster.
- **The groove share is a trade-off, not a quality knob.** Raising it smooths the groove at the cut
  (Drift's percussive seam 54 → 24 from share 0 to 1) and roughens the sound (37 → 45), and the key
  slightly (0.70 → 0.80). The joined seam is least near 0.25–0.5, but that column is measured at 0.25
  and favours it. Which matters more, sound or groove, is the listener's choice: an *intent* weight.
- **Look back and look ahead trade the beat against the passage.** Shorter context makes the step
  across the cut smoother (Drift's look back 1: 28.4) but the 4 beats either side less alike (window
  56 against 47); longer context the reverse. With no look back at all both are worse (Drift 46.0,
  window 64.8). It is one axis, not two independent knobs.
- **Patchwork's look back 0 costs it.** Look back 2 brings its seam from 51.9 to 40.3 and its window
  from 63 to 52, for a small loss of variety (23 → 20 sound states, 29 → 28 songs a minute). Whether
  that is heard is for the ear.

### Part 2: a sum of separate costs against the joined distance

2 000 random cuts inside songs (next beats audible, jumps to other songs), Drift's look back 4 and
look ahead 2, about 240 candidates each fetched at the current groove share. Each candidate was scored
twice: the walk's own score on the joined coordinates (reproduced to $`3 \times 10^{-7}`$), and the
same formula with each beat's distance the sound's plus $`w`$ times the percussive block's,
$`\lVert \Delta \mathbf{s} \rVert + w \lVert \Delta \mathbf{p} \rVert`$, the block as scaled now
($`w = 1`$ is the nearest to the present weighting):

- The two rank a cut's candidates alike: Spearman's $`\rho`$ median 0.967 (10th percentile 0.935).
  They choose the same best jump at 78 % of cuts and share 81 % of the best three, and the best
  jumps join equally well by the referee (seam 56.5 against 56.0).
- Fetching the 60 candidates on the sound alone (fixed coordinates, one search for every weight):

  | $`w`$ | Best jump among them | Fetched on joined coordinates | Score lost, median | Score lost, 90th pct |
  |---|---|---|---|---|
  | 0.5 | 93 % | 98 % | 0 % | 0 % |
  | 1 | 82 % | 97 % | 0 % | 1.4 % |
  | 2 | 60 % | 90 % | 0 % | 4.6 % |
  | 4 | 37 % | 74 % | 1.6 % | 8.4 % |

  Up to the present weight the sound alone fetches nearly as well; at higher groove weights a second
  search on the percussive block (or on the joined coordinates) would be merged in.

### Part 3: a prototype walk and the beam

A prototype walk (`spike3.py`, outside the program; `walk.py` unchanged) with the three changes of
16.6, then planned greedily or by a beam:

1. **Separate costs**: each beat's distance the sound's plus $`w`$ times the percussive block's
   ($`w = 1`$, about the present weighting), candidates fetched on the sound alone (60 per cut).
2. **One piece-length knob**: a target $`L`$ in seconds. Every cut whose piece lasts between
   $`L/2`$ and $`2L`$ is tried, and a candidate pays, beyond its jump score, the **length cost**
   $`\beta\, \tilde S \log^2(\ell / L)`$ for a piece of $`\ell`$ seconds, $`\tilde S`$ the median
   score of the piece's candidates. This replaces `every`, `min_piece`, `max_piece`, the threshold
   and the carry.
3. **A temperature** $`T`$: the (cut, jump) pair is drawn with probability
   $`\propto \exp\bigl(-(S' - S'_{\min}) / (T \tilde S)\bigr)`$ among the best 200; $`T = 0`$ takes the best.

The **beam** looks $`K`$ pieces ahead: from the piece to plan, its 4 best (cut, jump) pairs; from
each, the 4 best of the next piece; the 4 routes of least mean cost kept at each level; after $`K`$
pieces the first step of the best route is taken, and the search starts again from where it lands
(a receding horizon). A route's cost is the mean of its pieces' costs, length cost included. The
prototype has no steering, no key and free tempo; its guard rails are those of the walk (no beat
twice, no song again within 6 pieces, the piece ending before silence or a beat played).

The same 200 starts and referee as part 1. *Drift-like*: $`L`$ = 4.3 s (Drift's median piece), look
back 4, look ahead 2. *Patchwork-like*: $`L`$ = 1.9 s, look back 2, look ahead 2. $`\beta = 1`$ and
$`T = 0`$ unless said. Planning times are for a 90 s walk on one core with nothing else running
(a few starts); the 20 processes ran about five times slower each:

| Setting | Seam | 90th pct | Sound | Groove | Window | Songs/min | Sound states | Piece s (IQR) | Plan s |
|---|---|---|---|---|---|---|---|---|---|
| `walk.py` Drift | 33.7 (32.6–35.6) | 66.9 | 39.4 | 35.6 | 47.4 | 12.8 | 17.1 | 4.0 (2.3–6.0) | 0.5 |
| prototype, greedy | 37.6 (35.9–38.9) | 73.3 | 42.1 | 37.9 | 50.7 | 13.5 | 18.9 | 4.3 (3.9–4.7) | 0.6 |
| $`T`$ = 0.03 | 41.4 | 74.3 | 46.0 | 40.1 | 51.2 | 13.1 | 17.2 | 4.3 (3.9–4.8) | 0.6 |
| $`T`$ = 0.1 | 47.8 | 78.2 | 49.4 | 49.2 | 55.4 | 13.1 | 19.4 | 4.4 (3.8–4.9) | 0.6 |
| $`\beta`$ = 0.3 | 34.8 | 69.3 | 40.3 | 35.7 | 48.5 | 12.8 | 18.0 | 4.4 (3.6–5.2) | 0.6 |
| beam, $`K`$ = 2 | 31.8 (31.2–32.2) | 63.5 | 38.3 | 31.9 | 46.0 | 13.1 | 17.6 | 4.3 (4.0–4.7) | 2.7 |
| beam, $`K`$ = 3 | 29.2 (28.9–30.0) | 61.5 | 36.4 | 30.2 | 43.8 | 12.9 | 17.0 | 4.3 (3.9–4.7) | 6 |
| beam, $`K`$ = 3, $`T`$ = 0.03 | 30.0 | 62.4 | 36.8 | 30.6 | 44.2 | 12.8 | 17.3 | 4.3 (4.0–4.7) | 6 |
| beam, $`K`$ = 4 | 29.1 | 62.0 | 35.9 | 30.5 | 43.8 | 12.8 | 16.7 | 4.3 (4.0–4.7) | 9 |
| **beam, $`K`$ = 3, $`\beta`$ = 0.3** | **28.4** (27.1–29.1) | 60.9 | 35.6 | 27.3 | 44.9 | 12.3 | 15.7 | 4.4 (3.8–5.2) | 6 |
| `walk.py` Patchwork, look back 2 | 40.3 (39.3–41.2) | 77.1 | 44.6 | 39.2 | 52.4 | 27.8 | 20.4 | 1.9 (1.6–2.1) | 0.2 |
| prototype, greedy | 34.3 (33.4–35.3) | 72.2 | 40.3 | 33.7 | 49.3 | 26.7 | 19.7 | 1.9 (1.7–2.1) | 0.6 |
| $`T`$ = 0.03 | 38.7 | 74.0 | 43.4 | 38.4 | 52.0 | 26.9 | 19.1 | 1.9 (1.7–2.1) | 0.6 |
| $`\beta`$ = 0.3 | 34.0 | 68.6 | 39.7 | 35.1 | 49.4 | 25.6 | 18.9 | 2.0 (1.6–2.3) | 0.6 |
| beam, $`K`$ = 3 | 24.9 (24.0–26.2) | 56.2 | 32.7 | 24.6 | 38.0 | 23.2 | 13.9 | 1.9 (1.8–2.0) | 8.5 |
| beam, $`K`$ = 3, $`T`$ = 0.03 | 25.1 | 55.0 | 32.3 | 25.0 | 37.4 | 22.2 | 11.6 | 1.9 (1.8–2.0) | 7 |
| beam, $`K`$ = 3, $`\beta`$ = 0.3 | 23.8 (22.7–24.6) | 50.4 | 31.1 | 23.0 | 37.3 | 19.8 | 8.8 | 1.9 (1.6–2.3) | 8.5 |

What it says:

- **The beam is the gain.** Looking 3 pieces ahead brings the seams from the 38th percentile to the
  29th (Drift-like) and from the 34th to the 25th (Patchwork-like), and the worst tenth of the cuts
  down by 12–16 points: the corners a greedy walk paints itself into are real. A fourth piece adds
  nothing. It costs about ten times the planning, some 6–9 s for 90 s of walk on one core: still
  10–15 times faster than playing, and walks are planned ahead of playback.
- **The beam narrows a walk of short pieces.** With Drift-like pieces the songs a minute and the sound
  states hardly change (17.0 against 18.9). With pieces of 1.9 s the walk keeps to fewer sounds (19.7
  → 13.9 states, 8.8 with $`\beta = 0.3`$) and fewer songs a minute (26.7 → 23.2): it finds a region
  where short pieces join well and stays. Songs use about 12 states, so 14 is song-like; 9 is fewer
  than a song. A cost for narrowing (the palette option the other way round) would hold it, if the
  ear asks for it.
- **The length knob works, but gently.** The pieces' median lands on the target (4.30 s for 4.3, 1.90
  for 1.9), so one number in seconds replaces five options. At $`\beta = 1`$ the lengths are held
  tightly (interquartile 3.9–4.7 s against `walk.py`'s 2.3–6.0) and the seams pay for it (37.6
  against 33.7); at $`\beta = 0.3`$ the greedy prototype nearly matches `walk.py` (34.8), and with the
  beam it is the best Drift-like setting (28.4). With **no length cost** ($`\beta = 0`$: only the
  limits $`L/2`$ to $`2L`$, a check on the first 80 starts, `quick_beta0.py`), the pieces vary as
  much as `walk.py`'s and the seams are as good or better:

  | Setting (80 walks) | Seam | 90th pct | Songs/min | Piece s: median (interquartile; 10th–90th pct) |
  |---|---|---|---|---|
  | `walk.py` Drift | 35.2 (32.2–36.4) | 68.0 | 12.6 | 4.1 (2.4–6.0; 1.8–7.2) |
  | $`L`$ = 4.3 s, $`\beta`$ = 1 | 37.6 | 73.9 | 13.2 | 4.3 (3.9–4.7; 3.6–5.1) |
  | $`\beta`$ = 0.3 | 36.3 | 71.2 | 12.8 | 4.4 (3.7–5.2; 3.2–6.2) |
  | $`\beta`$ = 0 | 34.5 (32.8–36.5) | 66.2 | 10.9 | 5.0 (3.2–7.1; 2.4–8.1) |
  | `walk.py` Patchwork, look back 2 | 41.2 (39.3–42.7) | 77.7 | 28.1 | 1.9 (1.6–2.1; 1.5–2.4) |
  | $`L`$ = 1.9 s, $`\beta`$ = 1 | 35.0 | 72.3 | 26.8 | 1.9 (1.7–2.1; 1.6–2.3) |
  | $`\beta`$ = 0.3 | 34.2 | 69.4 | 25.0 | 1.9 (1.6–2.3; 1.4–2.7) |
  | $`\beta`$ = 0 | 29.2 (28.3–30.9) | 64.1 | 23.9 | 2.2 (1.3–3.1; 1.0–3.6) |

  Without the cost the median lands about 15 % above the target, since the range holds more cuts
  above $`L`$ than below it, and the walk changes song a little less often. The length cost is then
  best kept as a separate *regularity* setting, off by default, for walks that want steady pieces (a
  DJ's): the target alone already replaces `every`, `min_piece`, `max_piece`, the threshold and the
  carry.
- **The temperature buys nothing measured here.** Raising it roughens the seams (37.6 → 41.4 → 47.8)
  without more songs or sounds, which the guard rails (no song again within 6 pieces) already set. It
  is only needed for different walks from the same start (re-rolls), at a small value; with the beam
  it costs little (29.2 → 30.0).
- **Separate costs** are in every prototype row, with no sign of harm: the greedy Patchwork-like
  prototype beats `walk.py`'s Patchwork with look back 2 (34.3 against 40.3), from cutting anywhere
  between 1 and 4 s instead of every 4 beats.

### Part 4: listening

Fifteen blind pairs of 60 s walks (`listen.py`), each pair from the same start and seed, the two
sides in random order and matched in level, five starts from five artists (Dorothy Ashby, Kala
Ramnath, Björk, Goldfrapp, Jimi Hendrix), judged by the user as A, B or no difference:

| Comparison | Preferred | The walk with the lower seam preferred |
|---|---|---|
| `walk.py`'s Drift against the Drift-like beam ($`K = 3`$, $`\beta = 0.3`$) | **Drift 4**, beam 1 | 0 of 5 |
| `walk.py`'s Patchwork against the Patchwork-like beam ($`K = 3`$, $`\beta = 0.3`$) | **beam 3**, Patchwork 1, no difference 1 | 3 of 4 |
| `walk.py`'s Patchwork against Patchwork with look back 2 | look back 2: 3, look back 0: 2 | 2 of 5 |

In most pairs the user found the difference between A and B **small**: the choices are mild
preferences, not clear ones. Five pairs a comparison show tendencies, not proof (even 4 of 5 happens
by chance once in three times). Read with that caution, they say three things:

- **The referee is not the ear once seams are song-like.** Over the 14 decided pairs, the walk with
  the lower seam was preferred only 5 times. Drift's seams (the 30th–50th percentiles) are already as
  smooth as a song's ordinary changes, and smoothing them further was not heard as better.
- **What the ear did hear in Drift was the beam narrowing.** Its walks stay among fewer artists and
  sounds; from Björk's *Bachelorette* one went into eight songs by Summoning in a row with 2 sound
  states (seam 19, the smoothest walk of all, and not preferred). Drift with variety 3 drifts through
  more kinds of music, which is what was preferred.
- **With short pieces the seams matter.** Patchwork's seams (40–71) are rough, a jump every 1.9 s,
  and there the beam (21–27) was preferred in 3 of the 4 decided pairs. Its narrowing reads as
  coherence when pieces are this short.

Twice a walk was faulted for **very quiet pieces** (a `walk.py` Patchwork in Vivaldi's slow arias,
and in one pair with look back 0): a piece's loudness is matched to the start's within ±12 dB
(`GAIN_LIMITS`), and a passage quieter than that stays quiet. That is a matter for walks as they are,
apart from this idea.

## 16.8 Assessment

The spike shrinks the optimisation of 16.3 to nothing, and the listening tempers the beam. Of the
quality knobs, the candidates are settled (no effect), the groove share is a matter of taste, and
look back and look ahead are one axis. The referee ranks walks clearly but stops agreeing with the
ear once seams are song-like, so no setting should be chosen by it alone. Planning ahead makes the
seams measurably smoother, but the difference was hard to hear: at most a mild preference for it
where seams are rough (short pieces), and against it where they are already smooth, where it narrows
the walk. Smoothing the cut is not where audible gains lie; a transition planned over a longer
passage might be (16.9).

| Proposal | Verdict | Why |
|---|---|---|
| A receding-horizon beam for walks of short pieces (Patchwork, Collage) | **Maybe**, as an option of those walks | Seams 34 → 25 (Patchwork-like), mildly preferred by ear in 3 of 4 decided pairs (differences small); its narrowing reads as coherence at 1.9 s a piece |
| The beam for longer pieces (Drift, DJ) | **Not as it is** | Seams 38 → 29, but mildly preferred by ear once in 5 (differences small): it narrows the walk (one walk 2 sound states), and Drift's seams are smooth enough already. Worth trying again only with a cost against narrowing (the palette the other way round) |
| One piece-length knob in seconds (16.6, 3) | **Do**, as limits $`L/2`$–$`2L`$ with no length cost by default; the cost as an optional *regularity* | Replaces five options; with no cost, pieces vary as much as today's and seams are as good or better (Drift-like 34.5 against 35.2, Patchwork-like 29.2 against 41.2); the median lands about 15 % above the target |
| Separate costs added, the groove a weight (16.6, 1) | **Do**, when walks are next reworked | No harm measured or heard; clarity, no rebuilding when the weight changes |
| A temperature in place of variety (16.6, 3) | **Small**, for re-rolls only | Costs seams and adds no variety measured; the guard rails and variety 3 give the drift the ear preferred |
| Patchwork with look back 2 | **Undecided** | Seam 51.9 → 40.3, but 3 pairs to 2 by ear; superseded if Patchwork gets the beam |
| Quiet pieces in walks | **A separate fix** | Passages more than 12 dB under the start stay quiet; a cost for landing in them, or a wider gain range, apart from this idea |
| A Pareto search over the options (16.3) | **No** | Nothing left to search, and its objective, the referee, is not the ear once seams are song-like |
| Junction scores as the only objective | **No** | Degenerate (rare jumps win), and the score's own ruler changes with the groove share and the look back and ahead |
| Bayesian optimisation | **No** | Nothing left to optimise at its scale |
| Tuning each walk's options while it plays | **No** | The threshold already calibrates itself on the walk; a per-walk optimiser would chase its own measures |

The order proposed: the quiet pieces as a small fix of their own; then, when walks are next reworked,
separate costs and a piece length in seconds for all walks, and the beam as an option of walks of
short pieces, its presets set by ear.

## 16.9 Longer Transitions: Parallel Passages Between Songs

The listening of 16.7 found small differences between walks whose cuts differed in smoothness: every
jump was still a cut with a crossfade of 20–40 ms. A transition could instead be a *passage*: where two
songs run in parallel for some beats, both play together through it, the old fading out and the new in
over 4–16 beats with their beats aligned, as a DJ mixes two records over a matching stretch. Where
those passages are is what a **cross-recurrence plot** of two songs shows: the diagonal lines of the
pairs of beats that are near, one song against the other ([§12.3.5](dynamical-systems.md#1235-cross-recurrence-of-two-songs),
[§15.4](repeats-elsewhere.md#154-between-two-songs-shared-passages)).

### How near is near

With $`\mathbf{x}`$ the beats in the joined coordinates (the space's and the percussive block at
0.25), a jump after beat $`q`$ of song A to beat $`c`$ of song B has a **parallel** of $`L`$ beats when

```math
\lVert \mathbf{x}_{c+k} - \mathbf{x}_{q+1+k} \rVert \le \tau \quad \text{for } k = 0, \dots, L - 1 ,
```

with one missing beat bridged (a run ends at two misses in a row): B runs alongside what A would have
played next. The threshold decides everything (development library, "all"; `scratchpad/m34/`,
read-only):

- **A beat's nearest beats** (`spike4.py`): each audible beat's 16 nearest beats in other songs (faiss,
  60 s for 297 417 beats), chained along the diagonals, is the strictest reading (about 0.005 % of the
  pairs). It finds 4 478 runs of 4 beats or more, 259 of 8 or more and 33 of 16 or more, and the long
  ones are other versions of the same piece (66 % of those of 8 beats, 88 % of those of 16) or the
  same artist; none of 16 beats joins two artists. From only 0.1 % of beats does a parallel of 8 beats
  run into a different song, and walks built on them found no transitions.
- **A song's own step** (`spike5.py`): $`\tau`$ a percentile of the distances between consecutive beats
  within songs (25th: 1.40, 50th: 1.82, 75th: 2.31), measured from the ~60 candidates the walk's window
  search finds at each of 3 000 random cuts (other songs, no versions; 19 s):

  | $`\tau`$ | Longest parallel at a cut (median) | Cuts with one of ≥ 4 beats | ≥ 8 | ≥ 16 | ≥ 32 | Into the same artist (≥ 8) |
  |---|---|---|---|---|---|---|
  | 25th percentile | 1 | 6 % | 1 % | 0 % | 0 % | 75 % |
  | **50th percentile** | 3 | 43 % | 13 % | 3 % | 1 % | 62 % |
  | 75th percentile | 10 | 88 % | 62 % | 30 % | 10 % | 47 % |

  At the median step (B as near to what A would play as a song usually is to its own next beat), one
  cut in eight has a parallel of 8 beats; a piece tries about twenty cuts, so most pieces can end in
  one.

### Walks with long transitions

Walks whose jumps were chosen for the longest parallel at the median step (`spike6.py`): pieces of
8–20 s, every cut's candidates from the window search (Drift's look back and ahead), the longest
parallel up to 16 beats kept, ties to the better jump score; beat lengths of the two within 15 % (the
new song's beats stretched to the old one's for the crossfade, pitch kept); no versions, none of the
last 6 songs. In five walks of 60 s from five artists, 20 jumps: 19 found a parallel of 4 beats or more
(median 7 beats, 3.1 s; the longest 16 beats, 6.8 s), 1 none (a plain cut). Parallels are shorter than
the counts above suggest, because a jump must also keep the two songs' beat lengths within 15 % and
not land on beats already played.

Each walk was rendered twice with the **same jumps**: on one side a crossfade over the whole parallel,
beat-aligned, on the other a cut in the parallel's middle with the walk's 40 ms crossfade, in five
blind pairs (`scratchpad/m34/listen2/`):

| Pair | The music at the transitions | Preferred |
|---|---|---|
| 1 | Dorothy Ashby, The Lemon Twigs, The Who, The Doors | **long crossfade** |
| 2 | Goldfrapp, The Who, The Lemon Twigs | no difference |
| 3 | The Black Keys, Jimi Hendrix, Queen, into Meshuggah | **long crossfade** |
| 4 | Meshuggah to Meshuggah, four times | **cut** |
| 5 | Joe Farrell into Meshuggah, then Meshuggah to Meshuggah | **cut** |

Two to two, but split by the music, and this time with a reason given: in the percussive pieces
(Meshuggah) "smoothing sounds unnatural". Where the music is carried by harmony, voices and sustained
sound, a passage of a few seconds where both songs sound is a transition the ear accepts or prefers;
where it is carried by drums, the two drum parts overlap. The beats are aligned only on average over
the passage (the new song's stretched to the old one's length), and beat-tracked times are not exact
to the onset, so two kits sounding together flam and smear. A DJ's long mix works on drums because the
records are matched to the sample, and mostly over a passage where one of them has few drums.

So the length of a transition should depend on what is sounding: long where the music is sustained,
a cut where it is percussive. The space already holds what decides it, each beat's percussive block
(groove, percussive timbre, loudness, share and activity; [§6](hpss.md)), so a transition could be
long in proportion to how little the percussive share is on both sides of it, or choose between the
two by a threshold. Two other points from the walks:

- **Parallels keep to an artist or a style.** Two of the five walks stayed with Meshuggah: all 8 of
  their jumps landed in its songs, one walk from its start, the other after its first jump. And 62 % of
  the parallels of 8 beats at a cut go to the same artist.
  A walk built on long parallels would need the guard rails of 16.7's narrowing (no song again within
  a few pieces is not enough when an artist has many songs alike).
- **Parallels at the median step are shorter than a DJ's mix**: 4–16 beats, 2–7 s. That is enough to
  hear the two songs together, not to blend them over a phrase.

### A transition's length by the percussive share

The split by percussiveness was then tried (`spike7.py`). Each transition of the walks above was
crossfaded over a share $`f`$ of its parallel's $`L`$ beats, centred, with $`s`$ the higher of the
two songs' mean percussive share over the parallel (a column of the percussive block; library
median 0.22, the rock bands of these walks 0.24–0.28, Meshuggah 0.42):

```math
f = \mathrm{clip}\Bigl(\frac{0.40 - s}{0.40 - 0.30},\ 0,\ 1\Bigr),
```

a cut with 40 ms where $`fL`$ came under 4 beats. It was set against long crossfades over every
parallel, with the same jumps, in five blind pairs of walks chosen so that each kept one transition
long and changed two or more:

| Pair | The transitions the rule changed (share: treatment) | Preferred |
|---|---|---|
| 1 | The Who to The Who (0.34: 16 → 10 beats; 0.44: cut) | long crossfades |
| 2 | Goldfrapp to Pixies (0.46: cut); Pixies to The Who (0.34: 8 → 4 beats) | no difference |
| 3 | The Who to The Doors (0.35: 8 → 4); to The Black Keys (0.38: cut); to Queen (0.41: cut) | **the rule** |
| 4 | Joe Farrell to Talking Heads (0.42: cut); Talking Heads to Talking Heads (0.41: cut) | **the rule** |
| 5 | Summoning to Summoning (0.33: 16 → 11; 0.36: cut) | long crossfades |

Two to two again, so the rule does not win as it stands. Read with the earlier pairs, the pattern
is that cuts were preferred where the music is driven by a drum kit playing busy patterns (Meshuggah,
Talking Heads, the Queen remix), and long crossfades where it is not, even at a high share: Summoning's
drum machine under sustained keyboards measures 0.33–0.36 and still wanted the long blend. The
percussive share counts how much of the sound is percussive, not whether two drum parts would clash,
and the band of 0.30–0.40 holds both kinds.

### Assessment

| Proposal | Verdict | Why |
|---|---|---|
| Long, beat-aligned crossfades over parallel passages (a cross-recurrence at a song's own step) | **Worth having, as a choice** | Preferred in sustained music (2 of 2 decided pairs), heard as unnatural where busy drums overlap (2 of 2); 2–7 s with parallels of 4–16 beats |
| Their length by the percussive share, cut at 0.40, shortened from 0.30 | **Not as it stands** | 2 to 2 with 1 tie; the share does not tell a busy kit from a drum machine under sustained sound. A cut only above about 0.40, nothing in between, fits the 10 pairs better, but untested |
| A measure of clashing drums (onset density or the groove's strength over the parallel, from the percussive block) | **Idea** | What the ear seems to hear; a spike would compare it with the share on the same transitions |
| Parallels from a beat's nearest beats in the whole library | **No** | Only versions and the same artist |

Ten pairs of transitions, heard in two rounds, are a small sample. What stands is that a transition
the length of a passage is audible and liked in sustained music, and that walks could offer it as a
choice (*cut*, *blend*) before any automatic rule decides between them.

---

← [15. Repeats and shared passages: the chord options elsewhere](repeats-elsewhere.md) · [Contents](index.md) · [17. Redesigning walks: what changes](walk-redesign.md) →
