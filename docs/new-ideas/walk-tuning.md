[New ideas](index.md) › 16. Tuning walks: the options as an optimisation

# 16. Tuning walks: the options as an optimisation

> **Status: an idea** (2026-12-18, after [M33](../gui-plan/m33.md)), not spiked. Only the speed
> of planning a walk was measured, to judge what a spike would cost.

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

  ```math
  \Delta_t = \Bigl\lVert \frac{1}{w} \sum_{k=1}^{w} \mathbf{x}_{t+k} - \frac{1}{w} \sum_{k=0}^{w-1} \mathbf{x}_{t-k} \Bigr\rVert ,
  ```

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

## 16.6 A Spike

A spike in three parts, read-only on the library, would answer whether a milestone is worth it:

1. **The referee.** Compute its measures for the five presets on a fixed set of starts, against
   songs played straight on (the baseline) and against walks with random jumps (the worst case).
   It is worth keeping only if it ranks these three clearly and the presets differ on it.
2. **The front.** Sobol points over the ten parameters, in the bands of piece length; how many
   settings lie on the front, how far it is from the presets, and whether it is a curve one control
   could follow or a cloud. If the presets already lie on it, the optimisation has nothing to give.
3. **The beam.** Greedy against a receding-horizon beam at $`K = 2, 3, 4`$ with the presets' options:
   the change in the median and the 90th percentile of the seams, and the time.

Then the listening pairs of 16.5 for whatever wins on the numbers.

## 16.7 Assessment

| Proposal | Verdict | Why |
|---|---|---|
| Choosing the options by a search over the library, judged by a fixed referee, as a Pareto front | **Spike first** | Affordable (a 3-minute walk plans in about 1 s); the result is presets or a single control, nothing runs in the program. Open: whether the referee agrees with the ear, and whether the front differs from the presets |
| Junction scores as the only objective | **No** | Degenerate (rare jumps win), and the score's own ruler changes with the groove share and the look back and ahead |
| A receding-horizon beam for free walks | **Spike first**, with the above | Reuses journeys' beam and map; about 16 times the planning, still faster than playing. Open: whether greedy walks' corners are heard |
| Bayesian optimisation | **Not now** | A new dependency, and suited to one objective; a Sobol design is enough for ten parameters |
| Tuning each walk's options while it plays | **No** | The threshold already calibrates itself on the walk; a per-walk optimiser would chase its own measures |

The order proposed: the referee first, since without it neither the front nor the beam can be
judged; then the front and the beam on the same walks; then the listening pairs.

---

← [15. Repeats and shared passages: the chord options elsewhere](repeats-elsewhere.md) · [Contents](index.md) · [17. References](references.md) →
