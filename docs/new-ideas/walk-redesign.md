[New ideas](index.md) › 17. Redesigning walks: what changes

# 17. Redesigning walks: what changes

> **Status: built** (Ideas 1–6 and the quiet pieces, as [M34](../gui-plan/m34.md), 2026-12-21; Idea 8 as the seam beside each junction, [17.10.4](#17104-a-check-after-m34-does-a-junction-score-mean-the-same-in-every-setting), the same day).
> Gathered from the spikes of [§16](walk-tuning.md) (16.7–16.9) as proposals, written first in
> Spanish, translated, and checked against the code (Appendix A.2). M34's step 0 measured what could
> change the design first: Idea 6's blocks, judged against the space, differ as a measure but join no
> worse, and replace the space's coordinates (*Present* stands in for the score before); Idea 7's
> convex penalty gained nothing and was not built; E4's window was built as $`[L/2, 2L]`$, where
> planning ahead gains twice as much; the beam is on for every walk at $`H = 2`$, routes by their
> mean. In M34 the metric by blocks is a tool for the user to shape walks rather than a quality to
> prove; the ear's verdicts come from using the walks widely, not from blind pairs before building.
> Ideas 8–10 stay proposals. What was built is described in [How it works:
> Walks](../how-it-works/walks.md); below, the proposals as they were made ("today" is before M34).

This section sets out **only** what would change in 441Hz's walks: what is proposed, why, with what
mathematics and on what evidence. It takes the present design as known (`walk.py`, `matching.py`,
[How it works: Walks](../how-it-works/walks.md)) and the results of [§16](walk-tuning.md)
(16.7–16.9), and repeats of them only what each proposal needs.

Each idea carries a label for its evidence:

- **[measured]**: supported by the spikes of 16.7–16.9 (the development library, the *all* space,
  302 212 beats in 535 songs).
- **[proposed]**: reasoned, not measured. Each has an experiment in 17.13.
- **[set aside]**: not recommended, with the reason.

## 17.1 Summary

| # | Idea | What it touches in the code | Evidence | Recommendation |
|---|---|---|---|---|
| 1 | Separate costs (sound and groove), each on a fixed ruler | `Walker._score`, `Corpus` | [measured]: Spearman's $`\rho`$ 0.967 with today's score | Do |
| 2 | Every steering cost in $`[0, 1]`$ | `Walk._steer`, `_key_cost` | [proposed]: today the key's cost reaches 6, the others 1 | Do, the key's strength set again by ear |
| 3 | One target piece length $`L`$ instead of five options | `Walk._windows`, `_free_step` | [measured] | Do, with no length cost by default ($`\beta = 0`$) |
| 4 | Variety with a relative temperature | `matching.pick` | [measured]: a temperature buys no quality; only its unit changes | A small change |
| 5 | Planning with a receding-horizon beam | a new planner | [measured] and listened to | An option of walks of short pieces only |
| 6 | A metric by blocks, with presets (*Rhythm Lock*, …) | `Corpus`, window indexes | [proposed] | Measure the recall first |
| 7 | Adding costs by $`L_2`$ or TOPSIS | `_steer` | [proposed] | Not $`L_2`$, not TOPSIS; try a convex penalty |
| 8 | An absolute referee in percentiles | evaluation tools | [measured] | Keep as a diagnostic, not as an objective |
| 9 | A transition's length by how percussive the music is | `ShadowPlan` (the crossfade) | [measured] in part: the share alone fails | Offer *cut* or *blend* as a choice; a rule only after a measure of clashing drums |
| 10 | A 3D view of the space of decisions | GUI | [proposed] | Last |

**As built in M34**: 1 and 6 together, every block a separate cost on its own ruler, the space
choosing the blocks (*Present* the default); 2, with the key's cost saturated; 3, the window
$`[L/2, 2L]`$ and an optional regularity; 4; 5, for every walk at $`H = 2`$ (3 offered, or off);
the quiet pieces, as a landing cost on by default. Not built: 7 (measured, no gain); 8, 9 and 10.

## 17.2 Where Walks Stand: What a Walk Scores Today

### 17.2.1 Notation

| Symbol | Meaning |
|---|---|
| $`s`$ | the first beat of the piece playing |
| $`q \ge s`$ | the beat after which the piece is cut |
| $`c`$ | the first beat of a candidate (in another song, or elsewhere in the same one) |
| $`\mathbf{x}_t`$ | the coordinates of beat $`t`$ in the corpus (today the space's, with the percussive block appended) |
| $`a,\ b`$ | look ahead and look back, in beats (`look_ahead`, `look_back`) |
| $`\lambda = 0.75`$ | the weight lost with each beat from the cut (`DECAY`) |
| $`h_{-i}`$ | the $`i`$-th last beat played, $`h_{-1} = q`$ (the walk's history) |
| $`\mathcal{C}(q)`$ | the candidates at the cut ($`K = 60`$, `CANDIDATES`) |
| $`\tilde S_q`$ | the median of the candidates' scores |

### 17.2.2 The score of a jump

A jump after $`q`$ to the candidate $`c`$ is judged on both sides of the cut. **Ahead**, what would
have come next ($`q + 1, q + 2, \dots`$) is compared with the candidate and its following beats.
**Back**, what was just played is compared with the beats that precede $`c`$ in its own song. With
$`a' \le a`$ the beats that would have come next (audible, in $`q`$'s song) and
$`b' = \min(b, \text{beats played})`$,

```math
S_q(c) = \frac{\displaystyle\sum_{k=0}^{a'-1} \lambda^{k}\, \lVert \mathbf{x}_{c+k} - \mathbf{x}_{q+1+k} \rVert \;+\; W_b\, J(c)}{W_a + W_b},
\qquad
W_a = \sum_{k=0}^{a'-1} \lambda^k, \quad W_b = \sum_{i=0}^{b'-1} \lambda^i ,
```

```math
J(c) = \frac{\displaystyle\sum_{i=1}^{b'} \lambda^{i-1}\, v_i\, \lVert \mathbf{x}_{c-i} - \mathbf{x}_{h_{-i}} \rVert}{\displaystyle\sum_{i=1}^{b'} \lambda^{i-1}\, v_i},
```

where $`v_i = 1`$ if beat $`c - i`$ lies in $`c`$'s song and 0 if not (`Corpus.junction`). A candidate
at its song's very start has no preceding beat, and $`J(c) = \lVert \mathbf{x}_c - \mathbf{x}_q \rVert`$
instead; at the end of $`q`$'s song ($`a' = 0`$) the look back is at least 1 beat. With Drift's
values ($`a = 2`$, $`b = 4`$), $`W_a = 1.75`$ and $`W_b = 2.73`$, so the past weighs
$`2.73 / (1.75 + 2.73) \approx 61\,\%`$ of the score.

### 17.2.3 Steering and the choice

The steering costs are measured in units of the cut's typical candidate score:

```math
S'_q(c) = S_q(c) + \tilde S_q \Bigl[ \mu\, C_{\mathrm{mom}}(c) + \alpha \bigl( C_{\mathrm{anc}}(c) + C_{\mathrm{teth}}(c) \bigr) + \pi\, C_{\mathrm{pal}}(c) + \kappa\, C_{\mathrm{key}}(c) \Bigr] .
```

`pick` then chooses among the `variety` best, with probability proportional to
$`\exp\bigl(-(S' - S'_{\min}) / T\bigr)`$ and $`T = 0.1`$ fixed (`TEMPERATURE`), in the units of the
space's distances.

### 17.2.4 Five limits of the present design

1. **The groove bends the ruler.** The percussive block is appended to the coordinates at a scale
   set by its share $`\gamma = 0.25`$ (`GROOVE_SHARE`). Changing $`\gamma`$ changes the ruler every
   jump is measured with, and means building the `Corpus` and its indexes again.
2. **The steering costs are on different scales.** Momentum, palette and tether run from 0 to 1, but
   the anchor's term reaches 2 (anchor plus tether, both under $`\alpha`$) and the key's 6 (17.4), so
   $`\kappa = 1`$ weighs up to six times as much as $`\mu = 1`$.
3. **Variety depends on the scale.** $`T = 0.1`$ is in the units of the space, while the steering
   costs are already in units of $`\tilde S_q`$.
4. **The pieces' length is set by six options** (`pieces`, `every`, `min_piece`, `max_piece`,
   `threshold`, `CARRY_LIMIT`) that act on one another.
5. **The search is greedy.** Each jump is the best at its cut, with no look at the jumps that will
   follow. Only journeys plan ahead.

## 17.3 Idea 1: Separate Costs, Each on a Fixed Ruler

*Evidence: measured.*

### 17.3.1 Definition

The **sound** (the space's coordinates, without the appended percussive block) and the **groove**
(the 23 standardised percussive columns, $`\mathbf{z}`$) are scored apart, each with the same
functional $`S_q`$ of 17.2.2, $`\mathbf{x}`$ replaced by $`\mathbf{x}^{\mathrm{snd}}`$ or by $`\mathbf{z}`$:

```math
S_q(c) = \hat S^{\mathrm{snd}}_q(c) + w\, \hat S^{\mathrm{grv}}_q(c),
\qquad
\hat S^{(\cdot)} = \frac{S^{(\cdot)}}{\nu_{(\cdot)}} .
```

$`\nu_{\mathrm{snd}}`$ and $`\nu_{\mathrm{grv}}`$ are the **median distance between two random
audible beats** under each metric: constants of the library, computed once per space. Dividing by
them fixes the ruler: $`w`$ becomes "how much the groove matters against the sound" ($`w = 1`$:
equally), whatever the number of dimensions of each part or their scales, and a score reads in units
of a typical distance between beats. In the *all* space the sound's coordinates already hold the
percussion block among their nine blocks of measures; the groove term weighs it again on top, as the
appended block does today.

### 17.3.2 Why it ranks almost as today's score does

Today the groove enters the coordinates at the scale $`w_0 = \sqrt{\gamma V_x / V_z}`$, with
$`V_x`$ the total variance of the space's coordinates over the audible beats and $`V_z = 23`$ that of
the 23 standardised columns (`groove_coords`; 23 as long as no column is constant). The distance
between two beats is then $`\sqrt{a^2 + b^2}`$ with $`a = \lVert \Delta \mathbf{x}^{\mathrm{snd}} \rVert`$
and $`b = w_0 \lVert \Delta \mathbf{z} \rVert`$. A sum of separate costs replaces it by $`a + b`$. For
any two non-negative numbers,

```math
\tfrac{1}{\sqrt{2}}\,(a + b) \;\le\; \sqrt{a^2 + b^2} \;\le\; a + b .
```

Since $`S_q`$ is a weighted mean, with positive weights, of these per-beat distances, the same bounds
hold for the whole score: the two versions differ by at most a factor $`\sqrt{2}`$, beat by beat in
the same direction. This is what 16.7 (part 2) measured: over 2 000 random cuts, Spearman's
$`\rho`$ between the two scores has a median of 0.967 (10th percentile 0.935); they choose the same
best jump at 78 % of cuts, share 81 % of the best three, and the best jumps join equally well by the
referee (seam 56.5 against 56.0).

**The present setting in the new units.** The sum $`a + b`$ with the block scaled as now is, up to
the factor $`\nu_{\mathrm{snd}}`$, the normalised score with

```math
w_\star = w_0\, \frac{\nu_{\mathrm{grv}}}{\nu_{\mathrm{snd}}} ,
```

which is the nearest separate-cost score to today's (not the same: today's adds the two
in quadrature). A recipe saved with `groove` $`= \gamma`$ is read with this $`w`$.

### 17.3.3 What it gains

- Changing $`w`$ **does not change the ruler**, so nothing is built again.
- Each cost averaged over a walk is a measure of its own: how much a walk breaks the groove at its
  seams, apart from the sound, for instance.
- The groove stops being a special setting and becomes one weight among others, of intent rather
  than quality. In 16.7, raising it smoothed the groove at the cut (Drift's percussive seam 54 → 24
  from a share of 0 to 1) and roughened the sound (37 → 45).

### 17.3.4 How candidates are fetched

With separate costs, the 60 candidates can be fetched **on the sound alone** (one fixed index for
every $`w`$). It works as long as the groove does not weigh much. In 16.7 (part 2), with 60 candidates
fetched on the sound alone; $`w`$ here is in multiples of the present weighting ($`w = 1`$ is
$`w_\star`$):

| $`w / w_\star`$ | The best jump among them (sound alone) | … fetched on the joined coordinates | Score lost, median | Score lost, 90th percentile |
|---|---|---|---|---|
| 0.5 | 93 % | 98 % | 0 % | 0 % |
| 1 | 82 % | 97 % | 0 % | 1.4 % |
| 2 | 60 % | 90 % | 0 % | 4.6 % |
| 4 | 37 % | 74 % | 1.6 % | 8.4 % |

The rule proposed: up to $`w = w_\star`$, fetch on the sound alone; above it, merge a second search
on the percussive block,

```math
\mathcal{C}(q) = \mathcal{N}^{\mathrm{snd}}_{K}(q) \;\cup\; \mathcal{N}^{\mathrm{grv}}_{K'}(q),
\qquad K' = 0 \ (w \le w_\star), \quad K' = K \ (w \ge 2 w_\star), \quad \text{linear between.}
```

The interpolation of $`K'`$ is provisional, to be set with the same table of recall. $`K = 60`$
stays: in 16.7, going from 20 to 240 candidates changed no measure of quality, so raising it only
adds cost.

## 17.4 Idea 2: Every Steering Cost in [0, 1]

*Evidence: proposed.*

For the strengths $`\mu, \alpha, \pi, \kappa, \beta \in [0, 1]`$ to mean the same thing ("at most one
typical candidate dearer" for each cost), each cost must run from 0 to 1.

| Cost | Definition | 0 when… | 1 when… |
|---|---|---|---|
| Momentum $`\hat C_{\mathrm{mom}}`$ | $`\dfrac{1 - \cos\theta}{2}`$, $`\cos\theta = \dfrac{\mathbf{h} \cdot \boldsymbol{\Delta}_c}{\lVert \mathbf{h} \rVert\, \lVert \boldsymbol{\Delta}_c \rVert}`$ | the walk carries on in its direction | it turns right round |
| Anchor $`\hat C_{\mathrm{anc}}`$ | $`\tfrac{1}{2}\, \mathrm{clip}\bigl( d_{\mathcal{A}}(\bar{\mathbf{y}}_c) / \delta_{\mathcal{A}},\ 0,\ 2 \bigr)`$ | it lands on the anchor | it lands $`2 \delta_{\mathcal{A}}`$ or further from it |
| Tether $`\hat C_{\mathrm{teth}}`$ | $`\mathrm{clip}\bigl( (R(r_c) - \mathrm{med}\, R) / 0.5,\ 0,\ 1 \bigr)`$ | the way back to the anchor is as easy as usual | the way back is 0.5 or more worse than usual |
| Palette $`\hat C_{\mathrm{pal}}`$ | $`\omega\, \dfrac{\#\{k < 8:\ q_{c+k}\ \text{not played}\}}{\#\{k < 8:\ q_{c+k}\ \text{known}\}}`$ | the next 8 beats are in states played already | all go into new states |
| Key $`\hat C_{\mathrm{key}}`$ | see below | the same key or a neighbour, and a key that holds | a far, clear key, or one that does not hold |
| Length $`\hat C_{\mathrm{len}}`$ | $`\dfrac{\ln^2(\ell / L)}{\ln^2 2}`$ | $`\ell = L`$ | $`\ell = L/2`$ or $`\ell = 2L`$ |

Notes:

- **Momentum.** $`\mathbf{h} = \bar{\mathbf{x}}_{\mathrm{now}} - \bar{\mathbf{x}}_{\mathrm{before}}`$
  is the heading between the means of the piece playing and the one before, and
  $`\boldsymbol{\Delta}_c = \bar{\mathbf{y}}_c - \bar{\mathbf{x}}_{\mathrm{now}}`$ the step to the mean
  $`\bar{\mathbf{y}}_c`$ of the candidate's next 4 beats. Both are in the full coordinates, not a 3D
  projection; with separate costs (17.3), in the **sound's coordinates**, without the groove.
- **Anchor.** $`d_{\mathcal{A}}`$ is the distance to the nearest of the anchor's beats, and
  $`\delta_{\mathcal{A}}`$ the median of that distance over a sample of the library's beats (a typical
  beat's distance to the anchor; it is a median, not a standard deviation). With the tether, the
  anchor's term reaches $`2\alpha`$: the anchor is the one option allowed two typical candidates. This
  is kept, so as not to retune the anchor for no measured gain; the docs say so.
- **Palette.** $`\omega = 1`$ once the walk has played as many states as the space's songs do
  (`song_states`, or a size set), and before that 0 in a walk (a share in a song walk's later parts).
- **Key.** Today $`C_{\mathrm{key}} = \max(d - 1, 0)\, c_c + \max(m - h_c, 0) / m \in [0, 6]`$, with
  $`d \in [0, 6]`$ the steps round the circle of fifths between the piece's key and the landing's,
  $`c_c \in [0, 1]`$ the landing's clarity, $`h_c`$ how many beats its key holds and $`m`$ the shortest
  piece. It is the cause of limit 2 of 17.2.4. A version that saturates three steps beyond the
  first (from there, "far" is "far"):

  $`\displaystyle \hat C_{\mathrm{key}} = \frac{1}{2} \left[ \frac{\min\bigl(\max(d - 1, 0),\ 3\bigr)}{3}\, c_c + \frac{\max(m - h_c, 0)}{m} \right] \in [0, 1] .`$

  The simpler and more faithful alternative is to divide today's cost by 6. The saturation (3 steps)
  is to be set with the referee's key column of 16.7.

**Old recipes.** A landing one step beyond the first, at clarity $`c`$, costs $`\kappa\, c`$ today
and $`\kappa'\, c / 6`$ in the saturated version. Equal costs need $`\kappa' = 6 \kappa`$, so
$`\kappa' = \min(1, 6\kappa)`$. The cap matters: any $`\kappa > 1/6`$ (the DJ preset's 1, say) becomes
weaker, a step beyond costing up to six times less than now. Holding the key also ends a piece before
its key breaks (`keys.holds`), a constraint that does not change, so the cost decides less than its
number suggests; the DJ preset's strength is to be set again by ear. As the meaning changes,
`RECIPE_VERSION` becomes 2, with the conversion on reading.

With every cost in $`[0, 1]`$, the steered score reads

```math
S'_q(c) = S_q(c) + \tilde S_q \sum_{j} \theta_j\, \hat C_j(c), \qquad \theta_j \in [0, 1],
```

and each term adds at most one typical candidate's score (two for the anchor).

## 17.5 Idea 3: One Target Length Instead of Five Options

*Evidence: measured.*

### 17.5.1 The proposal

Let $`\ell_q`$ be the length, in seconds, of the piece that began at $`s`$ and would end with a cut
after $`q`$. **Every cut** whose piece lasts between $`L/2`$ and $`2L`$ is tried (a piece tries about
twenty). Each cut brings its candidates, so what is compared is the **(cut, jump) pair**. The pair of
least cost is chosen,

```math
E(q, c) = S'_q(c) \;+\; \beta\, \tilde S_q\, \hat C_{\mathrm{len}}(\ell_q),
\qquad
\hat C_{\mathrm{len}}(\ell) = \frac{\ln^2(\ell / L)}{\ln^2 2} \in [0, 1] \ \text{on}\ [L/2,\ 2L] .
```

This replaces `pieces`, `every`, `min_piece`, `max_piece`, `threshold` and `CARRY_LIMIT`. Carrying on
past a bad window is no longer needed: every cut of the window competes at once. A piece still ends
earlier where its song ends, before silence or a beat already played, or before its key breaks.

The length term depends on the cut alone, not on the candidate, so **it only tells cuts apart**;
hence the comparison of pairs. And $`\tilde S_q`$ changes from cut to cut, so scores can be compared
across cuts in two ways:

- **Absolute** (as measured in the spike): the $`S'_q(c)`$ as they are. It favours moments where any
  jump is cheap.
- **Relative**: $`S'_q(c) / \tilde S_q`$. It favours cuts whose best candidate stands out from the
  others.

The absolute form is the one measured; the relative one is a variant to try.

### 17.5.2 The spike's units

The spike's length cost was $`\beta_s\, \tilde S \ln^2(\ell / L)`$, not normalised. Since
$`\ln^2 2 \approx 0.48`$, $`\beta = 0.48\, \beta_s`$: $`\beta_s = 1`$ is $`\beta = 0.48`$ and
$`\beta_s = 0.3`$ is $`\beta = 0.14`$.

### 17.5.3 What was measured (16.7, part 3; the check on 80 walks of 90 s)

| Setting | Seam (percentile) | Piece: median (interquartile range) |
|---|---|---|
| `walk.py` Drift | 35.2 | 4.1 s (2.4–6.0) |
| Drift-like, $`L`$ = 4.3 s, $`\beta_s = 1`$ | 37.6 | 4.3 s (3.9–4.7) |
| Drift-like, $`\beta_s = 0.3`$ | 36.3 | 4.4 s (3.7–5.2) |
| Drift-like, $`\beta = 0`$ (the limits $`L/2`$–$`2L`$ only) | **34.5** | 5.0 s (3.2–7.1) |
| `walk.py` Patchwork, look back 2 | 41.2 | 1.9 s (1.6–2.1) |
| Patchwork-like, $`L`$ = 1.9 s, $`\beta_s = 1`$ | 35.0 | 1.9 s (1.7–2.1) |
| Patchwork-like, $`\beta_s = 0.3`$ | 34.2 | 1.9 s (1.6–2.3) |
| Patchwork-like, $`\beta = 0`$ | **29.2** | 2.2 s (1.3–3.1) |

- **One number in seconds is enough**: with the length cost, the pieces' median lands on $`L`$ (4.3
  and 1.9 s).
- **The length cost does not smooth the seams**: it roughens them ($`\beta_s = 1`$) or leaves them
  as they are. With $`\beta = 0`$ the seams are as good as today's or better, and the pieces vary as
  much as today's.
- Hence **$`\beta = 0`$ by default**, and the cost an optional *regularity* setting for walks that
  want steady pieces (a DJ's).

### 17.5.4 The 15 % bias and a possible correction

*Evidence: proposed.*

With $`\beta = 0`$ the median lands about 15 % above $`L`$ (5.0 / 4.3 and 2.2 / 1.9, both about
1.16). The window $`[L/2, 2L]`$ holds twice as many cuts above $`L`$ as below it ($`L`$ seconds
against $`L/2`$): a choice uniform over the window would put the median at
$`(L/2 + 2L)/2 = 1.25\, L`$, and the scores, not uniform, bring it a little lower. A window symmetric
on a linear scale should centre it:

```math
\ell_q \in \bigl[ L(1 - \delta),\ L(1 + \delta) \bigr], \qquad \delta = \tfrac{1}{2} .
```

The window $`[L/2,\ 3L/2]`$ is to be tried against the present one, checking that the median comes
near $`L`$ without roughening the seams (E4).

### 17.5.5 Values of the target length

The spike set $`L`$ = 4.3 s for *Drift* and 1.9 s for *Patchwork* (the medians of their present
pieces). For *Collage*, *Wander* and *DJ*, $`L`$ is to be taken from the median of their pieces in
`walk.py`, still to be measured. *Collage* jumps at every beat: a window of $`L/2`$ to $`2L`$ around
one beat gives pieces of one or two beats, a little looser than today's single beats; to be checked by ear.

## 17.6 Idea 4: Variety with a Relative Temperature

*Evidence: measured.*

Today `pick` chooses among the `variety` best with $`T = 0.1`$ in the units of the space. Expressed
in the steering's unit instead,

```math
P(c_j) \;\propto\; \exp\left( -\frac{S'_q(c_j) - S'_{(1)}}{T\, \tilde S_q} \right), \qquad j = 1, \dots, \texttt{variety},
```

with $`T`$ dimensionless and $`S'_{(1)}`$ the best score, variety behaves alike in any library or
space. To keep today's behaviour, $`T`$ is set on the development library to reproduce it.

What the spike says: raising $`T`$ **roughens the seams** (37.6 → 41.4 at $`T = 0.03`$ → 47.8 at
$`T = 0.1`$) without more songs a minute or more sound states, which `no_repeat` and `variety` = 3
already set. By ear, Drift with variety 3 was preferred because it "drifts through more kinds of
music". The recommendation: **keep `variety` (the best $`v`$), change only the unit**, and use
$`T > 0`$ over all the pairs only for *re-rolls* (another destination from the same point), at a small
value ($`T \approx 0.03`$).

## 17.7 Idea 5: Planning with a Receding-Horizon Beam

*Evidence: measured.*

### 17.7.1 The proposal

A greedy walk can paint itself into a corner: a good jump into a song from which every way out is
poor. Concatenative synthesis solves this by minimising the sum of **target** and **join** costs over
the whole sequence with the Viterbi algorithm (Hunt & Black 1996; Schwarz 2007). A free walk has no
destination and no end, so no whole sequence can be optimised, but the next $`H`$ pieces can be
searched and only the first kept (a receding horizon). At each step:

1. from the piece playing, the $`m`$ best (cut, jump) pairs by $`E`$;
2. from each, the $`m`$ best of the next piece, and so on to $`H`$ levels;
3. at each level, the $`B`$ routes of least mean cost kept;
4. **only the first step** of the best route taken, and the search started again from where it lands.

```math
C_{\mathrm{route}} = \frac{1}{H} \sum_{k=1}^{H} E_k .
```

The spike's values: $`H = 3`$, $`B = 4`$, $`m = 4`$.

### 17.7.2 A model of its cost

An expansion is the work of finding a piece's (cut, jump) pairs. The first level makes one, and each
later level $`B`$. With $`B \le m`$,

```math
N_{\mathrm{exp}} = 1 + B\, (H - 1),
```

and planning takes about $`N_{\mathrm{exp}}`$ times as long as the greedy walk. For *Drift-like*
(greedy: 0.6 s for 90 s of walk on one core of the development PC) it predicts 3.0 s for $`H = 2`$,
5.4 s for $`H = 3`$ and 7.8 s for $`H = 4`$, against 2.7, 6 and 9 s measured. Beyond $`H = 3`$ the
quality does not improve.

### 17.7.3 Results (16.7, part 3)

The prototype had separate costs and a target length, no steering, no key and free tempo.

| Setting | Seam | 90th percentile | Sound states | Songs a minute | Planning (s) |
|---|---|---|---|---|---|
| Drift-like, greedy | 37.6 | 73.3 | 18.9 | 13.5 | 0.6 |
| Drift-like, beam $`H = 3`$ | 29.2 | 61.5 | 17.0 | 12.9 | 6 |
| Drift-like, beam $`H = 3`$, $`\beta_s = 0.3`$ | 28.4 | 60.9 | 15.7 | 12.3 | 6 |
| Patchwork-like, greedy | 34.3 | 72.2 | 19.7 | 26.7 | 0.6 |
| Patchwork-like, beam $`H = 3`$ | 24.9 | 56.2 | 13.9 | 23.2 | 8.5 |
| Patchwork-like, beam $`H = 3`$, $`\beta_s = 0.3`$ | 23.8 | 50.4 | 8.8 | 19.8 | 8.5 |

### 17.7.4 What the ear said (15 blind pairs of 60 s)

The beams were those with $`H = 3`$ and $`\beta_s = 0.3`$.

| Comparison | Preferred |
|---|---|
| `walk.py`'s Drift against the Drift-like beam | Drift 4, beam 1 |
| `walk.py`'s Patchwork against the Patchwork-like beam | beam 3, Patchwork 1, no difference 1 |
| `walk.py`'s Patchwork with look back 0 against look back 2 | look back 2: 3, look back 0: 2 |

The differences were heard as small. With seams already song-like (Drift, the 30th–50th
percentiles), the lower seam was preferred in only 5 of the 14 decided pairs. What was heard is that
**the beam narrows the walk**: from Björk's *Bachelorette* one walk went into eight songs by
Summoning in a row with 2 sound states (seam 19, the smoothest of all, and not liked).

### 17.7.5 Recommendation

- **An option of walks of short pieces** (*Patchwork*, and *Collage*, untested), where the seams are
  rough (Patchwork's 40–71, the beam's 21–27) and the narrowing is heard as coherence.
- **Not for long pieces** (*Drift*, *DJ*), unless with a cost against narrowing. To try: the palette
  the other way round, a cost for going back into states played lately,

  $`\displaystyle \hat C_{\mathrm{div}}(c) = \frac{\#\{k < 8:\ q_{c+k} \in \mathcal{V}_{30\,\mathrm{s}}\}}{\#\{k < 8:\ q_{c+k}\ \text{known}\}},`$

  with $`\mathcal{V}_{30\,\mathrm{s}}`$ the states played in the last 30 s (a guess, to be set).
- A route's cost as a **mean** lets one poor join be paid for by good ones; journeys use the
  **worst** join. The variant $`\max_k E_k`$ is to be tried: it should bring the 90th percentile down.
- With steering, each route needs its own copy of the walk's state (beats played, songs lately,
  the pieces' positions for momentum, the states counted for the palette); the prototype had none.

## 17.8 Idea 6: A Metric by Blocks, with Presets

*Evidence: proposed.*

### 17.8.1 The idea

Ideas 1 and 2 separate the sound from the groove. Idea 6 generalises it: each jump could be scored on
**any combination of the measures**, weighting by hand what the walk should keep (the rhythm, the
harmony, the timbre…) while the rest changes.

The 24 measures already fall into 9 **blocks** in `embedding/measures.py` (those `space_weights`
uses). The blocks are weighted, not the 24 measures, so as to respect the share of variance each
block already has:

| Block | Columns | Contents |
|---|---|---|
| `spectrum` | 64 | spectral shape |
| `harmony` | 13 | chroma (12) and harmonic change |
| `pitch` | 84 | notes over seven octaves |
| `bass` | 12 | the low notes folded into one octave |
| `timbre` | 19 | MFCCs without $`c_0`$ |
| `dynamics` | 8 | loudness, brightness, noisiness, rhythmic activity and their four variations |
| `register` | 2 | register and spread of the notes |
| `percussion` | 23 | groove (8), percussive timbre (12) and 3 scalars |
| `modulation` | 32 | the modulation spectrum (30), its depth and rate |

They add up to 257 columns. A weight for one measure within a block (brightness alone within
`dynamics`, say) would be a column weight applied before the reduction.

### 17.8.2 The score

```math
S_q(c) = \sum_{b \in \mathcal{B}} w_b\, \hat S^{(b)}_q(c),
\qquad
\hat S^{(b)} = \frac{S^{(b)}}{\nu_b},
\qquad
\sum_b w_b = 1 .
```

$`S^{(b)}`$ is the functional of 17.2.2 on the block's coordinates $`\mathbf{z}^{(b)}`$ (its
standardised columns, reduced by PCA to $`r_b`$ dimensions); $`\nu_b`$ is the median distance between
two random audible beats in that block; and $`\sum_b w_b = 1`$ keeps $`\tilde S_q`$ and the thresholds
on one scale across presets. Idea 1 is the case of two groups, sound and groove.

The normalisation by $`\nu_b`$ matters: in a block of many dimensions the distances concentrate (all
look more alike), so at an equal weight a large block discriminates less. A more robust variant
replaces $`d / \nu_b`$ by the distance's **percentile**, $`u_b = F_b(d) \in [0, 1]`$, with $`F_b`$
the empirical distribution of the distances between random beats.

### 17.8.3 Fetching candidates

Indexing the 257 columns with the 4 parts of each descriptor (1 028 dimensions) would take about
**1.2 GB an index** for the development library, against tens of MB today (`KEEP_INDEXES`: about
40 MB for 150 000 beats, a little more with the percussive block in the coordinates). An index
**per block** is proposed instead:

- Each block of more than 12 columns reduced to $`r_b = 12`$: $`\sum_b r_b = 94`$ columns, about
  114 MB of coordinates for 302 212 beats in float32. A walk has only the space's coordinates and its
  percussive block today, so the blocks' coordinates would be computed when the space is fitted and
  stored with it (or read from the feature files, 257 columns, about 310 MB, each time).
- The window descriptor is that of `matching.descriptors` (the means of up to 4 sub-windows, by
  prefix sums), on $`\mathbf{z}^{(b)}`$: $`4 \times 12`$ values a window, about **58 MB per block and
  window length**. Only the blocks with $`w_b > 0`$ are built.
- The candidates are the union of each active block's neighbours, $`K`$ shared by weight:

  $`\displaystyle \mathcal{C}(q) = \bigcup_{b:\ w_b > 0} \mathcal{N}^{(b)}_{K_b}(q),`$ &emsp;
  $`\displaystyle K_b = \max\Bigl(20,\ \Bigl\lceil K\, \frac{w_b}{\sum_j w_j} \Bigr\rceil\Bigr),`$

  then scored exactly with the full $`S_q`$. The floor of 20 comes from 16.7: from 20 to 240
  candidates, no measure changed.

Neither the union nor the per-block index is sure to find the best jump: what is measured is the
**recall**, with the table of 17.3.4, against an exact score over a large set of windows per cut (E1).

### 17.8.4 Presets

Relative weights per block (normalised to $`\sum_b w_b = 1`$ in use); a starting point to set by ear:

| Preset | `spectrum` | `harmony` | `pitch` | `bass` | `timbre` | `dynamics` | `register` | `percussion` | `modulation` |
|---|---|---|---|---|---|---|---|---|---|
| **Rhythm Lock** | 0.1 | 0.1 | | | | 0.3 | | 1 | |
| **Harmonic Lock** | | 0.5 | 0.3 | 0.2 | | | 0.1 | | |
| **Timbral Drift** | 0.5 | | | | 0.5 | 0.2 | | | |
| **Dynamic Pulse** | | | | | | 0.6 | | 0.3 | 0.3 |
| **Full Spectrum** | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

Two choices of design:

- **A floor of sound in the locks.** With no weight on the sound, *Rhythm Lock* matches rhythms and
  leaves timbre and harmony free, and its joins sound absurd. 0.1 on `spectrum` and `harmony` keeps
  the jumps musical.
- **One weight shared in the Harmonic Lock.** `harmony`, `pitch` and `bass` come from the same notes;
  a weight of 1 on each would count the harmony three times, so they share one.

*Full Spectrum* is close to the *all* space's own weighting, every block equal, as a check.

### 17.8.5 What does not change

The metric replaces $`S_q`$ only. The palette, the tether, journeys, the parts of song walks and the
key keep using the **fitted space** (its states, the map's regions, `pitch_classes`), so presets are
settings of the score, not a space each. *Rhythm Lock* and *Dynamic Pulse* put their weight on blocks
other than the sound, just where fetching on the sound alone has the worst recall (17.3.4); hence the
search by block.

## 17.9 Idea 7: How Costs Are Added (Sums, Norms, TOPSIS)

*Evidence: proposed.*

### 17.9.1 What a weighted sum reaches

A weighted sum of costs reaches only the *supported* points of a Pareto front, those on its convex
hull: a candidate in a concave stretch is chosen by no weights (Miettinen 1999). A weighted
Chebyshev norm, $`\max_i w_i z_i`$, reaches every Pareto-optimal point, and an $`L_p`$ norm with
$`p > 1`$,

```math
A_p(\mathbf{z}) = \Bigl( \sum_i (w_i z_i)^p \Bigr)^{1/p},
```

some of the unsupported ones, more as $`p`$ grows. With 60 discrete candidates the practical effect is
small: a fair reason to try $`L_p`$, not an urgent one.

### 17.9.2 The trouble with the Euclidean norm in the present units

The steering costs are fractions of $`\tilde S_q`$. Take a typical candidate ($`S = \tilde S_q`$) with
a steering cost $`\varepsilon = \theta\, \hat C`$ on one axis. Added, $`S' = \tilde S_q (1 + \varepsilon)`$.
By $`L_2`$,

```math
D = \tilde S_q \sqrt{1 + \varepsilon^2} \;\approx\; \tilde S_q \Bigl( 1 + \frac{\varepsilon^2}{2} \Bigr) .
```

| $`\varepsilon`$ | Increase, added | Increase, $`L_2`$ |
|---|---|---|
| 0.2 | 0.200 | 0.020 |
| 0.5 | 0.500 | 0.118 |
| 1.0 | 1.000 | 0.414 |

(in units of $`\tilde S_q`$). Under $`L_2`$, steering of low or middle strength hardly changes the
ranking: at $`\varepsilon = 0.5`$ it weighs about **four times less**, at 0.2 ten times less. The
strengths $`\mu, \alpha, \pi, \kappa`$ of recipes and presets would no longer mean what they mean,
and all would need setting again. The earlier draft's argument (it "avoids defects on a single axis")
is true, but at this price.

### 17.9.3 An alternative: a convex penalty per criterion

Keep the sum (and the strengths' scale) and penalise high costs more:

```math
S'_q(c) = S_q(c) + \tilde S_q \sum_j \theta_j\, \phi(\hat C_j),
\qquad
\phi(x) = \frac{x + \eta x^2}{1 + \eta} \in [0, 1] .
```

With $`\eta = 0.5`$: $`\phi(0.2) = 0.15`$, $`\phi(0.5) = 0.42`$, $`\phi(1) = 1`$; nearly linear
for small costs, harsher than the plain sum for large ones. A **veto** also serves: candidates with
any $`\hat C_j`$ above a maximum left out, as holding the key already does by ending a piece before
its key breaks.

### 17.9.4 TOPSIS: not recommended

TOPSIS ranks by $`C^* = D^- / (D^+ + D^-)`$, the relative closeness to the ideal and the worst of the
set of candidates (Hwang & Yoon 1981). It does not fit here, for five reasons:

1. **Rank reversal.** A candidate's score depends on the others: adding or removing one can reverse
   the order of two others (a known effect of TOPSIS).
2. **The "worst" means nothing.** The 60 candidates are the nearest by construction, so their worst
   is not a really poor jump.
3. **The absolute scale is lost.** The beam (17.7), the comparison across cuts (17.5) and the
   journeys' route cost need scores in units shared across cuts; $`C^* \in [0, 1]`$ is relative to
   each cut.
4. **It changes the sense of `pick`.** $`C^*`$ is better when larger, and the temperature of 17.6
   is defined on differences of cost.
5. **The earlier draft was inconsistent.** Its $`D^+`$ used the scale $`\tilde S_q`$ and the weights
   $`\mu, \alpha, \dots`$, while its $`D^-`$ used $`w_i^2`$ without that scale.

It could serve, if wanted, as an order to show in the interface only.

### 17.9.5 Experiment (E2 in 17.13)

Over 2 000 random cuts (as in 16.7, part 2): the sum, $`L_2`$, $`L_3`$ and the convex penalty compared
by Spearman's $`\rho`$ with the sum and the best jump in common, and over 200 walks by the 90th
percentile of the seam. An alternative earns its place only if it lowers the 90th percentile
**without** raising the median seam, and without making the steering controls useless.

## 17.10 Idea 8: An Absolute Referee in Percentiles

*Evidence: measured. Built as a seam beside each junction (17.10.4).*

### 17.10.1 Definition

To judge a transition on a scale that does not depend on the space, a walk's seam is measured as a
percentile among songs' own steps. At a cut between the last beat played, $`t`$, and the first of the
next piece, $`t + 1`$,

```math
\delta_t = \lVert \mathbf{x}_{t+1} - \mathbf{x}_t \rVert,
\qquad
\Delta_t = \Bigl\lVert \frac{1}{n} \sum_{k=1}^{n} \mathbf{x}_{t+k} - \frac{1}{n} \sum_{k=0}^{n-1} \mathbf{x}_{t-k} \Bigr\rVert \quad (n = 4).
```

$`\delta_t`$ is the step from one beat to the next, $`\Delta_t`$ the difference between the means of
$`n`$ beats either side. The percentile of a value $`v`$ among the $`N`$ values $`v_i`$ of the same
quantity over consecutive beats **within songs** is

```math
P_{\mathrm{ref}}(v) = \frac{100}{N} \Bigl( \#\{i:\ v_i < v\} + \tfrac{1}{2}\, \#\{i:\ v_i = v\} \Bigr) .
```

50 is a change as ordinary as a song's from one beat to the next; 99 is a jolt. A walk's *seam* is the
median of its cuts' $`P_{\mathrm{ref}}(\delta_t)`$, and a setting's the median over its walks.

### 17.10.2 On the seam, not on the score

$`S_q`$ is 0 where a walk carries on in its song, since it compares the walk's future with what would
have followed. $`\delta_t`$ and $`\Delta_t`$ are not 0 while a song plays on unbroken, and that is why
they have a natural scale. The earlier draft applied $`P_{\mathrm{ref}}`$ to "the steps of $`S`$",
which do not compare; it is always computed on $`\delta_t`$ and $`\Delta_t`$. It can also be taken per
block, $`\delta^{(b)}_t`$, to tell which block breaks a walk (sound, groove, key).

### 17.10.3 What was measured, and its limit

| Walk of 90 s | Seam (percentile) |
|---|---|
| Random jumps | 98 |
| Drift | 34 |
| Patchwork | 52 |

The referee tells a good walk from a bad one clearly, but **stops agreeing with the ear** once seams
are song-like: in the 14 decided pairs, the walk with the lower seam was preferred only 5 times. It
serves as a diagnostic and as a floor ("no worse than about 50"), not as an objective to minimise.

### 17.10.4 A check after M34: does a junction score mean the same in every setting?

M34's score divides each block's distances by its median distance between two random beats and
averages the weighted blocks, so a junction reads 0 where the song goes on and 1 as far as two random
beats, whatever the weights. Whether the same number means an equally good join in every setting was
checked against two fixed referees (2026-12-21; development library, "all"; `scratchpad/m34/check_units.py`,
read-only; 80 walks of 60 s per setting from the same starts, planning ahead off, so that each
junction is the one chosen at its cut): (A) 17.10.1's seam on the joined coordinates of the walks before
M34, and (B) a neutral seam, the nine blocks at equal weight, each step divided by its block's median
step within songs, both as percentiles of songs' own steps. $`\rho`$ is Spearman's between the
junction score and the neutral seam over all junctions:

| Setting | Junctions | Score (median) | Seam A | Seam B | $`\rho`$ | Score where seam B is 40–60 |
|---|---|---|---|---|---|---|
| Drift, *Present* | 994 | 0.50 | 36.7 | 46.6 | 0.57 | 0.50 |
| Drift, *Full Spectrum* | 986 | 0.49 | 39.6 | 48.0 | 0.55 | 0.50 |
| Drift, *Present*, look back 1 | 949 | 0.45 | 34.0 | 43.7 | 0.57 | 0.46 |
| Drift, *Present*, look back 8 | 980 | 0.53 | 41.1 | 52.1 | 0.58 | 0.53 |
| Patchwork, *Present* | 1 882 | 0.42 | 51.6 | 60.4 | 0.44 | 0.41 |
| Drift, *Rhythm Lock* | 989 | 0.41 | 65.0 | 77.1 | 0.47 | 0.37 |
| Drift, *Dynamic Pulse* | 1 021 | 0.35 | 71.3 | 78.7 | 0.46 | 0.31 |
| Drift, *Timbral Drift* | 1 015 | 0.32 | 74.1 | 75.8 | 0.45 | 0.29 |
| Drift, *Harmonic Lock* | 986 | 0.32 | 82.5 | 85.1 | 0.10 | 0.32 |

- **Among settings that judge on all the blocks** (*Present*, *Full Spectrum*, other look backs,
  Patchwork) a number means nearly the same join: a seam of 40–60 at a score of 0.41–0.53, and scores
  of 0.4–0.5 at neutral seams of 37–48 (0.5–0.7 at 58–65). The look back moves a score by a few
  hundredths, as it should (more beats compared, a little further apart on average).
- **Settings that judge on a few blocks score lower and join worse overall.** *Harmonic Lock*'s
  median junction of 0.32 is at the 85th percentile of songs' steps on all the blocks; *Present*'s 0.50
  at the 47th. Their score is an honest measure of what they ask for (their own blocks) and says little
  of the rest: under *Harmonic Lock* it hardly tells good joins from rough ones overall ($`\rho`$ 0.10).
  A junction number is therefore comparable *within* a choice of blocks, not *across* choices.
- **The partial presets join roughly overall** (neutral seams 76–85, near *Patchwork*'s jolts or
  beyond, with pieces of 4 s). Their floors (*Rhythm Lock*'s 0.1 of spectrum and harmony, "so the joins
  stay musical") are too light to keep the other blocks in check; whether that is heard as rough or as
  the point of the preset is for the ear.

To compare jumps across settings, the Walks panel could show beside the score a **seam** on a fixed
ruler: the junction's step on the nine blocks at equal weight, as a percentile of songs' own steps
(50: as ordinary as a song's next beat). It costs one lookup per junction (the sorted steps of the
space's songs, about 300 000 numbers, computed with the blocks). The score then says how well a jump
fits what the walk was asked to keep, and the seam how smooth it is overall.

**Built** (2026-12-21) as seam B above (`Blocks.seam`, with mid-rank ties), in the strip's *Seam*
column and the *Now* line; it describes and never chooses. On the development library the reference
holds 295 981 steps (0.3 s, 2.4 MB), a lookup takes 44 µs, two random beats have a median seam of
99.1 and a song skipping one beat one of 71. See [How it works](../how-it-works/walks.md#the-seam).

## 17.11 Idea 9: A Transition's Length by How Percussive the Music Is

*Evidence: measured in part.*

### 17.11.1 What there is (16.9)

Where two songs have a **parallel** passage (the candidate runs alongside what would have played),
the change can be a long crossfade aligned to the beats instead of a cut of 40 ms. A jump after $`q`$
to $`c`$ has a parallel of $`n_\parallel`$ beats when

```math
\lVert \mathbf{x}_{c+k} - \mathbf{x}_{q+1+k} \rVert \le \tau \quad (k = 0, \dots, n_\parallel - 1),
```

one missing beat allowed (a run ends at two misses in a row), with $`\mathbf{x}`$ the joined
coordinates and $`\tau`$ the median step between consecutive beats of a song (1.82 in *all*). In
five walks of 60 s whose jumps were chosen for the longest parallel (pieces of 8–20 s, the two songs'
beat lengths within 15 %), 19 of 20 jumps found a parallel of at least 4 beats (median 7 beats, 3.1 s;
the longest 16 beats, 6.8 s).

The blind pairs came out 2 to 2, **split by the music**: the long crossfade preferred where harmony,
voices and sustained sound carry the music, the cut where drums do (Meshuggah: "smoothing sounds
unnatural"), since two kits sounding together flam and smear (the beats are aligned only on average,
and tracked beat times are not exact to the onset).

### 17.11.2 A rule by the percussive share, and why it fails as it stands

A transition should be long where there is little percussion and a cut where there is much. With
$`p`$ the higher of the two songs' mean percussive share (`p_share`, 0–1) over the parallel, and
$`T_\parallel`$ its duration,

```math
p = \max(\bar p_{\mathrm{out}},\ \bar p_{\mathrm{in}}),
\qquad
f = \mathrm{clip}\left( \frac{p_{\mathrm{hi}} - p}{p_{\mathrm{hi}} - p_{\mathrm{lo}}},\ 0,\ 1 \right),
\qquad
T_{\mathrm{cf}} =
\begin{cases}
f\, T_\parallel & \text{if } f\, n_\parallel \ge 4, \\ 40\ \mathrm{ms} & \text{otherwise,}
\end{cases}
```

$`f = 0`$ a cut, $`f = 1`$ a crossfade over the whole parallel. 16.9 tried exactly this, with
$`p_{\mathrm{lo}} = 0.30`$ and $`p_{\mathrm{hi}} = 0.40`$ (library median 0.22, the rock bands of the
walks 0.24–0.28, Meshuggah 0.42), against long crossfades everywhere, in five more blind pairs: **2 to
2 with a tie**. The share counts how much of the sound is percussive, not whether two drum parts
would clash: Summoning's drum machine under sustained keyboards measures 0.33–0.36 and still wanted the
long blend, while Talking Heads' busy kit at 0.41–0.42 wanted the cut. A cut only above about 0.40,
nothing in between, fits the ten pairs better, untested. Moving the thresholds to percentiles of
`p_share` would not mend this, since the band 0.30–0.40 holds both kinds.

So: **a choice first** (*cut* or *blend*, per walk), which needs no rule; an automatic rule only from
a measure of clashing drums (onset density, or the groove's strength over the parallel, from the
percussive block), compared with the share on the same transitions (E5).

### 17.11.3 A caution

62 % of the parallels of 8 beats at the median step go to the same artist. A walk built on long
crossfades narrows, and needs the guard rails of 16.7: `no_repeat` and perhaps one per artist.

## 17.12 Idea 10: A 3D View of the Space of Decisions

*Evidence: proposed.*

Each candidate at a cut has a **vector of criteria** $`\mathbf{z} \in \mathbb{R}^M_{\ge 0}`$, its
normalised costs (sound, groove, momentum, anchor, tether, palette, key, length; $`M = 8`$). The
origin is the perfect transition. A 3D drawing of it with `pygfx` would serve as a diagnostic.

### 17.12.1 A fixed projection, not centred

With $`Z \in \mathbb{R}^{n \times M}`$ a sample of $`n`$ candidates from the library, the SVD is taken
**without subtracting the mean**,

```math
Z = U \Sigma V^\top, \qquad W = V_{[:,\,1:3]}, \qquad \mathbf{y} = \mathbf{z}\, W ;
```

a centred PCA would move the ideal $`\mathbf{0}`$ away from the origin. Its properties:

- The origin $`(0, 0, 0)`$ is the ideal, always.
- $`\lVert \mathbf{y} \rVert \le \lVert \mathbf{z} \rVert`$ ($`W`$ has orthonormal columns): the
  projection never exaggerates a distance, so the order seen in 3D may differ from the true one. The
  **residual** $`e = \sqrt{\lVert \mathbf{z} \rVert^2 - \lVert \mathbf{y} \rVert^2}`$ can be shown, by
  the point's size for instance, and the share explained,
  $`\sum_{i \le 3} \sigma_i^2 / \sum_i \sigma_i^2`$, in the panel.
- Since $`Z \ge 0`$, $`Z^\top Z`$ has non-negative entries and its first eigenvector can be taken
  non-negative (Perron–Frobenius): the first axis is "a poor join overall". What the other two mean
  is read from the loadings of $`W`$, not assumed beforehand, as the earlier draft did ("PC2 =
  navigation", "PC3 = harmonic stability").
- Projecting costs $`3M = 24`$ products a point.

### 17.12.2 Two views

- **A. A walk's quality over time.** The jumps made, as a 3D line: smooth joins gather near the
  origin, forced modulations or the anchor's turns stand out as long spokes.
- **B. Candidates and the Pareto front.** A cut's $`K = 60`$ candidates round the origin, the Pareto
  front marked. **The front is found in the $`M`$ dimensions**, not in 3D: a point not dominated in 3D
  may be dominated in $`M`$. A candidate $`c`$ is dominated if some $`c'`$ has $`z_{c'} \le z_c`$ in
  every component and strictly in one. This relation does not change under positive weights, so the
  front is the same for every setting of the controls.

### 17.12.3 The controls act on the weighted vector

The earlier draft had the cloud deform in real time as the controls ($`\mu, \kappa, w`$) move. With
the costs **unweighted**, it does not: the cloud stays, only the choice changes. For the effect to
show, the weighted vector $`\tilde{\mathbf{z}} = D_w \mathbf{z}`$, $`D_w = \mathrm{diag}(w)`$, is
projected with the same fixed $`W`$,

```math
\mathbf{y} = \tilde{\mathbf{z}}\, W ;
```

the origin is still the ideal, and the cloud shrinks along the axes of the criteria whose weight
drops. With the sum of 17.4, the sets of equal cost are the hyperplanes
$`\mathbf{1}^\top \tilde{\mathbf{z}} = \text{const}`$ of the $`M`$-dimensional space; their projections
fill the 3D view, so a candidate's cost is not readable from its place and is best shown by colour.

## 17.13 Order of Work and Experiments

### 17.13.1 The order proposed

| Step | What | Why in this order |
|---|---|---|
| 0 | **A separate fix:** pieces too quiet. Today a piece's loudness is matched to the start's only within ±12 dB (`GAIN_LIMITS`), and a quieter passage stays quiet. A cost for landing in passages far below the start, or a wider range of gain | Two listening pairs faulted it; it is independent |
| 1 | **`walk.py` rewritten** with Ideas 1, 2, 3 and 4: separate, normalised costs, steering costs in $`[0, 1]`$, a target length with $`\beta = 0`$, a relative temperature. `RECIPE_VERSION` 2 | All measured, and all change the score at once, so they go together |
| 2 | **The beam** as an option of *Collage* and *Patchwork*, and the presets set by ear | Measured, and favoured by ear for short pieces only |
| 3 | Experiments E1–E5 (below) before Ideas 6, 7 and 9 are built | They have no measure yet |
| 4 | The 3D view | A diagnostic; it changes no result |

[M34](../gui-plan/m34.md) reorders this: E1, E2 and E4, the beam with steering and key, and the
quiet pieces are measured first (its step 0), then steps 0–2 and Idea 6 are built together, Idea 6
as the user's tool with today's score as its *Present* setting; E3's blind pairs give way to the
user's own use of the walks. *Cut* or *blend* as a walk's choice (17.11) needs no experiment and is
left for a small milestone of its own.

### 17.13.2 Experiments

| | Question | Method | Criterion |
|---|---|---|---|
| E1 | What recall does the index per block have, preset by preset? (17.8.3) | 2 000 random cuts; reference: an exact score over a large set of windows per cut (or all, on a sample); the best jump found and the score lost | At least the row $`w = 2 w_\star`$ of 17.3.4 (90 %, and 4.6 % lost at the 90th percentile) |
| E2 | Does $`L_2`$, $`L_3`$ or the convex penalty add anything? (17.9) | The cuts of 16.7, part 2, and 200 walks with the referee of 17.10 | A lower 90th percentile of the seam with no higher median and with the steering still working |
| E3 | Are the presets of 17.8.4 and the beam heard? | 15 blind pairs per comparison, same start and seed, matched in level, as 16.7, part 4 | A clear preference (more than 4 in 5 per comparison) |
| E4 | Does a symmetric window centre the length? (17.5.4) | $`[L/2,\ 3L/2]`$ against $`[L/2,\ 2L]`$, 200 walks | The median near $`L`$ with no rougher seam |
| E5 | Does a measure of clashing drums decide a transition's length where the share does not? (17.11.2) | Onset density and the groove's strength over the parallel, against `p_share`, on the transitions of 16.9; then blind pairs | Summoning and the Ashby and Lemon Twigs pairs long, Meshuggah and Talking Heads cut |

### 17.13.3 Recipes and other scores

With `RECIPE_VERSION` 2, version 1 recipes are converted on reading. A recipe keeps its pieces as
they were, so the conversion only matters for a walk planned on from it (*more*, a re-roll):

| Version 1 option | In version 2 |
|---|---|
| `groove` $`= \gamma`$ | $`w = w_0\, \nu_{\mathrm{grv}} / \nu_{\mathrm{snd}}`$, computed in the recipe's space (17.3.2) |
| `key` $`= \kappa`$ | $`\kappa' = \min(1,\ 6\kappa)`$ (17.4) |
| `pieces`, `every`, `min_piece`, `max_piece` | $`L`$ = the median of the recipe's own pieces |
| `threshold` | ignored, with a note |
| `variety` | the same; the temperature becomes relative (17.6) |

Everything that reads scores changes scale with them, since a score becomes a number of typical
beat distances: the junctions shown in the Walks panel and kept in recipes; journeys, whose route
costs its worst junction plus `TIME_COST` (0.004) a second, an absolute number to be set again in the
new units; the map of joins (`walk_map`), built per look back and ahead and now also per groove
weight, whose caps are quantiles and so follow; and song walks' `POOR`, a ratio, which follows. The
shadow shares `Corpus`, the groove share and `pick` with walks; it can keep the joined coordinates
until it is reworked in turn.

## Appendix A. Corrections

### A.1 To the earlier draft

The section numbers on the left are the draft's.

| Where | Problem | Correction |
|---|---|---|
| §5.5 | $`C_{\mathrm{len}}`$ held $`\beta`$ and $`\tilde S_q`$, and the general formula multiplied by them again ($`\beta^2 \tilde S_q^2`$) | $`\hat C_{\mathrm{len}} \in [0, 1]`$ without $`\beta`$ or $`\tilde S`$ (17.4, 17.5) |
| §5.5 | $`C_{\mathrm{len}}`$ is the same for every candidate of a cut, so it does not discriminate | The choice is among (cut, jump) pairs (17.5.1) |
| Table and §5.4 | $`\kappa \in [0, 6]`$ mixed the strength with the cost's range; $`\kappa = 1`$ weighed up to 6 times more | A key cost in $`[0, 1]`$ (17.4) |
| §3.2 | "8 bands of percussive timbre and 12 of percussive chroma" | Groove (8), percussive timbre, MFCCs (12), and 3 scalars |
| §3.2 | "201 base measures", against 257 columns in §7.1 | 257, and the $`R^2`$ argument dropped (it is in How it works: Walks) |
| Table, §5.1 | Momentum "in the 3D space" | In the full coordinates (the sound's, with separate costs) |
| §3.2 | The *harmony* space described as chroma plus Tonnetz | Chroma only; harmonic change is in the block in *all* |
| §7.3 | "100 % recall" | The recall is measured (17.3.4, 17.8.3) |
| §8.2 | The beam presented as a general improvement, in "under 6 s" | Short pieces only; 6–8.5 s by walk; the ear's verdict (17.7) |
| §4.2 | $`P_{\mathrm{ref}}`$ over distances of $`S`$ | Over the seam, $`\delta_t`$ and $`\Delta_t`$ (17.10) |
| §2.2, §2.3 | $`L_2`$ and TOPSIS as equivalent in strength | Under $`L_2`$ steering weighs 4 times less; TOPSIS set aside (17.9) |
| §6.1, §6.3 | An ideal origin with a centred PCA; the cloud deforming as the controls move | An uncentred projection and the weighted vector (17.12) |
| General | "Bass tantics", mixed languages ("Perspectiva A", "Solución 2") and a doubled backslash in `\\text` in the cell of $`S^{\mathrm{groove}}`$ | Corrected |

### A.2 On checking against the code (2026-12-21)

| Where | Problem | Correction |
|---|---|---|
| 17.2.1 | $`h_{-i}`$ as "the beat played $`i`$ beats before $`q`$" | The $`i`$-th last beat played: $`h_{-1} = q`$ (`Corpus.junction`) |
| 17.2.2 | The beats available, and the edge cases, left unsaid | $`b'`$ counts the beats played; a candidate at its song's start compares its own beat with $`q`$; with no beat ahead the look back is at least 1 |
| 17.2.4, 17.4 | "Almost all [costs] run from 0 to 1, but the key's reaches 6" | The anchor's term reaches 2 as well (anchor plus tether under $`\alpha`$); kept, and said |
| 17.2.4 | Five options set the pieces | Six, counting `pieces` (fixed or adaptive) |
| 17.3.2 | $`w_\star`$ "equivalent" to today's score | The nearest separate-cost score; today's adds the parts in quadrature |
| 17.3.4 | The table's $`w`$ read as the normalised weight of 17.3.1 | It is in multiples of the present weighting, $`w_\star`$; the rule "sound alone for $`w \le 1`$" becomes $`w \le w_\star`$ |
| 17.4 | $`\sigma_{\mathcal{A}}`$ for the anchor's scale | $`\delta_{\mathcal{A}}`$, a median distance, not a standard deviation |
| 17.4 | The conversion $`\kappa' = \min(1, 6\kappa)`$ given without its effect | Any $`\kappa > 1/6`$ (the DJ preset's 1) becomes up to six times weaker a step; the preset to be set again by ear |
| 17.7 | $`K`$ for both the candidates and the horizon, $`b`$ for both the look back and the branching, $`J`$ for both the look back term and a pair's cost | Horizon $`H`$, branching $`m`$, a pair's cost $`E(q, c)`$ |
| 17.7.4 | Which beam was heard left unsaid; the third comparison missing | $`H = 3`$, $`\beta_s = 0.3`$; the look back comparison added |
| 17.7.5 | "Collage, Patchwork (seams 40–71)" | Patchwork's seams; Collage untested |
| 17.9.1 | "An $`L_p`$ norm with $`p > 1`$, or Chebyshev, can reach them" | Weighted Chebyshev reaches every Pareto-optimal point; $`L_p`$ some unsupported ones |
| 17.9.3, 17.10.1, 17.11 | $`\gamma`$ for both the groove share and the penalty's curvature; $`w`$ for both the groove weight and the referee's window; $`s`$ for both a piece's first beat and the percussive share; $`\rho`$ for both Spearman's coefficient and the library medians; $`L_\parallel`$ beside the target $`L`$ | $`\eta`$, $`n`$, $`p`$, $`\nu`$ and $`n_\parallel`$ |
| 17.11.2 | The thresholds 0.30 and 0.40 "with no measure behind them", to be calibrated by percentiles | 16.9 tried them: 2 to 2; the share does not tell a busy kit from a drum machine under sustained sound. A choice of *cut* or *blend* first; a rule only from a measure of clashing drums (E5 rewritten). The spike's cut where $`f\,n_\parallel < 4`$ beats added to the formula |
| 17.12.3 | "The curves of equal cost are planes" in the view | They are hyperplanes in $`M`$ dimensions; their projections fill the view, so cost is best shown by colour |
| 17.13.3 | Nothing on other users of the score's scale | Junctions shown and kept, journeys' `TIME_COST`, the map of joins and the shadow |
| Throughout | Timings without their machine | Planning times are on one core of the development PC (Intel Core i5-14600K), as in 16.7 |

## Appendix B. What Was Left Out as Known

- The catalogue of the 24 measures with their formulas (only the table of blocks in 17.8.1 is kept).
- The "orthogonality test" with $`R^2 = 0.10`$ (in How it works: Walks, *The groove*); it justifies a
  groove term, not its separation.
- The description of song walks and their trimming cost of 1 % (`TRIM_COST`), documented in How it
  works: Walks.
- The key tracking (Krumhansl–Kessler profiles with a Viterbi HMM), in `analysis/keys.py`.
- References the text no longer uses.

The references (Hunt & Black 1996; Schwarz 2007; Miettinen 1999; Hwang & Yoon 1981) are in
[18. References](references.md).

---

← [16. Tuning walks: the options as an optimisation](walk-tuning.md) · [Contents](index.md) · [18. References](references.md) →
