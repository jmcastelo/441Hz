[How it works](index.md) › Sound states

# Sound states

A space places every beat of the library at a point among many dimensions (16 components by
default). That is precise, but hard to talk about: no two beats are ever at exactly the same
point, so "this song keeps coming back to the same sound" cannot be said directly. **Sound states**
make the space discrete. The library's beats are grouped into a vocabulary of *K* typical sounds
(64 by default), and every beat is labelled with the state it belongs to. A song then becomes a
sequence of labels, such as 3 3 3 17 17 3 …, which can be counted, compared and drawn as a timeline.
Two songs made of the same states sound alike in the sense of the space, even if their beats
never meet exactly.

The grouping is done in `embedding/states.py` (`fit_states`). It uses all the space's components,
not only the three shown in a 3D view, and it leaves out the silent segments (see
[Silence](analysis.md#silence)), which get no state (−1). Once fitted, the states are renumbered
by how many beats they hold, so state 0 is the most common sound of the selection, state 1 the next,
and so on. The numbers carry no other meaning: state 5 is not "between" states 4 and 6. When songs are added later, the
states [keep their numbers](#songs-that-come-and-go), so the order by frequency then holds only roughly.

**How many states.** 64 states suit a large library. A small selection, though, cannot fill such a
vocabulary: with 1 500 beats, 64 states would leave many of them with a handful of beats each, and
the labels would say more about chance than about the music. Standard spaces fitted
automatically, when a selection is first prepared, therefore cap *K* by the selection's size: at
most one state per 50 non-silent segments, and at least 8. The number actually used is recorded
as `n_states_used` in the space's description. Spaces fitted by hand use the number set in the
Fit dialog.

## Three ways to form the states

The Fit dialog offers three models. They differ in what a state is and in whether a beat's
neighbours in time have a say in its label. k-means is used unless another is chosen.

### k-means

The simplest model: each state is a **centre**, a point in the space, and each beat belongs to the
nearest centre. Write $`\mathbf{x}_i \in \mathbb{R}^d`$ for the coordinates of beat $`i`$ (its
$`d`$ components), $`\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_K`$ for the centres and $`z_i`$
for the state of beat $`i`$. k-means (Lloyd 1982) places the centres so as to make the beats as
close as possible to their own centre, minimising the within-state sum of squared distances

```math
J = \sum_{i} \lVert \mathbf{x}_i - \boldsymbol{\mu}_{z_i} \rVert^2,
\qquad z_i = \arg\min_k \lVert \mathbf{x}_i - \boldsymbol{\mu}_k \rVert .
```

The classic algorithm alternates two steps until nothing changes: assign every beat to its nearest
centre, then move every centre to the mean of its beats. Each step can only lower $`J`$, so it
converges, though to a local minimum that depends on the starting centres (chosen by k-means++,
Arthur & Vassilvitskii 2007). The fit used here is **mini-batch k-means** (scikit-learn's
`MiniBatchKMeans`; Sculley 2010): instead of passing over every beat at each step, it moves the
centres using random batches of 4 096 beats, each centre by a step that shrinks as it gathers more
beats, which makes it fast enough for a million beats. It is started three times, and the best
result kept.

k-means is fast and its states are easy to read, but it judges every beat on its own. Music
rarely changes its sound from one beat to the next, yet a beat lying near the border between
two states may fall on either side of it, so a song's timeline can **flicker** between neighbouring
states where a listener would hear one continuous passage.

### Gaussian mixture

Here each state is a **Gaussian distribution**: a centre plus a covariance matrix, which describes
how the state's beats spread around their centre. The covariance is *full*, so a state can be an
ellipsoid of any shape and orientation: long and thin along one direction, for example, where
k-means can only form roughly round regions. The mixture is fitted by
**expectation–maximisation** (EM; Dempster, Laird & Rubin 1977) on a random sample of up to
200 000 non-silent segments, and then applied to all of them. The model says that a beat's
coordinates are drawn by first picking a state $`k`$ with probability $`\pi_k`$ (the state's
weight), then a point from that state's Gaussian:

```math
p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k),
\qquad
\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}, \boldsymbol{\Sigma}) =
\frac{\exp\!\left(-\tfrac12 (\mathbf{x}-\boldsymbol{\mu})^{\top} \boldsymbol{\Sigma}^{-1} (\mathbf{x}-\boldsymbol{\mu})\right)}
{\sqrt{(2\pi)^d \det \boldsymbol{\Sigma}}} .
```

EM alternates two steps. The *E-step* computes, for every beat, the probability that each state
produced it (its *responsibility*); the *M-step* re-estimates each state's weight, mean and
covariance as averages over the beats, weighted by those responsibilities. Each round cannot
lower the likelihood of the beats, and the fit stops when it no longer improves (or after 200
rounds). A small constant, 10⁻⁴, is added to the covariances' diagonals so that no state collapses
onto a few nearly identical beats, which would make its covariance singular.

Because the model is probabilistic, it gives each beat not only its most probable state but also
**how probable** that state is, by Bayes' rule:

```math
P(z_i = k \mid \mathbf{x}_i) =
\frac{\pi_k \, \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}
{\sum_{j} \pi_j \, \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)} .
```

The beat takes the state with the highest probability, and that probability is the beat's
**confidence**: close to 1 when the beat lies well inside one state, lower when two or more states
could explain it. The 3D view can colour
beats by it, and the Meters show it for the playing beat.

**Choosing the number of states (Suggest…).** For the Gaussian mixture the number of states can
be judged by the **Bayesian information criterion** (BIC; Schwarz 1978). More states always fit the
beats better, so the fit alone would always ask for more; the BIC weighs the quality of the fit
(the likelihood of the beats under the mixture) against the number of parameters it needs:

```math
\mathrm{BIC} = p \ln n - 2 \ln \hat L,
```

where $`n`$ is the number of beats, $`\hat L`$ the maximised likelihood and $`p`$ the number of
free parameters. For $`K`$ full-covariance Gaussians in $`d`$ dimensions,

```math
p = \underbrace{(K - 1)}_{\text{weights}} + \underbrace{K d}_{\text{means}}
  + \underbrace{K \tfrac{d(d+1)}{2}}_{\text{covariances}},
```

which for 16 components is 153 parameters a state (1 + 16 + 136), so every added state must explain the beats
markedly better to be worth it. Lower BIC is better. *Suggest…* fits mixtures of 8 to 128 states on a sample of
30 000 segments and proposes the size with the lowest BIC. It works on the space as the dialog
currently sets it: the saved space if the settings match it, otherwise a space computed for the
purpose and not saved (`Project.preview_space`).

### Sticky hidden Markov model

The third model addresses the flicker directly. A **hidden Markov model** (HMM; Rabiner 1989)
treats a song as a sequence of hidden states, one per beat, which we do not observe; what we observe
is each beat's sound. It has two ingredients:

- **Emissions**: how likely each state is to produce a given sound. These are the Gaussians of
  the mixture above, fitted in the same way.
- **Transitions**: how likely the song is to move from one state to another between consecutive
  beats. Here they are fixed rather than learnt, and *sticky* (Fox et al. 2011): a beat stays in
  the state of the beat before with probability **p_stay** (0.9 by default), and otherwise moves to
  any of the other *K* − 1 states with equal probability, (1 − p_stay)/(*K* − 1) each.

With these transitions, changing state has a cost: a beat is relabelled only when its sound
fits another state clearly better, or when several beats in a row do. Isolated ambiguous beats
keep the label of their surroundings.

In symbols: the run of beats $`1, \dots, T`$ has sounds $`\mathbf{x}_1, \dots, \mathbf{x}_T`$ and
hidden states $`z_1, \dots, z_T`$. The emission term of beat $`t`$ in state $`k`$ is
$`e_t(k) = \pi_k \, \mathcal{N}(\mathbf{x}_t \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)`$, the transition
probabilities are

```math
a_{jk} = P(z_t = k \mid z_{t-1} = j) =
\begin{cases} p_{\text{stay}} & k = j, \\[2pt] \dfrac{1 - p_{\text{stay}}}{K - 1} & k \ne j, \end{cases}
```

and the first beat may be in any state, with probability $`1/K`$ each.

Two classic algorithms read the model. The **Viterbi** algorithm (Viterbi 1967) finds the single
most probable sequence of states for the run. It works forward, keeping for every state $`k`$ the
log-probability $`\delta_t(k)`$ of the best sequence that ends in $`k`$ at beat $`t`$,

```math
\delta_1(k) = \ln e_1(k) - \ln K, \qquad
\delta_t(k) = \ln e_t(k) + \max_j \bigl[\delta_{t-1}(j) + \ln a_{jk}\bigr],
```

remembers which $`j`$ achieved each maximum, and at the end traces the best sequence back from the
best final state. The **forward–backward** algorithm computes instead, for every beat, the
probability of each state given the *whole* run, before and after it. The forward variable
$`\alpha_t(k)`$ is the probability of the sounds up to $`t`$ with $`z_t = k`$, the backward variable
$`\beta_t(k)`$ that of the sounds after $`t`$ given $`z_t = k`$:

```math
\alpha_t(k) = e_t(k) \sum_j \alpha_{t-1}(j)\, a_{jk}, \qquad
\beta_t(j) = \sum_k a_{jk}\, e_{t+1}(k)\, \beta_{t+1}(k), \qquad
P(z_t = k \mid \mathbf{x}_{1:T}) = \frac{\alpha_t(k)\,\beta_t(k)}{\sum_j \alpha_t(j)\,\beta_t(j)} .
```

The posterior probability of the state Viterbi chose is the beat's **confidence**. (Everything is
computed with logarithms, sums becoming log-sum-exp, so that products of many small probabilities do
not underflow.) Both are run separately on every run of consecutive non-silent segments within a song, so a
silence, or the end of a song, breaks the chain.

In general both algorithms cost $`O(K^2)`$ operations per beat, since every state can be reached
from every other. Because all the "move" transitions are equal here, the inner maximum (or sum)
splits into staying and moving:

```math
\max_j \bigl[\delta_{t-1}(j) + \ln a_{jk}\bigr] =
\max\Bigl( \delta_{t-1}(k) + \ln p_{\text{stay}},\;
\max_{j \ne k} \delta_{t-1}(j) + \ln \tfrac{1 - p_{\text{stay}}}{K - 1} \Bigr),
```

and $`\max_{j \ne k}`$ is the overall best unless $`k`$ itself is the best, in which case it is the
second best. Both are found once per beat. For forward–backward, likewise,
$`\sum_{j \ne k} \alpha_{t-1}(j)`$ is the total minus $`\alpha_{t-1}(k)`$. Each step then costs $`O(K)`$. The kernels are compiled with numba
(`embedding/_sticky.py`). On the development library, the sticky model cut the number of state
changes about threefold compared with k-means. Raising p_stay makes states longer and steadier;
lowering it brings the model closer to the mixture alone.

Once the songs are decoded, the probabilities of moving between *different* states are counted
from the timelines (how often state *i* is followed by state *j*), for the views that show which
states follow which. Note that the model is not trained as a full HMM (there is no Baum–Welch
re-estimation): the emissions come from the mixture and the transitions are set by p_stay.

## Colours and order

Every view draws a state in one colour, so the palette decides what a timeline or a cloud of points
shows at a glance. Two palettes are offered (`analysis/state_colors.py`; View › State colours).

**Distinct.** State $`s`$ has hue $`0.618\,s \bmod 1`$ (golden-angle steps round the colour wheel),
saturation 0.75 and lightness 0.62 or 0.48 in turn, so that states numbered next to each other
differ. The colours are unrelated to the sound: the Spearman correlation $`\rho`$ between the
distance of two states' centres and the CIELAB distance $`\Delta E`$ of their colours is 0.00.

**By sound** (the default). The colours are placed as the states lie. With $`u_{s,1}, u_{s,2},
u_{s,3}`$ the first three principal components of the space's state centres, each divided by its
95th percentile in absolute value, state $`s`$ has the CIELAB colour

```math
L^* = 58 + 26\,\mathrm{clip}(u_{s,3}, -1, 1), \qquad a^* = 80\,u_{s,1}, \qquad b^* = 80\,u_{s,2},
```

converted to sRGB and clipped (`SOUND_L`, `SOUND_AB`). Colour families then mark regions of the space,
and a song that keeps to one region is drawn in shades of one family.

The cost is contrast, and with many states neither palette keeps every pair apart. Over the
development library's nine spaces with states (32–96 states each; 2026-12-21):

| Palette | $`\rho`$ | Median $`\Delta E`$, all pairs | Each state's least $`\Delta E`$ (median) | Pairs under $`\Delta E`$ 10 |
|---|---|---|---|---|
| Distinct | −0.04–0.02 | 96 | 6.4 | 1.8 % |
| By sound, $`L^* = 62 \pm 18`$, $`a^*, b^*`$ ±48 (the Tapestry's before) | 0.54–0.92 | 42 | 8.1 | 2.4 % |
| **By sound**, $`L^* = 58 \pm 26`$, $`a^*, b^*`$ ±80 | 0.45–0.88 | 62 | 10.6 | 1.3 % |
| Hue from the angle of $`(u_1, u_2)`$, full chroma | 0.29–0.62 | 78 | 4.9 | 4 % |
| Hues along a path through the states | 0.21–0.61 | 80 | 6 | 3 % |

$`\Delta E \approx 2`$ is a just visible difference, 10 a clear one. The distinct palette's nearest
pairs are no further apart than the palette by sound's: 64 golden-angle steps already crowd the
wheel. The wider palette by sound clips almost nothing and keeps the nearest pairs furthest apart.
What it gives up is the confetti: exact repeats of one state stand out less in a song that stays
among alike states, which is what *Distinct* is for.

**Order by sound.** Lists of states (the States panel) can put alike states side by side
(`sound_order`): a path through the states' colours by sound in CIELAB, from the darkest, each step
to the nearest state not yet visited, then shortened by 2-opt (reversing a stretch of the path where
that shortens it). Three dimensions do not fold onto a line without jumps: on the development
library a step along the path has a median $`\Delta E`$ of 12–16, the largest 31–66. It takes 1–2 ms for 96
states.

## Songs that come and go

`embedding/states.py` (`assign_states`, `carry_states`). A vocabulary of sounds is of use only as long as it lasts. If state 12 is
a distorted guitar today and a piano tomorrow, neither its number nor its colour can be learnt. Yet that is what happens if the
states are fitted anew whenever songs are added. Two k-means fits on the same beats, with another random start, agree by an adjusted Rand index
(Hubert & Arabie 1985) of 0.24 in *timbre*, 0.29 in *spectrum* and 0.33 in *all*, where 1 means the same groups and 0 no more than chance. Music has
few sharp borders between its sounds, so there are many ways of cutting it into 64 that are equally good. It would not help to
look afterwards for the new state that resembles each old one the most, because the groups themselves are others.

**A song that is placed** in a space gets the states as they are. With k-means that is the nearest centre, and with a mixture the most probable
Gaussian, by the formulas above. With the hidden Markov model, each run of its beats is decoded with them. The space
keeps for this the weights $`\pi_k`$ and the covariances $`\boldsymbol\Sigma_k`$ besides the centres.

**When a space is fitted again** after an update, its states go on from those it had. The new fit may have turned the axes, so the old
centres are of no use as numbers. But most beats were there before, and they are known by their song and their place in it. Let $`z_i`$ be the state that
beat $`i`$ had, and $`\mathbf{x}'_i`$ its coordinates now. Then each state is put where its beats are now:

```math
\boldsymbol{\mu}'_k = \frac{1}{n_k} \sum_{i \,:\, z_i = k} \mathbf{x}'_i ,
```

with $`n_k`$ the number of beats that had state $`k`$. All beats, old and new, then go to their nearest centre. For new songs this may not be
enough, if they bring sounds that were not there. So the centres go on moving by the two steps of k-means
[above](#k-means), as long as that serves the new songs. With $`N`$ the set of their beats, and $`D_t`$ their mean squared distance to their
centres after $`t`$ steps,

```math
D_t = \frac{1}{|N|} \sum_{i \in N} \lVert \mathbf{x}'_i - \boldsymbol{\mu}'_{z_i} \rVert^2 ,
```

they stop when $`D_{t+1} > 0.99\, D_t`$, that is when another step would bring the new songs less than 1 % nearer (or after 20 steps). Without new
songs there is no step at all. A state whose songs have all gone is free, and goes to the beat that is farthest from any other centre.

A mixture goes on in the same way: the weight, the centre and the covariance of each state are those of the beats that had it, and if there are new
songs, one round of expectation–maximisation follows. A state with too few beats to have a shape of its own (at most twice as many as there
are dimensions) starts with the shape that the others have on average.

**What it costs and gains.** Songs were left out (a single one, a tenth of the artists, or all the metal), the space was fitted, and then they
were added and it was fitted again. The distances are the mean squared ones to the centres, as shares of what a fit from nothing gives, over
the spaces *all*, *timbre* and *spectrum*:

| | Beats that keep their state | Distance, all beats | Distance, new songs |
|---|---|---|---|
| **The states where their beats are, no step** | **92–96 %** | 1.00–1.01 | 0.98–1.36 |
| 1 step | 87–92 % | 1.00–1.01 | 0.98–1.28 |
| 5 steps | 74–83 % | 0.99–1.00 | 0.97–1.15 |
| 10 steps | 67–76 % | 0.99 | 0.97–1.06 |
| 100 steps | 48–58 % | 0.98–0.99 | 0.97–1.03 |
| Mini-batch k-means from there | 73–81 % | 0.99–1.00 | 0.97–1.11 |

For the beats as a whole, the states carried over are as tight as new ones, and each step gives a little more order for many beats that change
hands. For new songs it depends. Those of a tenth of the artists are served nearly as well without any step (1.03 in *all*), but
metal in a space that had none is not (1.36 in *spectrum*). That is why the steps are counted by what they do for the
new songs. When 30 songs from all over the library were added to the other 650, 95 to 97 % of the beats kept their state in each of the eight spaces.

This is the balance that Chakrabarti, Kumar & Tomkins (2006) call *evolutionary clustering*: groups that suit the data of today, but do not leave
those of yesterday without a reason. Their method weighs the two with one number. Here the reason has to come from the new songs.

Mixtures keep the state of 83–88 % of the beats, and 78–82 % after the one round, with a likelihood as good as that of a new fit.

Only *Refit all spaces*, or a fit by hand, starts from nothing.

## Context spaces

A sound state describes one beat. Often, though, what matters is the **passage** a beat belongs
to: a verse, a solo, a quiet bridge. Two beats can sound alike while belonging to very different
passages, and a passage is made of many beats that do not all sound alike. A **context space**
(`embedding/context.py`) describes each beat by its surroundings instead of by its own sound.

**Construction.** A context space is built from another space that has states, its *source*. For
each segment, the program looks at the audible segments of the same song within ±*w* segments of
it (*w* = 8 by default, from 2 to 32), and computes **the share of each of the source's states**
among them, each segment weighted by its duration. Writing $`W_i`$ for the audible segments of
the song within ±*w* of segment $`i`$, $`\tau_j`$ for the duration of segment $`j`$ and $`z_j`$ for its
state in the source, the share of state $`k`$ is

```math
s_{ik} = \frac{\sum_{j \in W_i} \tau_j \, [z_j = k]}{\sum_{j \in W_i} \tau_j},
\qquad \sum_k s_{ik} = 1,
```

where $`[z_j = k]`$ is 1 when segment $`j`$ is in state $`k`$ and 0 otherwise. (The sums over each
window are computed for a whole song at once from cumulative sums, which is why a context space
takes about a second of one processor core for a million segments.) A beat in the middle of a chorus is thus described by something like "40 %
state 3, 35 % state 12, 25 % state 7", the mixture of sounds around it.

These shares are then **square-rooted**. The reason is the distance it gives: for two
distributions $`p`$ and $`q`$ over the states, the **Hellinger distance** (Hellinger 1909) is

```math
H(p, q) = \frac{1}{\sqrt 2} \sqrt{\sum_k \bigl(\sqrt{p_k} - \sqrt{q_k}\bigr)^2}
        = \frac{1}{\sqrt 2} \bigl\lVert \sqrt{p} - \sqrt{q} \bigr\rVert ,
```

so the ordinary Euclidean distance between the square-rooted shares is the Hellinger distance, up to
the factor $`\sqrt 2`$, and every tool that works with Euclidean distances (PCA, nearest neighbours,
layouts, states) then measures how different two mixtures of states are. Compared with the plain
Euclidean distance between shares, it gives more weight to differences in small shares (a state at
1 % against 0 % matters more than one at 41 % against 40 %), and it is bounded: $`0 \le H \le 1`$,
with 1 for two windows that share no state at all. The same distance is used for the
[song summaries](songs-as-points.md).
Finally, a **PCA** reduces the *K* square-rooted shares to 16 components, fitted on up to 200 000
audible segments, as for a sound space.

A segment whose window holds no audible segment is placed at the centre. Silent segments keep the
source's silence flag, but receive the context of the audible segments around them, so a pause
within a passage sits with that passage. The context space contains the same segments as its source,
in the same order, so the two can be combined on the display axes (context on one axis, a sound
measure on another, for instance).

**What it shows.** A segment's place now says **what passage it is in**, not only how it sounds.
Paths become smooth: the step from one beat to the next is about a sixth of the step in the sound
space. A song wanders from region to region, one region per kind of passage, and passages that use
the same states meet across songs. The context space can have its own states, fitted as for any
space; these are then *kinds of passage* rather than kinds of sound. Its components are labelled by
the source states that weigh most in them ("states 12, 40").

**Why hard shares.** Other ways of describing a beat's surroundings were tried before this one was
chosen. They were measured on 96 songs (40 099 segments; the "all" space with 64 k-means states),
taking the 10 nearest neighbours of 2 000 segments and leaving out the neighbours from the same song
within ±16 segments, which would trivially be near:

| ±8 segments unless said | Neighbours from the same song | Step (median, over the median distance) |
|---|---|---|
| The sound space itself | 33 % | 0.52 |
| Context, ±4 | 32 % | 0.15 |
| **Context** | **48 %** | **0.09** |
| Context, ±16 | 60 % | 0.05 |
| Soft state shares (Gaussian on the distance to each centre) | 60–64 % | 0.07 |
| Moving mean of the sound coordinates | 80 % | 0.07 |

The first column says how much each representation isolates songs from one another; the second, how
smooth paths are. A moving mean of the sound is just as smooth, but it gives each song its own
average sound, so a song's beats end up near one another and far from other songs (80 % of
neighbours from the same song). Hard state shares are almost as smooth while letting windows of
different songs meet wherever those songs use the same states. A wider window smooths more but
isolates songs more; ±8 is the compromise.

**Viewing it.** With 64 sparse shares, the first three components carry little of the variance, so a
plain PCA view shows a context space poorly. A [3D layout](spaces.md#3d-layouts) shows it better:
sections become places, and a song alternating between two sections jumps back and forth between
two places.

**Limits and upkeep.** A context space can place other beats only if their states in the source are known, and those of the beats
around them. A single frame of the sound has neither, so
per-frame views (the Meters' components, Timelines
per frame) show its values per beat. [New songs](spaces.md#songs-that-come-later) can be placed in it, once they are in the source: by its mean and its
axes, which are saved like those of any space. With a tenth of the songs left out, those placed find their
nearest beats as well as after a new fit (by the shares themselves, 0.32 of them against 0.33). Its description records its source, its window and a
**signature of the source's states**. When the source is refitted, its states change, the signature
no longer matches, and *Update library* refits the context space after its source. Computing a
context space takes about a second of one core for a million segments (see
[Cost](storage-and-cost.md#cost)).

---

← [Spaces, axes and layouts](spaces.md) · [Contents](index.md) · [Inside one song](inside-one-song.md) →
