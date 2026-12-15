[How it works](index.md) › Sound states

# Sound states

`embedding/model.py`. The non-silent segments are grouped into a vocabulary of **K states**
(default 64), using all the space's components. States are numbered by population (state 0 is the most
common sound). Three models (k-means unless chosen otherwise):

Standard spaces fitted automatically (when first created) cap K by the selection's size: at most one state per 50
non-silent segments, at least 8 (`n_states_used` in the space's description). A few songs thus
get a vocabulary they can fill, instead of 64 states for 1,500 beats.

**k-means** (mini-batch). Each state is a centre; each segment belongs to the nearest one. Fast,
but beat-to-beat noise makes timelines flicker between neighbouring states.

**Gaussian mixture.** Each state is a Gaussian with its own full covariance (an ellipsoid of any
shape and orientation), fitted by expectation–maximisation on a sample of up to 200 000 segments.
Each segment gets the most probable state and that probability, the **confidence**.
**Suggest…** fits mixtures of 8 to 128 states on 30 000 segments and proposes the size with the
lowest BIC (Bayesian information criterion: fit quality penalised by the number of parameters),
on the space as the dialog sets it: the saved one if it matches, else one built for the purpose
(`Project.preview_space`: the fit's model and coordinates, nothing saved).

**Sticky hidden Markov model.** Music stays in a sound for a while, so the state of a beat depends
on its neighbours. The model:

- *emissions*: the Gaussian mixture above (how well each state explains each segment);
- *transitions*: from one beat to the next, stay in the same state with probability
  **p_stay** (default 0.9), else move to any other state with probability (1 − p_stay)/(K − 1).

The most probable state sequence is found with the **Viterbi** algorithm, separately for every run
of consecutive non-silent segments, and the **confidence** of each segment is the posterior
probability of its state from the **forward–backward** algorithm. Because all "move" transitions
are equal, each step costs O(K) instead of O(K²) (`embedding/_sticky.py`, compiled with numba).
On the development library it cut state changes about threefold compared with k-means. Raising
p_stay gives longer, steadier states.

Transition probabilities between different states are then counted from the decoded timelines.

## Context spaces

`embedding/context.py`. A space of the same segments as another space with states (its *source*),
in the same order, so it mixes with it on the display axes. Each segment is described by **the
share of each of the source's states among the audible segments within ±w segments of it** in the
same song (w = 8 by default, 2–32), each weighted by its duration, square-rooted (so Euclidean
distance is the Hellinger distance between two shares, as for [song summaries](songs-as-points.md)), then reduced
by a **PCA** to 16 components (fitted on up to 200 000 audible segments). A segment whose window
holds no audible segment sits at the centre; silent segments keep the source's silence flag, and
get the context of the audible segments around them.

A segment's place then says **what passage it is in**, not only how it sounds: paths are smooth
(the step from one beat to the next is about a sixth of the sound space's), a song wanders from
region to region, and passages that use the same states meet across songs. Its own states, fitted
as for any space, are *kinds of passage*. Components are labelled by their strongest states
("states 12, 40").

Measured on 96 songs (40 099 segments; "all" space, 64 k-means states), with the 10 nearest
neighbours of 2 000 segments, leaving out those of the same song within ±16 segments:

| ±8 segments unless said | Neighbours from the same song | Step (median, over the median distance) |
|---|---|---|
| The sound space itself | 33 % | 0.52 |
| Context, ±4 | 32 % | 0.15 |
| **Context** | **48 %** | **0.09** |
| Context, ±16 | 60 % | 0.05 |
| Soft state shares (Gaussian on the distance to each centre) | 60–64 % | 0.07 |
| Moving mean of the sound coordinates | 80 % | 0.07 |

A moving mean of the sound gives each song its own average and isolates it; hard shares let windows
meet wherever songs use the same states. With 64 sparse shares the first three components carry
little of the variance, so a [3D layout](spaces.md#3d-layouts) shows a context space better than its PCA: sections
become places, and a song alternating two sections jumps between two places.

A context space has **no model**: nothing places a new song's frames in it, so per-frame views
(the Meters' components, Timelines per frame) use its values per beat. Its description records its
source, window and a **signature of the source's states**; when the source is refitted the
signature no longer matches, and *Update library* refits the context space after its source.
Computing it takes under a second, also for a million segments.

---

← [Spaces, axes and layouts](spaces.md) · [Contents](index.md) · [Inside one song](inside-one-song.md) →
