[New ideas](index.md) › 10. Beats in a Space of Sound States

# 10. Beats in a Space of Sound States

## 10.1 The Idea
Every non-silent beat has a sound state. Describing each beat by its relation to the $`K`$ states (32 or 64) gives another space of the same beats, to project by PCA or UMAP into the 3D view. What it shows depends on the description chosen; four are possible.

## 10.2 Representations
1. **One-hot**: each beat is the indicator of its state. Every beat of a state falls on one point: the view shows $`K`$ points, which is the existing State map. Nothing new.
2. **Posteriors**: each beat is the vector of its state probabilities (GMM or HMM). Beats near a boundary lie between their states, along threads joining the states the model confuses: a picture of how ambiguous the vocabulary is. Most beats are nearly certain, so they gather at the $`K`$ corners.
3. **Context**: each beat is the share of each state among the beats around it (a window of ±8 beats, say, weighted by duration), square-rooted so Euclidean distance is the Hellinger distance (as the Map does for songs). A beat's place then reflects its passage, not only its own sound: paths become smooth and structural, a verse staying in one region and a chorus moving to another. It is the section space of §2 as a moving window, at beat resolution.
4. **Transitions**: the states are laid out from the transition matrix (a spectral or diffusion embedding of the $`K`$-node graph of state changes), and each beat placed at its state's place (spread a little by its posterior or its offset). Closeness then means "tends to follow" rather than "sounds alike": a map of how the music moves rather than of what it sounds like.

## 10.3 Integration
Each representation can be built as a new `Embedding` whose rows are the same beats in the same order (`Embedding.aligned_with`), with new coordinates. All the machinery then works on it: display axes (mixing components of spaces with the same rows is already allowed), PCA and UMAP for display, colouring, the State map, even states fitted on these states. Silent beats keep their place in time but have no state: they take the context of their neighbours (context), or none.

> **Assessment** (before the spike below, which kept the context and dropped the transitions).
> - **Context: do.** Needs only the saved states; a sliding sum over each song's rows, then PCA (and UMAP if wanted). The window length is its one setting.
> - **Transitions: do.** Needs only the saved states and the transition counts (`analysis/states.py`); the embedding of a 64-node graph is trivial. The most different view in the program; a design question is how to spread the beats of one state.
> - **Posteriors: later.** Today only the probability of the assigned state is saved (`state_confidence`), and neither the full posteriors nor the fitted GMM is kept, so `fit_states` would have to save them: $`N \times K`$ numbers, about 38 MB for 150 000 beats and 64 states in float32. Meaningful only for GMM and HMM states.
> - **One-hot: no** (the State map).
>
> The context and posterior spaces cluster by nature, and §9.4 is close to a state-based view: the two sections answer the same wish from two sides.
>
> **Spike** (*Lemon Twigs*, 96 songs, 40 237 beats, the "all" space and its 64 k-means states; in memory). Neighbours are the 10 nearest of 2 000 beats, leaving out the beats of the same song within ±2w (in a smoothed space the nearest beats are otherwise just the ones before and after); *step* is the median distance between consecutive beats over the median distance between any two beats.
>
> | Space (±8 beats unless said) | Neighbours from the same song | Neighbours in the same state | Step |
> |---|---|---|---|
> | Sound space ("all"), same exclusion | 33 % | 68 % | 0.52 |
> | Context: state shares, Hellinger, ±4 | 32 % | 27 % | 0.15 |
> | Context: state shares, Hellinger | 48 % | 20 % | 0.09 |
> | Context: state shares, Hellinger, ±16 | 60 % | 16 % | 0.05 |
> | Context: soft state shares (Gaussian on the distance to each centre) | 60–64 % | 19–20 % | 0.07 |
> | Moving mean of the sound coordinates | 80 % | 21 % | 0.07 |
>
> - **Context: do, as designed.** Hard state shares, square-rooted (Hellinger), are the best of the three: windows meet across songs where songs use the same states. A moving mean of the sound gives each song its own average and isolates it; soft shares lie between. ±4 to ±8 beats keeps songs mixed; from ±16 each passage becomes its own strand. Paths are 6 times smoother than in the sound space, and in its PCA a song wanders from region to region. In UMAP and densMAP its passages become separate places and a song jumps between them, so a song that alternates two sections jumps back and forth: the structure, drawn as jumps. Its first three components carry only 13–17 % of the variance (64 sparse shares), so layouts matter more here than in a sound space. Computing it takes a fraction of a second.
> - **Transitions: no.** On the k-means states 74 % of runs last one beat, and the transition counts follow sound similarity (Spearman ρ 0.78 with the closeness of state centres; 0.55 counting only runs of 2 beats or more, and too few transitions left beyond). With sticky HMM states (p_stay 0.9, fitted in 29 s) ρ is 0.66, still 46 successors per state of 64. A spectral layout of the transition graph puts 12 % of transitions among a state's 3 nearest, a PCA of the state centres 10 %, the full sound space 11 %: its eigenvalues decay slowly, so the graph has no 3D shape. "Tends to follow" is here mostly "sounds alike", and the 3D view's state links already draw the transitions on the State map.
>
> **Built (M19, GUI plan; How it works: [Context spaces](../how-it-works/sound-states.md#context-spaces))**: context spaces as designed (hard shares, ±8 by default, 2–32), fitted from the Fit dialog's *Context* kind, with their own states and layouts, refitted after their source when its states change.
>
> **Posteriors, measured** (*Lemon Twigs*, the "all" space, 64 states, in memory; about 30 s a fit): the probability of each beat's assigned state, from a Gaussian mixture, has median 0.96 (10 % of beats below 0.59; 53 % at 0.95 or more; 11 % below 0.6); from the sticky HMM median 0.99 (10 % below 0.66; 67 % at 0.95 or more; 7 % below 0.6). A posterior space would put half the beats or more on 64 points (the State map again) and the rest on threads between the pairs of states the model confuses: what it adds is *which states blur into which*, which needs no space. Storing the posteriors costs 64 numbers a beat (about 140 MB for 1.1 million beats in half precision, beside the space's 144 MB), for Gaussian-mixture and HMM states only (the standard spaces use k-means), and soft state shares already did worse than hard ones as a context (spike above). **Kept as later**; if wanted, a cheaper form: keep each beat's **second most likely state and its probability** (2 numbers a beat, about 9 MB), for an ambiguity colour, state-map links weighted by confusion and a "state 12, or 40 at 30 %" in the hover note. Its gain over the confidence colour that exists is small.

---

← [9. Layouts with Both Clear Clusters and Trustworthy Distances](trustworthy-layouts.md) · [Contents](index.md) · [11. Key plans and returns in song walks](key-plans.md) →
