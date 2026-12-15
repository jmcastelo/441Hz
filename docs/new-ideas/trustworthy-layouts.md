[New ideas](index.md) › 9. Layouts with Both Clear Clusters and Trustworthy Distances

# 9. Layouts with Both Clear Clusters and Trustworthy Distances

## 9.1 The Problem
In use, the UMAP view separates clusters of segments very clearly, but its distances are unreliable: how far apart two clumps lie, and in which direction, mean little. The PCA view keeps distances, but its clusters overlap and are hard to make out.

No projection of a 16-dimensional cloud into three dimensions keeps both completely: it has to give up either neighbourhoods or distances somewhere. PCA's distances are also less faithful than they look: the three components shown carry only part of the variance (often well under half), so two beats close in the view may be far apart in the other 13 components. All of 441Hz's searches (similar sounds, passages, shadow, walks) use the full coordinates for that reason.

The aim is therefore a better trade-off, and a way to tell how far a view can be trusted.

## 9.2 UMAP Started from PCA, with densMAP
UMAP refines a starting layout (`init`), by default a spectral embedding of its neighbour graph. Starting it from the space's first three components (scaled to UMAP's usual range) keeps PCA's large-scale arrangement, while UMAP pulls the clusters tight. With `densmap=True` it also keeps each region's local density: a dense clump stays small and a diffuse one stays spread, which plain UMAP evens out.

> **Built (M17, GUI plan; How it works: [3D layouts](../how-it-works/spaces.md#3d-layouts)).** Assessment before building: the spike corrected the expectation: the **PCA start** gives the same layout quality as the spectral start but 10–20 times faster; **densMAP** is what keeps distances (Spearman ρ over far pairs from 0.26–0.31 to 0.47–0.53; on *All music*, ρ 0.74 overall against PCA's 0.76) for a small loss of neighbours. densMAP cannot place points not fitted (umap-learn's `transform` refuses it), so beats outside the fitted sample are placed from their nearest fitted beats in the full space, which works as well as `transform` for plain UMAP. No new dependency; about 47 s for 1.1 million beats on 8 cores.

## 9.3 Measuring a Layout's Distortion
On a sample of non-silent beats (a few thousand), compare the layout with the space's full coordinates:
- **Neighbourhood preservation**: of each beat's k nearest neighbours in the full space (k = 10 or 30), the share that are also among its k nearest in the layout (or trustworthiness / continuity, which weigh the intruders by rank).
- **Distance preservation**: the Spearman rank correlation between the pairwise distances in the full space and in the layout; computed over all pairs and over far pairs only, to see whether the large-scale layout holds.

Shown as one or two numbers in the status line (as the share of variance is for PCA), and optionally as a per-beat *distortion* colour (the share of a beat's neighbours that are false), so a view shows where it misleads.

> **Built (M17)**: neighbours kept and ρ / ρ far, shown in the 3D view's status line and beside the PC1–3 and layout presets (one per layout since M18); the per-beat colour is left for later. Assessment before building: cheap (a sample, `cdist`), Qt-free, testable; computed when a layout is fitted and stored with the space's description. It turns the choice between §9.2, §9.4 and §9.5 into a measurement on the user's own library, in the spirit of How it works.

## 9.4 Two-Level Layout: State Centres and Offsets
1. Place the $`K`$ state centres by metric MDS on their distances in the full space. With 64 points it is exact and cheap, and its stress says how faithful it is.
2. Place each beat at its state's place plus its own offset from the centre, from a PCA of the offsets (within the state, or shared by all states), scaled down so that states do not overlap.

Distances between states are then as faithful as MDS allows, and the clusters are the sound states themselves: the same vocabulary as the State map, the timelines and the walks.

> **Tested: no.** Assessment before testing: new code, but small (MDS of 64 points, a PCA of the offsets); it depends on the states: with k-means, the clusters drawn are whatever the states are, including boundaries through the middle of a real clump.
>
> **Spike** (2026-12-14; the measures of §9.3; the user's library, "all" spaces of *Lemon Twigs*, 40 099 beats, and *All music*, 1.1 million beats, 64 k-means states each). Centres by metric MDS (SMACOF, 8 starts); offsets from the centre projected by one PCA shared by all states, scaled by 1, 0.5, 0.25 or 0.1 (1 = the space's units). The 64 centres do not fit well in three dimensions (stress 0.18). Offsets at full scale blur the states into one cloud (6 % of neighbours kept on *Lemon Twigs*, ρ far 0.38); scaled down, the measures level off at 16 % and ρ far 0.48–0.49 on *Lemon Twigs*, 13 % and 0.41 on *All music*: below densMAP's distances (ρ far 0.45 and 0.54) and, on the smaller selection, its neighbours (20 %). Seen, it is 64 separate blobs, i.e. the State map of the 3D view with its beats around each state: clusters by construction, not found in the data. Instant to compute, but nothing the existing views do not show better.

## 9.5 Other Methods
- **PaCMAP / TriMap**: built to keep more global structure than UMAP while clustering (near, mid-near and far pairs). New dependencies, and the gain over §9.2 is uncertain.
- **A tunable trade-off**: t-SNE, UMAP and Laplacian eigenmaps lie on one spectrum of attraction against repulsion, set by t-SNE's *exaggeration* (Böhm, Berens & Kobak, 2022). A slider from "clusters" to "global layout" is possible with openTSNE (a dependency).

> **First spike: no** (revised below, then built). Same spike as §9.4, in a separate environment (the project unchanged); each fitted on a sample (PaCMAP 50 000 beats, openTSNE 20 000), the rest placed from their nearest fitted beats as the UMAP is; PCA starts.
>
> | Layout | *Lemon Twigs*: neighbours · ρ · ρ far | *All music* | Time (*All music*) |
> |---|---|---|---|
> | PCA, PC1–3 | 5 % · 0.78 · 0.71 | 4 % · 0.77 · 0.67 | — |
> | UMAP (plain) | 26 % · 0.56 · 0.38 | 10 % · 0.59 · 0.39 | 40 s |
> | densMAP | 20 % · 0.66 · 0.45 | 9 % · 0.74 · 0.54 | 45 s |
> | PaCMAP | 24 % · 0.52 · 0.29 | 10 % · 0.59 · 0.34 | 43 s |
> | t-SNE, exaggeration 1 | 28 % · 0.50 · 0.20 | 11 % · 0.57 · 0.29 | 75 s |
> | t-SNE, exaggeration 4 | 19 % · 0.54 · 0.26 | 10 % · 0.61 · 0.32 | 75 s |
> | t-SNE, exaggeration 12 | 15 % · 0.58 · 0.29 | 8 % · 0.60 · 0.30 | 79 s |
>
> - **PaCMAP** keeps UMAP's neighbours with worse distances, and needs `faiss`.
> - **TriMap** was not run: its current release depends on PyTorch with CUDA (gigabytes of GPU libraries), out of proportion for a view.
> - **The exaggeration spectrum** behaves as the theory says (more exaggeration: fewer neighbours, a little more global structure; at 4 it looks like UMAP, at 12 like spokes), but no setting beats the two UMAPs: plain t-SNE keeps about as many neighbours as plain UMAP with the worst distances, and none comes near densMAP's distances. A slider would offer nothing the plain-UMAP / densMAP pair does not.
> - A first measurement flattered t-SNE (46 % of neighbours on *Lemon Twigs*, 39 % on *All music*): its fitted sample, drawn with seed 0, was exactly the measure's reference sample, also drawn with seed 0, so only beats it had optimised were measured, never the ones placed afterwards. The measure now draws its reference with a seed of its own (`layout_quality.SEED`).
>
> **Conclusion of §9** (first): keep two layouts, **plain UMAP** (the clearest clumps) and **densMAP** (clumps with faithful sizes and distances), beside PCA (faithful distances, few neighbours).
>
> **Revised after looking at the pictures**: PaCMAP and t-SNE are no less faithful than plain UMAP, and show the library differently (PaCMAP a rounder body with arms; t-SNE a fine-grained cloud, or with dof < 1 many sharp islands), so they become optional layouts too (planned as an optional extra; in the end `pacmap`, which brings `faiss-cpu`, about 75 MB, and `openTSNE`, 12 MB, became regular dependencies). t-SNE: exaggeration 1 by default (1–30), and dof (1 by default; 0.5 for finer clusters).
>
> **Second spike** (t-SNE fitted as the others would be, and placement):
>
> | t-SNE, exaggeration 1 | *Lemon Twigs* (all fitted) | *All music* (50 000 fitted) | Time (*All music*) |
> |---|---|---|---|
> | dof 1 | 41 % · 0.49 · 0.18 | 12 % · 0.58 · 0.30 | 220 s |
> | dof 0.5 | 38 % · 0.41 · 0.13 | 10 % · 0.51 · 0.26 | 384 s |
>
> - Fitted on every beat, t-SNE keeps far more neighbours than plain UMAP (41 % against 26 % on *Lemon Twigs*); on 20 000 of 40 000 it kept 28 %: what is lost is in the placing. dof 0.5 loses a little on every measure and takes 1.7 times as long, but shows many separate islands (finer clusters). openTSNE's fast FFT method only works in one or two dimensions, so in 3D it uses Barnes–Hut: the slowest layout by far.
> - **Placing the rest**: the beats outside the fitted sample can be placed at the weighted mean of their 8 nearest fitted beats (as now), or at the nearest one plus a jitter of a quarter of the typical gap between fitted beats. On *All music*, nearest keeps more neighbours (t-SNE 12 → 16 %, dof 0.5: 10 → 15 %; UMAP, densMAP, PaCMAP +1 %) for slightly worse distances (ρ −0.03 to −0.07). With few beats fitted the mean fills the gaps between t-SNE's islands with stray beats (seen on *Lemon Twigs*, 20 000 fitted); at 50 000 fitted the difference is slight.
> - **Placing once**: every layout is fitted on the same sample, so the neighbours of the beats to place (27 s for 1.06 million beats) can be found once per space and used by all layouts, instead of once per layout.
> - **faiss-gpu** (NVIDIA only; this machine has an AMD Radeon RX 550) would speed up only PaCMAP's neighbour graph, about 2 s of its 18 s fit; brute-force faiss on the CPU placed the beats in 70 s against scikit-learn's 35 s.
>
> **Built (M18, GUI plan; How it works: [3D layouts](../how-it-works/spaces.md#3d-layouts))**: every space can have any of the four layouts, all dependencies installed (not an optional extra); t-SNE's exaggeration (1–30) and dof (0.1–10) are set in the Fit dialog and in *Compute layouts*; placement as the second spike found: the mean for UMAP, densMAP and PaCMAP, the nearest for t-SNE, the neighbours found once per job.

---

← [8. Advanced 3D Rendering & Interactive Trajectory Paradigms](rendering.md) · [Contents](index.md) · [10. Beats in a Space of Sound States](beats-in-state-space.md) →
