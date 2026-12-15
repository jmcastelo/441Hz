[New ideas](index.md) › 2. Macroscopic Structural Section Mapping (64D State Vectors)

# 2. Macroscopic Structural Section Mapping (64D State Vectors)

## 2.1 Conceptual Framing & Objective
In the standard 441Hz viewport, tracks are visualized as continuous 3D trajectories of individual beat pulses. While beat-level mapping captures fine-grained timbral shifts, musical compositions are fundamentally organized into macroscopic structural sections (verses, choruses, bridges, solos). 

This module elevates the analysis by transforming variable-length structural sections into uniform **64-dimensional sound state occupation vectors**, allowing higher-level structural segments to be projected and analyzed as discrete points or macro-trajectories in 3D space.

## 2.2 Mathematical & Algorithmic Formulation
1. **Structural Segmentation**: Songs are partitioned into structural segments $`S_k`$ containing $`N_k`$ beats using agglomerative hierarchical clustering (`librosa.segment.agglomerative`) on beat-synchronous features, or through fixed $`M`$-beat structural windows (e.g., $`M=16`$ or $`M=32`$ beats).
2. **State Occupation Vector Construction**: For a segment $`S_k`$, let $`q_m \in \{1, 2, \dots, 64\}`$ represent the discrete sound state assigned to beat $`m \in S_k`$ by the Sticky HMM model. The 64D occupation vector $`v_k \in \mathbb{R}^{64}`$ is defined as:

```math
v_k[i] = \frac{1}{N_k} \sum_{m=1}^{N_k} \mathbb{I}(q_m = i), \quad \text{for } i \in \{1, \dots, 64\}
```

where $`\mathbb{I}(\cdot)`$ is the indicator function. To prevent zero-frequency artifacts during distance calculations, Laplace smoothing is applied:

```math
\tilde{v}_k[i] = \frac{\sum_{m=1}^{N_k} \mathbb{I}(q_m = i) + \alpha}{N_k + 64\alpha}, \quad \text{with } \alpha = 0.01
```

3. **Inter-Segment Distance Metric**: The dissimilarity between two structural segments $`S_a`$ and $`S_b`$ is computed using the Jensen-Shannon divergence ($`D_{JS}`$):

```math
D_{JS}(\tilde{v}_a \parallel \tilde{v}_b) = \frac{1}{2} D_{KL}(\tilde{v}_a \parallel M) + \frac{1}{2} D_{KL}(\tilde{v}_b \parallel M), \quad M = \frac{1}{2}(\tilde{v}_a + \tilde{v}_b)
```

where $`D_{KL}(P \parallel Q) = \sum_i P(i) \log_2 \left(\frac{P(i)}{Q(i)}\right)`$.

4. **Dimensionality Reduction ($`64\text{D} \rightarrow 3\text{D}`$)**: The matrix $`V \in \mathbb{R}^{K_{total} \times 64}`$ containing occupation vectors for all segments across the library is projected into a 3D coordinate space using PCA, UMAP, or Metric MDS.

## 2.3 UI & Analytical Integration
* **Structural Section Clustering**: In the 3D viewport, choruses, guitar solos, or ambient intro passages across completely different songs cluster together based on their 64D state profile.
* **Macro-Trajectory Navigation**: Users can toggle between **Beat Space** (micro-level pulse trajectory) and **Section Space** (macro-level trajectory connecting section centroids), simplifying structural comparisons across multi-album libraries.

> **Assessment: do (larger).** The most genuinely new idea here: sections as points, so that choruses or solos of different songs gather. The pieces exist: section boundaries from novelty peaks (`analysis/similarity.py: section_boundaries`), state histograms weighted by duration (`analysis/states.py`) and the Jensen–Shannon comparison of *Similar songs*. Rather than Laplace smoothing and MDS on Jensen–Shannon distances, take the square root of each section's histogram: Euclidean distance is then the Hellinger distance (as the Map already does for songs' states), and the existing PCA and UMAP code places the sections. Fixed windows (16 or 32 beats) are the simpler first segmentation; novelty sections follow the music better but vary in length. Open: the UI (a mode of the 3D view, or a Map-like panel of sections), and whether sections should also carry the mean coordinates of their beats, not only their state shares.
>
> **Since M19**: context spaces (§10) give every beat the state shares of the passage around it, so "sections of different songs gather" already shows beat by beat, and their spike chose the representation (hard shares, square-rooted, not soft shares nor a mean of the sound). What remains of §2 is sections as single points: fewer, steadier points to compare, select and play.
>
> **Built (M23, GUI plan; How it works: [Sections as points](../how-it-works/songs-as-points.md#sections-as-points))** as a mode of the Map: the sections are the songs' labelled parts in the current space (at least 8 audible beats), each described by the **mean of its beats' coordinates**, which a spike preferred to √ state shares, a mean and spread, or context coordinates (it gathers sections by song and artist best, without islands), or by its **role**, that mean minus its song's, which gathers the same role across artists. Placed by PCA in 2D, 3D or the distance matrix; grouped by song, part letter or any song grouping; nearest sections listed, played from their start, sent to the decks.

---

[Contents](index.md) · [3. Advanced Manifold Learning & Topology-Preserving Projections](manifold-learning.md) →
