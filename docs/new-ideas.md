# Architectural Extensions, Advanced Manifold Learning, and Novel Exploratory Features for 441Hz

This document outlines a comprehensive technical specification for extending the **441Hz** music exploration software. Built upon beat-synchronous extraction, multi-measure vector spaces, 64-state quantization models (GMM / Sticky HMM), and interactive 3D viewports (`pygfx` / `pyqtgraph`), these proposals introduce novel manifold learning algorithms, generative latent spaces, macroscopic structural mappings, and advanced 3D visual interaction paradigms.

---

## 1. System Context & Baseline Architecture

The core processing pipeline of 441Hz standardizes raw audio inputs (mono, 22,050 Hz) and executes beat-synchronous feature extraction via `librosa.beat.beat_track`. For every detected beat pulse $`b_t`$, the system computes 16 measures (5 vector measures and 11 scalar ones):

* **Spectral Shape**: 64-band Mel-frequency energy representation.
* **Harmony / Chromagram**: 12 pitch classes ($`C, C\sharp, \dots, B`$).
* **Pitch Distribution**: 84-note representation spanning 7 octaves.
* **Bass Profile**: 12 pitch classes strictly below $`C_3`$ (130.81 Hz).
* **Timbre**: 19 Mel-Frequency Cepstral Coefficients (MFCCs).
* **Scalar Metrics (11 features)**: Loudness, brightness, noisiness, rhythmic activity, their 4 internal variance indicators (`*_var`), pitch register, pitch spread, and harmonic change (M20; in no standard space).

Feature vectors across the library are standardized ($`\mu=0, \sigma=1`$) and block-weighted by $`1/\sqrt{n_c}`$ (where $`n_c`$ is the column count of the measure block; the eight dynamics scalars share one block, register and pitch spread another) to prevent high-dimensional features like the 64-band Mel spectra from suppressing scalar dynamics. The standardized cloud is projected by Principal Component Analysis (PCA) into a shared space of 16 components by default (2 to 64 per space); four 3D layouts (UMAP, densMAP, PaCMAP, t-SNE) are optional, for viewing only, as are six Tonnetz axes (the circle of fifths) and *context spaces* (each beat by the states around it). Quantization over non-silent beats ($`\ge -50\text{ dB}`$) assigns each pulse to one of $`K`$ discrete **Sound States** ($`K = 64`$ by default, capped at one state per 50 non-silent beats, at least 8, in automatically fitted spaces) using k-means (the default), Gaussian Mixture Models (GMM) or Sticky Hidden Markov Models (Sticky HMM) with Viterbi decoding and a stay probability $`p_{\text{stay}}=0.9`$ by default.

---

## Status and Priorities

Each proposal below was checked against the code as of 2026-12-14, and the table kept up to date as milestones were built (M17–M20). Each section ends with an **Assessment** note, and the ideas that were tried with a **Spike** on the user's library; in short:

| § | Proposal | Verdict | Why |
|---|---|---|---|
| 9.2 | UMAP started from PCA (+ densMAP) | **Built** (M17) | densMAP keeps distances far better (ρ far 0.26 → 0.54 on 2 000 songs); PCA start; no dependency |
| 9.3 | Distortion measures of a layout | **Built** (M17) | Says how far each view can be trusted, and picks between layouts on the real library |
| 9.5, 3.1 | PaCMAP and t-SNE (exaggeration, dof) as layouts | **Built** (M18) | Four named layouts per space (UMAP, densMAP, PaCMAP, t-SNE), one sample and one placement shared; parametric t-SNE and TriMap: no (PyTorch) |
| 10.2 | Context space (states around each beat) | **Built** (M19) | Spike: paths 6 times smoother; hard state shares beat soft shares and a moving mean of the sound; ±8 beats |
| 5 | Tonnetz and harmonic change | **Built** (M20; reframed) | Spike: no new information for the spaces (the harmony space holds it, R² 0.93), but axes no space shows (its PC1–3: R² ≤ 0.19); harmonic change ≈ Speed in the harmony space (ρ 0.84), new as a measure |
| 8.3 | Attractor-guided walks | Already built (M16) | Anchor, tether, waypoints and journeys, in the space's full coordinates |
| 7 | Structural complexity of a song | **Do** (reformulated) | Small; per-song state counts exist; a per-song 64×64 matrix is too sparse, so simpler measures |
| 2 | Section space | **Do** (larger) | Sections as points; boundaries, state histograms and Hellinger distances exist; context spaces (M19) are its moving-window form, so the open question is the UI for sections as points |
| 8.1 | A/B from the self-similarity matrix | Later | Click-to-decks is useful and fits the 2D matrix of the Song panel; a 3D terrain adds little |
| 6 | Harmonic / percussive spaces | Later | Needs a new feature group and re-analysis of every song (about twice the extraction) |
| 3.5 | MDS / UMAP layout of songs | Later | One more layout option in the Map panel (UMAP and PaCMAP are installed now) |
| 10.2 | Probability space (state posteriors) | Later (measured) | Half the beats or more are near-certain (the State map again); 64 numbers a beat to store; a second state per beat would show the confusion for 2 |
| 3.2 | Isomap | No | Shortest paths between all pairs of ~150k beats; self-intersections are real returns |
| 3.3 | Kernel PCA | No | Memory grows with the square of the beats; the Tonnetz axes (M20) show the circle of fifths directly |
| 3.4 | OLDA | No | Needs labelled sections, which the library does not have |
| 4.1 | β-VAE | No | Needs PyTorch; beat features cannot be turned back into audio; axis meanings are not guaranteed |
| 4.2 | NMF stems | No | NMF does not separate vocals or drums reliably; stems need a separation model and an analysis each |
| 8.2 | Trajectory tubes | No | Confidence colouring exists; wide translucent tubes would hide the cloud and cost a lot to draw |
| 9.4 | Two-level layout (MDS of state centres + offsets) | **No** (tested) | Spike: 64 blobs (the State map again); distances below densMAP's; centres fit 3D poorly (stress 0.18) |
| 10.2 | Transition layout (which states follow which) | **No** (tested) | Spike: transitions mostly go to states that sound alike (ρ 0.66–0.78), the graph is dense and has no 3D shape; the state links already draw it |
| 10.2 | One-hot states | No | Already the State map of the 3D view |

---|---|---|---|
| 5 | Tonnetz and harmonic change | **Built** (M20; reframed) | Spike: no new information for the spaces (the harmony space holds it, R² 0.93), but axes no space shows (its PC1–3: R² ≤ 0.19); harmonic change ≈ Speed in the harmony space (ρ 0.84), new as a measure |
| 7 | Structural complexity of a song | **Do** (reformulated) | Small; per-song state counts exist; a per-song 64×64 matrix is too sparse, so simpler measures |
| 2 | Section space | **Do** (larger) | The most new idea; boundaries, state histograms and Jensen–Shannon distance already exist; the UI is the open question |
| 8.1 | A/B from the self-similarity matrix | Later | Click-to-decks is useful and fits the 2D matrix of the Song panel; a 3D terrain adds little |
| 6 | Harmonic / percussive spaces | Later | Needs a new feature group and re-analysis of every song (about twice the extraction) |
| 3.5 | MDS / UMAP layout of songs | Later | One more layout option in the Map panel |
| 8.3 | Attractor-guided walks | Already built | Anchor, tether, waypoints and journeys, in the space's full coordinates |
| 3.1 | t-SNE, parametric t-SNE | No | UMAP covers it; parametric needs a neural-network library |
| 3.2 | Isomap | No | Shortest paths between all pairs of ~150k beats; self-intersections are real returns |
| 3.3 | Kernel PCA | No | Memory grows with the square of the beats; the Tonnetz gives the circle of fifths directly |
| 3.4 | OLDA | No | Needs labelled sections, which the library does not have |
| 4.1 | β-VAE | No | Needs PyTorch; beat features cannot be turned back into audio; axis meanings are not guaranteed |
| 4.2 | NMF stems | No | NMF does not separate vocals or drums reliably; stems need a separation model and an analysis each |
| 8.2 | Trajectory tubes | No | Confidence colouring exists; wide translucent tubes would hide the cloud and cost a lot to draw |
| 9.2 | UMAP started from PCA (+ densMAP) | **Built** (M17) | densMAP keeps distances far better (ρ far 0.26 → 0.54 on 2 000 songs); PCA start; no dependency |
| 9.3 | Distortion measures of a layout | **Built** (M17) | Says how far each view can be trusted, and picks between layouts on the real library |
| 10.2 | Context space (states around each beat) | **Built** (M19) | Spike: paths 6 times smoother; hard state shares beat soft shares and a moving mean of the sound; ±8 beats |
| 10.2 | Transition layout (which states follow which) | **No** (tested) | Spike: transitions mostly go to states that sound alike (ρ 0.66–0.78), the graph is dense and has no 3D shape; the state links already draw it |
| 9.4 | Two-level layout (MDS of state centres + offsets) | **No** (tested) | Spike: 64 blobs (the State map again); distances below densMAP's; centres fit 3D poorly (stress 0.18) |
| 10.2 | Probability space (state posteriors) | Later (measured) | Half the beats or more are near-certain (the State map again); 64 numbers a beat to store; a second state per beat would show the confusion for 2 |
| 9.5 | PaCMAP, t-SNE (exaggeration, dof); TriMap | **Built** (M18) | Four named layouts per space (UMAP, densMAP, PaCMAP, t-SNE), one sample and one placement shared; TriMap: no (PyTorch with CUDA) |
| 10.2 | One-hot states | No | Already the State map of the 3D view |

---

## 2. Macroscopic Structural Section Mapping (64D State Vectors)

### 2.1 Conceptual Framing & Objective
In the standard 441Hz viewport, tracks are visualized as continuous 3D trajectories of individual beat pulses. While beat-level mapping captures fine-grained timbral shifts, musical compositions are fundamentally organized into macroscopic structural sections (verses, choruses, bridges, solos). 

This module elevates the analysis by transforming variable-length structural sections into uniform **64-dimensional sound state occupation vectors**, allowing higher-level structural segments to be projected and analyzed as discrete points or macro-trajectories in 3D space.

### 2.2 Mathematical & Algorithmic Formulation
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

### 2.3 UI & Analytical Integration
* **Structural Section Clustering**: In the 3D viewport, choruses, guitar solos, or ambient intro passages across completely different songs cluster together based on their 64D state profile.
* **Macro-Trajectory Navigation**: Users can toggle between **Beat Space** (micro-level pulse trajectory) and **Section Space** (macro-level trajectory connecting section centroids), simplifying structural comparisons across multi-album libraries.

> **Assessment: do (larger).** The most genuinely new idea here: sections as points, so that choruses or solos of different songs gather. The pieces exist: section boundaries from novelty peaks (`analysis/similarity.py: section_boundaries`), state histograms weighted by duration (`analysis/states.py`) and the Jensen–Shannon comparison of *Similar songs*. Rather than Laplace smoothing and MDS on Jensen–Shannon distances, take the square root of each section's histogram: Euclidean distance is then the Hellinger distance (as the Map already does for songs' states), and the existing PCA and UMAP code places the sections. Fixed windows (16 or 32 beats) are the simpler first segmentation; novelty sections follow the music better but vary in length. Open: the UI (a mode of the 3D view, or a Map-like panel of sections), and whether sections should also carry the mean coordinates of their beats, not only their state shares.
>
> **Since M19**: context spaces (§10) give every beat the state shares of the passage around it, so "sections of different songs gather" already shows beat by beat, and their spike chose the representation (hard shares, square-rooted, not soft shares nor a mean of the sound). What remains of §2 is sections as single points: fewer, steadier points to compare, select and play.

---

## 3. Advanced Manifold Learning & Topology-Preserving Projections

While linear PCA preserves global variance and UMAP balances local/global relationships, integrating specialized manifold learning algorithms expands 441Hz with targeted analytical vistas.

### 3.1 t-SNE & Parametric t-SNE (Micro-Timbral Continent Visor)
* **Mathematical Specification**: t-Distributed Stochastic Neighbor Embedding (t-SNE) converts high-dimensional Euclidean distances between feature vectors into conditional probabilities:
  ```math
  p_{j|i} = \frac{\exp(-\|x_i - x_j\|^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-\|x_i - x_k\|^2 / 2\sigma_i^2)}
  ```
  In the 3D map space, it uses a Student-t distribution with one degree of freedom to compute low-dimensional probabilities $`q_{ij}`$:
  ```math
  q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k} \sum_{l \neq k} (1 + \|y_k - y_l\|^2)^{-1}}
  ```
  The projection minimizes the Kullback-Leibler divergence $`KL(P \parallel Q) = \sum_i \sum_j p_{ij} \log \left(\frac{p_{ij}}{q_{ij}}\right)`$.
* **Parametric Extension**: Standard t-SNE is non-parametric and cannot project new data points without recomputing the entire dataset. By training a shallow Multi-Layer Perceptron (MLP) feed-forward network $`f_\theta: \mathbb{R}^D \rightarrow \mathbb{R}^3`$ using the t-SNE KL-divergence loss, 441Hz can project incoming streaming beats or new audio files in real time without retraining.
* **Analytical Value**: Forces tight, highly separated 3D "continents" of identical timbral properties (e.g., pure drum solos, heavily distorted guitar riffs, acoustic vocals). Allows the **Shadow Voice** and **Walks** algorithms to restrict jumps exclusively within cohesive timbral islands.

> **Assessment: no** (first). The optional UMAP layout already shows clumps of similar sound, and is faster than t-SNE on ~150k beats. Parametric t-SNE needs a neural-network library (PyTorch or similar), a heavy dependency for a view. Restricting the shadow and walks to "islands" is better done in the space itself: they already search the space's full coordinates, and the sound states are such islands.
>
> **Revised (M18, §9.5)**: t-SNE became one of the four layouts after all, with openTSNE (no neural network): spikes showed it keeps the most neighbours, and with dof below 1 shows separate islands. Parametric t-SNE stays out.

### 3.2 Isomap (Unrolled Geodesic Song Ribbons)
* **Mathematical Specification**: Isometrically Feature Mapping (Isomap) constructs a $`k`$-nearest neighbor graph $`G`$ over all beat vectors $`X`$. The distance between nodes $`i`$ and $`j`$ is calculated as the shortest geodesic path $`d_G(i, j)`$ along the graph using Dijkstra's or Floyd-Warshall algorithm. Classical Multidimensional Scaling (MDS) is then applied to the geodesic distance matrix $`D_G`$:
  ```math
  \tau(D_G) = -\frac{1}{2} H (D_G^{\circ 2}) H, \quad H_{ij} = \delta_{ij} - \frac{1}{N}
  ```
  where $`H`$ is the centering matrix.
* **Analytical Value**: Linear PCA often causes complex, looping song trajectories to overlap or intersect in 3D due to rigid linear plane projections. Isomap "unrolls" non-linear manifolds, unfolding song structures into smooth 3D ribbons where section transitions flow naturally without artificial self-intersections.

> **Assessment: no.** Geodesic distances between all pairs of ~150k beats (a few hundred songs) are impractical in time and memory; only a landmark variant would fit. And a trajectory that crosses itself usually means the music returns to a sound it made before (a chorus coming back), which the view should show rather than unroll.

### 3.3 Kernel PCA (Harmonic Circle-of-Fifths Orbital Projection)
* **Mathematical Specification**: Kernel PCA maps feature vectors $`x_i`$ into a high-dimensional reproducing Kernel Hilbert Space (RKHS) via $`\Phi(x)`$, evaluating inner products through a kernel function $`K(x_i, x_j) = \langle \Phi(x_i), \Phi(x_j) \rangle`$. For harmonic representations (12D Chroma or 84D Pitch), a Cosine Kernel or Radial Basis Function (RBF) Kernel is used:
  ```math
  K_{RBF}(x_i, x_j) = \exp(-\gamma \|x_i - x_j\|^2), \quad K_{Cos}(x_i, x_j) = \frac{x_i^T x_j}{\|x_i\| \|x_j\|}
  ```
  The centered Gram matrix $`\tilde{K} = K - 1_N K - K 1_N + 1_N K 1_N`$ is solved for its top 3 eigenvectors.
* **Analytical Value**: Linear projections struggle to represent cyclic harmonic relationships. Kernel PCA maps 12D chromagrams into an orbital 3D torus or ring structure that aligns directly with the **Circle of Fifths**, causing tonal modulations to appear as smooth orbital shifts around a central axis.

> **Assessment: no.** The Gram matrix grows with the square of the number of beats (150k beats: 180 GB in float64), so it would need a sample and an approximation (Nyström), and nothing guarantees the top eigenvectors line up with the circle of fifths. The Tonnetz of §5 puts the circle of fifths in its first two dimensions by construction, at no cost: built in M20 as display axes.

### 3.4 Ordinal Linear Discriminant Analysis (OLDA - Supervised Structural Jump Spaces)
* **Mathematical Specification**: Developed by McFee & Ellis for music segmentation, OLDA calculates a linear projection matrix $`W`$ that maximizes the ratio of between-segment scatter $`S_B`$ to within-segment scatter $`S_W`$, incorporating ordinal time constraints:
  ```math
  S_B = \sum_{k=1}^K N_k (\mu_k - \mu)(\mu_k - \mu)^T, \quad S_W = \sum_{k=1}^K \sum_{x \in S_k} (x - \mu_k)(x - \mu_k)^T
  ```
  The optimal projection solves the generalized eigenvalue problem $`S_B W = \lambda S_W W`$.
* **Analytical Value**: Strips out micro-timbral fluctuations within a single verse or chorus, rendering the 3D trajectory as a clean sequence of polygonal jumps between structural sections.

> **Assessment: no.** OLDA is learnt from songs with annotated sections, and the library has none. Learning it from the program's own novelty sections would only teach the space what novelty already finds. The structural view is better served by the section space of §2.

### 3.5 PaCMAP & MDS (Global Sound Vocabulary Maps)
* **Mathematical Specification**: Pairwise Controlled Manifold Approximation and Projection (PaCMAP) optimizes low-dimensional placements using three types of point pairs: near pairs (local structure), mid-near pairs, and far pairs (global structure). Multidimensional Scaling (MDS) minimizes Stress:
  ```math
  \text{Stress}(Y) = \sqrt{\frac{\sum_{i < j} (d_{ij}(X) - d_{ij}(Y))^2}{\sum_{i < j} d_{ij}(X)^2}}
  ```
* **Analytical Value**: Applied to the distance matrix between all tracks in the library (songs × songs, e.g. the Jensen–Shannon distances between their 64-state histograms), PaCMAP/MDS generates a global library map where songs sharing similar sound vocabularies group together, regardless of tempo or arrangement differences.

> **Assessment: later, small.** The Map panel already places songs by PCA of their summaries, can use the songs' state shares as a perspective (Hellinger distance, close to Jensen–Shannon), and shows the ordered distance matrix. An MDS or UMAP layout would be one more layout option there, for perspectives where PCA leaves much of the variance out. PaCMAP would add a dependency for little over UMAP (since M18 it is installed for the 3D layouts, so this objection is gone).

---

## 4. Generative Latent Models & Unsupervised Feature Factorization

### 4.1 β-Disentangled Variational Autoencoders (β-VAE)
* **Mathematical Specification**: A $`\beta`$-VAE encodes beat vectors $`x`$ into a 3D continuous latent space $`z \sim q_\phi(z|x) = \mathcal{N}(\mu_\phi(x), \Sigma_\phi(x))`$ and reconstructs them via $`p_\theta(x|z)`$. The training objective maximizes the Evidence Lower Bound (ELBO):
  ```math
  \mathcal{L}(\theta, \phi; x, \beta) = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - \beta \cdot D_{KL}(q_\phi(z|x) \parallel p_\eta(z))
  ```
  Setting $`\beta > 1`$ forces the latent dimensions $`z = [z_1, z_2, z_3]^T`$ to become statistically independent and semantically interpretable.
* **Analytical & Generative Value**:
  * **Interpretable 3D Axes**: $`z_1`$ automatically isolates Harmonic Dissonance, $`z_2`$ Percussive Energy, and $`z_3`$ Spectral Brightness.
  * **Generative Timbral Synthesis**: Clicking any empty region in the 3D space allows the decoder network $`p_\theta(x|z)`$ to synthesize a novel, synthetic audio frame representing the exact hybrid timbre of that spatial coordinate.

> **Assessment: no.** It needs PyTorch and training per selection. A β > 1 encourages independent latent axes but does not decide what they mean: the three meanings above are hopes, not results. And the decoder would reconstruct beat *features* (mel averages, chroma, MFCCs…), from which audio cannot be rebuilt; synthesis would need a separate audio model. Walks already make new sound from the library, from real audio.

### 4.2 Non-Negative Matrix Factorization (NMF Stem Decompositions)
* **Mathematical Specification**: Spectrogram magnitude matrices $`V \in \mathbb{R}_{\ge 0}^{F \times T}`$ are factorized into non-negative dictionary bases $`W \in \mathbb{R}_{\ge 0}^{F \times K}`$ and temporal activations $`H \in \mathbb{R}_{\ge 0}^{K \times T}`$ via multiplicative update rules minimizing Kullback-Leibler divergence or Frobenius norm:
  ```math
  \min_{W, H \ge 0} \|V - WH\|_F^2 + \lambda_W \|W\|_1 + \lambda_H \|H\|_1
  ```
* **Analytical Value**: Enables multi-stem 3D trajectories: 441Hz can display separate, color-coded 3D spatial curves for the **Harmonic/Melodic Stem** (guitars/synths), **Percussive Stem** (drums), and **Vocal Stem** simultaneously within the same viewport.

> **Assessment: no.** NMF finds spectral templates and their activations, not instruments: a voice, a guitar and a synth pad share templates, so it does not give vocal or drum stems reliably. Real stems need a source-separation model (e.g. Demucs: a large dependency, slow without a GPU), and each stem would then need its own analysis and space. The note analysis already uses NMF-like template fitting where it works well: notes over octaves (`features/pitch.py`).

---

## 5. Harmonic Tension & 6D Tonnetz Space Integration

### 5.1 Conceptual Framing
Standard 12D chromagrams measure pitch class energy but fail to capture tonal center proximity, harmonic consonances, and key modulations. By integrating the 6-dimensional **Tonnetz** (tonal centroid space), 441Hz can quantify and visualize continuous harmonic tension.

### 5.2 Mathematical Formulation
1. **Tonnetz Projection**: Chromagram vectors $`c \in \mathbb{R}^{12}`$ are projected onto a 6D space representing pitch-class relationships on a topological torus:
   ```math
   \phi(c) = \frac{1}{\|c\|_1} \sum_{l=0}^{11} c[l] \cdot \left[\cos\left(l \cdot \frac{7\pi}{6}\right), \sin\left(l \cdot \frac{7\pi}{6}\right), \cos\left(l \cdot \frac{3\pi}{2}\right), \sin\left(l \cdot \frac{3\pi}{2}\right), \cos\left(l \cdot \frac{2\pi}{3}\right), \sin\left(l \cdot \frac{2\pi}{3}\right)\right]^T
   ```
   * Dimensions 1–2: Perfect Fifths Circle.
   * Dimensions 3–4: Minor Thirds Circle.
   * Dimensions 5–6: Major Thirds Circle.
2. **Scalar Harmonic Tension ($`\Delta T`$)**: The harmonic flux between consecutive beats $`b_t`$ and $`b_{t+1}`$ is defined as the Euclidean distance in Tonnetz space:
   ```math
   \Delta T(t) = \|\phi(c_{t+1}) - \phi(c_t)\|_2
   ```

### 5.3 UI & Visual Integration
* **Harmonic Tonnetz Space Fitting**: A dedicated 3D space fitting preset projects tracks based on Tonnetz coordinates, isolating harmonic movement from timbral changes.
* **Tension Color Overlays**: Trajectory lines in the 3D viewport are dynamically colored along a heatmap gradient (blue = stable key, red = sharp modulation/dissonance) based on $`\Delta T(t)`$.

(As built in M20: no Tonnetz space, which would only reweight the harmony, but six fixed Tonnetz axes and two presets; the colour by harmonic change, as by any scalar measure.)

> **Assessment: do first** (before the spike below, which reframed it). Both values come from the chroma already stored per beat (folded from the notes, so its bass is clean), so no song needs analysing again. They fit the design as they are:
> - **Tonnetz**: a new vector measure (6 columns, its own block) computed from the `chroma` group, as `pitch.shares` is computed from the notes; a *tonnetz* standard space, or part of *harmony*. Its first two dimensions are the circle of fifths, which §3.3 hoped Kernel PCA would find.
> - **Harmonic change**: a new scalar measure (ΔT from the previous beat; 0 at a song's start or after silence), usable as an axis, a path colour, a Meters reading, a Timelines curve and a song summary. ΔT measures *change*, not dissonance: "tension" in the sense of a dissonant but held chord would need a separate measure (e.g. the spread of the chroma, or roughness).
>
> To decide: whether the two join the *all* space. If they do, the standard spaces are refitted and the song summaries get a new version. The Tonnetz of a beat without notes (silence, drums) is undefined: it should take 0, as pitch shares do.
>
> **Spike** (*Lemon Twigs*, 96 songs, stored features; Tonnetz from the notes folded to pitch-class shares, with librosa's radii: fifths 1, minor thirds 1, major thirds 0.5; 99 % of audible beats have notes):
> - **It is already in the spaces, as a direction.** The Tonnetz is a linear function of the pitch-class shares, so a space with harmony contains it: each of its six dimensions is predicted from the *harmony* space's 16 components with R² 0.92–0.94 (from *all*'s: 0.89, 0.62, 0.92, 0.93, and only 0.13 and 0.05 for the major-thirds circle). Adding it to a space would reweight the harmony, not add to it; joining *all* is not worth a refit.
> - **But not as axes.** From the first three components of the harmony space the six dimensions get R² 0.00–0.19 (from *all*'s, 0.01 or less): the circle of fifths is nowhere in the 3D view. Showing it needs fixed Tonnetz axes, not a space.
> - **Keys on the circle.** A song's mean position on the circle of fifths sits one fifth (sometimes two) above its key from the chroma template (G major → D, C → G, A → E: the scale's centre of mass lies between tonic and dominant): songs are ordered by key around the circle, as the Meters' wheel does for one song.
> - **Harmonic change ≈ Speed in the harmony space** (Spearman ρ 0.84, as with the change of chroma; with Speed in *all* 0.61). As a colour it adds little; as a **measure** it is new: an axis, a Meters reading, a Timelines curve, and in a song summary *how harmonically busy a song is* (its median and spread). Median ΔT 0.45 a beat, 90th percentile 0.94 (a Tonnetz vector's length: median 0.66).
> - Computing the Tonnetz of every beat of *All music* reads only the notes: about 2 s.
>
> **Built (M20, gui-plan.md; How it works §5, §9, §15)**: six Tonnetz display axes and two presets (*Circle of fifths*, *Circle of fifths over time*); harmonic change as a scalar measure in no standard space (per frame from one beat to the next); the song summaries' fifths position and the Map's *Circle of fifths* item.

---

## 6. Dual Harmonic-Percussive Separated Spaces (HPSS)

Using median-filtering on STFT spectrogram magnitudes (`librosa.decompose.hpss`), the input signal $`y(t)`$ is decomposed into harmonic $`y_H(t)`$ and percussive $`y_P(t)`$ components:
```math
W_H = \frac{M_H^p}{M_H^p + M_P^p}, \quad W_P = \frac{M_P^p}{M_H^p + M_P^p}
```
where $`M_H`$ and $`M_P`$ are median-filtered spectrograms along time and frequency axes respectively.

### Dual Extraction & Viewport Architecture
* **Harmonic Stream**: $`y_H(t) \rightarrow`$ Pitch, Chroma, Tonnetz, and Spectral Centroid.
* **Percussive Stream**: $`y_P(t) \rightarrow`$ MFCCs, Spectral Flux, Rhythmics, and Onset Envelope.

Users can toggle a **Split 3D Viewport** to analyze the **Melodic/Harmonic Trajectory** side-by-side with the **Rhythmic/Percussive Trajectory**, or query the library for tracks that match in rhythm while differing in key and harmony.

> **Assessment: later.** It needs new feature groups and the analysis of every song again (about twice the extraction time: the separation itself, then the features on two signals), plus spaces built from them. The notes already use the harmonic part (a harmonic–percussive mask before the template fit), so pitch, chroma and the Tonnetz would gain little. The gain is on the other side: timbre, onsets and rhythmic activity of the percussive part alone. A first step could be those few percussive measures, rather than a second set of spaces and a split view. "Same rhythm, different key" can already be approached with two spaces (dynamics and harmony) on two axes.

---

## 7. Markov Transition Entropy & Structural Complexity Metrics

### 7.1 Mathematical Formulation
The Sticky HMM model in 441Hz produces a sequence of sound states $`Q = (q_1, q_2, \dots, q_T)`$ for each track, yielding an empirical $`64 \times 64`$ transition probability matrix $`P`$, where $`P_{ij} = P(q_{t+1} = j \mid q_t = i)`$. Laplace smoothing ensures stability:
```math
P_{ij} = \frac{C(i \to j) + \epsilon}{\sum_{k=1}^{64} C(i \to k) + 64\epsilon}, \quad \text{with } \epsilon = 10^{-3}
```
The stationary distribution vector $`\pi \in \mathbb{R}^{64}`$ satisfies $`\pi P = \pi, \sum_i \pi_i = 1`$. The **Markov Transition Entropy** $`H(P)`$ is computed as:
```math
H(P) = -\sum_{i=1}^{64} \pi_i \sum_{j=1}^{64} P_{ij} \log_2 (P_{ij})
```

### 7.2 Analytical Application
$`H(P)`$ serves as a single scalar metric for compositional complexity:
* **Low Entropy ($`H(P) \rightarrow 0`$)**: Highly repetitive tracks (e.g., minimalist techno, pop arrangements) iterating predictably over a small state subset.
* **High Entropy ($`H(P) \rightarrow \log_2 64`$)**: Structurally complex tracks (e.g., progressive rock, free jazz, dense orchestral works) featuring high state dispersion and unpredictable transitions.

> **Assessment: do, reformulated.** A song has about 480 beats, against 4 096 cells in a 64×64 matrix: most rows have few or no counts, so with ε smoothing an unvisited state's row is uniform (6 bits), and the result depends on ε and on how many states the song never visits. Under a sticky HMM most beats also stay in their state, so the entropy mostly measures the stay probability. Simpler, more robust numbers per song, from `analysis/states.py` (which already counts per-song transitions):
> - **vocabulary**: the entropy of the song's state histogram (how many sounds it uses, in bits or as 2^H states);
> - **change rate**: state changes per minute (how often it moves);
> - **predictability**: the conditional entropy of the next *different* state, estimated with the selection's transition matrix as a prior, or a compressibility measure (Lempel–Ziv) of the state sequence (how much it repeats itself).
>
> Shown as columns of the Songs list, items of the Map's perspective and song summaries. They depend on the space's states, so they belong with the space, not with the stored features.

---

## 8. Advanced 3D Rendering & Interactive Trajectory Paradigms

### 8.1 3D Self-Similarity Matrix (SSM) Heightmap Terrains
* **Computation**: The beat-synchronous recurrence matrix $`R_{i,j} = d(b_i, b_j)`$ (cosine distance on feature vectors) is computed using `librosa.segment.recurrence_matrix` with diagonal path enhancement (`librosa.segment.path_enhance`).
* **3D Mesh Generation**: In `pygfx`, the matrix $`R \in \mathbb{R}^{N \times N}`$ is rendered as an interactive 3D terrain mesh $`(X, Y, Z)`$ where elevation is $`Z(i, j) = 1.0 - R_{i, j}`$.
* **User Interaction**: Recurring themes and choruses form elevated 3D ridges, while contrast sections form valleys. Clicking any coordinate $`(i, j)`$ on the 3D surface positions Playhead A to beat $`i`$ and Playhead B to beat $`j`$ on the dual audition decks for instant A/B comparative listening.

> **Assessment: later; the click, not the terrain.** The Song panel already shows the self-similarity matrix (cosine, in the current space, on a true time grid), and the 3D surface panel already draws a song's spectrogram and vector measures as terrains (`gui/spectrogram3d.py`), which could take the matrix too. A height adds little to a colour image and hides parts of itself. The valuable part is the click: cell (i, j) puts beats i and j on two Audition decks for A/B, which can be added to the 2D matrix. The path enhancement is worth trying as an option of the matrix: it sharpens repeated passages.

### 8.2 Variable-Thickness Trajectory Tubes & Opacity Confidence
Rather than rendering trajectories as static lines, 441Hz extrudes them as 3D tube meshes.
* **Radius Modulation**: The tube radius $`r(t)`$ scales with beat-level spectral variance $`\sigma^2(t)`$:
  ```math
  r(t) = r_{\text{base}} \cdot \left(1.0 + \alpha \cdot \frac{\sigma^2(t)}{\sigma^2_{\max}}\right)
  ```
* **Opacity Mapping**: The mesh opacity $`\eta(t)`$ maps directly to the GMM/HMM posterior probability $`\gamma_t(q_t)`$:
  ```math
  \eta(t) = \text{clamp}\left(\gamma_t(q_t), 0.2, 1.0\right)
  ```
  Stable, homogeneous passages render as thin, opaque cylinders, whereas transitional or noisy passages swell into wide, translucent volumetric clouds.

> **Assessment: no.** Paths can already be coloured by state confidence (GMM and HMM states), and by song, time in song, state, speed or any scalar measure. Wide translucent tubes would hide the cloud and other songs' paths. They would also cost far more to draw than lines, and need sorting for transparency, against a cloud that is drawn additively. If a second channel is wanted, a line width that varies along the path is a cheaper experiment.

### 8.3 Attractor-Guided Algorithmic Walks
Extending the automated **Walks** engine, users can place interactive **Attractor Pins** $`A_k \in \mathbb{R}^3`$ in the 3D viewport.
* **Biased Candidate Scoring**: When navigating from current beat $`b_{\text{curr}}`$ to candidate beat $`b_{\text{next}}`$, the selection score balances audio continuity with target attraction:
  ```math
  \text{Score}(b_{\text{next}}) = \lambda \cdot d_{\text{space}}(b_{\text{curr}}, b_{\text{next}}) + (1 - \lambda) \cdot d_{\text{space}}(b_{\text{next}}, A_k)
  ```
  where $`\lambda \in [0, 1]`$ balances smooth transitions against steering force. This enables users to draw multi-point spatial paths ($`A_1 \rightarrow A_2 \rightarrow A_3`$) through the 3D sound space, generating seamless algorithmic medleys that gradually evolve toward target sonorities.

> **Assessment: already built (M16), in another form.** Walks have an *anchor* (a cost for landing far from a set of beats, plus a *tether*: a cost for landing where the way back is much worse than usual) and *momentum*. *Journeys* go to a song or through waypoints (Ctrl+Shift+click in a 3D view), routed by a map of good joins (`walk.py`, `walk_map.py`; How it works §17). They work in the space's full coordinates rather than at 3D points: a point of the view stands for many different sounds, depending on the axes. One possible addition: a waypoint at an empty place of the view, taken as its nearest beats.

---

## 9. Layouts with Both Clear Clusters and Trustworthy Distances

### 9.1 The Problem
In use, the UMAP view separates clusters of segments very clearly, but its distances are unreliable: how far apart two clumps lie, and in which direction, mean little. The PCA view keeps distances, but its clusters overlap and are hard to make out.

No projection of a 16-dimensional cloud into three dimensions keeps both completely: it has to give up either neighbourhoods or distances somewhere. PCA's distances are also less faithful than they look: the three components shown carry only part of the variance (often well under half), so two beats close in the view may be far apart in the other 13 components. All of 441Hz's searches (similar sounds, passages, shadow, walks) use the full coordinates for that reason.

The aim is therefore a better trade-off, and a way to tell how far a view can be trusted.

### 9.2 UMAP Started from PCA, with densMAP
UMAP refines a starting layout (`init`), by default a spectral embedding of its neighbour graph. Starting it from the space's first three components (scaled to UMAP's usual range) keeps PCA's large-scale arrangement, while UMAP pulls the clusters tight. With `densmap=True` it also keeps each region's local density: a dense clump stays small and a diffuse one stays spread, which plain UMAP evens out.

> **Built (M17, gui-plan.md; How it works §10).** Assessment before building: the spike corrected the expectation: the **PCA start** gives the same layout quality as the spectral start but 10–20 times faster; **densMAP** is what keeps distances (Spearman ρ over far pairs from 0.26–0.31 to 0.47–0.53; on *All music*, ρ 0.74 overall against PCA's 0.76) for a small loss of neighbours. densMAP cannot place points not fitted (umap-learn's `transform` refuses it), so beats outside the fitted sample are placed from their nearest fitted beats in the full space, which works as well as `transform` for plain UMAP. No new dependency; about 47 s for 1.1 million beats on 8 cores.

### 9.3 Measuring a Layout's Distortion
On a sample of non-silent beats (a few thousand), compare the layout with the space's full coordinates:
- **Neighbourhood preservation**: of each beat's k nearest neighbours in the full space (k = 10 or 30), the share that are also among its k nearest in the layout (or trustworthiness / continuity, which weigh the intruders by rank).
- **Distance preservation**: the Spearman rank correlation between the pairwise distances in the full space and in the layout; computed over all pairs and over far pairs only, to see whether the large-scale layout holds.

Shown as one or two numbers in the status line (as the share of variance is for PCA), and optionally as a per-beat *distortion* colour (the share of a beat's neighbours that are false), so a view shows where it misleads.

> **Built (M17)**: neighbours kept and ρ / ρ far, shown in the 3D view's status line and beside the PC1–3 and layout presets (one per layout since M18); the per-beat colour is left for later. Assessment before building: cheap (a sample, `cdist`), Qt-free, testable; computed when a layout is fitted and stored with the space's description. It turns the choice between §9.2, §9.4 and §9.5 into a measurement on the user's own library, in the spirit of How it works.

### 9.4 Two-Level Layout: State Centres and Offsets
1. Place the $`K`$ state centres by metric MDS on their distances in the full space. With 64 points it is exact and cheap, and its stress says how faithful it is.
2. Place each beat at its state's place plus its own offset from the centre, from a PCA of the offsets (within the state, or shared by all states), scaled down so that states do not overlap.

Distances between states are then as faithful as MDS allows, and the clusters are the sound states themselves: the same vocabulary as the State map, the timelines and the walks.

> **Tested: no.** Assessment before testing: new code, but small (MDS of 64 points, a PCA of the offsets); it depends on the states: with k-means, the clusters drawn are whatever the states are, including boundaries through the middle of a real clump.
>
> **Spike** (2026-12-14; the measures of §9.3; the user's library, "all" spaces of *Lemon Twigs*, 40 099 beats, and *All music*, 1.1 million beats, 64 k-means states each). Centres by metric MDS (SMACOF, 8 starts); offsets from the centre projected by one PCA shared by all states, scaled by 1, 0.5, 0.25 or 0.1 (1 = the space's units). The 64 centres do not fit well in three dimensions (stress 0.18). Offsets at full scale blur the states into one cloud (6 % of neighbours kept on *Lemon Twigs*, ρ far 0.38); scaled down, the measures level off at 16 % and ρ far 0.48–0.49 on *Lemon Twigs*, 13 % and 0.41 on *All music*: below densMAP's distances (ρ far 0.45 and 0.54) and, on the smaller selection, its neighbours (20 %). Seen, it is 64 separate blobs, i.e. the State map of the 3D view with its beats around each state: clusters by construction, not found in the data. Instant to compute, but nothing the existing views do not show better.

### 9.5 Other Methods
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
> **Built (M18, gui-plan.md; How it works §10)**: every space can have any of the four layouts, all dependencies installed (not an optional extra); t-SNE's exaggeration (1–30) and dof (0.1–10) are set in the Fit dialog and in *Compute layouts*; placement as the second spike found: the mean for UMAP, densMAP and PaCMAP, the nearest for t-SNE, the neighbours found once per job.

---

## 10. Beats in a Space of Sound States

### 10.1 The Idea
Every non-silent beat has a sound state. Describing each beat by its relation to the $`K`$ states (32 or 64) gives another space of the same beats, to project by PCA or UMAP into the 3D view. What it shows depends on the description chosen; four are possible.

### 10.2 Representations
1. **One-hot**: each beat is the indicator of its state. Every beat of a state falls on one point: the view shows $`K`$ points, which is the existing State map. Nothing new.
2. **Posteriors**: each beat is the vector of its state probabilities (GMM or HMM). Beats near a boundary lie between their states, along threads joining the states the model confuses: a picture of how ambiguous the vocabulary is. Most beats are nearly certain, so they gather at the $`K`$ corners.
3. **Context**: each beat is the share of each state among the beats around it (a window of ±8 beats, say, weighted by duration), square-rooted so Euclidean distance is the Hellinger distance (as the Map does for songs). A beat's place then reflects its passage, not only its own sound: paths become smooth and structural, a verse staying in one region and a chorus moving to another. It is the section space of §2 as a moving window, at beat resolution.
4. **Transitions**: the states are laid out from the transition matrix (a spectral or diffusion embedding of the $`K`$-node graph of state changes), and each beat placed at its state's place (spread a little by its posterior or its offset). Closeness then means "tends to follow" rather than "sounds alike": a map of how the music moves rather than of what it sounds like.

### 10.3 Integration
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
> **Built (M19, gui-plan.md; How it works §11, Context spaces)**: context spaces as designed (hard shares, ±8 by default, 2–32), fitted from the Fit dialog's *Context* kind, with their own states and layouts, refitted after their source when its states change.
>
> **Posteriors, measured** (*Lemon Twigs*, the "all" space, 64 states, in memory; about 30 s a fit): the probability of each beat's assigned state, from a Gaussian mixture, has median 0.96 (10 % of beats below 0.59; 53 % at 0.95 or more; 11 % below 0.6); from the sticky HMM median 0.99 (10 % below 0.66; 67 % at 0.95 or more; 7 % below 0.6). A posterior space would put half the beats or more on 64 points (the State map again) and the rest on threads between the pairs of states the model confuses: what it adds is *which states blur into which*, which needs no space. Storing the posteriors costs 64 numbers a beat (about 140 MB for 1.1 million beats in half precision, beside the space's 144 MB), for Gaussian-mixture and HMM states only (the standard spaces use k-means), and soft state shares already did worse than hard ones as a context (spike above). **Kept as later**; if wanted, a cheaper form: keep each beat's **second most likely state and its probability** (2 numbers a beat, about 9 MB), for an ambiguity colour, state-map links weighted by confusion and a "state 12, or 40 at 30 %" in the hover note. Its gain over the confidence colour that exists is small.

---

## 11. References

### Music Information Retrieval & Signal Processing
1. McFee, B., Raffel, C., Liang, D., Ellis, D. P., McVicar, M., Battenberg, E., & Nieto, O. (2015). *librosa: Audio and music signal analysis in Python*. In Proceedings of the 14th Python in Science Conference (SciPy 2015), pp. 18-25.
2. Librosa Development Team (2024). *Structure and segmentation — librosa 1.0.1 documentation*.
3. Müller, M., & AudioLabs Erlangen (2021). *Self-Similarity Matrix (SSM) in Music Structure Analysis*. Fundamentals of Music Processing (FMP Notebooks), Chapter 4.2.

### Structural Segmentation & Discriminant Models
4. McFee, B., & Ellis, D. P. (2014). *Learning to segment songs with ordinal LDA*. In IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2014), pp. 4190-4194.

### Manifold Learning & Dimensionality Reduction Literature
5. Lo, C. (2015). *Nonlinear Dimensionality Reduction for Music Feature Extraction*. Department of Computer Science, University of Toronto, CSC2515 Technical Report.
6. CEUR Workshop Proceedings (2020). *Comparison of Dimensionality Reduction Techniques on Audio Signals*. CEUR Vol-2718, Paper 04.
7. PMC Machine Learning Journal (2025). *Comprehensive review of dimensionality reduction algorithms: challenges, limitations, and innovative solutions*. PubMed Central, PMC12453773.
8. arXiv Computer Vision and Machine Learning (2025). *A Survey: Potential Dimensionality Reduction Methods*. arXiv:2502.11036.
9. Tellurion Interactive Development (2024). *Dimensionality Reduction: PCA vs Isomap vs t-SNE*. Interactive Manifold Analysis.
10. Research Synthesis (2026). *Informe de investigación: Métodos de Reducción de Dimensionalidad Alternativos para Audio y MIR*.
11. Narayan, A., Berger, B., & Cho, H. (2021). *Assessing single-cell transcriptomic variability through density-preserving data visualization* (densMAP). Nature Biotechnology, 39, 765–774.
12. Wang, Y., Huang, H., Rudin, C., & Shaposhnik, Y. (2021). *Understanding How Dimension Reduction Tools Work: An Empirical Approach to Deciphering t-SNE, UMAP, TriMAP, and PaCMAP for Data Visualization*. Journal of Machine Learning Research, 22(201), 1–73.
13. Böhm, J. N., Berens, P., & Kobak, D. (2022). *Attraction-Repulsion Spectrum in Neighbor Embeddings*. Journal of Machine Learning Research, 23(95), 1–32.
14. Kobak, D., Linderman, G., Steinerberger, S., Kluger, Y., & Berens, P. (2019). *Heavy-tailed kernels reveal a finer cluster structure in t-SNE visualisations*. ECML PKDD 2019 (t-SNE's degrees of freedom, §9.5).
15. Poličar, P. G., Stražar, M., & Zupan, B. (2024). *openTSNE: A Modular Python Library for t-SNE Dimensionality Reduction and Embedding*. Journal of Statistical Software, 109(3).

### Harmony
16. Harte, C., Sandler, M., & Gasser, M. (2006). *Detecting harmonic change in musical audio*. Proceedings of the 1st ACM Workshop on Audio and Music Computing Multimedia, pp. 21–26 (the Tonnetz of §5).
