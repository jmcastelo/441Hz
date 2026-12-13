# Architectural Extensions, Manifold Learning Paradigms, and Technical Proposals for 441Hz

This document outlines advanced architectural enhancements, mathematical formulations, alternative manifold learning techniques, and 3D visualization paradigms for the **441Hz** music exploration and MIR (Music Information Retrieval) ecosystem. Building upon the beat-synchronous extraction pipeline, 64-state quantization models (GMM / Sticky HMM), and rendering engines (`pygfx` and `pyqtgraph`), these proposals extend 441Hz from beat-level trajectory mapping into higher-order structural, harmonic, timbral, and dynamic exploratory domains.

---

## 1. System Context & Baseline Architecture

As detailed in the 441Hz core documentation, the system processes monophonic 22,050 Hz audio through a beat-synchronous feature extraction pipeline:
- **Beat Tracking**: `librosa.beat.beat_track` isolates individual rhythmic beats $b_m$.
- **Feature Extraction**: Each beat is described by 5 vector features—64-band Mel spectral shape, 12-class chroma, 84-class pitch (7 octaves), 12-class bass chroma (below C3), and 19 MFCC coefficients—alongside 10 scalar features (loudness, brightness, noisiness, rhythmic activity, pitch register, pitch spread, and their internal variations).
- **Space Fitting**: Features are standardized (zero mean, unit variance) and block-weighted by $1/\sqrt{n}$ before dimensional compression via 16D PCA or 3D UMAP.
- **Sound States**: Non-silent beats ($> -50\text{ dB}$) are quantized into $K=64$ discrete sound states using K-Means, Gaussian Mixture Models (GMM), or a Sticky Hidden Markov Model (HMM) with transition persistence ($p_{\text{stay}} = 0.9$) solved via the Viterbi algorithm.

The extensions proposed below build directly upon this foundation.

---

## 2. Structural Section Mapping via 64D State Vector Projections

### Conceptual Framing & Objective
While beat-level trajectories capture fine-grained transitions, higher-level musical architecture (verses, choruses, bridges, solos) operates on multi-bar structural segments. This proposal introduces a macro-level feature space where each structural segment is represented as a normalized 64-dimensional occupation vector across the global sound state vocabulary.

### Algorithmic & Mathematical Specification
1. **Structural Segmentation**: Songs are partitioned into structural segments $S_k$ using agglomerative clustering (`librosa.segment.agglomerative`) or fixed structural windows (e.g., 16 beats).
2. **State Occupation Histogram**: For a segment $S_k$ containing $N_k$ beats, each beat $b_m \in S_k$ is assigned a discrete sound state $q_m \in \{1, 2, \dots, 64\}$ via the Sticky HMM model. The segment feature vector $v_k \in \mathbb{R}^{64}$ is calculated as:
   $$v_k[i] = \frac{1}{N_k} \sum_{m=1}^{N_k} \mathbb{I}(q_m = i), \quad \text{for } i \in \{1, \dots, 64\}$$
3. **Dimensionality Reduction ($64\text{D} \rightarrow 3\text{D}$)**: The matrix $V \in \mathbb{R}^{K \times 64}$ containing segment vectors across the music library is projected into a dedicated 3D space using PCA or UMAP.

### Analytical Value & UI Integration
* **Structural Clustering**: Structural units (e.g., all chorus sections or guitar solos across a library) cluster in specific 3D regions based on state composition.
* **Macroscopic Trajectories**: Users can toggle between **Beat Space** (micro-level beat curves) and **Section Space** (macro-level trajectories connecting section centroids).

---

## 3. Advanced Manifold Learning & Dimensionality Reduction Extensions

While PCA and UMAP form the baseline in 441Hz, integrating alternative non-linear manifold learning techniques unlocks specialized analytical modes:

### 3.1. t-SNE & Parametric t-SNE (Timbral Micro-Island Maps)
* **Mathematical Foundation**: t-Distributed Stochastic Neighbor Embedding minimizes the Kullback-Leibler divergence between joint probabilities $p_{ij}$ in high-dimensional space and Student-t distributed probabilities $q_{ij}$ in 3D:
  $$KL(P \parallel Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$
* **Parametric Extension**: Standard t-SNE is non-parametric and cannot project new points. Parametric t-SNE trains a deep feedforward neural network to learn a continuous mapping $f: \mathbb{R}^D \to \mathbb{R}^3$.
* **Application in 441Hz**: Creates sharp, isolated 3D "islands" of homogeneous timbres (e.g., heavy distortion, solo vocals, acoustic passages). Real-time parametric projections allow incoming audio streams and Shadow Voice journeys to jump exclusively between distinct timbral continents.

### 3.2. Isomap (Unrolled Geodesic Structural Ribbons)
* **Mathematical Foundation**: Isometric Feature Mapping constructs a $k$-nearest neighbor graph $G$ and computes shortest-path geodesic distances $d_G(i, j)$ using Dijkstra's or Floyd-Warshall's algorithm, followed by Classical Multidimensional Scaling (MDS):
  $$\min_Y \sum_{i, j} \left( d_G(i, j) - \| y_i - y_j \|_2 \right)^2$$
* **Application in 441Hz**: Unlike linear PCA projection—which can cause self-intersecting trajectories when folding complex non-linear structures—Isomap "unrolls" the underlying manifold. Song trajectories form continuous, non-overlapping 3D ribbons where section transitions flow as natural geodesic curves.

### 3.3. Kernel PCA (Orbital Tonal Spaces & Circle of Fifths)
* **Mathematical Foundation**: Projects input vectors into a high-dimensional Feature Space $\mathcal{F}$ via a kernel function $K(x_i, x_j) = \langle \Phi(x_i), \Phi(x_j) \rangle$ (such as Radial Basis Function or Cosine kernels) before computing principal components.
* **Application in 441Hz**: Applying Cosine-Kernel PCA to 12D chroma or 84D pitch vectors projects tonal movement around a 3D harmonic torus. Songs modulating through relative keys trace orbital paths matching the Circle of Fifths.

### 3.4. Supervised Ordinal LDA (McFee & Ellis Structural Segmentation)
* **Mathematical Foundation**: Ordinal Linear Discriminant Analysis finds a linear projection matrix $W$ that maximizes the ratio of between-section variance to within-section variance while preserving temporal ordinal constraints between adjacent structural blocks.
* **Application in 441Hz**: Provides a specialized Space Fitting preset that removes intra-section jitter. Beat trajectories collapse into crisp, piecewise linear transitions between section centroids.

### 3.5. Variational Autoencoders ($\beta$-VAE Latent Synthesizer)
* **Mathematical Foundation**: Encodes audio features into a probabilistic latent distribution $q_\phi(z|x) = \mathcal{N}(\mu, \sigma^2)$, optimizing the Evidence Lower Bound (ELBO) with a disentanglement weight $\beta$:
  $$\mathcal{L}(\theta, \phi; x) = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - \beta \cdot D_{\text{KL}}(q_\phi(z|x) \parallel p(z))$$
* **Application in 441Hz**: Generates an interpretable 3D latent space where axes correlate with orthogonal sonic properties (e.g., spectral warmth, harmonic dissonance, percussive attack). Users can click any unpopulated 3D coordinate to synthesize hybrid audio timbres via the decoder network.

### 3.6. Non-Negative Matrix Factorization (NMF Layer Deconstruction)
* **Mathematical Foundation**: Decomposes a non-negative spectrogram matrix $V \in \mathbb{R}_{\ge 0}^{F \times T}$ into basis components $W$ and activations $H$:
  $$V \approx W H, \quad \text{subject to } W \ge 0, H \ge 0$$
* **Application in 441Hz**: Extends harmonic-percussive separation to multi-instrument layer deconstruction. Users can view independent 3D trajectories for basslines, lead melodies, and drum tracks within the same song.

### 3.7. MDS & PaCMAP (Global Sound Vocabulary Maps)
* **Mathematical Foundation**: Pairwise Controlled Manifold Approximation and Projection (PaCMAP) optimizes loss across three neighbor pairs (near, mid-near, and random pairs) to balance local clustering with global topology.
* **Application in 441Hz**: Applied to Jensen-Shannon divergence matrices calculated over 64D state occupation histograms, mapping library tracks according to shared sound vocabularies regardless of tempo or arrangement.

---

## 4. Harmonic Tension & 6D Tonnetz Space Integration

### Conceptual Framing & Objective
Standard 12-bin chromagrams capture pitch class distributions but mask subtle harmonic relationships, tonal centers, and tension. Integrating the 6-dimensional **Tonnetz** representation provides specialized spatial fittings that highlight harmonic stability, modulation distance, and tonal flux.

### Algorithmic & Mathematical Specification
1. **Feature Extraction**: Using `librosa.feature.tonnetz`, beat-synchronous chroma vectors $c \in \mathbb{R}^{12}$ are projected onto a 6D tonal centroid space derived from the pitch-class dyad/triad lattice:
   * Dimensions 1–2: Perfect fifths lattice ($r_5 \cos \theta_5, r_5 \sin \theta_5$)
   * Dimensions 3–4: Minor thirds lattice ($r_3 \cos \theta_3, r_3 \sin \theta_3$)
   * Dimensions 5–6: Major thirds lattice ($r_m \cos \theta_m, r_m \sin \theta_m$)
2. **Harmonic Tension Metric**: Tonal distance between consecutive beats $b_t$ and $b_{t+1}$ in Tonnetz space provides a continuous scalar for harmonic flux:
   $$\Delta T(t) = \| \text{Tonnetz}(b_{t+1}) - \text{Tonnetz}(b_t) \|_2$$

### Analytical Value & UI Integration
* **Dedicated Harmonic Space Fitting**: A Space Fitting preset (*Harmonic Tonnetz Space*) exposes tonal shifts independently of timbral variations.
* **Color-Coded Tension Overlays**: Beat trajectories in the 3D viewport are color-mapped according to harmonic tension $\Delta T(t)$, emphasizing key changes and dissonant transitions.

---

## 5. Dual Harmonic-Percussive Separated Spaces (HPSS)

### Conceptual Framing & Objective
Songs often exhibit distinct structural properties in their rhythm section versus their melodic instrumentation. Applying Harmonic-Percussive Source Separation (HPSS) prior to beat-synchronous extraction enables 441Hz to generate dual, decoupled spatial representations.

### Algorithmic & Mathematical Specification
1. **Signal Separation**: Prior to feature extraction, the audio signal $y(t)$ is decomposed into harmonic component $y_H(t)$ and percussive component $y_P(t)$ using median-filtering on the STFT magnitude spectrogram (`librosa.decompose.hpss`).
2. **Dual Extraction Pipeline**:
   * **Harmonic Stream**: $y_H(t) \rightarrow$ Pitch, Chroma, Tonnetz, and Spectral Centroid.
   * **Percussive Stream**: $y_P(t) \rightarrow$ MFCCs, Spectral Flux, Novelty, and Rhythmics.
3. **Dual Space Fitting**: Separate PCA/UMAP transformations are calculated for $Y_H$ and $Y_P$.

### Analytical Value & UI Integration
* **Split Viewport / Dual Trajectories**: Users can view the **Melodic/Harmonic Trajectory** side-by-side with the **Rhythmic/Percussive Trajectory**.
* **Targeted Match Exploration**: Enables querying whether two tracks match rhythmically (drum grooves) versus harmonically (chord progressions).

---

## 6. Markov Transition Entropy & Structural Complexity Metrics

### Conceptual Framing & Objective
The Sticky HMM model in 441Hz yields a $64 \times 64$ transition probability matrix $P$ for each song. Quantifying the entropy of this transition matrix provides a single scalar metric representing structural unpredictability and compositional complexity.

### Algorithmic & Mathematical Specification
1. **Transition Matrix Estimation**: For a song with state sequence $Q = (q_1, q_2, \dots, q_T)$, empirical transition probabilities $P_{ij} = P(q_{t+1} = j \mid q_t = i)$ are computed with Laplace smoothing.
2. **Stationary Distribution & Entropy Calculation**:
   * Compute the stationary distribution vector $\pi$ satisfying $\pi P = \pi$.
   * Calculate the **Markov Transition Entropy** $H(P)$:
     $$H(P) = -\sum_{i=1}^{64} \pi_i \sum_{j=1}^{64} P_{ij} \log_2 (P_{ij})$$

### Analytical Value & UI Integration
* **Library Filtering & Sorting**: Track libraries can be sorted by Structural Complexity $H(P)$. Repetitive tracks exhibit low entropy ($H(P) \to 0$), whereas progressive or improvisational compositions exhibit high entropy.
* **Radar Chart Metadata**: $H(P)$ is displayed alongside loudness, brightness, and rhythmic activity in track comparison panels.

---

## 7. 3D Self-Similarity Matrix (SSM) Heightmaps & Terrains

### Conceptual Framing & Objective
Self-Similarity Matrices (SSMs) are traditionally visualized as 2D heatmaps. Elevating the SSM into a 3D terrain heightmap in `pygfx` creates an intuitive visualization of structural repetition and contrast.

### Algorithmic & Mathematical Specification
1. **SSM Computation**: Compute beat-synchronous recurrence matrix $R_{i,j} = d(b_i, b_j)$ using cosine distance on weighted feature vectors.
2. **Heightmap Mesh Generation**: Convert matrix indices $(i, j)$ into an $N \times N$ spatial grid $(X, Y)$ with elevation $Z(i, j) = 1.0 - R_{i,j}$.
3. **Filtering & Enhancement**: Apply diagonal path enhancement via Librosa's path filtering (`librosa.segment.path_enhance`) to accentuate repeating structural diagonals.

### Analytical Value & UI Integration
* **Navigable 3D Terrain**: Repeating choruses form parallel elevated ridges; uniform verses form flat plateaus; transitions form sharp ravines.
* **Interactive Playback Scrubbing**: Clicking anywhere on the 3D heightmap sets dual audition deck playheads to beat $i$ and beat $j$, facilitating instantaneous A/B comparison of recurring passages.

---

## 8. Variable-Thickness Trajectory Tubes for Dynamics & Confidence

### Conceptual Framing & Objective
Rendered beat trajectories in 3D space currently use static line widths. Modulating trajectory tube geometry based on audio dynamics or state assignment confidence provides immediate visual feedback on stability versus turbulence.

### Algorithmic & Mathematical Specification
1. **Tube Geometry Generation**: Render trajectories as 3D tube meshes (extruded circles along the spline path).
2. **Radius Modulation**: The tube radius $r(t)$ at beat $t$ is parameterized by beat-level spectral variance $\sigma^2(t)$ or HMM posterior probability $\gamma_t(q_t)$:
   $$r(t) = r_{\text{base}} \cdot \left(1.0 + \alpha \cdot \frac{\sigma^2(t)}{\sigma^2_{\max}}\right)$$
3. **Opacity Mapping**: Passages with low GMM/HMM classification confidence render as translucent clouds, whereas high-confidence states render as solid cylinders.

### Analytical Value & UI Integration
* **Visualizing Energy & Friction**: Ambient passages appear as thin, crisp wires, while crescendos, breakdown drops, or noisy transitions swell into wide, textured cylinders.

---

## 9. Attractor-Guided Algorithmic Walks

### Conceptual Framing & Objective
The existing **Walks** feature generates seamless medleys by traversing nearest-neighbor join points. Introducing interactive "Attractor Pins" in 3D space allows users to steer automated musical journeys toward desired sonic destinations.

### Algorithmic & Mathematical Specification
1. **Attractor Definition**: User places a 3D coordinate $A \in \mathbb{R}^3$ or selects a target Sound State $q_{\text{target}}$ in the viewport.
2. **Biased Graph Traversal**: When selecting the next candidate beat $b_{\text{next}}$ from the current beat $b_{\text{curr}}$, candidate scores combine local continuity with target attraction:
   $$\text{Score}(b_{\text{next}}) = \lambda \cdot d_{\text{space}}(b_{\text{curr}}, b_{\text{next}}) + (1 - \lambda) \cdot d_{\text{space}}(b_{\text{next}}, A)$$
   where $d_{\text{space}}$ is the Euclidean distance in the active 3D projection, and $\lambda \in [0, 1]$ controls attraction strength.

### Analytical Value & UI Integration
* **Interactive Journey Planning**: Users can map out multi-point spatial waypoints ($A_1 \to A_2 \to A_3$), allowing 441Hz to synthesize an algorithmic playlist that smoothly transitions from energetic percussive tracks to quiet harmonic ambient pieces.

---

## 10. References

### Software Architecture & Primary Documentation
1. Castelo, J. M. (2024). *441Hz: A slightly sharp music explorer*. GitHub Repository.
2. 441Hz Core Documentation (2024). *how-it-works.md: Internal Mechanics, Processing Pipeline, and Algorithmic Specifications of 441Hz*.
3. 441Hz User Documentation (2024). *user-guide.md: Comprehensive User Manual for 441Hz Music Explorer*.
4. Research Synthesis (2026). *Informe de investigación: Análisis de Audio y Estados de Sonido en 441Hz*.

### Music Information Retrieval & Signal Processing
5. McFee, B., Raffel, C., Liang, D., Ellis, D. P., McVicar, M., Battenberg, E., & Nieto, O. (2015). *librosa: Audio and music signal analysis in Python*. In Proceedings of the 14th Python in Science Conference (SciPy 2015), pp. 18-25.
6. Librosa Development Team (2024). *Structure and segmentation — librosa 1.0.1 documentation*.
7. Müller, M., & AudioLabs Erlangen (2021). *Self-Similarity Matrix (SSM) in Music Structure Analysis*. Fundamentals of Music Processing (FMP Notebooks), Chapter 4.2.

### Structural Segmentation & Discriminant Models
8. McFee, B., & Ellis, D. P. (2014). *Learning to segment songs with ordinal LDA*. In IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2014), pp. 4190-4194.

### Manifold Learning & Dimensionality Reduction Literature
9. Lo, C. (2015). *Nonlinear Dimensionality Reduction for Music Feature Extraction*. Department of Computer Science, University of Toronto, CSC2515 Technical Report.
10. CEUR Workshop Proceedings (2020). *Comparison of Dimensionality Reduction Techniques on Audio Signals*. CEUR Vol-2718, Paper 04.
11. PMC Machine Learning Journal (2025). *Comprehensive review of dimensionality reduction algorithms: challenges, limitations, and innovative solutions*. PubMed Central, PMC12453773.
12. arXiv Computer Vision and Machine Learning (2025). *A Survey: Potential Dimensionality Reduction Methods*. arXiv:2502.11036.
13. Tellurion Interactive Development (2024). *Dimensionality Reduction: PCA vs Isomap vs t-SNE*. Interactive Manifold Analysis.
14. Research Synthesis (2026). *Informe de investigación: Métodos de Reducción de Dimensionalidad Alternativos para Audio y MIR*.
