# Architectural Extensions, Advanced Manifold Learning, and Novel Exploratory Features for 441Hz

This document outlines a comprehensive technical specification for extending the **441Hz** music exploration software. Built upon beat-synchronous extraction, multi-measure vector spaces, 64-state quantization models (GMM / Sticky HMM), and interactive 3D viewports (`pygfx` / `pyqtgraph`), these proposals introduce novel manifold learning algorithms, generative latent spaces, macroscopic structural mappings, and advanced 3D visual interaction paradigms.

---

## 1. System Context & Baseline Architecture

The core processing pipeline of 441Hz standardizes raw audio inputs (mono, 22,050 Hz) and executes beat-synchronous feature extraction via `librosa.beat.beat_track`. For every detected beat pulse $b_t$, the system extracts a 12-descriptor feature vector:

* **Spectral Shape**: 64-band Mel-frequency energy representation.
* **Harmony / Chromagram**: 12 pitch classes ($C, C\sharp, \dots, B$).
* **Pitch Distribution**: 84-note representation spanning 7 octaves.
* **Bass Profile**: 12 pitch classes strictly below $C_3$ (130.81 Hz).
* **Timbre**: 19 Mel-Frequency Cepstral Coefficients (MFCCs).
* **Scalar Metrics (10 features)**: Loudness, brightness, noisiness, rhythmic activity, their 4 internal variance indicators (`*_var`), pitch register, and pitch spread.

Feature vectors across the library are standardized ($\mu=0, \sigma=1$) and block-weighted by $1/\sqrt{n_c}$ (where $n_c$ is the column count of the measure block) to prevent high-dimensional features like the 64-band Mel spectra from suppressing scalar dynamics. The standardized cloud is projected into a shared 16D space using Principal Component Analysis (PCA) or mapped to 3D via UMAP. Quantization over non-silent beats ($>-50\text{ dB}$) assigns each pulse to one of $K=64$ discrete **Sound States** using Gaussian Mixture Models (GMM) or Sticky Hidden Markov Models (Sticky HMM) with Viterbi decoding and a stay probability $p_{\text{stay}}=0.9$.

---

## 2. Macroscopic Structural Section Mapping (64D State Vectors)

### 2.1 Conceptual Framing & Objective
In the standard 441Hz viewport, tracks are visualized as continuous 3D trajectories of individual beat pulses. While beat-level mapping captures fine-grained timbral shifts, musical compositions are fundamentally organized into macroscopic structural sections (verses, choruses, bridges, solos). 

This module elevates the analysis by transforming variable-length structural sections into uniform **64-dimensional sound state occupation vectors**, allowing higher-level structural segments to be projected and analyzed as discrete points or macro-trajectories in 3D space.

### 2.2 Mathematical & Algorithmic Formulation
1. **Structural Segmentation**: Songs are partitioned into structural segments $S_k$ containing $N_k$ beats using agglomerative hierarchical clustering (`librosa.segment.agglomerative`) on beat-synchronous features, or through fixed $M$-beat structural windows (e.g., $M=16$ or $M=32$ beats).
2. **State Occupation Vector Construction**: For a segment $S_k$, let $q_m \in \{1, 2, \dots, 64\}$ represent the discrete sound state assigned to beat $m \in S_k$ by the Sticky HMM model. The 64D occupation vector $v_k \in \mathbb{R}^{64}$ is defined as:
   $$v_k[i] = \frac{1}{N_k} \sum_{m=1}^{N_k} \mathbb{I}(q_m = i), \quad \text{for } i \in \{1, \dots, 64\}$$
   where $\mathbb{I}(\cdot)$ is the indicator function. To prevent zero-frequency artifacts during distance calculations, Laplace smoothing is applied:
   $$\tilde{v}_k[i] = \frac{\sum_{m=1}^{N_k} \mathbb{I}(q_m = i) + \alpha}{N_k + 64\alpha}, \quad \text{with } \alpha = 0.01$$
3. **Inter-Segment Distance Metric**: The dissimilarity between two structural segments $S_a$ and $S_b$ is computed using the Jensen-Shannon divergence ($D_{JS}$):
   $$D_{JS}(\tilde{v}_a \parallel \tilde{v}_b) = \frac{1}{2} D_{KL}(\tilde{v}_a \parallel M) + \frac{1}{2} D_{KL}(\tilde{v}_b \parallel M), \quad M = \frac{1}{2}(\tilde{v}_a + \tilde{v}_b)$$
   where $D_{KL}(P \parallel Q) = \sum_i P(i) \log_2 \left(\frac{P(i)}{Q(i)}\right)$.
4. **Dimensionality Reduction ($64\text{D} \rightarrow 3\text{D}$)**: The matrix $V \in \mathbb{R}^{K_{total} \times 64}$ containing occupation vectors for all segments across the library is projected into a 3D coordinate space using PCA, UMAP, or Metric MDS.

### 2.3 UI & Analytical Integration
* **Structural Section Clustering**: In the 3D viewport, choruses, guitar solos, or ambient intro passages across completely different songs cluster together based on their 64D state profile.
* **Macro-Trajectory Navigation**: Users can toggle between **Beat Space** (micro-level pulse trajectory) and **Section Space** (macro-level trajectory connecting section centroids), simplifying structural comparisons across multi-album libraries.

---

## 3. Advanced Manifold Learning & Topology-Preserving Projections

While linear PCA preserves global variance and UMAP balances local/global relationships, integrating specialized manifold learning algorithms expands 441Hz with targeted analytical vistas.

### 3.1 t-SNE & Parametric t-SNE (Micro-Timbral Continent Visor)
* **Mathematical Specification**: t-Distributed Stochastic Neighbor Embedding (t-SNE) converts high-dimensional Euclidean distances between feature vectors into conditional probabilities:
  $$p_{j|i} = \frac{\exp(-\|x_i - x_j\|^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-\|x_i - x_k\|^2 / 2\sigma_i^2)}$$
  In the 3D map space, it uses a Student-t distribution with one degree of freedom to compute low-dimensional probabilities $q_{ij}$:
  $$q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k} \sum_{l \neq k} (1 + \|y_k - y_l\|^2)^{-1}}$$
  The projection minimizes the Kullback-Leibler divergence $KL(P \parallel Q) = \sum_i \sum_j p_{ij} \log \left(\frac{p_{ij}}{q_{ij}}\right)$.
* **Parametric Extension**: Standard t-SNE is non-parametric and cannot project new data points without recomputing the entire dataset. By training a shallow Multi-Layer Perceptron (MLP) feed-forward network $f_\theta: \mathbb{R}^D \rightarrow \mathbb{R}^3$ using the t-SNE KL-divergence loss, 441Hz can project incoming streaming beats or new audio files in real time without retraining.
* **Analytical Value**: Forces tight, highly separated 3D "continents" of identical timbral properties (e.g., pure drum solos, heavily distorted guitar riffs, acoustic vocals). Allows the **Shadow Voice** and **Walks** algorithms to restrict jumps exclusively within cohesive timbral islands.

### 3.2 Isomap (Unrolled Geodesic Song Ribbons)
* **Mathematical Specification**: Isometrically Feature Mapping (Isomap) constructs a $k$-nearest neighbor graph $G$ over all beat vectors $X$. The distance between nodes $i$ and $j$ is calculated as the shortest geodesic path $d_G(i, j)$ along the graph using Dijkstra's or Floyd-Warshall algorithm. Classical Multidimensional Scaling (MDS) is then applied to the geodesic distance matrix $D_G$:
  $$\tau(D_G) = -\frac{1}{2} H (D_G^{\circ 2}) H, \quad H_{ij} = \delta_{ij} - \frac{1}{N}$$
  where $H$ is the centering matrix.
* **Analytical Value**: Linear PCA often causes complex, looping song trajectories to overlap or intersect in 3D due to rigid linear plane projections. Isomap "unrolls" non-linear manifolds, unfolding song structures into smooth 3D ribbons where section transitions flow naturally without artificial self-intersections.

### 3.3 Kernel PCA (Harmonic Circle-of-Fifths Orbital Projection)
* **Mathematical Specification**: Kernel PCA maps feature vectors $x_i$ into a high-dimensional reproducing Kernel Hilbert Space (RKHS) via $\Phi(x)$, evaluating inner products through a kernel function $K(x_i, x_j) = \langle \Phi(x_i), \Phi(x_j) \rangle$. For harmonic representations (12D Chroma or 84D Pitch), a Cosine Kernel or Radial Basis Function (RBF) Kernel is used:
  $$K_{RBF}(x_i, x_j) = \exp(-\gamma \|x_i - x_j\|^2), \quad K_{Cos}(x_i, x_j) = \frac{x_i^T x_j}{\|x_i\| \|x_j\|}$$
  The centered Gram matrix $\tilde{K} = K - 1_N K - K 1_N + 1_N K 1_N$ is solved for its top 3 eigenvectors.
* **Analytical Value**: Linear projections struggle to represent cyclic harmonic relationships. Kernel PCA maps 12D chromagrams into an orbital 3D torus or ring structure that aligns directly with the **Circle of Fifths**, causing tonal modulations to appear as smooth orbital shifts around a central axis.

### 3.4 Ordinal Linear Discriminant Analysis (OLDA - Supervised Structural Jump Spaces)
* **Mathematical Specification**: Developed by McFee & Ellis for music segmentation, OLDA calculates a linear projection matrix $W$ that maximizes the ratio of between-segment scatter $S_B$ to within-segment scatter $S_W$, incorporating ordinal time constraints:
  $$S_B = \sum_{k=1}^K N_k (\mu_k - \mu)(\mu_k - \mu)^T, \quad S_W = \sum_{k=1}^K \sum_{x \in S_k} (x - \mu_k)(x - \mu_k)^T$$
  The optimal projection solves the generalized eigenvalue problem $S_B W = \lambda S_W W$.
* **Analytical Value**: Strips out micro-timbral fluctuations within a single verse or chorus, rendering the 3D trajectory as a clean sequence of polygonal jumps between structural sections.

### 3.5 PaCMAP & MDS (Global Sound Vocabulary Maps)
* **Mathematical Specification**: Pairwise Controlled Manifold Approximation and Projection (PaCMAP) optimizes low-dimensional placements using three types of point pairs: near pairs (local structure), mid-near pairs, and far pairs (global structure). Multidimensional Scaling (MDS) minimizes Stress:
  $$\text{Stress}(Y) = \sqrt{\frac{\sum_{i < j} (d_{ij}(X) - d_{ij}(Y))^2}{\sum_{i < j} d_{ij}(X)^2}}$$
* **Analytical Value**: Applied to the $64 \times 64$ distance matrix between all tracks in the library, PaCMAP/MDS generates an global library map where songs sharing similar sound vocabularies group together, regardless of tempo or arrangement differences.

---

## 4. Generative Latent Models & Unsupervised Feature Factorization

### 4.1 $\beta$-Disentangled Variational Autoencoders ($\beta$-VAE)
* **Mathematical Specification**: A $\beta$-VAE encodes beat vectors $x$ into a 3D continuous latent space $z \sim q_\phi(z|x) = \mathcal{N}(\mu_\phi(x), \Sigma_\phi(x))$ and reconstructs them via $p_\theta(x|z)$. The training objective maximizes the Evidence Lower Bound (ELBO):
  $$\mathcal{L}(\theta, \phi; x, \beta) = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - \beta \cdot D_{KL}(q_\phi(z|x) \parallel p_\eta(z))$$
  Setting $\beta > 1$ forces the latent dimensions $z = [z_1, z_2, z_3]^T$ to become statistically independent and semantically interpretable.
* **Analytical & Generative Value**:
  * **Interpretable 3D Axes**: $z_1$ automatically isolates Harmonic Dissonance, $z_2$ Percussive Energy, and $z_3$ Spectral Brightness.
  * **Generative Timbral Synthesis**: Clicking any empty region in the 3D space allows the decoder network $p_\theta(x|z)$ to synthesize a novel, synthetic audio frame representing the exact hybrid timbre of that spatial coordinate.

### 4.2 Non-Negative Matrix Factorization (NMF Stem Decompositions)
* **Mathematical Specification**: Spectrogram magnitude matrices $V \in \mathbb{R}_{\ge 0}^{F \times T}$ are factorized into non-negative dictionary bases $W \in \mathbb{R}_{\ge 0}^{F \times K}$ and temporal activations $H \in \mathbb{R}_{\ge 0}^{K \times T}$ via multiplicative update rules minimizing Kullback-Leibler divergence or Frobenius norm:
  $$\min_{W, H \ge 0} \|V - WH\|_F^2 + \lambda_W \|W\|_1 + \lambda_H \|H\|_1$$
* **Analytical Value**: Enables multi-stem 3D trajectories: 441Hz can display separate, color-coded 3D spatial curves for the **Harmonic/Melodic Stem** (guitars/synths), **Percussive Stem** (drums), and **Vocal Stem** simultaneously within the same viewport.

---

## 5. Harmonic Tension & 6D Tonnetz Space Integration

### 5.1 Conceptual Framing
Standard 12D chromagrams measure pitch class energy but fail to capture tonal center proximity, harmonic consonances, and key modulations. By integrating the 6-dimensional **Tonnetz** (tonal centroid space), 441Hz can quantify and visualize continuous harmonic tension.

### 5.2 Mathematical Formulation
1. **Tonnetz Projection**: Chromagram vectors $c \in \mathbb{R}^{12}$ are projected onto a 6D space representing pitch-class relationships on a topological torus:
   $$\phi(c) = \frac{1}{\|c\|_1} \sum_{l=0}^{11} c[l] \cdot \left[\cos\left(l \cdot \frac{7\pi}{6}\right), \sin\left(l \cdot \frac{7\pi}{6}\right), \cos\left(l \cdot \frac{3\pi}{2}\right), \sin\left(l \cdot \frac{3\pi}{2}\right), \cos\left(l \cdot \frac{2\pi}{3}\right), \sin\left(l \cdot \frac{2\pi}{3}\right)\right]^T$$
   * Dimensions 1–2: Perfect Fifths Circle.
   * Dimensions 3–4: Minor Thirds Circle.
   * Dimensions 5–6: Major Thirds Circle.
2. **Scalar Harmonic Tension ($\Delta T$)**: The harmonic flux between consecutive beats $b_t$ and $b_{t+1}$ is defined as the Euclidean distance in Tonnetz space:
   $$\Delta T(t) = \|\phi(c_{t+1}) - \phi(c_t)\|_2$$

### 5.3 UI & Visual Integration
* **Harmonic Tonnetz Space Fitting**: A dedicated 3D space fitting preset projects tracks based on Tonnetz coordinates, isolating harmonic movement from timbral changes.
* **Tension Color Overlays**: Trajectory lines in the 3D viewport are dynamically colored along a heatmap gradient (blue = stable key, red = sharp modulation/dissonance) based on $\Delta T(t)$.

---

## 6. Dual Harmonic-Percussive Separated Spaces (HPSS)

Using median-filtering on STFT spectrogram magnitudes (`librosa.decompose.hpss`), the input signal $y(t)$ is decomposed into harmonic $y_H(t)$ and percussive $y_P(t)$ components:
$$W_H = \frac{M_H^p}{M_H^p + M_P^p}, \quad W_P = \frac{M_P^p}{M_H^p + M_P^p}$$
where $M_H$ and $M_P$ are median-filtered spectrograms along time and frequency axes respectively.

### Dual Extraction & Viewport Architecture
* **Harmonic Stream**: $y_H(t) \rightarrow$ Pitch, Chroma, Tonnetz, and Spectral Centroid.
* **Percussive Stream**: $y_P(t) \rightarrow$ MFCCs, Spectral Flux, Rhythmics, and Onset Envelope.

Users can toggle a **Split 3D Viewport** to analyze the **Melodic/Harmonic Trajectory** side-by-side with the **Rhythmic/Percussive Trajectory**, or query the library for tracks that match in rhythm while differing in key and harmony.

---

## 7. Markov Transition Entropy & Structural Complexity Metrics

### 7.1 Mathematical Formulation
The Sticky HMM model in 441Hz produces a sequence of sound states $Q = (q_1, q_2, \dots, q_T)$ for each track, yielding an empirical $64 \times 64$ transition probability matrix $P$, where $P_{ij} = P(q_{t+1} = j \mid q_t = i)$. Laplace smoothing ensures stability:
$$P_{ij} = \frac{C(i \to j) + \epsilon}{\sum_{k=1}^{64} C(i \to k) + 64\epsilon}, \quad \text{with } \epsilon = 10^{-3}$$
The stationary distribution vector $\pi \in \mathbb{R}^{64}$ satisfies $\pi P = \pi, \sum_i \pi_i = 1$. The **Markov Transition Entropy** $H(P)$ is computed as:
$$H(P) = -\sum_{i=1}^{64} \pi_i \sum_{j=1}^{64} P_{ij} \log_2 (P_{ij})$$

### 7.2 Analytical Application
$H(P)$ serves as a single scalar metric for compositional complexity:
* **Low Entropy ($H(P) \rightarrow 0$)**: Highly repetitive tracks (e.g., minimalist techno, pop arrangements) iterating predictably over a small state subset.
* **High Entropy ($H(P) \rightarrow \log_2 64$)**: Structurally complex tracks (e.g., progressive rock, free jazz, dense orchestral works) featuring high state dispersion and unpredictable transitions.

---

## 8. Advanced 3D Rendering & Interactive Trajectory Paradigms

### 8.1 3D Self-Similarity Matrix (SSM) Heightmap Terrains
* **Computation**: The beat-synchronous recurrence matrix $R_{i,j} = d(b_i, b_j)$ (cosine distance on feature vectors) is computed using `librosa.segment.recurrence_matrix` with diagonal path enhancement (`librosa.segment.path_enhance`).
* **3D Mesh Generation**: In `pygfx`, the matrix $R \in \mathbb{R}^{N \times N}$ is rendered as an interactive 3D terrain mesh $(X, Y, Z)$ where elevation is $Z(i, j) = 1.0 - R_{i, j}$.
* **User Interaction**: Recurring themes and choruses form elevated 3D ridges, while contrast sections form valleys. Clicking any coordinate $(i, j)$ on the 3D surface positions Playhead A to beat $i$ and Playhead B to beat $j$ on the dual audition decks for instant A/B comparative listening.

### 8.2 Variable-Thickness Trajectory Tubes & Opacity Confidence
Rather than rendering trajectories as static lines, 441Hz extrudes them as 3D tube meshes.
* **Radius Modulation**: The tube radius $r(t)$ scales with beat-level spectral variance $\sigma^2(t)$:
  $$r(t) = r_{\text{base}} \cdot \left(1.0 + \alpha \cdot \frac{\sigma^2(t)}{\sigma^2_{\max}}\right)$$
* **Opacity Mapping**: The mesh opacity $\eta(t)$ maps directly to the GMM/HMM posterior probability $\gamma_t(q_t)$:
  $$\eta(t) = \text{clamp}\left(\gamma_t(q_t), 0.2, 1.0\right)$$
  Stable, homogeneous passages render as thin, opaque cylinders, whereas transitional or noisy passages swell into wide, translucent volumetric clouds.

### 8.3 Attractor-Guided Algorithmic Walks
Extending the automated **Walks** engine, users can place interactive **Attractor Pins** $A_k \in \mathbb{R}^3$ in the 3D viewport.
* **Biased Candidate Scoring**: When navigating from current beat $b_{\text{curr}}$ to candidate beat $b_{\text{next}}$, the selection score balances audio continuity with target attraction:
  $$\text{Score}(b_{\text{next}}) = \lambda \cdot d_{\text{space}}(b_{\text{curr}}, b_{\text{next}}) + (1 - \lambda) \cdot d_{\text{space}}(b_{\text{next}}, A_k)$$
  where $\lambda \in [0, 1]$ balances smooth transitions against steering force. This enables users to draw multi-point spatial paths ($A_1 \rightarrow A_2 \rightarrow A_3$) through the 3D sound space, generating seamless algorithmic medleys that gradually evolve toward target sonorities.

---

## 9. References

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
