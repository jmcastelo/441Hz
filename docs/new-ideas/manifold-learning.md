[New ideas](index.md) › 3. Advanced Manifold Learning & Topology-Preserving Projections

# 3. Advanced Manifold Learning & Topology-Preserving Projections

While linear PCA preserves global variance and UMAP balances local/global relationships, integrating specialized manifold learning algorithms expands 441Hz with targeted analytical vistas.

## 3.1 t-SNE & Parametric t-SNE (Micro-Timbral Continent Visor)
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

## 3.2 Isomap (Unrolled Geodesic Song Ribbons)
* **Mathematical Specification**: Isometrically Feature Mapping (Isomap) constructs a $`k`$-nearest neighbor graph $`G`$ over all beat vectors $`X`$. The distance between nodes $`i`$ and $`j`$ is calculated as the shortest geodesic path $`d_G(i, j)`$ along the graph using Dijkstra's or Floyd-Warshall algorithm. Classical Multidimensional Scaling (MDS) is then applied to the geodesic distance matrix $`D_G`$:

```math
\tau(D_G) = -\frac{1}{2} H (D_G^{\circ 2}) H, \quad H_{ij} = \delta_{ij} - \frac{1}{N}
```

where $`H`$ is the centering matrix.

* **Analytical Value**: Linear PCA often causes complex, looping song trajectories to overlap or intersect in 3D due to rigid linear plane projections. Isomap "unrolls" non-linear manifolds, unfolding song structures into smooth 3D ribbons where section transitions flow naturally without artificial self-intersections.

> **Assessment: no.** Geodesic distances between all pairs of ~150k beats (a few hundred songs) are impractical in time and memory; only a landmark variant would fit. And a trajectory that crosses itself usually means the music returns to a sound it made before (a chorus coming back), which the view should show rather than unroll.

## 3.3 Kernel PCA (Harmonic Circle-of-Fifths Orbital Projection)
* **Mathematical Specification**: Kernel PCA maps feature vectors $`x_i`$ into a high-dimensional reproducing Kernel Hilbert Space (RKHS) via $`\Phi(x)`$, evaluating inner products through a kernel function $`K(x_i, x_j) = \langle \Phi(x_i), \Phi(x_j) \rangle`$. For harmonic representations (12D Chroma or 84D Pitch), a Cosine Kernel or Radial Basis Function (RBF) Kernel is used:

```math
K_{RBF}(x_i, x_j) = \exp(-\gamma \|x_i - x_j\|^2), \quad K_{Cos}(x_i, x_j) = \frac{x_i^T x_j}{\|x_i\| \|x_j\|}
```

The centered Gram matrix $`\tilde{K} = K - 1_N K - K 1_N + 1_N K 1_N`$ is solved for its top 3 eigenvectors.

* **Analytical Value**: Linear projections struggle to represent cyclic harmonic relationships. Kernel PCA maps 12D chromagrams into an orbital 3D torus or ring structure that aligns directly with the **Circle of Fifths**, causing tonal modulations to appear as smooth orbital shifts around a central axis.

> **Assessment: no.** The Gram matrix grows with the square of the number of beats (150k beats: 180 GB in float64), so it would need a sample and an approximation (Nyström), and nothing guarantees the top eigenvectors line up with the circle of fifths. The Tonnetz of §5 puts the circle of fifths in its first two dimensions by construction, at no cost: built in M20 as display axes.

## 3.4 Ordinal Linear Discriminant Analysis (OLDA - Supervised Structural Jump Spaces)
* **Mathematical Specification**: Developed by McFee & Ellis for music segmentation, OLDA calculates a linear projection matrix $`W`$ that maximizes the ratio of between-segment scatter $`S_B`$ to within-segment scatter $`S_W`$, incorporating ordinal time constraints:

```math
S_B = \sum_{k=1}^K N_k (\mu_k - \mu)(\mu_k - \mu)^T, \quad S_W = \sum_{k=1}^K \sum_{x \in S_k} (x - \mu_k)(x - \mu_k)^T
```

The optimal projection solves the generalized eigenvalue problem $`S_B W = \lambda S_W W`$.

* **Analytical Value**: Strips out micro-timbral fluctuations within a single verse or chorus, rendering the 3D trajectory as a clean sequence of polygonal jumps between structural sections.

> **Assessment: no.** OLDA is learnt from songs with annotated sections, and the library has none. Learning it from the program's own novelty sections would only teach the space what novelty already finds. The structural view is better served by the section space of §2.

## 3.5 PaCMAP & MDS (Global Sound Vocabulary Maps)
* **Mathematical Specification**: Pairwise Controlled Manifold Approximation and Projection (PaCMAP) optimizes low-dimensional placements using three types of point pairs: near pairs (local structure), mid-near pairs, and far pairs (global structure). Multidimensional Scaling (MDS) minimizes Stress:

```math
\text{Stress}(Y) = \sqrt{\frac{\sum_{i < j} (d_{ij}(X) - d_{ij}(Y))^2}{\sum_{i < j} d_{ij}(X)^2}}
```

* **Analytical Value**: Applied to the distance matrix between all tracks in the library (songs × songs, e.g. the Jensen–Shannon distances between their 64-state histograms), PaCMAP/MDS generates a global library map where songs sharing similar sound vocabularies group together, regardless of tempo or arrangement differences.

> **Built (M25, GUI plan; How it works, [Neighbour layouts](../how-it-works/songs-as-points.md#neighbour-layouts))**: the Map offers UMAP, densMAP, PaCMAP and t-SNE beside its PCA map, for songs and for sections, in 2D and 3D, fitted on the full perspective, started from and turned onto the PCA map, with their measures in the status line. On 517 songs they keep 1.4–3 times the PCA map's neighbours (t-SNE 45 % against 20 % on *Everything* in 2D) and show artists together as the full perspective does, for less faithful far distances. MDS was measured and is the PCA map again (its stress is dominated by the large distances PCA keeps); the Jensen–Shannon distance between state histograms agrees with the Map's Hellinger distance at ρ 0.998. Neither was added.
>
> **Assessment before building: later, small.** The Map panel already places songs by PCA of their summaries, can use the songs' state shares as a perspective (Hellinger distance, close to Jensen–Shannon), and shows the ordered distance matrix. An MDS or UMAP layout would be one more layout option there, for perspectives where PCA leaves much of the variance out. PaCMAP would add a dependency for little over UMAP (since M18 it is installed for the 3D layouts, so this objection is gone).

---

← [2. Macroscopic Structural Section Mapping (64D State Vectors)](section-space.md) · [Contents](index.md) · [4. Generative Latent Models & Unsupervised Feature Factorization](generative-models.md) →
