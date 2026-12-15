[New ideas](index.md) › 4. Generative Latent Models & Unsupervised Feature Factorization

# 4. Generative Latent Models & Unsupervised Feature Factorization

## 4.1 β-Disentangled Variational Autoencoders (β-VAE)
* **Mathematical Specification**: A $`\beta`$-VAE encodes beat vectors $`x`$ into a 3D continuous latent space $`z \sim q_\phi(z|x) = \mathcal{N}(\mu_\phi(x), \Sigma_\phi(x))`$ and reconstructs them via $`p_\theta(x|z)`$. The training objective maximizes the Evidence Lower Bound (ELBO):

```math
\mathcal{L}(\theta, \phi; x, \beta) = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - \beta \cdot D_{KL}(q_\phi(z|x) \parallel p_\eta(z))
```

Setting $`\beta > 1`$ forces the latent dimensions $`z = [z_1, z_2, z_3]^T`$ to become statistically independent and semantically interpretable.

* **Analytical & Generative Value**:
  * **Interpretable 3D Axes**: $`z_1`$ automatically isolates Harmonic Dissonance, $`z_2`$ Percussive Energy, and $`z_3`$ Spectral Brightness.
  * **Generative Timbral Synthesis**: Clicking any empty region in the 3D space allows the decoder network $`p_\theta(x|z)`$ to synthesize a novel, synthetic audio frame representing the exact hybrid timbre of that spatial coordinate.

> **Assessment: no.** It needs PyTorch and training per selection. A β > 1 encourages independent latent axes but does not decide what they mean: the three meanings above are hopes, not results. And the decoder would reconstruct beat *features* (mel averages, chroma, MFCCs…), from which audio cannot be rebuilt; synthesis would need a separate audio model. Walks already make new sound from the library, from real audio.

## 4.2 Non-Negative Matrix Factorization (NMF Stem Decompositions)
* **Mathematical Specification**: Spectrogram magnitude matrices $`V \in \mathbb{R}_{\ge 0}^{F \times T}`$ are factorized into non-negative dictionary bases $`W \in \mathbb{R}_{\ge 0}^{F \times K}`$ and temporal activations $`H \in \mathbb{R}_{\ge 0}^{K \times T}`$ via multiplicative update rules minimizing Kullback-Leibler divergence or Frobenius norm:

```math
\min_{W, H \ge 0} \|V - WH\|_F^2 + \lambda_W \|W\|_1 + \lambda_H \|H\|_1
```

* **Analytical Value**: Enables multi-stem 3D trajectories: 441Hz can display separate, color-coded 3D spatial curves for the **Harmonic/Melodic Stem** (guitars/synths), **Percussive Stem** (drums), and **Vocal Stem** simultaneously within the same viewport.

> **Assessment: no.** NMF finds spectral templates and their activations, not instruments: a voice, a guitar and a synth pad share templates, so it does not give vocal or drum stems reliably. Real stems need a source-separation model (e.g. Demucs: a large dependency, slow without a GPU), and each stem would then need its own analysis and space. The note analysis already uses NMF-like template fitting where it works well: notes over octaves (`features/pitch.py`).

---

← [3. Advanced Manifold Learning & Topology-Preserving Projections](manifold-learning.md) · [Contents](index.md) · [5. Harmonic Tension & 6D Tonnetz Space Integration](tonnetz.md) →
