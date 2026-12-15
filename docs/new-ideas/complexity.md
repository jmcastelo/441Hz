[New ideas](index.md) › 7. Markov Transition Entropy & Structural Complexity Metrics

# 7. Markov Transition Entropy & Structural Complexity Metrics

## 7.1 Mathematical Formulation
The Sticky HMM model in 441Hz produces a sequence of sound states $`Q = (q_1, q_2, \dots, q_T)`$ for each track, yielding an empirical $`64 \times 64`$ transition probability matrix $`P`$, where $`P_{ij} = P(q_{t+1} = j \mid q_t = i)`$. Laplace smoothing ensures stability:
```math
P_{ij} = \frac{C(i \to j) + \epsilon}{\sum_{k=1}^{64} C(i \to k) + 64\epsilon}, \quad \text{with } \epsilon = 10^{-3}
```
The stationary distribution vector $`\pi \in \mathbb{R}^{64}`$ satisfies $`\pi P = \pi, \sum_i \pi_i = 1`$. The **Markov Transition Entropy** $`H(P)`$ is computed as:
```math
H(P) = -\sum_{i=1}^{64} \pi_i \sum_{j=1}^{64} P_{ij} \log_2 (P_{ij})
```

## 7.2 Analytical Application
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

← [6. Dual Harmonic-Percussive Separated Spaces (HPSS)](hpss.md) · [Contents](index.md) · [8. Advanced 3D Rendering & Interactive Trajectory Paradigms](rendering.md) →
