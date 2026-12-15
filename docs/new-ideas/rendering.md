[New ideas](index.md) › 8. Advanced 3D Rendering & Interactive Trajectory Paradigms

# 8. Advanced 3D Rendering & Interactive Trajectory Paradigms

## 8.1 3D Self-Similarity Matrix (SSM) Heightmap Terrains
* **Computation**: The beat-synchronous recurrence matrix $`R_{i,j} = d(b_i, b_j)`$ (cosine distance on feature vectors) is computed using `librosa.segment.recurrence_matrix` with diagonal path enhancement (`librosa.segment.path_enhance`).
* **3D Mesh Generation**: In `pygfx`, the matrix $`R \in \mathbb{R}^{N \times N}`$ is rendered as an interactive 3D terrain mesh $`(X, Y, Z)`$ where elevation is $`Z(i, j) = 1.0 - R_{i, j}`$.
* **User Interaction**: Recurring themes and choruses form elevated 3D ridges, while contrast sections form valleys. Clicking any coordinate $`(i, j)`$ on the 3D surface positions Playhead A to beat $`i`$ and Playhead B to beat $`j`$ on the dual audition decks for instant A/B comparative listening.

> **Assessment: later; the click, not the terrain.** The Song panel already shows the self-similarity matrix (cosine, in the current space, on a true time grid), and the 3D surface panel already draws a song's spectrogram and vector measures as terrains (`gui/spectrogram3d.py`), which could take the matrix too. A height adds little to a colour image and hides parts of itself. The valuable part is the click: cell (i, j) puts beats i and j on two Audition decks for A/B, which can be added to the 2D matrix. The path enhancement is worth trying as an option of the matrix: it sharpens repeated passages.

## 8.2 Variable-Thickness Trajectory Tubes & Opacity Confidence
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

## 8.3 Attractor-Guided Algorithmic Walks
Extending the automated **Walks** engine, users can place interactive **Attractor Pins** $`A_k \in \mathbb{R}^3`$ in the 3D viewport.
* **Biased Candidate Scoring**: When navigating from current beat $`b_{\text{curr}}`$ to candidate beat $`b_{\text{next}}`$, the selection score balances audio continuity with target attraction:

```math
\text{Score}(b_{\text{next}}) = \lambda \cdot d_{\text{space}}(b_{\text{curr}}, b_{\text{next}}) + (1 - \lambda) \cdot d_{\text{space}}(b_{\text{next}}, A_k)
```

where $`\lambda \in [0, 1]`$ balances smooth transitions against steering force. This enables users to draw multi-point spatial paths ($`A_1 \rightarrow A_2 \rightarrow A_3`$) through the 3D sound space, generating seamless algorithmic medleys that gradually evolve toward target sonorities.

> **Assessment: already built (M16), in another form.** Walks have an *anchor* (a cost for landing far from a set of beats, plus a *tether*: a cost for landing where the way back is much worse than usual) and *momentum*. *Journeys* go to a song or through waypoints (Ctrl+Shift+click in a 3D view), routed by a map of good joins (`walk.py`, `walk_map.py`; How it works: [Walks](../how-it-works/walks.md)). They work in the space's full coordinates rather than at 3D points: a point of the view stands for many different sounds, depending on the axes. One possible addition: a waypoint at an empty place of the view, taken as its nearest beats.

---

← [7. Markov Transition Entropy & Structural Complexity Metrics](complexity.md) · [Contents](index.md) · [9. Layouts with Both Clear Clusters and Trustworthy Distances](trustworthy-layouts.md) →
