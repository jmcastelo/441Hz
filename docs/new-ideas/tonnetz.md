[New ideas](index.md) › 5. Harmonic Tension & 6D Tonnetz Space Integration

# 5. Harmonic Tension & 6D Tonnetz Space Integration

## 5.1 Conceptual Framing
Standard 12D chromagrams measure pitch class energy but fail to capture tonal center proximity, harmonic consonances, and key modulations. By integrating the 6-dimensional **Tonnetz** (tonal centroid space), 441Hz can quantify and visualize continuous harmonic tension.

## 5.2 Mathematical Formulation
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

## 5.3 UI & Visual Integration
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
> **Built (M20, GUI plan; How it works: [Measures](../how-it-works/analysis.md#measures), [Display axes](../how-it-works/spaces.md#display-axes), [Songs as points](../how-it-works/songs-as-points.md))**: six Tonnetz display axes and two presets (*Circle of fifths*, *Circle of fifths over time*); harmonic change as a scalar measure in no standard space (per frame from one beat to the next); the song summaries' fifths position and the Map's *Circle of fifths* item.

> **Walks that hold their key (M26, GUI plan; How it works: [Holding the key](../how-it-works/walks.md#holding-the-key))**: a Tonnetz space was tried again for walks and still added little (its walks join more smoothly in the Tonnetz but sound as much a collage); instead each beat gets a place on the circle of fifths (a major key with its relative minor, from Krumhansl–Kessler profiles followed by a hidden Markov model) and its clarity, and a walk can hold its key: pieces end before it changes and jumps land at most a step round the circle from it.

---

← [4. Generative Latent Models & Unsupervised Feature Factorization](generative-models.md) · [Contents](index.md) · [6. Dual Harmonic-Percussive Separated Spaces (HPSS)](hpss.md) →
