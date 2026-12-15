[New ideas](index.md) › 6. Dual Harmonic-Percussive Separated Spaces (HPSS)

# 6. Dual Harmonic-Percussive Separated Spaces (HPSS)

Using median-filtering on STFT spectrogram magnitudes (`librosa.decompose.hpss`), the input signal $`y(t)`$ is decomposed into harmonic $`y_H(t)`$ and percussive $`y_P(t)`$ components:
```math
W_H = \frac{M_H^p}{M_H^p + M_P^p}, \quad W_P = \frac{M_P^p}{M_H^p + M_P^p}
```
where $`M_H`$ and $`M_P`$ are median-filtered spectrograms along time and frequency axes respectively.

## Dual Extraction & Viewport Architecture
* **Harmonic Stream**: $`y_H(t) \rightarrow`$ Pitch, Chroma, Tonnetz, and Spectral Centroid.
* **Percussive Stream**: $`y_P(t) \rightarrow`$ MFCCs, Spectral Flux, Rhythmics, and Onset Envelope.

Users can toggle a **Split 3D Viewport** to analyze the **Melodic/Harmonic Trajectory** side-by-side with the **Rhythmic/Percussive Trajectory**, or query the library for tracks that match in rhythm while differing in key and harmony.

> **Built (M21, GUI plan; How it works: [Features](../how-it-works/analysis.md#features), [Measures](../how-it-works/analysis.md#measures), [Walks](../how-it-works/walks.md))**, as the first step suggested below: a harmonic–percussive split of a 192-band mel spectrogram (0.7 s a song, against 5 s for the full STFT, agreeing 0.93–0.98 with it), five percussive measures in one *percussion* block (in *all* and a *percussion* space), and a groove share in walks' and the shadow's jumps. No split view.
>
> **Assessment: later.** It needs new feature groups and the analysis of every song again (about twice the extraction time: the separation itself, then the features on two signals), plus spaces built from them. The notes already use the harmonic part (a harmonic–percussive mask before the template fit), so pitch, chroma and the Tonnetz would gain little. The gain is on the other side: timbre, onsets and rhythmic activity of the percussive part alone. A first step could be those few percussive measures, rather than a second set of spaces and a split view. "Same rhythm, different key" can already be approached with two spaces (dynamics and harmony) on two axes.

---

← [5. Harmonic Tension & 6D Tonnetz Space Integration](tonnetz.md) · [Contents](index.md) · [7. Markov Transition Entropy & Structural Complexity Metrics](complexity.md) →
