# Architectural Extensions, Advanced Manifold Learning, and Novel Exploratory Features for 441Hz

This document outlines a comprehensive technical specification for extending the **441Hz** music exploration software. Built upon beat-synchronous extraction, multi-measure vector spaces, 64-state quantization models (GMM / Sticky HMM), and interactive 3D viewports (`pygfx` / `pyqtgraph`), these proposals introduce novel manifold learning algorithms, generative latent spaces, macroscopic structural mappings, and advanced 3D visual interaction paradigms.

---

## 1. System Context & Baseline Architecture

The core processing pipeline of 441Hz standardizes raw audio inputs (mono, 22,050 Hz) and executes beat-synchronous feature extraction via `librosa.beat.beat_track`. For every detected beat pulse $`b_t`$, the system computes 21 measures (7 vector measures and 14 scalar ones):

* **Spectral Shape**: 64-band Mel-frequency energy representation.
* **Harmony / Chromagram**: 12 pitch classes ($`C, C\sharp, \dots, B`$).
* **Pitch Distribution**: 84-note representation spanning 7 octaves.
* **Bass Profile**: 12 pitch classes strictly below $`C_3`$ (130.81 Hz).
* **Timbre**: 19 Mel-Frequency Cepstral Coefficients (MFCCs).
* **Scalar Metrics (11 features)**: Loudness, brightness, noisiness, rhythmic activity, their 4 internal variance indicators (`*_var`), pitch register, pitch spread, and harmonic change (M20; in no standard space).

Feature vectors across the library are standardized ($`\mu=0, \sigma=1`$) and block-weighted by $`1/\sqrt{n_c}`$ (where $`n_c`$ is the column count of the measure block; the eight dynamics scalars share one block, register and pitch spread another) to prevent high-dimensional features like the 64-band Mel spectra from suppressing scalar dynamics. The standardized cloud is projected by Principal Component Analysis (PCA) into a shared space of 16 components by default (2 to 64 per space); four 3D layouts (UMAP, densMAP, PaCMAP, t-SNE) are optional, for viewing only, as are six Tonnetz axes (the circle of fifths) and *context spaces* (each beat by the states around it). Quantization over non-silent beats ($`\ge -50\text{ dB}`$) assigns each pulse to one of $`K`$ discrete **Sound States** ($`K = 64`$ by default, capped at one state per 50 non-silent beats, at least 8, in automatically fitted spaces) using k-means (the default), Gaussian Mixture Models (GMM) or Sticky Hidden Markov Models (Sticky HMM) with Viterbi decoding and a stay probability $`p_{\text{stay}}=0.9`$ by default.

---

## Status and Priorities

Each proposal below was checked against the code as of 2026-12-14, and the table kept up to date as milestones were built (M17–M26; §11 was spiked after M26 and parked; §12 was spiked after M27 and partly built as M28; §13 was spiked after M41, its tune built as M42, its separation as M43 and its chords as M44 and M46; §14 was spiked after M28 and its pictures built as M29 and M30, with two more built as M31; §15 is an idea after M32, not yet spiked, resting in part on §12's spike of cross-recurrence, and its Song panel part built as M33; §16 was spiked after M33; §17 gathers §16's proposals, checked against the code, and is built in part as M34). Each section ends with an **Assessment** note, and the ideas that were tried with a **Spike** on the user's library; the ideas that need the songs analysed again are gathered, in order, in the [development notes](../gui-plan/open.md#ideas-that-need-a-new-analysis). In short:

| § | Proposal | Verdict | Why |
|---|---|---|---|
| 9.2 | UMAP started from PCA (+ densMAP) | **Built** (M17) | densMAP keeps distances far better (ρ far 0.26 → 0.54 on 2 000 songs); PCA start; no dependency |
| 9.3 | Distortion measures of a layout | **Built** (M17) | Says how far each view can be trusted, and picks between layouts on the real library |
| 9.5, 3.1 | PaCMAP and t-SNE (exaggeration, dof) as layouts | **Built** (M18) | Four named layouts per space (UMAP, densMAP, PaCMAP, t-SNE), one sample and one placement shared; parametric t-SNE and TriMap: no (PyTorch) |
| 10.2 | Context space (states around each beat) | **Built** (M19) | Spike: paths 6 times smoother; hard state shares beat soft shares and a moving mean of the sound; ±8 beats |
| 5 | Tonnetz and harmonic change | **Built** (M20; reframed) | Spike: no new information for the spaces (the harmony space holds it, R² 0.93), but axes no space shows (its PC1–3: R² ≤ 0.19); harmonic change ≈ Speed in the harmony space (ρ 0.84), new as a measure. M26: walks hold their key (places on the circle of fifths, not a Tonnetz space) |
| 8.3 | Attractor-guided walks | Already built (M16) | Anchor, tether, waypoints and journeys, in the space's full coordinates |
| 6 | Harmonic / percussive analysis | **Built** (M21; reframed) | Percussive measures (groove, drums' timbre, loudness, share, activity) on a cheaper separation, a *percussion* space, and the groove kept across walks' and the shadow's jumps; no second set of spaces |
| 7 | Structural complexity of a song | **Built** (M23; reformulated) | Spike: repetition, sounds used and parts a minute, nearly independent and not predictable from a song's sound; earlier notes: small; per-song state counts exist; a per-song 64×64 matrix is too sparse, so simpler measures. Vocabulary (2^entropy of states) measured in M21: songs use about 12 sounds, free walks 17–33; song walks report it per part |
| 2 | Section space | **Built** (M23) | Spike: sections described by their mean sound gather by song and artist without making islands, by their role in the song (minus the song's mean) far less by artist; earlier notes: sections as points; boundaries, state histograms and Hellinger distances exist; context spaces (M19) are its moving-window form, so the open question is the UI for sections as points |
| 3.5 | MDS / UMAP layout of songs | **Built** (M25) | Spike: UMAP, densMAP, PaCMAP and t-SNE of the songs keep 1.4–3 times the neighbours of the PCA map and show artists as the full perspective does, for less faithful far distances; MDS is PCA again, Jensen–Shannon the Hellinger distance again (ρ 0.998) |
| 8.1 | A/B from the self-similarity matrix | Later | Click-to-decks is useful and fits the 2D matrix of the Song panel; a 3D terrain adds little |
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
| 11 | Key plans and returns in song walks | **Parked** (spiked after M26) | Spike: key targets per part work (100 % on plan, junctions 8 % worse; judged at a section's scale with long pieces), returns can be copies, shadows or walked anew; but by ear neither short pieces (a collage, parts not recognisable) nor long ones (each source song's own variation) settled it |
| 12 | Songs as dynamical systems (recurrence plots, RQA, return maps, entropy, DFA) | **Built in part** (M28; spiked) | Spike: LAM and REP (DET without held blocks; checked on a second library) tell loops from held sounds (what *repetition* lumps together), loudness and brightness are about 1/f, and their short-scale exponent (0.37–2 s) tells artists apart, song walks' copied returns make their repeats longer than in nearly every song; the recurrence rate by lag shows the bar and gives each song a repeat period, and the longest return (not a vamp) a passage to play; every measure works in any space; return maps of beat lengths, permutation entropy and dimension estimates say nothing new or are unreliable |
| 13 | Instruments and voice (MFCCs and the stored features with a few labels; a pretrained tagger through ONNX Runtime; source separation) | **Spiked**; the tune **built** in M42; the parts **built** as M43; tune, bass note and chords from the parts **built** as M44; walks that mix parts **built** as M45; more kinds of chords, by two networks, **built** as M46, and read with the song's other rounds as M47; the instruments of the rest, and the tune of whichever leads, **built** as M48; the tagger **no**; three pictures of the band, with solos of the bass and the drums and two statistics of what comes back, **built** as M49 (13.17), and for several songs side by side as M50; three more pictures, a band wheel, question and answer and a painted score, **built** as M51 (13.18); walks that let singers finish, and that mix instruments on the beats of one of the songs, **built** as M52 (13.19); notes by a trained network **spiked** (13.21), much better than ours but no help to the chords, and **built** as M56, for the painted score, the tune of instruments and the band wheel; the note under a chord **built**; a mixer in the player, with a slider for each part, for whoever leads and for the lanes of a walk that mixes parts, **built** as M53 (13.20); walks that mix parts and that one can shape, with marks, sections and a song as a model, **built** as M57 (13.22); more lanes in them, and pieces as long as they fit, **planned** as M58 (13.23); more uses of the parts **proposals** (13.15) | The tune comes from the stored notes (73 % of the beats within a semitone on sung songs, the strongest note 66 %); `pyin` fails in a mix (29 %). The stored features tell a voice in 78 % of the beats and learn records, not voices; a small pretrained tagger (EfficientAT, 20 MB, ONNX Runtime, 1.5 s a song) in 91 % of the moments and practically every song, and names prominent instruments. A small network (SCNet, 43 MB) separates drums, bass, voice and the rest as well as Demucs; from its parts the tune is right in 83 % of the sung beats instead of 63 %, and the chords of 20 Beatles songs in 75 % of the time instead of 70 %. A larger one (Mega 53, on a graphics card) beside it opens the rest into two or so instruments a song, and gives the voice and the bass 2 dB more. In jazz records 36 % of the leading line comes back in the themes and 8 % in the solos. Half of a walk's jumps cut a singer off, and a cost brings that to 5 %; in walks that mix parts, comparing the notes as well as the chords takes away a third of the clashes, and comparing the sound keeps together songs of one kind. The stored parts add up to the song only up to the errors of their coding (19 dB), so the mixer starts from the song and adds or takes away what its sliders change |
| 14 | Seeing a song: portraits, a herbarium, arcs, a tapestry, key paths, phase portraits, ridgelines, a pitch helix, rhythm wheels, groove signatures | **Built in part** (M29; spiked); rhythm wheels **built** (M30; spiked); tapestry and key path **built** (M31; spiked) | Spike: seven measures in one radial portrait (register as radius, loudness as thickness, key as hue, clarity as saturation, brightness as lightness, parts on the rim, repeats of 8 beats or more as chords), scaled to the library so the portraits compare; 5–21 ms a portrait, 2.3 s for 535 thumbnails. Rhythm: each beat's stored groove folded on groups of 4 (or 3) beats, one ring a group; half the songs draw clear spokes (steadiness ≥ 0.5), signatures with 1, 2 or 3 points a beat; 1 s for the library's data; where a group starts is a weak guess. Tapestry: rows of one group restarting at each part (parts do not fall on whole groups), 69 % of rows recur in the song; a palette by sound groups artists in a grid. Any per-beat measure, in sequence at a chosen row length, as small multiples: stripes at a repeat's length, leaning one beat off. Key path: the pitch-class centroid on the circle of fifths over 8 beats, within a step of the key track in 76 % of beats, its focus, spread and length tell artists apart. The other pictures are ideas |
| 15 | The chord options elsewhere: the Song panel's recurrence plot, shared passages between two songs (cross-recurrence), Similar passages | **Built in part** (15.3 as M33; spiked); the rest an idea (cross-recurrence spiked in §12.3.5) | The recurrence plot is the chords' own matrix: returns outlined and the longest return under the options, one set of options with the portrait (do); between songs the same five steps on a cross-recurrence plot find shared passages, but held sounds, double tempo and a null model between songs need a spike; Similar passages takes length, held windows, a match's extent and a trimmed distance, not the threshold; the structure labels and the library statistics stay fixed |
| 16 | Tuning walks: the options as an optimisation (a fixed referee; reshaping the costs, the groove and the pieces; a receding-horizon beam) | **Spiked and listened to**; **built** in M34: separate costs, a piece length in seconds and the beam (for every walk, two pieces ahead); the search **no** | A referee of seams as percentiles of songs' own beat-to-beat changes ranks random jumps (98), Patchwork (52) and Drift (34) clearly. Of the quality knobs, candidates per cut change nothing, the groove share is an intent weight, look back and ahead are one axis. A beam 3 pieces ahead brings seams 38 → 29 (Drift-like) and 34 → 25 (Patchwork-like). In 15 blind pairs the differences were small; mild preferences for Drift over its beam 4 to 1 (the beam narrows the walk; one went 2 sound states) and for the Patchwork-like beam over Patchwork 3 to 1; the lower seam won only 5 of 14 decided pairs, so the referee is not the ear once seams are song-like. Quiet pieces noted as a separate fix. §16.9: parallel passages between songs (cross-recurrence at a song's own step: 13 % of cuts have one of 8+ beats) as long, beat-aligned crossfades of 2–7 s: preferred where the music is sustained, a cut preferred where busy drums overlap; their length by the percussive share (cut at 0.40, shortened from 0.30) 2 to 2, the share not telling a busy kit from a drum machine under sustained sound; long crossfades worth offering as a choice |
| 17 | Redesigning walks: what changes (separate costs on fixed rulers, steering in [0, 1], one length in seconds, a relative temperature, a beam for short pieces; a metric by blocks, convex penalties, a referee, transitions by percussiveness, a 3D view of decisions) | **Built** (ideas 1–6 and the quiet pieces, as M34: jumps judged on weighted blocks of measures, score presets, one length in seconds, the beam two pieces ahead, quiet landings); idea 7 measured and not built; idea 8 **built** as a seam on a fixed ruler beside each junction (after a check that junction scores compare only within a choice of blocks); ideas 9–10 **proposals** | Ideas 1, 3, 4 measured (ρ 0.967 with today's score; one length with no cost as good or better; the temperature buys nothing), idea 2 reasoned (the key's cost reaches 6, the anchor's 2), the beam favoured by ear for short pieces only. The block metric needs its recall measured (E1), $`L_2`$ and TOPSIS set aside, a convex penalty to try (E2); transitions by the percussive share failed (2 to 2), so *cut* or *blend* as a choice first and a measure of clashing drums (E5) |

## Contents

- [2. Macroscopic Structural Section Mapping (64D State Vectors)](section-space.md)
  - [2.1 Conceptual Framing & Objective](section-space.md#21-conceptual-framing--objective)
  - [2.2 Mathematical & Algorithmic Formulation](section-space.md#22-mathematical--algorithmic-formulation)
  - [2.3 UI & Analytical Integration](section-space.md#23-ui--analytical-integration)
- [3. Advanced Manifold Learning & Topology-Preserving Projections](manifold-learning.md)
  - [3.1 t-SNE & Parametric t-SNE (Micro-Timbral Continent Visor)](manifold-learning.md#31-t-sne--parametric-t-sne-micro-timbral-continent-visor)
  - [3.2 Isomap (Unrolled Geodesic Song Ribbons)](manifold-learning.md#32-isomap-unrolled-geodesic-song-ribbons)
  - [3.3 Kernel PCA (Harmonic Circle-of-Fifths Orbital Projection)](manifold-learning.md#33-kernel-pca-harmonic-circle-of-fifths-orbital-projection)
  - [3.4 Ordinal Linear Discriminant Analysis (OLDA - Supervised Structural Jump Spaces)](manifold-learning.md#34-ordinal-linear-discriminant-analysis-olda---supervised-structural-jump-spaces)
  - [3.5 PaCMAP & MDS (Global Sound Vocabulary Maps)](manifold-learning.md#35-pacmap--mds-global-sound-vocabulary-maps)
- [4. Generative Latent Models & Unsupervised Feature Factorization](generative-models.md)
  - [4.1 β-Disentangled Variational Autoencoders (β-VAE)](generative-models.md#41-β-disentangled-variational-autoencoders-β-vae)
  - [4.2 Non-Negative Matrix Factorization (NMF Stem Decompositions)](generative-models.md#42-non-negative-matrix-factorization-nmf-stem-decompositions)
- [5. Harmonic Tension & 6D Tonnetz Space Integration](tonnetz.md)
  - [5.1 Conceptual Framing](tonnetz.md#51-conceptual-framing)
  - [5.2 Mathematical Formulation](tonnetz.md#52-mathematical-formulation)
  - [5.3 UI & Visual Integration](tonnetz.md#53-ui--visual-integration)
- [6. Dual Harmonic-Percussive Separated Spaces (HPSS)](hpss.md)
  - [Dual Extraction & Viewport Architecture](hpss.md#dual-extraction--viewport-architecture)
- [7. Markov Transition Entropy & Structural Complexity Metrics](complexity.md)
  - [7.1 Mathematical Formulation](complexity.md#71-mathematical-formulation)
  - [7.2 Analytical Application](complexity.md#72-analytical-application)
- [8. Advanced 3D Rendering & Interactive Trajectory Paradigms](rendering.md)
  - [8.1 3D Self-Similarity Matrix (SSM) Heightmap Terrains](rendering.md#81-3d-self-similarity-matrix-ssm-heightmap-terrains)
  - [8.2 Variable-Thickness Trajectory Tubes & Opacity Confidence](rendering.md#82-variable-thickness-trajectory-tubes--opacity-confidence)
  - [8.3 Attractor-Guided Algorithmic Walks](rendering.md#83-attractor-guided-algorithmic-walks)
- [9. Layouts with Both Clear Clusters and Trustworthy Distances](trustworthy-layouts.md)
  - [9.1 The Problem](trustworthy-layouts.md#91-the-problem)
  - [9.2 UMAP Started from PCA, with densMAP](trustworthy-layouts.md#92-umap-started-from-pca-with-densmap)
  - [9.3 Measuring a Layout's Distortion](trustworthy-layouts.md#93-measuring-a-layouts-distortion)
  - [9.4 Two-Level Layout: State Centres and Offsets](trustworthy-layouts.md#94-two-level-layout-state-centres-and-offsets)
  - [9.5 Other Methods](trustworthy-layouts.md#95-other-methods)
- [10. Beats in a Space of Sound States](beats-in-state-space.md)
  - [10.1 The Idea](beats-in-state-space.md#101-the-idea)
  - [10.2 Representations](beats-in-state-space.md#102-representations)
  - [10.3 Integration](beats-in-state-space.md#103-integration)
- [11. Key plans and returns in song walks](key-plans.md)
  - [11.1 The Idea](key-plans.md#111-the-idea)
  - [11.2 What Songs Do](key-plans.md#112-what-songs-do)
  - [11.3 Key Plans](key-plans.md#113-key-plans)
  - [11.4 Returns](key-plans.md#114-returns)
  - [11.5 Part Identity and Piece Length](key-plans.md#115-part-identity-and-piece-length)
  - [11.6 Why It Is Parked](key-plans.md#116-why-it-is-parked)
- [12. Songs as dynamical systems](dynamical-systems.md)
  - [12.1 The Idea](dynamical-systems.md#121-the-idea)
  - [12.2 The Tools](dynamical-systems.md#122-the-tools)
  - [12.3 Spike](dynamical-systems.md#123-spike)
  - [12.4 Verdicts](dynamical-systems.md#124-verdicts)
  - [12.5 A second look at the tools](dynamical-systems.md#125-a-second-look-at-the-tools)
- [13. Instruments and voice](instruments.md)
  - [13.1 The Idea](instruments.md#131-the-idea)
  - [13.2 What the Stored Features Hold](instruments.md#132-what-the-stored-features-hold)
  - [13.3 Routes](instruments.md#133-routes)
  - [13.4 A Spike](instruments.md#134-a-spike)
  - [13.5 Assessment before the spike](instruments.md#135-assessment-before-the-spike)
  - [13.6 Spike: the tune](instruments.md#136-spike-the-tune)
  - [13.7 Spike: the voice and the instruments](instruments.md#137-spike-the-voice-and-the-instruments)
  - [13.8 Spike: separating the parts](instruments.md#138-spike-separating-the-parts)
  - [13.9 Spike: chords from the parts](instruments.md#139-spike-chords-from-the-parts)
  - [13.10 Spike: walks that mix parts](instruments.md#1310-spike-walks-that-mix-parts)
  - [13.11 Spike: more kinds of chords](instruments.md#1311-spike-more-kinds-of-chords)
  - [13.12 Spike: chords from the song's other rounds](instruments.md#1312-spike-chords-from-the-songs-other-rounds)
  - [13.13 Spike: more instruments, better separated](instruments.md#1313-spike-more-instruments-better-separated)
  - [13.14 Verdicts](instruments.md#1314-verdicts)
  - [13.15 Ideas: what the parts could be used for](instruments.md#1315-ideas-what-the-parts-could-be-used-for)
  - [13.16 Ideas: pictures from the parts](instruments.md#1316-ideas-pictures-from-the-parts)
  - [13.17 Spike: solos, hits and what comes back](instruments.md#1317-spike-solos-hits-and-what-comes-back)
  - [13.18 Spike: starts of notes, turns and finer notes](instruments.md#1318-spike-starts-of-notes-turns-and-finer-notes)
  - [13.19 Spike: walks that hear who plays](instruments.md#1319-spike-walks-that-hear-who-plays)
  - [13.20 Spike: a mixer in the player](instruments.md#1320-spike-a-mixer-in-the-player)
  - [13.21 Spike: notes from a network, and the note under a chord](instruments.md#1321-spike-notes-from-a-network-and-the-note-under-a-chord)
  - [13.22 Spike: walks one can shape](instruments.md#1322-spike-walks-one-can-shape)
  - [13.23 Spike: more lanes, and pieces as long as they fit](instruments.md#1323-spike-more-lanes-and-pieces-as-long-as-they-fit)
- [14. Seeing a song: portraits and other pictures](portraits.md)
  - [14.1 The Idea](portraits.md#141-the-idea)
  - [14.2 Natural Pairings](portraits.md#142-natural-pairings)
  - [14.3 The Pictures](portraits.md#143-the-pictures)
  - [14.4 Spike](portraits.md#144-spike)
  - [14.5 Assessment](portraits.md#145-assessment)
- [15. Repeats and shared passages: the chord options elsewhere](repeats-elsewhere.md)
  - [15.1 The Idea](repeats-elsewhere.md#151-the-idea)
  - [15.2 The Tools That Find Similar Passages](repeats-elsewhere.md#152-the-tools-that-find-similar-passages)
  - [15.3 Within a Song: the Recurrence Plot](repeats-elsewhere.md#153-within-a-song-the-recurrence-plot)
  - [15.4 Between Two Songs: Shared Passages](repeats-elsewhere.md#154-between-two-songs-shared-passages)
  - [15.5 Anywhere in the Library: Similar Passages](repeats-elsewhere.md#155-anywhere-in-the-library-similar-passages)
  - [15.6 What Stays Fixed](repeats-elsewhere.md#156-what-stays-fixed)
  - [15.7 Assessment](repeats-elsewhere.md#157-assessment)
- [16. Tuning walks: the options as an optimisation](walk-tuning.md)
  - [16.1 The Idea](walk-tuning.md#161-the-idea)
  - [16.2 What a Walk Optimises Now](walk-tuning.md#162-what-a-walk-optimises-now)
  - [16.3 Choosing the Options](walk-tuning.md#163-choosing-the-options)
  - [16.4 Searching the Walk, Not the Jump](walk-tuning.md#164-searching-the-walk-not-the-jump)
  - [16.5 The Ear as the Judge](walk-tuning.md#165-the-ear-as-the-judge)
  - [16.6 Simplifying the Problem](walk-tuning.md#166-simplifying-the-problem)
  - [16.7 Spike](walk-tuning.md#167-spike)
  - [16.8 Assessment](walk-tuning.md#168-assessment)
  - [16.9 Longer Transitions: Parallel Passages Between Songs](walk-tuning.md#169-longer-transitions-parallel-passages-between-songs)
- [17. Redesigning walks: what changes](walk-redesign.md)
  - [17.1 Summary](walk-redesign.md#171-summary)
  - [17.2 Where Walks Stand: What a Walk Scores Today](walk-redesign.md#172-where-walks-stand-what-a-walk-scores-today)
  - [17.3 Idea 1: Separate Costs, Each on a Fixed Ruler](walk-redesign.md#173-idea-1-separate-costs-each-on-a-fixed-ruler)
  - [17.4 Idea 2: Every Steering Cost in [0, 1]](walk-redesign.md#174-idea-2-every-steering-cost-in-0-1)
  - [17.5 Idea 3: One Target Length Instead of Five Options](walk-redesign.md#175-idea-3-one-target-length-instead-of-five-options)
  - [17.6 Idea 4: Variety with a Relative Temperature](walk-redesign.md#176-idea-4-variety-with-a-relative-temperature)
  - [17.7 Idea 5: Planning with a Receding-Horizon Beam](walk-redesign.md#177-idea-5-planning-with-a-receding-horizon-beam)
  - [17.8 Idea 6: A Metric by Blocks, with Presets](walk-redesign.md#178-idea-6-a-metric-by-blocks-with-presets)
  - [17.9 Idea 7: How Costs Are Added (Sums, Norms, TOPSIS)](walk-redesign.md#179-idea-7-how-costs-are-added-sums-norms-topsis)
  - [17.10 Idea 8: An Absolute Referee in Percentiles](walk-redesign.md#1710-idea-8-an-absolute-referee-in-percentiles)
  - [17.11 Idea 9: A Transition's Length by How Percussive the Music Is](walk-redesign.md#1711-idea-9-a-transitions-length-by-how-percussive-the-music-is)
  - [17.12 Idea 10: A 3D View of the Space of Decisions](walk-redesign.md#1712-idea-10-a-3d-view-of-the-space-of-decisions)
  - [17.13 Order of Work and Experiments](walk-redesign.md#1713-order-of-work-and-experiments)
- [18. References](references.md)
  - [Music Information Retrieval & Signal Processing](references.md#music-information-retrieval--signal-processing)
  - [Structural Segmentation & Discriminant Models](references.md#structural-segmentation--discriminant-models)
  - [Manifold Learning & Dimensionality Reduction Literature](references.md#manifold-learning--dimensionality-reduction-literature)
  - [Harmony](references.md#harmony)
  - [Dynamical systems (§12)](references.md#dynamical-systems-12)
  - [Instruments and voice (§13)](references.md#instruments-and-voice-13)
  - [Seeing a song (§14)](references.md#seeing-a-song-14)
  - [Repeats and shared passages (§15)](references.md#repeats-and-shared-passages-15)
  - [Walks as an optimisation (§16)](references.md#walks-as-an-optimisation-16)
  - [Redesigning walks (§17)](references.md#redesigning-walks-17)
