[How it works](index.md) › The pipeline at a glance

# The pipeline at a glance

From an audio file to what the program shows: each box is explained on the pages of
[How it works](index.md).

```mermaid
flowchart TB
    file(["Audio file"])
    file -->|"ffmpeg: mono, 22 050 Hz"| frames["Frames every 23 ms<br/>spectrum, mel bands, MFCC, onsets"]
    file --> pitch["Pitch<br/>notes C1–B7 (variable-Q)"]
    frames --> segments["Segments<br/>one per beat (librosa)"]
    pitch --> segments
    frames --> perc["Percussive part<br/>groove, drums' timbre and level"]
    perc --> segments
    segments --> measures["Measures<br/>spectrum, harmony, pitch, bass,<br/>timbre, dynamics, register, percussion"]
    measures -.->|"below −50 dB"| silence["Silence<br/>left out of fits and searches"]
    measures --> space["Space<br/>weighted PCA of chosen measures"]
    measures --> summaries["Song summaries"]
    space --> coords(["Coordinates of every segment"])
    summaries --> map["Songs as points (Map)"]
    coords --> states["Sound states"]
    coords --> layouts["3D layouts<br/>UMAP, densMAP, PaCMAP, t-SNE"]
    coords --> compare["Similarity, novelty,<br/>passages, alignment"]
    coords --> shadow["Shadow voice"]
    coords --> walks["Walks and song walks"]
    coords --> structure["Labelled structure<br/>(A B A B C B)"]
    structure --> walks
```

---

[Contents](index.md) · [Analysis: from audio to measures](analysis.md) →
