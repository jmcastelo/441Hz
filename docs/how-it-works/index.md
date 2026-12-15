# How it works

What 441Hz computes, step by step, with the parameters it uses. The
[user guide](../user-guide/index.md) explains how to use the results; this page explains where they come
from. File names point to the code (under `src/hz441/`).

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

## Contents

- [Analysis: from audio to measures (§1–6)](analysis.md)
  - [1. Decoding](analysis.md#1-decoding)
  - [2. Frames](analysis.md#2-frames)
    - [The STFT, mel bands and the cepstrum](analysis.md#the-stft-mel-bands-and-the-cepstrum)
  - [3. Segments](analysis.md#3-segments)
  - [4. Features](analysis.md#4-features)
  - [5. Measures](analysis.md#5-measures)
  - [6. Silence](analysis.md#6-silence)
- [Spaces, axes and layouts (§7–10)](spaces.md)
  - [7. Spaces](spaces.md#7-spaces)
  - [8. Reading the components](spaces.md#8-reading-the-components)
  - [9. Display axes](spaces.md#9-display-axes)
  - [10. 3D layouts](spaces.md#10-3d-layouts)
- [11. Sound states](sound-states.md)
  - [Context spaces](sound-states.md#context-spaces)
- [12. Inside one song](inside-one-song.md)
- [Across songs and state statistics (§13–14)](across-songs.md)
  - [13. Across songs](across-songs.md#13-across-songs)
  - [14. State statistics](across-songs.md#14-state-statistics)
- [15. Songs as points](songs-as-points.md)
- [16. The shadow voice](shadow-voice.md)
- [17. Walks](walks.md)
- [Storage, caching and cost (§18–19)](storage-and-cost.md)
  - [18. Storage and caching](storage-and-cost.md#18-storage-and-caching)
  - [19. Cost](storage-and-cost.md#19-cost)
