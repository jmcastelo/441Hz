# How it works

What 441Hz computes, step by step, with the parameters it uses. The
[user guide](../user-guide/index.md) explains how to use the results; this page explains where they come
from. File names point to the code (under `src/hz441/`).

## Contents

- [The pipeline at a glance](pipeline.md)
- [Analysis: from audio to measures](analysis.md)
  - [Decoding](analysis.md#decoding)
  - [Frames](analysis.md#frames)
    - [The STFT, mel bands and the cepstrum](analysis.md#the-stft-mel-bands-and-the-cepstrum)
  - [Segments](analysis.md#segments)
  - [Features](analysis.md#features)
  - [Measures](analysis.md#measures)
  - [Silence](analysis.md#silence)
- [Spaces, axes and layouts](spaces.md)
  - [Spaces](spaces.md#spaces)
  - [Reading the components](spaces.md#reading-the-components)
  - [Display axes](spaces.md#display-axes)
  - [3D layouts](spaces.md#3d-layouts)
- [Sound states](sound-states.md)
  - [Context spaces](sound-states.md#context-spaces)
- [Inside one song](inside-one-song.md)
- [Across songs and state statistics](across-songs.md)
  - [Across songs](across-songs.md#across-songs)
  - [State statistics](across-songs.md#state-statistics)
- [Songs as points](songs-as-points.md)
- [The shadow voice](shadow-voice.md)
- [Walks](walks.md)
- [Storage, caching and cost](storage-and-cost.md)
  - [Storage and caching](storage-and-cost.md#storage-and-caching)
  - [Cost](storage-and-cost.md#cost)
