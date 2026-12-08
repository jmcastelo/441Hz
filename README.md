# Pitch Explorer

Explore how songs sound. Every song in a music library is cut into short segments (one per
beat), each segment is described by spectral, harmonic and timbral features, and all segments
of all songs are projected into one shared space. In that space:

- each song is a **trajectory** you can look at in 3D and follow while it plays;
- passages that **sound alike** – within a song or across the library – are close together;
- songs become sequences of shared **sound states**, comparable by state usage and transitions.

Successor of the C++/Qt5 *PitchExplorer* (single song, FFT → PCA → k-means → Hurst).

## Install

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"          # add ,umap for UMAP
```

Requires `ffmpeg` on the PATH for decoding (any format ffmpeg reads works).

## Run

```bash
.venv/bin/pitchexplorer        # or: .venv/bin/python -m pitchexplorer
```

On first start, add your music folders; the library is scanned, every song analysed (all cores)
and the standard spaces fitted in the background. Later, **Library → Update library** (Ctrl+U)
picks up new, changed and removed files, and **Spaces → Fit a space…** builds a space from any
combination of measures, with k-means or Gaussian-mixture states and an optional UMAP view.

Panels can be dragged anywhere, stacked as tabs, floated or pinned to a window edge. **View →
Layouts** (Ctrl+1…6) switches between arrangements for one task at a time (explore, inside a
song, across songs, sound states, …) and saves your own.

Data (catalog, feature cache, embeddings) lives in `~/.local/share/pitchexplorer`; override
with `PITCHEXPLORER_DATA`. Changing feature parameters creates a separate cache,
so nothing is silently mixed.

Rough cost: ~0.6 s CPU per 4-minute song, so ~30 songs/s on 20 cores; fitting is seconds.

## Layout

```
src/pitchexplorer/
  config.py      FeatureConfig (parameters, cache key), data directory
  audio.py       decoding via ffmpeg (fallback: libsndfile)
  library.py     SQLite catalog: files, tags, extraction status
  features/      per-track extraction (log-mel, chroma, MFCC, loudness, brightness, noisiness,
                 onset, plus within-segment variation; beat-synchronous), on-disk store,
                 parallel cancellable batch runner
  embedding/     measures and spaces (PCA over any subset of measures, balanced by block),
                 silence marking, component descriptions, k-means/GMM states, UMAP
  analysis/      self/cross-similarity, novelty and sections, trajectory speed, passage search,
                 DTW alignment of two songs, state usage/transitions/profiles, similar songs
  gui/           PySide6 desktop explorer: pygfx 3D, pyqtgraph 2D (see docs/GUI_PLAN.md)
  project.py     Project: the GUI's single entry point to the library code
  progress.py    progress callbacks and cooperative cancellation
  playlist.py    M3U playlists of songs or passages
docs/GUI_PLAN.md GUI architecture and milestones
tests/           pytest suite on synthetic audio
```

## License

GPL-3.0-or-later.
