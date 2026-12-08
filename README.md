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
.venv/bin/pip install -e ".[gui,dev]"          # add ,notebook for Jupyter, ,umap for UMAP
```

Requires `ffmpeg` on the PATH for decoding (any format ffmpeg reads works).

## Workflow

```bash
pex scan ~/Music            # catalogue audio files (incremental; --prune drops missing files)
pex extract                 # features for new tracks, all cores, resumable (Ctrl-C safe)
pex fit                     # shared space ("all" view) + 64 sound states
pex fit --view harmony      # another space: chroma only
pex status

pex plot "Salfer" "Fersal" -o traj.html          # 3D trajectories (Plotly HTML)
pex similar "Spanish Cover I" 30                 # passages elsewhere that sound like 0:30
pex gui                                          # desktop explorer
```

Data (catalog, feature cache, embeddings) lives in `~/.local/share/pitchexplorer`; override
with `--data DIR` or `PITCHEXPLORER_DATA`. Changing feature parameters creates a separate cache,
so nothing is silently mixed.

Rough cost: ~0.6 s CPU per 4-minute song, so ~30 songs/s on 20 cores; fitting is seconds.

## Layout

```
src/pitchexplorer/
  config.py      FeatureConfig (parameters, cache key), data directory
  audio.py       decoding via ffmpeg (fallback: libsndfile)
  library.py     SQLite catalog: files, tags, extraction status
  features/      per-track extraction (log-mel, chroma, MFCC, loudness, brightness, noisiness,
                 onset; beat-synchronous), on-disk store, parallel batch runner
  embedding/     feature views ("all", "spectrum", "shape", "harmony", "timbre"),
                 out-of-core standardise + IncrementalPCA, sound states (MiniBatchKMeans)
  analysis/      self/cross-similarity, novelty, trajectory speed, passage search,
                 state histograms/transitions, similar songs
  viz/           Plotly figures for notebooks and HTML export
  gui/           PySide6 + pyqtgraph desktop explorer (see docs/GUI_PLAN.md)
  project.py     Project: one entry point for scripts, notebooks and the GUI
  cli.py         the `pex` command
notebooks/       exploration notebooks
docs/GUI_PLAN.md GUI architecture and milestones
tests/           pytest suite on synthetic audio
```

From Python:

```python
from pitchexplorer import Project
from pitchexplorer.viz import trajectories_3d

p = Project()
emb = p.load_embedding("all")
ids = [t.id for t in p.find("Salfer")]
trajectories_3d(emb, ids, {i: p.label(i) for i in ids}).show()
```

## License

GPL-3.0-or-later.
