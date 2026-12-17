[Development notes (GUI plan)](index.md) › Open, decided and scale notes

# Open, decided and scale notes

## Open

Left for later, from the milestones above:
- Placing songs of another selection in a selection's space (M9b): `EmbeddingModel.transform`
  already places any analysed song's segments; giving them states and showing them is not built.
- Tempo matching (time-stretching) on the Audition decks, for mixing songs of different tempi
  (the walks' `stretch` could serve).
- Walks: compatibility from other spaces (a jump judged in one space, checked for key, tempo or
  loudness in others); journeys saved in recipes.
- Moving the 3D views onto `Scene3D`, as the Map's 3D layout uses.
- Melody pitch (`pyin`) as an optional extra measure group.
- Timelines, *one track, several songs*: offer the image tracks too (spectrogram, harmony,
  timbre, spectral shape, pitch energy, notes, pitch, bass), not only curves and states; e.g. a
  small image per song, stacked, on the same time axis (seconds, % or aligned). Today
  `_draw_rows` stacks one value per song and time, so images need their own layout.
- 3D view, per-frame paths (looked into, not built): the per-frame analysis projected through a
  space's model is cheap (about 1 s of analysis, shared with Timelines; projection in milliseconds;
  PC and measure axes only, UMAP keeps no model) and consistent (a beat's frames average to the
  beat's point: correlation 1.00 in timbre and harmony, 0.89–0.99 in "all"). But frames jitter
  far more than beats: about 25 frames a beat, each step about half the song's spread, and a cloud
  1.2–1.6 times wider than the beats' (attacks, decays, drum hits). The beat is the honest average
  below which the sound itself jitters, and the unit of the cloud, states and distances, so paths
  stay per beat, unsmoothed. Smoothing in the full space first would change nothing for PCA and
  measures (linear) and be arbitrary for UMAP. The only per-frame option left: a playhead moving
  within the beat, which would jitter too.
- A **modulation** measure (built in [M24](m24.md): a modulation spectrum per beat, its depth and
  rate, a *modulation* space). As first noted: how the sound fluctuates within about a second, per mel band: tremolo
  and vibrato (4–8 Hz), roughness (20–50 Hz), pulses within the beat. The four `*_var` measures are
  a one-number version of it. Try a modulation spectrum first (a Fourier transform of each band's
  envelope over about a second, pooled into a few rates and band groups); a wavelet scattering
  transform (`kymatio`) gives the same kind of information more completely, at the cost of a
  dependency, more computing and hundreds of coefficients to condense. Needs re-analysis (a new
  feature group). Wavelets elsewhere would add little: the VQT already is a wavelet-like
  transform for pitch, and the mel bands already merge the STFT's fine treble bins.
- A **scalogram** track in Timelines: a wavelet transform of a measure's curve over a whole song
  (loudness, novelty, a component), one image showing structure at the scales of beats, bars and
  sections together. A view, no re-analysis. Related: a time scale for the whole space (segments
  of 1 beat, 2 beats or a bar, refitted, so cloud, states, distances and paths share it); put
  aside, large (re-analysis and refit per scale).
- **Long first and last segments.** A segment is a beat, so segments span different numbers of
  frames: on the reference library (161 songs, 88 513 segments, feature version 8) 17 / 20 / 24
  frames (10th / median / 90th percentile), a song's beats within about ±5–10 % of its median. But
  the first segment (the lead-in before the first beat, 13 / 24 / 41 frames) and above all the
  **last** (from the last beat to the end of the song) can be far longer: segments over twice their
  song's median occur in 139 of the 161 songs, 19 of them first and 136 last, none inside a song;
  the longest is a last segment of 2 399 frames (about 56 s), probably a fade or free ending whose
  beats the tracker trimmed. Such a segment is averaged into one point: it counts as one beat in
  the spaces, states, distances, form and recurrence measures, but as its full duration in the
  duration-weighted song summaries and statistics. A fix: cut a lead-in or tail longer than, say,
  twice the song's median beat into pieces of that median beat (or of the fixed grid's 22 frames)
  in `segment_boundaries`; first check how many such segments are silent already (and so left
  out). It changes the segmentation, so it needs a re-analysis: best bundled with the next feature
  version.

## Decided
- Within-segment standard deviation of the scalar measures: stored (feature version 2).
- Melody pitch (`pyin`): not now (see Open).

## Scale notes
- The library cloud is subsampled (default 30k points). pygfx handles millions, but a dense cloud
  hides the trajectories; the limit is a readability setting, not a performance one.
- Embedding files are loaded whole: ~16 floats × segments, i.e. ~64 MB per million segments.
  If libraries reach tens of millions of segments, switch to memory-mapped `.npy`.
- `PassageIndex` builds in seconds for ~1M segments; beyond that, swap sklearn for an ANN
  library (e.g. hnswlib / faiss) behind the same interface.
- Very long files (a whole album in one file, e.g. a 49-minute recording) produce very long
  trajectories; views should cope (smoothing, time windows), and a later option could split such
  files at detected silences.

---

← [Remembered controls (done)](remembered-controls.md) · [Contents](index.md)
