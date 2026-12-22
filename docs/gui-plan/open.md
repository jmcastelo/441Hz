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
- Whatever needs the songs analysed again (long lead-ins and endings, melody pitch, …): in order,
  [below](#ideas-that-need-a-new-analysis).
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

## Ideas that need a new analysis

Everything else open works from what is already stored; these need the songs' audio again, that is, a
new feature version (`FeatureConfig.version` in `config.py`, now 8). They are in the order proposed on
2026-12-22: the first is designed and ready to build, the others need a spike before any plan. The
measurements are from a copy of the reference library (161 songs, 88 513 segments, 708 minutes,
feature version 8, the *all* space).

A new analysis is not expensive: at version 8 the reference library took 180 s with 7 workers and
refitting every space 93 s. So the ideas need not wait to be bundled, and the first can go alone.
Each new version refits the spaces (a sound state may change number and colour) and leaves the old
analysis on disk until *Music → Remove old analyses…*.

| | Idea | What it gives | State |
|---|---|---|---|
| 1 | [Long lead-ins and endings cut into beats](#1-long-lead-ins-and-endings) | An ending no longer counts as one beat | **Ready to build** (version 9) |
| 2 | [Finer beat times](#2-finer-beat-times) | Expressive timing: rushing, dragging, swing | Spike: are the refined times accurate enough? |
| 3 | [Melody pitch](#3-melody-pitch) | The tune as a line, and a measure of it | Spike; a first look is discouraging |
| 4 | [Voice and instruments](#4-voice-and-instruments) | Voice or instrumental; instrument names | Spike designed; a pretrained model |
| 5 | [Bar starts](#5-bar-starts) | True bars in the rhythm wheels and tapestries | Spike; probably a trained model |
| 6 | [Loudness bursts and complexity](#6-loudness-bursts-and-complexity) | Two song statistics | Speculative |

### 1. Long lead-ins and endings

**The problem.** A segment is a beat, and its length varies little: 17 / 20 / 24 frames (10th / median
/ 90th percentile) over the library, a song's beats within about ±5–10 % of its median. But the first
segment (the lead-in before the first beat) and above all the **last** (from the last beat found to the
end of the song) can be far longer: a fade or a free ending whose beats the tracker trimmed. Such a
segment is averaged into one point: it counts as one beat in the spaces, states, distances, form and
recurrence measures, but as its full duration in the duration-weighted song summaries.

**How much.** Segments over twice their song's median beat:

| | Number | Silent (already left out) | Audible | Length of the audible ones, 10th / median / 90th percentile / longest |
|---|---|---|---|---|
| First | 19 | 15 | 4 | 1.1 / 1.6 / 5.4 / 6.9 s |
| Last | 136 | 43 | 93 | 1.7 / 8.4 / 18.7 / 51 s |

There are none inside a song. The audible ones fall in 95 of the 161 songs and make up 1.1 % of a song
in the median, over 6.8 % in a tenth of the songs and 21.9 % at most.

**The design.**

- In `segment_boundaries` (`features/extract.py`), on the beat grid only (the fixed grid has no long
  segments): with $`m`$ the median length of the song's inner segments, in frames, a first or last
  segment of $`L > 2m`$ frames is cut into $`n = \mathrm{round}(L / m)`$ pieces of equal length (their
  starts rounded to frames), so that no short remainder is left. This adds about 1 836 audible
  segments to the library, 2 %.
- The pieces **are not beats**: their length says nothing about the tempo. *Drift*
  (`analysis/song_stats.py`) leaves out a song's first and last segments for that reason, and would
  have to leave out every piece. So the number of pieces of each end is stored with the song's
  features and reaches the space. Whatever else reads beat lengths needs the same check (the walks'
  tempo and stretching, the groove and the rhythm wheels, whose groups of 4 would run on into the
  pieces).
- To check on a copy of the library: the endings' paths in the 3D view, now one point; the sound
  states and labelled parts of the ends; the song statistics before and after; walks that start at a
  song's beginning or end with its ending; novelty and recurrence at the cuts, since the pieces of a
  held chord resemble each other and may read as *Stays*.
- With it: `version` 9 and its line in `config.py`; tests (a long tail cut, a silent one, a short one
  left alone, the fixed grid unchanged, *Drift* unmoved); How it works,
  [Features](../how-it-works/analysis.md#features) and [Song statistics](../how-it-works/song-statistics.md),
  whose measured numbers move a little.

### 2. Finer beat times

Beat times lie on the analysis frames: 512 samples at 22 050 Hz, 23 ms, about 5 % of a beat at
120 beats per minute, while expressive timing moves a beat by 1–2 % (Hennig et al. 2011). Refining each
beat below a frame, from the shape of the onset envelope's peak or from an envelope with a finer hop
around each beat, would open the measures of timing that were turned down for this reason: return maps
of beat lengths, how steady a song's pulse is, swing
([New ideas §12.5.1](../new-ideas/dynamical-systems.md#1251-the-tools-turned-down-again)). No new
dependency.

*Spike*: the refined times against a click track with known deviations of 5–20 ms, then the agreement
between a song's halves; a drum machine should come out steadier than a live band. The tracker itself
favours an even spacing, which may limit what refining can recover. The segments can stay on frames,
with the refined times stored beside them, so that nothing else changes.

### 3. Melody pitch

The fundamental frequency of the tune, frame by frame (`librosa.pyin`), for a melody line in Timelines
and a measure per beat (its pitch, its movement, the share of the beat with a melody).

*A first look* (15 s from the middle of nine songs, 65–1 050 Hz): 1.4–2.1 s of computing a minute of
music, so about 3 minutes for the library with 7 workers. But `pyin` is made for one voice alone, and
in a mix it seems to follow something else: it called 47–95 % of the frames voiced, with a median
voicing probability of only 0.01–0.15, and a median pitch in the bass for some songs (73–88 Hz). The
*spike* would compare it with the highest or strongest line of the stored `notes`, which costs no new
analysis, on songs whose tune is known. If the notes do as well, this leaves the list.

### 4. Voice and instruments

Whether someone sings, and which instruments play, as Timelines tracks, song statistics, a Map item and
something for walks to keep or avoid. The routes, their doubts and a spike in two parts are in
[New ideas §13](../new-ideas/instruments.md). Part (a), voice from the stored features with a few
labels, needs no new analysis and comes first; part (b), a pretrained tagger through ONNX Runtime,
reads the audio at its own sample rate, so its results could be stored apart, without a new feature
version for the rest.

### 5. Bar starts

Beats are tracked, bars are not: the rhythm wheels turn by the strongest beat, a weak guess, and song
walks count their parts in beats. Reading the bar's first beat from harmonic change failed ([M21](m21.md): the
two halves of a song agree in 43 % of the songs, chance 25 %). A trained downbeat tracker probably
could, for a dependency and a model file. The *spike*: the same agreement between halves, and by ear
on songs in 3 and in 4; its cost a minute of music. It would also serve the section a bar of
[New ideas §12.5.3](../new-ideas/dynamical-systems.md#1253-poincaré-sections).

### 6. Loudness bursts and complexity

Two statistics from the 43 Hz frame series, computed where the scaling exponents are
(`features/fluctuation.py`): **multifractal DFA**, whose width says how bursty the loudness is (sudden
hits against even swells), and the **complexity–entropy plane**, which separates noise from regular and
from intricate signals
([New ideas §12.5.2](../new-ideas/dynamical-systems.md#1252-new-tools-most-promising-first), items 4
and 5). The doubt is their reliability on a few minutes of frames: a *spike* asks whether a song's
halves agree and whether they say more than the ten exponents already stored.

### Set aside

- **A time scale for the whole space** (segments of 2 beats or a bar): a new analysis and refit per
  scale; large.
- **Splitting very long files at silences** (a whole album in one file): concerns only those files (see
  [Scale notes](#scale-notes)).
- **A second set of spaces**, harmonic and percussive
  ([New ideas §6](../new-ideas/hpss.md)): the percussive measures of [M21](m21.md) give most of it.

## Decided
- Within-segment standard deviation of the scalar measures: stored (feature version 2).
- Melody pitch (`pyin`): not now (see [idea 3](#3-melody-pitch)).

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
