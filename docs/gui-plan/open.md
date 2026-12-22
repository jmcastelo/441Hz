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
- Whatever needs the songs analysed again (melody pitch, voice and instruments, …): in order,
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
new feature version (`FeatureConfig.version` in `config.py`, now 10). They are in the order proposed on
2026-12-22: the first two are built, the others need a spike before any plan. The
measurements are from a copy of the reference library (161 songs, 88 513 segments, 708 minutes,
feature version 8, the *all* space).

A new analysis is not expensive: at version 8 the reference library took 180 s with 7 workers and
refitting every space 93 s. So the ideas need not wait to be bundled.
Each new version refits the spaces (a sound state may change number and colour) and leaves the old
analysis on disk until *Music → Remove old analyses…*.

| | Idea | What it gives | State |
|---|---|---|---|
| 1 | [Long lead-ins and endings cut into beats](#1-long-lead-ins-and-endings) | An ending no longer counts as one beat | **Built** ([M35](m35.md), version 9) |
| 2 | [Finer beat times](#2-finer-beat-times) | Beats at their hits; expressive timing | **Built** ([M36](m36.md), version 10); *Jitter* ([M37](m37.md)); swing spiked, for the next analysis |
| 3 | [Melody pitch](#3-melody-pitch) | The tune as a line, and a measure of it | Spike; a first look is discouraging |
| 4 | [Voice and instruments](#4-voice-and-instruments) | Voice or instrumental; instrument names | Spike designed; a pretrained model |
| 5 | [Bar starts](#5-bar-starts) | True bars in the rhythm wheels and tapestries | **Built** ([M39](m39.md)), without a new analysis |
| 6 | [Loudness bursts and complexity](#6-loudness-bursts-and-complexity) | Two song statistics | Speculative |
| 7 | [Sections that begin on a bar](#7-sections-that-begin-on-a-bar) | Forms whose parts start where the music's do | Spiked, promising; needs the spaces fitted again, no new analysis |

### 1. Long lead-ins and endings

**Built** as [M35](m35.md), in another way than planned here. A first or last segment much longer than
a beat was to be cut into equal pieces; it turned out that librosa finds beats there and then drops
them, so keeping them does the same with the tracker's own grid. A tempo that may change along the
song came with it.

### 2. Finer beat times

**Built** as [M36](m36.md): each beat is placed at its hit, to a few milliseconds, from envelopes the
analysis already computed. A measure of timing followed, *Jitter* ([M37](m37.md)); return maps of beat lengths
were tried again and turned down
([New ideas §12.5.1](../new-ideas/dynamical-systems.md#1251-the-tools-turned-down-again)). Still open:
**swing**, where the off-beat falls between two beats. A spike read it well in the 251 songs with enough clear off-beats
([New ideas §12.5.4](../new-ideas/dynamical-systems.md#1254-return-maps-of-rhythm)). It needs the times of the off-beats, from
the audio, so it would come as a song statistic with the next new analysis.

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

**Built** as [M39](m39.md), in the rhythm wheels, the tapestries, the Groove meter and walks, and without the trained model
expected here: eleven clues from the stored measures, weighed together, find the bars of 17 of 20 annotated songs
([New ideas §12.5.5](../new-ideas/dynamical-systems.md#1255-where-the-bar-starts)). Still open: parts
of the form that begin on a bar ([idea 7](#7-sections-that-begin-on-a-bar)); forms counted in bars; and the section a bar of
[New ideas §12.5.3](../new-ideas/dynamical-systems.md#1253-poincaré-sections).

### 6. Loudness bursts and complexity

Two statistics from the 43 Hz frame series, computed where the scaling exponents are
(`features/fluctuation.py`): **multifractal DFA**, whose width says how bursty the loudness is (sudden
hits against even swells), and the **complexity–entropy plane**, which separates noise from regular and
from intricate signals
([New ideas §12.5.2](../new-ideas/dynamical-systems.md#1252-new-tools-most-promising-first), items 4
and 5). The doubt is their reliability on a few minutes of frames: a *spike* asks whether a song's
halves agree and whether they say more than the ten exponents already stored.

### 7. Sections that begin on a bar

The parts of a song's form ([Labelled structure](../how-it-works/inside-one-song.md#labelled-structure)) come from
clustering smoothed beats, which says what comes back but blurs where it begins. Now that bars are known, this
can be checked: only 31 % of parts start on a first beat. The *spike* compared them with the annotated sections of the 20
Beatles songs of [§12.5.5](../new-ideas/dynamical-systems.md#1255-where-the-bar-starts), of which 90 % begin on one of
our first beats:

| Boundaries | F within 0.5 s | F within 3 s |
|---|---|---|
| As many beats at random | 0.08 | 0.28 |
| Every 8 bars | 0.20 | 0.37 |
| The parts as they are | 0.10 | 0.31 |
| …moved to the nearest first beat | 0.15 | 0.32 |
| …to the first beat with the clearest change within 8 beats | 0.25 | 0.35 |
| **Clues weighed at every first beat** (each song by the 19 others) | **0.43** | **0.52** |

So snapping is not enough: the places are wrong, not only untidy. What works is what worked for the bars, clues weighed
together: how much the sound, harmony, drums and loudness change over 4 to 32 beats, and above all where repeats begin
and end, against the bars on either side. Expected lengths of sections (8 bars, 16…) did not help. To do: letters for the sections found,
by their likeness; a check by ear beyond the Beatles; then fitting the spaces again, as they store the parts.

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
