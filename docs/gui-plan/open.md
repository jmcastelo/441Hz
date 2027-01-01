[Development notes (GUI plan)](index.md) › Open, decided and scale notes

# Open, decided and scale notes

## Open

Left for later, from the milestones above:
- **The library** ([M54](m54.md), **built**), further: *a taste of the collection*, one song from each album for a first map of everything one owns (put off); taking parts and chords to another computer, where the same songs are known by their sound; and finding the same recording in another file.
- Placing songs of another selection in a selection's space (M9b): `place_songs`
  (`embedding/placing.py`, [M54](m54.md)) gives any analysed song its coordinates and states in a space; showing songs that are not of the selection is
  not built.
- Tempo matching (time-stretching) on the Audition decks, for mixing songs of different tempi
  (the walks' `stretch` could serve).
- Walks: compatibility from other spaces (a jump judged in one space, checked for key, tempo or
  loudness in others); journeys saved in recipes.
- Moving the 3D views onto `Scene3D`, as the Map's 3D layout uses.
- **More kinds of chords**, after sevenths, diminished chords and songs that are not separated ([M46](m46.md)): sixths, suspended and augmented chords, and ninths (the lowest note, when it is not the root, is told since 28 December 2026);
  searching and walking by sevenths and not only by plain chords. In jazz even the plain chord is right only 66 % of the time, with the best networks tried and the help of the song's other rounds ([M47](m47.md)).
- **Walks that mix parts** ([M45](m45.md)), further. **Built** as [M52](m52.md): instruments in the lanes, pieces chosen by their notes and their sound too, and the tempo of one of the songs; and as [M53](m53.md) a slider for each lane. Still open: bars of three beats, which 46 of the 58 songs left out have; undoing a change. More lanes, such as a guitar beside the piano, and pieces as long as they fit are planned as [M58](m58.md). Sections, and wishes for a given moment, are **built** as [M57](m57.md).
- **More uses of the parts and the instruments** ([New ideas §13.15](../new-ideas/instruments.md#1315-ideas-what-the-parts-could-be-used-for)): going to the next solo from the player (a click on the [portrait of who leads](../user-guide/portraits.md#who-leads) plays one), measures and spaces for each part (tried on 109 songs: they say something the mix does not), similar passages by one part,
  walks that follow an instrument, the same tune elsewhere, and who plays ahead or behind.
- **The mixer** ([M53](m53.md), **built**), further: slower, or in another key, to practise with; mixes on the decks of the Audition board; and left and right. After a pause and a click elsewhere, the Audition board, the shadow and the walks still play up to 80 ms of the old place, which the player no longer does.
- **Finer notes** ([M56](m56.md), **built**), further: saving them as a MIDI file, for a notation program or a synthesiser; *What comes back* by them; the drums, for which Dettato has a network of its own; and a smaller network for computers without a graphics card, which does as well for the bass and nearly so for the piano, but not for singers.
- **Songs side by side** ([M50](m50.md)), further: one scale of time for all the songs, so that a long one is drawn longer; a click on a moment of one take that finds the same moment in the others; and the same song in several spaces.
- **Pictures from the parts** ([New ideas §13.16](../new-ideas/instruments.md#1316-ideas-pictures-from-the-parts)), eight sketched on real songs. The portrait by who leads, the river of the band and what comes back of each part are **built** ([M49](m49.md)), and so are a rhythm wheel with a ring for each part, two sides of the band that answer each other, and a painted score ([M51](m51.md)). The line-up flowers and the return map of a melody are left out. Further: in the painted score of songs without [finer notes](m56.md), a note struck again and again is one long note, and the stored starts of the notes could cut it; and question and answer for a walk, whose parts come from several songs.
- Whatever needs the songs analysed again (voice and instruments, attack skew, swing, …): in order,
  [below](#ideas-that-need-a-new-analysis).
- Timelines, *one track, several songs*: offer the image tracks too (spectrogram, harmony, timbre, spectral shape, pitch energy, notes, pitch, bass, groove, modulation). **Built** (2026-12-27), after the pictures of the band: a row for each song on one axis of time, in seconds, % or aligned, with one scale of colours (`gui/song_rows.py`, `gui/image_shape.py`). The list of tracks has the groups of *Add track*, and *Save image…* writes what is shown.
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
2026-12-22: the first three, the fifth and the seventh are built, and the others spiked. The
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
| 3 | [Melody pitch](#3-melody-pitch) | The tune as a line, and a measure of it | **Built** ([M42](m42.md)), without a new analysis |
| 4 | [Voice and instruments](#4-voice-and-instruments) | Who plays and how loudly | **Built** ([M43](m43.md), [M48](m48.md), [M49](m49.md)), by separating songs into parts and instruments; without a new analysis |
| 5 | [Bar starts](#5-bar-starts) | True bars in the rhythm wheels and tapestries | **Built** ([M39](m39.md)), without a new analysis |
| 6 | [Loudness bursts and complexity](#6-loudness-bursts-and-complexity) | A song statistic, the attack skew | Spiked; for the next analysis, with swing |
| 7 | [Sections that begin on a bar](#7-sections-that-begin-on-a-bar) | Forms whose parts start where the music's do | **Built** ([M40](m40.md)), without a new analysis |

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

**Built** as [M42](m42.md), without a new analysis: `pyin` fails in a mix, and the stored notes, with nine clues weighed together, do much better
([New ideas §13.6](../new-ideas/instruments.md#136-spike-the-tune)). The gaps where nobody sings came with the parts ([M44](m44.md)), and the
[instrument that leads](#4-voice-and-instruments) with M48. Still open: searching for a tune.

### 4. Voice and instruments

Who plays, how loudly and when, as Timelines tracks, song statistics, a Map item and something for walks to keep or avoid. **Built** as [M43](m43.md). The
stored features are not enough: they learn records rather than voices ([New ideas §13.7](../new-ideas/instruments.md#137-spike-the-voice-and-the-instruments)).
A small trained network separates a song into drums, bass, voice and the rest ([§13.8](../new-ideas/instruments.md#138-spike-separating-the-parts)): optional, and
stored apart, without a new feature version. The tune, the bass note and the chords are read from the parts since [M44](m44.md), and shown in Timelines; the chords serve *Similar passages* and, as an option, the walks. Walks that mix the parts of different songs are **built** as [M45](m45.md). Naming the instruments was dropped: it helps nothing else. The other
instruments, separated by a larger network, are **built** as [M48](m48.md), with the tune of whichever of them leads. The pieces of the drum kit are left for the rhythm wheels ([§13.15](../new-ideas/instruments.md#1315-ideas-what-the-parts-could-be-used-for)).

### 5. Bar starts

**Built** as [M39](m39.md), in the rhythm wheels, the tapestries, the Groove meter and walks, and without the trained model
expected here: eleven clues from the stored measures, weighed together, find the bars of 17 of 20 annotated songs
([New ideas §12.5.5](../new-ideas/dynamical-systems.md#1255-where-the-bar-starts)). Parts
of the form that begin on a bar followed ([idea 7](#7-sections-that-begin-on-a-bar)). Still open: forms counted in bars; and the section a bar of
[New ideas §12.5.3](../new-ideas/dynamical-systems.md#1253-poincaré-sections).

### 6. Loudness bursts and complexity

**Spiked** ([New ideas §12.3.9](../new-ideas/dynamical-systems.md#1239-bursts-and-complexity-of-the-loudness)): the multifractal width is unreliable, and the
complexity–entropy plane is reliable but means nothing to a listener. A simpler measure does what the bursts were meant to: the
**attack skew**, whether the loudness jumps up and falls slowly, or rises as gently as it falls. It waits for the next new analysis, with swing
([idea 2](#2-finer-beat-times)).

### 7. Sections that begin on a bar

**Built** as [M40](m40.md): every part of a form begins on a bar's first beat, where clues weighed together say that a section
does, and has as many letters as it needs. Still open: verses and choruses that differ only by the tune, which would need
the [voice](#4-voice-and-instruments) or the [melody](#3-melody-pitch); and song walks whose parts are counted in bars.

### Set aside

- **A time scale for the whole space** (segments of 2 beats or a bar): a new analysis and refit per
  scale; large.
- **Splitting very long files at silences** (a whole album in one file): concerns only those files (see
  [Scale notes](#scale-notes)).
- **A second set of spaces**, harmonic and percussive
  ([New ideas §6](../new-ideas/hpss.md)): the percussive measures of [M21](m21.md) give most of it.

## Decided
- Within-segment standard deviation of the scalar measures: stored (feature version 2).
- Melody pitch with `pyin`: no; from the stored notes instead (see [idea 3](#3-melody-pitch)).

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
