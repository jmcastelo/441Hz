[New ideas](index.md) › 14. Seeing a song: portraits and other pictures

# 14. Seeing a song: portraits and other pictures

> **Status: the portrait and the herbarium (14.3.1–2) built as [M29](../gui-plan/m29.md)** (2026-12-17;
spiked). **The rhythm wheel and the groove signature (14.3.9–10) spiked and planned as
[M30](../gui-plan/m30.md)** (2026-12-17). The other pictures are ideas, not spiked.

## 14.1 The Idea

The program measures a great deal about each song: for every beat, loudness, brightness, noisiness,
rhythmic activity, register, its place on the circle of fifths and how clear that is, its sound
state and its part in the song's form. For the song as a whole it measures how much the song repeats
and how it fluctuates. Almost all of it is seen today through the spaces: a song as a trajectory
in a 3D view, values as curves in Timelines, numbers in Statistics. Those views are exact, but they
show one measure at a time, or a projection of all of them that no longer says which is which.

A picture made *of* the measures can show several of them at once, each in its own visual channel,
and can be beautiful enough to look at for its own sake. The aim is pictures that are artistic and
still readable as science. One rule keeps them honest: **each visual channel shows one measure, and
the mapping follows how that quantity is perceived**. A legend is always at hand, so every stroke can
be read back to a number. Bertin (1967) set out which visual variables suit which kinds of data
(position and size for quantities, hue for categories), and Ware (2012) explains why: our perception
of colour and size has its own structure, and a mapping that follows it is read without effort.

## 14.2 Natural Pairings

| Measure (already computed) | Visual channel | Why it fits |
|---|---|---|
| Place on the circle of fifths ([Key](../how-it-works/song-statistics.md#key)) | **hue** | Both are circular: twelve places around the circle, hues around the colour wheel. Neighbouring keys, which share six of their seven notes, get neighbouring colours |
| Key clarity, home share | **saturation** | A clear key is vivid; drums, noise and chromatic passages, which have no clear key, fade to grey |
| Brightness (spectral centroid) | **lightness** | Bright sound, bright colour: the cross-modal match people make most consistently (Marks 1974) |
| Loudness | **width or size** | Louder means more ink; area grows with intensity |
| Noisiness, percussive share | **edge roughness, grain** | Noise looks like noise; smooth tones, smooth edges |
| Register, notes over octaves | **height or radius** | Higher notes sit higher, as on a score and in everyday speech |
| Rhythmic activity, modulation rate | **dash or stipple frequency** | A busy rhythm makes a dense texture |
| Sound states | **a categorical palette** | The states are categories already, with their own palette in the 3D views |
| Parts of the form (A B A …) | **a categorical palette** | The letters' colours of the Form track in Timelines |
| Recurrence, repeats | **arcs and chords** | Repetition drawn as a connection between a passage and its return |
| Scaling exponents (DFA) | **line wiggliness** | They measure roughness across time scales, so they can be drawn as roughness |

The pairings with a circular quantity (hue for keys) and with a perceptual match (lightness for
brightness, height for register) are the strongest: a viewer reads them without a legend. Width for
loudness and roughness for noise are almost as direct. The others need the legend.

## 14.3 The Pictures

1. **Song portrait** (radial clock; built as M29, with a *hairy* and a *smooth* ribbon). Angle is time, one turn the whole song, clockwise from twelve
   o'clock. A ribbon runs round the circle: its distance from the centre is register, its
   thickness loudness; its hue is the place on the circle of fifths, its saturation the key's clarity,
   its lightness the brightness. The parts of the form are arcs on the rim, and inside the ribbon
   chords join each passage to its return. A song becomes an emblem: a verse–chorus song and a
   through-composed piece look different at a glance. *Built as M29.*
2. **Library herbarium**. A grid of small portraits of a selection, ordered by artist and album, by
   year, or by a measure of the Map. It works because the eye compares many small, consistent
   pictures well: Tufte's *small multiples* (Tufte 1990). *Built as M29.*
3. **Repetition arcs**. An arc diagram from the recurrence plot: time along a line, and a semicircle
   from each passage to its return, its thickness the length of the repeat. Wattenberg's *The Shape
   of Song* drew arc diagrams of repeated notes (Wattenberg 2002). Driving them with the recurrence
   (M28), the states and the form gives repeats of sound, not only of notes.
4. **State tapestry**. Each beat a stitch coloured by its sound state, each row a bar or a phrase (4
   or 8 beats): repeated sections show as a recurring motif and a key change as a change of colour,
   like a woven textile. A walk can be woven from its songs' colours.
5. **Key path**. The song's harmonic trajectory as one calligraphic line on the circle of fifths (or
   the Tonnetz), loudness as the pen's pressure. A song that stays at home draws a tight knot, a
   restless one wanders. The Tonnetz axes (M20) and the key track hold everything needed.
6. **Phase portraits and Poincaré sections**. A delay embedding of loudness or brightness (Takens
   1981) draws a drifting loop; sampling it at each downbeat gives a Poincaré section (Strogatz
   2015). A steady groove collapses to a tight cluster, an evolving song smears out. This is §12's
   idea of non-musical tools, turned into pictures.
7. **Spectral ridgeline**. Stacked spectrum slices, one per bar or per section, drawn as a mountain
   range: the song's spectral contour as a landscape.
8. **Pitch helix** (3D). Pitch classes around a spiral and octaves up it (Shepard 1982), with the
   notes sounding lighting up in time with the playhead. The pitch over octaves is stored per beat
   and pygfx draws it.
9. **Rhythm wheel** (planned as M30). The portrait shows *what* sounds; nothing shows *how it moves*.
   Each beat stores its groove: the percussive onsets at 8 places across the beat
   ([The percussive part and the groove](../how-it-works/analysis.md#the-percussive-part-and-the-groove)).
   Fold the song on a group of beats, as a metre is felt, a cycle that comes round again (London
   2012): angle is the place in a group of 4 beats (or 3), 32 steps round the circle, and each group
   is a ring, from the centre outwards like tree rings, so the song runs from the centre to the rim.
   Each step's brightness is how hard the drums hit there. A steady groove draws spokes; a fill, a
   break or a new section breaks the rings. Rhythms drawn on a circle are the necklace notation of
   rhythm geometry (Toussaint 2013), where a pattern's shape is its rhythm.
10. **Groove signature** (planned as M30). The wheel's rings averaged into one closed curve over the
   32 steps, with a band for how much the groove varies: the song's rhythm as a shape. A straight
   beat is a four-pointed star, eighths an eight-pointed one, a shuffle has three points a beat, a
   song without drums is a small circle. It is legible at thumbnail size, so it makes a herbarium of
   grooves.

## 14.4 Spike

Scratchpad `m29/` (`spike_stats.py`, `render.py`); the development PC's library: 535 songs, 302 212
beats, feature version 8, selection 1, the *all* space; read only. Portraits rendered with QPainter
into images.

- **The library's ranges** (audible beats, 98.4 % of all; 5th / median / 95th percentile): loudness
  −39 / −20 / −12 dB; brightness 9.47 / 10.89 / 11.67 (log₂ Hz: 710 Hz / 1.9 kHz / 3.3 kHz);
  register 38.9 / 53.3 / 71.9 (MIDI note numbers: E♭2 / F3 / C5); key clarity 0 / 0.61 / 1, with
  58 % of the beats clear.
- **Within a song** (the spread from the 10th to the 90th percentile, the median song): loudness 8.7 dB
  (3.96–16.5 dB from the 10th to the 90th percentile of songs) against 19.8 dB for the whole library;
  brightness 0.75 octave against 1.76; register 16.9 semitones against 26.5. So a song's own range is
  a third to two thirds of the library's. Scaled to the library, a portrait shows about half of its
  channel's range, and a quiet song looks quiet next to a loud one. Scaled to each song, every
  portrait would fill its range and the herbarium could no longer compare them.
- **Keys**: a song uses 3 places with at least 5 % of its clear beats (2–5 from the 10th to the
  90th percentile) and changes key at a section's scale 7 times (2–18). The hue therefore changes in a
  few broad bands, not beat by beat: *Monkey Gone to Heaven* is one family of yellows, *The Prophet's
  Song* passes through magenta, green and violet.
- **Parts**: 8 parts a song (3–18), with at most 3 letters (the form's **3** labels).
- **Repeats**: the runs of REP's loop points ([Recurrence plots](../how-it-works/inside-one-song.md#recurrence-plots)),
  each counted up to its lag as for the longest return. With at least 4 beats a song has a median of
  39 (5–167, at most 1 111): too many to draw. With at least **8 beats**, 4 (0–26, at most 184),
  and with 16 beats, 0 (0–3). Computing them costs 308 ms a song (165 s for the library), too much
  to do on the fly for a herbarium.
- **Prototypes** (`portrait_*.png`, `herbarium_queen*.png`, `herbarium_all*.png`). The portraits read
  as intended. *The Prophet's Song*'s a cappella canon stands out in the lower left: sparse and high,
  then a solid band. *God Save the Queen* and *Seven Seas of Rhye* are smooth rings, and Art Tatum's
  *Moonglow* is a light, unsaturated shape (piano chords with a wandering key). Per-beat register
  makes the ribbon hairy; a running median over **8 beats** smooths it into a ribbon and keeps the
  section changes. Chords joining parts with the same letter, filled, only fill the centre (with 3
  letters most parts join), so the chords are the repeats of at least 8 beats, drawn as thin curves.
  In 110-pixel thumbnails chords are too small to read.
- **Cost** (QPainter, one core of the development PC): a portrait 5–21 ms at 900 pixels, a herbarium
  of the 535 songs at 110 pixels 2.3 s, of 25 songs 0.1 s. Key tracks for the whole library 2.0 s.

**Rhythm** (scratchpad `m30/`, scripts `rhythm.py` and `points.py`; the same library and space, read
only). Each beat's groove $`g_{b,k}`$ ($`k = 0, \dots, 7`$, over its mean) and percussive loudness are
stored in every space (`percussive`), so a wheel needs no new analysis.

- **The hits fall at the end of the beat**: unshifted, the mean groove peaks at the last of the 8 places
  in 75 % of songs; the beats' boundaries lie about a sixteenth of a beat after the hit. Moved one
  place later (the last place of a beat becomes the first of the next), the peak falls on a beat in
  85 % of songs and on a half beat in 1 %.
- **Groups**: similar grooves recur every 4 beats (or 2) in 84 % of songs and every 3 in 16 %.
  A group of 3 does not mean fewer drums (median percussive level 0.23 against 0.24), only a less
  steady groove (0.44 against 0.53), so it is a guess the user must be able to overrule.
- **Where the group starts** (no downbeats are measured): the strongest beat of the group, by the hit
  at its start, is only 1.12 times the others (1.04–1.31 from the 10th to the 90th percentile; at
  least 1.2 in 25 % of songs). Turning the wheel so that it is at twelve o'clock is a weak guess.
- **Steadiness** (the median correlation of a group's 32 strengths with the song's mean group): 0.52
  (0.22–0.73); at least 0.5 in 53 % of songs, so half the wheels draw clear spokes.
- **Points of the signature** (peaks above 1.15 times its mean, per beat): 1 in 33 % of songs
  (*Magical Mystery Tour*, Holst's *Mars*), 2 in 45 % (most of Pixies), 3 in 3 % (shuffles and
  triplets: *Lonely Boy*, *Break On Through*, *Mr. Pastorius*), between them 15 %, none in 2 %.
- **Prototypes** (`wheel_*.png`, `signatures_every5.png`, `signatures_chosen_queen.png`). *Lonely Boy*
  draws sharp spokes and a twelve-pointed signature (its shuffle at 112 beats a minute); *Tea for
  Two* (stride piano, no drums) a near circle; Purcell's *funeral march* drums at the beats; coloured
  by part, the wheel shows the sections as bands of rings. In the grid of 107 signatures, stars,
  eight-pointed stars, triangles and circles are told apart at 110 pixels.
- **Cost**: a song's wheel data under 2 ms (the library 1.0 s); a wheel at 420 pixels about 20 ms; 107
  signatures at 110 pixels 0.05 s.

## 14.5 Assessment

The portrait and the herbarium (14.3.1 and 14.3.2) carry the most measures at once (seven) from
data that is already stored per beat, cost milliseconds to draw, and give both a striking single
picture and a comparison across a library. They are built as [M29](../gui-plan/m29.md). Repetition
arcs (14.3.3) and the state tapestry (14.3.4) grow out of the portrait (its chords, its parts) and
come next. The key path (14.3.5) is cheap and could be a mode of the same panel. Phase portraits,
ridgelines and the pitch helix need spikes of their own. The rhythm wheel and the groove signature
(14.3.9–10) add what the portrait leaves out, the rhythm inside the beat, from data every space
already stores, at the same cost; they are planned as [M30](../gui-plan/m30.md).

---

← [13. Instruments and voice](instruments.md) · [Contents](index.md) · [15. References](references.md) →
