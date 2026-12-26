[New ideas](index.md) › 14. Seeing a song: portraits and other pictures

# 14. Seeing a song: portraits and other pictures

> **Status: the portrait and the herbarium (14.3.1–2) built as [M29](../gui-plan/m29.md)** (2026-12-17;
spiked). **The rhythm wheel and the groove signature (14.3.9–10) built as
[M30](../gui-plan/m30.md)** (2026-12-17; spiked), and with a ring for each part of the band as [M51](../gui-plan/m51.md). **The state tapestry and the key path (14.3.4–5)
built as [M31](../gui-plan/m31.md)** (2026-12-18; spiked), the tapestry for any measure, by parts or
in sequence. Several songs in several of these pictures at once are built as [M50](../gui-plan/m50.md). The
other pictures are ideas, not spiked.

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
4. **State tapestry** (spiked; built as M31). Each beat a stitch coloured by its sound state, each row a bar or a phrase (4
   or 8 beats): repeated sections show as a recurring motif and a key change as a change of colour,
   like a woven textile. A walk can be woven from its songs' colours. Any per-beat measure can colour
   it, and laid out in plain reading order with a row length of the user's choosing it becomes a
   tool for finding periods by eye; several measures side by side, small multiples, show which of
   them change together.
5. **Key path** (spiked; built as M31). The song's harmonic trajectory as one calligraphic line on the circle of fifths (or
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
9. **Rhythm wheel** (built as M30). The portrait shows *what* sounds; nothing shows *how it moves*.
   Each beat stores its groove: the percussive onsets at 8 places across the beat
   ([The percussive part and the groove](../how-it-works/analysis.md#the-percussive-part-and-the-groove)).
   Fold the song on a group of beats, as a metre is felt, a cycle that comes round again (London
   2012): angle is the place in a group of 4 beats (or 3), 32 steps round the circle, and each group
   is a ring, from the centre outwards like tree rings, so the song runs from the centre to the rim.
   Each step's brightness is how hard the drums hit there. A steady groove draws spokes; a fill, a
   break or a new section breaks the rings. Rhythms drawn on a circle are the necklace notation of
   rhythm geometry (Toussaint 2013), where a pattern's shape is its rhythm.
10. **Groove signature** (built as M30). The wheel's rings averaged into one closed curve over the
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

**Tapestry and key path** (scratchpad `m31/`, scripts `stats.py`, `rows.py` and `render.py`; the
reference PC's library: 161 songs by 15 artists, 88 513 beats, feature version 8, selection 1, the
*all* space with 64 states; read only). Both pictures need only what every space stores: the beats'
states, parts and pitch-class shares, and the rhythm wheel's group and phase.

- **States in a song**: a song uses 5 states with at least 5 % of its beats (3–7 from the 10th to the
  90th percentile), so a tapestry is a few dominant colours with others scattered through them.
- **Rows and parts**: the parts of the form do not fall on whole groups. Only 27 % of parts last a
  whole number of groups (about the chance $`1/L`$), and the start of a part falls at the start of a
  row of one group in 27 % of cases against 25 % by chance; the best of the $`L`$ phases would place
  45 % of them. Fixed rows would therefore start most parts in the middle of a row. Rows that restart
  at each part, with the part's first beat at its place in the group, keep the form readable and the
  beats in their columns.
- **Repeats show as recurring rows**: a row of one group agrees with another row of its song in at
  least 75 % of its cells in 69 % of cases (0.39–0.93 from the 10th to the 90th percentile of
  songs), against 38 % when the same song's beats are shuffled; rows that restart at each part do
  as well (67 %). Rows of two groups repeat far less (35 %), but the eye still finds motifs within
  them.
- **Colours of the states**: the program's state palette (golden-angle hues, as in the 3D view and
  the State strip) gives unrelated colours to states that sound alike (Spearman ρ 0.00 between the
  distance of two states' centres and the CIELAB distance ΔE of their colours; median ΔE 97). A
  palette **by sound**, the centres' first two principal components as the a, b plane of CIELAB and
  the third as lightness, gives similar states similar colours (ρ 0.83) at the price of contrast
  (median ΔE 40). In one song, the state palette shows exact repeats best (Purcell's *Hear my
  Prayer, O Lord* alternates two states, the middle section of *Mars* is one purple block) and the
  sound palette is muted. In a grid of 161 tapestries the sound palette groups the artists in colour
  families (Aindulmedir reds, Björk blues, *Carmina Burana* ochres), which the state palette's
  confetti hides. Coloured by key (the portrait's hue, saturation and lightness), the tapestry shows
  the modulations as bands of rows.
- **The key path's point**: the pitch-class shares summed as unit vectors at their places on the
  circle of fifths and divided by their total give a point inside the circle. The seven notes of a
  major key, F to B for C major, centre two steps clockwise of the tonic (on D), at 0.53 of the
  rim when all sound equally; turned back by two steps, the point's angle names the key's place.
  Read from the pitch-class shares of each beat it agrees with the key track (within one step) in
  58 % of the beats, averaged over **8** beats in 76 % (0.53–0.93); unsmoothed, a beat's step is 5.4
  times longer (3.9–7.2), a scribble. Over 32 beats the path collapses towards its centre.
- **What the path measures**: its median distance from the centre (0.36; 0.22–0.52), which follows
  the key's clarity only loosely (ρ 0.39 within a song: it also counts the notes of chords outside the
  scale), its spread round its mean (0.21; 0.14–0.31) and its length a minute (5.5; 3.4–7.8). Each tells
  artists apart: the share of their variance between artists, $`\eta^2`$, is 0.45, 0.31 and 0.37,
  against about 0.09 for 15 random groups of these songs.
- **Prototypes** (`tapestry_modes.png`, `tapestry_bohemian_4bars.png`, `keypaths.png`,
  `keypath_smoothing.png`, `herbarium_tapestry.png`, `herbarium_keypath.png`). *God Save the Queen*
  draws a tight knot near C and G, *Mars* a restless tangle near the centre (its chromatic harmony
  has no clear key), Björk's *All Is Full of Love* a small knot well inside (unclear harmony), *Canadian
  Sunset* a path that leaves B♭ and E♭ and comes back, Purcell's anthem a thin line drifting between
  F and B♭. At 110 pixels the key paths keep their shapes, and the tapestries their colour families
  and the black gaps where parts end.
- **Cost** (one core of the reference processor): a song's key path 0.3 ms; a tapestry at 900 pixels
  18 ms, a key path 42 ms (drawn segment by segment; joining each part's segments would be faster);
  161 thumbnails at 110 pixels 1.9 s (tapestries) and 2.5 s (key paths).
- **Any measure, in sequence** (the user's suggestion after the first spike; script `sequential.py`,
  `seq2.py`): the tapestry can colour each beat by any measure every space stores per beat
  (loudness, brightness, noisiness, rhythmic activity and their variation in the beat, register,
  pitch spread, harmonic change, the percussive loudness, share and activity, the modulation depth and
  rate; the key's place and clarity; the state, the part), and lay the beats out in plain reading
  order with a row length the user chooses. Wrapping a sequence at a chosen width is the oldest way
  of finding a period by eye: when the row is as long as a repeat, like stacks on like in vertical
  stripes, and one beat off the stripes lean, one way or the other. Measured with the states, the
  row length from 8 to 64 beats whose cells best agree with the cell above is a multiple of the
  wheel's group in 73 % of songs (27 % by chance) and of the song's repeat period
  ([Recurrence plots](../how-it-works/inside-one-song.md#recurrence-plots)) in 54 %; but the
  agreement is modest (28 % of the cells at the best length, 0.16–0.55; 24 % one beat off; 15 % at the
  median length), because a state holds for several beats, so short rows show horizontal bands of
  held sounds. The pictures (`fill_*.png`) bear it out: *Glow Girl* (period 16) stacks its blocks at
  16 beats a row and leans them at 15 and 17; *Fight* shows vertical stripes at 32 and 96 beats, its
  phrase and its period, and nothing at 16; the loudness of *Deer Stop* at 4 and 8 beats a row shows a
  brighter column, the bar's accent, which the states hide. On the space's scale a loud song is all
  pale yellow: to find patterns within a song, a measure is better scaled to the song (its own 5th to
  95th percentiles).
- **Small multiples**: the same song in several measures side by side, at the same row length (Tufte
  1990), lets the eye find a section that is at once louder, brighter and in another key. Five
  tapestries at 240 × 280 pixels cost 30–55 ms drawn cell by cell; drawn as images (one pixel a beat,
  scaled without smoothing) far less.

## 14.5 Assessment

The portrait and the herbarium (14.3.1 and 14.3.2) carry the most measures at once (seven) from
data that is already stored per beat, cost milliseconds to draw, and give both a striking single
picture and a comparison across a library. They are built as [M29](../gui-plan/m29.md). The state
tapestry (14.3.4) and the key path (14.3.5) show what no picture shows yet, the song's sounds folded
into bars and its harmony as a movement, from what every space stores, in milliseconds; spiked, they
are built as [M31](../gui-plan/m31.md). Repetition arcs (14.3.3) add little to the portrait's
chords and the recurrence plot, unless as a track of Timelines. The spectral ridgeline and the pitch
helix read the feature files, not the spaces, and need spikes of their own; phase portraits want
downbeats, which are not measured. The rhythm wheel and the groove signature
(14.3.9–10) add what the portrait leaves out, the rhythm inside the beat, from data every space
already stores, at the same cost; they are built as [M30](../gui-plan/m30.md).

---

← [13. Instruments and voice](instruments.md) · [Contents](index.md) · [15. Repeats and shared passages: the chord options elsewhere](repeats-elsewhere.md) →
