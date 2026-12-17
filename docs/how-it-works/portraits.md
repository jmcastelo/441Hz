[How it works](index.md) › Portraits

# Portraits

Every other view shows the measures one at a time (a curve in Timelines, a column in Statistics) or
all at once in a projection that no longer says which is which (a space's 3D view). A **portrait**
shows seven of a song's measures at once, each in its own visual channel, so that a song can be read
as a whole, and compared with others, at a glance. A **herbarium** lays out the portraits of every
song of a space as a grid of small pictures: Tufte's *small multiples* (Tufte 1990), many small,
consistent pictures that the eye compares well.

The code is in `analysis/portrait.py` (the portrait's numbers) and `gui/portrait_view.py` (drawing).
Nothing is stored: a portrait is computed from the space when it is drawn. Portraits are shown in
the [Portraits panel](../user-guide/portraits.md).

## Natural pairings

A picture made of measures stays readable only if each visual channel shows one measure, mapped as
that quantity is perceived. Bertin (1967) set out which visual variables suit which data (position
and size for quantities, hue for categories), and Ware (2012) explains why: perception of colour and
size has its own structure, and a mapping that follows it is read without effort. The portrait uses
the pairings that need the least explaining:

| Measure | Channel | Why |
|---|---|---|
| Place on the circle of fifths ([Key](song-statistics.md#key)) | hue | Both circular; neighbouring keys share six of their seven notes and get neighbouring colours |
| How clear that key is | saturation | Drums, noise and chromatic passages have no clear key and fade to grey |
| Brightness | lightness | The cross-modal match people make most consistently (Marks 1974) |
| Register | distance from the centre | Higher notes farther out, as higher on a score |
| Loudness | thickness | More sound, more ink |
| Parts of the form (A B A …) | colours on the rim | The letters' colours of the Form track |
| Repeats | chords through the centre | A passage joined to its return |

The other pairings considered, and the other pictures (repetition arcs, a state tapestry, key paths,
phase portraits, ridgelines, a pitch helix), are in [New ideas §14](../new-ideas/portraits.md).

## Geometry

A song's beat $`b`$ starts at $`t_b`$ and lasts $`d_b`$ seconds; the song starts at $`t_0`$ and lasts
$`T`$. Time runs clockwise from twelve o'clock, one turn the whole song, and the beat is a wedge over
the angles

```math
\theta_b = 2\pi\,\frac{t_b - t_0}{T}, \qquad \theta_b' = 2\pi\,\frac{t_b + d_b - t_0}{T}.
```

Each measure $`m`$ is scaled by the 5th and 95th percentiles $`q_5(m)`$, $`q_{95}(m)`$ of its values
over the space's audible beats:

```math
\nu_m(x) = \mathrm{clip}\!\left(\frac{x - q_5(m)}{q_{95}(m) - q_5(m)},\ 0,\ 1\right).
```

With $`R`$ the portrait's radius, $`g_b`$ the beat's register (a MIDI note number) and $`\ell_b`$ its
loudness (dB), the wedge's centre and half thickness are

```math
r_b = R\,\big(0.30 + 0.51\,\nu_{\mathrm{register}}(g_b)\big), \qquad
h_b = 0.13\,R\,\big(0.08 + 0.92\,\nu_{\mathrm{loudness}}(\ell_b)\big),
```

so the ribbon's centre runs between **0.30** and **0.81** of the radius, at least **8 %** of its full
thickness however quiet. The span is chosen so that the loudest beat in the highest register ends at
$`0.81 + 0.13 = 0.94`$ of the radius, inside the rim (whose arcs start at 0.96): the ribbon never
crosses the parts. A beat without notes is drawn at the middle radius; silent beats are not
drawn.

**Hairy and smooth.** A *hairy* portrait (the default) takes each beat as it is, so a melody that
leaps or a loudness that flickers draws spikes. A *smooth* one replaces $`g_b`$ by its running median
over the **8** beats around $`b`$ and $`\ell_b`$ by its running mean over **4**, so the ribbon
follows the sections. On the development PC's library (every fifth song, 106), smoothing makes the
mean change of radius from one beat to the next 5.8 times smaller (4.4–8.2 from the 10th to the 90th
percentile of songs) and that of thickness 3.0 times (2.2–3.7), while the section changes remain.

## Colour

The wedge's colour is given in hue, saturation and lightness (each 0–1):

```math
H_b = \frac{p_b}{12}, \qquad S_b = 0.12 + 0.83\,c_b, \qquad L_b = 0.28 + 0.50\,\nu_{\mathrm{brightness}}(\beta_b),
```

with $`p_b \in \{0, \dots, 11\}`$ the beat's place on the circle of fifths (C = 0, red; then G, D, A,
… round the colour wheel), $`c_b \in [0, 1]`$ the key's clarity and $`\beta_b`$ the brightness (log₂ of
the spectral centroid in hertz). The places and clarities come from the key track of the song's
pitch classes, as for the song statistics ([Key](song-statistics.md#key)): Viterbi decoding of the
twelve places over the evidence of the **8** beats around each beat, the clarity read over **16**.

## The scale

On the development PC's library (535 songs, 302 212 beats, the *all* space), the 5th and 95th
percentiles are −39 and −12 dB for loudness, 710 Hz and 3.3 kHz for brightness, and E♭2 and C5 for
register. A song's own spread, from its 10th to its 90th percentile, is a third to two thirds of the
library's (the median song: 8.7 dB of loudness against 19.8 dB, 0.75 against 1.76 octaves of
brightness, 16.9 against 26.5 semitones of register). Scaled to the space, a portrait uses about
half of each channel, and a quiet song looks quiet next to a loud one; scaled to each song, all
portraits would fill their channels and the herbarium could no longer compare them.

## Parts and repeats

The song's parts, its runs of beats with one letter in the [labelled structure](inside-one-song.md#labelled-structure),
are arcs on the rim at **0.97** of the radius, in the letters' colours of the Form track, with a small
gap between two parts.

Repeats are drawn as chords. From the song's recurrence plot $`\mathbf{R}`$ in the space
([Recurrence plots](inside-one-song.md#recurrence-plots)), the loop points are those on diagonal
lines of at least $`l_{\min} = 4`$ beats that lie on no vertical or horizontal line (as REP counts
them). Each run of loop points along a diagonal at lag $`k`$, starting at beat $`i`$, is a passage
and its return $`k`$ beats later, of length

```math
\lambda = \min(\text{run length},\ k),
```

counted only up to its lag as for the longest return, so a riff repeated bar after bar does not count
as one long return. The repeats of at least **8** beats, at most the **40** longest, are drawn as
quadratic curves through the centre from the middle of the passage to the middle of its return, at
**0.27** of the radius, thicker and more opaque the longer they are. On the development PC's library
a song has a median of 4 such repeats (0–26 from the 10th to the 90th percentile); with 4 beats it
would have 39 (too many to read), with 16 beats 0. The recurrence costs about 0.3 s a song, so the
chords are worked out in a background thread and drawn when ready; the herbarium, whose thumbnails
are too small for them, draws none.

**In a context space.** A [context space](sound-states.md#context-spaces) places each beat by the
shares of the sound states in the $`2w + 1`$ beats around it, so a beat and its neighbours share most
of their window and lie close together: the song's trajectory lingers, and its recurrence plot is
made of blocks. On this library (every 50th song in *all context ±8*, 11 songs) 56–89 % of a song's
recurrences lie on vertical lines (median 79 %), which repeats leave out as held sounds; what is
left of each return is cut into runs of at most 4–13 beats, and of every 25th song (22) none has a
repeat of 8 beats, where the same songs in *all* have a median of 5. A song's repeats are a fact of
its sound, so in a context space the chords are measured in its source space (the same beats, placed
by their own sound), and the legend names it: *Chords: … (8 beats or more, in 'all')*.

## Herbarium

The herbarium draws the portraits of the songs of the current space, all of them, the checked ones,
an artist's or an album's (the song pool of Statistics and Walks), in an order: artist and album
(then track number), title, year, duration, the median of a portrait measure over the song's audible
beats (loudness, brightness, register, key clarity), or any [song statistic](song-statistics.md).
Songs without a value come last. Thumbnails are drawn a few at a time (24 a tick, those on screen
first) into a cache, so a large library fills in while the window stays responsive.

**Cost** (QPainter, one core of the development PC): a portrait's numbers 2–4 ms; drawing it at 900
pixels 5–21 ms; a herbarium of the 535 songs at 110 pixels 2.3 s in all, of 25 songs 0.1 s.

---

← [Walks](walks.md) · [Contents](index.md) · [Storage, caching and cost](storage-and-cost.md) →
