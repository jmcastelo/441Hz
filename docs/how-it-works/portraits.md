[How it works](index.md) › Portraits

# Portraits

Every other view shows the measures one at a time (a curve in Timelines, a column in Statistics) or
all at once in a projection that no longer says which is which (a space's 3D view). A **portrait**
shows seven of a song's measures at once, each in its own visual channel, so that a song can be read
as a whole, and compared with others, at a glance. A **herbarium** lays out the portraits of every
song of a space as a grid of small pictures: Tufte's *small multiples* (Tufte 1990), many small,
consistent pictures that the eye compares well.

The code is in `analysis/portrait.py` (the portrait's numbers) and `gui/portrait_view.py` (drawing).
All this is the portrait of the *sound*. A song separated into its instruments has a second one, [of who leads](#the-portrait-of-who-leads) in it.
A [rhythm wheel](#rhythm-wheels) draws what the portrait leaves out, the rhythm inside the beat, and a
[band wheel](#the-band-wheel) who in the band plays it; a
[tapestry](#tapestries) weaves the song's beats in rows, coloured by any of their measures, so that
repeats and periods show; a [key path](#key-paths) draws where the harmony goes. All of them, and those of
[a song against itself](inside-one-song.md), can stand [side by side](#songs-side-by-side) for several songs.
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
| Repeats | bands (chords) through the centre | A passage joined to its return |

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
$`0.81 + 0.13 = 0.94`$ of the radius, inside the rim (whose arcs start at 0.95): the ribbon never
crosses the phrases or the parts. A beat without notes is drawn at the middle radius; silent beats are not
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
are arcs on the rim at **0.98** of the radius, in the letters' colours of the Form track, with a small
gap between two parts.

Inside them a thinner ring, at **0.955**, shows the [phrases](inside-one-song.md#phrases) each part is made of, in the part's colour, every other one
lighter. The shade only tells neighbours apart: two phrases of one shade need not sound alike. The small portraits of the herbarium
go without this ring, which would be a pixel or two wide.

The form is read from the sound as a whole, and often what a listener notices is that somebody came in or fell silent. So a song that has been
separated into drums, bass, voice and the rest gets four **lanes** just outside the rim, from **1.00** to **1.08** of the radius, next to the parts they are to be compared
with. The voice is outermost, then the rest, the bass and the drums, as in the Timelines from top to bottom. With $`\ell_{pb}`$ the level of part $`p`$ over beat $`b`$, in dB
beside the loudness of the whole song ([How loud each part plays](parts.md#how-loud-each-part-plays)), the lane is dark where the part does not play, $`\ell_{pb} \le -30`$ dB, and elsewhere its shade goes from
a dark to a light tone of the lane's colour with

```math
u_{pb} = \min\!\left(1,\ \frac{\ell_{pb} + 30}{30}\right)^{1.6} .
```

A straight scale ($`u`$ without the power) drew almost everything that plays in the same near-white: half of the beats of the drums of *Burning Down the House* lie
above −2 dB, and of its voice above −14 dB. The power gives more of the shades to the loud end. Each lane has a light colour of its own: the voice green, the rest blue, the bass orange and the drums pink.
The four have the same lightness (0.84 in OKLCH, Ottosson 2020), so that equally bright beats are equally loud in any two lanes, and neighbouring lanes stay apart to colour-blind eyes. Pink lies next to the rim,
where the first letters are blue, orange and green. The colours only tell the lanes apart, and have nothing to do with the hues of the keys or of the letters. In *Burning Down the House* the voice's lane goes dark at the foot of the circle, from 1:53 to 2:08, in the middle of one part of the form.

Repeats are drawn as chords: a chord joins a passage to its return, a run of beats that comes back
later as a run. They are read from the song's recurrence plot in the space
([Recurrence plots](inside-one-song.md#recurrence-plots)), in steps whose parameters the **Chords**
menu exposes (`analysis/chords.py`; defaults in bold):

1. **The plot.** $`R_{ij} = 1`$ when $`\lVert x_i - x_j \rVert \le \varepsilon`$ and $`|i - j| \ge 4`$
   (the Theiler window), over the song's audible beats, with $`\varepsilon`$ chosen per song so that a
   share $`q`$ of the pairs recur: the **threshold**, 1–20 %, **5 %** (the share M28's measures use).
   A passage that returns $`k`$ beats later draws a diagonal line at lag $`k`$.
2. **Held sounds.** A sound held for several beats recurs with itself and fills a block. A block
   that reaches the Theiler band is a sound held on, a **stay**: the cell $`(i, j)`$, $`i < j`$, is one
   when beat $`i`$ recurs with every beat after it up to $`j`$, or beat $`j`$ with every beat before it
   back to $`i`$,

   $`\displaystyle R_{i+4,\,i} = \dots = R_{j,\,i} = 1 \quad\text{or}\quad R_{i,\,j} = \dots = R_{j-4,\,j} = 1 .`$

   A block away from the band is something else: a held passage that comes back (a chord sustained
   at bar 1 and again at bar 41). *Drop blocks* leaves out every cell on a vertical or horizontal
   line of at least 4 beats (REP's rule, and the portrait's before M32); **Drop stays** only the
   stays; *Keep all* none.
3. **Gaps.** Along each diagonal, a run of at most $`g`$ unset cells with set cells on both sides is
   filled: the **bridge gaps**, 0–4 beats, **1**, so that one beat placed off or changed (a fill, a
   breath) does not end a return.
4. **Returns.** Each run of at least $`l_{\min}`$ set cells along the diagonal at lag $`k`$ (the
   **shortest line**, 2–16 beats, **4**), starting at beat $`i`$ and $`L`$ cells long, gives the
   returns

   $`\displaystyle [\,i + mk,\ i + mk + \lambda_m) \to [\,i + (m+1)k,\ i + (m+1)k + \lambda_m),`$ &emsp;
   $`\displaystyle \lambda_m = \min(k,\ L - mk),\quad m = 0, 1, \dots`$

   so that a loop is joined copy to copy and a riff repeated bar after bar does not count as one long
   return; those of at least the **shortest chord** (4–64 beats, **8**) are kept. **Show** chooses
   which: *All repeats* (the default), or *Each repeat to the next*, only the lags within a
   **tolerance** (± 0–4, **1**) of a **lag**: the song's repeat period (the default), or a number of
   beats the user chooses. *Off* draws none.
5. **Bands.** Overlapping returns are merged (below), and the **most** longest bands kept (5–200,
   **40**).

How far to trust a setting was measured against the same songs with their beats shuffled, which keeps
every sound and destroys every passage, so that whatever a rule finds there it invents. The share of a
song's beats that lie in a chord, over every second song of the reference PC's library (81 songs, the
*all* space), median (90th percentile):

| Held sounds, gaps, threshold | Real songs | Shuffled |
|---|---|---|
| Drop blocks, none, 5 % (before M32) | 0.08 (0.43) | 0.00 (0.00) |
| Drop stays, none, 5 % | 0.28 (0.65) | 0.00 (0.00) |
| **Drop stays, 1 beat, 5 %** (the defaults) | **0.55** (0.83) | **0.00** (0.03) |
| Drop stays, 2 beats, 5 % | 0.63 (0.85) | 0.17 (0.29) |
| Drop stays, 4 beats, 5 % | 0.74 (0.89) | 0.75 (0.86) |
| Drop stays, none, 10 % | 0.46 (0.77) | 0.00 (0.00) |
| Drop stays, 1 beat, 10 % | 0.67 (0.85) | 0.13 (0.24) |

Dropping only stays triples what is found and invents nothing; bridging one-beat gaps doubles it
again, still inventing almost nothing; two-beat gaps invent a sixth of a song, four are noise, and a
looser threshold with gaps invents some. Splitting a run longer than its lag into consecutive returns
changes little (runs are rarely longer than their lag) but joins a long loop copy to copy. With the
defaults, 3 of the 161 songs have no chord (under the rule before M32, 35 %).

Aindulmedir's *Nightfall* shows why it matters. It is a loop of 40 beats: 54 % of its beats recur
exactly one period later. It holds its sounds (LAM 0.61), so dropping blocks broke its returns into
scraps, 39 of 8–12 beats at scattered lags covering 0.32 of its beats; with the defaults 23 bands
cover 0.71. *Each repeat to the next* draws its period as a chain of neighbouring copies round the
ring, 12 bands at 40 beats (0.61 of the beats; 0.83 at a 10 % threshold). Even then the chain is not
complete: its later sections sound different enough to recur less at a threshold set for the whole
song. Chords join passages that **sound** alike, not places in a period, and loosening the threshold
is the user's choice. Setting *Drop blocks*, no gaps, a 4-beat line and 8-beat chords gives the
returns of the rule before M32 (a test holds it).

The song's distances are kept (for the last 4 songs), so a change of option finds the chords again
from them: 8 ms at the median song, 98 ms at the longest (1 524 beats), on one core of the reference
processor; the work is done in a background thread, 150 ms after the last change. The song's repeat
period, for *Each repeat to the next* and the tapestry's **Try**, is M28's (at 5 %, whatever the
options). The herbarium, whose thumbnails are too small for chords, draws none.

**Chords as bands.** A loop gives many overlapping runs of one repeat (a passage and its return, and
the same shifted by a few beats), which drawn one by one would pile up. Chords whose passages
overlap and whose returns overlap too are therefore merged into one, the union of the passages
$`[a_0, a_1)`$ and of the returns $`[b_0, b_1)`$, until no two overlap so (a merged passage that
would reach into its return is cut where the return starts). With the defaults, on the reference PC's
library, a song's median of 41 returns (7–206 from the 10th to the 90th percentile) becomes 17 bands
(5–54), and 30 of the 161 songs have more than the 40 kept.

Each chord is drawn as a band that grows out of the ribbon. With $`\rho = \min_b (r_b - h_b) - 0.012`$
the radius of the disk inside every wedge less a small gap ($`r_b`$ a wedge's centre, $`h_b`$ its half
thickness; 0.19 of the radius at the median song, 0.16–0.33), each end of the band follows its
passage's wedges beat by beat at $`r_b - h_b - 0.012`$, straight from corner to corner as the wedges
are drawn, so that the band continues the ribbon inwards with a thin dark seam between them; its
sides run straight towards the centre along the passage's first and last angles, down to the disk.
There the two ends are joined by two cubic Bézier curves, from $`(\rho, \theta_{a_1})`$ to
$`(\rho, \theta_{b_0})`$ and from $`(\rho, \theta_{b_1})`$ back to $`(\rho, \theta_{a_0})`$, whose
control points lie on the same angles at $`0.25\,\rho`$. A Bézier curve lies within the convex hull
of its control points, and all four lie in the disk, so the curves do too: a band never crosses the
ribbon, only other bands, and outside the disk each band lies under its own beats. The curves leave
the straight sides with the same, radial, tangent, and the band narrows to a waist in the middle,
which keeps the centre, where every band passes, readable (bands that widened there merged into one
bright knot in the trials). A band is shaded along its length from its passage's colour to its
return's (each the mean colour of its wedges, its lightness $`\ell`$ lifted to
$`\ell + (0.82 - \ell)\,s`$ with $`s`$ the **lighten**, 0–100 %, **60 %**, so that a dark song's bands
stand out from the background), at the **opacity** (20–100 %, **72 %**), the longest drawn on top. Drawing a
portrait with its bands costs 15–30 ms at 900 pixels on the reference processor, as with lines. The
legend's row says what is drawn and how it was found: *Chords: 23 bands, 71 % of the beats (stays
dropped, gaps of 1 beat, 5 %)*, the other options named when they differ from their defaults.

**The playhead.** While the song plays, the picture is not redrawn; over it, on the screen only (a
saved image shows the portrait alone), the playing beat $`b`$'s wedge is filled in white and an
arrowhead points inwards at its angle, its base on the rim's outer edge and its tip just past the
ribbon's farthest reach (0.94), so it notches the part's arc and crosses the gap, covering nothing
of the ribbon. A wedge is 2–4 pixels wide at 900 pixels on a long song, too thin for an outline, as
in the tapestry, to be seen; filled, it is. For each chord $`[a_0, a_1) \to [b_0, b_1)`$ the beat is
in, its echo is the same place at the other end, $`e = b_0 + (b - a_0)`$ in the passage or
$`e = a_0 + (b - b_0)`$ in the return; the chord is lightened, a thread is drawn through it from
$`b`$ to $`e`$ as its sides run (straight to the disk, a Bézier curve with the same waist, straight out),
and $`e`$'s wedge and arrowhead are lit fainter. As the song plays the thread sweeps across the band
from one side to the other, showing where in the repeat the song is and where that moment sounds
again. It replaces a line from near the centre to the rim, which crossed the ribbon and the chords.

**In a context space.** A [context space](sound-states.md#context-spaces) places each beat by the
shares of the sound states in the $`2w + 1`$ beats around it, so a beat and its neighbours share most
of their window and lie close together: the song's trajectory lingers, and its recurrence plot is
made of blocks. On this library (every 50th song in *all context ±8*, 11 songs) 56–89 % of a song's
recurrences lie on vertical lines (median 79 %), which repeats leave out as held sounds; what is
left of each return is cut into runs of at most 4–13 beats, and of every 25th song (22) none has a
repeat of 8 beats, where the same songs in *all* have a median of 5. A song's repeats are a fact of
its sound, so in a context space the chords are measured in its source space (the same beats, placed
by their own sound), and the legend names it: *Chords: … (8 beats or more, in 'all')*.

Since M32 the default held-sound rule (*stays*) does find returns in a context space: on the
development PC's library (every fifth song, 107, in *all context ±8*) they cover 43 % of a song's
beats at the median (26–64 %), and its longest is 24 beats (12–44). But they are other returns:
14 % of the context space's (passage, return) pairs lie within 2 beats of one found in *all*. Scored
against the form *all* had then, 91 % of their pairs of beats shared a part letter, against 47 % for
random pairs, at lags of 130 beats (75 in *all*): they are **sections coming back**, which the rim
already shows by letter. The portrait keeps the source's chords, the passages played again
([M33](../gui-plan/m33.md)); the Song panel's recurrence plot, which draws the context space's own
matrix, outlines the context space's returns.

**One set of options.** The chord options are the application's, not the portrait's: the Song
panel's recurrence plot is read with the same ones, and a change in either panel's **Chords** form
changes both. A `ChordFinder` (`gui/chord_finder.py`) keeps the last 6 songs' distances and repeat
periods and the chords of the last 64, finds in one background thread, and applies an edit 150 ms
after the last one; in any space but a context space one answer serves both panels.

## The portrait of who leads

`analysis/lead_portrait.py`, `gui/lead_view.py`; *Portrait of: Who leads* in the panel.

The portrait shows the sound of everybody together. Its register is a mean of all the notes, so a trumpet over a bass and a piano leaves a ribbon somewhere in the middle, and nothing says that it is a trumpet. But a listener follows somebody: the singer, then the guitar, then the singer again. For songs separated into their [instruments](instruments.md), where [who leads](instruments.md#who-leads) is known, a second portrait draws that: the same circle, with the tune as its ribbon.

| What | Channel |
|---|---|
| Who leads | colour, [one for each instrument](instruments.md#a-colour-for-each) |
| The height of their line | distance from the centre |
| How loud they are | thickness, and how bright the colour is |
| For how long each leads | arcs on the rim, with the name outside |

With $`g_b`$ the leader's note at beat $`b`$ (a MIDI number; of an instrument the highest of its [finer notes](instruments.md#from-the-finer-notes), if a network has read them), $`\ell_b`$ their level in dB beside the song and $`v_b = \mathrm{clip}\bigl((\ell_b + 24)/26,\ 0,\ 1\bigr)`$, the wedge of the beat has its centre and half its thickness at

```math
r_b = R \left( 0.16 + 0.70 \cdot \mathrm{clip}\Bigl(\frac{g_b - 28}{60},\ 0,\ 1\Bigr) \right), \qquad
h_b = R \left( 0.008 + 0.062\, v_b^{\,1.3} \right) .
```

The scale goes from E1, a bass's lowest string, to E6, which hardly any singer or saxophone passes, and is the same for every song, so that a bass solo lies at the heart of the picture and a trumpet near the rim. Faint circles mark the octaves. A *hairy* ribbon has the note of each beat and a *smooth* one the median of 5, which draws the course of a tune rather than its leaps.

**A drum solo** has no tune, so there each beat is a **spoke**, at the middle of the scale and as long as the drums are loud ($`0.17\, v_b R`$ to either side). The drum solo of *St. Thomas* stands between two stretches of saxophone as a fan of spokes.

**The ring** shows the **stretches** in which one of them leads, in place of the parts and the phrases, which belong to the other portrait. Clicking one plays it, from its first beat to its last: a solo, usually. Where somebody would lead but rests for 16 beats or more, nobody does, and the ring is open: before the singer comes in, for instance. That is 5.3 % of the library's beats. A stretch of less than 4 beats is not
shown. The library has 3 574 stretches, 4 in the median song and 10 or more in a tenth of the songs.

**The others** can be drawn behind the leader: everybody who plays a line without leading, a third as thick and dark. In jazz they show the bass walking close to the centre under all the solos. Percussion is among them only where it leads somewhere, since its line means nothing else.

The names are written round the circle, where there is room. Written level, they would need a margin at the sides, and the picture would be smaller than the portrait beside which it stands.

**Cost** (development PC): 20 ms a song. A song in which those who lead play in less than a fifth of the beats has no such portrait. In the library that is one of 680, Summoning's *Orthanc*.

## Rhythm wheels

A portrait shows what a song sounds like, not how it moves. The rhythm inside the beat is measured
for every beat: its **groove**, the percussive onsets at 8 places across the beat over their mean
([The percussive part and the groove](analysis.md#the-percussive-part-and-the-groove)), stored with
the beat's percussive loudness in every space (raw, not projected, so context spaces have them too).
A **rhythm wheel** folds the song on a group of beats, as a metre is felt: a cycle that comes round
again (London 2012). Rhythms drawn on a circle are the necklaces of rhythm geometry (Toussaint 2013),
where a pattern's shape is its rhythm. The code is in `analysis/rhythm_wheel.py` and
`gui/rhythm_view.py`.

**Strength.** A beat's groove begins at its hit, so the first of its 8 places is the beat itself: the
song's mean groove peaks there in all of 107 songs (every fifth of the development PC's library).
With $`g_{b,k}`$ the groove, $`q_{95}(g)`$ its 95th percentile over the space's audible beats (3.33 on
those songs), $`\ell_b`$ the beat's percussive loudness and $`\nu`$ its scaling by the space's 5th and
95th percentiles (−51.3 and −17.5 dB), step $`k`$ of beat $`b`$ is as strong as

```math
s_{b,k} = \mathrm{clip}\!\left(\frac{g_{b,k}}{q_{95}(g)},\ 0,\ 1\right)\,\nu(\ell_b),
```

and 0 for a silent beat. A song without drums is dim and a loud, steady groove bright, on one scale
for the whole space, as portraits are.

**Group.** The wheel shows a pattern only if it is folded on the number of beats the rhythm takes to come
round. A return map finds that number: a series drawn against itself $`\Delta`$ steps later falls on the
diagonal when $`\Delta`$ is its period. Here the series is the rhythm, beat by beat (`analysis/pattern.py`). With
$`z_b = g_b - \langle g \rangle`$ the beat's groove less the song's mean groove (what all beats share says
nothing about a cycle) and $`\hat z_b = z_b / (\lVert z_b \rVert + 0.3\, \mathrm{med} \lVert z \rVert)`$, which keeps a
beat close to the mean small, the **likeness** of beats $`\Delta`$ apart is

```math
S(\Delta) = \mathrm{mean}_b\ \langle \hat z_b, \hat z_{b+\Delta} \rangle, \qquad \Delta = 1, \dots, 24 .
```

A cycle of $`L`$ beats lifts $`S`$ at $`L, 2L, 3L, \dots`$ above the lags between, so what counts is not
how high $`S(L)`$ is but how far it stands above its neighbours, the **rise**

```math
\rho(L) = \mathrm{mean}_{k L \le 24} \left[ S(kL) - \tfrac12 \bigl( S(kL - 1) + S(kL + 1) \bigr) \right] .
```

The song is also cut into 8 stretches; the mean of their rises over its standard error, $`t(L)`$, says
how sure it is. Of 3, 4, 5 and 7, the group is the one with the largest rise if $`t > 2`$, and for the rare 5
and 7 also $`\rho > 0.06`$; otherwise it is 4. Fours are so common that anything else needs evidence.

The tracked beats may go twice as fast as the metre. An odd cycle then comes round on a beat only every
other time, and strong and weak beats alternate, which looks like a 4. So 10 and 14 are tried as well, against the lags two
beats away, where an alternation cancels out ($`t > 3`$, $`\rho > 0.06`$).

*On the library* (535 songs): 4 in 485, 3 in 42, 5 in 3 (Holst's *Mars*, Kala Ramnath's *gat* in Jhaptal, a taal of
10 beats, and Meshuggah's *Acrid Placidity*), 7 in 4 and 14 in one (Ramnath's *gat* in Roopak, a taal of 7). In 143 songs
no group stands out, and 4 is only the default: Art Tatum's free playing (28 songs of 36), Purcell, Orff and Holst, and half of
Meshuggah's. On 58 songs whose metre
is known (12 of them not in 4) it is right in all, where the rule before it, 3 if $`S(3) > \max(S(2), S(4))`$ else
4, was right in 52. Some of those songs set the thresholds, so expect less on others. The attacks
measured finely from the audio, a separate check, give a cycle that the whole song and both its halves
share in 462 songs; the group agrees with it in 98 % of them.

The wheel's legend draws $`S(\Delta)`$ as bars with the group's multiples lit, so its choice can be
judged, and another tried with **Group**: 3 to 8, 10, 12, 14 or 16 beats. *Burning Down the House* has its
highest bars at 8 and 16: a pattern two bars long, which a group of 8 shows whole. The tapestry folds on the same
group.

**Where the bar starts.** A group folded on the right number of beats can still begin on the wrong one, and the
ear knows at once which beat is the first. No single sign gives it away: the kick falls on beat 1 in many songs but the
hardest hit is as often the snare, on 2 or 4; chords change on beat 1 more often than elsewhere (Goto 2001), but not
in a song on one chord. Together, over a whole song, they do (`analysis/bars.py`).

Ten **clues** are read at every beat, all from what a space stores: the hit, the off-beat, the percussive loudness
and the hit times that loudness; the steps in loudness and in brightness from the beat before; the change of harmony
over 1, 2 and 4 beats and of the drums' timbre over 1. (Whether a new part of the form begins was an eleventh until M40, when the
[parts](inside-one-song.md#labelled-structure) came to be found from the bars; leaving it out changed nothing.) A change over $`k`$
beats is $`1 - \cos`$ of the angle between the sum of the $`k`$ beats from here on and that of the $`k`$ before. Each clue
is standardised over the song, $`x_{c,b}`$, clipped at ±4, and weighed at the beat and at two neighbours on each side into the
**evidence** that beat $`b`$ is a first one, in log-odds:

```math
z_b = w_0 + \sum_{c} \sum_{k=-2}^{2} w_{c,k}\, x_{c,\,b+k} .
```

The 51 weights are a logistic regression fitted once to 20 Beatles songs whose bars are annotated (Mauch et al. 2009)
and written in the code. The largest say what one would expect: the harmony, the drums' timbre and the loudness change *on* beat 1 and
not on the beat after.

One beat's evidence is weak, but first beats come every $`L`$ beats, so a song's adds up. The place $`q_b`$ of a beat in its
bar goes round, $`q_{b+1} = q_b + 1 \bmod L`$, except that with a probability of 0.002 it starts anywhere: an odd
bar, or a beat the tracker missed or added. This is a hidden Markov model of the bar, as downbeat trackers use
(Böck et al. 2016), and its forward–backward recursion (Rabiner 1989) gives the probability of each place at each beat, given the whole song.
The likeliest is the beat's place and its probability says how **sure** it is. When half of a song's beats are at
least 90 % sure, its bars are *found*.

The places are kept as a running count $`c_b`$, with $`q_b = c_b \bmod L`$: up by one a beat, and by more over the places
that a short bar skips. After an odd bar, the next begins at twelve o'clock again.

*How good is it?* With each song judged by weights fitted to the other 19, the first beats are right (F above 0.7) in 17 of
the 20, F 0.86 on average (a little flattering, as the clues were chosen on the same songs); the strongest beat, used
before, was right in 2. Beats at least 95 % sure were right 94 % of the time. The three misses change metre (*Good
Morning Good Morning*, *Lucy in the Sky with Diamonds*, *All You Need Is Love*). Of 12 excerpts by other artists, judged
by ear with a click on every first beat, 11 were right, and the twelfth, Meshuggah's *Obsidian*, was the least sure. On the development PC's library
(542 songs) the bars are found in 386, 343 of them in 4; the typical one has one odd bar. In those fours the
hardest hits fall on beat 1 in 39 % and on 2 or 4 in 55 %. Read on their own, the two halves of a found song join
without a break in 70 % (chance 25 %, and an odd bar between them breaks the join as well). Where nothing
stands out, as in free playing and much of the classical music, the first beat is a guess, and the legend says so.

**Turn** moves twelve o'clock by whole beats from there, for the songs where the ear disagrees.

**Geometry.** Step $`k`$ of beat $`b`$ is a cell from the angle $`2\pi\,(8q + k - \tfrac12)/(8L)`$ to
$`2\pi\,(8q + k + \tfrac12)/(8L)`$, clockwise from twelve o'clock, with $`q = c_b \bmod L`$ the beat's
place in its bar and $`c_b`$ the running count above (less the **Turn**), in ring $`j = \lfloor c_b/L \rfloor`$: the beats
before the first full bar make a partial ring, and a short bar leaves a gap in its own. The rings share the radii from 0.14 to 0.94 of the
wheel's radius equally, so the song runs from the centre to the rim, and a long song has thinner
rings. Ticks on the rim mark the beats, each at the centre of its beat's first cell, the hit. *Strength* colours a cell on the inferno colour map (dark
violet to yellow, ordered and even in lightness); *Parts* gives it the hue of its beat's letter in
the Form track, with lightness $`0.08 + 0.6\,s_{b,k}`$, so the sections show as bands of rings. A
steady groove draws spokes; a fill or a break tears the rings.

**What counts.** The group, the bars' first beats, the signature and its measures are read from the beats on clear
onsets. The lead-in, and the beats of a fade or a held ending, where the tracker carries the tempo on
([Segments](analysis.md#segments)), are drawn but not counted.

**Groove signature.** Over the song's full groups, the mean strength $`m_i`$ and its 25th and 75th
percentiles at each of the $`8L`$ steps make one closed curve at the radius $`R\,(0.25 + 0.7\,m_i)`$,
with a translucent band between the percentiles and spokes at the beats: the song's rhythm as a
shape. Three measures come with it:

- **steadiness**, the median correlation of a group's $`8L`$ strengths with $`m`$: 0.78 at the
  median song (0.39–0.93); at least 0.5 in 85 % of songs, which draw clear spokes;
- **points a beat**, the peaks of $`m`$ above 1.15 times its mean, divided by $`L`$: 1 in 23 % of
  songs (Holst's *Mars*), 2 in 34 % (eighths: *Hello, Goodbye*, *You're My Best Friend*), 3 in 3 %, and
  in between in the rest;
- **drum level**, the mean of $`m`$.

The legend also gives the median tempo, $`60/\mathrm{median}(d_b)`$ beats a minute. It is not
drawn per beat: the beats' durations vary little (a coefficient of variation of 0.05 at the median
song), which *Unsteadiness* and *Drift* tell better in numbers.

**Cost** (one core of the development PC): a song's wheel 4 ms, 1 of them for its group and 1 for its bars (542 songs 2.1 s); drawing it at
800 pixels about 20 ms; 107 signatures at 110 pixels 0.05 s.

## The band wheel

`analysis/band_wheel.py`, `gui/band_wheel_view.py`; in the Portraits panel (**Wheel of: The band**), in the herbarium and [side by side](#songs-side-by-side).

The rhythm wheel hears the whole band as one drummer. It shows how hard each moment of the bar is hit, but not by whom, and in many songs the interest lies in how the players share the bar out. In *The Girl From Ipanema* the bass plays on 1 and 3, and the guitar's chords fall between the beats. In *Lonely Boy* the drums play on the beats and the bass between them: it starts a note half a beat after 2, 3 and 4 in 93 to 100 % of its bars. The **band wheel** gives each part a ring of its own, so that such things can be read off: what lights up in the same direction is played together.

It needs a song that is separated into its parts, and at best into its [instruments](instruments.md).

**Places.** The wheel is folded as the [rhythm wheel](#rhythm-wheels) is: once round is a group of $`L`$ beats, 4 in 625 of the 680 songs of the development library, 3 in 46, 7 in five, 5 in three and 14 in one, with the bar's first beat at twelve o'clock. *3-3-1*, a tune in seven whose drums hit hardest on 1, 4 and 7, would be a blur on four beats. Each beat has **12** places, which fit sixteenths, triplets and swing alike. Place $`k`$ of the $`12L`$ lies between the angles

```math
\frac{2\pi\,(k - \tfrac12)}{12 L} \quad \text{and} \quad \frac{2\pi\,(k + \tfrac12)}{12 L},
```

so that a beat is in the middle of its first place. A place is 7.5° wide in a bar of four, 10° in one of three and 4.3° in one of seven.

**Rings.** They lie in the order of the [river](parts.md#the-river-of-the-band), which is the same in every song: the drums inside, then the bass, those who accompany, and at the rim those who lead and the voice. The drums have three, 0.62 as wide as the others: the kick, the snare and the cymbals, or rather the three bands of frequency in which [their hits](parts.md#the-hits-of-the-drums) are kept. A part that plays in less than **8 %** of the beats has no ring, and what is left has none, since it mostly echoes the others. A song has one to ten rings, seven or fewer in 82 % of the library.

**Strength** says how clearly a part starts a note at a place, from 0 to 1. It comes from one of two sources, for the whole of a ring.

*From the finer notes*, if a network has read [the notes of the parts](notes.md): with $`t_n`$ the starts of those that count,

```math
v_{b,k} = \begin{cases} 1 & \text{if some } t_n + \delta \text{ lies in place } k \text{ of beat } b \\ 0 & \text{otherwise,} \end{cases} \qquad \delta = \begin{cases} 0 & \text{for the voice} \\ 15 \text{ ms} & \text{for the others.} \end{cases}
```

The $`\delta`$ brings two clocks together. The network hears a note start some 15 ms before the hit by which the program sets its beats: in the library 17 ms for the bass, 15 for the piano, 11 for the electric guitar and 21 for the violins. That is a third of a place at 120 beats a minute, enough to put notes that are played with the drums on the place before. A singer's notes have no such lead.

*From the rises*, for the drums, for percussion, which has hardly any pitch, and in all songs without finer notes. Let $`s_{b,k}`$ be how much a part rises at a place of beat $`b`$, in dB, [where it starts a note](parts.md#the-starts-of-the-notes) or where the drums hit. It is measured beside the part's own strong starts, $`q`$: of the strongest place of each beat in which it plays, the 75th percentile. The strength is

```math
v_{b,k} = \mathrm{clip}\!\left(\frac{s_{b,k}}{\max(q,\ 2 \text{ dB})},\ 0,\ 1\right) .
```

The floor of 2 dB is there for drones. Beside its own strongest rise, a bass that holds one note through the song would light the whole ring, as nothing in it stands out. The notes of a bass begin with some 2.2 dB in the median of 64 songs, and the drone of *Love Respect Truth* has 0.3.

**The average bar.** $`m_k`$ is the mean of $`v`$ at place $`k`$ over the bars in which the part plays, counting only the beats [on the pulse](#rhythm-wheels). From the finer notes that is simply the share of the bars in which a note starts there. It is drawn as bright as it stands out of the ring's quiet places. With $`m_{20}`$ the 20th percentile of the ring's places,

```math
g_k = \mathrm{clip}\!\left(\frac{m_k - m_{20}}{\max\bigl(\max_j m_j - m_{20},\ 0.2\bigr)},\ 0,\ 1\right)^{1.3} .
```

Without that, whatever starts all the time and nowhere more would shine all round. In nine old recordings of the piano alone the crackle of the record passes for drums, and gave bright discs that said nothing. Its strongest place stands out by 0.07 at most; those of the instruments do by 0.10 to 0.60 in their median songs.

**How good it is.** The 100 pop songs of RWC (Goto et al. 2002) have their beats, their bars and the notes of every instrument written down. So the average bar $`m`$ of a ring can be compared with the written one, by their correlation. All the parts of a song, and both sources, share one shift in time, as the written notes lie up to 70 ms beside the record.

| | Songs | From the rises | From the finer notes |
|---|---|---|---|
| Voice | 100 | 0.65 | **0.82** |
| Bass | 90 | 0.84 | **0.93** |
| Piano | 60 | 0.85 | **0.93** |
| Electric guitar | 49 | 0.65 | **0.84** |
| Acoustic guitar | 24 | 0.77 | **0.86** |
| Synthesiser | 9 | 0.70 | 0.71 |
| Organ | 3 | 0.81 | 0.76 |
| *All 339 parts* | | 0.74 | **0.87** |
| *Violins of BabySlakh* | 9 | −0.20 | **0.58** |
| *Woodwinds of BabySlakh* | 4 | −0.28 | 0.29 |

The finer notes moved by a beat and five places give −0.08. Nothing was gained by a strength between 0 and 1, such as how sure the network is, how many notes start together or how hard the sound rises there: none changes the correlation by more than 0.01.

**Every bar** draws the bars themselves within each ring, the first one inside, as many together as fit (a bar takes 2.2 pixels at least). A place is empty where the part does not play, so one sees it come in, leave, and change its pattern.

**While the song plays**, the notes of the bar that sounds are white marks in their places. From the rises they are larger the harder a note starts, from a strength of 0.35 on. The finer notes do not say how hard they are played, so their marks are of one size. One sees at once where a player leaves the habit. The mouse says in how many of the bars a note starts at a place, or at one of the two beside it, as nobody plays quite on time.

**What it shows of the library.** In the 471 songs of four beats with drums, the strongest place of the snare is a beat in 93 % and that of the cymbals in 92 %. The bass is freer: of 526 songs, its strongest place is a beat in only 48 %. In the average bar of the snare, 2 and 4 are both stronger than 1 and 3 in 43 % of the songs, the backbeat of rock and blues, and the other way round in 15 %, some of which will have [their first beat](#rhythm-wheels) wrongly placed. Swing shows as well. In *Rainy Day Woman #12 & 35* the light between the beats does not fall half-way but at two thirds, at 60° in place of 45°, which is what makes it shuffle.

*What may be compared.* The angle means the same in all songs with the same group. The brightness does not, as it is measured within each ring. A dim ring is a part that starts its notes softly or never at the same place.

Strings, soft winds and pads [swell instead of starting](parts.md#the-starts-of-the-notes), so from the rises they are nearly always dim. That is what the finer notes change most. In the 181 songs of the library at the end of 2026, a ring stays nearly dark, its strongest place standing out by less than 0.15, in this share of the songs that have it:

| | Violins | Woodwinds | Plucked strings | Electric guitar | Low brass |
|---|---|---|---|---|---|
| From the rises | 81 % | 68 % | 60 % | 30 % | 100 % |
| From the finer notes | 41 % | 16 % | 8 % | 0 % | 63 % |

In *Hell on Wheels* by the Lemon Twigs the violins turn out to play with the band on every half beat, and in *Tubular Bells* the flute appears.

**Cost** (one core of the development PC): a song takes 8 ms, its drawing included, once its rhythm wheel is known, and some 2 ms more with the finer notes. *Every bar* takes 50 to 70 ms to draw, once for each size.

## Tapestries

A portrait shows the song round one turn and a rhythm wheel folds it on its bars, but the sounds a
song uses and the order in which it uses them are still seen only as a strip along time (the State
strip of the Song panel), where a section that comes back is far from its first appearance. A
**tapestry** weaves the beats in rows, one cell a beat, like stitches in a textile: rows that repeat
stack into a recurring motif, and a new section changes the pattern. Each cell is coloured by a
measure of its beat, and several measures can be drawn side by side at the same layout, Tufte's small
multiples (Tufte 1990), so that the eye can find what changes together. The code is in
`analysis/tapestry.py` and `gui/tapestry_view.py`.

**By parts.** The song is folded on the rhythm wheel's group of $`L`$ beats, from its bars' first beats (its
**Group** and **Turn** apply), and a row holds $`W`$ groups. The parts of the form begin on a bar's first beat, but
not always a whole number of rows after the one before: 65 % of them last a whole number of groups on the development PC's library
(542 songs), and an odd bar shifts what follows. (With the forms before M40, 27 %, about the chance $`1/L`$.) Rows that ran on through the song would start many
parts in the middle of a row. So each part starts a new row, and its first beat keeps its place in
the group, the first unless **Turn** moves it: beat $`b`$ of a part that starts at beat $`a`$ lies in column

```math
(c_a \bmod L) + (c_b - c_a)
```

of the part's rows, wrapping every $`WL`$ columns. A margin before the rows carries the part's letter
in the Form track's colour, and thin lines separate the groups. *Auto* takes
$`W = \max\big(1, \mathrm{round}(\sqrt{n}/L)\big)`$ for a song of $`n`$ beats, so that the picture is
about square; 1, 2 or 4 groups can be chosen instead. Repeats show as recurring rows: a row of one
group agrees with another row of its song in at least 75 % of its cells in 69 % of cases (0.40–0.94
from the 10th to the 90th percentile of songs), against 38 % when the same song's beats are shuffled.
This share of **recurring rows** is a measure of the song, and orders the herbarium.

**Sequential.** The beats are laid out in reading order, $`w`$ to a row: beat $`b`$ in row
$`\lfloor b/w \rfloor`$ and column $`b \bmod w`$. Wrapping a sequence at a chosen width is an old way
of finding a period by eye. When the row is as long as a repeat, like stacks on like in vertical
stripes; when it is one beat too short or too long, each row starts one beat earlier or later in the
pattern, and the stripes lean one way or the other, as steeply as the row is off. Stepping the row
length one beat at a time, the stripes can be watched straightening. *Glow Girl* (repeat period 16)
stacks its blocks at 16 beats a row and leans them at 15 and 17; *Fight* shows vertical stripes at 32
and 96 beats, its phrase and its period, and nothing at 16. Measured with the states, the row length
from 8 to 64 beats whose cells best agree with the cell above is a multiple of the wheel's group in
73 % of songs (27 % by chance) and of the song's repeat period
([Recurrence plots](inside-one-song.md#recurrence-plots)) in 54 % (measured when the group was only 3 or 4), so these are the lengths offered
to try: the group times 1, 2, 4 and 8, and the repeat period. The agreement is modest (28 % of the
cells at the best length, 24 % one beat off, 15 % at the median length), because a state often holds
for several beats: short rows of states show horizontal bands of held sounds rather than columns.

**Measures and colours.** A cell can show any measure every space stores for its beat:

- the **sound state**, in the program's state palette (as in the 3D view and the Song panel: by
  sound or distinct, [Colours and order](sound-states.md#colours-and-order));
- the **part**, in the letters' colours of the Form track;
- the **key**, its place on the circle of fifths as hue and its clarity as saturation, as in the
  portrait;
- a **value** on the inferno colour map (dark violet to yellow, ordered and even in lightness; Smith & van der Walt 2015): the
  scalar measures (loudness, brightness, noisiness, rhythmic activity and their variation within the
  beat, register, pitch spread, harmonic change, the percussive loudness, share and activity, the
  modulation depth and rate), the key's clarity, and the **speed**, the distance from the previous
  beat in the space's coordinates.

A value $`x_b`$ is scaled as $`\mathrm{clip}\big((x_b - q_5)/(q_{95} - q_5),\ 0,\ 1\big)`$ by the 5th
and 95th percentiles of the audible beats, either of the **song** (the default: a song's own spread is
a third to two thirds of the library's, so on the library's scale a loud song is all pale, and its
patterns are lost) or of the **space** (so that songs compare, as portraits do; the herbarium always
uses it). Silent beats are dark, beats without a value (no notes for the register) grey.

**States by sound.** The Tapestry first offered a second state palette, *by sound*, which places the
states' colours as the states lie (on the reference library near states got near colours, correlation
0.83 against 0.00, at the price of contrast, median ΔE 40 against 97). Across the herbarium it groups
the artists in colour families (Aindulmedir reds, Björk blues, *Carmina Burana* ochres), which the
distinct palette's confetti hides. It is now the program's palette for every view, with more contrast
([Colours and order](sound-states.md#colours-and-order)).

**Interaction.** The strands are drawn at the same layout and cell size, each named with its scale,
in a grid of $`c`$ columns and $`\lceil k/c \rceil`$ rows for $`k`$ strands: of the column counts
that leave no row empty, the one whose cells come out largest (the smaller of a cell's width and
height) in the view, so that the grid follows the view's shape. The grid is packed at the strands'
own size and centred across the view;
hovering a beat outlines its cell in every strand, and its tooltip lists its value in each; the
playing beat is outlined too. Each strand is drawn as an image of one pixel a beat, scaled up without
smoothing to a whole number of pixels a cell (into SVG files, as rectangles), so that all cells are
equally wide and an outline falls on the edges of the beat as drawn, inside the lines between groups
and parts.

**Cost** (one core of the reference processor, Intel Core i3-10105): a song's layout and recurring
rows 1.5 ms; a tapestry of four strands of 363 beats made in 10 ms and drawn at 1300 × 700 pixels in
45 ms.

## Key paths

The portrait's hue shows the key beat by beat, but not how the harmony moves: a song that stays at
home and one that travels far and comes back can look alike round the ring. A **key path** draws the
harmony as one line inside the circle of fifths. The code is in `analysis/key_path.py` and
`gui/tapestry_view.py`.

**The point.** Pitch class $`c`$ ($`c = 0`$ for C, 1 for C♯, …) sits at the place $`7c \bmod 12`$ on
the circle of fifths. The seven notes of a major key, F to B for C major, occupy seven neighbouring
places and centre two steps clockwise of the tonic (on D), so each place is turned back by two steps.
With $`\bar s_{b,c}`$ the beat's pitch-class shares averaged over the beats around it (silent beats
count as none),

```math
z_b = \frac{\sum_c \bar s_{b,c}\, e^{\,i\varphi_c}}{\sum_c \bar s_{b,c}}, \qquad
\varphi_c = \frac{2\pi}{12}\,\big((7c \bmod 12) - 2\big).
```

Before the turn, $`z_b`$ is the fifth coefficient of the discrete Fourier transform of the
pitch-class distribution, whose phase places a collection of notes on the circle of fifths and whose
magnitude measures how diatonic it is (Quinn 2006; Yust 2015; Amiot 2016); the circle of fifths of
the Tonnetz (Harte et al. 2006) is the same component. The angle of $`z_b`$, clockwise from twelve
o'clock with C there (the portrait's hues), names the key's place, a major key and its relative minor
alike; its magnitude is how much the notes gather round it: 1 for a single note, 0 for all twelve
equally, and

```math
\frac{1}{7}\left|\sum_{k=-3}^{3} e^{\,i k \pi / 6}\right| = \frac{1 + 2\cos\frac{\pi}{6} + 2\cos\frac{\pi}{3}}{7} \approx 0.533
```

for the seven notes of a key sounding equally. The point is drawn at $`\min(|z_b|/0.7,\ 1)`$ of the
radius, and a dashed circle marks 0.533.

**Smoothing.** Read from each beat alone the point agrees with the key track (within one step) in
58 % of the beats, and the path is a scribble: its steps are 5.4 times longer (3.9–7.2) than averaged
over **8** beats, where it agrees in 76 % (0.53–0.93). *Chords* (8 beats, the default) follows the
chords; *Sections* (32 beats, the key track's section scale) follows the key, and the path draws
together towards its centre.

**The line.** Consecutive beats with notes are joined; the line is as wide as the beat is loud
($`0.5 + 3.5\,\nu`$ times a base width, with $`\nu`$ the loudness on the portrait's scale), coloured
by the part (the Form track's colours) or by time (the inferno map, from the start to the end). It is
drawn in runs of one colour and one of six widths, each one path. The playhead is a dot with the last
16 beats drawn bright.

**Measures.** A key path's **focus**, the median of $`|z_b|`$ over the beats with notes (0.35 at the
median song; 0.22–0.52), follows the key's clarity only loosely (Spearman 0.39 within a song: it also
counts the notes of chords outside the scale); its **spread**, the root mean square distance of its
points from their mean (0.21; 0.14–0.31); and its **wandering**, its length a minute (5.5; 3.4–7.8).
Each tells artists apart: the share of their variance between artists, $`\eta^2`$, is 0.45, 0.31 and
0.37, against about 0.09 for 15 random groups of these songs. *God Save the Queen* draws a tight knot
near C and G; *Mars* a tangle near the centre, its chromatic harmony without a clear key; *Canadian
Sunset* a path that leaves B♭ and E♭ and comes back; Purcell's *Hear my Prayer, O Lord* a thin line
drifting between F and B♭.

**Cost** (one core of the reference processor): a song's key path 0.5 ms; drawn about 80 ms (kept
in a cache until something changes).

## Herbarium

The herbarium draws the portraits of the songs of the current space, all of them, the checked ones,
an artist's or an album's (the song pool of Statistics and Walks), in an order: artist and album
(then track number), title, year, duration, the median of a portrait measure over the song's audible
beats (loudness, brightness, register, key clarity), or any [song statistic](song-statistics.md).
Songs without a value come last. **Pictures: Grooves** draws each song's groove signature instead
of its portrait, and the *Rhythm* orders sort by steadiness, drum level, points a beat or tempo (of
the wheel as chosen from the grooves), or by the tapestry's recurring rows. **Pictures: Tapestries**
draws each song's tapestry in the layout chosen, of the first measure chosen, on the space's scale;
**Pictures: Key paths** its key path, and the *Harmony* orders sort by its focus, spread and wandering
(always over 8 beats). With *Portrait of: Who leads*, the portraits are those [of who leads](#the-portrait-of-who-leads), small, without names and octaves, and with *Wheel of: The band* the grooves are the average bars of the [band wheel](#the-band-wheel); a song without one keeps an empty place. Thumbnails are drawn a few at a time (24 a tick, those on screen
first) into a cache, so a large library fills in while the window stays responsive.

**Cost** (QPainter, one core of the development PC): a portrait's numbers 2–4 ms; drawing it at 900
pixels 5–21 ms; a herbarium of the 535 songs at 110 pixels 2.3 s in all, of 25 songs 0.1 s. Of who leads, the first 80 songs are
there after 1.3 s and all 680 after 12 s, as the notes of each must be read from the disk; all the band wheels after 6 s. On the
reference processor, 161 tapestries or key paths at 120 pixels 1.2 s.

## Songs side by side

`gui/side_by_side.py`; the [Side by side](../user-guide/side-by-side.md) panel.

A picture shows how a song is made. But much of what is worth knowing about it shows only beside another: that this take has a piano solo and that one has none, or that one band returns to the theme and the other never does. Two things can be compared by standing them beside each other, by laying one over the other, or by drawing what sets them apart (Gleicher et al. 2011). *[Compare two songs](across-songs.md#compare-two-songs)* does the last, as it draws how alike each moment of one song is to each moment of another. Circles and squares laid over each other cannot be read, so for the pictures of a whole song the first way is left: a table with a song in each column and a picture in each row. Where the herbarium has one picture of every song, this has every picture of a few songs, up to **24**, and large enough to be read, at least **200** pixels a side.

All pictures of a song are drawn by the same classes wherever they stand (`gui/pictures.py`, `gui/matrix_pictures.py`, `gui/river_view.py`, `gui/talk_view.py`, `gui/score_view.py`), so a picture made for one panel can join the others.

**What may be compared.** The eye takes equal colours and equal places for equal things. In a picture of one song it hardly matters on which scale it is drawn, but beside another it does. The scales are of three kinds:

- **One for every song.** Hue is the key, and an instrument has [one colour](instruments.md#a-colour-for-each) everywhere. The portrait of the sound, the rhythm wheel and the tapestry are drawn on the scales of the whole space (the tapestry with its scale on *Space*, which is where it starts here), and the portrait of who leads goes from E1 to E6 in every song. In the [band wheel](#the-band-wheel) a direction is the same place of the bar, as long as the bars have the same number of beats, and in the [painted score](parts.md#the-painted-score) a height is the same note, from C1 to C7.
- **Beside the song itself.** How loud somebody leads, how wide the [river](parts.md#the-river-of-the-band) and the two sides of [question and answer](parts.md#question-and-answer) are, and how strong the notes of the painted score look, are measured against the loudness of their own song. So they tell a loud moment from a soft one, not a loud song from a soft one. The brightness of the band wheel is measured within each of its rings.
- **Of no meaning elsewhere.** Part A is the part with which a song begins, and its blue says nothing about the blue in another song.

As nobody could remember which is which for twelve pictures, each says it itself: what is the same in every song, and what is each song's own, for the options it has at the moment (`Key` in `gui/picture_keys.py`).

**The self-similarity on one scale.** Alone, the [matrix](inside-one-song.md#self-similarity) of the Song panel stretches its colours from the 5th to the 99.5th percentile of its own values, so that every song shows all the contrast it has. Beside others, that would make a song that never changes look as varied as an opera. So here the colours go from a likeness of **−0.5** to one of **0.95** in every song. These fit nearly all. At 270 points a side, over the 680 songs of the development library:

| | Lowest tenth of the songs | Median | Highest tenth |
|---|---|---|---|
| 5th percentile of the values | −0.59 | −0.47 | −0.34 |
| 99.5th percentile | 0.67 | 0.85 | 0.96 |
| Points beyond the scale | 0.5 % | 4 % | 10 % |

**The same made small.** A point then stands for several beats across, $`B_i`$, and several down, $`B_j`$, and shows the mean likeness of their pairs. As a cosine is a product of unit vectors, that is simply the product of their means,

```math
\bar S_{ij} = \frac{1}{|B_i|\,|B_j|} \sum_{a \in B_i} \sum_{b \in B_j} \mathbf{u}_a^{\top} \mathbf{u}_b
= \bar{\mathbf{u}}_i^{\top} \bar{\mathbf{u}}_j ,
\qquad
\bar{\mathbf{u}}_i = \frac{1}{|B_i|} \sum_{a \in B_i} \mathbf{u}_a ,
```

so even a song of 5 000 beats takes a third of a millisecond. In the recurrence plot the mean is [the share of the pairs that recur](inside-one-song.md#in-the-song-panel), and as its lines are only a beat thin, it is lifted to keep them in sight. In [what comes back](inside-one-song.md#what-comes-back-of-each-part) each point has the most alike of its pairs.

**The tune first.** *What comes back* starts with the tune, not with every part. All parts together make a dark and crowded small square, and each song has other parts. But somebody leads in nearly all of them, and whether they come back to what they played is a question one can put to a trio and to an orchestra.

**One at a time.** The pictures are filled one after another, those in sight first, and between two of them the window answers. While the panel is hidden nothing is worked out. What was worked out for the Portraits panel serves here too, and the other way round.

**Cost** (one core of the development PC): all twelve pictures of a song take less than 0.19 s for half of the songs and less than 0.32 s for nine in ten. The slowest are the rhythm wheel, the portrait of the sound, what comes back and the painted score, some 30 ms each. While they are filled, the window waits 0.13 s at most. Moving the playhead in five pictures of the song that plays takes 1 ms. The image of the largest grid tried, 24 songs in five pictures, takes 3 to 5 s to save. Nothing is stored.

---

← [Walks that mix parts](mixed-walks.md) · [Contents](index.md) · [Storage, caching and cost](storage-and-cost.md) →
