[User guide](index.md) › Meters

# Meters

The measures of the playing song at the playing instant, in the spirit of an amplifier's VU
meters. Each meter is a panel of its own, so it can be docked, stacked as tabs, floated or pinned
like any other (see [The window](window.md)). They read the same per-frame analysis as Timelines, so they appear about a second after a
song starts ("Analysing … frame by frame" meanwhile; the analysis takes about 0.8 s of one processor
core per minute of music, so a few seconds for a long song). During a walk only the pieces are
analysed (a fraction of a second each), the next ones while the current one plays, so the meters follow the walk without a pause. When paused they hold the values at the
playhead, so clicking around in a paused song shows each moment.

- **Levels**: the sixteen single measures (loudness, brightness, noisiness, rhythmic activity and
  their variations, register as a note name, pitch spread in semitones, harmonic change, from the
  last beat to the one before, percussive loudness, share and activity, and modulation depth, as
  an rms depth in percent, and rate, in hertz). Each bar shows a **percentile of the selection**: half-way means a typical
  moment, near the end louder (brighter, …) than nine moments in ten, so measures with different
  units compare at a glance. The real value is on the right; ticks mark 10, 50 and 90 % and, when
  the panel is tall enough, are labelled with the real values there. Bars rise fast and fall in
  about 0.3 s; the thin mark is the recent peak, held for a second.
- **Spectrum**: the level in each of the 64 mel bands, on a fixed scale from −60 to +30 dB (the
  same for every song, so a quiet master looks quieter), with peak marks.
- **Harmony**: the strength of each pitch class (1 = the strongest at this moment), as **Bars**
  (C to B), as a **Circle of fifths** (C at the top, then G, D, A… clockwise; neighbouring keys
  are neighbours on the circle and share similar colours) or as a **Chromatic circle** (C at the
  top, then C♯, D, E♭… clockwise, in order of pitch, with the same colours). On the circle of
  fifths, the arrow points to the tonal centre of what sounds and grows the clearer it is; it
  shrinks when every pitch class sounds alike (noise, drums). On the chromatic circle, a polygon on
  the rim joins the pitch classes at least half as strong as the strongest: the **shape of the
  chord**. Every chord of a kind has the same shape, only turned: a major triad is always the same
  triangle and a minor one its mirror image, a diminished seventh is a square, an augmented triad
  an equilateral triangle. Two more modes show every semitone from C1 to B7, octave by octave,
  so you see not only which notes but how high: **Octaves: grid** (pitch classes across, octaves
  up) and **Octaves: spiral** (C at the top, then C♯, D… clockwise, one turn per octave, the low
  octaves inside). The menu beside the mode picks **Notes** (the notes estimated from the sound,
  overtones explained away) or **Energy** (the level of each semitone, overtones included: a low
  note also lights its octave, fifth and so on above it). Both are scaled to the song, so its
  loudest notes are full. The colours are those of the circle of fifths, stronger the louder the
  note. The **register** (mean pitch of the notes) is a dashed line across the grid, named on the
  right, or a diamond on the spiral; the **bass**, the lowest note at least a third as strong as
  the strongest, is outlined.
- **Bass**: which pitch classes the bass plays (the notes below C3, folded into one octave) and how
  much bass there is: each pitch class as a share of all the notes sounding, full at 60 %, with the
  bass's total share above the meter (*bass 32 % of the notes*). As **Bars**, on the **Circle of
  fifths** or on the **Chromatic circle**, as for Harmony.
- **Timbre**: the outline of the spectrum that the timbre measures describe, its level taken away,
  from −40 to +40 dB across the frequencies: filled for the whole sound, a line for its percussive
  part (the drums' own colour). A bright sound rises to the right and a dark one falls; humps are
  resonances, such as a voice's formants. Where Spectrum shows every band's level, Timbre shows
  the smooth shape that makes a sound recognisable at any loudness.
- **Groove**: the song's rhythm wheel (as in [Portraits](portraits.md)) for one group of beats
  (as many as its rhythm takes to come round, 4 in most songs): 8 places a beat, clockwise, with each beat's hit centred on its number, each as long as the
  drums hit there. The hand
  turns with the music; behind it the places show this group's hits, ahead of it the group
  before's, and a faint outline shows the song's average groove, so you see the pattern and
  whether this bar keeps to it. The group and the tempo are above. The bar's first beat
  is at the top (the rhythm wheel's legend says how sure that is). Needs the song in the current space.
- **Modulation**: how much each band of the sound flickers (6 rows, low to high) at each rate
  (5 columns, 1.5 to 48 times a second), dark for steady and red for strong: a tremolo or a Leslie
  lights the 3–12 Hz columns, speech and chant the 3–6 Hz ones in the middle bands, rolls and
  cymbals the fast ones high up. Its depth and rate as single numbers are in Levels.
- **Space**: a lamp with the current **sound state** (its colour as in the 3D view, its number
  and description, how sure the state model is, and how common the state is), and centre-zero
  meters for the first components of the current space (choose how many at the top right). Zero
  is the selection's average sound; ticks mark one and two times the selection's typical spread
  along that component. The value on the right is in those units. In a **context space** the
  component meters move once a beat: such a space places beats by the sound states around them,
  not by their sound, so they read the playing beat's place in it rather than each moment's sound.

## Arranging the meters

Every meter panel names the playing song at its top left, beside the meter's own controls (the
modes of Harmony and Bass, the number of components of Space; the choices are remembered). A meter
taller than its panel scrolls.

- The layouts **Inside a song** and **Listen** dock all eight as a **grid** of two columns at the
  window's right, the full height of the window: Levels and Spectrum, Harmony and Bass, Timbre and
  Groove, Modulation and Space & state. **Everything** and **Walks** stack them as tabs on the
  right; the other layouts close them.
- **View → Panels → Meters** shows or hides each meter (one that was closed or pinned is docked
  to the right of the 3D views), and **All meters beside the 3D view** docks the whole grid there,
  whatever the layout.
- Any other arrangement is a matter of dragging: drop a meter on another's tab to stack them, on
  one of its edges to split the space, or outside the window to float it (on a second screen, for
  example). *View → Layouts → Save current layout as…* keeps the arrangement.

The song's per-frame analysis is read once for all the meters shown, and only while at least one
is shown: with every meter closed or pinned and slid in, nothing is analysed for them.

---

← [Timelines](timelines.md) · [Contents](index.md) · [Audition](audition.md) →
