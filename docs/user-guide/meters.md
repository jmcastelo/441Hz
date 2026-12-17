[User guide](index.md) › Meters

# Meters

The measures of the playing song at the playing instant, in the spirit of an amplifier's VU
meters. They read the same per-frame analysis as Timelines, so they appear about a second after a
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
  (C to B) or as a **Circle of fifths** (C at the top, then G, D, A… clockwise; neighbouring keys
  are neighbours on the circle and share similar colours). On the circle, the arrow points to the
  tonal centre of what sounds and grows the clearer it is; it shrinks when every pitch class
  sounds alike (noise, drums). Two more modes show every semitone from C1 to B7, octave by octave,
  so you see not only which notes but how high: **Octaves: grid** (pitch classes across, octaves
  up) and **Octaves: spiral** (C at the top, then C♯, D… clockwise, one turn per octave, the low
  octaves inside). The menu beside the mode picks **Notes** (the notes estimated from the sound,
  overtones explained away) or **Energy** (the level of each semitone, overtones included: a low
  note also lights its octave, fifth and so on above it). Both are scaled to the song, so its
  loudest notes are full. The colours are those of the circle of fifths, stronger the louder the
  note. The **register** (mean pitch of the notes) is a dashed line across the grid, named on the
  right, or a diamond on the spiral; the **bass**, the lowest note at least a third as strong as
  the strongest, is outlined.
- **Space**: a lamp with the current **sound state** (its colour as in the 3D view, its number
  and description, how sure the state model is, and how common the state is), and centre-zero
  meters for the first components of the current space (choose how many beside the title). Zero
  is the selection's average sound; ticks mark one and two times the selection's typical spread
  along that component. The value on the right is in those units. In a **context space** the
  component meters move once a beat: such a space places beats by the sound states around them,
  not by their sound, so they read the playing beat's place in it rather than each moment's sound.

The meters are laid out in one column (scroll if the panel is short), or in two when the panel is
wide.

---

← [Timelines](timelines.md) · [Contents](index.md) · [Audition](audition.md) →
