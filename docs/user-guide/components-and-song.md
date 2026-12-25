[User guide](index.md) › Components and Song

# Components and Song

## Components

What the current space's components (16 unless the space was fitted with another number) are made
of. The title says how much of the variation they explain together.

- **Top**: for each component, the share of each measure in it (stacked bars). A component mostly
  made of harmony follows chords and key; one made of spectrum and timbre follows instrumentation.
- **Bottom**: how each component correlates with the single measures (red = rises with it,
  blue = falls). This names components: one strongly red on loudness is a loudness axis.
- **Hover** a component for details (its share of the variation, main measures, strongest
  correlations); **click** it for a menu that shows it on X, Y or Z of the 3D view you used last.

## Song

The focused song (or, when none is or it is not in the current space, the first checked one),
seen from inside; during a walk with *Follow the walk* on, the song the walk plays (see
[Walks](walks.md)).

- **Self-similarity matrix** (left): both axes are time; a bright point at (x, y) means the
  moments x and y sound alike. Repeated sections show as bright squares and diagonal stripes
  parallel to the main diagonal.
- **Recurrence** (the choice above the matrix, in place of *Self-similarity*; remembered): the
  song's recurrence plot in the current space, lit wherever two moments at least 4 beats apart
  are among the closest 5 % of the song's pairs, in the colour of the part (A, B, C…) of the moment
  on the horizontal axis (white outside any part). With a whole song in sight, one point stands for
  many pairs of beats, and it is the brighter the more of them come back; zoom in to tell them apart. A **loop** draws short diagonal lines, one beside
  the other; a sound that **stays** (a held chord, a drone) draws filled blocks and stripes; a part
  that returns draws a long diagonal in its colour. The plot is read with the portrait's chord
  options (**Chords: … ▾** beside the choice; the same form as the portrait's, and a change in either
  changes both): the returns found, the portrait's chords, are outlined in light blue on both sides
  of the diagonal, the **longest return** dashed white; grey points are recurrences dropped as held
  sounds. Hover an outline to read it (*16 beats at 1:20 come back at 2:05*). The line above gives
  *Repeats*, *Stays*, *Repeat length* and the repeat period, marked *fixed* (song statistics, which
  do not follow the options), and the longest return, whose times play from there. In a context
  space the plot shows that space's own returns (sections coming back), and the line says that the
  portrait's chords come from the space it was built from. A song needs 64 to 5 000 audible beats.
- **What comes back** (the third choice above the matrix, for songs [separated into parts](parts.md)): where
  the tune, or each part or instrument, plays the same again ([below](#what-comes-back)).
- **State strip**: the sound state of every moment, in the state colours.
- **Form**: the song's parts that come back, as lettered bands (A B A B C B):
  the same letter where the song sounds alike, each letter in its own colour (A blue, B orange, C
  green, as everywhere). Every part begins at the start of a bar, and the form is the same in every space. It is read from the harmony, the drums and
  the sound, so a verse and a chorus that differ only by the tune may share a letter. **Hover** a part to see its letter, which time
  it plays (*2nd of 3*), its times and length in the line above; **Shift+click** two parts to put
  them on the [Audition](audition.md#audition) decks, to hear a part beside its return or beside
  another part.
- **The line above** gives the song's form (*form ABABCB*) and its **form measures**, the first two in the current
  space: **repetition** (the share of its 16-beat stretches that come back elsewhere in it, from 0
  to 1; a sound that stays counts too, so ambient pieces score high), **sounds used** (how many
  sound states it uses: 1 for a song in one state; most songs 4–20) and **parts a minute** (how
  often it changes section). See [How it works](../how-it-works/inside-one-song.md#form-measures).
- **The second line** reads the recurrence plot: **repeats** (passages that come back as passages,
  such as loops and riffs, not counting held sounds; most songs 0.02–0.15), **stays** (staying in
  one sound; most songs 0.02–0.4) and **repeat length** (how long a repeat runs, in beats; a rough
  figure), as in the [Statistics](statistics.md) panel; the song's **repeat period** (*repeats every
  16 beats*: the lag at which it comes back most, often 8, 16 or 32 beats) and its **longest
  return** (*longest return: 31 beats at 1:23 come back at 1:38*): click either time to play from
  there and hear the passage and its return. Repetition, above, counts repeats and stays alike; these
  tell them apart. See [How it works](../how-it-works/inside-one-song.md#recurrence-plots).
- **Novelty**: how much the sound changes around each moment. Its peaks, marked by dashed orange
  lines across all strips, are the boundaries between sections. **Section scale** (default 10 s)
  sets how long a passage must be to count as a section (2 to 60 s): smaller finds more, shorter
  sections.
- Every view follows the playhead; **click** anywhere to play from that moment. Scroll and drag
  zoom and move in time, in the matrix and the strips.

The spectrogram and every other measure over time are in [Timelines](timelines.md#timelines).

### What comes back

The recurrence plot shows where the whole song returns. **What comes back** asks it of each part: does the bass play that riff again, does the singer come back to that tune, does the drummer repeat the pattern? Both axes are time, as in the other two pictures. A point is lit where what a part plays in the next 8 beats is the same at the two moments, in the part's own colour.

- **A diagonal line** is a tune or a pattern that is played again later. **A block** full of lines is one that goes round and round. **Darkness** is something played only once, as most solos are.
- **The boxes** above say which parts are shown. The number beside each name tells how much of what it plays comes back: *Bass 85 %*. Tick one to see it alone, several to compare them, or **All**. Of several, the colour says who repeats, and the brighter a point, the more of those who play do.
- **Tune**, the first box, is no part. It is what [whoever leads](portraits.md#who-leads) plays at each moment, the singer or an instrument, in the colour of whoever leads at the moment across. So a theme that the trumpet begins and the saxophone takes up later has come back. **All** goes without it, as the parts have its notes already; tick it while all of them are ticked, and it is shown by itself. It needs a song separated into its [instruments](parts.md#the-instruments).
- The choice goes on to the next song. A song that has none of the parts ticked shows them all.
- **Hover** a line to read who repeats, and when: *Trumpet, saxophone, piano: 8 beats at 0:37 come back at 2:28*, or who leads there and there, *Tune (saxophone, then piano)*. **Click** to play from there.

To see this picture, or the other two, of several songs at once, open [Side by side](side-by-side.md).

A tune an octave higher counts as the same, one in another key does not. A bass that walks up and down the same few notes comes back a lot even if the player makes it up as they go. A singer who half speaks hardly ever does, as the notes are never quite the same. [How it works](../how-it-works/inside-one-song.md#what-comes-back-of-each-part) explains how alike two passages must be.

---

← [Selections and the Songs panel](selections-and-songs.md) · [Contents](index.md) · [Timelines](timelines.md) →
