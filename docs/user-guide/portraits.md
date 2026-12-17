[User guide](index.md) › Portraits

# Portraits

The **Portraits** panel draws a song as a picture: seven of its measures at once, each in its own
visual channel, so a song can be read as a whole and compared with others at a glance; or its
rhythm, as a **rhythm wheel**. Open it with
*Everything* (Ctrl+6) or *Walks* (Ctrl+9), where it sits beside the 3D view, or with *View → Panels
→ Portraits*. How the picture is made is in [How it works: Portraits](../how-it-works/portraits.md).

## Portrait

**View: Portrait** shows the focused song (as the Song panel and Timelines do). Time runs clockwise
from twelve o'clock, one turn the whole song, and a ribbon goes round the circle, one wedge a beat:

- its **distance from the centre** is the register: high notes farther out;
- its **thickness** is the loudness;
- its **hue** is the key, its place on the circle of fifths (C red, G orange, D yellow, … round the
  colour wheel, so neighbouring keys look alike);
- its **saturation** is how clear that key is: drums, noise and chromatic passages fade to grey;
- its **lightness** is the brightness;
- the **rim** shows the song's parts (A B A …) in the colours of the Form track;
- **chords** through the centre join passages that return (8 beats or longer), drawn a moment after
  the song is chosen. In a context space they come from the space it was built from (the legend
  says which): a context space blurs neighbouring beats together, so it finds no returns of its own.

Every portrait of a space is on the same scale, so a quiet song looks quiet next to a loud one.

- **Ribbon**: *Hairy* (the default) draws every beat as it is, so a leaping melody or a flickering
  loudness draws spikes; *Smooth* follows the register's median over 8 beats and the loudness's mean
  over 4, so the ribbon traces the sections.
- **Legend** shows the colour wheel of the twelve keys and each channel with its scale, in a
  translucent frame over the portrait's top left corner (the portrait keeps its size and shows
  through). Turn it off for a clean picture.
- Hover a beat to read its time, loudness, brightness, register, key and part. **Click** a beat to
  play it alone; **double-click** to play on from there, as in the 3D view.
- A thin **hand** marks the playhead while the song plays.
- **Save image…** writes the portrait, square (with the legend over it if shown), as a PNG image
  or, ending the name in *.svg*, as an SVG drawing.

## Rhythm wheel

**View: Rhythm wheel** shows how the focused song moves. Each beat stores where the drums hit inside
it; the wheel folds the song on a group of beats, as a bar is felt:

- the **angle** is the place in a group of 4 beats (or 3), clockwise, with ticks on the rim at the
  beats;
- each **ring** is one group, from the centre (the song's start) to the rim (its end);
- each cell's **colour** is how hard the drums hit there.

A steady groove draws spokes; a fill, a break or a new section breaks the rings. A song without
drums is dim. The legend gives the tempo (beats a minute), the groove's **steadiness**, its **points
a beat** (1: on the beats; 2: eighths; 3: a shuffle or triplets) and the drum level.

- **Group**: *Auto* chooses 3 beats when the grooves are most alike three beats apart, else 4; or
  set *3 beats* or *4 beats*.
- **Turn**: bars are not measured, so the beat with the strongest hits is put at twelve o'clock. If
  you hear the bar start elsewhere, turn the wheel by whole beats.
- **Colour**: *Strength* (dark violet to yellow) or *Parts* (each part's colour, as in the Form
  track, lighter where the drums hit harder), which shows the sections as bands of rings.
- Hover a beat to read its time, its place in the group, its percussive loudness and its strengths.
  **Click** to play it, **double-click** to play on. While the song plays, the playing beat is
  outlined and a short hand in the centre points to its place in the group.
- **Legend** and **Save image…** work as for the portrait.

Wheels work in every space, context spaces included. How they are made is in [How it works:
Rhythm wheels](../how-it-works/portraits.md#rhythm-wheels).

## Herbarium

**View: Herbarium** draws songs of the current space as small portraits, in a grid, so albums and
artists can be compared at a glance. Thumbnails fill in a few at a time; the window stays usable
meanwhile.

- **Songs**: *All songs in the space* (the default), the *Checked songs* (following the Songs list
  as you check and uncheck), one **artist** or one **album** (type to search; artists and albums are
  grouped, albums under their artist), as in Statistics and Walks.
- **Order**: *Artist and album* (the default), *Year*, *Title*, *Duration*, the median of a portrait
  measure (*Loudness*, *Brightness*, *Register*, *Key clarity*), or any song statistic (type to
  search the grouped list).
- **Pictures**: *Portraits*, or *Grooves*: each song's **groove signature**, its rhythm wheel
  averaged into one curve round the group (with a band for how much it varies). A straight beat is a
  four-pointed star, eighths an eight-pointed one, a shuffle has three points a beat, a song without
  drums a small circle. **Group** and **Turn** apply to the signatures too.
- **Order** also has a *Rhythm* group: *Groove steadiness*, *Drum level*, *Points a beat*, *Tempo*.
- **Size**: the thumbnails, 80–200 pixels.
- **Click** a song to focus it (the other panels follow; switch to *Portrait* to see it large);
  **double-click** to play it. The focused song is outlined in white, the playing one in gold.

---

← [Statistics](statistics.md) · [Contents](index.md) · [Across songs](across-songs.md) →
