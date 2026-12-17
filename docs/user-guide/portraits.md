[User guide](index.md) › Portraits

# Portraits

The **Portraits** panel draws a song as a picture: seven of its measures at once, each in its own
visual channel, so a song can be read as a whole and compared with others at a glance. Open it with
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
- **Size**: the thumbnails, 80–200 pixels.
- **Click** a song to focus it (the other panels follow; switch to *Portrait* to see it large);
  **double-click** to play it. The focused song is outlined in white, the playing one in gold.

---

← [Statistics](statistics.md) · [Contents](index.md) · [Across songs](across-songs.md) →
