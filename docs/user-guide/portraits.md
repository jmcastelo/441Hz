[User guide](index.md) › Portraits

# Portraits

The **Portraits** panel draws a song as a picture: seven of its measures at once, each in its own
visual channel, so a song can be read as a whole and compared with others at a glance; its
rhythm, as a **rhythm wheel**, of the whole sound or of [each player in the band](#the-band); its beats woven in rows, as a **tapestry**; or its harmony, as a
**key path**. A song separated into its instruments can also be drawn as the portrait of [who leads](#who-leads) in it. Open it with
*Everything* (Ctrl+6) or *Walks* (Ctrl+9), where it sits beside the 3D view, or with *View → Panels
→ Portraits*. How the picture is made is in [How it works: Portraits](../how-it-works/portraits.md). To see several songs in several pictures at once, open
[Side by side](side-by-side.md).

## Portrait

**View: Portrait** shows the focused song (as the Song panel and Timelines do), or during a walk
with [Follow the walk](walks.md) on the song the walk plays, its playhead where the walk is in it. Time runs clockwise
from twelve o'clock, one turn the whole song, and a ribbon goes round the circle, one wedge a beat:

- its **distance from the centre** is the register: high notes farther out;
- its **thickness** is the loudness;
- its **hue** is the key, its place on the circle of fifths (C red, G orange, D yellow, … round the
  colour wheel, so neighbouring keys look alike);
- its **saturation** is how clear that key is: drums, noise and chromatic passages fade to grey;
- its **lightness** is the brightness;
- the **rim** shows the song's parts (A B A …) in the colours of the Form track;
- a thinner **ring inside it** shows the phrases each part is made of, most of them 4 bars long, in the part's colour,
  every other one lighter;
- outside the rim, for songs [separated into parts](parts.md), four thin **lanes** show who plays: from the outside in, the voice (green), the rest (blue), the bass (orange) and the
  drums (pink), each brighter where it is louder and dark where it does not play;
- **chords** join passages that return (8 beats or longer by default), drawn a moment after the
  song is chosen: each is a band that grows out of the passage's own wedges, through the centre, into its
  return's, shaded from the one's colours to the other's. Overlapping repeats are merged into one
  band, and bands never cross the ribbon. In a context space they come from the space it was built
  from (the legend says which): a context space blurs neighbouring beats together, so it finds no
  returns of its own.

This is the portrait of *the sound*. **Portrait of** changes it for that of [who leads](#who-leads).

Every portrait of a space is on the same scale, so a quiet song looks quiet next to a loud one.

- **Ribbon**: *Hairy* (the default) draws every beat as it is, so a leaping melody or a flickering
  loudness draws spikes; *Smooth* follows the register's median over 8 beats and the loudness's mean
  over 4, so the ribbon traces the sections.
- **Chords: … ▾** opens the chords' options ([below](#chords)): what to show, and how repeats are
  found and drawn.
- **Legend** shows the colour wheel of the twelve keys and each channel with its scale, in a
  translucent frame over the portrait's top left corner (the portrait keeps its size and shows
  through). Turn it off for a clean picture.
- Hover a beat to read its time, loudness, brightness, register, key, part and phrase (*Phrase 2 of 4 in it: 16 beats*). **Click** a beat to
  play it alone; **double-click** to play on from there, as in the 3D view.
- The two rings work the same way with longer pieces: hover a **part** or a **phrase** to light it and read its times, **click** to
  play it alone, from its first beat to its last, **double-click** to play on from its start.
- On the lanes, hover to read which part it is and how loud, beside the loudness of the whole song. To hear a part alone, choose it in [the player's bar](window.md#the-player); to hear it louder or softer in the song, use the [Mixer](mixer.md).
- While the song plays, the **playing beat** is lit in white, and a small **arrowhead** in the rim
  points to it. When the beat is part of a passage that returns, its chord lights up, and a thin
  **thread** runs through it to the same moment of the return (or, in the return, of its first
  time), which is lit fainter with a fainter arrowhead. As the song plays, the thread sweeps across
  the band. None of this goes into a saved image.
- **Save image…** writes the portrait, square (with the legend over it if shown), as a PNG image
  or, ending the name in *.svg*, as an SVG drawing.

### Who leads

**Portrait of: Who leads** draws the same circle by another question: whom would you follow, listening? The singer, then the guitar in its solo, then the singer again. It needs a song separated into its [instruments](parts.md#the-instruments). Time runs clockwise from the top, as in the other portrait, and

- the **ribbon** is the tune of whoever leads at each moment, in the colour of the voice or the instrument;
- its **distance from the centre** is how high they sing or play, on the same scale in every song. The faint circles are the octaves, with their names above the centre;
- its **thickness** is how loud they are;
- a **drum solo** has no tune: it is drawn as **spokes**, one a beat, as long as the drums are loud;
- the **ring** on the rim shows who leads for how long, with the names outside it where there is room. It is open where nobody leads for a while, as in an introduction before the singer comes in.

**Click a stretch of the ring**, or its name, to play it: that is a solo, from beginning to end. Hover to read whose it is, which of theirs, and when. Hover the ribbon to read the note and how loud it is; click a beat to play it, or double-click to play on from there.

- **The others** draws everybody who plays without leading too, thinner and darker, behind the leader: the bass walking near the centre, the piano between the phrases.
- **Finer notes** is there if a network has read the [notes](parts.md#finer-notes) of the song's instruments. The ribbon of an instrument then follows the highest of its notes, where a piano's or a guitar's tune mostly is. Without the tick it follows the line that 441Hz finds by itself, as it always does for a singer.
- **Ribbon**: *Hairy* draws the note of each beat; *Smooth* the middle one of five, which shows the course of a tune better than its leaps.
- **Legend** names everybody who leads, with how much of the song each has, and **Save image…** works as for the other portrait.

Who leads is worked out by the program, right in some nine beats of ten in jazz records whose soloists are known; now and then it gives a phrase to the wrong player ([How it works](../how-it-works/instruments.md#who-leads)). The picture itself is explained [here](../how-it-works/portraits.md#the-portrait-of-who-leads).

### Chords

**Chords: … ▾** opens a small form beside the portrait, which follows each change a moment later
(the song's chords are found again in the background). Every option is remembered; **Reset** puts
them all back to their defaults. The options are shared with the Song panel's recurrence plot,
which outlines the same returns: a change in either form changes both. The legend's *Chords* row says how many bands are drawn, how much
of the song they cover, and how they were found.

- **Show**: *All repeats* (the default), *Each repeat to the next* (only passages one lag apart,
  which draws a song's period as a chain of neighbouring copies round the ring), or *Off* (the
  ribbon alone, or a cleaner image to save).
- **Threshold** (5 %): how near two beats must be to count as the same, as the share of all pairs of
  beats that do. Raise it to find returns that differ more (a verse sung over another arrangement);
  it also finds more by chance.
- **Held sounds**: *Drop stays* (the default) leaves out only a sound held on from one beat into the
  next; *Drop blocks* also a held passage that comes back (the rule before this option, which finds
  far fewer repeats in songs that hold their chords); *Keep all* keeps even sounds held on.
- **Bridge gaps** (1 beat): a return is not broken by a gap this long, one beat placed off or
  changed. More than 1 starts to invent repeats.
- **Shortest line** (4 beats) and **Shortest chord** (8 beats): the shortest run of beats counted, and
  the shortest repeat drawn.
- **Lag** and **Lag tolerance** (with *Each repeat to the next*): how far apart a repeat and the next
  are, the song's **Repeat period** by default or a number of beats, and how far off a lag may be
  (± 1).
- **Most** (40): the longest chords kept, after overlapping ones are merged.
- **Lighten** (60 %) and **Opacity** (72 %): the chords' colours lifted towards light, so that a dark
  song's show, and how opaque they are.

How far each setting can be trusted (how much it finds in songs whose beats were shuffled, which
have no real repeats) is in [How it works: Parts and repeats](../how-it-works/portraits.md#parts-and-repeats).

## Rhythm wheel

**View: Rhythm wheel** shows how the focused song moves. Each beat stores where the drums hit inside
it; the wheel folds the song on a group of beats, as a bar is felt:

- the **angle** is the place in a group of beats (4 in most songs), clockwise, with ticks on the rim at the
  beats, each in the middle of its beat's first cell, where the hit is;
- each **ring** is one group, from the centre (the song's start) to the rim (its end);
- each cell's **colour** is how hard the drums hit there.

A steady groove draws spokes; a fill, a break or a new section breaks the rings. A song without
drums is dim. The legend gives the tempo (beats a minute), the groove's **steadiness**, its **points
a beat** (1: on the beats; 2: eighths; 3: a shuffle or triplets) and the drum level.

- **Group**: *Auto* folds the song on the beats its rhythm takes to come round: 3, 4, 5 or 7 (10 or 14 when the
  tracked beats go twice as fast), and 4 when no other stands out. Or set it, from 3 to 16 beats. The
  bars at the foot of the legend help: they show how alike the rhythm is 1 to 24 beats on, with the group's
  multiples lit. A tall unlit bar is a group worth trying: at 8, a pattern two bars long.
- **Twelve o'clock** is the bar's first beat, worked out from where the drums hit and where the harmony and the
  loudness change. The snare, often the hardest hit, then falls on 2 and 4. The legend says how sure it is, or that it is
  a guess, as in free playing and much classical music. A short bar leaves a gap in its ring, and the next starts at
  the top again.
- **Turn**: if you hear the bar start elsewhere, turn the wheel by whole beats, up to once round the group.
- **Colour**: *Strength* (dark violet to yellow) or *Parts* (each part's colour, as in the Form
  track, lighter where the drums hit harder), which shows the sections as bands of rings.
- Hover a beat to read its time, its place in the group, its percussive loudness and its strengths.
  **Click** to play it, **double-click** to play on. While the song plays, a short hand in the
  centre turns with the music, on a beat's tick as it sounds, and the cells of the beat it is in are
  outlined. The outline moves on as the hand enters the next beat's first cell.
- **Legend** and **Save image…** work as for the portrait.

Wheels work in every space, context spaces included. How they are made is in [How it works:
Rhythm wheels](../how-it-works/portraits.md#rhythm-wheels).

This is the wheel of *the mix*. **Wheel of** changes it for that of [the band](#the-band).

### The band

**Wheel of: The band** asks the same of each player: at which places of the bar do you come in? It needs a song [separated into parts](parts.md), and tells most with its [instruments](parts.md#the-instruments).

- Each part has a **ring** in its own colour. The drums are inside, in three thin rings (the kick, the snare and the cymbals), then the bass, then those who accompany, and at the rim those who lead and the voice. The legend names them, with how much of the song each plays in.
- The **angle** is the place in the bar, as in the wheel of the mix: the first beat at the top, and round clockwise. Between two beats there are twelve places, so half-way, thirds and quarters of a beat all have their own.
- A place is **bright** where the part often starts a note, beside the other places of its ring. So what is bright in the same direction is played together, and what is bright between the beats is off the beat. In *Lonely Boy* the bass comes in between the beats, against the drums; in *The Girl From Ipanema* it plays on 1 and 3.
- **Rings**: *Average bar* shows the habits of each. *Every bar* draws within each ring all the bars of the song, from its start (inside) to its end, and leaves empty where the part does not play, so you see it come in, leave, or change its pattern.
- **Finer notes** is there if a network has read the [notes](parts.md#finer-notes) of the song's parts. A ring then shows in how many of the bars a note starts at each place. Without the tick, or without those notes, it shows where the part suddenly grows louder, as it always does for the drums and percussion.
- **While the song plays**, a hand turns and **white marks** show the notes of the very bar that sounds. Where the marks leave the bright places, somebody does something else than usual.
- Hover a place to read whose it is and how often: *Bass, half a beat after beat 3: a note starts here, or just beside, in 100 % of the bars in which it plays*.
- **Click** a place to play once round from there: of the bar that sounds, or of the first one with a note there (with *Every bar*, of the bar you click). **Double-click** to play on.
- **Group** and **Turn** are those of the wheel of the mix.

Strings, soft winds and pads swell instead of growing loud at once. So without the finer notes their rings stay nearly dark, and what a singer does is less sure than what a bass does. With them most of these light up; a trombone or a horn often stays dark. A ring is bright beside itself only: it does not say who is the louder. How it is made is in [How it works: The band wheel](../how-it-works/portraits.md#the-band-wheel).

## Tapestry

**View: Tapestry** weaves the focused song's beats in rows, one small cell a beat, coloured by a
measure. Rows that repeat stack into a motif, and a new section changes the pattern.

- **Layout**: *By parts* folds the song on the rhythm wheel's group of beats (its **Group** and
  **Turn** apply): each part of the form starts on a new row, marked with its letter in the Form
  track's colour, and thin lines separate the groups. **Row** sets the groups a row: *Auto* (about
  square), 1, 2 or 4. *Sequential* lays the beats out in reading order, left to right and top to
  bottom, as many a row as **Row** says (1–128 beats).
- **Finding a period.** In *Sequential*, step **Row** one beat at a time. When a row is as long as
  something that repeats, like stacks on like in vertical **stripes**; one beat too short or too long,
  the stripes **lean** one way or the other. **Try** offers the lengths most worth trying: the group
  times 1, 2, 4 and 8, and the song's repeat period (from its recurrence, a moment after the song is
  chosen).
- **Measures**: tick one or more in the menu, which stays open while you tick; each is drawn as its
  own tapestry, at the same layout and cell size, so a section that is at once louder, brighter and
  in another key shows in all of them. Several tapestries are laid out in a grid that follows the
  view's shape: a row in a wide view, a column in a tall one, rows of two or three in between,
  whichever gives the largest cells. The menu has:
  - *Categories*: **State** (the sound state, in the colours of the 3D view and the Song panel, as
    chosen in **View → State colours**: by sound, so that across the herbarium artists come out in
    colour families, or distinct), **Part** (the Form track's
    colours), **Key** (as in the portrait: the hue is the place on the circle of fifths, grey where
    the key is unclear);
  - every value a space stores for a beat (loudness, brightness, register, the drums, and so on, in
    groups as in Timelines), the key's **clarity** and the **speed** (how far the beat moves in the
    space), from dark violet (low) to yellow (high).
- **Scale** (for values): *Song* stretches each measure over the song's own range, so patterns
  within it show at full contrast; *Space* uses the whole space's range, so two songs compare,
  as they do [side by side](side-by-side.md).
  Silent beats are black, beats without a value (no notes for the register) grey.
- Hover a cell to outline its beat in every tapestry and read its time, part and each measure's
  value. While the song plays, the playing beat's cell is outlined on its edges. The legend, a strip along the bottom,
  names the layout and each measure's colours.
- **Legend** and **Save image…** work as for the portrait (SVG drawings keep every cell as a
  rectangle).

## Key path

**View: Key path** draws the focused song's harmony as a line inside the circle of fifths, the twelve
keys round the rim in the portrait's colours (C at twelve o'clock, G next clockwise). Each point is
where the notes sounding around that beat gather: near the rim when they belong to one key, nearer
the centre the less they do (a dashed circle marks where the seven notes of a key, all sounding
equally, would put it). A major key and its relative minor share a place.

- A song that stays at home draws a tight **knot** near the rim; one that modulates travels round
  and, often, comes back; harmony without a clear key (chromatic passages, drums alone) stays near
  the **centre**. *God Save the Queen* is a knot near C and G; Holst's *Mars* a tangle in the middle.
- The line is as **wide** as the music is loud. **Colour**: *Parts* (the Form track's colours) or
  *Time* (dark at the start, bright at the end).
- **Path**: *Chords (8 beats)* averages the notes over 8 beats, so the path follows the chords;
  *Sections (32 beats)* over 32, so it follows the key, and draws closer to its centre.
- The legend gives the song's **focus** (how close to the rim it stays), **spread** (how far its
  points lie apart) and **wandering** (how far it travels a minute).
- Hover near the line to read the nearest beat: its time, part and the key it points at. While the
  song plays, a dot marks the playing beat, with the last 16 beats drawn bright.
- **Legend** and **Save image…** work as for the portrait.

Tapestries and key paths work in every space, context spaces included. How they are made is in [How
it works: Tapestries](../how-it-works/portraits.md#tapestries) and [Key
paths](../how-it-works/portraits.md#key-paths).

## Herbarium

**View: Herbarium** draws songs of the current space as small portraits, in a grid, so albums and
artists can be compared at a glance. (A few songs, large and in several pictures, are for
[Side by side](side-by-side.md).) Thumbnails fill in a few at a time; the window stays usable
meanwhile.

- **Songs**: *All songs in the space* (the default), the *Checked songs* (following the Songs list
  as you check and uncheck), one **artist** or one **album** (type to search; artists and albums are
  grouped, albums under their artist), as in Statistics and Walks.
- **Order**: *Artist and album* (the default), *Year*, *Title*, *Duration*, the median of a portrait
  measure (*Loudness*, *Brightness*, *Register*, *Key clarity*), or any song statistic (type to
  search the grouped list).
- **Pictures**: *Portraits*, of the sound or, with **Portrait of**, of [who leads](#who-leads), which tells at a glance the songs of one singer from those that hand the tune round (a song not separated into its instruments keeps an empty place); or *Grooves*: each song's **groove signature**, its rhythm wheel
  averaged into one curve round the group (with a band for how much it varies). A straight beat is a
  four-pointed star, eighths an eight-pointed one, a shuffle has three points a beat, a song without
  drums a small circle. With **Wheel of: The band** the grooves are the [wheels of the band](#the-band), a ring for each part (songs not separated keep an empty place). **Group** and **Turn** apply to both. *Tapestries* draws each
  song's tapestry in the **Layout** and **Row** chosen, of the first measure ticked, on the space's
  scale (so songs compare). *Key paths* draws each song's key path, with the **Colour** and **Path**
  chosen.
- **Order** also has a *Rhythm* group: *Groove steadiness*, *Drum level*, *Points a beat*, *Tempo*,
  *Recurring rows* (how much of the song's tapestry, folded on its groups, repeats); and a *Harmony*
  group: *Key focus*, *Key spread*, *Key wandering*.
- **Size**: the thumbnails, 80–200 pixels.
- **Click** a song to focus it (the other panels follow; switch to *Portrait* to see it large);
  **double-click** to play it. The focused song is outlined in white, the playing one in gold.

---

← [Statistics](statistics.md) · [Contents](index.md) · [Side by side](side-by-side.md) →
