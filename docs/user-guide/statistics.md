[User guide](index.md) › Statistics

# Statistics

The **Statistics** panel puts a selection of songs in numbers: each song's home key and 39
statistics of its key, sections, recurrence, tempo, sound and harmony, in a table you can sort, with views of
how they spread, how artists or albums differ, which keys the songs are in, how their sections
behave and what sets the selection apart from the rest. Open it with *View → Panels → Statistics*;
it is pinned to the bottom edge in every layout but *Everything* (Ctrl+6), where it is docked below.
[How it works](../how-it-works/song-statistics.md) defines every statistic.

The statistics of a space are computed the first time the panel shows it (about 20 ms of one
processor core a song, so about 5 s for 160 songs; in the background above 40 songs, "Computing the
statistics of … songs…" showing meanwhile) and kept, for the last four spaces; the Map shares them. The panel computes nothing
while it is hidden.

## Choosing the songs

- **Space**: the toolbar's (followed as it changes) or another space of the selection. The
  sections, form measures, recurrence statistics and sound states come from it; keys, tempo and sound
  are the same in any space. In *harmony*, *Repeats* finds chord loops and *Stays* held harmony; in
  *percussion*, *Repeats* finds groove loops.
- **Songs**: all songs of the space, the checked ones, an artist or an album (type to search).
- **Compare with**: *All music* (all the space's songs) or *Nothing*. The views draw the
  comparison behind the songs, except when the songs are all of the space (there is nothing to
  compare them with).

## The table

One row per song: **Artist**, **Title** and the [columns](#the-columns) you choose. Hover a header for
what it measures. Click it to sort (songs without a value go last) and to show that statistic in the
view; **right-click** it to hide the column. The status line says how many songs there are, how many
have no clear key (their key statistics show "–"), and what the songs are in order of when its column
is not shown.

- **Click** a song to focus it (the other panels follow; the views mark it in yellow);
  **double-click** to play it.
- **Right-click** the selected songs to **check** them (added to the checked songs), **copy** them
  (tab-separated, to paste into a spreadsheet), or **Export CSV…** the table: the columns shown and the
  songs in their order (plain numbers, units in the header). **Export CSV with all columns…** writes
  the hidden ones too.

### The columns

There are 39 statistics and the home key, too many to read at once. **Columns**, above the table, shows
those about one thing:

| preset | what it shows |
|--------|---------------|
| **Overview** | a few of each kind, the ones easiest to read: home key, sections, repetition, tempo, loudness, dynamic range, brightness, tune pitch, voice, drums and duration |
| **Key and harmony** | the key, how clear it is, how it changes and how long it holds; how much the chords move; how high the tune lies |
| **Form and repeats** | sections, their length, what repeats, and how much of the tune and of the bass comes back |
| **Rhythm** | tempo, how steady it is, onsets, and how much of the song the drums play in |
| **Sound** | loudness and brightness, how smoothly they move, how much bass, how many sounds |
| **Who plays** | the share of the song in which the voice, the drums, the bass and each family of instruments play, and in which two sides of the band take turns; how high the tune lies |
| **All** | everything |

**Choose…** opens a form with every column to tick, by groups (a group's own box ticks them all, or none).
What you tick is shown at once, and the list says *Custom*. To keep it, write a name under **Save as a
preset** and press **Save**: it joins the list, and **Remove this preset** forgets it. The order of the
songs does not change with the columns, so you can sort by loudness and then look at the keys of the
loudest songs.

What each column says, by group:

- *Key*: **Home key** (*G / Em*: a major key with its relative minor; hover it for the full name) and how
  clear it is, how much of the song stays in it, how it changes.
- *Sections*: how many, how long, and how alike. **Repetition** counts repeats and stays alike; *Repeats*
  and *Stays* tell them apart.
- *Recurrence*: **Repeats**, passages that come back as passages, such as loops and riffs; **Stays**,
  staying in one sound, such as held chords and drones; **Repeat length**, how long a repeat runs, in beats;
  **Tune comes back** and **Bass comes back**, how much of the tune, and of what the bass plays, is played
  again elsewhere in the song, near 100 % for a riff and near 0 for a long solo (for
  [separated](parts.md) songs, the tune only with their instruments). Songs with fewer than 64 audible beats
  have none.
- *Tempo*: with **Jitter**, how many milliseconds the beats typically fall from where the beats round them
  say they were due, about 1 for a machine, 13 for a typical song, 30 and more for free playing. Songs whose
  beats mostly lack a clear hit (much orchestral and sung music) have none.
- *Sound*: with **Loudness smoothness** and **Brightness smoothness**, how the level moves within a bar or
  two, about 0.6 for choppy, punchy songs, 1 for most, 1.5 for smooth swells.
- *Harmony*, and *Tune* (**Tune pitch**: how high the voice or the lead instrument typically lies, as a note
  name).
- *Parts*: **Voice**, **Drums** and **Bass**, the share of the song in which each plays (the voice may be a
  trumpet or a violin that leads like one); and **Winds**, **Guitars**, **Keyboards** and **Strings**, for songs
  separated into their instruments, where "–" means that the family was not found, but that much of the sound
  has no name, as in an orchestra. **Turns** is the share of the song in which two sides of the band answer
  each other, such as a singer and a trumpet: sort by it to find such songs, and look at them with the
  [question and answer](timelines.md#timelines) of Timelines. Under 10 % it is mere chance. All these,
  and the two that come back, are only for songs
  [separated into parts](parts.md): while there are none they are not shown, and grey in the form.
- *Song*: its duration.

## Views

Beside the table, the buttons choose a view. A line of text above each view gives its numbers.

- **Distribution**: a histogram of the **Statistic** chosen (or the column last clicked) over the
  songs, in % of them; the comparison as grey steps behind, in % of its songs; the median dashed,
  the 10th–90th percentiles shaded and the focused song as a yellow line.
- **Groups**: the statistic **by** artist, album, genre, decade or selection: a box per group with
  at least 3 songs (the line from its 10th to 90th percentile, the box from the 25th to the 75th, a
  white tick at the median), highest at the top; *All music*'s median dashed, the focused song in
  yellow. Which artists play loudest, which albums are steadiest in tempo, which decade changes key
  most?
- **Keys**: the circle of fifths, a bar on each key for the share of songs whose home it is, blue
  for songs that lean major and orange for minor; the comparison as grey outlines; the focused
  song's key in yellow.
- **Sections**: every section of the songs, pooled. Left, how far its key lies from its song's home,
  in steps round the circle of fifths (+1 a fifth up, towards the dominant; −1 a fifth down);
  right, how long it lasts in beats, multiples of 4 darker (sections over 96 beats in the last bar).
- **Profile**: what sets these songs apart from the comparison. One row per statistic, the most
  unusual at the top: the dot is where the songs' median lies among all the space's songs (0 to
  100th percentile), the line their 10th to 90th percentiles, the grey band the middle 80 % of all
  music; each row's label gives the songs' median and, in brackets, all music's. The focused song
  shows as yellow triangles. As many rows as fit are shown: enlarge the panel for more.

**Show in the Map** (beside the Statistic, in *Distribution* and *Groups*) puts the statistic on X
and the one chosen **against** it on Y in the Map's [Axes layout](map.md#layouts), every song of the
selection placed by them. The Map reads the toolbar's space.

The panel remembers its space, songs, comparison, columns, presets, view, statistics, grouping, sort and divider.

---

← [Map](map.md) · [Contents](index.md) · [Portraits](portraits.md) →
