[User guide](index.md) › Map

# Map

Every other view follows songs beat by beat; the Map shows each song of the selection as **one
point**. Songs that sound alike lie close together. What "alike" means is the **perspective**:
the measures you tick. Open it with **Songs map** (Ctrl+8) or *View → Panels → Map*.

The first time, every song is summarised (its typical level and range of each measure, its average
spectrum, timbre and harmony, its tempo); this takes about 4 ms of one processor core a song, in the background when
there are many, and is kept for later.

## Perspective

**Perspective** lists presets (*Everything*, *Dynamics*, *Pitch*, *Spectrum*, *Timbre*, *Harmony*,
*Key*, *Circle of fifths*, *Sound states*, *Form*, *Song statistics*, *Modulation*) and a tick box for every measure, plus:

- **Key (pitch classes)**: which pitch classes sound, by key, so songs in the same key gather;
- **Harmony (key-free)**: the same, shifted so that every song's strongest pitch class comes first,
  so songs with the same kind of harmony gather whatever their key; plus **tonal clarity** (how
  clearly one tonal centre stands out);
- **Circle of fifths (key)**: each song's mean place on the circle of fifths, so songs gather by
  key around a circle, related keys (a fifth apart) side by side;
- **Tempo**;
- **Sound states (current space)**: how each song shares its time among the space's sound states
  (the comparison of *Similar songs*);
- **Form (current space)**: how each song is built: its **repetition**, **sounds used** and **parts
  a minute** (as in the [Song panel](components-and-song.md#song)), so repetitive songs gather apart
  from through-composed ones, and songs that change section often apart from those that hold one.
  The first two follow the toolbar's space; the parts are the same in all. While a space's forms are being
  added (after an update, in the background) the item is unavailable.
- **Song statistics (current space)**: the [Statistics](statistics.md) panel's 39 numbers per song
  (how clear its key is and how often it changes, its sections, how much it loops and stays, its
  tempo, steadiness, loudness, dynamic range…), so songs gather by how they are built and played rather than by their sound
  alone; a song without a clear key sits at the middle of the key statistics. Computed once per
  space (about 20 ms of one processor core a song, the first time; above 40 songs in the background,
  the item unavailable meanwhile and drawn when they arrive) and shared with the Statistics panel.

Every block of measures counts equally, however many numbers describe it, as in the spaces: the
64 bands of the spectrum count as much as timbre, or as the eight single measures of dynamics and
texture and tempo together (the dynamics block); register and pitch spread form a block of their
own. For pitch, a song is summarised by the share of its notes in each octave, for bass by how much
bass it has and on which pitch classes.

## Layouts

- **Map**: the axes are the main directions in which these songs differ, for the ticked measures.
  Each axis is named after what changes most along it, e.g. *1st (44 %): uneven rhythm, changing
  noisiness ↔ even rhythm, steady noisiness*; the percentage is the share of the songs'
  differences along that axis. **Arrows** show the measures behind the map: an arrow points to
  where songs high in that measure lie, and the longer it is, the better the map shows that
  measure. The status line says how much of the songs' differences the map shows ("This map shows
  43 % of how these 109 songs differ"); when that is low, two songs close on the map can still
  differ in something not shown, so check the nearest songs (below), which use everything.
- **UMAP**, **densMAP**, **PaCMAP**, **t-SNE**: each song is placed beside the songs nearest to it,
  as the 3D view's layouts place beats. On the PCA map a song's ten nearest songs are mostly
  elsewhere (on a library of 500 songs, four in five of them); on these maps far fewer are lost, so
  groups of alike songs show as clumps and a song's neighbours on the map are, much more often,
  the ones the *Nearest* list gives. In exchange, distances between clumps mean less: two clumps
  far apart are not necessarily very different. **t-SNE** keeps the most neighbours, **densMAP**
  the distances best; UMAP gives the clearest clumps, PaCMAP a rounder whole. Their axes have no
  meaning of their own (*t-SNE 1*, *t-SNE 2*, with the measures that grow along them, and no
  percentage), and the arrows only roughly show where each measure grows: to read a measure on
  these maps, **colour** by it. The maps are turned to match the PCA map, so the songs stay on about
  the same side when you switch. A few hundred songs are placed at once; more (or sections) in the
  background: meanwhile the map keeps its last picture if it showed the same songs (another layout or
  perspective), or stays empty, saying what is being placed, if the points changed (songs and
  sections, another selection); switching back to a layout already made is instant.
  With fewer than 10 songs the PCA map is shown. With few songs (a few dozen) the PCA map keeps
  neighbours as well or better; the status line tells you.
- **Axes**: X and Y (and Z in 3D) are measures you choose, in their units: the median, 10th or 90th
  percentile of any of the sixteen single measures (register on a note-name axis), tonal clarity, the share of the strongest pitch
  class, tempo, duration, year, a form measure in the current space (repetition, sounds used,
  parts a minute), or one of the 32 song statistics (named "… (song statistic)"; the Statistics
  panel's **Show in the Map** sets two of them). **Ranges** draw each song's 10th to 90th percentile (short: the
  song stays put; long: it travels); **Medians** draw the selection's medians. The status line
  gives the correlation of X and Y, and how many songs have no value (missing year…) and are left
  out. The perspective then decides only the nearest songs and the matrix.

The status line also says how **faithful** the map is, for every layout but Axes: *neighbours kept*
(of each song's ten nearest songs, the share that are also among its ten nearest on the map) and
the correlation *ρ* between distances on the map and in the perspective (*far*: among the songs far
apart), as the 3D view does for its layouts.

The menu beside the layout chooses **2D**, **3D** or **Matrix**:

- **2D** is the default; arrows are limited to the ten longest in 2D, six in 3D.
- **3D**: the Map layout shows three main directions (a neighbour layout, a placement in three
  dimensions), the Axes layout a third measure on Z (each
  axis scaled to the box, ticks in its units). Drag to turn, scroll to zoom; **Home** and
  **↓X ↓Y ↓Z** look from the default direction or straight down an axis (↓Z is the 2D view of X
  and Y). **Drop lines** link each song to the floor, so height and place read separately.
- **Matrix**: the distance between every two songs in the perspective, ordered so that similar
  songs sit together: bright blocks are groups of songs alike. The strip on the left shows each
  song's colour (see *Colour* below); below the matrix, one colour bar for the distances and, when
  songs are coloured by a measure, another for the strip. Hover a cell for the two songs and their distance; click to
  focus the row's song, double-click to play it, Shift+click to send both to the decks. Names show
  when the rows are tall enough (up to 120 songs); drawn for up to 1 500 songs.

## Sections as points

**Points** chooses what the points are: **Songs** (the default), or **sections**: every part of the
selection's songs (the lettered parts of the [Song panel's form](components-and-song.md#song))
with at least 8 audible beats, named "Song [B2]" (B2: part B's second time). The perspective is not
used: sections are placed by their sound in the current space, with the Map layout or a neighbour
layout (2D, 3D or the matrix; axes and arrows are the space's components; not the Axes layout). The
neighbour layouts help sections most: on the PCA map a section keeps hardly any of its nearest
sections (one in twelve), on t-SNE about half, so a song's sections and an artist's gather visibly. Two ways to place them:

- **Sections (sound)**: by how they sound, so a song's sections gather with each other and with the
  same artist's (a ballad's verses near another ballad's);
- **Sections (role)**: by how they sound **beside the rest of their song**: louder, brighter,
  busier than their song's average, or quieter, darker, sparser. The song's own sound is taken out,
  so the loud choruses of very different songs lie together, and the breakdowns elsewhere.

Groups and colours work as for songs (a section takes its song's artist, album, colour…), with two
more groupings: **Song** (a song's sections together) and **Part letter** (all A parts, all B
parts…). Hover a section for its song, part, times and length; **click** to focus it (its song
becomes the focused one); **double-click** plays it from its start; **Shift+click** puts it on the
decks at its start; **Ctrl+drag** picks sections (*Send these sections to the decks*, or show their
songs). **Nearest to** lists the focused section's nearest sections; the playing section has the
yellow triangle. The matrix is drawn for up to 1 500 sections (a selection of about 150 songs).

## Groups and colours

**Groups** gathers songs by **artist**, **album** (the default), **genre**, **decade** or
**selection** (your other selections), or **none**. A song with several genres in its tag ("Soft Rock; Pop") is in each; songs
without the tag form a grey group of their own ("No genre"). The list beside the map shows the
groups with their colours and sizes (drag the divider between the map and this column to widen it
for long names; its width is remembered):

- tick a group to **outline** it (its convex hull: the smallest region containing all its songs;
  in 3D a see-through, lit surface); **All** and **None** tick or untick every group; **Fill**
  sets how opaque the outlines are (0 %: edges only). Focusing a song ticks its groups, scrolled
  into view: untick one to hide its outline. Focusing another song unticks them again, unless you
  ticked them yourself (only your own ticks are remembered). Groups with exactly the same songs share
  one outline;
- double-click a group, or its outline in 2D, to make its songs the checked ones in the Songs list.

An outline follows its most unusual songs: one odd song stretches its group's outline.

**Colour**: by **group**, **plain** (checked songs then take their colours from the Songs list),
or by any **measure**, with a colour bar. The measures are listed in groups (type to search, as in
the song pickers): *Sound measures* by measure (median, 10th and 90th percentiles), *Harmony*,
*Song* (tempo, duration, year), *Form* and *Song statistics* by their groups. The X, Y and Z
choices list them the same way.

**Size**: the points' size. **Auto** (the default) sizes them by how crowded they look: smaller
where they crowd (on UMAP, or with thousands of sections), larger as you zoom in or turn closer in
3D, from 3 to 8 pixels (the tooltip gives the size now). A number fixes the size in pixels (1–16).
Each Map panel remembers its own.

Songs checked in the Songs list are drawn 3 pixels larger and the others dimmed; the focused song has a
white ring and its name, the playing song a yellow triangle; **Names** shows the songs' names,
as many as fit without overlapping (the checked songs' names first; zoom in or turn the view to
see more).

## Using the map

- hover a song for its name, album, year, genre and, in the Axes layout, its values;
- **click** to focus it (the one-song panels follow), click it again to un-pick it (the one-song
  panels then show the first checked song), **double-click** to play it, **Shift+click** to send it
  to the Audition decks;
- **Ctrl+drag** a rectangle to pick songs (in 3D, every song inside the rectangle, hidden ones
  too), then *Show these songs*, *Add these songs to the checked ones*, *New selection from these
  songs…*, *Uncheck these songs* (those of them checked) or *Send to the decks* (the six most
  central). *Show these songs* replaces the checked songs; **Selections → Undo checked songs**
  brings the earlier ones back;
- **Nearest to** (under the groups): the focused song's 12 nearest songs in the perspective, using
  every measure ticked, not only the axes shown. **Play** (or double-click) plays the chosen one; **Send to decks**
  puts the focused song and its five nearest on the decks.

**View → New map** opens another Map panel with its own settings, e.g. a Harmony map in 3D beside
an Everything map in 2D. Every map keeps its settings between sessions. Extra maps close for good
when closed, and come back at the next start if they were open.

---

← [Shaping a walk](shaping-walks.md) · [Contents](index.md) · [Statistics](statistics.md) →
