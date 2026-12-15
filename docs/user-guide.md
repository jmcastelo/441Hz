# User guide

441Hz listens to your whole music library and places every moment of every song in a
shared "sound space", where moments that sound alike are close together. You then look at songs
as paths through that space, play them, and find what sounds alike, within a song or anywhere in
the library.

This guide walks through the window. [How it works](how-it-works.md) explains what is computed.

- [First start](#first-start)
- [Ideas you will meet](#ideas-you-will-meet)
- [The window](#the-window)
- [The 3D view](#the-3d-view)
- [Selections](#selections)
- [Songs](#songs)
- [Components](#components)
- [Song](#song)
- [Timelines](#timelines)
- [Meters](#meters)
- [Audition](#audition)
- [Shadow](#shadow)
- [Walks](#walks)
- [Map](#map)
- [Across songs](#across-songs)
- [States](#states)
- [The player](#the-player)
- [Spaces: fitting your own](#spaces-fitting-your-own)
- [Keeping the library up to date](#keeping-the-library-up-to-date)
- [Saving images and playlists](#saving-images-and-playlists)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Things to try](#things-to-try)

## First start

1. Start the program (see [Installing](install.md)). It asks for your **music folders**: add one
   or more and press **Update library**. Sub-folders are included.
2. 441Hz then works in the background, with progress, an estimated time and a *Cancel*
   button in the status bar:
   - **Scanning**: finds the audio files and reads their tags (title, artist, album, genre,
     year, track number, duration). A tag a file lacks, or one that only stands in for it ("Track
     05", "Unknown artist"), is taken from its folders and name when they follow a common pattern,
     such as `Artist/Artist - 1979 - Album/CD 2/05 - Title.mp3`, `Artist/Album/05 Title.flac` or
     `Artist - Title.mp3`. These are kept in the library only, never written into your files, and
     the song's tooltip in **Songs** says which were guessed. Real tags always win;
   - **Extracting features**: listens to every song, using all processor cores but one (the very
     first songs one at a time, while the analysis code is compiled). Expect about 30 songs per
     second on a 20-core machine, so a 10,000-song library takes a few minutes;
   - **Fitting**: builds the standard sound spaces (seconds to a minute).
3. When it finishes, the 3D view shows a cloud of points: every point is a moment of some song.
   Tick a song in the **Songs** panel to see its path, double-click its name to play it.

Everything is kept, so later starts are immediate. Cancelling is safe: finished work is kept and
the next *Update library* continues from there.

## Ideas you will meet

**Segment.** Songs are cut into short pieces, one per beat (or every half second for music
without a clear beat). A segment is the smallest moment 441Hz knows about.

**Measures.** Each segment is described by measures of how it sounds: its spectral shape, its
harmony (which notes sound, as pitch classes), its pitch (which notes sound, octave by octave, from
C1 to B7), its bass (the pitch classes of the notes below C3), its timbre (tone colour), eight
single numbers: loudness, brightness, noisiness, rhythmic activity, and how much each of these
varies within the beat, and two more for the notes: their **register** (mean pitch, as a note
name) and **pitch spread** (how widely they spread, in semitones), and **harmonic change** (how
far the harmony moved since the previous beat). From the percussive part of the sound (drums and
other hits, separated from what is sustained): the **groove** (where in the beat the hits fall),
their timbre, loudness, share of the sound and activity. See [the measures](how-it-works.md#5-measures).

**Space.** A choice of measures, condensed into 16 *components* (principal component analysis).
The **all** space uses every measure; **harmony**, **timbre**, **spectrum**, **pitch** (pitch,
bass, register and spread), **dynamics** and **percussion** (the groove and the drums) use one
aspect each, so "sounds similar" can mean "same chords" or "same instruments". You choose the
space in the toolbar; every panel works in it. You can fit your own spaces.

**Selection.** A named set of your songs: a few music folders, songs matching rules (artist,
year, genre…), or songs picked by hand. *All music* is always there. Each selection has its own
spaces and states, fitted on its songs only, so "the main contrast" or "a typical sound" means
typical *of that selection*. You choose the selection in the toolbar, next to the space.

**Component (PC1, PC2, …).** A direction in the space along which the library varies most, in
order: PC1 is the main contrast in your music, PC2 the next one independent of it, and so on.
What each one means depends on your music; the [Components](#components) panel tells you.

**Trajectory.** A song drawn as a path, segment after segment, through the space. Choruses that
repeat come back to the same region; a song that changes character moves elsewhere.

**Sound state.** The library's sounds grouped into a vocabulary of typical sounds (64 by
default). Every non-silent segment belongs to one state, so a song becomes a sequence of states,
and songs can be compared by the states they use.

**Context space.** A space built from another space's states: each moment described by which
states sound around it (8 beats either side by default), so its place says what *passage* it is
in. Paths become smooth, and choruses of different songs meet. See
[Context spaces](#context-spaces).

**Silence.** Segments quieter than −50 dB (adjustable per space). They are left out of fitting,
states and similarity searches, and drawn in grey.

## The window

The window is made of panels: one or more **3D views**, Songs, Components, Song, Across songs,
Timelines, Meters, Audition, Shadow, Walks, Map, States and 3D surface. All of them can be arranged freely:

- drag a panel by its tab to another side of the window or onto another panel; drop targets
  appear while you drag;
- panels dropped on each other become tabs;
- the pin button ("auto-hide") moves a panel to a window edge, where it shows as a tab and slides
  out over the other panels when you click it (drag its inner border to resize it; it slides back
  when you click elsewhere). To give it a place of its own, pushing the others aside, click the
  pin button again in its title bar; the float button gives it its own window; the cross closes it;
- **View → Panels** shows or hides each panel.

**View → Layouts** arranges the panels for one task at a time:

Layouts put the 3D views in the middle, side by side; panels a layout does not mention are closed.
The 3D surface is in none of them (it opens from Timelines), and extra maps stay where they are.

| Layout | Shortcut | Shows | On the edges |
|---|---|---|---|
| Explore (default) | Ctrl+1 | 3D view, Songs | everything else |
| 3D only | Ctrl+2 | 3D view | all panels |
| Inside a song | Ctrl+3 | 3D view, Songs, Timelines and Song (tabs), Meters | the rest |
| Across songs | Ctrl+4 | 3D view, Songs, Across songs | the rest |
| Sound states | Ctrl+5 | 3D view, Songs, States | the rest |
| Everything | Ctrl+6 | all panels but the 3D surface | none |
| Listen | Ctrl+7 | 3D view, Songs, Audition, Shadow and Walks (tabs), Across songs and Meters (tabs) | the rest |
| Songs map | Ctrl+8 | 3D view, Songs, Map, Audition | the rest |

*Save current layout as…* keeps your own arrangements by name; they appear in the same menu, and
*Delete saved layout* removes them. The arrangement in use when you quit is restored next time, and
so is every panel's controls (each 3D view its own), the splitters' sizes and the volume. Not
kept: the songs on the Audition decks, the Songs search and whether the shadow voice is on.
**View → Panels** lists the first 3D view and the fixed panels; extra 3D views and maps are closed
with their tab's cross (or a middle-click on the tab).

The **toolbar** chooses the selection and the space, and summarises the space (songs, segments,
silent segments, states and the state model).
Every colour scale has a **colour bar** saying which value each colour stands for, in the measure's
units: beside each image (Timelines, Song, Compare two songs, States), under a 3D view coloured by a
value, under the 3D surface, in Components and in the Map. Values beyond either end take that end's colour.
Zoomable plots (Timelines, Song, Compare two songs, Map) stay within their data: zooming out stops
when all of it shows.
**Long lists** (the songs of *Compare two songs*, the *Songs* of Shadow and Walks, the 3D view's
**Cloud** and **X/Y/Z** axes, the Walks' sound states) open as a **search field over a tree**: type
any words, in any order ("who baba"), to keep the entries holding them all, including in their groups'
names ("doolittle" finds the album's songs); ↑/↓ move, Enter picks, Esc closes; click a group to open
or close it. Songs are grouped by artist and album, with the playing, focused and checked ones
first; artists and albums under *Artists* and *Albums*; axes by measures, time and space. The
group of the current entry opens with it.
The **status bar** shows the library summary (with "Ctrl+U to update" when something is due),
running jobs, and an orange **N failed…** button when files could not be analysed: it lists them
with their errors. Quitting while a job runs asks first. **Help → About** shows where the data is
kept. The **player** is the fixed bar at the bottom.

## The 3D view

### Several 3D views

**View → New 3D view** (Ctrl+N) opens another one beside the others. Each view has its own
**Space** (the first control), axes, colours, cloud, state map and camera; all views share the
checked songs, the playhead and the marked passages. So you can watch a song in the harmony space
and in the timbre space at once, or the same space as components and as a 3D layout.

A view's **Space** is *Toolbar* by default: it follows the space chosen in the toolbar. Choosing a
space there pins the view to it. Only spaces fitted on the same songs as the toolbar's are offered.

Closing an extra view removes it; the first view is only hidden (bring it back with **View →
Panels**). Menu commands such as *Reset camera* and *Save 3D view as image*, and "show on an axis"
from the Components panel, apply to the 3D view you used last. Open views, with their space and
axes, are restored on the next start; colour, cloud and the other display settings start from
their defaults.

### Moving around

- **Left-drag**: orbit. **Right-drag**: pan. **Scroll**: zoom. **Middle button** (hold): quick
  zoom towards the pointer. **Alt+scroll**: field of view. The same works in the Map's 3D layout
  and the 3D surface.
- **View → Reset camera** returns to the starting view.
- **Hover** a point or a path: song, time, state, colour value, and its X, Y and Z values in their
  units (e.g. `X −14 dB · Y 1.8 kHz · Z E3`; components as plain numbers). **Click** it (without dragging):
  play from there. **Shift+click**: send that moment to the [Audition](#audition) decks.

### Axes

X, Y and Z can each show anything that describes every segment:

- a **component** of any space (`all · PC1 · noisiness (17%)`: space, component, what it mostly
  follows, share of the variation it explains);
- an axis of a space's **3D layout**: UMAP, densMAP, PaCMAP or t-SNE (`all · densMAP 1`; see
  [Layouts](#layouts));
- a single **measure**: loudness, brightness, noisiness, rhythmic activity, their variations,
  register, pitch spread, harmonic change, and percussive loudness, share and activity;
- an axis of the **Tonnetz**: where the moment's pitch classes lie on the circle of fifths
  (*Fifths 1* and *2*), of minor thirds and of major thirds. A single note lies on the circle's rim,
  a chord inside, towards what its notes share; the ticks name the pitch classes (C, G F, D B♭…);
- **time**: seconds, or the fraction of the song (0 at its start, 1 at its end, so songs of
  different lengths line up).

Axes with units have **ticks** in them: dB, Hz, note names (C2, C3, …), semitones, minutes or %.
Ticks that would overlap another label are left out, so turning the view can show others.
Components and layout axes have no unit and no ticks; Tonnetz axes all share one scale, so the
circles stay round. Each axis is centred and scaled on the
selection's values, so the same tick sits elsewhere in another selection; its value is still right.

So you can look at the harmony space's first component against loudness and brightness, for
example. With time on one axis a song becomes a ribbon running along it: *Time · PC1 · PC2* shows
how a song moves through the space from start to end, *Time · loudness · brightness* its dynamics.
**Presets** offers these and other common choices: PC1–3 of the view's space, each of its layouts
(*densMAP of 'all'*), *Time · PC1 · PC2* and *Time · loudness · brightness* (time as the fraction of the song),
*Loudness · brightness · rhythmic activity*, *Harmony · timbre · loudness*, *Harmony PC1–3*,
*Timbre PC1–3*, **Circle of fifths** (the library arranged by key around the circle) and **Circle of
fifths over time** (time · fifths 1 · fifths 2: a song that modulates turns as it goes). When all three axes are components of one space they
share one scale, so the picture keeps their true proportions; otherwise each axis is scaled on its
own. When all three axes are components of the view's space and you choose another space, they
move to the same components of the new one. Spaces fitted on other songs than the selection's
current ones, and standard spaces whose definition has changed since (a new version of 441Hz),
are listed as out of date and cannot be chosen until the next update, which fits them as they are
defined now (a space you fitted under a standard name with measures of your own keeps them).

### Colour

- **Track**: one colour per song (the same in every panel).
- **Time in song**: dark at the start, bright at the end (paths only; the cloud stays plain).
- **Sound state**: the state of each segment (same colours as in the Song and States panels).
- **State confidence (GMM)**: how clearly a segment belongs to its state (Gaussian mixture and hidden
  Markov states only).
- **Speed (section changes)**: how fast the song moves through the space; peaks are changes of section.
- **Loudness (dB), Brightness (Hz), …**: the value of one measure.

In every mode but *Track* and *Time in song*, silent segments are grey. The line under the view
explains the colours: a colour bar for values (measures, speed, confidence), the number of states
for *Sound state*; it also shows how long the view takes to draw.

### Paths, cloud and highlights

- Paths go through every segment as analysed, not averaged: each point is a real moment of the
  song. To read a busy path, use **Lines: around playhead** (below) rather than smoothing.
- **Cloud** draws a sample of the selection's non-silent segments (default 30,000 points, set
  beside it) as a faint background. **Cloud: all songs / checked songs / Artist: … / Album: …** restricts it.
- **Hide silence** breaks paths where the song is silent.
- **Similar sounds** (with the cloud on): while a song plays, the 150 cloud points that sound most
  like the current moment light up. They are the nearest in the whole space, so they may appear anywhere in the
  three axes you chose. With a cloud restricted to one artist, this shows "which moments of this
  artist sound like this".
- **Similar passages**: the passage searched for in *Across songs → Similar passages* is a white
  diamond, its matches diamonds in their songs' colours. The switch hides them (each view keeps its
  own choice).
- **Follow playhead** keeps the camera centred on the playing moment.
- **Lines** sets how paths are drawn, so they do not hide the cloud and the marks or tangle together:
  - **Around playhead** (default): only a stretch of the playing song, ± the seconds set beside it
    (default 5), fading towards both ends. **Others** says how the other shown songs are drawn: their **whole** path,
    faint; a stretch at the **same time** in seconds; or at the **same point** of each song (half
    way through the playing song = half way through each other song), to compare where several
    songs are at the same moment. With no song playing, whole paths are drawn faint;
  - **Faint**: whole paths, thin and see-through, the playing song's path a little stronger;
  - **Full**: solid, the other songs' paths lighter than the playing one's;
  - **Off**: no paths; with **Path ends** on, their start and end dots (hover or click them as a path).

  Hover a path to bring it forward. Each view keeps its own choice.
- The playing song's path is drawn even when the song is not checked.
- **Path ends** marks where each path starts (a dot in its song colour) and ends (a white dot); off
  by default.
- The playing moment is a white dot.
- Diamonds mark the passages found by [Similar passages](#similar-passages): white for the
  source, song colours for the matches.
- Squares mark the [Audition](#audition) decks; a triangle in its song's colour, tied to the playing
  moment by a faint line, marks where the [shadow voice](#shadow) is.
- A [walk](#walks) is drawn as it plays: its pieces in their songs' colours, a dot where each
  starts, thin white links for the jumps; yellow diamonds are its waypoints. The **Walk** switch
  hides them. **Ctrl+click** starts a walk at the moment clicked (or the nearest one drawn);
  **Ctrl+Shift+click** adds a waypoint.

### State map

**State map** draws the sound states as circles: each sits at the average position of its
segments, and its size shows how much of the selection's time it covers. **Links** (default 2)
connects each state to the states it most often moves on to (bright end = destination). A ring marks the state
playing now. Hover a state for a description (for example "loud, bright, percussive", how common it
is, how often it stays itself, which songs use it most, where it goes next); click it to hear it,
in the playing song if the song has it; Shift+click sends long stretches of it in several songs to
the decks.

### Layouts

A space can have up to four **3D layouts** (fitted with the space, see
[fitting](#spaces-fitting-your-own), or given later with **Spaces → Compute layouts of current
space…**), each with three axes. A layout rearranges the space so that similar moments lie close;
its axes have no meaning. Use components to read directions ("louder", "brighter"), layouts to see
groups. Each shows the library differently:

- **UMAP**: the clearest clumps, evenly sized and spaced. Good for seeing which groups there are.
- **densMAP**: UMAP keeping density: a tight clump stays small and a diffuse one spread out, and
  distances between clumps hold far better, nearly as well as in the PCA view.
- **PaCMAP**: a rounder body with arms; something between the two.
- **t-SNE**: the finest local structure: the most neighbours kept, the large-scale arrangement the
  least. Its **exaggeration** (1–30, default 1) packs clusters tighter and further apart (about 4
  looks like UMAP); its **dof** (0.1–10, default 1) below 1 splits clusters into many sharp islands,
  above 1 merges them towards one ball. Any dof but 1 takes about twice as long.

**How far a layout can be trusted.** When the axes are PC1–3 of one space, or the three axes of one of
its layouts (in any order), the status line under the view gives the layout's measures, e.g. *layout: neighbours kept
10 % · distances ρ 0.74, far 0.54*; the Presets menu shows them beside those presets too:

- **neighbours kept**: of each moment's 10 nearest moments in the space (all its components), the
  share that are also among its 10 nearest in the view. High: the clumps you see are real.
- **distances ρ**: how well distances in the view follow distances in the space (1 = in the same
  order); **far**: the same for far pairs only, i.e. whether the large-scale arrangement is right.

On a library of 2 000 songs the PCA view kept 4 % of neighbours (distances ρ 0.77, far 0.67),
UMAP 10 % (0.59, far 0.39), densMAP 9 % (0.74, far 0.54), PaCMAP 10 % (0.59, far 0.34) and t-SNE 16 %
(0.52, far 0.28). The PCA view shows three of the space's components, often under half of
its variance, so moments that look close may be far apart in the others; the searches (similar
sounds, passages, the shadow, walks) always use all of them. Spaces fitted before the measures
existed show none until they are refitted or given a layout.

## Selections

The **Selection** chooser in the toolbar switches between sets of songs. Everything follows: the
song list, the 3D views, states, similar passages and similar songs all work within the current
selection. *All music* holds every analysed song and cannot be deleted.

**Selections → New selection…** makes one:

- **Music folders**: tick some of your music folders;
- **Rules on the tags** (artist, album, title, genre, year, file path): e.g. *artist contains
  pixies*, *year is between 1985 and 1995*, *genre is jazz*; songs must match all rules or any of
  them. Text comparisons ignore case;
- **By hand**: starts with the songs checked in the Songs panel. **Selections → New selection from
  checked songs…** does the same in one step.

A live count shows how many songs match and how many of them are analysed. Names must be unique;
the kind (folders, rules, by hand) is fixed once the selection exists. Folder and rule selections follow your music: songs
added to a folder, or newly matching a rule, join at the next update.

When a selection is created, its **all** space is fitted first and the window switches to it as
soon as it is ready (usually seconds); the other six standard spaces follow in the background.
For very large selections, *Fit automatically: only the 'all' space* saves time; you can fit more
later with **Spaces → Fit a space…**. Small selections get fewer sound states (about one per 50
non-silent beats, at least 8), so a handful of songs is not split into 64 states.

- **Edit current selection…** changes the name, folders, rules or automatic spaces; spaces that
  no longer match the songs are refitted.
- **Add checked songs to** adds the songs checked in the Songs panel to a hand-made selection (or
  a new one); **Remove checked songs from the current selection** takes them out (when the current
  selection is hand-made). The selection's spaces are refitted.
- **Delete current selection** removes the selection and its spaces; songs and their analysis are
  kept.

Choosing a selection that has no spaces yet (e.g. after deleting them) fits them in the same way. A selection with no
analysed songs at all (say, its folder was deleted from the disk) cannot be chosen; choosing it
offers to **edit** or **delete** it instead.

## Songs

The songs of the current selection (those its space was fitted on), searchable by artist, title,
album, year or file path. Hover a song to see them.

**Group** arranges them in a tree, to browse without knowing what to search for: by **Artist**
(the default), **Artist › Album** (albums by year, songs by track number), **Album**, **Genre** (a
song with several genres is in each), **Decade**, or **Sound state** (each song under the state it
spends most time in, in the current space, named as in [States](#states)), or **Nothing** for a
plain list. Songs without the tag are in a last group ("Unknown artist", "No year"…). Artists sort
without a leading "The". Searching opens every group with a match (a group whose name matches shows
all its songs) and closes them again as they were when the search is cleared. The group holding the
focused song opens when the focus moves; the playing song's group is in bold.

Two different things are chosen here:

- **Checked** songs (the checkboxes) are drawn and compared: their paths in the 3D views, the rows
  of *several songs* timelines, the States usage rows. A checked song shows its colour.
- The **focused** song (click its name; it is highlighted) is the one you are looking at: the Song
  panel, one-song Timelines, the 3D surface and Similar songs show it, and **Play** (or Space)
  plays it from its start. Clicking another song does not interrupt playback: Play pauses the
  playing song, and pressed again plays the focused one. Playing a song from anywhere (a passage,
  a similar song…) focuses it.

| Action | Effect |
|---|---|
| click a checkbox | check or uncheck that song; a group's: check all its songs (the search leaves visible), or uncheck them if all were checked |
| double-click a checkbox | only that song (or group) checked; if nothing else was checked: all songs the search leaves visible (type "pixies" first to check every Pixies song) |
| click a name | focus that song |
| double-click a name | play it |
| double-click a group | open or close it |
| ↑ / ↓, ← / → | move the focus; close or open a group |
| Enter | check or uncheck the focused song or group |
| right-click a group | check only its songs, add them to the checked ones, or send them to the decks; open or close all groups |
| **All** | check every song the search leaves visible (asks first above 300) |
| **None** | uncheck every song |

The song loaded in the player is in bold. Checking more than 300 songs at once asks first, since
drawing that many paths slows the 3D view down.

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
seen from inside.

- **Self-similarity matrix** (left): both axes are time; a bright point at (x, y) means the
  moments x and y sound alike. Repeated sections show as bright squares and diagonal stripes
  parallel to the main diagonal.
- **State strip**: the sound state of every moment, in the state colours.
- **Novelty**: how much the sound changes around each moment. Its peaks, marked by dashed orange
  lines across all strips, are the boundaries between sections. **Section scale** (default 10 s)
  sets how long a passage must be to count as a section (2 to 60 s): smaller finds more, shorter
  sections.
- Every view follows the playhead; **click** anywhere to play from that moment. Scroll and drag
  zoom and move in time, in the matrix and the strips.

The spectrogram and every other measure over time are in [Timelines](#timelines).

## Timelines

Measures, components and states against time, on one time axis with the playhead (white line,
shown when the song is the one loaded in the player, playing or paused). A dashed orange **cursor**
follows the mouse across all tracks, and the time under it is shown next to the title (with
several songs shown as rows: also which song, and, in % or aligned time, its own time there). **Click** anywhere to play from that moment; scroll over a track to zoom in time,
drag to move (within the song: zooming out stops when all of it shows).

**One song, several tracks** (the focused song, or the first checked one).
Tracks are stacked under each other:

- curves: the eleven single measures (register with its axis in note names), the first four
  components of any space, **novelty** (as in
  the Song panel, with a fixed 10 s scale) and **speed** (how fast the song moves through the
  current space);
- images: the **spectrogram** (level per frequency band), **harmony** (one row per pitch class,
  C to B), **timbre** and **spectral shape**; and pitch over octaves, one row per semitone from C1
  to B7 (like a piano roll): **pitch energy** (the level of each semitone, overtones included) and
  **notes** (the notes estimated from it; see [How it works](how-it-works.md#2-frames)), plus the
  **pitch** measure (each note's share of the beat's notes) and **bass** (one row per pitch class);
- the **sound states** strip.

**Add track** adds one, from the groups *Sound*, *Pitch*, *Dynamics and texture*, *Percussion* (the
groove as an image, a row per eighth of the beat; the percussive timbre; loudness, share and
activity), *Current space*
and one per space; drag tracks in the list to reorder them; **Remove** or Delete takes one
away. **Preset** puts in a ready arrangement (*Song*: spectrogram, states, novelty; *Dynamics*;
*Variation*; *Pitch*: pitch energy, notes, bass, register; *Harmony*; *Timbre*; *Components*); **Save…** keeps the current one under a name.
Tracks added from *Current space* follow the toolbar's space (the list names the space in use).
The tracks and every setting of the panel are kept between sessions.

**One track, several songs** compares the songs checked in the Songs panel (up to 12; the focused
one, if checked, comes first and is the *reference*). The track is one of the eleven single measures,
PC1–4 of the current space, the sound states or speed:

- **Display**: *Overlay* draws one curve per song, in the song colours (the reference thicker, with
  a legend); *Rows* stacks the songs as rows of an image (states are always shown as rows).
- **Time**: *Seconds*; *% of each song*, so beginnings and endings line up; or *Aligned to the
  reference*: every song's time is mapped onto the reference song's by the same alignment as
  [Compare two songs](#compare-two-songs), so matching moments line up, e.g. the choruses of two
  versions of a song. Where a song has no counterpart, its row is left empty.
- Clicking a row plays that song at the matching moment; in *Overlay*, a click plays the playing
  song if it is among them, else the reference.

**The walk** shows the walk (or song walk) of the [Walks](#walks) panel on its own clock, as it is
planned (an endless walk's timeline grows as it plays). It has its own track list, kept apart from
*One song*'s:

- every song track: each piece's stretch of its song, laid end to end (a stretched piece squeezed
  to the time it plays); **novelty** and **speed** are computed on the walk itself, so they show
  how much the sound moves at each jump;
- tracks only a walk has (the *Walk* group of **Add track**): **Songs** (a band per piece in its
  song's colour), **Parts** (a song walk's parts: *B2* is part B's second time), **Junctions** (a
  stem at each jump, as tall as its junction: lower joins better; a song walk's returns in orange),
  **Groove change** (how much the rhythm inside the beat changes across each jump), **Palette**
  (how many sound states the walk has played so far: it flattens when the palette holds), **Tempo**
  (the beats per minute each piece plays at) and **Gain** (each piece's loudness correction).

The *Walk* preset puts in Songs, Parts, Junctions, the spectrogram, states and novelty. The playhead
follows the walk; the cursor names the piece's song, the time in it and its part; a click plays the
walk from there. The walk must be in the toolbar's space. **Per frame**, each piece is analysed on
its own, in the background (a few seconds for a song walk; "analysing the pieces (n of m ready)…"
shows meanwhile): until then a piece shows its per-beat values, and is blank in images.

**Resolution**: *Per beat* uses the stored values (one per beat, instant). *Per frame* gives about
43 values a second: the song's audio is analysed again in the background (about a second per
song; "analysing the audio for per-frame values…" shows meanwhile). Spectrograms then show 128 bands instead of 64,
and pitch energy and notes show every note, however short.
States and novelty stay per beat.

**Smoothing** averages over the given number of seconds (not the states). **Follow playhead** keeps
a window of the chosen width (default 30 s) centred on the playhead.

**3D surface** opens the *3D surface* panel: the song as a landscape you can orbit, with the
playhead running across it. **Show** at the top of that panel picks what it is: *Spectrogram*,
*Harmony*, *Timbre*, *Spectral shape*, *Pitch energy* or *Notes* (these two with the octaves'
Cs named along their edge). It follows the song and the resolution of the timelines;
in *several songs* mode it shows the reference song.

## Meters

The measures of the playing song at the playing instant, in the spirit of an amplifier's VU
meters. They read the same per-frame analysis as Timelines, so they appear about a second after a
song starts ("Analysing … frame by frame" meanwhile; a long song takes a few seconds). During a
walk only the pieces are analysed (a fraction of a second each), the next ones while the current one
plays, so the meters follow the walk without a pause. When paused they hold the values at the
playhead, so clicking around in a paused song shows each moment.

- **Levels**: the fourteen single measures (loudness, brightness, noisiness, rhythmic activity and
  their variations, register as a note name, pitch spread in semitones, harmonic change, from the
  last beat to the one before, and percussive loudness, share and activity). Each bar shows a **percentile of the selection**: half-way means a typical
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
  along that component. The value on the right is in those units.

The meters are laid out in one column (scroll if the panel is short), or in two when the panel is
wide.

## Audition

Comparing songs by ear at chosen moments. Up to six **decks**, each holding a song, a **cue**
(where it starts) and optionally a **loop**.

**Filling the decks**:

| From | How | What goes on the decks |
|---|---|---|
| Songs | right-click a song: *Send to a deck* | that song, where the player is if it is the player's song, else at its most typical moment |
| Songs | right-click: *Send the checked songs to the decks* | the first six checked songs |
| 3D view | **Shift+click** a trajectory or the cloud | that moment |
| 3D view, State map | **Shift+click** a state | long stretches of that state in up to six songs (the playing song first) |
| Similar passages | *Send to decks* | the source and its first five matches |
| Compare two songs | *Send to decks* | A and B, **aligned** (see Switch) |
| Similar songs | *Send to decks* | the song and the first five similar ones, each at its most typical moment |
| States | **Shift+click** a cell | usage: that state in several songs; transitions: that change in several songs |
| Map | **Shift+click** a song | that song, at its most typical moment |
| Map | Ctrl+drag, *Send to the decks*; matrix Shift+click; Nearest, *Send to decks* | the six most central picked songs; the two songs of the cell; the focused song and its five nearest |
| Audition | *Add playing moment* | the player's song, where it is |
| Walks | select pieces, right-click: *Send to the decks* | the pieces, cued at their starts |

Sending one song (Shift+click, *Send to a deck*, *Add playing moment*) adds a deck (the oldest
makes room when all six are taken); the other ways replace the decks. Sending anything brings the
Audition panel into view. The *most typical moment* of a song is the one whose sound is closest to the
song's average in the current space (leaving out its first and last tenth).

**Modes**:

- **Switch** (default): one deck sounds at a time. Press **1–6** (while the board plays) or click
  a deck's number to switch instantly. The new deck continues at the same distance from its cue,
  so the same moment of two versions cued at the same beat stays lined up. Decks sent from
  *Compare two songs* are aligned: switching jumps to the moment the alignment matches, however
  the tempo or the structure differ.
- **Sequence**: each deck in turn for the given number of seconds (default 8), from its cue, round
  and round.
- **Mix**: all decks together, each with its own **Vol**ume, **Pan** (double-click to centre),
  **M**ute and **S**olo. For example, two versions of a song, one per ear. A deck panned fully to
  one side is folded to mono, so none of it is lost.

**Per deck**: **Cue** in seconds; **Cue here** moves the cue to where the deck is now and sends every
deck back to its cue, so the board restarts from that moment. **Loop**: a number of **beats** (the
cue then snaps to the beat it falls in) or **seconds**; *no loop* plays on (two minutes past
the cue are loaded). The row also shows where the deck is, a small level meter, and the
loudness-matching gain; **×** removes the deck. Clicking a row makes that deck the sounding one
(the selected one in Mix) without starting the board.

**Match loudness** (on by default) plays every excerpt at the same loudness, measured over the loop
or the first 30 s from the cue. The louder of two sounds otherwise tends to seem "better". The gain
each deck gets is shown on its row; with matching off, the row shows its loudness instead.

**Restart** sends every deck back to its cue; **Clear** empties the board. While the board plays,
the sounding deck (in Mix, the selected one) is the program's current song: the 3D view's
playhead, Timelines and Meters follow it. Every deck is marked in the 3D views with a square in
its song colour, larger for the one sounding (in Mix, for every deck that is heard). The board and the player never play together:
starting one pauses the other. **Space** pauses whichever is playing.

## Shadow

While a song plays, a second voice plays stretches of **other** songs that sound like it at that
moment, in a space you choose, switching to new matches as the song goes on. You hear what
"similar" means in each space; with short blocks it becomes a collage, a sound of its own; with
long ones, something like a DJ moving between records.

Turn it on with the **Shadow** button, here or in the player bar, and play a song. The whole song's
shadow is planned in the background (about a second); then the voice plays along, pausing, seeking
and stopping with the player. Any change of song, space, songs or option plans it again; the old
shadow plays until the new one is ready. The status line says how many pieces from how many songs
were found.

**Preset** sets every option at once (changing one makes it *Custom*):

| Preset | Sounds like |
|---|---|
| Collage | a new song every beat, among the three best matches: choppy, a collage |
| Patchwork (default) | a new song every 4 beats, slightly smoothed |
| Drift | blocks of 4–16 beats cut where the matches are best, joined smoothly |
| Sections | blocks follow the song's sound states (4–32 beats) |
| DJ | long passages (16–64 beats) running free, joined smoothly, crossfaded over a beat |

**Where the matches come from**:

- **Space**: the toolbar's (default) or another one: timbre finds the same instruments, harmony the
  same chords, and so on.
- **Songs**: all songs of the space, the checked ones, one artist or one album. The playing song
  and other versions of it (same title once "(Live)", "- Remastered" and the like are cut off)
  are always left out; **Not its artist** leaves out its artist too.

**Blocks**: where the shadow may switch to another passage. **Every N beats**; **at state changes**
(a change starts a block once the current one has lasted *Min* beats; blocks longer than *Max* are
split); or **adaptive**, between *Min* and *Max* beats, cut where the next block's match is best.
Silence in the song is never shadowed.

**Choosing each passage**: a passage of another song is compared beat by beat with the block, and
scored on how close it is and how well it **joins** what the shadow has just played:

- **Look back**: how many beats just played are compared with what precedes each candidate in
  its own song (0: closeness alone). **Join** weighs the join against closeness (0–1). The natural
  continuation of the passage playing joins perfectly, so a high join keeps passages going: the
  smoothness knob.
- **Variety**: picks among the best N matches, weighted towards the best (1: always the best).
  **Seed** (with **New**): another seed, another shadow; the same seed gives the same shadow again.
- **No repeats**: a song is not picked again within this many blocks.
- **Longest run**: beats a passage may be continued before the shadow must move on (otherwise a
  high join can stay on one song for good).

**Fit**: songs have different tempos, so a matched passage rarely lasts exactly as long as its
block. **Cut and fill** (default) plays only the matched beats, cut at the block's end if longer;
if shorter, the rest of the block is filled by the best match for those beats. **Free** plays the
block's length from the matched moment, running over the passage's own beats. **Stretch** plays
the matched beats stretched or squeezed to the block's length, pitch kept, so the shadow keeps the
song's beat (a passage needing more than twice or half its length plays free). Stretching blurs
drum hits a little. **Crossfade**
between pieces, in milliseconds (a few against clicks) or in beats of the playing song. **Groove**
(25 % by default): how much passages must also match the playing song's groove (the rhythm inside
the beat and the percussion), as a share of the sound; *off* matches the sound alone.

**Sound**: each piece is brought to the loudness of the moment it shadows. **Balance**: in the
middle (default) both voices at full level, the shadow as loud as the song; towards *song* the
shadow goes down (off at the end), towards *shadow* the song does. **Pan**: where the shadow sounds
(default fully right; the song stays in the middle). The two voices play through separate outputs
and may drift apart by a few hundredths of a second; the shadow is put back in place when they
drift further.

**Now** names the song the shadow plays, where its passage starts, how far it is from the playing
moment (in the space), and whether it continues the previous passage or fills the rest of a block.
Click the song to play it in the player from there (it then gets a shadow of its own). The 3D views
mark the shadow's moment with a triangle in its song's colour.

**Export** writes a WAV file, in the background: *the song with its shadow* or *the shadow alone*,
as heard (the same plan, balance and pan).

## Walks

A walk is new music stitched from the library: it plays on from a moment of one song, then
**jumps** to a moment of another song that carries on what was playing, plays on there, jumps
again, and so on, for as long as you like. With short pieces it is a collage; with long ones,
something like a DJ moving between records. A **journey** walks to a chosen song, or through
points you click in the 3D view. A **song walk** has a form, as songs do: parts that come back.

Press **Play** for a walk from the chosen start (or **New walk** for another one). It is planned in
the background, half a minute ahead of where it plays; pausing, playing on and Space work as in the
player. The walk, the player and the Audition board never play together: starting one pauses the
others. While a walk plays, its piece is the program's playing song, so the 3D views, Timelines and
Meters follow it.

The walk's pieces are listed on the left and the controls are on the right; drag the divider
between them to share the width (the panel remembers it). Above the controls are **Play**, **New
walk** and **Keep**; the options are in groups: **Songs**, **Walk** (start, length, journey and
waypoints, end), **Form** (song walks), **Pieces** (the preset, with *Cuts* and *Jumps*), **Sound** and **Steering** (momentum,
with *Palette* and *Anchor*). The groups fill a column from top to bottom, then the next one, as in
a newspaper, so a wide, short panel shows them side by side; they scroll when they do not fit.

**Start**: *the playing moment* (in the player, on the decks or in a walk), *the focused song* (its
most typical moment), *the focused song's beginning* (from its very start, so the walk opens as a
song does), or *a sound state* (a long stretch of it). **Ctrl+click** in a 3D view starts a walk at
the moment clicked, or at the moment drawn nearest to the click. **Length**: endless (it goes on
while it plays) or 1 to 30 minutes.

**End**: *Anywhere* (where the length runs out), *At the focused song* (the walk is routed there
and ends a little after it arrives, whatever the length), or *End of a song* (chosen beside it; the
focused song by default): the walk goes on freely until about half a minute before its length (at
once if endless), is then routed to the song's last 32 beats and plays on to the song's real end,
its fade included, as a song ends. The walk may last up to a minute longer than its length.

**Preset** sets the piece options at once (changing one makes it *Custom*):

| Preset | Sounds like |
|---|---|
| Collage | a jump every beat: a collage of many songs |
| Patchwork | a jump every 4 beats, each a continuation of what would have come next |
| Drift (default) | pieces of 4–16 beats, cut where the jump joins best |
| Wander | shorter pieces (2–8 beats), lightly smoothed: it moves around more |
| DJ | long pieces (16–64 beats) joined at the best place, crossfaded over a beat |

**Where it goes**: **Space** (the toolbar's or another: in *timbre* a walk stays with the
instruments, in *harmony* with the chords) and **Songs** (all songs, the checked ones, an artist or
an album).

**Pieces** (group; *Space*, *Songs* and *Other songs only* are in **Songs**):

- **Pieces**: *Fixed*, a jump every N beats; or *Adaptive*, pieces between *Min* and *Max* beats,
  cut where the jump joins best. **Threshold** (adaptive): jump only where the join is among the
  best share of this walk's own jumps so far; otherwise the piece carries on (as long as its song
  lasts).
- A jump is judged on both sides of the cut: **Look ahead**, what would have come next in the song
  being left against the candidate and its next beats; **Look back**, the beats just played
  against what precedes the candidate in its own song. More beats, smoother jumps.
- **Variety** picks among the best N jumps, weighted towards the best; **Seed** (with **New**)
  gives another walk, the same seed the same walk. **No repeats**: a song is not jumped to again
  within this many pieces (the song playing counts). A beat is never played twice, and a piece ends
  at its song's end or before silence. **Other songs only** never jumps within the song playing nor
  to another version of it.

**Sound** (group):

- **Tempo**: *Free*, every beat at its own length; or *Stretch*, every piece stretched (pitch kept)
  so its beats last the walk's **Beat** (by default the starting song's), folded by factors of two
  so a song felt at double tempo is not stretched twice as much. **Crossfade** at each jump, in
  milliseconds or in beats.
- **Groove** (25 % by default): how much jumps also keep the groove, the rhythm inside the beat and
  the percussion, as a share of the sound. *off* judges jumps on the sound alone; higher keeps the
  beat's feel across jumps at some cost in how close the sound is. Presets leave it as it is.

**Steering** (group; **Journey** and **Waypoints** are in **Walk**):

- **Momentum** prefers jumps that carry on in the direction the walk has been heading in the
  space, so it travels rather than circles.
- **Palette** keeps the walk to a few sounds, as a song does: once it has played its **Size** in
  sound states, jumps into beats whose sounds it has not played yet cost more. *off* by default; at
  100 % a walk comes back to its sounds rather than collecting new ones. Size *auto* (the default)
  is as many states as the space's songs play (their median, shown beside it): about half of a
  space's states in most spaces, a quarter in a context space. Presets leave both as they are.
- **Anchor** prefers jumps near *the starting song*, *the focused song*, *a sound state* or *the
  waypoints*, so the walk does not drift away for good; it also keeps away from places it could not
  come back from smoothly.
- **Journey**: *None* or *Through the waypoints* (in order), then to the End's song if there is
  one. The walk is routed there with its own pieces (a Collage journey jumps every beat,
  a DJ one every 16–64 beats), through other songs where that joins better than going straight
  there, and ends a little after it arrives (unless an End comes after), whatever the length. It is
  planned whole, so the strip
  shows the route at once; the status line counts the goals reached (and any given up: no way
  there).
- **Waypoints**: **Ctrl+Shift+click** in a 3D view adds one (the moment clicked, or the one drawn
  nearest); the views mark them with yellow diamonds joined in order. **Clear** forgets them. A
  journey passes within a few beats of each.

### Song walks

A free walk joins its pieces well, but nothing in it comes back, so after a minute or two it sounds
like a medley. A **song walk** has a **form**: parts that come back, as verses and choruses do.
Each part is the walk going on the first time it comes; when it comes back it replays what it
played, joined at the best place near its start. Choose the form in the **Form** group:

- **Free walk**: no form (an ordinary walk).
- **Flexible** (*A B x x C x x x*): A, then B, then twice whichever earlier part joins best, then C,
  then three more of the best. A return that would join badly brings the next new part early
  instead. This joins best.
- **Verse–chorus** (*A B A B C B*), **AABA**, **Rondo** (*A B A C A*): fixed forms. Some returns
  join less well, because the part must come when the form says.
- **From the start's song**: the form of the song the walk starts in (its sections found by the
  analysis), part lengths kept between 12 and 64 beats.
- **Custom…**: type the form in **Parts**: capital letters for parts (the same letter, the same
  part) and `x` for whichever earlier part joins best. After a letter you can give its length in
  beats (32 by default) and a tempo: `@96` (BPM), `@-10%` or `@+15%` (relative to the song's
  tempo), `@>80` (changing gradually over the part, here slowing to 80). Example:
  `A32 B24 x x C16@>90 x`. Mistakes are shown in red, and the status line says what is wrong.
  Tempos stretch the part's pieces (pitch kept), so a form with tempos makes the walk stretch.

The form sets the length (**Length** and **Journey** are off for song walks). Choosing a form turns
the **Palette** on (100 %) if it was off, since a song keeps to a few sounds; later parts are also
drawn a little to the sounds earlier parts use, so the parts share sounds as a song's do. **Start**
works as for walks: from *the focused song's beginning*, the song's opening up to its first
section is played once as an **intro**. **End**: *Anywhere* fades the last 8 beats out; *At the
focused song* and *End of a song* finish with an **outro** that goes to that song's end and plays
it to its real end.

The walk is planned whole (about a second; with an end song, the first time takes 10–20 s more
while the map of joins is prepared). The strip's **Part** column names each piece's part: *B2* is
part B's second time, in grey while the part goes on; *intro* and *outro* are not parts.
Right-click a piece and choose **Re-roll part B** to walk that part anew: everything before its
first time stays, and it changes wherever it comes back (*Re-roll from here* and *Remove* are off in
a song walk). The status line gives the form as it came out, the length, the worst return (a
junction) and the sounds each part uses, plus the share of a part's time in sounds no other part
uses (about 25 % in real songs). Recipes keep the form and the parts: a loaded song walk can still
have its parts re-rolled.

Journeys, endings and the anchor use a map of how the space's songs join. It is prepared the first time it
is needed, for each space and look back / ahead (about 10 s for 300 songs; the status line says
so), and kept until you quit.

**The strip** lists the pieces: where each starts in the walk, its song, where in the song, its
beats (↔ when stretched) and its **junction** (how well it joins the piece before; lower is
closer). The playing piece is in bold; **Now** names it. Double-click a piece to hear its song
from there in the player. Select pieces and right-click:

- **Re-roll from here**: another jump into this piece (never one tried there already), and the
  walk planned on from there; the pieces before it stay.
- **Remove**: the selected pieces go, the rest moves up (the junction after a removed piece shows
  "—", as that join was never judged).
- **Send to the decks**: the pieces on the Audition decks (up to six), cued at their starts.
- **Hear the original**: as double-click.

The sound stays on the playing piece if it is kept, else moves to what replaces it.

**Keep**:

- **Export as WAV…**: the walk as planned so far.
- **Save the recipe…** / **Load a recipe…**: a small file with the walk's pieces and options. A
  loaded walk plays exactly as it was (it is not planned on, unless you re-roll it). Songs are found
  again by their file even if the library was rebuilt; missing ones are left out and named.
- **Save a playlist of its songs…**: an M3U playlist of the songs used, in order.

The 3D views draw the walk as it plays: each piece along its song's path in that song's colour, a
dot where it starts, thin white links for its jumps (each view's **Walk** switch hides it).

## Map

Every other view follows songs beat by beat; the Map shows each song of the selection as **one
point**. Songs that sound alike lie close together. What "alike" means is the **perspective**:
the measures you tick. Open it with **Songs map** (Ctrl+8) or *View → Panels → Map*.

The first time, every song is summarised (its typical level and range of each measure, its average
spectrum, timbre and harmony, its tempo); this takes about 2 ms a song, in the background when
there are many, and is kept for later.

### Perspective

**Perspective** lists presets (*Everything*, *Dynamics*, *Pitch*, *Spectrum*, *Timbre*, *Harmony*,
*Key*, *Circle of fifths*, *Sound states*) and a tick box for every measure, plus:

- **Key (pitch classes)**: which pitch classes sound, by key, so songs in the same key gather;
- **Harmony (key-free)**: the same, shifted so that every song's strongest pitch class comes first,
  so songs with the same kind of harmony gather whatever their key; plus **tonal clarity** (how
  clearly one tonal centre stands out);
- **Circle of fifths (key)**: each song's mean place on the circle of fifths, so songs gather by
  key around a circle, related keys (a fifth apart) side by side;
- **Tempo**;
- **Sound states (current space)**: how each song shares its time among the space's sound states
  (the comparison of *Similar songs*).

Every block of measures counts equally, however many numbers describe it, as in the spaces: the
64 bands of the spectrum count as much as timbre, or as the eight single measures of dynamics and
texture and tempo together (the dynamics block); register and pitch spread form a block of their
own. For pitch, a song is summarised by the share of its notes in each octave, for bass by how much
bass it has and on which pitch classes.

### Layouts

- **Map**: the axes are the main directions in which these songs differ, for the ticked measures.
  Each axis is named after what changes most along it, e.g. *1st (44 %): uneven rhythm, changing
  noisiness ↔ even rhythm, steady noisiness*; the percentage is the share of the songs'
  differences along that axis. **Arrows** show the measures behind the map: an arrow points to
  where songs high in that measure lie, and the longer it is, the better the map shows that
  measure. The status line says how much of the songs' differences the map shows ("This map shows
  43 % of how these 109 songs differ"); when that is low, two songs close on the map can still
  differ in something not shown, so check the nearest songs (below), which use everything.
- **Axes**: X and Y (and Z in 3D) are measures you choose, in their units: the median, 10th or 90th
  percentile of any of the eleven single measures (register on a note-name axis), tonal clarity, the share of the strongest pitch
  class, tempo, duration or year. **Ranges** draw each song's 10th to 90th percentile (short: the
  song stays put; long: it travels); **Medians** draw the selection's medians. The status line
  gives the correlation of X and Y, and how many songs have no value (missing year…) and are left
  out. The perspective then decides only the nearest songs and the matrix.

The menu beside the layout chooses **2D**, **3D** or **Matrix**:

- **2D** is the default; arrows are limited to the ten longest in 2D, six in 3D.
- **3D**: the Map layout shows three main directions, the Axes layout a third measure on Z (each
  axis scaled to the box, ticks in its units). Drag to turn, scroll to zoom; **Home** and
  **↓X ↓Y ↓Z** look from the default direction or straight down an axis (↓Z is the 2D view of X
  and Y). **Drop lines** link each song to the floor, so height and place read separately.
- **Matrix**: the distance between every two songs in the perspective, ordered so that similar
  songs sit together: bright blocks are groups of songs alike. The strip on the left shows each
  song's colour (see *Colour* below); below the matrix, one colour bar for the distances and, when
  songs are coloured by a measure, another for the strip. Hover a cell for the two songs and their distance; click to
  focus the row's song, double-click to play it, Shift+click to send both to the decks. Names show
  when the rows are tall enough (up to 120 songs); drawn for up to 1 500 songs.

### Groups and colours

**Groups** gathers songs by **artist**, **album** (the default), **genre**, **decade** or
**selection** (your other selections), or **none**. A song with several genres in its tag ("Soft Rock; Pop") is in each; songs
without the tag form a grey group of their own ("No genre"). The list beside the map shows the
groups with their colours and sizes:

- tick a group to **outline** it (its convex hull: the smallest region containing all its songs;
  in 3D a see-through, lit surface); **All** and **None** tick or untick every group; **Fill**
  sets how opaque the outlines are (0 %: edges only); the focused song's groups are always
  outlined; groups with exactly the same songs share one outline;
- double-click a group, or its outline in 2D, to make its songs the checked ones in the Songs list.

An outline follows its most unusual songs: one odd song stretches its group's outline.

**Colour**: by **group**, **plain** (checked songs then take their colours from the Songs list),
or by any **measure**, with a colour bar.

Songs checked in the Songs list are drawn larger and the others dimmed; the focused song has a
white ring and its name, the playing song a yellow triangle; **Names** shows the songs' names,
as many as fit without overlapping (the checked songs' names first; zoom in or turn the view to
see more).

### Using the map

- hover a song for its name, album, year, genre and, in the Axes layout, its values;
- **click** to focus it (the one-song panels follow), **double-click** to play it,
  **Shift+click** to send it to the Audition decks;
- **Ctrl+drag** a rectangle to pick songs (in 3D, every song inside the rectangle, hidden ones
  too), then *Show these songs*, *Add these songs to the checked ones*, *New selection from these
  songs…* or *Send to the decks* (the six most central);
- **Nearest to** (under the groups): the focused song's 12 nearest songs in the perspective, using
  every measure ticked, not only the axes shown. **Play** (or double-click) plays the chosen one; **Send to decks**
  puts the focused song and its five nearest on the decks.

**View → New map** opens another Map panel with its own settings, e.g. a Harmony map in 3D beside
an Everything map in 2D. Every map keeps its settings between sessions. Extra maps close for good
when closed, and come back at the next start if they were open.

## Across songs

Three tabs, for comparing across the library.

### Similar passages

The passages (about four beats long) anywhere in the library that sound most like the moment
playing now, with their song, time and distance (smaller = closer).

- **Follow playback** searches again as the song plays (every 2 s of play). **Search here** searches
  once, for the moment playing now.
- **Show** sets how many matches (default 15), **Max per song** how many from one song (default 2), **Same song too**
  includes the source song itself (at least 8 s away from the source).
- **Click** a match to hear it. This turns *Follow playback* off, so the list stays (A/B and *Send
  to decks* do too).
- **A/B** (key **B**) switches between the source and the selected match at the same offset: if
  you are 3 s into the match, it plays the source 3 s after its start, and back. **Back to source**
  returns to where you searched from.
- **Compare** opens the source song and the match's song in *Compare two songs*.
- **Save playlist…** saves the source and its matches as a playlist (see
  [Saving](#saving-images-and-playlists)).

### Compare two songs

Choose songs **A** and **B**: type part of a name in either list (see [long lists](#the-window)),
or press **Focused** beside it to take the focused song (click one in Songs, a 3D view or the Map
first). **A = playing** puts the playing song in A, **⇄** swaps them. The
image shows how alike every moment of A (horizontal) is to every moment of B (vertical): bright
diagonal streaks are passages the two songs share.

The cyan line (**Alignment path**) is the **alignment**: the best way to walk through both songs together, matching
each moment of A with a moment of B. A straight diagonal means the songs unfold alike; steps and
bends show where one lingers or skips. If one recording is much longer (a song against a whole
album in one file, at least 1.8 times as long), the shorter one is searched for inside the longer
one; the caption says which.

- Playhead lines follow whichever song is playing; a dashed line marks the matching moment of the
  other song. **Jump to aligned** (key **J**) plays it.
- **Click** plays A at that time, **Ctrl+click** plays B.
- The caption gives the alignment cost. Most pairs of songs score between 0.8 and 1, whether
  or not they are by the same artist; a clearly lower cost means the two share passages (a cover,
  a remix, a reprise).

### Similar songs

Songs that use the same sound states as the focused song (or the first checked one), in about the
same proportions, whatever their order or tempo. *Similarity* is 100 % for identical usage. **Show**
sets how many (default 20).

**Play** (or double-click) plays a song while keeping the list; **Show both in 3D** makes the two
songs the checked ones; **Compare the two songs** opens them in *Compare two songs*; **Save playlist…** saves the
list.

## States

The current space's sound states, across the current selection. The title gives the number of
states, the state model, and how much of the time the five most used cover.

Each state is named by its number and what sets it apart from the space's other states, in the
terms of what the space measures: in a harmony space its tonal centre ("7 · around C♯ minor") and
how clear the harmony is; in a spectrum or timbre space where its energy lies ("deep bass",
"warm", "hollow", "forward", "airy" and their opposites); in a dynamics space "loud", "noisy",
"percussive", "pulsing" and so on; in a pitch space the register and range of its notes ("low
register", "wide range") and its bass ("heavy bass", "bass on E"); the combined space mixes them. "Rather …" means nothing stands
out clearly, "middling" nothing at all. (Details in [How it works](how-it-works.md#14-state-statistics).)
The names stand over the columns, and beside the transition rows when they are tall enough to read
(else their numbers).

- **Usage** (left): rows are songs (*checked and focused*, or *all*, up to 400, in alphabetical
  order), columns are states, most used first; brighter cells mean more of the song's time in that
  state. The strip on top shows the state colours.
- **Transitions** (right): row = from, column = to; brighter means that state more often moves on
  to that one (staying in the same state is left out). For the *whole selection* or the *focused
  song*.

**Clicking plays a tour**: several excerpts one after another, each at its own length, with a
short pause between them. **Click again** on the same thing for the next excerpt; **Space** stops.
The line under the maps says what is playing (excerpt *n* of *m*, the song, where, how long).

| Click | Plays |
|---|---|
| a usage cell | every stretch of that state in that song, in order (blips under a second left out) |
| a state's name or colour | its longest stretch in each of the six songs that use it most (the focused song first): does it sound the same everywhere? |
| a transition cell | places where one state turns into the other, from 4 s before the change to 4 s after: every one in the focused song, or one per song for the whole selection |

- **Shift+click** sends examples from up to six songs to the [Audition](#audition) decks instead.
- **Hover** anything for a description of the states involved.

## The player

The bar at the bottom: play/pause (**Space**), position slider, time, the **Shadow** button (turns
the [shadow voice](#shadow) on and off), volume, and the playing song (or, when nothing is loaded,
the focused one). Every view that shows time can start playback by clicking. Its volume also sets
the Audition board's and the shadow's. While the board plays, the bar shows the sounding deck's
song and time. While a [walk](#walks) plays, the bar shows its piece's song; the player, the
board and a walk never play together, and Space pauses whichever plays.

## Spaces: fitting your own

**Spaces → Fit a space…** builds a new space in the current selection, or refits an existing one
(pick its name).

| Option | What it does |
|---|---|
| Space | Its name; an existing name refits that space. |
| Kind | **Sound**: a space of the measures you tick (below). **Context**: a [context space](#context-spaces) of another space; then *States of* and *Window* replace *Measures* and *Silence below*. |
| Measures | Which aspects of the sound count. Vector measures: spectral shape, harmony, pitch, bass, timbre, and harmonic change (a single number sharing harmony's weight). Dynamics and texture: the eight single measures (one shared weight). Register of the notes: register and pitch spread (one shared weight). Percussion: the groove, the percussive timbre, and percussive loudness, share and activity (one shared weight). |
| Components | How many components to keep (default 16). More keeps finer detail; the 3D view shows three at a time anyway. |
| State model | **k-means**: fast. **Gaussian mixture**: softer, and gives each moment a confidence. **Hidden Markov model**: like the Gaussian mixture, but a moment tends to stay in the same state as the previous one, so state timelines are smoother and less flickery. |
| Number of states | Size of the sound vocabulary (default 64; not reduced for small selections, unlike automatic fits). **Suggest…** compares several sizes with Gaussian mixtures and proposes one, for the space as set in the dialog: the saved space if its measures, components and silence match, otherwise the space is built first in the background (a new name, or changed settings), without saving it. |
| Stay probability | Hidden Markov model only (default 0.9): how strongly states persist from beat to beat. Higher = longer, steadier states. |
| 3D layouts | Which layouts to fit for viewing: UMAP, densMAP, PaCMAP, t-SNE (see [Layouts](#layouts)), with t-SNE's exaggeration and dof; the dialog estimates the time (on a million beats about 40 s each for the first three, 3½ minutes for t-SNE). None for a new space; a saved space's own when refitting. |
| Silence below | Loudness below which a segment counts as silence (default −50 dB). |

Ideas: *harmony + timbre* ("same chords on the same instruments"), *timbre + dynamics* (sound
texture without harmony), *harmony* alone with a hidden Markov model (smooth chord-colour
timelines).

**Spaces → Refit all spaces** refits every space of the current selection with its own settings;
**Compute layouts of current space…** gives the current space layouts (or new ones: those already
fitted are marked, with their measures in the tooltip) without refitting it, so its components,
states and other layouts stay as they are; **Delete current space** removes one (the selection's automatic spaces come back on the next
update).

### Context spaces

A context space describes each moment by **the states around it**: the share of each sound state of
another space (*States of*, e.g. *all*) among the beats within the **window** (default 8 beats
either side, 2–32). Two moments are then close when they sit in similar passages, even if they
sound different themselves. In the 3D view:

- **paths are smooth**: a song moves slowly, region by region, instead of jumping beat by beat;
- **passages meet across songs**: a verse of one song lies near verses of others that use the
  same states;
- with a **layout** (densMAP or UMAP) each section becomes a place, and a song alternating verse and
  chorus jumps between two places: its structure at a glance. Its first three components hold
  little of its variation, so a layout shows it better than PC1–3.

A short window (4) keeps more of each beat's own sound; a long one (16 and more) makes every passage
its own strand, and songs drift apart. Its states are *kinds of passage*; its components are named
by their strongest states ("states 12, 40"). Fit one with **Spaces → Fit a space…**, kind
**Context**: its name follows the source and window ("all context ±8") until you type another.

A context space has no per-frame values: Timelines and Meters show its components per beat. When its
source space is refitted (new states), the context space is out of date and **Update library**
refits it right after its source; if the source is deleted it stays as it is.

## Keeping the library up to date

**Music → Update library** (Ctrl+U) scans the music folders again, analyses new and changed
files, forgets removed ones, and, in every selection, fits missing standard spaces and refits the
spaces that no longer match the selection's songs. The status bar lists what is due ("to fit:
Pixies/all, …"). **Music → Music folders…** adds or removes folders. **Music → Retry failed
files** tries the files that could not be decoded again.

## Saving images and playlists

- **View → Save 3D view as image…** (Ctrl+Shift+S) saves the 3D view as PNG or JPEG, at its
  current size.
- **Save playlist…** in *Similar passages* writes an M3U playlist of the source and its matches.
  Each entry carries start and stop times (20 s from just before the passage), which VLC honours,
  so VLC plays only the passages; other players play the whole songs.
- **Save playlist…** in *Similar songs* writes the song and the similar ones.
- **Keep → Save a playlist of its songs…** in *Walks* writes the songs a walk uses, in order;
  **Export as WAV…** and **Save the recipe…** keep the walk itself.

## Keyboard shortcuts

| Key | Action |
|---|---|
| Space | play / pause (plays the focused song; pauses the Audition board or the walk if it plays) |
| B | A/B between source and match (Similar passages) |
| J | jump to the aligned moment of the other song (Compare two songs) |
| 1 … 6 | switch Audition decks (while the board plays) |
| ↑ / ↓, Enter | Songs: move the focus, check or uncheck |
| Delete | Timelines: remove the chosen track |
| Ctrl+click | Compare two songs: play B; in a 3D view: start a walk there |
| Shift+click | in a 3D view, the Map or the States panel: send to the Audition decks |
| Ctrl+Shift+click | in a 3D view: add a waypoint for journeys |
| Ctrl+drag | in the Map: pick songs inside a rectangle |
| Ctrl+1 … Ctrl+8 | layouts |
| Ctrl+N | new 3D view |
| Ctrl+U | update library |
| Ctrl+Shift+S | save 3D view as image |
| Ctrl+Q | quit |

## Things to try

- Fit a **context space** of *all* (Spaces → Fit a space…, kind *Context*) with a densMAP layout,
  and play a song with a clear verse–chorus form: watch it jump between its sections' places.
- Choose the preset **Circle of fifths over time** and play a song that changes key: its path turns
  around the axis. Then colour by **Harmonic change** and find the busy passages.
- Check every song of one album and colour by **Track**: do the songs share a region, or does
  each have its own?
- Play a song with **Similar sounds** on, and the cloud restricted to one artist.
- Turn on the **State map**, colour by **Sound state**, and follow a song's ring hopping from
  state to state.
- In the **harmony** space, compare two cover versions of the same song in *Compare two songs*;
  then do the same in the **timbre** space.
- Open *Inside a song* (Ctrl+3) and change **Section scale** to see the structure at different
  sizes.
- Open *Songs map* (Ctrl+8), group by **album** and try each perspective: which albums stay apart
  in *Timbre*, which in *Dynamics*? Then switch to **Matrix** and look for the albums' blocks.
- In the Map's **Axes** layout, put **year** on X and **loudness** on Y.
- Focus a song and play its **nearest** songs in the *Harmony* perspective, then in *Sound states*.
- In the Map's **Axes** layout, put **register** on X and **pitch spread** on Y: high and narrow
  (a solo voice or flute) against low and wide (a full band with bass).
- Play a song with the Meters' Harmony in **Octaves: grid** and *Notes*: follow the bass line in
  the bottom rows while the chords sit above it. Switch to *Energy* to see the overtones the notes
  explain away.
- Turn on the **Shadow** and play a song with the *Collage* preset, then *DJ*. Then switch the
  shadow's space from *timbre* to *harmony*: the same song finds other company.
- With the shadow on, raise **Look back** and **Join** step by step: the cuts become harder to
  hear. Watch the triangle in the 3D view follow the playhead from song to song.
- Shadow a song with **Songs: Artist: …** set to another artist: "what would this sound like by
  them?"
- Start a **walk** with *Drift* from a song you know, then the same with *Collage*: the same
  library, two kinds of new music. Watch the walk hop between songs in the 3D view.
- Focus a song far from the one playing and set **End: At the focused song**: try it with
  *Collage*, then *DJ*. Re-roll a jump you do not like from the strip, and save the recipe of the
  one you keep.
- A long *DJ* walk with **Anchor** at 50 % on the starting song wanders off and comes home.
- In Timelines, choose the *Pitch* preset and **Per frame** for a solo piano or harp piece: runs
  and arpeggios show note by note.
