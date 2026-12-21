[User guide](index.md) › The 3D view

# The 3D view

## Several 3D views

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

## Moving around

- **Left-drag**: rotate. **Right-drag**: pan. **Scroll**: zoom. **Middle button** (hold): quick
  zoom towards the pointer. **Alt+scroll**: field of view. The same works in the Map's 3D layout
  and the 3D surface.
- **View → 3D rotation** chooses how left-drag rotates, in every 3D scene at once (remembered):
  - *Trackball* (the default) turns the scene about the screen's axes, so it rolls freely and can be
    seen from any side, upside down included;
  - *Orbit* turns it about the vertical axis and tilts it up to just short of straight above or
    below, so Z stays up. Switching to *Orbit* levels the camera again.
- **View → Reset camera** returns to the starting view, level.
- **View → State colours** sets the sound states' colours in every view at once (remembered):
  - *By sound* (the default): states that sound alike get similar colours, so the colours mark
    regions of the space and a song that keeps to one region is drawn in shades of one family;
  - *Distinct*: every state its own hue, unrelated to how it sounds, so exact repeats of one state
    stand out. See [How it works](../how-it-works/sound-states.md#colours-and-order).
- **Hover** a point or a path: song, time, state, colour value, and its X, Y and Z values in their
  units (e.g. `X −14 dB · Y 1.8 kHz · Z E3`; components as plain numbers). **Click** it (without dragging):
  hear that beat alone; **double-click**: play the song on from that beat. (After a beat, **Space**
  also plays on, from where the beat ended.) **Shift+click**: send that moment to the [Audition](audition.md#audition) decks.

## Axes

X, Y and Z can each show anything that describes every segment:

- a **component** of any space (`all · PC1 · noisiness (17%)`: space, component, what it mostly
  follows, share of the variation it explains);
- an axis of a space's **3D layout**: UMAP, densMAP, PaCMAP or t-SNE (`all · densMAP 1`; see
  [Layouts](#layouts));
- a single **measure**: loudness, brightness, noisiness, rhythmic activity, their variations,
  register, pitch spread, harmonic change, and percussive loudness, share and activity;
- an axis of the **Tonnetz** (listed under *Tonnetz (circles of fifths and thirds)*): where the
  moment's pitch classes lie on the circle of fifths (*Fifths 1* and *2*), of minor thirds (*Minor
  thirds 1* and *2*: C, E♭, F♯ and A at the four points) and of major thirds (*Major thirds 1* and
  *2*: C, E and A♭ at the three). A single note lies on the circle's rim,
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
*Timbre PC1–3*, **Circle of fifths** (the library arranged by key around the circle), **Circle of
fifths over time** (time · fifths 1 · fifths 2: a song that modulates turns as it goes), **Circles of
thirds** (minor thirds 1 and 2, major thirds 1), and **Circle of minor thirds over time** and **Circle
of major thirds over time** (the same with each circle of thirds). When all three axes are components of one space they
share one scale, so the picture keeps their true proportions; otherwise each axis is scaled on its
own. When all three axes are components of the view's space and you choose another space, they
move to the same components of the new one. Spaces fitted on other songs than the selection's
current ones, and standard spaces whose definition has changed since (a new version of 441Hz),
are listed as out of date and cannot be chosen until the next update, which fits them as they are
defined now (a space you fitted under a standard name with measures of your own keeps them).

## Colour

- **Track**: one colour per song (the same in every panel).
- **Time in song**: how far into its song each moment is, from dark at the start (0 %) to bright at
  the end (100 %) of the song's time; the colour bar under the view reads it (paths only; the cloud
  stays plain). It also shows where each path starts and ends.
- **Sound state**: the state of each segment (same colours as in the Song and States panels).
- **State confidence (GMM)**: how clearly a segment belongs to its state (Gaussian mixture and hidden
  Markov states only).
- **Speed (section changes)**: how fast the song moves through the space; peaks are changes of section.
- **Loudness (dB), Brightness (Hz), …**: the value of one measure.

In every mode but *Track* and *Time in song*, silent segments are grey. The line under the view
explains the colours: a colour bar for values (measures, speed, confidence, time in song), the number of states
for *Sound state*; it also shows how long the view takes to draw.

## Paths, cloud and highlights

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
- **Lines** sets how paths are drawn. Every whole path is thin and see-through, the playing song's a
  little stronger, so they do not hide the cloud and the marks or tangle together (around the
  playhead, the paths are drawn stronger: the stretches, being short, and the other songs too); each beat is a dot on its
  path, a little wider and brighter than the line, so the path's steps can be counted:
  - **On**: whole paths;
  - **Around playhead** (default): only a stretch of the playing song, ± the seconds set beside it
    (default 5), fading towards both ends. **Others** says how the other shown songs are drawn: their
    **whole** path; a stretch at the **same time** in seconds; or at the **same point** of each song
    (half way through the playing song = half way through each other song), to compare where several
    songs are at the same moment; or **off**, only the playing song's stretch. Before anything has
    played, the focused song waits in the player at 0:00 (see [The player](window.md#the-player)), so
    its first seconds are drawn and the slider moves them; with no song at all, each path's stretch at
    the playhead's time;
  - **Off**: no paths.

  **Hover** a path (a line or a beat's dot) to draw it solid, as much of it as is shown (around the
  playhead, its stretch only); moving away returns it to the faint style. Each view keeps its own choice.
- The playing song's path is drawn even when the song is not checked.
- The playing moment is a white dot.
- Diamonds mark the passages found by [Similar passages](across-songs.md#similar-passages): white for the
  source, song colours for the matches.
- Squares mark the [Audition](audition.md#audition) decks; a triangle in its song's colour, tied to the playing
  moment by a faint line, marks where the [shadow voice](shadow.md#shadow) is.
- A [walk](walks.md#walks) is drawn as it plays: its pieces in their songs' colours (as thin as
  the leading song's line), a dot where each starts, thin white links for the jumps; yellow diamonds are its waypoints. The **Walk** switch
  hides them. **Ctrl+click** starts a walk at the moment clicked (or the nearest one drawn);
  **Ctrl+Shift+click** adds a waypoint. A paused walk stays drawn, with the path of the song it was
  in; the Walks panel's **Stop** takes both away.

## State map

**State map** draws the sound states as circles: each sits at the average position of its
segments, and its size shows how much of the selection's time it covers. **Links** (default 2)
connects each state to the states it most often moves on to (bright end = destination). A ring marks the state
playing now. Hover a state for a description (for example "loud, bright, percussive", how common it
is, how often it stays itself, which songs use it most, where it goes next); click it to hear it,
in the playing song if the song has it; Shift+click sends long stretches of it in several songs to
the decks.

## Layouts

A space can have up to four **3D layouts** (fitted with the space, see
[fitting](spaces.md#spaces-fitting-your-own), or given later with **Spaces → Compute layouts of current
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
10 % · distances ρ 0.74, far 0.54*:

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

---

← [The window and the player](window.md) · [Contents](index.md) · [Selections and the Songs panel](selections-and-songs.md) →
