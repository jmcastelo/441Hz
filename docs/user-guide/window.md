[User guide](index.md) › The window and the player

# The window and the player

## The window

The window is made of panels: one or more **3D views**, Songs, Components, Song, Across songs,
Timelines, the eight Meters, Audition, Shadow, Walks, Mixer, Map, Statistics, Portraits, Side by side, States and 3D surface. All of them can be arranged freely:

- drag a panel by its tab to another side of the window or onto another panel; drop targets
  appear while you drag;
- panels dropped on each other become tabs;
- the pin button ("auto-hide") moves a panel to a window edge, where it shows as a tab and slides
  out over the other panels when you click it (drag its inner border to resize it; it slides back
  when you click elsewhere). To give it a place of its own, pushing the others aside, click the
  pin button again in its title bar; the float button gives it its own window; the cross closes it;
- **View → Panels** shows or hides each panel; its **Meters** submenu each meter, and all of them
  as a grid beside the 3D views ([Meters](meters.md)).

**View → Layouts** arranges the panels for one task at a time:

Layouts put the 3D views in the middle, side by side; panels a layout does not mention are closed
(the Meters too, in the layouts without them).
The 3D surface is in none of them (it opens from Timelines), and extra maps stay where they are.

| Layout | Shortcut | Shows | On the edges |
|---|---|---|---|
| Explore (default) | Ctrl+1 | 3D view, Songs | everything else |
| 3D only | Ctrl+2 | 3D view | all panels |
| Inside a song | Ctrl+3 | 3D view, Songs, Timelines and Song (tabs), the Meters (a grid of two columns) | the rest |
| Across songs | Ctrl+4 | 3D view, Songs, Across songs | the rest |
| Sound states | Ctrl+5 | 3D view, Songs, States | the rest |
| Everything | Ctrl+6 | all panels but the 3D surface (the Meters as tabs), Portraits and Side by side (tabs) beside the 3D view | none |
| Listen | Ctrl+7 | 3D view, Songs, Audition, Shadow and Walks (tabs), Across songs, the Meters (a grid of two columns) | the rest |
| Songs map | Ctrl+8 | 3D view, Songs, Map, Audition | the rest |
| Walks | Ctrl+9 | as Everything, with Timelines and Walks side by side under the 3D view | none |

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
Zoomable plots (Timelines, Song, Compare two songs, Map, the lanes of a mixed walk) stay within their data: zooming out stops
when all of it shows.
**Long lists** (the songs of *Compare two songs*, the *Songs* of Shadow and Walks, the 3D view's
**Cloud** and **X/Y/Z** axes, the Walks' sound states) open as a **search field over a tree**: type
any words, in any order ("who baba"), to keep the entries holding them all, including in their groups'
names ("doolittle" finds the album's songs); ↑/↓ move, Enter picks, Esc closes; click a group to open
or close it. Songs are grouped by artist and album, with the playing, focused and checked ones
first; artists and albums under *Artists* and *Albums*; axes by measures, time and space. The
group of the current entry opens with it.
The **status bar** shows the library summary (with "Ctrl+U to update" when something is due),
running jobs in its middle (stage, progress, time left and Cancel together), and an orange
**N failed…** button when files could not be analysed: it lists them with their errors. A blue
one says what is [new in your music folders](library.md#new-songs), or not found: click it to see the songs. Another blue one,
**A refit is worth it**, comes when many songs have been [placed in the spaces](spaces.md#new-songs-in-the-spaces) without fitting them again. An orange one
says when songs were [analysed with another librosa](spaces.md#keeping-the-library-up-to-date). Quitting
while a job runs asks first. **Help → About** shows where the data is kept. The **player** is the fixed bar at the bottom.

## The player

The bar at the bottom: play/pause (**Space**), position slider, time, the **Shadow** button (turns
the [shadow voice](shadow.md#shadow) on and off), volume, and the playing song (or, when nothing is loaded,
the focused one). Before anything has played, the focused song (else the first checked one) waits
in the player at 0:00, paused: the playhead is drawn at its start, the slider moves it (dragging
while paused moves it along in every view), and Space plays from there. Focusing another song
before playing puts that one in its place. Every view that shows time can start playback by clicking. Its volume also sets
the Audition board's and the shadow's. While the board plays, the bar shows the sounding deck's
song and time. While a [walk](walks.md#walks) plays, the bar shows its piece's song; the player, the
board and a walk never play together, and Space pauses whichever plays.

Once songs have been [separated into parts](parts.md), the bar also has a list to choose what is heard: the *Whole song*, ***My mix***, in which a [slider for each part](mixer.md) says how loud it is, or
one part in place of the song, the *Voice*, *The rest*, the *Bass* or the *Drums*. The part takes over from the same
moment, playing or paused, and changing back does the same, so a bass line can be followed alone for a few bars and then heard in its place. If the song was separated into its [instruments](parts.md#the-instruments), they are in the list too, set in under *The rest*, with *What is left*; and if it has [backing voices](parts.md#the-instruments), the *Lead voice* and the *Backing voices* under *Voice*. The choice stays
from song to song, until 441Hz is closed, and clicks in the other panels play that part too: a phrase of the portrait, a passage, a beat. A song without the instrument chosen plays whole, and the next one that has it plays it again. A song that has not been
separated is heard whole, and the list is greyed. The Audition board, the shadow and walks of whole songs always play the songs whole.

---

← [The library](library.md) · [Contents](index.md) · [The 3D view](3d-view.md) →
