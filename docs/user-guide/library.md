[User guide](index.md) › The library

# The library

Your **collection** is all the music in your music folders. Your **library** is what you choose from it. 441Hz lists the whole
collection, which takes seconds, and analyses only the library. Only the songs of the library are in the other panels.

So you can give 441Hz the one large folder that holds all your music, and choose from it a song, an album or an artist at a time.

**Music → Library…** (Ctrl+L) opens the window for this. It shows the whole collection as a tree, with a box to tick for every song
and every folder. It can stay open while you do something else.

## Music folders

**Music folders…**, at the top right, adds and removes the folders that hold your music.

- **Adding a folder** lists the songs in it and in all the folders inside it. None of them joins the library yet.
- **A larger folder can be added around those you have**, such as your whole music folder in place of one artist's. What you had
  chosen stays as it is, and the window shows the larger folder with the others inside it.
- **Removing a folder** makes 441Hz forget its songs and all their work. It asks first, and says how many songs that is. Your files
  are not touched. To take songs out of the library and keep their work, untick them instead.

## Finding songs

- **View by** groups the songs by *Folder*, *Artist*, *Album*, *Genre* or *Decade*.
- **Search** wants every word you type somewhere in the title, the artist, the album, the genre, the year or the name of the file:
  *pixies 1990*.
- **Show** lists only some of the songs. The number beside each choice says how many they are.

| Show | Songs |
|---|---|
| Everything | the whole collection |
| In the library, Not in the library | those with a tick, or without |
| New | those that came to your music folders in the last 30 days. What was in a folder when you added it is not new |
| Not found | those whose file is gone ([more](selections-and-songs.md#songs-that-are-not-found)) |
| Set aside | those you took out of the library, and whose work is kept |
| Not analysed, Without chords, Without parts | those of the library that lack this |
| In the current selection | those of the selection that is chosen in the main window, if it is not *All music* |
| Checked in Songs | those with a tick in the [Songs panel](selections-and-songs.md#songs), if there are any |

What each row says:

| Column | Of a song | Of a group |
|---|---|---|
| In the library | whether it is about to be added or set aside, is set aside, is not found, or cannot be analysed | how many of its songs are in the library, such as *31 of 190*. Green and orange numbers beside it are ticks that wait |
| Length | how long it lasts | how long all its songs last together |
| Analysed, Chords, Parts | a full circle if it has been done, an empty one if not. Point at it to read which networks heard the chords, which instruments were separated, or why the song cannot be analysed | how many of its songs in the library have it. If it is some of them, the circle is filled in part and the percentage is beside it. Point at it for the numbers |
| New files | | *join in automatically*, for a folder whose new files join the library by themselves (*View by: Folder* only) |

## Choosing with ticks

Click a box to put a song in the library, or to take it out. The box of a group is for all its songs. It is half filled if some of
them are in the library.

- **Several rows at once**: select them (Ctrl+click, or Shift+click for all between two), then click the box of one of them.
- **A folder's tick is also for the future**: a new file in it, or in a folder inside it, joins the library automatically at the next
  update. The column *New files* says so. If you untick a folder inside it, that one stays out.
- **The tick of an artist, an album, a genre or a decade** is only for the songs that are there now.
- **While you search, or show only some of the songs**, a tick is for the songs in the list and for no others.

**Nothing happens until you press Apply.** The line at the bottom says what your ticks would do, how long the analysis would take and
how much room it needs on the disk:

> **38 songs to add** (2 h 56 min of music), **8 to set aside**. What is set aside keeps all its work.
> Analysis of 30 of them: about 25 s, and then the spaces are fitted again. About 56 MB on the disk, which has 30.5 GB free.

**Undo ticks** puts them back as they are in your library. If you close the window while ticks wait, it asks what to do with them.

After *Apply* the analysis runs in the background, with its progress in the status bar. The time is a guess the first time, and
then goes by how fast your computer was.

## Setting songs aside

A song without its tick is **set aside**. It leaves the Songs panel, the 3D views, the selections, the spaces and the walks, but
441Hz keeps all that was worked out about it. Tick it again, and it is back at once with its analysis, its chords and its parts.

The spaces are not fitted again for songs that were only set aside. They are the next time something else asks for it, such as new
songs. If a song comes back after that, they are fitted once more, so that it has its place in them.

## Work on your songs

The analysis is made for every song of the library. Two more kinds of work are done only when you ask, as they take longer: hearing
the [chords](chords.md) and separating the song into its [parts](parts.md). The buttons over the list start them.

**The buttons are for the rows you select**, with all the songs in them, or **for all that is listed** if you select none. The text at
their left says how many songs that is. A selected row is not a ticked one: ticks say what is in your library, and the selection only
says what the buttons are for.

A button is there only if it has something to do, and it skips the songs that do not need it. Point at it to read how many it is for.

| Button | What it does | For |
|---|---|---|
| **Hear the chords…** | asks how well, says how long it takes, and [hears them](chords.md#hearing-the-chords) | analysed songs of the library whose chords have not been heard, or only the quick way |
| **Separate into parts…** | asks into what, says how long it takes, and [separates them](parts.md#separating-songs) | songs of the library that are not separated yet, or not into instruments |
| **Analyse again…** | says how long it takes, and analyses them again | songs that could not be analysed, or were with another version of librosa, the library that 441Hz measures sound with. For any other song the result would be the same |
| **Delete work…** | [below](#deleting-work) | songs that have parts or chords, or are set aside with their analysis |
| **Forget…** | removes them from 441Hz, with all their work | songs that are [not found](selections-and-songs.md#songs-that-are-not-found). A song whose file is there would only be listed again |

One thing is done at a time. While it runs, its progress takes the place of the buttons, here and in the status bar, and **Cancel**
stops it. What is ready is kept.

So, to separate one album: **View by** *Album*, click its row, and press **Separate into parts…**. To hear the chords of all that lack
them: **Show** *Without chords*, select nothing, and press **Hear the chords…**.

To get here from a song you are looking at, right-click it in the Songs panel and choose **Show in the Library window**. A group there
has **Show them in the Library window**.

### Deleting work

Separated parts take the most room on the disk: about 10 MB a song, and 15 MB with the instruments. **Delete work…** lists what the
songs you selected have, each kind with its size. Nothing is ticked at first.

- **The separated parts**, with the instruments, and **the chords heard**. The songs stay in the library, and both can be made again,
  which takes as long as the first time.
- **The analysis of songs set aside**. Songs of the library need theirs. If you tick such a song again, it is analysed again.
- **The networks** that separate songs or hear chords. They are not of these songs but for all, and are downloaded again when they are
  needed. You can also delete their files yourself, at any time: they are in the folder `models` of the
  [data folder](../install.md#where-data-is-kept).

The line below says how much room that would free. It cannot be undone. Your music files are not touched.

## Hearing a song first

Double-click a song, or select it and press Space, to hear it from its start. It can be any song of the collection. Do the same again
to stop it. Playing something elsewhere in 441Hz stops it too.

Enter ticks the row you are on, and the arrow keys move from row to row.

---

← [Getting started](getting-started.md) · [Contents](index.md) · [The window and the player](window.md) →
