[User guide](index.md) › The library

# The library

Your **collection** is all the music in your music folders. Your **library** is what you choose from it. 441Hz lists the whole
collection, which takes seconds, and analyses only the library. Only the songs of the library are in the other panels.

So you can give 441Hz the one large folder that holds all your music, and choose from it a song, an album or an artist at a time.

**Music → Library…** (Ctrl+L) opens the window for this. It shows the whole collection as a tree, with a box to tick for every song
and every folder. It can stay open while you do something else. With hundreds of thousands of songs, the first opening takes a second or two
to list them; after that the window opens at once, unless something has changed.

## Music folders

**Music folders…**, at the top right, adds and removes the folders that hold your music.

- **Adding a folder** lists the songs in it and in all the folders inside it. None of them joins the library yet.
- **A larger folder can be added around those you have**, such as your whole music folder in place of one artist's. What you had
  chosen stays as it is, and the window shows the larger folder with the others inside it.
- **Removing a folder** makes 441Hz forget its songs and all their work. It asks first, and says how many songs that is. Your files
  are not touched. To take songs out of the library and keep their work, untick them instead.
- **Look for new songs in them when 441Hz opens** is [explained below](#new-songs).

You can also drop a folder on the window, [as below](#dropping-folders-files-and-playlists).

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
| New or lost at the last look | what 441Hz [found](#new-songs) when it last looked at your music folders, if it found anything |
| Dropped here | what you last [dropped on the window](#dropping-folders-files-and-playlists) |

What each row says:

| Column | Of a song | Of a group |
|---|---|---|
| In the library | whether it is about to be added or set aside, is set aside, is not found, or cannot be analysed | how many of its songs are in the library, such as *31 of 190*. Green and orange numbers beside it are ticks that wait |
| Length | how long it lasts | how long all its songs last together |
| Analysed, Chords, Parts | a full circle if it has been done, an empty one if not. Point at it to read which networks heard the chords, which instruments were separated, whether it has backing voices, or why the song cannot be analysed | how many of its songs in the library have it. If it is some of them, the circle is filled in part and the percentage is beside it. Point at it for the numbers |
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
> Analysis of 30 of them: about 25 s, and then they are placed in the spaces. About 56 MB on the disk, which has 30.5 GB free.

If you have ticked [Refit after every update](spaces.md#new-songs-in-the-spaces), it says instead that the spaces are fitted again, and with
your very first songs, that they are fitted.

**Undo ticks** puts them back as they are in your library. If you close the window while ticks wait, it asks what to do with them.

If the songs also get their chords or their parts ([below](#what-songs-get-when-they-join)), it says how long that takes too.

After *Apply* the analysis runs in the background, with its progress in the status bar. The time is a guess the first time, and
then goes by how fast your computer was.

## Setting songs aside

A song without its tick is **set aside**. It leaves the Songs panel, the 3D views, the selections, the spaces and the walks, but
441Hz keeps all that was worked out about it. Tick it again, and it is back at once with its analysis, its chords and its parts.

The spaces keep the places of songs that were set aside, so nothing has to be worked out when they come back. Only a new fit leaves
them out. If a song comes back after that, it is [placed](spaces.md#new-songs-in-the-spaces) like a new one.

## New songs

When 441Hz opens, it looks at your music folders, in the background. If there is something to tell, a blue text appears in the status
bar, such as **12 new songs, 3 not found**. Point at it to read whether the new songs joined your library. **Click** it to see them all
in the Library window.

- **A new song in a folder with a tick** has joined your library and waits to be analysed: press Ctrl+U (**Music → Update library**).
  You can also have that [start by itself](#what-songs-get-when-they-join).
- **A new song anywhere else** is only listed. Tick it if you want it.
- **A song that is not found** has lost its file, or the file was changed so that it sounds different
  ([more](selections-and-songs.md#songs-that-are-not-found)). If a whole music folder is missing, as when a disk is not plugged in,
  the text says that the folder is not there, and does not count its songs.

The look takes well under a second. Only the first one, or one that finds many new files, takes some seconds. If you do not want it,
take away the tick **Look for new songs in them when 441Hz opens** in **Music folders…**. *Update library* still looks whenever you use it,
and tells you in the same way what it found.

### What songs get when they join

Every song that joins the library is analysed. The line over the bottom one says what else it gets:

> Songs that join your library also get their ☑ chords ☑ parts ☑ and instruments ☑ and the notes of these

- What is ticked is done after the analysis, **as you did it the last time**: the chords the quick way or the better one, the parts on
  the card or on the processor. If you have never done it, or a network has to be downloaded, the [chords](chords.md#hearing-the-chords)
  or [parts](parts.md#separating-songs) window opens first and asks.
- **At first, what most of your library has is ticked.** So in a library without parts new songs get none.
- **and instruments** (the backing voices come with them) and **and the notes of these** are there only with *parts*, and only if you separate on a graphics card. The [notes](parts.md#finer-notes) are read once all the new songs have been separated.
- It does not matter how a song joins: with a tick of yours, from a ticked folder or by being dropped.
- If you cancel it, the songs that are left get theirs after the next update.
- If there is no room on the disk, it does not start, and the status bar says so.

It is only for songs that join from now on. For those you have, there are [the buttons](#work-on-your-songs).

**Start by itself when 441Hz opens**, at the right, is for new files. With this tick, those in a ticked folder are analysed as soon as
441Hz has found them, and then get what is ticked here. Without it, they wait for *Update library*. It is off at first.

## Dropping folders, files and playlists

Drag them from your file manager and drop them on the Library window or on the main window. Their songs are listed (**Show: Dropped here**)
and ticked. As with any tick, nothing happens until you press **Apply**.

- **A folder** is ticked as if you had clicked its box. So its new files will join in too.
- **Files** are ticked one by one.
- **A playlist** (M3U, M3U8, PLS or XSPF, as most players save them) stands for the songs in it. That includes the playlists that
  441Hz [saves](saving-and-shortcuts.md#saving-images-and-playlists).

If what you drop is not in your music folders, 441Hz asks whether to add its folder. **Add only the files** lists those files and nothing
else that lies beside them. In both cases only what you dropped is ticked.

A playlist may come from another computer, or from before you moved your files. A song that is not where the playlist says is looked for in
your collection: first by the end of its path (*Doolittle/03 Wave of Mutilation.mp3*), and then by its title and length. What is still
not found is listed at the end.

## Work on your songs

The analysis is made for every song of the library. Three more kinds of work take longer, and are done only if you want them: hearing
the [chords](chords.md), separating the song into its [parts](parts.md), and reading the [notes](parts.md#finer-notes) of these. The buttons over the list start them, for songs you have
already.

**The buttons are for the rows you select**, with all the songs in them, or **for all that is listed** if you select none. The text at
their left says how many songs that is. A selected row is not a ticked one: ticks say what is in your library, and the selection only
says what the buttons are for.

A button is there only if it has something to do, and it skips the songs that do not need it. Point at it to read how many it is for.

| Button | What it does | For |
|---|---|---|
| **Analyse** | analyses them, and gives them their [places in the spaces](spaces.md#new-songs-in-the-spaces) | songs of the library that are not analysed yet, for instance because you cancelled it |
| **Hear the chords…** | asks how well, says how long it takes, and [hears them](chords.md#hearing-the-chords) | analysed songs of the library whose chords have not been heard, or only the quick way, or before the [notes under them](chords.md#what-they-are-called) were asked for |
| **Separate into parts…** | asks into what, says how long it takes, and [separates them](parts.md#separating-songs) | songs of the library that are not separated yet, or not into instruments and backing voices |
| **Read the notes…** | says how long it takes, and has a network [read the notes](parts.md#finer-notes) of the parts. It is there only if you separate on a graphics card | separated songs of the library whose notes it has not read, or not those of their lead and backing voices |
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

- **The separated parts**, with the instruments and their notes, and **the chords heard**. The songs stay in the library, and both can be made again,
  which takes as long as the first time.
- **The analysis of songs set aside**. Songs of the library need theirs. If you tick such a song again, it is analysed again.
- **The networks** that separate songs and read their notes, or hear chords. They are not of these songs but for all, and are downloaded again when they are
  needed. You can also delete their files yourself, at any time: they are in the folder `models` of the
  [data folder](../install.md#where-data-is-kept).

The line below says how much room that would free. It cannot be undone. Your music files are not touched.

## Hearing a song first

Double-click a song, or select it and press Space, to hear it from its start. It can be any song of the collection. Do the same again
to stop it. Playing something elsewhere in 441Hz stops it too.

Enter ticks the row you are on, and the arrow keys move from row to row.

---

← [Getting started](getting-started.md) · [Contents](index.md) · [The window and the player](window.md) →
