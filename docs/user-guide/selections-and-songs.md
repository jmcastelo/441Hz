[User guide](index.md) › Selections and the Songs panel

# Selections and the Songs panel

## Selections

A selection is a group of songs that you want to look at by themselves: an artist, a genre, the songs of one summer. The **Selection**
chooser in the toolbar switches between them. Everything follows: the song list, the 3D views, states, similar passages and similar songs
all work within the current selection. *All music* holds every analysed song of your [library](library.md) and cannot be deleted.

A selection is made of songs of your library, so it takes two choices to get there. The ticks of the [Library window](library.md) say which songs
441Hz analyses at all, and a selection says which of those you look at now. A song can be in as many selections as you like. If you set it
aside in the Library window it leaves all of them, and it is back in them when you tick it again. To see in that window what the current selection holds, choose
**Show: In the current selection**.

**Selections → New selection…** makes one:

- **Folders**: tick any folders of your music. A tick takes a folder with everything in it; open it to tick only some of the folders
  inside, such as an artist's or an album's. The number beside each says how many songs of your library are in it;
- **Rules on the tags** (artist, album, title, genre, year, file path): e.g. *artist contains
  pixies*, *year is between 1985 and 1995*, *genre is jazz*; songs must match all rules or any of
  them. Text comparisons ignore case;
- **By hand**: starts with the songs checked in the Songs panel. **Selections → New selection from
  checked songs…** does the same in one step.

A live count shows how many songs match and how many of them are analysed. Names must be unique;
the kind (folders, rules, by hand) is fixed once the selection exists. Folder and rule selections follow your library: songs
that join it in one of the folders, or that newly match a rule, are in the selection too after the next update.

When a selection is created, its **all** space is fitted first and the window switches to it as
soon as it is ready (usually seconds); the other seven standard spaces follow in the background.
For very large selections, *Fit automatically: only the 'all' space* saves time; you can fit more
later with **Spaces → Fit a space…**. Small selections get fewer sound states (about one per 50
non-silent beats, at least 8), so a handful of songs is not split into 64 states.

- **Edit current selection…** changes the name, folders, rules or automatic spaces; new songs
  are [placed in its spaces](spaces.md#new-songs-in-the-spaces), and the songs that have left are not shown there any more.
- **Add checked songs to** adds the songs checked in the Songs panel to a hand-made selection (or
  a new one); **Remove checked songs from the current selection** takes them out (when the current
  selection is hand-made). The selection's spaces follow in the same way.
- **Delete current selection** removes the selection and its spaces; songs and their analysis are
  kept.

Choosing a selection that has no spaces yet (e.g. after deleting them) fits them in the same way. A selection with no
analysed songs at all (say, the music folder it was made of was removed) cannot be chosen; choosing it
offers to **edit** or **delete** it instead.

## Songs

The songs of the current selection (those that have their place in the current space), searchable by artist, title,
album, year or file path. Hover a song to see them.

**Group** arranges them in a tree, to browse without knowing what to search for: by **Artist**
(the default), **Artist › Album** (albums by year, songs by track number), **Album**, **Genre** (a
song with several genres is in each), **Decade**, or **Sound state** (each song under the state it
spends most time in, in the current space, named as in [States](states.md#states)), or **Nothing** for a
plain list. Songs without the tag are in a last group ("Unknown artist", "No year"…). Artists sort
without a leading "The". Searching opens every group with a match (a group whose name matches shows
all its songs) and closes them again as they were when the search is cleared. The group holding the
focused song opens when the focus moves; the playing song's group is in bold.

Two different things are chosen here:

- **Checked** songs (the checkboxes) are drawn and compared: their paths in the 3D views, the rows
  of *several songs* timelines, the States usage rows, the pictures of [Side by side](side-by-side.md). A checked song shows its colour.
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
| right-click a song or a group | **Show in the Library window**, where its [chords can be heard and its parts separated](library.md#work-on-your-songs) |
| **All** | check every song the search leaves visible (asks first above 300) |
| **None** | uncheck every song |

**Selections → Undo checked songs** goes back to the songs checked before the last change, and
**Redo checked songs** forward again. Undo takes back any change of the checked songs, wherever it
was made: a tick here, *Show these
songs* in the Map, **None**, and so on (the last 50). Songs not in the current space are left out
when undone.

The song loaded in the player is in bold. Checking more than 300 songs at once asks first, since
drawing that many paths slows the 3D view down.

## Songs that are not found

A song whose file is gone stays in the list, dimmed, and the status bar counts it ("1 not found"). It may have been deleted, or it
lies on a disk that is not plugged in. Its analysis, its chords and its separated parts are all kept: you can look at it in every
panel, compare it, and find similar songs. Only what needs the file itself cannot be done:

- it cannot be played, and the status bar says why. Only its separated parts can be heard, one at a time, each being a file of its own;
- walks, the Audition board and the shadow leave it out;
- the pictures that are worked out from the sound when they are shown (frame by frame) say that its file is not there.

Put the file back, under any name and in any of your music folders, press **Music → Update library**, and the song is whole again.

If you do not want it any more, right-click it: **Forget this song…** deletes it from the library with all its work, and **Forget
every song that is not found…** does so with all of them. Both say first what would be deleted. The [Library
window](library.md#work-on-your-songs) does the same for the songs you select there. Apart from that, only removing a music folder and
[Delete work…](library.md#deleting-work) delete a song's work, and both ask as well. A song without any work, such as one that was deleted before it
was analysed, is forgotten by itself. To take a song out of the library and keep its work, [set it aside](library.md#setting-songs-aside).

---

← [The 3D view](3d-view.md) · [Contents](index.md) · [Components and Song](components-and-song.md) →
