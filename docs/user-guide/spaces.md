[User guide](index.md) › Spaces and the library

# Spaces and the library

## Spaces: fitting your own

**Spaces → Fit a space…** builds a new space in the current selection, or refits an existing one
(pick its name).

| Option | What it does |
|---|---|
| Space | Its name; an existing name refits that space. |
| Kind | **Sound**: a space of the measures you tick (below). **Context**: a [context space](#context-spaces) of another space; then *States of* and *Window* replace *Measures* and *Silence below*. Space and kind share the top line; components, states and silence sit two to a line under *Components and states*, and the 3D layouts on one line. |
| Measures | Which aspects of the sound count, all in sight in five groups. Each group's box ticks or unticks the whole group and counts the measures ticked in it (e.g. **Percussion 5/5**; partly ticked when only some are). Beside a measure that gives a beat more than one number is how many (*Pitch · 84*); the tooltip gives its full name, and the total for the space is shown above the groups. *Spectrum and timbre*: spectral shape and timbre, each with a weight of its own. *Pitch and harmony*: harmony, harmonic change (a single number sharing harmony's weight), pitch, bass, and the register and pitch spread of the notes (one shared weight). *Dynamics*: the eight single measures of dynamics and texture (one shared weight). *Percussion*: the groove, the percussive timbre, and percussive loudness, share and activity (one shared weight). *Modulation*: the modulation spectrum, its depth and its rate (one shared weight). |
| Components | How many components to keep (default 16). More keeps finer detail; the 3D view shows three at a time anyway. |
| State model | **k-means**: fast. **Gaussian mixture**: softer, and gives each moment a confidence. **Hidden Markov model**: like the Gaussian mixture, but a moment tends to stay in the same state as the previous one, so state timelines are smoother and less flickery. |
| Number of states | Size of the sound vocabulary (default 64; not reduced for small selections, unlike automatic fits). **Suggest…** compares several sizes with Gaussian mixtures and proposes one, for the space as set in the dialog: the saved space if its measures, components and silence match, otherwise the space is built first in the background (a new name, or changed settings), without saving it. |
| Stay probability | Hidden Markov model only (default 0.9): how strongly states persist from beat to beat. Higher = longer, steadier states. |
| 3D layouts | Which layouts to fit for viewing: UMAP, densMAP, PaCMAP, t-SNE (see [Layouts](3d-view.md#layouts)), with t-SNE's exaggeration and dof; the dialog estimates the time for this computer's processor threads (on a million beats, with the 8 threads of a 2020 desktop processor, about half a minute each for the first three and 3 minutes for t-SNE; on one thread, 1–2 minutes each and 11 minutes; see [Cost](../how-it-works/storage-and-cost.md#cost)). None for a new space; a saved space's own when refitting. |
| Silence below | Loudness below which a segment counts as silence (default −50 dB). |

Ideas: *harmony + timbre* ("same chords on the same instruments"), *timbre + dynamics* (sound
texture without harmony), *harmony* alone with a hidden Markov model (smooth chord-colour
timelines).

**Spaces → Refit all spaces** refits every space of the current selection from nothing, with its own settings, so its sound states
get other numbers and colours (an update [keeps most of them](#new-songs-in-the-spaces));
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
refits it right after its source; if the source is deleted it stays as it is. New songs are placed in it as in any other space, once they
are in its source.

## Keeping the library up to date

**Music → Update library** (Ctrl+U) looks at the music folders again and analyses what is new in your [library](library.md). Then, in
every selection, it fits missing standard spaces and brings the others up to date with the selection's songs (songs added, set aside,
forgotten or analysed again), in one of [two ways](#new-songs-in-the-spaces). A new file joins the library if its folder [is ticked](library.md#choosing-with-ticks). Otherwise it is
only listed: **Show: New** in **Music → Library…** finds it, and there you also add and remove music folders. At the end, the new songs
get their chords and their parts, if you [want that](library.md#what-songs-get-when-they-join).

441Hz also looks at the music folders when it opens, and [says what it found](library.md#new-songs), but by itself it analyses nothing,
unless you ask for it. The status bar lists what
is due ("to fit: Pixies/all, …", or "to fit or to place songs in: …"). **Music → Retry failed files** tries the files that could not be decoded again.

441Hz knows a song by its sound, not by the name or the place of its file. So what you do with your files never costs a song its work
(the analysis, the chords, the separated parts):

| What you do with a file | What *Update library* makes of it |
|---|---|
| rename it, or move it within your music folders | the same song, in its new place |
| edit its tags | the same song, with the new tags |
| put a copy of it in another music folder | the same song still: if one file goes, the other is played |
| delete it, or unplug the disk it is on | the song is **not found**. It stays, with all its work |
| put it back, there or in another music folder | the song is found again, and complete |
| replace it by another recording, or one coded in another way (an MP3 by a FLAC) | a new song. The old one is not found |

The status bar says what was found: *2 in another place, 1 not found*. What can be done with songs that are not found is under
[Songs that are not found](selections-and-songs.md#songs-that-are-not-found).

After an upgrade of librosa, the library that analyses the sound, an orange **N analysed with another
librosa…** button appears in the status bar. Songs analysed with different versions are not strictly
comparable: beats may fall elsewhere and measures differ a little. The button says which versions were
used and offers to **analyse again** those songs and refit their spaces. It takes as long as their
first analysis, can be cancelled and continued, and is never done unasked.

When a new version of 441Hz changes the analysis, every song is analysed anew and the old features
and spaces stay on the disk, unused. **Music → Remove old analyses…** lists them, with their songs,
spaces, date and size: tick the ones to delete (none is at first) and confirm. The analysis in use is
not in the list, and your music files are never touched. "Not in the catalog" marks an analysis that no
song of the present catalog is recorded with. Deleting cannot be undone; only an older version of
441Hz could have used them, and it would analyse the songs again.

### New songs in the spaces

A space is fitted on the songs that a selection has at that moment. When songs come later, there are two ways to go on. The tick
**Spaces → Refit after every update** says which:

- **On**, as it is at first: the spaces are fitted again on all the songs whenever one has come, gone or been analysed again. They always
  suit your library as it is now, but it takes longer the more songs you have: for a library of 680 songs, a little over a minute on
  a fast desktop computer.
- **Off**: new songs are **placed** in the spaces as they are. That takes a few seconds (4 for 30 new songs in the same library), and nothing changes for the songs that
  were there: they stay where they are, with the same states in the same colours. A new song gets all that the others have, also in the
  3D layouts, where each of its beats goes among the beats that sound most like it.

A few new songs are placed as well as a new fit would place them. When many have come, it is time for a new fit, since the space was made
without them. Once more than a tenth of a space's songs have come or gone since its last fit, a blue **A refit is worth it** stands in
the status bar. Click it to fit those spaces again in the background, when it suits you.

After such a refit, and after an update, most beats still have the state they had, with its number and its colour. Only **Refit all
spaces** starts from nothing. It is worth a try when your library has become a very different one.

A few spaces have to be fitted once more before songs can be placed in them, and the next update does it: context spaces, and those with
a Gaussian mixture or a hidden Markov model, if they were fitted before this version of 441Hz. How well placed songs lie, and why the limit
is a tenth: [How it works](../how-it-works/spaces.md#songs-that-come-later).

### Song forms

Fitting a space also labels every song's parts and measures its form (a few seconds for the first space, less for the others, which
share its parts). Spaces fitted before this, or with forms made in an older way, get new ones once, in the background, when the
program starts (a *Song forms* job; Update library does it too).

---

← [States](states.md) · [Contents](index.md) · [Songs in four parts](parts.md) →
