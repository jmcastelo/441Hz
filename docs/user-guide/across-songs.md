[User guide](index.md) › Across songs

# Across songs

Three tabs, for comparing across the library.

## Similar passages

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
  [Saving](saving-and-shortcuts.md#saving-images-and-playlists)).

**By chords**, in the first list, looks for the passages that go through the **same chords** instead, in any key and whatever they sound like. It searches among the songs of the current space whose chords are known: those that *Music › [Hear the chords…](chords.md)*
has listened to, which gives the better matches, and those [separated into parts](parts.md). A passage is then 16 beats.

- Above the list: the chords of the source, and how many other songs have them, with an **agreement** of 60 % or more. Many: a common turn. None: a rare one, or one that was not read well.
- **Agreement** is how likely both have the same chord at a beat, every chord counting the same. Below 60 % a match is grey: some of its chords are the same, not the sequence.
- **Key** is how many semitones higher or lower the match is, **Chords** what it plays, moved to the key of the source so that both can be compared at a glance.
- Where the source stays on one chord there is nothing to look for, and the caption says so.
- **A/B** is the way to listen: the tempo and the key change, the sequence should not
  ([how it works](../how-it-works/across-songs.md#the-same-chords)).

## Compare two songs

Choose songs **A** and **B**: type part of a name in either list (see [long lists](window.md#the-window)),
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
- The caption gives the alignment cost: how closely the path fits, relative to the typical
  distance between the two songs. Most pairs score between about 0.65 and 0.95, whether or not
  they are by the same artist. It is not a test of shared passages: only a near copy (a reprise)
  scores clearly lower, while alternate takes of one tune score like unrelated songs. Shared
  passages show in the matrix itself, as diagonal stripes.

## Similar songs

Songs that use the same sound states as the focused song (or the first checked one), in about the
same proportions, whatever their order or tempo. *Similarity* is 100 % for identical usage. **Show**
sets how many (default 20).

**Play** (or double-click) plays a song while keeping the list; **Show both in 3D** makes the two
songs the checked ones; **Compare the two songs** opens them in *Compare two songs*; **Save playlist…** saves the
list.

---

← [Side by side](side-by-side.md) · [Contents](index.md) · [States](states.md) →
