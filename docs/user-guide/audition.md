[User guide](index.md) › Audition

# Audition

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

---

← [Meters](meters.md) · [Contents](index.md) · [Shadow](shadow.md) →
