[How it works](index.md) › Walks

# Walks

A walk (`walk.py`) is a list of **pieces**, each a run of consecutive beats of one song, played one
after another on the walk's own timeline; between two pieces the walk **jumps**. Pieces are the
shadow's pieces ([the shadow voice](shadow-voice.md)), so the same code decodes, stretches, crossfades and mixes them, live or
offline; the walk's own clock is the master (there is no song to follow).

**Judging a jump.** After a cut at beat q, a candidate beat c (of another song, or elsewhere in the
same one) is scored as a weighted mean of distances in the space's full coordinates:

- **look ahead** (a beats): the beats that would have come next in the song being left (q+1 …
  q+a) against c and its next beats, beat by beat;
- **look back** (b beats): the last beats played (across pieces and songs) against the beats
  preceding c in its own song, as the shadow's junction.

Each beat further from the cut weighs 0.75 times less. Candidates are found by the window search of
[the shadow voice](shadow-voice.md) on the whole context around the cut (the b beats before it and the a after it, as one window),
60 per cut, then scored exactly. The score is the **junction** the strip shows.

**Pieces.** *Fixed*: a cut every N beats. *Adaptive*: every cut between *min* and *max* beats from
the piece's start is judged, and the walk cuts where the best jump is best. With a **threshold**
(a share s), a window whose best jump is not within the best s of the windows this walk has seen so
far (a quantile of its own history, after its first 8 windows) lets the piece carry on into the
next window, for at most 8 windows. The threshold calibrates itself on the walk because jumps
judged after other jumps (the look back spanning several songs) score worse than jumps sampled from
songs as they are. **Variety** picks among the best k jumps as in [the shadow voice](shadow-voice.md), seeded.

**Guard rails.** No beat is played twice; a piece ends at its song's end, before silence or before
a beat already played; a song is not jumped to within the last *no repeats* pieces (the song
playing counts, so repeats of a chorus, which would join too well, are not used); *other songs
only* also excludes other versions (titles compared without "(Live)", "- Remastered" and the like).
With nowhere new to go, recent songs are allowed again.

**Sound.** Each piece is brought to the loudness of the walk's first 8 audible beats, within ±12 dB.
*Stretch*: a piece of n beats lasting L seconds is stretched by r = beat × n / L, folded by
factors of two into [1/√2, √2] (a song felt at double tempo keeps its feel), unless |r − 1| < 0.001.

**Endless walks.** A walk keeps its state (beats played, the last 64 beats, recent songs, its random
generator, where the next piece starts), so it is planned in 30-second chunks in a background
thread, more whenever less than 20 s is planned ahead of where it plays; a walk planned in chunks
is the same walk as one planned at once. Planning a minute takes 0.1–0.3 s.

**Keeping.** A re-roll or a removal rebuilds the walk from the pieces kept (re-timed from 0, their
beats marked played, their songs recent), then picks the jump after the last one again, with a
seed of its own and never to a beat already tried there. A **recipe** is JSON: the options, the
space and pool, and per piece its song (id, file path and label), start, length, stretched length,
gain, junction and beats; loading finds each song by id, or by path when the id no longer matches,
and its beats again in the space.

**The groove.** Jumps (and the shadow's matches) are judged on the space's coordinates with the
**percussive block** appended (`matching.groove_coords`): the groove, the percussive timbre,
loudness, share and activity of each beat (23 numbers, kept with the space), each standardised on
the audible beats, the block scaled so its total variance is a share of the coordinates' (the
**Groove** option, 25 % by default; off: the coordinates alone). In the M21 spike (the "all" space,
which explains only R² 0.10 of the groove), jumps changed the groove by 1.57 (Drift) to 1.87
(Patchwork), against 1.41 from one 4 beats to the next within a song; at 25 % by 1.22 and 1.56,
for 6–8 % more distance in the sound alone.

**Steering.** Each costs, for every candidate, between 0 and its strength (0–1) times the cut's
median candidate score, added before the cut and the jump are chosen (the junction shown stays
the plain one):

- **momentum**: (1 − cos θ) / 2, with θ the angle between the walk's heading (the previous piece's
  mean place → the playing piece's) and the step to the mean of the candidate's next four beats;
- **anchor**: the distance from those beats to the nearest anchor beat (up to 256 kept), over a
  typical beat's distance (the median over 512 beats of the space), clipped to 0–2 and halved;
  plus the **tether**: how much worse than usual the way back to the anchor is from where the
  candidate lands (the map's `reach`, below), (back − median) / 0.5, clipped to 0–1.
- **palette**: once the walk has played the palette's size in sound states (counted on every
  audible beat played, not only the look back; by default the median number of states the space's
  songs play), the share of the candidate's next eight beats (within its song) whose
  states it has not played; 0 before that.

Drift from *Here Comes Your Man*, 90–120 s, three seeds: anchor 100 % brings the median distance to
the starting song from 1.14 to 0.84, and the share of pieces in hard-to-return places from 12 % to
0 %, with no worse junctions; momentum 100 % takes the net travel from 1.40 to 1.74.
In the M21 spike (five presets, 60 s), palette 100 % cut the states a walk uses from 17–33 to
11–14, for a small rise in the junctions.

**The map of joins** (`walk_map.py`). Songs are cut into regions of 16 beats. From cuts every 8
beats, the 60 best jumps each (scored as the walk scores them, with the cut's own song as its
history) give edges between regions; the best per pair of regions is kept (about 700 000 for 316
songs). Nodes come in two layers, *landed* and *may leave*: a walk plays on from a region into the
next ones of its song and leaves only after it has landed. **reach(goal)**: for 60 caps (quantiles
of the edges' scores up to their median), one breadth-first search backwards from the goal over
the edges within the cap; each region gets the lowest cap from which the goal is reachable after
landing there: the best possible worst junction on the way. It is optimistic (a route may wait in
a song for as long as it likes), so it guides and never decides. In this library every region is
2–4 good jumps from any song, and most return to a song with the same worst junction (the entry
into that song): the map says little about direction, which is why momentum does not use it, but it
does flag the 10–25 % of places from which getting back is much worse.

**Journeys.** The goals are sets of beats: a song's audible beats, or a waypoint's ±16 beats in
its song. The route to the next goal is searched with the walk's own pieces (a Collage journey
jumps every beat):

- at each jump, the 16 most promising routes go on, ordered by max(their worst junction so far,
  the map's value where they land) + 0.004 per second they take; each tries the 4 best songs to
  jump to (from up to 8 cuts of its piece's window);
- the jump into the goal is scored exactly from every cut of every route at once (all goal beats,
  distances by `cdist`, the same scores as one cut at a time), and may wait up to 3 windows of a
  piece for its best moment;
- a route costs its worst junction + 0.004 per second (about 0.03 per 16 beats); the search stops
  when routes 30 s longer than when it last improved find nothing better; variety picks among the
  best routes found.

The walk then plays the route's cuts and ends 32 beats into the last goal; a goal with no route is
given up. Worst junction from *Here Comes Your Man* to *Tiger Rag* (a solo piano piece), Drift: straight
there 2.7; with a first search that tried only a few songs between, 2.08 (Collage) to 2.45 (DJ);
with the map, 1.53 (Collage, 46 one-beat pieces) to 1.76 (DJ). Planning a journey takes
0.2–2.6 s.

Two other routings were tried and left: an exact shortest path over a graph of *songs* (the best
junction between each pair) promised much better routes than could be walked, because it did not
know where in a song the walk lands and can leave; exact routes over the *regions* were walked as
predicted but waited minutes in some songs, whatever the walk's pieces.

**A natural start and end.** A walk from a song's *beginning* plays its first piece from the song's
first beat (beats cover each song from 0 s to the end of its audio), its quiet lead-in included; the
cut is chosen on the audible beats as usual. An **ending** (`Ending`) is a song's last 32 audible
beats: from 30 s before the walk's length (at once if endless) it is the journey's last goal (after
any waypoints left; reaching a waypoint does not end the walk then), and the piece landing in it
plays to the song's last beat, fade and trailing silence included. Its gain is set on its first
8 audible beats, so the fade is not lifted. In the M21 spike (16 pairs of songs, 60 s free first)
every ending was reached: the way there took 33 s (Drift) or 51 s (DJ), its worst junction 1.39 or
1.57, planned in 1–2 s, landing 18–26 beats before the song's end.

**Song walks** (`song.py`). A walk with a **form**: slots of parts (letters) and `x`, "the earlier
part that joins best" (`A32 B32 x x C24 x x x`; a length in beats and a tempo after a letter). A
part's first time is the walk going on for its length; after, it replays that stretch exactly,
except the cut before it and its landing: the cut among the last 16 beats of the part just played
(at least 8 beats, or half, of it kept), the landing among the returning part's first 12 beats (or
2 before), the pair with the best junction (scored as walks score jumps), each beat cut from the
parts costing 1 % more. In `x` slots no part comes three times running; a return worse than 1.4 ×
the walk's own jumps (median) brings the next part of the form instead, and that part's own slot
becomes an `x`. A part with a tempo is stretched to it piece by piece (a gradual one moves in tempo
over the part), ratios folded by 2 as walks fold them. The palette counts the states of the whole
song walk, and in later parts a tenth of its cost applies before its size is reached, so parts share
sounds about as a song's do (on the library: 26–29 % of a part's time in states no other part uses,
24 % in songs; 31–33 % without it). From a song's beginning, its opening up to its first section
boundary ([labelled structure](inside-one-song.md), at most 32 beats) is an **intro**, played once; the end is an **outro** (the journey
to an ending, above) or a fade-out of the last 8 beats (each piece carries the fade's progress at
its start and end; the sound is scaled by (1 − progress)²). A form can also come from a song's own
structure ([labelled structure](inside-one-song.md): its labels in order, parts clipped to 12–64 beats). Re-rolling a part keeps
everything before its first time, walks it anew and plans every later return again.

---

← [The shadow voice](shadow-voice.md) · [Contents](index.md) · [Storage, caching and cost](storage-and-cost.md) →
