[New ideas](index.md) › 15. Repeats and shared passages: the chord options elsewhere

# 15. Repeats and shared passages: the chord options elsewhere

> **Status: the Song panel's part (15.3) built as [M33](../gui-plan/m33.md)** (2026-12-18; spiked);
> the rest an idea (2026-12-18, after [M32](../gui-plan/m32.md)), not spiked. The part between
> two songs rests on the cross-recurrence spike of [§12.3.5](dynamical-systems.md#1235-cross-recurrence-of-two-songs),
> which found every version of a piece first but did not try the options below.

## 15.1 The Idea

M32 made the portrait's chords tunable. A chord is a passage of a song that comes back later, and
it is read from the song's recurrence plot, the matrix $`\mathbf{R}`$ of the pairs of beats that
sound alike. Before M32 the rule that found them was fixed, and it lost most of the repeats of a
song that holds its chords (*Nightfall*: 32 % of the beats in chords, against 71 % at the new
defaults). The rule is now five steps, each with an option the user can change
([How it works: Parts and repeats](../how-it-works/portraits.md#parts-and-repeats)):

1. **Threshold**: $`\mathbf{R}`$ at a chosen share of the pairs of beats (5 % by default), with the
   pairs closer than 4 beats in time left out (the Theiler window).
2. **Held sounds**: the cells of a sound that is simply held dropped, as *blocks* (the rule of REP),
   as *stays* (a block that reaches the Theiler band, the default), or kept.
3. **Bridge gaps**: along each diagonal, gaps of at most a few beats (1 by default) filled, so that
   one changed beat does not break a repeat.
4. **Lines and returns**: runs of at least **Shortest line** beats (4) along the diagonals, each cut
   into consecutive returns, those of at least **Shortest chord** beats (8) kept; optionally only
   those whose lag is near the song's repeat period (**Each repeat to the next**).
5. **Merge and cap**: overlapping returns merged into bands, the **Most** longest kept (40).

A spike of real against shuffled songs chose the defaults (M32): at them, the median song has 55 %
of its beats in chords and its shuffled version almost none (0.00, 0.03 at the 90th percentile),
while bridging gaps of 2 beats or more begins to invent repeats in shuffled songs.

Other tools of the program also look for passages that sound alike: within a song, between two
songs, and anywhere in the library. Do the same options carry over to them? They carry over
directly where a tool reads diagonals out of a recurrence plot, in part where it works another way,
and not at all where its results are stored and compared across the library.

## 15.2 The Tools That Find Similar Passages

| Tool | Where | What it compares | How it decides | The chord options |
|---|---|---|---|---|
| Recurrence plot, longest return | Song panel | every beat of a song with every other | $`\mathbf{R}`$ at 5 %, lines of 4 beats off the blocks | **directly**: the same matrix (15.3) |
| Compare two songs | Across songs | every beat of A with every beat of B (pooled beyond 1 500 beats) | cosine cross-similarity, then the cheapest path through it (DTW) | **through a cross-recurrence plot**, which replaces no part of it (15.4) |
| Similar passages | Across songs | a 4-beat window with every 4-beat window of the library | the nearest windows by Euclidean distance, in the space's first 12 components | **in part**: length, held sounds, extent, gaps (15.5) |
| Labelled structure, *Repetition* | Song panel, Map, Statistics | each beat's nearest beats; 16-beat stretches | spectral clustering of a sharpened recurrence matrix; a threshold of half the typical distance | **no**: computed when a space is fitted, stored, compared across songs (15.6) |

## 15.3 Within a Song: the Recurrence Plot

The Song panel's recurrence view draws the same matrix the chords come from: the same 5 %
threshold, the same 4-beat Theiler window and 4-beat lines
([How it works: Recurrence plots](../how-it-works/inside-one-song.md#recurrence-plots)). Its
**longest return** counts each run of a diagonal at lag $`\tau`$ only up to its lag,
$`\min(\text{run}, \tau)`$, which is exactly how step 4 cuts a run into consecutive returns; but it
counts only the points of REP, off the blocks and with no gaps, the rule that lost *Nightfall*'s
repeats. With the chord options the panel could:

- **outline the returns** the portrait draws as chords, so that one sees which diagonals became
  which bands, and which were dropped as held sounds;
- **find the longest return under the options**: the longest of the returns of step 4, with stays
  dropped and gaps bridged, longer and truer in songs that hold their chords;
- **share one set of options with the portrait**, opened from either, so that the two views of one
  song always agree. The form (`gui/chord_options.py`) and its remembered settings would move from
  the portrait to a shared place, and the song's distances, which both compute, would be kept once.

What must not follow the options is the panel's line of measures: *Repeats* (REP), *Stays* (LAM),
*Repeat length* ($`L`$) and the repeat period are also song statistics, compared across songs in the
Statistics panel and quoted with their library percentiles in How it works. They keep their fixed
parameters, and the line would say which of its items follow the options.

**Spike** (M33; the development PC's library, every fifth song, 107, read only). Under the chord
options' defaults the longest return grows from 13 beats at the median song to 32 (longer in 97 % of
songs; The Black Keys' *Run Right Back* from 13 to 144), and the returns cover 68 % of a song's beats
against 18 %. In the context space *all context ±8* the old rule finds none, the options' *stays*
find returns covering 43 %, but only 14 % of them match one of the source space's repeats: a
context space's returns are sections of similar state mixtures coming back, not passages played
again ([M33](../gui-plan/m33.md) leaves the Song panel's choice there open).

The cost is small: the distances are computed when the song is focused, and finding the returns
took 8 ms for the median song and 98 ms for the longest (1 524 beats) on one core of the reference
processor (M32). Of the three, this is the cheapest and the most coherent.

## 15.4 Between Two Songs: Shared Passages

*Compare two songs* shows how alike every moment of A is to every moment of B, then follows the
cheapest path through that matrix (DTW). This answers "how does B unfold against A as a whole", not
"which passages do they share": §12.3.5 found that the alignment cost does not find versions of one
piece, since a path must cross both songs whole and dilutes a few shared bars. The same five steps
applied to a **cross-recurrence plot**, with A's beats against B's,

```math
R^{AB}_{ij} = 1 \iff \mathbf{a}_i \text{ and } \mathbf{b}_j \text{ are near},
```

read its diagonals as **shared passages**: a borrowed riff, a sample, a chorus quoted in a cover, two
takes of one tune. §12.3.5 measured their extent as **cover** (the share of each song's beats on a
diagonal of 8 beats or more) and found every version first in the *all* space.

**The options between songs.**

| Option | Within a song | Between two songs |
|---|---|---|
| Threshold | the share of the pairs of beats that recur | the share $`\kappa`$ of each song's beats among which the other's mutual nearest neighbours are sought (Serrà, Serra & Andrzejak 2009; §12.3.5 used 5 %): a fixed share would make a quiet song near everything in a loud one, or near nothing |
| Theiler window | 4 beats | none: $`i`$ and $`j`$ belong to different songs |
| Held sounds | blocks or stays of the song's own plot | to be designed: a held sound in A against one in B makes a block with no Theiler band to reach. The natural rule marks each song's held beats from its own plot (its stays) and drops the cells where both beats are held, or where either is |
| Bridge gaps | along the diagonals | the same |
| Shortest line, shortest chord | 4 and 8 beats | the same; cover's 8 beats is the shortest chord |
| Each repeat to the next | lags near the repeat period | no meaning (no lag between two songs). A choice in its place: passages **in place** (near the alignment path) or **moved** (far from it) |
| Most | the longest bands | the same |

**Questions for a spike.**

- **Beats, not pooled segments.** Today the cross-similarity is pooled to at most 1 500 rows per
  song (`similarity.pool`), which merges beats of long recordings; cross-recurrence needs beats.
  Songs are measured whole up to 5 000 beats (as `song_rqa`); a pair of 1 500-beat songs is a
  2.25-million-cell matrix.
- **Swing and the delay embedding.** With each beat alone, two takes of a swung tune gave a dotted
  grid instead of diagonals, and stacking each beat with the next three ($`d = 4`$) cured it
  (§12.3.5). The embedding is itself a kind of shortest line, so the spike should see whether
  bridged gaps on single beats do as well, or whether the two combine.
- **Double and half tempo.** If the beat tracker hears one song at twice the tempo of the other, a
  shared passage takes twice as many beats in it and its line has slope 2 or ½, which the diagonal
  runs do not follow. Either the faster song's beats are pooled in pairs when the songs' tempo ratio
  is near 2 (folded as the walks fold tempo ratios), or lines of slopes ½, 1 and 2 are sought, as
  Müller & Kurth (2006) smooth a similarity matrix along several tempo directions.
- **A null model.** M32's check was each song against itself shuffled. Between songs, B shuffled
  beat by beat (and A against an unrelated song of another artist) says what each setting invents;
  §12.3.5's numbers are the baseline (cover's median over all pairs 0.02, its 99th percentile 0.17).
- **What to measure.** The versions' mean reciprocal rank and the control pair, as in §12.3.5, with
  stays dropped and gaps bridged; the shuffled cover at each setting; the same-artist AUC, to check
  that the options still find shared material rather than shared style; the cost of a pair (0.07–0.08
  s of one core in §12.3.5) and of one song against the library.

**Where it would show.** In *Compare two songs*, a choice between the cross-similarity image and the
cross-recurrence plot, the shared passages outlined over either and listed ("16 beats of A at 1:20
are B at 2:05"), each playable as an A/B pair on the decks. In *Across songs*, the search "Shares
passages with" that §12.4 left for later: one song against 160 takes about 13 s of one core, so it
is a background job with progress, and against 2 000 songs about 2.5 minutes. Further off, chords
between two portraits drawn side by side, from one song's wedges to the other's; the portraits do stand
[side by side](../how-it-works/portraits.md#songs-side-by-side) now ([M50](../gui-plan/m50.md)).

## 15.5 Anywhere in the Library: Similar Passages

*Similar passages* works another way: each window of 4 consecutive beats is a point (its 4 beats'
first 12 components, concatenated), and the matches are its nearest neighbours in the whole library
([How it works: Similar passages](../how-it-works/across-songs.md#similar-passages)). There is no
threshold, since neighbours are ranked, not cut, and no diagonal to read. Four ideas still carry
over.

- **Passage length**, like *Shortest chord*: windows of 4 to 32 beats instead of the fixed 4, for
  matches at the scale of a phrase rather than a bar. The index holds $`12\,c`$ numbers for each of
  the library's $`N`$ beats, for a window of $`c`$ beats: in float32, about $`4.8\,c`$ MB for every
  100 000 beats, so 77 MB at 16 beats and 154 MB at 32. The search is already brute force
  (scikit-learn chooses it beyond 15 dimensions, and today's windows have 48), exact, and its time
  grows with the window: at 16 beats, about 17 million multiply-adds a query over the reference
  library's 88 513 beats, tens of milliseconds. To keep memory down, a long window could use fewer
  components per beat, or average its beats in pairs.
- **Held sounds**: an option to leave out windows that are a single held sound (every beat of the
  window in one of its song's stays, from the song's own plot), so that drones do not match drones.
  The stays of every song would be computed once per space, like the form measures.
- **How long a match lasts**: from each match, follow the diagonal of the two songs'
  cross-recurrence (15.4) forward and backward, with gap bridging, and report "matches for 24 beats"
  rather than a single point; the list could then be ordered by extent as well as by distance. Only
  the cells near the match are needed, so it costs little per match.
- **Gaps**: re-rank the nearest candidates by a distance that leaves out the window's worst beat,
  $`\sum_{r} \lVert \mathbf{x}_{i+r} - \mathbf{y}_{j+r} \rVert^2 - \max_r \lVert \mathbf{x}_{i+r} - \mathbf{y}_{j+r} \rVert^2`$,
  the counterpart of bridging a one-beat gap. Only the candidates already fetched are re-ranked, so
  the index does not change.

The length and the held sounds change what is indexed, and so need a spike of their own; the extent
of a match is best tried with 15.4, whose cross-recurrence it uses.

## 15.6 What Stays Fixed

- **The library statistics.** REP, LAM, $`L`$ and the repeat period are compared across songs, and
  their library percentiles are quoted in How it works; the tapestry's *Try* and the chords' **Lag**
  take the repeat period as M28 measures it, at 5 % without options.
- **The labelled structure and the *Repetition* measure.** They use another recurrence (each beat's
  nearest beats, sharpened along the diagonals), are computed once when a space is fitted and stored
  with it, and feed the Map and the statistics. Tuning them would mean re-fitting spaces, and two
  songs would no longer be measured alike.

## 15.7 Assessment

| Proposal | Verdict | Why |
|---|---|---|
| The Song panel's recurrence plot with the chord options: returns outlined, the longest return under the options, one set of options with the portrait | **Do**, as a small milestone | The same matrix and detection; milliseconds; the two views of a song agree. The measures in its line stay fixed |
| Shared passages between two songs: cross-recurrence with the options, in *Compare two songs* and a "Shares passages with" search | **Spike first** | The most interesting new question and the most reuse; §12.3.5 found versions with it. Open: held sounds between songs, double tempo, the delay embedding against gap bridging, a null model between songs |
| Similar passages: how long a match lasts, and a distance without the worst beat | **With the spike above** | The extent needs the cross-recurrence of 15.4; the trimmed distance re-ranks candidates already fetched |
| Similar passages: windows of 4–32 beats, held windows left out | **Later**, after the spike | They change the index (memory grows with the length) and need each song's stays per space |
| The labelled structure and *Repetition* with the options | **No** | Stored with the space and compared across songs; tuning them means re-fitting |
| The library statistics (REP, LAM, $`L`$, the repeat period) with the options | **No** | Compared across songs and with the documented percentiles |

The order proposed: the Song panel first, as it shares the portrait's code and options; then a
spike of cross-recurrence between songs with the options, folding in the extent of a passage match
and the trimmed distance; then a decision on longer windows for *Similar passages* from its numbers.

---

← [14. Seeing a song: portraits and other pictures](portraits.md) · [Contents](index.md) · [16. Tuning walks: the options as an optimisation](walk-tuning.md) →
