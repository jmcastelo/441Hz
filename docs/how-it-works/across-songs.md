[How it works](index.md) › Across songs and state statistics (§13–14)

# Across songs and state statistics (§13–14)

## 13. Across songs

**Similar passages** (`analysis/neighbors.py`). A passage is **4 consecutive segments**; its
vector is the concatenation of their first **12 components** (48 numbers; fewer for spaces with
fewer components), so a match must agree
on a short sequence, not a single isolated beat. Passages that touch silence are excluded. All
passages of the library are indexed for nearest-neighbour search (Euclidean distance; the index
takes a fraction of a second for a few tens of thousands of passages, a search a few
milliseconds). From the nearest candidates, the list keeps at most *Max per song* matches per
song, merges matches less than 8 s apart in the same song, and excludes the source song unless
*Same song too* is on (then matches must be at least 8 s from the source).

**Cross-similarity and alignment** (`analysis/align.py`). For two songs A and B (each averaged
down to at most 1500 segments if longer), the image is the cosine similarity between every
segment of A and every segment of B. Coordinates are *not* re-centred on the two songs here: they
are already centred on the library, and re-centring would exaggerate the differences between two
similar songs. The **alignment** is a **dynamic time warping** (DTW) path through the matrix of
Euclidean distances: the monotonic path from start to end with the lowest total distance, allowing
either song to linger or rush. If one song has at least **1.8 times** as many segments as the
other, **subsequence DTW** is used: the shorter song may start and end anywhere in the longer
one, which locates a song inside an album-length recording. The reported **alignment cost** is the
mean distance along the path divided by the median distance in the whole matrix. Since the path
is the cheapest one, it is below 1 even for unrelated songs: on the development library (120
random pairs) the median was 0.9, whether or not the songs shared an artist, with 80 % of pairs
between about 0.7 and 1. It therefore flags shared material (clearly lower values), not style. *Jump to aligned* interpolates the path to find the
moment of the other song matching the current one.

**Similar songs** (`analysis/states.py`). Each song's **state histogram** is the fraction of its
non-silent time spent in each state (weighted by segment duration). Songs are compared by the
**Jensen–Shannon distance** between histograms (base 2, from 0 = identical to 1 = no state in
common), and *Similarity* = 1 − distance. It ignores order and tempo: two songs are similar if
they are made of the same sounds in the same proportions.

**Listening side by side** (`audition.py`). Each deck's excerpt (from 2 s before the cue to two
minutes after it) is decoded by ffmpeg to 44.1 kHz stereo and kept as 16-bit samples. A mixer
renders blocks of about 50 ms on demand for the audio device. It runs in its own thread, so a busy
window cannot starve the sound; the device holds 80 ms, which is also how late a switch is heard.
Every deck has an *origin*: the block count at which its offset from the cue was zero. The deck
plays its excerpt at `cue + (now − origin)`, wrapped by its loop. Modes only move origins and gains:

- Switch gives the new deck the old one's origin (same offset from each cue). For aligned decks,
  the origin is set so the new deck resumes at the time the DTW path matches with the old one's.
- Sequence sets a deck's origin when its turn starts.
- Mix leaves them all at zero.

Audio is never resampled to follow an alignment (that would change the pitch). Gains move linearly
over 10 ms (a crossfade on every switch). Loops and the excerpt's end fade over 4 ms against
clicks. The sum passes a soft limiter (unchanged below 0.8, bent smoothly towards 1 above).

*Loudness* of an excerpt is measured over its loop, or the first 30 s from the cue. It is the mean
power of 0.4 s blocks, leaving out blocks below −70 dB and then blocks 10 dB below the average:
EBU R128's gating, without its K-weighting filter. Matching brings every deck to −20 dB, with gains
limited to −24…+12 dB.

*Beat loops* use the song's stored beat segments: the cue snaps to the start of the segment it
falls in, and the loop ends n segments later. *Most typical moment*: the non-silent segment
nearest to the song's mean coordinates in the current space, within the middle 80 % of the song.

## 14. State statistics

`gui/state_info.py`, shown in the State map and the States panel.

- **Share**: fraction of the library's non-silent time in each state.
- **Profile**: for each scalar measure, the mean percentile rank (0 = lowest in the library,
  1 = highest) of the state's segments (shown in the tooltips as "Percentile").
- **Name** (`analysis/state_names.py`): what sets the state apart, in the terms of its own space.
  A state's centre is mapped back through the space's model (PCA, weights, standardisation) to
  the measures the space was built from, and each kind of measure is put into words:
  - *spectral shape*: the mean level, relative to the other states, of five frequency regions
    (below 150 Hz, 150–500 Hz, 500 Hz–2 kHz, 2–5 kHz, above 5 kHz): "deep bass" / "little bass",
    "warm" / "lean", "mid-heavy" / "hollow", "forward" / "mellow", "airy" / "muffled";
  - *timbre*: the same regions, from the spectral envelope the MFCCs describe (they are a cosine
    transform of the log-mel spectrum; c0, the level, is not part of the measure, so the inverse
    transform gives the envelope's shape);
  - *harmony*: the key whose Krumhansl–Kessler profile correlates best with the state's mean
    chroma, if the correlation is at least 0.6 ("around A major"; a state averages many beats, so
    its profile looks like a key more than a chord), and "clear harmony" / "blurred harmony" from
    the ratio of the strongest pitch class to the mean;
  - *pitch*: the state's note distribution (its centre squared back into shares) gives a register
    and a spread: "low register" / "high register", "narrow range" / "wide range";
  - *bass*: how much bass, "light bass" / "heavy bass"; and "bass on E" when the state has at
    least the space's typical amount of bass and one pitch class holds 40 % of it;
  - *scalar measures*: "quiet" / "loud", "dark" / "bright", "tonal" / "noisy", "smooth" /
    "percussive", "steady" / "pulsing", and for the variations "even" / "shifting tone", "even" /
    "shifting texture", "even" / "uneven rhythm", and "low register" / "high register", "narrow
    range" / "wide range" (the same words as from pitch, so the two merge).

  Each description is standardised across the states (weighted by their share of the time), so a
  word means "more than the space's other states". Up to three words at least 0.8 standard
  deviations from the others, strongest first (the key and the bass note, if any, lead); failing any, "rather"
  and the strongest above 0.5; else "middling". Spectral shape and timbre speak of the same
  regions; in a space with both, their scores are averaged into one word. Without the space's
  model file, states are named from the scalar profile instead (above 0.7 → "loud"…, below 0.3 →
  "quiet"…).
- **Stays**: fraction of a state's beats followed by the same state.
- **Moves on to**: counts of changes from one state to another, excluding repeats, silence and
  song boundaries, normalised per row: of the times the state changed, how often it went to each
  other state. This is the transition matrix of the States panel and the links of the State map.
- **State map positions**: the mean display position (under the current axes) of each state's
  segments; node size ∝ √share.
- **Hearing a state**: the start of the longest stretch of that state in a song (for a transition,
  the longest stretch of the first state directly followed by the second, starting 4 s before the
  change).

---

← [12. Inside one song](inside-one-song.md) · [Contents](index.md) · [15. Songs as points](songs-as-points.md) →
