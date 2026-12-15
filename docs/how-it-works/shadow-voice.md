[How it works](index.md) › 16. The shadow voice

# 16. The shadow voice

A song is cut into **blocks** of beats, and each block is matched to an **aligned passage** of
another song: a block of n beats against n consecutive beats, at the mean of the n distances
between corresponding beats, in the chosen space's full coordinates (not the three axes shown).
The whole song is planned at once, in the background, then played or rendered.

**Window search** (`matching.py`). Comparing every block with every passage of the library would
be slow, so candidates are found first. Every window of m consecutive beats is described by the
means of up to four sub-windows (so it keeps its shape over time, coarsely), computed from prefix
sums. One table per window length holds these descriptors for every window that lies inside one
song, in the pool, with at least half its beats audible. Window lengths are rounded down to 1, 2,
3, 4, 6, 8, 12, 16, 24, 32, 48 or 64 beats, so a few tables serve every block length; three are kept
in memory. A brute-force search in float32 (squared distances by matrix products, 16 queries at a
time) returns the nearest 100 windows of each block, searching further when too few come from
usable songs. The candidates are then scored exactly, beat by beat over the block's full length.

**Blocks** (`shadow.py`). *Every N beats*: a fixed grid. *At state changes*: a change of sound
state starts a block once the current one has lasted the minimum (states often change from beat
to beat), and blocks longer than the maximum are split. *Adaptive*: for every beat, the distance of
the best match of the minimum length starting there; from each block's start, the cut goes where
that is lowest between the minimum and the maximum. Silent beats always cut blocks and are never
matched.

**Score.** Each candidate gets *(1 − join) × closeness + join × junction*. The **junction**
compares the beats preceding the candidate in its own song with the last *look back* beats the
shadow played, each beat further back weighing 0.75 times less; a candidate at its song's start is
compared by its first beat with the last beat played. The natural continuation of what was just
played has a junction of 0, so it is always a candidate (unless it has run longer than the
*longest run*). **No repeats** removes candidates from songs picked in the last N blocks
(continuations excepted), first searching wider for other songs, and allowing a repeat only if
nothing else is left. **Variety** picks among the k best scores with probabilities proportional
to exp(−(score − best) / 0.1), from a random generator seeded with the *seed*.

**Fit.** The matched passage spans its own beats, which may be longer or shorter than the block's.
*Cut and fill*: if longer, it is cut at the block's end; if shorter by at least 60 ms, the rest of
the block is matched again (the main beats it covers, against passages of other songs) and filled
with the best. *Free*: the passage plays for the block's length from its start. *Stretch*: the matched beats
are time-stretched to the block's length (librosa's phase vocoder, pitch kept), if that takes no
more than doubling or halving them; otherwise the passage plays free. A stretched piece is
decoded at its own length, crossfade margins included, and stretched as a whole (about 50 ms for a
2-second piece).

**Gain.** Each piece is brought to the loudness of the main block (the mean of the stored per-beat
loudness over its audible beats, minus the passage's), within −24…+12 dB.

**Sound.** Each piece is decoded by ffmpeg with half a crossfade on each side and faded in and
out over it (equal power: the square root of a linear ramp), so consecutive pieces cross-fade
around their cut. A crossfade in beats uses the playing song's median beat. Live, the pieces
sounding within the next 6 s are decoded by three threads; a mixer keeps its own clock in the
song's time and sums the pieces in blocks for the audio device, in its own thread (as the
Audition decks, with 80 ms buffered). A piece not decoded in time is silent until it is, then
fades in over 5 ms, as after a seek. The main song stays on the player, which cannot pan it; the
shadow is panned and passes the soft limiter. The two outputs are not sample-locked: whenever the
shadow's clock (less the 80 ms buffered) and the player's position differ by more than 0.15 s,
the shadow jumps to the player's position. The **balance** b (−1…1) sets linear gains: the shadow
at 10^(−30·|b|/20) for b < 0, the song (through the player's volume) the same way for b > 0, each
off at the end. **Export** renders the same plan offline, the song decoded whole and the shadow
summed as above.

---

← [15. Songs as points](songs-as-points.md) · [Contents](index.md) · [17. Walks](walks.md) →
