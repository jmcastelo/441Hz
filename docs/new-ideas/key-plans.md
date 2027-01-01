[New ideas](index.md) › 11. Key plans and returns in song walks

# 11. Key plans and returns in song walks

> **Status: parked** (spiked on 2026-12-15, after M26; not planned). The measurements below are
> kept so that the work can be resumed without spiking again. What stopped it is in
> [11.6](#116-why-it-is-parked). For walks that mix parts, keys at chosen moments and sections that
> come back were tried anew ([13.22](instruments.md#1322-spike-walks-one-can-shape)) and are **built**
> ([M57](../gui-plan/m57.md)).

## 11.1 The Idea

A song walk ([How it works: Song walks](../how-it-works/walks.md#song-walks)) gives a walk a form:
parts that come back, a few sounds, a steady groove. Two things a song also has are missing.

- **A key plan.** A song has a home key; its parts stay there or move to a neighbouring key (the
  bridge on the dominant or the subdominant) and come home, and a last chorus is sometimes lifted a
  tone or a semitone. Since M26 a walk can [hold its key](../how-it-works/walks.md#holding-the-key):
  its pieces end before their key changes, and each jump moves at most one step round the circle of
  fifths. Over a song walk, though, those steps add up: nothing says where home is.
- **Parts that sound like parts.** A part's later times replay its first time exactly. But a
  32-beat part made of Drift pieces is about six passages from six songs, so the ear has no one
  thing to recognise when it comes back.

The idea: give each part a **target place** on the circle of fifths relative to a home, walk its
first time there, and make its returns recognisable, or varied, or new.

## 11.2 What Songs Do

Measured with M26's key track (`analysis/keys.py`: each beat's place $`k_t`$ on the circle of
fifths, a major key with its relative minor, and its clarity $`c_t`$) and the parts stored with each
space (`analysis.structure`), on the library on the development PC (535 songs, 302 212 beats; 486
songs with at least two sections of 8 clear beats, 3 911 sections). A section's place is the most
common place among its clear beats, and its offset from the song's home (the most common place
over the song) is counted in steps, $`+1`$ a fifth up (towards the dominant), $`-1`$ a fifth down:

| | Home | +1 | −1 | ±2 | ±3 |
|---|---|---|---|---|---|
| All sections | 63 % | 12 % | 9 % | 6 % | 6 % |
| First section | 67 % | 7 % | 8 % | 5 % | 8 % |
| Last section | 64 % | 6 % | 7 % | 7 % | 8 % |
| A new part's first time, against the first part's | 44 % | 16 % | 11 % | 9 % | 11 % |

A song's sections lie in one place for 19 % of songs, two for 38 %, three for 25 %, four for 13 %.
The typical plan is thus *everything at home, perhaps one part a fifth away*. Moves of three steps
are mostly switches between major and minor on one tonic (C major and C minor lie three places
apart). A part coming back in another place than its first time was counted 1 062 times, but most
of it is the jitter of a section's most common place (562 times by one step); a tone up (+2) 76
times and a semitone up (−5) 19 times: lifts are rare in this library, and on a walk they would need
the returning part in another key.

**Cadences.** A cadence in the bass was taken as a clear beat whose bass (`pitch.bass_classes`,
its strongest pitch class at a share of at least 0.12) is on a tonic of its place (the major key's
or the relative minor's), with that tonic's dominant in the bass within the four beats before. They
are common (10 728 beats, 4.5 a minute, 3.6 % of audible beats; in 71 % of songs at least four),
but no more so at the ends of sections (3.7 % of the last four beats of a section and the next's
first) than anywhere: V → I in the bass marks harmony going back and forth, not the end of a
phrase, and gives a song walk nothing to aim for. (M26's spike found section boundaries harmonically
weak too: the key on either side the same 41 % of the time against 51 % at random.)

**Song walks as they are** (30 walks of *A B A B C B*, Drift, palette 100 %): parts B and C sit in
A's place 9 % of the time with the key off and 28 % with it held, since each jump may move a step;
within a part's first time, the place of its last quarter is within a step of its first quarter's
39 % of the time with the key off, 75 % held.

## 11.3 Key Plans

**Targets.** With home $`h`$ (the place of the walk's first beat) and a part $`P`$'s offset
$`\delta_P`$ (from the form: $`A = 0`$, $`B = 0`$, $`C = +1`$ in the spikes), its first time is
walked with the target $`t_P = (h + \delta_P) \bmod 12`$. With $`d(i,j)`$ the steps between two
places, $`\tau`$ a tolerance, $`s`$ the piece's first beat, $`c`$ a candidate landing and $`m`$ the
shortest piece:

- a piece ends before the first clear beat $`u`$ with $`d(k_u, t_P) > \tau`$ (as well as by M26's
  hold);
- a landing costs, in units of the cut's median candidate score as M26's key cost,

```math
C(c) = \max\bigl(d(t_P, k_c) - \tau,\ 0\bigr)\, c_c + \max\bigl(d(k_s, k_c) - 1,\ 0\bigr)\, c_c + u\,(1 - \bar c_c) + \frac{\max(m - h_c,\ 0)}{m},
```

where $`\bar c_c`$ is the mean clarity of the candidate's next $`m`$ beats, $`h_c`$ its hold, and
$`u`$ the cost of landing where no key is clear.

**The loophole.** Without $`u`$, a passage with no clear key costs nothing, and a strict target
($`\tau = 0`$) drives the walk into such passages: 72 % of its beats were unclear, against 42 % of
the library's audible beats (Purcell's walk left Purcell after one piece for Indian chant and jazz
with no clear key). With $`u = 1`$ the share falls to 25 %. (M26's held key, with no target, drifts
there a little too: 40 % against 32 % with the key off.)

**Results** (the same 30 song walks; *on plan*: the part's most common clear place is its target):

| | Parts on plan | Within a step | Junction | Worst return | Piece beats | Unclear beats |
|---|---|---|---|---|---|---|
| key off | 22 % | 45 % | 1.22 | 2.12 | 7 | 32 % |
| held (M26) | 23 % | 55 % | 1.25 | 2.20 | 6 | 40 % |
| target, $`\tau = 1`$ | 45 % | 100 % | 1.28 | 1.97 | 6 | 49 % |
| target, $`\tau = 0`$ | 100 % | 100 % | 1.33 | 2.24 | 5 | 72 % |
| target, $`\tau = 0`$, $`u = 1`$ | 100 % | 100 % | 1.35 | 2.04 | 4 | 25 % |
| target, $`\tau = 1`$, $`u = 1`$ | 42 % | 100 % | 1.31 | 2.08 | 6 | 18 % |

A strict target is reached every time, for junctions about 8 % worse than M26's held key, but it
shortens pieces: a dominant chord is a clear beat a step off the target, so pieces stop there.

**A key at the scale of a section.** The same key track with evidence over 32 beats instead of 8
(and clarity over 32) changes 8.8 times a song instead of 26.3, is clear on 65 % of beats, and
agrees with the beat-level place on 81 % of the beats clear in both. Requiring this slow place to
equal the target, while the beat-level place may move a step ($`\tau = 1`$, chords), puts 93–100 %
of parts on plan with pieces of 16–32 beats (below).

## 11.4 Returns

Three ways for a part's later times, each with the strict key plan (30 song walks; *distance*: the
mean distance beat by beat between a later time and the part's first time, aligned from the end;
two random beats lie 3.17 apart):

| Returns | Distance to the first time | Same sound state, beat by beat | Junction | On plan | Last B a tone up |
|---|---|---|---|---|---|
| **copies** (as built) | 0.00 | 98 % | 1.34 | 100 % | needs pitch shifting |
| **shadows** | 1.24 | 45 % | 1.43 | 99 % | 75 % |
| **anew** | 2.31 | 8 % (39 % of its sounds in the first time) | 1.33 | 100 % | 100 % |

- **Shadows**: the return's first piece is kept (it is recognised at once and joins as now); the
  rest follows the first time block by block, as the [shadow voice](../how-it-works/shadow-voice.md)
  follows a song: blocks of up to 4 beats within the first time's pieces, each matched by
  `Corpus.candidates` to aligned passages of beats not played yet, scored
  $`0.5 \cdot \text{closeness} + 0.5 \cdot \text{join}`$ (look back 4 beats), plus the key cost of the
  return's target, with variety 3; a continuation of the previous passage is allowed for up to 16
  beats. A return then lies about as near its first time as a good jump lies to what it continues,
  and a third time with its own target can sit a fifth up (reached 93 % of the time) or a tone up
  (75 %) without pitch shifting, the shadow finding similar passages in that key.
- **Anew**: every time of a part walked as its first time was (in the spike, the form's repeated
  slots relabelled as new parts keeping their letter's target: *A B A B C B* walked as *A B D E C
  F*). It joins best and always reaches a lifted target, but a later time is as unlike its first as
  any two parts of the walk; what ties them is the key plan, the lengths and the palette's shared
  sounds.

## 11.5 Part Identity and Piece Length

What a part is made of, first times only (30 song walks of 32-beat parts, palette 100 %):

| Pieces | Key | Pieces a part | Songs a part | Longest piece's share | Junction | On plan |
|---|---|---|---|---|---|---|
| Drift (4–16 beats) | target, $`\tau = 0`$ | 6 | 6 | 38 % | 1.35 | 100 % |
| 16–32 beats | off | 2 | 2 | 72 % | 1.29 | 31 % |
| 16–32 beats | target, $`\tau = 1`$ | 2 | 2 | 66 % | 1.41 | 44 % |
| 16–32 beats | target, $`\tau = 0`$ | 3 | 3 | 59 % | 1.46 | 100 % |
| 16–32 beats | slow place on target, $`\tau = 1`$, $`u = 1`$ | 3 | – | 62 % | 1.48 | 99 % (slow: 100 %) |
| DJ (16–64 beats) | target, $`\tau = 0`$ | 4 | 4 | 56 % | 1.70 | 100 % |
| fixed, 32 beats (one per part) | off | 1 | 1 | 100 % | 1.47 | 41 % |

With pieces of 16–32 beats and the key off, a part is two passages and its junctions are no worse
than Drift's; a key plan costs a third passage and about 15 % in the junctions. Renders with copied
returns showed parts of one or two passages (Hiromi's A: 32 beats of one song), and also a flaw to
fix: the key plan leaves scraps of 1–3 beats at a part's edges (a piece cut short by a clear beat
off the target), which a rule never to cut a piece below *Min* for the key's sake would remove.

## 11.6 Why It Is Parked

By ear the choice did not settle: **longer pieces** give a part an identity but bring along the
variation of the songs they come from, and **shorter pieces** keep to the form but sound like a
collage, so that a part, and its return, is hard to recognise as a whole. Which side is better
depends on the music and on taste, and no one setting was found to serve both.

> **Assessment** (if resumed): what is solid whatever the piece length:
> - **key plans per part**, judged on the section-scale key track (evidence over 32 beats) with the
>   beat-level track allowed a step, plus the cost $`u`$ for unclear landings; default offsets from
>   11.2 (home, home, a fifth up or down for a third part), editable in the form (for instance
>   `C32^+1`);
> - **returns**: a choice of *Copy* (as built) or *Anew*; *Shadow* as a middle ground that did not
>   clearly win by ear;
> - no piece shorter than *Min* because of the key;
> - piece length left to the presets (Drift's collage, DJ's long passages), perhaps with a preset of
>   16–32-beat pieces for whole parts.
>
> Not worth pursuing: cadences from the bass (11.2). Later, separately: a lifted last chorus by
> pitch-shifting the copied part a tone or a semitone (the copy keeps its identity; a shadow reaches
> a tone up only 75 % of the time), and M26's held key in free walks with a mild cost $`u`$.
>
> The spikes (scratchpad `m27/`, `spike1.py`–`spike7.py`) patched `Walk._run_end`,
> `Walk._key_cost`, `song._Planner.new_part` and `play_return` from outside the package; all
> numbers above come from them, on 30 song walks from the same random clear beats (seed 4), the
> renders from the same four starts as M26's (*I'm In Love With My Car*, *Magical Mystery Tour*,
> *Spectrum*, *Give sentence with me, O God*; 30 s in).

---

← [10. Beats in a Space of Sound States](beats-in-state-space.md) · [Contents](index.md) · [12. Songs as dynamical systems](dynamical-systems.md) →
