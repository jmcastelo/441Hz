[How it works](index.md) › Walks that mix parts

# Walks that mix parts

At a jump of an ordinary [walk](walks.md) everything changes at once: drums, bass, harmony and voice. That is what makes a jump audible, however well its two sides fit. When songs are [separated into parts](parts.md), a jump
need not be one: a bass can play under a guitar it never met, and the drums of the next song can come in while a voice finishes its phrase. DJs do this by hand and call it a *mashup*. Programs that look for songs to combine compare
their beats, their harmony and their loudness (Davies et al. 2014), or learn from separated parts which of them go together (Huang et al. 2021). Here the beats, the bars, the chords and the level of every part are
already known, so what remains is to choose well and to make the pieces fit.

A walk that mixes parts is thus four chains of pieces, one for each part, called **lanes**: drums, bass, rest and voice. They play over one steady beat, and at every moment they must agree. It is an option of the walks, *Mix parts*, off by
default, and comes in two forms:

- **Patchwork of parts**: each lane goes from song to song by itself, and they change at different moments. Four songs may sound at once.
- **Handover**: one song plays at a time, and the next one comes in lane by lane.

The code is in `parts_walk.py` (what is played), `lay.py` and `parts_sound.py` (how it sounds) and `analysis/mixed_walk.py` (what Timelines shows of it). The trials behind the choices are in
[New ideas §13.10](../new-ideas/instruments.md#1310-spike-walks-that-mix-parts) and [the plan](../gui-plan/m45.md). Measurements are on the 542 songs of the development library (41 hours, all separated), and times on the development PC (an i5-14600K).

## What can be mixed

`parts_walk.read_material`, `Material`.

Four songs that sound together leave no room for doubt about where the beat is, or the bar. So a piece can come only from a song

- that is **separated**, and whose [chords](chords.md) are known, heard by networks or read from the notes of its parts;
- whose [bars](portraits.md#rhythm-wheels) have **four beats**, where the first beat is told with a certainty above **0.7**. Every piece begins on such a beat and lasts whole bars.

And the part that is wanted has to play. A piece of a lane must have its part above [−30 dB](parts.md#how-loud-each-part-plays) in most of its beats, and loud enough on the whole, beside its song:

| | Drums | Bass | Rest | Voice |
|---|---|---|---|---|
| Share of the beats in which it plays, at least | 95 % | 90 % | 90 % | 65 % |
| Mean level, at least | −24 dB | −26 dB | −20 dB | −20 dB |

The voice may pause, as singers do. Of the 542 songs, **485** have a place for a piece of four bars. Of the 57 others, 45 have bars of **three** beats, such as *Mr. Bojangles*, *She's Leaving Home* and *I'm In Love With My Car*, and nine bars of five, seven or fourteen, such as Holst's *Mars*. In the last three the bar is not clear enough.

## Do two passages agree?

Two passages clash when their chords do. The question is the one the search for [the same chords](across-songs.md#the-same-chords) asks, so the answer is its agreement. With $`p_b(c)`$ the chance of chord $`c`$ at beat $`b`$ of a candidate, and $`q_b(c)`$ that of
the chords already sounding, both are on the same chord at beat $`b`$, once the candidate is moved up by $`r`$ semitones, with the chance

```math
a_r(b) = \sum_c q_b(c)\, p_b(c - r) ,
```

and over a piece of $`n`$ beats the agreement is

```math
A_r = \min\Bigl( \sum_b u_b\, a_r(b),\ \sum_b v_b\, a_r(b) \Bigr) ,
```

where the weights $`u_b`$ and $`v_b`$, which add up to 1, make every chord count the same however long it lasts, in the one passage and in the other. It goes from 0 to 1, and is good from about 0.6 on.

A piece can be bent to fit, at a price. With $`d`$ the mean length of its beats and $`d_0`$ that of the walk's, a candidate is worth

```math
v = \max_{|r| \le R} \bigl( A_r - 0.015\, |r| \bigr) - 0.05\, \frac{\lvert \log_2 (d / d_0) \rvert}{\log_2 1.12} .
```

$`R`$ is *Change key by*, **2** semitones at first, and candidates whose beat differs by more than *Stretch by*, **12 %** at first, are left out.

**Moving the key matters more than bending the tempo.** Over 120 passages of 16 beats, the share of those that find a good match somewhere in the library:

| The beat may differ by | 5 % | 10 % | 20 % |
|---|---|---|---|
| Keys as recorded | 21 % | 23 % | 28 % |
| Moved by up to 2 semitones | 28 % | 35 % | 43 % |
| Moved by up to 3 semitones | 33 % | 40 % | 47 % |

Two semitones give most of the gain, and are kinder to the voices, whose colour moves with their pitch. The drums are never moved.

## The patchwork

Someone has to lead. The **rest** does, because it has the most chords in it: guitars, keyboards, strings. The others follow it.

At the start all four lanes play the starting song, and leave it one after another: with a piece length $`n`$ (*Length*, **8 s** at first, rounded to whole bars), the drums after about $`n`$, the bass after $`1.5n`$, the rest after $`2n`$, the voice after
$`2.5n`$. From then on the bass and the voice change every $`n`$, the drums and the rest every $`2n`$. As the lanes are out of step, there is seldom a moment when everything changes.

- **The rest** goes on elsewhere as an ordinary walk does: its next piece is compared with the one that ends, on the **4** beats just played and the **4** that were due.
- **The bass and the voice** are compared with what the rest plays during the whole piece.
- **The drums** have no chords. They are chosen by their [groove](analysis.md#the-percussive-part-and-the-groove): the candidate's first two bars are set beside the last two that were played, beat by beat, so that a beat 1 is compared with a beat 1. With
  $`\mathbf{g}`$ the coordinates of a beat's percussive block, in units of its typical distance, a candidate from beat $`i`$ loses $`\frac{0.6}{8} \sum_{k=0}^{7} \lVert \mathbf{g}_{i+k} - \mathbf{g}_{e-8+k} \rVert`$, where $`e`$ is the beat at which the last piece ended.
- **The voice** must not be cut in the middle of a word. Each dB by which it is louder than −40 dB where a piece starts and where it ends costs **0.006**.

**Looking ahead.** Whatever the rest chooses, a bass and a voice must then agree with it. So its **8** best next pieces are tried: for each, the best bass and the best voice of the library are looked up, and the mean of their worth is added to its own. Left to itself, this choice is a trap. The agreement rose from
0.59 to 0.74, and the walks had moved to music that stays on one chord, with which anything agrees: 1.5 changes of chord in 16 beats, and 27 % of the pieces on a single one. A piece for the rest therefore loses

```math
0.1\, \max\Bigl( 0,\ 1 - \frac{16\, h / n'}{H} \Bigr) ,
```

with $`h`$ the changes of chord among its $`n'`$ beats and $`H`$ the mean of the space's songs in 16 beats. It depends on what the chords are read from: 5.1 from the notes of the parts, 3.0 from the networks, which hold a chord for longer. The effect, in medians over 60 starts, with the chords of the notes and
$`H = 4.5`$, against a rest that does not look ahead:

| | Changes of chord in 16 beats | Pieces on a single chord | Agreement, bass | voice |
|---|---|---|---|---|
| Not looking ahead | 2.8 | 6 % | 0.60 | 0.49 |
| **Looking ahead, and dull harmony costs** | **4.0** | **0 %** | **0.59** | **0.47** |

With the chords that the networks hear it holds as well: over 48 starts, 23 % of the rest's pieces stay on a single chord without this cost and 2 % with it, and the agreement is 0.63 for the bass and 0.54 for the voice.

What is gained is livelier harmony at the same agreement. *Length* is the other way to ease it: with pieces of 4 s the bass reaches 0.74 and the voice 0.66, as a short piece has fewer chords to agree on.

**Variety and repeats.** The candidates are reduced to the best place in each song, and one of the best *Variety* songs is drawn, with a weight $`e^{-\Delta / 0.03}`$ for one that is worth $`\Delta`$ less than the best. The songs of the last *No repeats* pieces, whatever their lane, are left out, two versions of a
song counting as one. When nobody else fits, those heard lately come back; when nobody does at all, the lane rests for one piece. In 24 walks of a minute that never happened.

## The handover

Here a whole song leads, and what is chosen is when and to whom it hands over. After between $`n`$ and $`2n`$ beats (the starting song may leave after half of $`n`$), at every bar where the change could begin, the best next song is looked for, by the agreement of the **four bars** of the change (fewer
with a short *Length*); the bar and the song that are worth most together win.

Over the change the lanes pass one by one: the drums on its first beat, the bass a quarter of the way through, the rest halfway, and the voice in the second half or the bar after it, where both singers are quietest. The next song must be able to play on for the two lengths that may follow.

A handover agrees better than a patchwork, 0.74 against 0.59 when keys may move by 3 semitones, because only the few bars of the change have to. It is also the tamer of the two: about 6 songs a minute instead of 21. Of six walks compared by ear, the patchwork was much preferred, although its chords agree less.

## Laying a part on the beat

`lay.py`.

Players do not keep perfect time, and four records do not share a tempo. A piece stretched by one ratio has the right length, but its inner beats stray from a steady beat by 48 ms in the median piece, and by 109 ms in one of ten. Two drummers 50 ms apart are heard as two. So
**every beat is put in its place**, not only every piece. If $`t_0, \dots, t_n`$ are the instants of the piece's beats in its song and $`g_k = a + k\, d_0`$ those of the walk, the output at time $`t`$ between two beats comes from the song's time

```math
m(t) = t_k + (t - g_k)\, \frac{t_{k+1} - t_k}{d_0}, \qquad g_k \le t < g_{k+1} .
```

To move the **key**, the sound is first resampled by $`2^{r/12}`$, which changes its pitch and its length together, and the map then puts the length right. With $`r`$ goes the small difference in tuning between the two records, as an old one may lie a quarter of a tone off.

The stretching itself is a **phase vocoder** (Flanagan & Golden 1966). The output is written as overlapping windows, one every hop $`h`$, a quarter of a window; the one centred on $`t`$ holds the spectrum $`X`$ found in the source at $`m(t)`$. If the windows were simply added, their waves would not join, as they are no longer a hop
apart in the source. The source itself says how much a wave turns in one hop: with $`A`$ the spectrum one hop **earlier in the source** and $`Y'`$ the one written **last**, each peak $`k`$ of the spectrum is turned by

```math
Y_k = X_k\, u_k , \qquad u_k = \frac{\sum_{c} Y'_{ck}\, A^{*}_{ck}}{\bigl\lvert \sum_{c} Y'_{ck}\, A^{*}_{ck} \bigr\rvert} ,
```

the sums being over the two channels, so that both turn alike and the stereo image stays. The bins around a peak turn with it (Puckette 1995; Laroche & Dolson 1999), so that a note remains one note. Where nothing is stretched, $`A`$ is what was written last, $`u_k = 1`$, and the sound comes out as it went in.

One window does not suit all. A hit is smeared over the length of the window, and a low note needs a long one to be told from its neighbours, so the drums have **1 024** samples (23 ms), the voice **2 048** and the bass and the rest **4 096**. Against Rubber Band, a program made for this, on 140 pieces:

| | Attacks kept (1: as recorded) | Likeness of the attacks to the recording's | Pitch, median error |
|---|---|---|---|
| Drums | **1.00**, Rubber Band 0.96 | **0.99**, 0.97 | – |
| Bass | 1.02, 1.05 | **0.95**, 0.89 | 5 cents, 5 |
| Rest | 0.98, 1.02 | **0.96**, 0.91 | 4 cents, 4 |
| Voice | 0.94, **1.00** | **0.97**, 0.91 | 7 cents, 7 |

The attacks fall within 4 ms of their place in 95 % of the pieces, and a second of a part takes 0.005–0.010 s, about a tenth of the other's time.

## Levels

A record is mastered so that its own parts together just fit. Parts from four records need bringing together:

- In a **patchwork** each piece is brought to the level that the same part had in the starting song, by at most **±10 dB**. Only the beats in which the part plays are measured: raising a silent part would raise the faint remains of the other instruments left in it.
- In a **handover** the whole song gets one gain, by at most ±14 dB, which keeps the balance its makers gave it.
- The sum is played **3 dB** lower. Four parts of four records added up to as much as twice the full scale; what still goes over is bent softly instead of cut.

At a change the two pieces of a lane cross for 30 ms in the drums, 60 in the bass and 80 in the rest and the voice, and the crossing ends where the new piece starts, so that its first hit comes in whole. A walk with a set *Length* ends on a bar, all lanes together, fading over its last two bars.

The four lanes are played by four copies of the stream that plays [the live voice](shadow-voice.md#the-live-voice), on one clock. What is played live is the same as what is [exported](walks.md#keeping-a-walk), sample by sample. The recipe keeps each piece's beats, key and gain, so a loaded walk plays the same after a new analysis.

## Changing one piece

`PartsWalk.another`, `PartsPlan.change`.

In an ordinary walk a piece that is replaced changes all that follow. Here the grid is fixed, so one piece can be swapped for another as long, and **nothing else moves**. The bass, the voice and the drums are chosen again as they were the first time, from songs not tried in that place. The rest needs another rule, because the bass and the voice
have already been chosen: it is compared with the mean of their chords. It therefore fits a little less well. Medians over 24 walks:

| Agreement | Bass | Voice | Rest (that of the bass and the voice with it) |
|---|---|---|---|
| Before | 0.54 | 0.44 | 0.53 |
| After one change | 0.53 | 0.46 | 0.46 |

The draw has a seed of its own, so that the walk is planned on as if nothing had happened. A handover offers no change of this kind, since there the four parts of a song come together.

## Its timeline

`analysis/mixed_walk.py`, `gui/heard.py`; *The walk* in [Timelines](../user-guide/timelines.md).

The tracks of an [ordinary walk](inside-one-song.md#a-walks-timeline) are cut out of the songs' own. That cannot be done here, as none of the four songs sounds whole: the spectrogram of one would show a voice and drums that nobody hears. There are two ways round it.

**What belongs to a part is read from its lane.** The tune comes from the songs that sing (where nobody does, from the instrument that [leads](instruments.md#who-leads) in the song whose rest is heard, if its instruments are separated) and the bass note from those that play the bass, both moved by the piece's $`r`$. The level of a part is the one heard, beside the loudness $`L_0`$ of the starting song: with $`\ell`$ its [level](parts.md#how-loud-each-part-plays) in its own song, $`L_s`$ that
song's loudness and $`G`$ the piece's gain, $`\ell + L_s + G - L_0`$. The **chords** are read from the notes of the three pitched lanes together, by the same reader as a song's. They are then the chords that sound, and their certainty drops where the lanes disagree.

**Everything else is read from the walk itself.** It is rendered and analysed in the background, **32 beats** at a time, by the code that analyses the songs, with 2 s to spare on either side; its components come from the space's [model](spaces.md#principal-components), and a beat's sound state is the one whose centre is nearest, which is how
[k-means](sound-states.md#k-means) gives them (for the other two kinds of states it is an approximation). A walk of 1:22 takes 5 s.

As a check, six walks were compared, while only their starting song played, with what is stored for that song. The beats fall 0.09–0.15 of a typical distance from their stored places, and 50–100 % of them (median 85 %) keep their sound state. The rendered sound is 0.4–2 dB quieter there: the parts of one record add up a little less exactly once each has been laid on the beat by itself.

A context space has no model, so it cannot place the sound of a mixed walk, and its tracks say so.

## Where it fails

- **The agreement is modest.** In a patchwork, about 0.6 for the bass and 0.5 for the voice: now and then a note rubs. Part of it is the [chord reader's own doubt](chords.md#from-chances-to-chords), which counts as disagreement.
- **Chords are not melodies.** A voice may agree with every chord and still have its phrase end where the harmony does not.
- **Nothing tells which sounds go together.** A metal guitar under a Baroque voice is judged by its chords alone. To hold a walk to a kind of music, choose its **Songs**.
- **What the separation got wrong is heard**, more than in the whole song, where the parts hide each other's faults.
- **Only bars of four beats** are mixed.

---

← [Walks](walks.md) · [Contents](index.md) · [Portraits](portraits.md) →
