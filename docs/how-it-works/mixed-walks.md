[How it works](index.md) › Walks that mix parts

# Walks that mix parts

At a jump of an ordinary [walk](walks.md) everything changes at once: drums, bass, harmony and voice. That is what makes a jump audible, however well its two sides fit. When songs are [separated into parts](parts.md), a jump
need not be one: a bass can play under a guitar it never met, and the drums of the next song can come in while a voice finishes its phrase. DJs do this by hand and call it a *mashup*. Programs that look for songs to combine compare
their beats, their harmony and their loudness (Davies et al. 2014), or learn from separated parts which of them go together (Huang et al. 2021). Here the beats, the bars, the chords, the notes and the level of every part are
already known, so what remains is to choose well and to make the pieces fit.

A walk that mixes parts is thus four chains of pieces, called **lanes**: drums, bass, harmony and tune. The **harmony** is the chords under the tune; at first the *rest* of a song plays it, and the *voice* the tune. The lanes share one beat, and at every moment they must agree. It is an option of the walks,
*Mix parts*, off by default, and comes in two forms:

- **Patchwork of parts**: each lane goes from song to song by itself, and they change at different moments. Four songs may sound at once.
- **Handover**: one song plays at a time, and the next one comes in lane by lane.

The code is in `lanes.py` (which lanes there are, and what each does), `parts_walk.py` (what is played), `analysis/note_fit.py` (whether notes fit), `lay.py` and `parts_sound.py` (how it sounds) and `analysis/mixed_walk.py` (what Timelines shows of it). The trials behind the choices are in New ideas
[§13.10](../new-ideas/instruments.md#1310-spike-walks-that-mix-parts) and [§13.19](../new-ideas/instruments.md#1319-spike-walks-that-hear-who-plays), and the plans in [M45](../gui-plan/m45.md) and [M52](../gui-plan/m52.md).
How to tell a patchwork what should happen in it, and when, has a page of its own: [Shaping a walk](shaping-walks.md). Unless said otherwise, measurements are on the 680 songs of the development library
(52 hours, all separated into parts and instruments), with the options as they are at first, and times on the development PC (an i5-14600K).

## What can be mixed

`parts_walk.read_material`, `Material`.

Four songs that sound together leave no room for doubt about where the beat is, or the bar. So a piece can come only from a song

- that is **separated**, and whose [chords](chords.md) are known, heard by networks or read from the notes of its parts;
- whose [bars](portraits.md#rhythm-wheels) have **four beats**, where the first beat is told with a certainty above **0.7**. Every piece begins on such a beat and lasts whole bars.

And whoever is wanted has to play. A piece of a lane must have its part, or its instrument, above [−30 dB](parts.md#how-loud-each-part-plays) in most of its beats, and loud enough on the whole, beside its song:

| | Drums | Bass | Harmony | Tune |
|---|---|---|---|---|
| Share of the beats in which it plays, at least | 95 % | 90 % | 90 % | 65 % |
| Mean level, at least | −24 dB | −26 dB | −20 dB | −20 dB |

The tune may pause, as singers do. Of the 680 songs, **622** have a place for a piece of four bars in their four parts. Of the 58 others, 46 have bars of **three** beats, such as *Love, Reign o'er Me* and *Silver*, and nine bars of five, seven or fourteen, such as Holst's *Mars* and *3-3-1*. In the last three the bar is not clear enough.

## Who plays

`lanes.lanes_of`, `BANDS`, `Lane.sources`; *Who plays* in the Walks panel, for the patchwork.

Since the rest of a song can be separated into its [instruments](instruments.md), a trumpet can take the place of the singer, and a piano alone that of the whole rest. So a lane does not have a part of its own but a list of **sources** it may take, and each piece takes one of them, whichever fits best. The bass is always the bass.

| *Who plays* | Harmony | Tune |
|---|---|---|
| *Four parts* (at first) | the rest | the voice |
| *Whoever leads* | the rest | the voice, or any instrument |
| *Piano and winds* | the piano | trumpet, low brass, saxophone, woodwinds |
| *Any instrument* | a piano, an organ, a synthesiser, a guitar, plucked strings | the voice, or any instrument |
| *Choose…* | any of these, ticked in a form | |

**An instrument takes the tune only where it leads.** It must be the one that [carries the tune](instruments.md#who-leads) of its song in at least **half** of the piece's beats. A guitar that accompanies a singer is no tune, even if it plays all the time. Percussion can take the tune where it leads, as a vibraphone does, or the place of the drums.

**There are enough of them.** A singer carries the tune for four bars in 391 songs, and some instrument does in 543. The piano can carry the harmony in 261 songs, and plucked strings, the scarcest, in 38.

**A trumpet is no piano.** In a quarter of the places where a piece could start, two or more instruments of the song play enough to carry the harmony. By their chords they all tie, as the chords are the song's. But a wind plays one note at a time, and a piano whole chords. With $`c_b`$ the three notes of the song's chord at beat $`b`$, and
$`Y_b`$ the notes that the instrument plays there, both without regard to the octave, the share of the harmony that it plays by itself is

```math
H = \frac{1}{3n} \sum_{b=1}^{n} \lvert c_b \cap Y_b \rvert
```

over the $`n`$ beats of the piece. In the median it is 0.52 for an acoustic guitar, 0.49 for the whole rest, 0.47 for a piano and 0.27 for a trumpet. Once anything but the rest may carry the harmony, a piece for it loses $`0.1\,(1 - H)`$ of its worth. Over 36 walks this took $`H`$ from 0.54 to 0.65, and cost the agreement nothing.

**Nothing is heard twice.** The instruments of a song are in its rest too. So a song's rest and one of its own instruments are never played at the same time.

**The start is whole.** The walk begins with its song in its four parts, whoever plays afterwards, unless a [mark](shaping-walks.md) asks for something else from the first moment.

## Do two passages agree?

`parts_walk._agree`, `Material.unlike`, `analysis/note_fit.py`.

Three things are asked of a candidate: that its chords agree with what sounds, that its notes do not rub, and that it sounds like music of the same kind.

### The chords

The question is the one the search for [the same chords](across-songs.md#the-same-chords) asks, so the answer is its agreement. With $`p_b(c)`$ the chance of chord $`c`$ at beat $`b`$ of a candidate, and $`q_b(c)`$ that of
the chords already sounding, both are on the same chord at beat $`b`$, once the candidate is moved up by $`r`$ semitones, with the chance

```math
a_r(b) = \sum_c q_b(c)\, p_b(c - r) ,
```

and over a piece of $`n`$ beats the agreement is

```math
A_r = \min\Bigl( \sum_b u_b\, a_r(b),\ \sum_b v_b\, a_r(b) \Bigr) ,
```

where the weights $`u_b`$ and $`v_b`$, which add up to 1, make every chord count the same however long it lasts, in the one passage and in the other. It goes from 0 to 1, and is good from about 0.6 on.

A piece can be bent to fit, at a price. With $`d`$ the mean length of its beats and $`d_0`$ that of the walk's beats there, a candidate is worth

```math
v = \max_{|r| \le R} \bigl( A_r - 0.015\, |r| \bigr) - 0.05\, \frac{\lvert \log_2 (d / d_0) \rvert}{\log_2 1.12} .
```

$`R`$ is *Change key by*, **2** semitones at first, and candidates whose beat differs by more than *Stretch by*, **12 %** at first, are left out.

**Moving the key matters more than bending the tempo.** Over 120 passages of 16 beats, the share of those that find a good match somewhere in the library (542 songs then):

| The beat may differ by | 5 % | 10 % | 20 % |
|---|---|---|---|
| Keys as recorded | 21 % | 23 % | 28 % |
| Moved by up to 2 semitones | 28 % | 35 % | 43 % |
| Moved by up to 3 semitones | 33 % | 40 % | 47 % |

Two semitones give most of the gain, and are kinder to the voices, whose colour moves with their pitch. The drums are never moved.

### The notes

Two passages can be on the same chord while a note of the one lies a semitone beside a note of the other, and that is what is heard as wrong. The [notes of every part](storage-and-cost.md#separated-parts) are kept, so they can be asked themselves. In a patchwork the bass and the tune are compared with the notes of the harmony.

In every beat the notes of a part are folded into one octave, and those weaker than **0.3** of the beat's strongest are left out. Let $`x_{bi}`$ be how strongly the candidate plays the note $`i`$ (one of the twelve) at beat $`b`$, moved to its new key; $`Y_b`$ the notes that the harmony plays there; and $`N_b`$ those a semitone beside
one of them that are not in $`Y_b`$ themselves. Then the fit of the notes is

```math
F = \frac{\sum_b \bigl( \sum_{i \in Y_b} x_{bi} - \sum_{i \in N_b} x_{bi} \bigr)}{\sum_b \sum_i x_{bi}} ,
```

over the beats in which the harmony plays: 1 if every note is one of the harmony's, −1 if every one lies beside one. It tells what belongs together. In the songs themselves 38 % of a voice's notes are among those of the rest and 19 % lie beside one; with the rest of another passage, drawn at random, 22 % and 32 %.

A quarter of $`F`$ is added to $`A_r`$, for each key that is tried. Over walks from 100 starts:

| | Notes on one of the harmony's | a semitone beside one | Agreement of the chords |
|---|---|---|---|
| Bass | 47 % → 60 % | 25 % → 17 % | 0.67 → 0.65 |
| Tune | 32 % → 46 % | 24 % → 16 % | 0.54 → 0.54 |

So a third of the clashes go, and the chords agree about as well as before. With a half in place of a quarter, the notes begin to win over the chords.

### The sound

Chords and notes know nothing of the sound: by them alone, the voice of a Baroque aria may come over a metal guitar. The [blocks of measures](walks.md#blocks) on which ordinary walks judge their jumps can tell. Six of them describe the sound and not the harmony: spectrum, timbre, register, dynamics, percussion and modulation. For two passages $`p`$ and
$`h`$, with $`\bar{\mathbf{x}}_k`$ the mean coordinates of a passage in block $`k`$ and $`s_k`$ the block's typical distance, let

```math
D(p, h) = \frac16 \sum_{k=1}^{6} \frac{\lVert \bar{\mathbf{x}}_k(p) - \bar{\mathbf{x}}_k(h) \rVert}{s_k} ,
```

and let $`u`$, from 0 to 1, be the share of 20 000 random pairs of passages of the space that are closer than that. A candidate loses $`w\,u`$, where $`w`$ is ***Alike sounds***, **30 %** at first. The drums, the bass and the tune are compared with what the harmony plays meanwhile, and the harmony with the last eight beats of its own lane. The songs are
heard whole here, and not only the part that is taken.

The songs' genres, as their files give them, were the judge. Gathered into five families (rock and pop, jazz, classical, metal, electronic) they are known for 469 songs, and two passages at random are of one family in 30 % of the cases. Over 60 walks:

| Heard together, of one family | *Alike sounds* off | at 30 % |
|---|---|---|
| Patchwork, *Four parts* | 55 % | 63 % |
| Patchwork, *Any instrument* | 52 % | 62 % |
| Handover | 42 % | 58 % |

The chords agree as well as before, and by ear such a walk holds together better. More than 60 % adds little. Pulling a walk towards the sound of its **starting song**, as the [anchor](walks.md#anchor-and-tether) does, was tried and helps little, since few songs fit at once in chords, beat and bars. Choosing the walk's **Songs** does it surely.

## The patchwork

Someone has to lead, and it is the **harmony**, because it has the most chords in it. The others follow it.

At the start all four lanes play the starting song, and leave it one after another: with a piece length $`n`$ (*Length*, **8 s** at first, rounded to whole bars), the drums after about $`n`$, the bass after $`1.5n`$, the harmony after $`2n`$, the tune after
$`2.5n`$. From then on the bass and the tune change every $`n`$, the drums and the harmony every $`2n`$. As the lanes are out of step, there is seldom a moment when everything changes.

**As long as they fit.** For the bass and the tune $`n`$ is an average, unless **Pieces** is set to *All alike* (the default is **As long as they fit**). Two songs agree for a while, and then their chords part, sooner or later. So each change gets a price $`C`$, and a lane looks for the way to cut the next beats into pieces of $`n_1, n_2, \dots`$ beats and of
worth $`w_1, w_2, \dots`$ that gives the greatest

```math
\sum_i \bigl( n_i\, w_i - C \bigr) .
```

It looks $`2n`$ beats ahead (at least 16), takes the first piece of the best way, and thinks the rest over when that piece ends. The price follows from the length that is asked for. In the library pieces last $`8 \sqrt{C}`$ beats on average, so $`C = (n/8)^2`$; from 16 beats on it takes less, $`C = \sqrt{n}`$, because the songs that go together for
so long go on doing so. A walk also corrects its price by how long its pieces turned out. In 47 walks of 75 s with $`n`$ = 8 s, the chords of the bass agree 0.81 this way instead of 0.69, and those of the tune 0.67 instead of 0.59 (beside the harmony of other songs). How it was found is in [New ideas §13.23](../new-ideas/instruments.md#1323-spike-more-lanes-and-pieces-as-long-as-they-fit).

**Where the harmony and the drums leave a song.** Nobody goes before them, so they have nothing to agree with for a while and then no longer. What matters for them is how well another song can go on from where they stop, and that differs much from one bar to the next. So a piece that is to last $`N = 2n`$ beats on average may end at any bar $`k`$ from $`N/2`$ to $`3N/2`$, and
ends at the one with the greatest

```math
\max_j\, w_j(k) \;+\; 0.1\, s_k \;+\; 0.1\, p_k \;+\; 0.4\, d\, \frac{k - N}{N} .
```

- $`w_j(k)`$ is what a next piece $`j`$ would be worth after that end, by the rules below; the best $`j`$ of the library counts.
- $`s_k`$ is 1 if a [section](inside-one-song.md#sections) of the song ends there, and $`p_k`$ is 1 if a phrase does (a section's end is a phrase's too). Phrases count for the harmony only.
- $`d`$ is how much the lane's last **4** pieces fell short of $`N`$, on average, as a share of $`N`$. It holds the average.

A piece for the harmony also gains **0.05** if it begins with a phrase. So most of them are whole phrases: 78 % end with one and 73 % begin with one, instead of 36 and 40 % with equal lengths. The chords at the change agree 0.90 instead of 0.79. The phrases alone would not do it. A harmony that always leaves at the end of one agrees no better than with equal lengths.
The drums differ less from those before them (0.48 instead of 0.53 in the sum below), and 26 % of their pieces end with a section. A fill before the change was tried too: in the drums of this library only one section in four is announced by a bar that stands out.

- **The harmony** goes on elsewhere as an ordinary walk does: its next piece is compared with the one that ends, on the **4** beats just played and the **4** that were due.
- **The bass and the tune** are compared with what the harmony plays during the whole piece.
- **The drums** have no chords. They are chosen by their [groove](analysis.md#the-percussive-part-and-the-groove): the candidate's first two bars are set beside the last two that were played, beat by beat, so that a beat 1 is compared with a beat 1. With
  $`\mathbf{g}`$ the coordinates of a beat's percussive block, in units of its typical distance, a candidate from beat $`i`$ loses $`\frac{0.6}{8} \sum_{k=0}^{7} \lVert \mathbf{g}_{i+k} - \mathbf{g}_{e-8+k} \rVert`$, where $`e`$ is the beat at which the last piece ended.
- **The tune** must not be cut in the middle of a word. Each dB by which it is louder than −40 dB where a piece starts and where it ends costs **0.006**.

**Looking ahead.** Whatever the harmony chooses, a bass and a tune must then agree with it. So its **8** best next pieces are tried: for each, the best bass and the best tune of the other songs are looked up, and the mean of their worth is added to its own. (Its own bass and tune always agree with it, and say nothing.) Left to itself, this choice is a trap. In the trials the agreement rose from
0.59 to 0.74, and the walks had moved to music that stays on one chord, with which anything agrees: 27 % of the pieces were on a single one. A piece for the harmony therefore loses

```math
0.1\, \max\Bigl( 0,\ 1 - \frac{16\, h / n'}{\bar h} \Bigr) ,
```

with $`h`$ the changes of chord among its $`n'`$ beats and $`\bar h`$ the mean of the space's songs in 16 beats. It depends on what the chords are read from: 2.9 in the library as the networks hear it, and some 5 from the notes of the parts. With this cost the harmony of the walks changes chord as often as the songs do, 2.8 times in 16 beats, and 5 % of its
pieces stay on a single chord.

**What comes out.** Medians over 60 walks of a minute, with pieces all alike:

| | Agreement, harmony | bass | tune | Songs in a minute | Artists |
|---|---|---|---|---|---|
| *Four parts* | 0.80 | 0.64 | 0.54 | 18 | 10 |
| *Whoever leads* | 0.76 | 0.66 | 0.55 | 17 | 10 |
| *Piano and winds* | 0.68 | 0.66 | 0.49 | 18 | 12 |
| *Any instrument* | 0.74 | 0.66 | 0.57 | 17 | 10 |

*Length* moves them more than anything else, as a short piece has fewer chords to agree on. With pieces of 4 s the bass reaches 0.84 and the tune 0.81, with 33 songs in a minute; with 16 s they fall to 0.51 and 0.55, with 9 songs.

**Variety and repeats.** The candidates are reduced to the best place in each song, and one of the best *Variety* songs is drawn, with a weight $`e^{-\Delta / 0.03}`$ for one that is worth $`\Delta`$ less than the best. The songs of the last *No repeats* pieces, whatever their lane, are left out, two versions of a
song counting as one. With pieces that are as long as they fit, so are the songs that play in the other lanes meanwhile, as the harmony is then planned further ahead than *No repeats* reaches: otherwise two lanes played the same song for a third of the time, each song agreeing best with itself. (At 1, songs may meet.) When nobody else fits, those heard lately come back; when nobody does at all, the lane rests for one piece. In these 240 walks that never happened. If no other song can carry the harmony, the walk ends, and says why.

### Notes that finish

`analysis/held.py`, `parts_walk.Material.broken`; **Notes finish** in the Walks panel, on at first.

A piece that starts in the middle of a long note starts without its attack, and one that ends inside a note breaks it off. Once the [finer notes](notes.md) of a song have been read, it is known where its notes begin and end. A cut breaks a note that began more than **0.1 s** before it and goes on for more than 0.1 s after it. Let $`h_s`$ be the share of the notes sounding
at a piece's start that are broken there, $`h_e`$ the same at its end, and $`\bar h`$ the sum of both for a piece cut at any two bars of its song, on average. The piece then loses

```math
0.1\, \bigl( h_s + h_e - \bar h \bigr) .
```

In walks of a minute from every second of 277 songs, this is the share of pieces that start inside held notes, meaning that at least half of what sounds there is broken:

| | Bass | Harmony | Tune |
|---|---|---|---|
| Off | 15 % | 37 % | 12 % |
| On | 4 % | 8 % | 2 % |

Their ends went from 19, 38 and 11 % to 5, 9 and 2 %. It costs nothing else: the chords agree as well as before, within 0.012. The mean $`\bar h`$ is what makes it harmless. Without it the walks flee to music with short notes, and a typical bass note goes from 0.37 to 0.28 s. The drums have no notes to hold, and songs whose notes have not been read are
judged without this.

### Few songs

`PartsWalk._known_songs`, `_may_return`; **Few songs** in the Walks panel, off at first.

A walk of two minutes goes through some 30 songs. That is a journey, while a song keeps to a few sounds. With *Few songs* at $`\varphi`$, a candidate whose song the walk has played already, in whichever lane, gains $`0.3\,\varphi`$. And a lane may come back soon to a song that it has played *itself*, past the rule of *No repeats*:

| *Few songs* | 0 % | 33 % | 66 % | 100 % |
|---|---|---|---|---|
| Songs in a walk of two minutes | 30 | 18 | 13 | 11 |
| Agreement of the harmony | 0.77 | 0.76 | 0.77 | 0.75 |

Two limits keep it a patchwork. If every lane could come back at once to the songs of the others, 5 to 9 songs would do, but half of what the drums, the bass and the tune play would then come from the song that carries the harmony, and one would hear whole songs again. And the harmony may not go on with the song it has just played, or it stays in it to its end.

With [sections](shaping-walks.md#sections-that-come-back) it is set to **50 %**, as walks that come back to something should not be full of strangers in between.

## The handover

Here a whole song leads, and what is chosen is when and to whom it hands over. After between $`n`$ and $`2n`$ beats (the starting song may leave after half of $`n`$), at every bar where the change could begin, the best next song is looked for, by the agreement of the **four bars** of the change (fewer
with a short *Length*) and by how alike it sounds to the song it comes in over; the bar and the song that are worth most together win.

Over the change the lanes pass one by one: the drums on its first beat, the bass a quarter of the way through, the rest halfway, and the voice in the second half or the bar after it, where both singers are quietest. The next song must be able to play on for the two lengths that may follow.

A handover agrees better than a patchwork, 0.82 in the median, because only the few bars of the change have to. It is also the tamer of the two: 6 songs of 4 artists in a minute. Of six walks compared by ear, the patchwork was much preferred, although its chords agree less.

*Who plays* does not apply here, since a whole song passes to another, and the notes are not compared.

## The beat they share

`PartsPlan.grid`, `PartsWalk._go_on`, `_pass_on`; *Tempo* in the Walks panel.

Songs that sound together must share a beat. The obvious way is one **steady** beat, to which everybody is bent. That is felt as a loss: a song that breathes is put on a grid. But the shared beat need not be steady. It can be that of one of the songs.

- ***The harmony's*** (at first): the song that carries the harmony plays exactly as it was recorded, and its beats are the walk's. The others are laid on them. When the harmony goes on to another song, the tempo becomes that song's.
- ***The starting song's*** and ***Set to***: a steady beat, the mean one of the starting song's first eight bars in the walk or the one you give, on which everybody is laid.

Following costs nothing. The others are stretched by 3.6 % in the median either way, and agree as well (over 70 starts, the tune by 0.007 less, give or take 0.023). The pieces of the harmony are not stretched at all. By ear, following sounds more natural, although the tempo changes a little.

**How far the tempo moves.** *Stretch by* limits its steps too, as a candidate for the harmony is compared with the tempo of the two bars before it. A step is 4.5 % in the median. As every step starts from where the last one ended, the tempo wanders in the long run: in walks of ten minutes by 20 to 25 % around its mean, up and down alike.

**In a handover it passes little by little.** If $`a_k`$ and $`b_k`$ are the lengths of the $`k`$-th beat of the change in the song that leaves and in the one that comes, and the change lasts $`c`$ beats, the walk's beat lasts

```math
d_k = a_k^{\,1 - s_k}\; b_k^{\,s_k}, \qquad s_k = \frac{k + \frac12}{c}, \quad k = 0, \dots, c - 1 .
```

**A list that grows.** The walk's beats are then not known beforehand, but come with each new piece of the harmony, and nobody else is planned further than it is. So a walk with a set length ends on the bar nearest to it, which is known only when the end comes close: 58 to 61.5 s when a minute is asked for.

## Laying a part on the beat

`lay.py`.

Players do not keep perfect time. A piece stretched by one ratio has the right length, but its inner beats stray from a steady beat by 48 ms in the median piece, and by 109 ms in one of ten. Two drummers 50 ms apart are heard as two. So
**every beat is put in its place**, not only every piece. If $`t_0, \dots, t_n`$ are the instants of the piece's beats in its song and $`g_0, \dots, g_n`$ those of the walk's beats, the output at time $`t`$ between two beats comes from the song's time

```math
m(t) = t_k + (t - g_k)\, \frac{t_{k+1} - t_k}{g_{k+1} - g_k}, \qquad g_k \le t < g_{k+1} .
```

For the song whose beats are the walk's, this only shifts the time, and it comes out as it went in.

To move the **key**, the sound is first resampled by $`2^{r/12}`$, which changes its pitch and its length together, and the map then puts the length right. With $`r`$ goes the small difference in tuning between the two records, as an old one may lie a quarter of a tone off.

The stretching itself is a **phase vocoder** (Flanagan & Golden 1966). The output is written as overlapping windows, one every hop $`h`$, a quarter of a window; the one centred on $`t`$ holds the spectrum $`X`$ found in the source at $`m(t)`$. If the windows were simply added, their waves would not join, as they are no longer a hop
apart in the source. The source itself says how much a wave turns in one hop: with $`A`$ the spectrum one hop **earlier in the source** and $`Y'`$ the one written **last**, each peak $`k`$ of the spectrum is turned by

```math
Y_k = X_k\, u_k , \qquad u_k = \frac{\sum_{c} Y'_{ck}\, A^{*}_{ck}}{\bigl\lvert \sum_{c} Y'_{ck}\, A^{*}_{ck} \bigr\rvert} ,
```

the sums being over the two channels, so that both turn alike and the stereo image stays. The bins around a peak turn with it (Puckette 1995; Laroche & Dolson 1999), so that a note remains one note. Where nothing is stretched, $`A`$ is what was written last, $`u_k = 1`$, and the sound is untouched.

**One window does not suit all.** A hit is smeared over the length of the window, and a low note needs a long one to be told from its neighbours:

| Window | Who |
|---|---|
| **1 024** samples (23 ms) | drums |
| **2 048** (46 ms) | voice, trumpet, low brass, saxophone, woodwinds, violins, cellos, organ, plucked strings, percussion |
| **4 096** (93 ms) | bass, rest, piano, synthesiser, electric and acoustic guitar |

Those of the instruments were chosen by stretching and moving 14 passages of each. With 2 048 samples the winds and the strings keep their notes about as well as the voice does. The piano, the synthesiser and the guitars play low notes and several at a time, as the rest does, and need the long one ([New ideas
§13.19.6](../new-ideas/instruments.md#13196-a-window-for-each-instrument)).

Against Rubber Band, a program made for this, on 140 pieces:

| | Attacks kept (1: as recorded) | Likeness of the attacks to the recording's | Pitch, median error |
|---|---|---|---|
| Drums | **1.00**, Rubber Band 0.96 | **0.99**, 0.97 | – |
| Bass | 1.02, 1.05 | **0.95**, 0.89 | 5 cents, 5 |
| Rest | 0.98, 1.02 | **0.96**, 0.91 | 4 cents, 4 |
| Voice | 0.94, **1.00** | **0.97**, 0.91 | 7 cents, 7 |

The attacks fall within 4 ms of their place in 95 % of the pieces, and a second of a part takes 0.005–0.010 s, about a tenth of the other's time.

## Levels

A record is mastered so that its own parts together just fit. Parts from four records need bringing together:

- In a **patchwork** each piece is brought to the level that its lane had in the starting song: a trumpet to that of the voice, a piano alone to that of the whole rest. Only the beats in which it plays are measured.
- In a **handover** the whole song gets one gain, which keeps the balance its makers gave it.
- A piece is raised by at most **10 dB**, and a whole song by 14, because the faint remains of the other instruments left in a part come up with it. It is lowered as far as it takes.
- No lane is brought to less than **10 dB** under what is usual for its part, the median over the library: −9 dB beside the song for the drums, −10 for the bass, −5 for the rest and the voice. Where the starting song does not play a part, it is the usual level.
- The sum is played **3 dB** lower. Four parts of four records added up to as much as twice the full scale; what still goes over is bent softly instead of cut.

To lower freely and to keep a least level belong together. Before, a piece was lowered by 10 dB at most, and a loud record could stick out beside a soft starting song. But one starting song in five has next to no drums where the walk begins, or no bass. If the later drummers were all brought down to that, nobody would hear them. Over 200 walks of a minute for each
row, a piece counted as sticking out if it is more than 6 dB away from the median of its lane:

| | Walks with a piece that sticks out, before | now |
|---|---|---|
| *Four parts* | 36 % | 12 % |
| *Any instrument* | 44 % | 20 % |

The balance between the lanes hardly changes, and is that of real songs: how loud the drums, the bass and the voice are beside the rest falls within the middle 90 % of the songs' beats in 88 to 94 % of the walks' beats. In the handover one song in 35 was more than 14 dB louder than the start.

At a change the two pieces of a lane cross for 30 ms in the drums, 60 in the bass and 80 in the harmony and the tune, and the crossing ends where the new piece starts, so that its first hit comes in whole.

**How it ends.** A walk with a set *Length* ends on a bar, all lanes together, and ***Fade out*** says over how many bars it dies away: none, **2** (at first), 4, 8 or 16. With $`u`$ going from 0 to 1 over them, the sound is multiplied by

```math
g(u) = (1 - u)^2, \qquad \text{or } 40 \log_{10} (1 - u) \text{ dB} .
```

That is how records do it. Of 277 songs 131 fade out steadily, and their middle course, from the start to 35 dB below it, is 11 dB down half-way, where this one is 10 down. From seven tenths of the way on the two are within half a decibel. Whole fades last 12 s in the median, and half of them between 9 and 16 s, which is four to eight bars. The longer the fade, the sooner the end has to be settled,
so the length is met less exactly: the walk is off by 0.8 s with 2 bars, by 1.4 s with 8 and by 2.5 s with 16.

The four lanes are played by four copies of the stream that plays [the live voice](shadow-voice.md#the-live-voice), on one clock. What is played live is the same as what is [exported](walks.md#keeping-a-walk), sample by sample. The recipe keeps who plays each piece, its beats, its key and its gain, the beats of the walk and its [marks](shaping-walks.md), so a loaded walk plays the same after a new analysis.

### Louder and softer by hand

`parts_sound.PartsStream.gains`, `gui/lane_mixer.py`; the [Mixer](../user-guide/mixer.md#the-lanes-of-a-walk).

While the walk plays, each lane has a slider. The lane is multiplied by its gain, from 0 to 2, on top of the levels above, and the gain goes in a straight line over the next block of sound, so nothing clicks. There is no whole song to start from, as in the [mix of one song](mixing.md#start-from-the-song): the lanes are added up.

With all lanes at full, nothing changes in how a walk sounds, sample by sample. Its peaks are bent above 0.8 of full scale, and that hardly ever matters: in 24 walks of a minute, the bend makes a difference in none of the time (median), and in 0.4 % of it in the worst (stretches of 10 ms in which the difference is above −30 dB). With a lane raised by 6 dB it would be up to 12 %, and with all four up to 36 %.
So as soon as a lane is raised, the [limiter of the Mixer](mixing.md#over-full-scale) takes over and lowers the peaks to 0.8, where the bend begins.

The bars show each lane as the walk plays it, over the last 0.1 s, beside the loudness of the song the walk began with. All lanes are brought to the levels of that song's parts, and over a whole walk their sum is 0.4 dB softer than it (median of the same 24).

These gains belong to the listening, and not to the walk. They begin at 1 with every walk, and the recipe does not keep them. An exported WAV has them, and the panel says so.

## Changing one piece

`PartsWalk.another`, `PartsPlan.change`.

In an ordinary walk a piece that is replaced changes all that follow. Here the beats and the bars are given, so one piece can be swapped for another as long, and **nothing else moves**. The bass, the tune and the drums are chosen again as they were the first time, from songs not tried in that place and by the same marks. The harmony needs another rule, because the bass and the
tune have already been chosen: it is compared with their chords, with their notes and with how they sound, and it is laid on the beats that are there, although it gave them the first time. It therefore fits a little less well. Medians over 60 walks:

| Agreement | Bass | Tune | Harmony (that of the bass and the tune with it) |
|---|---|---|---|
| Before | 0.55 | 0.48 | 0.56 |
| After one change | 0.56 | 0.49 | 0.47 |

The draw has a seed of its own, so that the walk is planned on as if nothing had happened. A handover offers no change of this kind, since there the four parts of a song come together.

## Its timeline

`analysis/mixed_walk.py`, `gui/heard.py`; *The walk* in [Timelines](../user-guide/timelines.md).

The tracks of an [ordinary walk](inside-one-song.md#a-walks-timeline) are cut out of the songs' own. That cannot be done here, as none of the four songs sounds whole: the spectrogram of one would show a voice and drums that nobody hears. There are two ways round it.

**What belongs to a player is read from its lane**, of the instrument that plays there and of the song it is taken from, moved by the piece's $`r`$:

- The **tune** is the line of whoever has the tune's lane, a singer or an instrument. Where that lane rests, it is the line of the instrument that [leads](instruments.md#who-leads) in the song that carries the harmony, but only if that instrument is heard. The **bass note** is that of the bass's lane.
- The **levels** are those heard, beside the loudness $`L_0`$ of the starting song: with $`\ell`$ the [level](parts.md#how-loud-each-part-plays) of who plays in its own song, $`L_s`$ that song's loudness and $`G`$ the piece's gain, $`\ell + L_s + G - L_0`$.
- ***Who plays***, the *River* and the *Shares* have a row, or a stream, for each part and each instrument that is heard anywhere in the walk, four to nine in all. If two songs lend the same instrument at once, it is one row, as loud as both together.
- The **chords** are read from the notes that sound in the three pitched lanes together, by the same reader as a song's. Their certainty drops where the lanes disagree.

Set beside the lanes themselves, each rendered alone, the levels are right to 0.2 dB in the median. The chords are those of the harmony's own song in 75 to 82 % of the beats where an instrument carries it, since the rest of what that song plays there is not heard.

**Everything else is read from the walk itself.** It is rendered and analysed in the background, **32 beats** at a time, by the code that analyses the songs, with 2 s to spare on either side; its components come from the space's [model](spaces.md#principal-components), and a beat's sound state is the one whose centre is nearest, which is how
[k-means](sound-states.md#k-means) gives them (for the other two kinds of states it is an approximation). A walk of 1:22 takes 5 s.

As a check, six walks on a steady beat were compared, while only their starting song played, with what is stored for that song. The beats fall 0.09–0.15 of a typical distance from their stored places, and 50–100 % of them (median 85 %) keep their sound state.

A context space has no model, so it cannot place the sound of a mixed walk, and its tracks say so.

## Where it fails

- **The agreement is modest.** In a patchwork it is about 0.65 for the bass and 0.55 for the tune, and one note in six still lies beside one of the harmony's. In the songs themselves it is one in five, but there somebody meant it. Part of the disagreement is the [chord reader's own doubt](chords.md#from-chances-to-chords).
- **Chords and notes are not phrases.** A tune may agree with every chord and still end where the harmony does not.
- **Soft pieces may stay soft.** A piece is raised by 10 dB at most. For a piano alone, in the place of a whole rest, that is not enough in a quarter of the pieces.
- **The sound is that of whole songs.** *Alike sounds* finds a trumpet from a record of the same kind, but not one whose own sound suits the piano it joins.
- **What the separation got wrong is heard**, more than in the whole song, where the parts hide each other's faults. An instrument is [less clean](instruments.md#how-good-they-are) than a voice or a bass, so it shows them more when it is on its own.
- **Only bars of four beats** are mixed.
- **It leads nowhere by itself.** What it lacks of a song, things that happen at a certain time and parts that come back, has to be [asked for](shaping-walks.md).

---

← [Walks](walks.md) · [Contents](index.md) · [Shaping a walk](shaping-walks.md) →
