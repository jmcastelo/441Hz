[How it works](index.md) › Chords

# Chords

Ask a guitarist how a song goes and the answer is often a row of chords: *C, A minor, F, G*. They change every few beats, far slower than the notes, and they carry much of what makes a verse feel at rest or on its way somewhere. Two songs that sound
nothing alike can go through the same ones. So it is worth having them written under a song, and worth letting 441Hz look for them elsewhere.

They are also hard to hear for a program. The notes of a chord are shared out among the players, mixed with a melody that need not belong to it and with drums that have no pitch, and only the ear puts them together. This page describes how 441Hz reads them, which it can do in two ways,
how sure it is each time, and how often it is right: most of the time in pop and rock, much less in jazz.

The code is in `chords/`, which runs the networks and stores what they hear, and `analysis/harmony.py`, which makes chords of it. How to ask for them is in the [user guide](../user-guide/chords.md).

## What a chord is

A **chord** is a few notes that sound together, named by its **root**, the note it is built on, and by what stands on it. The plainest have three notes, the root, the *third* and the *fifth*, and the distance from the root to the third, in semitones, tells the two that nearly all music is made of:

- **major**, C: 0, **4**, 7;
- **minor**, Cm: 0, **3**, 7, usually felt as the darker one.

A fourth note may stand on top, and the fifth may be moved. Four such chords have a name of their own in 441Hz:

| Name | Written | Semitones above the root | How it often sounds |
|---|---|---|---|
| Dominant seventh | C7 | 0, 4, 7, **10** | tense, leaning on the next chord; the plain chord of the blues |
| Minor seventh | Cm7 | 0, 3, 7, **10** | a minor chord, softened |
| Major seventh | Cmaj7 | 0, 4, 7, **11** | a major chord, a little dreamy |
| Diminished | Cdim | 0, 3, **6** | unstable, a step on the way to somewhere |

How common they are depends on the music. In the 93 songs with published chords used below, major and minor chords fill 71 % of the time in pop and rock and 22 % in jazz, where the dominant seventh alone fills 39 %.

Everything that *compares* chords, the [similar passages](across-songs.md#the-same-chords) and the [walks](walks.md#chords), uses the **plain chord** under the name: 12 major ones, 12 minor ones and *no chord*, **25** in all. C7 and Cmaj7 count there as C, Cm7 and Cdim as Cm.

## Two ways of reading them

| | Needs | Tells |
|---|---|---|
| **From the notes of the parts** | the song [separated](parts.md) | major, minor or none |
| **Heard by networks** | one or two small trained networks, downloaded when asked for | the same, better, and the four chords above |

The first way is the older one ([M44](../gui-plan/m44.md)). The second ([M46](../gui-plan/m46.md)) listens to the whole mix, so it needs nothing separated. A song uses the best it has:

1. what **Tsumugi and BTC** heard;
2. what **BTC** heard, with the **notes of the parts**;
3. what **BTC** heard;
4. the **notes of the parts**;
5. nothing: the song has no chords.

One use stays with the notes of the parts whatever there is: the chords shown for a [walk that mixes parts](mixed-walks.md) as it plays. That music is new, and no network has heard it.

## The networks

A trained network is a long chain of sums and products whose numbers have been adjusted on many hours of music until its answers match those of people. Both of these are *transformers* (Vaswani et al. 2017): each moment looks at the others in its window and decides how much each of them matters to it. For chords that is
apt, as a beat without its third can borrow it from the bar before. Both read a **constant-Q spectrum**, whose frequencies are spaced like the notes of a piano ([more](analysis.md#pitch-across-octaves)), and say at every instant how likely each chord is.

| | BTC | Tsumugi-Chords |
|---|---|---|
| By | Park et al. (2019); trained anew by Phan et al. (2026) for ChordMini | anime-song (2026) |
| Numbers | 3 million, a file of 36 MB | 17 million, a file of 68 MB |
| Listens to | mono, 22 050 Hz | stereo, 25 600 Hz |
| Spectrum | 144 bins, 2 to a semitone, in the song's own tuning | 312 bins, 3 to a semitone, from the piano's lowest A |
| Window | 10 s, overlapping by half | 30 s, of which the middle 20 s are kept |
| Answers | 10.8 a second | 25 a second |
| Kinds of chord | 14 | 62 |
| Runs on | the processor, with nothing to install | PyTorch, on a graphics card or, slowly, on the processor |
| Licence of the numbers | MIT | CC BY-NC 4.0: **non-commercial use only** |

**BTC** (*bi-directional transformer for chords*) has 8 layers. In each, two blocks work side by side, one looking only at what came before a moment and the other at what comes after. It was trained first on a thousand hours of music that an earlier network had labelled, then on published chords.

**Tsumugi** was taught to write down notes before it was taught chords, and it keeps that habit. Each step in time holds a small set of places: 78 for the bands of the spectrum, 88 for the keys of a piano and 4 where the chord gathers. Its 6 layers read by turns across the places of one step, which tells what sounds together, and along the
steps of one place, which tells how it lasts. Its spectrum also shows it, beside each frequency, the first five harmonics of that frequency, the attacks, and where in the stereo image the sound lies. The chords it learnt from are mostly of Japanese pop.

Their kinds of chord are gathered into **ten**, on the twelve roots, which with *no chord* makes **121** chances: major, minor, the three sevenths, diminished, and also sixths, minor sixths, augmented and suspended chords. The last four are found too seldom to be written, and count for the plain chord that they stand on.

**What is downloaded** comes from fixed addresses, and is used only if its SHA-256 is the one expected. A file of trained numbers can carry a program that runs when it is opened. 441Hz's reader (`chords/weights.py`) takes out arrays of numbers and refuses anything else, and the networks are run by 441Hz's own code, written after the published one. BTC gives the
published answers to the fifth decimal, and Tsumugi the published chord in 99.6 % of the moments. On a graphics card Tsumugi runs in half precision, 16 bits a number instead of 32, which is 1.8 times as fast and changes the chord of one beat in 2 500; a piece that overflows it is done again in full.

**What is kept** is the chance of every chord against time, not only the best one ([Storage](storage-and-cost.md#chords-heard)). It follows the clock and not the beats, so if an analysis finds other beats the song need not be heard again. And everything on the rest of this page is worked out when a song is shown, in about 10 ms.

## From chances to chords

`harmony.heard`.

**Joining the readers.** Let $`p_k(c)`$ be the chance that reader $`k`$ gives to chord $`c`$, one of the 121, at an instant. Its logarithm is averaged over the beat $`b`$, and the readers are added up with weights $`a_k`$:

```math
s_b(c) = \sum_k a_k\, \overline{\ln p_k(c)} .
```

Adding logarithms is multiplying chances, so a chord must convince every reader, and one that finds it impossible can veto it.

| What a song has | Tsumugi | BTC | Notes of the parts | $`g`$ (below) |
|---|---|---|---|---|
| Tsumugi and BTC | 0.6 | 0.7 | | 0.38 |
| BTC and the parts | | 0.85 | 0.25 | 0.45 |
| BTC alone | | 1 | | 0.45 |

The two networks correct each other: Tsumugi hears the plain chords of jazz better, but it hears sevenths everywhere, and BTC is the more careful one. Weights fitted to the songs, or a leaning of its own for each kind of chord, did no better on songs left out.

**The rounds.** Before anything is decided, the other rounds of the song are asked: [below](#with-the-other-rounds).

**The path.** One beat says little, and a chord mostly outlasts it. So the chords of a song are the likeliest path through its beats (Viterbi 1967) when a chord stays from one beat to the next with a chance of **0.05** and changes to any of the 120 others with the rest. That is a light hand, as the networks have already looked
at the seconds around. The chords last 4.5 beats in pop and 4.0 in jazz, against 4.2 and 3.0 in the published ones: quick changes are sometimes missed.

**How sure it is.** The **certainty** of a chord is its chance given all the beats of the song and not only its own, computed on the same model by the forward–backward algorithm (Rabiner 1989). Taken as they are the certainties would be too high, as two networks that listen to the same sound can make the same mistake and
seem to confirm each other. So they are worked out from $`g\, s_b`$ with $`g < 1`$, which flattens the chances and leaves their order. With the $`g`$ of the table, what is said is close to what is so. For Tsumugi and BTC together:

| Certainty | under 20 % | 20–40 % | 40–60 % | 60–80 % | over 80 % |
|---|---|---|---|---|---|
| Pop and rock: certainty on average | 18 % | 32 % | 51 % | 72 % | 93 % |
| right | 49 % | 58 % | 57 % | 76 % | **94 %** |
| share of the time | under 1 % | 3 % | 9 % | 17 % | 71 % |
| Jazz: certainty on average | 15 % | 31 % | 50 % | 71 % | 91 % |
| right | 14 % | 32 % | 51 % | 70 % | **84 %** |
| share of the time | 3 % | 15 % | 18 % | 23 % | 40 % |

This is what makes a reader that is often wrong still useful: it knows when. The certainty of the plain chord adds up those of all its kinds.

**When a seventh is named.** Let $`q`$ be the chance of the seventh, or of the diminished chord, if the plain chord under it is right, over the beats that the chord lasts. One would write the seventh when $`q > \tfrac12`$, but $`q`$ means different things in different music. Where it says 75 %, the seventh is there 82 % of the time in jazz and only 41 % in pop: perhaps
the networks hear sevenths that a voice or a guitar only passes through, and that people do not write down. The song itself shows which music it is, by the share $`m`$ of its time in which sevenths are heard: half in the median jazz recording, a tenth in pop. So $`q`$ is corrected by it,

```math
\mathrm{logit}\, q' = u_0 + u_1\, \mathrm{logit}\, q + u_2\, \mathrm{logit}\, m , \qquad \mathrm{logit}\, x = \ln \frac{x}{1 - x} ,
```

with $`u = (0.45, 0.27, 0.45)`$ for the two networks and $`(1.1, 0.24, 0.68)`$ for BTC, fitted with jazz and pop counting alike. The name is written when $`q' > \tfrac12`$, once for as long as the chord lasts, so that it does not flicker. Otherwise the plain chord stands alone.

## With the other rounds

`analysis/rounds.py`, [M47](../gui-plan/m47.md).

A tune mostly comes round. The verses of a song, the choruses of a jazz standard and the twelve bars of a blues go through the same chords again and again, and each time the players hide them in another way: a solo over them here, a missing bass there. So what the other rounds say at the same place helps to read a beat, as a
word that is smudged on one page can be read on another. (Mauch et al. 2009b did so for pop, where the sections were given.)

**Where the other rounds are** the chords themselves tell. Let $`p_b(c)`$ be the chances of the 25 plain chords at beat $`b`$, read a first time without this help. The 64 beats around two places of the song agree by

```math
G(b, b') = \frac{1}{64} \sum_{\substack{k = -32 \\ k \neq 0}}^{32} \sum_c p_{b+k}(c)\, p_{b'+k}(c) ,
```

the mean chance that they have the same chord. (At the ends of the song there are fewer beats, and under 48 they count in proportion.) A high $`G`$ is not enough: a song that rests on two chords is much alike everywhere. A tune that comes round makes a **ridge**: the agreement is high at one distance and falls when one of the two is moved by a few beats. So what counts is how far it rises
above its neighbours,

```math
R(b, b') = G(b, b') - \frac{1}{17} \sum_{j = -8}^{8} G(b, b' + j) .
```

**What they add.** The three highest ridges over **0.05**, at least 8 beats away, give their scores, averaged with $`R`$ as weights into $`\bar s_b`$. They are added to the beat's own,

```math
s'_b(c) = \frac{s_b(c) + \lambda_b\, \bar s_b(c)}{\sqrt{1 + \lambda_b}} , \qquad \lambda_b = 1 - \max_c p_b(c) ,
```

so a beat that is sure of its chord hardly listens, and one that is lost listens to the others as much as to itself. The root keeps the certainties about as honest as before. The path, the certainties and the sevenths are then found from $`s'_b`$.

**What it brings** is most where it is needed:

| Plain chord right, alone → with the rounds | Pop and rock | Jazz |
|---|---|---|
| Tsumugi and BTC | 86 → 86 % | 62 → **66 %** |
| BTC and the notes of the parts | 85 → 85 % | 56 → 59 % |
| BTC | 84 → 84 % | 55 → 58 % |
| Notes of the parts | 78 → 79 % | 42 → 46 % |

With the two networks 49 of the 68 jazz recordings gain and 10 lose. Bessie Smith's *Lost Your Head Blues*, Count Basie's *Doggin' Around* and Duke Ellington's *Ko-Ko*, which go round a blues or a song form many times, gain 15 points each. The most that is lost is 5, in Gene Krupa's *Rockin' Chair*. The numbers of the method were chosen on these same songs, but none of them is delicate: with windows of 24 to 96 beats, and one to four ridges, the gain in jazz
stays between 2.8 and 3.9 points. In the development library 7 % of the beats change their plain chord. Music that never comes round is left alone, as no ridge stands out: 4 % in Ornette Coleman, none in Cecil Taylor.

*Where it is not used.* The [similar passages](across-songs.md#the-same-chords) are compared by what each says by itself: with the rounds the first passage found is no more often right. And the chords of a walk that mixes parts, which is no song, have no rounds.

## The note under the chord

`harmony.lowest_notes`.

A chord is named after its root, and mostly the bass plays that root. Not always: when C goes to F by way of C with an E in the bass, the chord is still C, but the bass climbs C, E, F and the music leans forward. Musicians write it **C/E**, *C over E*. In the published chords below the lowest note is another than the root for
13 % of the time in pop and rock, and 2 % in jazz.

Tsumugi says this too. Beside the chord it gives, at every instant, the chance of each of the 12 notes to lie lowest, and of none. Taken at its word it flickers, as a bass that passes through a note on its way is not a chord on that note. So it is asked only along a chord that has been found already, and only for notes that belong there: the root, the third,
the fifth and the two sevenths. Any other note counts as *another*.

Let $`\ell_b(n)`$ be the chance that note $`n`$ lies lowest at beat $`b`$, its logarithm averaged over the beat as above. For the six answers $`j`$, which are the root, the four other notes and *another*, whose chances are added up, the score is

```math
t_b(j) = h \ln \ell_b(j) , \qquad h = \tfrac12 ,
```

where $`h`$ does what $`g`$ does for the chords: it keeps the reader from being too sure. The likeliest path through the beats of the chord, with a chance of **0.5** of staying on a note, cuts it into stretches. A stretch is given its note if that is not the root and its chance, given all the beats of the chord and averaged over the stretch, is over a half.
The chord itself, its certainty and its seventh stay as they were.

**Not where the bass walks.** In most jazz the bass goes up and down through the notes of a chord, one a beat, and nobody would write each of them as a chord of its own. The sevenths tell such music, as they do [above](#from-chances-to-chords): where they fill over **40 %** of a song's time, no lowest note is told.

| | Told, share of the time | Right when told | Lowest note right: always the root → with this |
|---|---|---|---|
| Pop and rock | 6.2 % | **79 %** | 83.6 → **87.8 %** |
| Jazz | 0.8 % | 33 % | 68.6 → 68.6 % |

So four in five are right in pop, and about four in ten of those that were published are found. The few that are told in jazz are mostly wrong. The numbers were chosen on these same songs. The certainty of a lowest note, multiplied by that of its chord, is on the careful side: where it promises 65 %, 84 % are right.

*Ways that did less well*: one note for the whole of a chord, and only its third or its fifth (told 4.1 % of the time, 84 % right, so it misses more); leaving out the sevenths (4.6 %, 80 % right); and the bass note that another network finds in the separated bass, which is right 70 % of the time ([New ideas §13.21](../new-ideas/instruments.md#1321-spike-notes-from-a-network-and-the-note-under-a-chord)).

*Where it is used*: in the names of the band in [Timelines](#the-band-in-timelines). Similar passages and walks compare plain chords, for which C/E is C. BTC does not tell the lowest note, and a song that Tsumugi heard before 28 December 2026 has to be heard again for it.

## From the notes of the parts

`harmony.chords`.

For a song that is separated and that no network has heard, the chords are read from the notes that [the program itself](analysis.md#pitch-across-octaves) finds in three of its parts. The bass often has the root, the guitar or the piano most of the chord, and the singer may be on any note, or on none of them. That is why the mix is a
poor place for the program to read it by itself, and why the three are read apart.

**What is read.** For each beat $`b`$ and each part $`p`$ (the rest, the voice, the bass), let $`v_{pb}(c)`$ be the strength of its notes of pitch class $`c`$ over all octaves, and $`V_{pb}`$ their sum. The beat is described by 36 numbers,

```math
x_{pb}(c) = \sqrt{\frac{v_{pb}(c)}{V_{pb} + 0.05\, \bar{V}_p}} ,
```

with $`\bar{V}_p`$ the 90th percentile of $`V_{pb}`$ over the song. The square root lets the quieter notes of a chord count, and the small constant keeps a part that hardly sounds from having an opinion.

**A score for each chord.** A chord sounds the same in every key, so it is learnt once. With $`\rho_r(x_b)`$ the same 36 numbers counted from the root $`r`$ instead of from C, the chord with root $`r`$ and quality $`q`$, major or minor, scores

```math
s_b(r, q) = \mathbf{w}_q \cdot \rho_r(x_b) + \beta_q ,
```

and a last score says that **no chord** sounds, from how faint the notes are. The chances of the 25 answers are $`p_b(k) = e^{s_b(k)} / \sum_j e^{s_b(j)}`$. What the fit found in the rest is what a harmony book says:

| Semitones above the root | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Major | **4.7** | −1.7 | 0.4 | −2.8 | **3.8** | −1.4 | −1.5 | **3.6** | −1.6 | −1.6 | 0.1 | −0.8 |
| Minor | **4.1** | −2.7 | 0.0 | **3.5** | −3.0 | −0.2 | −2.2 | **2.8** | −2.5 | −1.1 | 0.6 | −1.3 |

The weights of the bass are smaller and mostly on the root (1.7 and 1.6), and those of the voice are spread over the three notes.

**From beats to chords.** The path is found as above, over the 25 chords, with a chance of **0.2** of staying. The chords last 4.2 beats, against 4.1 in the published ones. The song's [other rounds](#with-the-other-rounds) help here too. The certainties are left as they are ($`g = 1`$): in pop they are off by some 4 points, but in jazz they promise 60 % where 46 % is right.

The weights were fitted to 22 songs of the Beatles and Queen whose chords are published (Mauch et al. 2009), minor chords counting double because they are four times rarer. Each song judged by weights fitted to the other 21, the plain chord is right **76 %** of the time: 82 % of the major chords, 54 % of the minor ones, and 74 % of the time
without a chord. From the whole mix it was 70 % ([New ideas §13.9](../new-ideas/instruments.md#139-spike-chords-from-the-parts)).

## How good they are

All the ways were judged on the same 93 recordings whose chords have been written down by people: 25 songs of pop and rock, most of them by the Beatles and Queen (Mauch et al. 2009; Burgoyne et al. 2011), and 68 of jazz, from King Oliver to John Coltrane (Eremenko et al. 2018). The figures are shares of the time, averaged over the songs. The **plain chord** is right when its root and
its major or minor are; the **name** when what the program writes is what was published, seventh or no seventh.

| | Pop and rock: plain chord | name | Jazz: plain chord | name |
|---|---|---|---|---|
| Notes of the parts | 79 % | 67 % | 46 % | 21 % |
| BTC | 84 % | 74 % | 58 % | 43 % |
| BTC and the notes of the parts | 85 % | 75 % | 59 % | 44 % |
| **Tsumugi and BTC** | **86 %** | **75 %** | **66 %** | **53 %** |

- **The pop figures flatter BTC**, which learnt from published collections that some of these songs belong to. No jazz set is named among the sources of either network, so the jazz is a fair test.
- **In jazz a third of the time is wrong**, even for the best. It varies much: from 95 % right in Jelly Roll Morton's *Dead Man Blues* and 91 % in Getz and Gilberto's *The Girl From Ipanema* to 16 % in Dizzy Gillespie's *Shaw 'Nuff* and 9 % in Charlie Parker's *Crazeology*. In those two the chord changes every beat and a half, and its players replace
  them as they go.
- **A name with a seventh is right about half the time**, in jazz and in pop. In jazz it is written over 60 % of the time, and most of its mistakes lie in the plain chord under it, which is right 63 % of the time. In pop it is written over 15 % of the time, the plain chord under it is right 87 % of the time, and what is wrong is mostly the seventh.
- A network of 677 million numbers, SheetSage2 (Jiang et al. 2026), did no better in jazz: 65 % for the plain chord, before its rounds were asked. It was left out: 2.7 GB to download, and much slower ([New ideas §13.11](../new-ideas/instruments.md#1311-spike-more-kinds-of-chords)).

**On the development library**, 680 songs, no chords are published to compare with, but the certainty can be read. With the two networks it averages 0.74, and is over a half 81 % of the time. It is about 0.8 in most pop and rock, 0.64 in John Coltrane, 0.59 in Art Tatum's solo piano and 0.53 in Charlie Parker. The four new names,
where the band has them, fill 21 % of the time: 82 % in Stan Getz, 62 % in Dorothy Ashby, 12 % in the Beatles and 3 % in Queen.

*Where they fail.*

- **The commonest mistakes are chords that share notes with the right one.** For the two networks, in jazz, the plain chord is one a fifth away 7 % of the time, the relative one (A minor for C major) 3 %, and the same root with the wrong third 2 %. In pop these are 2, 3 and 1 %.
- **A chord without a third** has neither major nor minor, and still gets one of them. Many metal riffs are only roots and fifths.
- **A passage without chords**, a drum solo or one line alone, is given one 18 % of the time in pop and 54 % in jazz, and here the certainty is no warning: it is then 60 to 65 % on average. But such passages are rare, 3.5 % of the time in pop and 6.4 % in jazz.
- **Other chords take the nearest name.** Sixths, suspended and augmented chords, ninths and what else is added above are written as the plain chord, or as the seventh they contain.
- **The lowest note is told only after Tsumugi**, and only in songs that are not full of sevenths. Elsewhere C over E in the bass is written C.
- **Blue notes**, sung between the minor and the major third, confuse the reader of the parts: *Fixing a Hole* is right only 46 % of the time with it.

## The band in Timelines

`gui/chord_band.py`.

The *hue* is the chord's place on the circle of fifths, as in the [portraits](portraits.md#colour), where a minor chord shares the place of its relative major: C major and A minor are both red. The *lightness* tells the two apart,
the minor one being darker; all major chords have one lightness and all minor ones another, set in OKLCH (Ottosson 2020), a colour space where equal steps look equal. The *height* is the certainty. (Faintness would have been the obvious way to draw a doubt, but a faint major chord looks like a minor one.) Under 50 % a chord goes without its name.

The colour and the height are always those of the *plain* chord, so a song keeps its look whichever way its chords are read. A seventh or a diminished chord is told by its **name**. Where that does not fit, a thin **mark** along the foot of the band stands for it, which in a whole song seen at once shows jazz from pop at a glance.

The [note under the chord](#the-note-under-the-chord) follows the name, *C/E*. Where only that note changes along a chord, it stands alone at its place, */B*, and the root written so, */C*, says that the bass is back on it. The name with its note needs more room, so it is the first to go when there is little.

---

← [A mix of a song's parts](mixing.md) · [Contents](index.md) · [Across songs and state statistics](across-songs.md) →
