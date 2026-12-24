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
published answers to the fifth decimal, and Tsumugi the published chord in 99.6 % of the moments.

**What is kept** is the chance of every chord against time, not only the best one ([Storage](storage-and-cost.md#chords-heard)). It follows the clock and not the beats, so if an analysis finds other beats the song need not be heard again. And everything on the rest of this page is worked out when a song is shown, in about 8 ms.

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
| BTC and the parts | | 0.85 | 0.25 | 0.5 |
| BTC alone | | 1 | | 0.5 |

The two networks correct each other: Tsumugi hears the plain chords of jazz better, but it hears sevenths everywhere, and BTC is the more careful one. Weights fitted to the songs, or a leaning of its own for each kind of chord, did no better on songs left out.

**The path.** One beat says little, and a chord mostly outlasts it. So the chords of a song are the likeliest path through its beats (Viterbi 1967) when a chord stays from one beat to the next with a chance of **0.05** and changes to any of the 120 others with the rest. That is a light hand, as the networks have already looked
at the seconds around. The chords last 4.5 beats in pop and 3.9 in jazz, against 4.2 and 3.0 in the published ones: quick changes are sometimes missed.

**How sure it is.** The **certainty** of a chord is its chance given all the beats of the song and not only its own, computed on the same model by the forward–backward algorithm (Rabiner 1989). Taken as they are the certainties would be too high, as two networks that listen to the same sound can make the same mistake and
seem to confirm each other. So they are worked out from $`g\, s_b`$ with $`g < 1`$, which flattens the chances and leaves their order. With the $`g`$ of the table, what is said is close to what is so. For Tsumugi and BTC together:

| Certainty | under 20 % | 20–40 % | 40–60 % | 60–80 % | over 80 % |
|---|---|---|---|---|---|
| Pop and rock: certainty on average | 17 % | 32 % | 51 % | 72 % | 93 % |
| right | 37 % | 55 % | 64 % | 79 % | **96 %** |
| share of the time | under 1 % | 5 % | 12 % | 18 % | 65 % |
| Jazz: certainty on average | 15 % | 30 % | 50 % | 70 % | 91 % |
| right | 18 % | 35 % | 57 % | 71 % | **85 %** |
| share of the time | 6 % | 22 % | 21 % | 21 % | 31 % |

This is what makes a reader that is often wrong still useful: it knows when. The certainty of the plain chord adds up those of all its kinds.

**When a seventh is named.** Let $`q`$ be the chance of the seventh, or of the diminished chord, if the plain chord under it is right, over the beats that the chord lasts. One would write the seventh when $`q > \tfrac12`$, but $`q`$ means different things in different music. Where it says 75 %, the seventh is there 82 % of the time in jazz and only 41 % in pop: perhaps
the networks hear sevenths that a voice or a guitar only passes through, and that people do not write down. The song itself shows which music it is, by the share $`m`$ of its time in which sevenths are heard: half in the median jazz recording, a tenth in pop. So $`q`$ is corrected by it,

```math
\mathrm{logit}\, q' = u_0 + u_1\, \mathrm{logit}\, q + u_2\, \mathrm{logit}\, m , \qquad \mathrm{logit}\, x = \ln \frac{x}{1 - x} ,
```

with $`u = (0.45, 0.27, 0.45)`$ for the two networks and $`(1.1, 0.24, 0.68)`$ for BTC, fitted with jazz and pop counting alike. The name is written when $`q' > \tfrac12`$, once for as long as the chord lasts, so that it does not flicker. Otherwise the plain chord stands alone.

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

**From beats to chords.** The path is found as above, over the 25 chords, with a chance of **0.2** of staying. The chords last 4.2 beats, against 4.1 in the published ones. No correction is needed ($`g = 1`$): where the certainty is 41 % on average the chord is right 49 % of the time, at 61 % also 61 %, at 82 % 76 % and at 97 % 91 %.

The weights were fitted to 22 songs of the Beatles and Queen whose chords are published (Mauch et al. 2009), minor chords counting double because they are four times rarer. Each song judged by weights fitted to the other 21, the plain chord is right **76 %** of the time: 82 % of the major chords, 54 % of the minor ones, and 74 % of the time
without a chord. From the whole mix it was 70 % ([New ideas §13.9](../new-ideas/instruments.md#139-spike-chords-from-the-parts)).

## How good they are

All the ways were judged on the same 93 recordings whose chords have been written down by people: 25 songs of pop and rock, most of them by the Beatles and Queen (Mauch et al. 2009; Burgoyne et al. 2011), and 68 of jazz, from King Oliver to John Coltrane (Eremenko et al. 2018). The figures are shares of the time, averaged over the songs. The **plain chord** is right when its root and
its major or minor are; the **name** when what the program writes is what was published, seventh or no seventh.

| | Pop and rock: plain chord | name | Jazz: plain chord | name |
|---|---|---|---|---|
| Notes of the parts | 78 % | 66 % | 42 % | 20 % |
| BTC | 84 % | 73 % | 55 % | 41 % |
| BTC and the notes of the parts | 85 % | 75 % | 56 % | 41 % |
| **Tsumugi and BTC** | **86 %** | **75 %** | **62 %** | **49 %** |

- **The pop figures flatter BTC**, which learnt from published collections that some of these songs belong to. No jazz set is named among the sources of either network, so the jazz is a fair test.
- **In jazz more than a third of the time is wrong**, even for the best. It varies much: from 92 % right in Jelly Roll Morton's *Dead Man Blues* and 91 % in Getz and Gilberto's *The Girl From Ipanema* to 17 % in Dizzy Gillespie's *Shaw 'Nuff* and 9 % in Charlie Parker's *Crazeology*. In those two the chord changes every beat and a half, and its players replace
  them as they go.
- **A name with a seventh is right about half the time** (48 %), in jazz and in pop. In jazz it is written over 60 % of the time, and most of its mistakes lie in the plain chord under it, which is right 59 % of the time. In pop it is written over 15 % of the time, the plain chord under it is right 86 % of the time, and what is wrong is mostly the seventh.
- A network of 677 million numbers, SheetSage2 (Jiang et al. 2026), got only three points more in jazz. It was left out: 2.7 GB to download, and much slower ([New ideas §13.11](../new-ideas/instruments.md#1311-spike-more-kinds-of-chords)).

**On the development library**, 680 songs, no chords are published to compare with, but the certainty can be read. With the two networks it averages 0.70, against 0.65 from the notes of the parts, and is over a half 75 % of the time, against 68 %. It is about 0.8 in most pop and rock, 0.54 in Art Tatum's solo piano, 0.53 in John Coltrane and 0.41 in Charlie Parker. The four new names
are written 18 % of the time: 78 % in Getz and Gilberto's bossa nova, 53 % in Dorothy Ashby's jazz, 10 % in the Beatles and 3 % in Queen.

*Where they fail.*

- **The commonest mistakes are chords that share notes with the right one.** For the two networks, in jazz, the plain chord is one a fifth away 8 % of the time, the relative one (A minor for C major) 3 %, and the same root with the wrong third 3 %. In pop these are 2, 3 and 1 %.
- **A chord without a third** has neither major nor minor, and still gets one of them. Many metal riffs are only roots and fifths.
- **A passage without chords**, a drum solo or one line alone, is given one 29 % of the time in pop and 44 % in jazz, and here the certainty is no warning: it is then 60 to 65 % on average.
- **Other chords take the nearest name.** Sixths, suspended and augmented chords, ninths and what else is added above are written as the plain chord, or as the seventh they contain.
- **The lowest note is not told.** C over E in the bass is written C.
- **Blue notes**, sung between the minor and the major third, confuse the reader of the parts: *Fixing a Hole* is right only 46 % of the time with it.

## The band in Timelines

`gui/chord_band.py`.

The *hue* is the chord's place on the circle of fifths, as in the [portraits](portraits.md#colour), where a minor chord shares the place of its relative major: C major and A minor are both red. The *lightness* tells the two apart,
the minor one being darker; all major chords have one lightness and all minor ones another, set in OKLCH (Ottosson 2020), a colour space where equal steps look equal. The *height* is the certainty. (Faintness would have been the obvious way to draw a doubt, but a faint major chord looks like a minor one.) Under 50 % a chord goes without its name.

The colour and the height are always those of the *plain* chord, so a song keeps its look whichever way its chords are read. A seventh or a diminished chord is told by its **name**. Where that does not fit, a thin **mark** along the foot of the band stands for it, which in a whole song seen at once shows jazz from pop at a glance.

---

← [A song in four parts](parts.md) · [Contents](index.md) · [Across songs and state statistics](across-songs.md) →
