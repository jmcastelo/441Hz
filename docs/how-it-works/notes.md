[How it works](index.md) › The notes of the parts

# The notes of the parts

A song is made of notes: this pitch, from this moment to that one, by this player. The [parts](parts.md) and the [instruments](instruments.md) tell who plays, but the notes have to be guessed from their sound. The program does that by itself, from [how strong each pitch is in the spectrum](analysis.md#pitch-across-octaves), at every quarter of a beat. That is enough to tell chords and to follow a singer. But quick notes run together, a note struck again goes on as one long note, and overtones pass for notes. Of the written notes of 21 jazz solos, 58 % appear.

A trained network does much better, now that it can hear each part alone: 90 %. This page describes that network, how its answers become a list of notes, which of them count, and how often they are right. Everywhere else they are called the **finer notes**.

They are **optional**. They need a graphics card, songs that are separated, and somebody who asks for them ([user guide](../user-guide/parts.md#finer-notes)). Without them all goes on with the program's own notes.
The code is in `notes/`. The trials behind it are in [New ideas §13.21](../new-ideas/instruments.md#1321-spike-notes-from-a-network-and-the-note-under-a-chord), and the plan is [M56](../gui-plan/m56.md). Measurements on the library are those of the 181 songs (14.1 hours) that the development PC had at the end of 2026.

## The network

`notes/dettato_model.py`, `notes/dettato.py`.

The network is the one that finds the notes in **Dettato** (Mills 2026), a program that writes down recordings. It has 15.3 million numbers, in a file of 61 MB. It learnt from instruments played by a computer, from solo recordings and from singers, all of them free to use. It listens to one part at a time, mono, at 16 kHz.

**A lane for every key.** A melody a tone higher is the same melody. So a network should not have to learn each pattern of notes again for every pitch. Dettato's spectrum has three bins to a semitone. With $`P(k, t)`$ the power near the frequency $`f_k = 13.75 \cdot 2^{k/36}`$ Hz at time $`t`$ (every 10 ms), it is

```math
L(k, t) = \ln\bigl(P(k, t) + 10^{-5}\bigr) ,
```

and a step of three bins is a semitone everywhere. After two layers that look at neighbouring bins, each of the **88** keys of a piano has a lane of its own, with 368 numbers every 20 ms, and every lane is treated in the same way.

**Overtones within reach.** The third partial of a note lies 19 semitones above it, out of sight of a layer that looks at neighbours. Two things bring it near. The spectrum is given to the network eight times, moved each time so that another partial $`h`$ of a note lies on the note itself,

```math
L_h(k, t) = L\bigl(k + \mathrm{round}(36 \log_2 h),\ t\bigr) , \qquad h = \tfrac12, 1, 2, \dots, 7 ,
```

where $`h = \tfrac12`$, the octave below, tells whether the note is itself an overtone. (A ninth picture, of shorter pieces of sound, 32 ms instead of 128, tells better *when* something happens.) And in each of its layers a lane $`p`$ takes something from the lanes where its overtones and its neighbours are. With $`y_c(p, t)`$ the $`c`$-th number of a lane and $`w_{cd}`$ the learnt weights,

```math
z_c(p, t) = y_c(p, t) + \sum_{d \in D} w_{cd}\, y_c(p + d, t) , \qquad D = \{\pm 1, \pm 2, \pm 12, \pm 19, \pm 24, \pm 28, \pm 31\} \text{ semitones.}
```

**Near and far in time.** There are 15 such layers. Each also looks along its lane, some at the tenth of a second around, others at a whole second to either side. After every five of them come three ways of looking farther: every lane at all the others of the same moment, every moment of a lane at all the others in the window (both by the *attention* of a [transformer](instruments.md#the-second-network), Vaswani et al. 2017), and a memory that walks along each lane, forwards and backwards (a GRU; Cho et al. 2014).

**What it says.** Every 20 ms and for each key it gives three chances: that a note **starts** there, $`s`$, that one **sounds**, $`g`$, and that one **ends**, $`e`$. It gives them twice, the second time for another voice on the same key.

It is run by the program's own code, written after the author's, and gives the same numbers from the same sound. On the card it runs in half precision, and what that cannot hold is done again in full.

## From chances to notes

`dettato.decoded`.

**Windows.** A part goes through in windows of **8 s**, one every **4 s**. What they say of a moment is averaged, and the middle of a window counts most, as a moment at its edge lacks half of what surrounds it. With $`a_w`$ the start of window $`w`$ and $`h`$ a Hann window 8 s long,

```math
s(t) = \frac{\sum_w h(t - a_w)\, s_w(t)}{\sum_w h(t - a_w)} ,
```

and likewise for $`g`$ and $`e`$.

**Where a note starts.** At each peak of $`s`$ of at least **0.25** (0.3 for the second voice). Of two peaks on one key within 60 ms only the higher counts. The moment is read between the frames, or every start would be up to 10 ms off:

```math
t^{*} = t + \frac{s(t+1) - s(t-1)}{2\,\bigl(s(t) - \min(s(t-1),\, s(t+1))\bigr)} \text{ frames.}
```

**Where it ends.** At the first of these: a peak of $`e`$ of at least **0.3**; a moment from which $`g`$ stays under **0.4** for two frames; or the next start on the same key. So a note that is struck again is two notes.

**How sure it is.** The chance $`s`$ at its start. It is kept with the note, and [means what it says](#how-good-they-are), more or less.

These limits are the author's, and were left as they are.

## In tune first

`dettato.tuning`, `dettato.in_tune`.

All the music the network learnt from was in tune with A = 440 Hz. Many records are not: some orchestras tune higher, and an old tape may run fast or slow. When seven of the jazz solos were raised by 30 cents, a third of a semitone, 74 % of their starts were right instead of 87, and at 42 cents 57 %. In the library 74 of the 181 songs are more than 10 cents off, and 17 more than 25.

So each part is measured first. In pieces of half a second, 16 of them a second, every pitch $`c`$ from 65 to 1 000 Hz (in cents from A 440) is as strong as its first six partials,

```math
S(c) = \sum_{h=1}^{6} 0.85^{\,h-1}\, \sqrt{\bigl|X(440\, h\, 2^{c/1200})\bigr|} ,
```

with $`X`$ the spectrum of the piece. The peaks of $`S`$, down to half of the highest, are the pitches that sound. What matters is not which notes they are, but how far beside a note they lie. So the 100 cents of a semitone are laid round a circle, and the pitches $`c_j`$, as heavy as their strengths $`b_j`$, are averaged there:

```math
z = \frac{\sum_j b_j\, e^{2\pi i\, c_j / 100}}{\sum_j b_j} , \qquad a = \frac{100}{2\pi} \arg z .
```

The part is $`a`$ cents too high, between −50 and 50, and $`|z|`$ tells how clearly: 1 if all pitches agree, near 0 if they lie anywhere, as those of a drum do. Under **0.12** the part is not asked, and the tuning of the whole song, known from its [analysis](analysis.md#pitch-across-octaves), is taken.

**Who decides.** A part tells its own tuning best: with it 82.3 % of the starts are right, with the song's 81.8 %. But near half a semitone, *too high* and *too low* are the same place on the circle. One part could be brought down and the next one up, and they would end a semitone apart. So the song, $`A`$ cents off, says which of the two it is:

```math
a' = a + 100 \cdot \mathrm{round}\!\left(\frac{A - a}{100}\right) .
```

From **10** cents on, the part is played $`2^{-a'/1200}`$ times as fast, which puts it in tune, and the times of the notes are put right again afterwards. The seven solos then have their 87 % again.

## Which notes count

`notes/rules.py`.

All that is heard is kept. What the pictures use goes through four rules, the same for every song.

- **Sure enough.** A note counts from a sureness of **0.3**. One limit for all the parts does as well as the best limit for each.
- **A voice sings one note at a time.** The network often hears several, for instance the note that is left and the one that is reached. Taken from the surest down, a note stays if it shares no more than half of its time, or of the other's if that is shorter, with any that already stays. That makes the starts of a singer right in 3 to 6 more cases of 100.
  Where there are [backing voices](instruments.md#lead-and-backing-voices), the lead's notes are read by themselves and take the place of the voice's. Those who sing behind it may be several, so they keep all their notes.
- **A bass plays one note at a time, the lowest, in the right octave.** Of notes that start together, the lowest counts, and none that begins on an overtone of the one that still sounds. And some basses are heard an octave too high, since their lowest partial is weak. The program's own [line of the bass](parts.md#the-notes-at-quarters-of-a-beat) knows the octave. So each note is moved by the $`o`$ of 0, −12 or 12 semitones with which, over the **10 s** around it, the notes are on that line for the longest. That adds 5 to 6 points.
- **Silence is silence.** A separated part is never quite silent: a faint rest of the others stays in it. The network tries to make sense of that, too. In the voice, 31 of 100 notes lay where nobody sings, and none of them was right. So with $`e_p(t)`$ the [power of the part](parts.md#how-loud-each-part-plays) in each 0.1 s, it is only listened to where

```math
e_p(t) > 10^{-4}\, P_{90}(e) ,
```

$`P_{90}(e)`$ being the song's own power where it is loud, the 90th percentile: where the part is less than 40 dB below that. The starts of the voice gain 5 points from it, those of the piano 2 and of the bass 1. And nearly a quarter of the music need not be listened to.

The **drums** have no notes, only [hits](parts.md#the-hits-of-the-drums), and what is left of the rest may be anything, so neither is listened to.

## How good they are

They were tried on 100 pop songs from the RWC collection (Goto et al. 2002), recorded by real singers and players, whose notes have been written down. The songs were separated as any other. A written note **appears** if the right note is there for 40 % of its time or more. A **start** is right if it lies within 50 ms of a written one of the same pitch, each used once; with $`k`$ such pairs among $`n`$ written and $`m`$ found, the score is

```math
F = \frac{2k}{n + m} ,
```

which counts both what is missed and what is made up. In per cent, the program's own notes first and then the network's:

| Part | Songs | Written notes that appear | Starts right (F) |
|---|---|---|---|
| Voice | 91 | 72 → **75** | 37 → **57** |
| Bass | 89 | 77 → **83** | 47 → **79** |
| Piano | 59 | 57 → **83** | 42 → **83** |
| Electric guitar | 43 | 36 → **63** | 12 → **44** |
| Acoustic guitar | 24 | 35 → **69** | 13 → **43** |
| Synthesiser | 8 | 44 → **71** | 23 → 32 |
| All of the rest together | 100 | 38 → **79** | 18 → **56** |

The same notes put seven seconds off would still get 14 to 33 % of the first and 2 to 11 % of the second, by chance.

- **Solos.** In 21 jazz solos written down note by note (Pfleiderer et al. 2017), 90 % of the notes appear and 82 % of the starts are right, against 58 and 51.
- **People do not agree wholly either.** In 40 recordings of single singers (vocadito; Bittner et al. 2021), written down by two people each, 67 % of the starts are right, 37 % with the program's own. The two people agree on 72 %.
- **Winds and strings** hardly occur in those 100 songs. In BabySlakh (Manilow et al. 2019), played by a computer, the time with the right note, scored in the same way, is 67 % for violins and 70 % for woodwinds, against 29 and 55.

**How sure it is means something.** Of 100 notes of each sureness, so many are right: they have a right start, or lie on a written note for half of their time.

| | 30–40 % | 40–50 % | 50–60 % | 60–70 % | 70–80 % | 80–90 % |
|---|---|---|---|---|---|---|
| Voice | 58 | 61 | 65 | 72 | 79 | 86 |
| Bass | 45 | 54 | 62 | 67 | 75 | 84 |
| Piano | 59 | 62 | 64 | 71 | 82 | 91 |
| Electric guitar | 41 | 45 | 49 | 52 | 58 | 69 |
| Acoustic guitar | 55 | 58 | 61 | 62 | 65 | 70 |

So those under a half are worth keeping, and worth telling apart, which the [painted score](parts.md#the-painted-score) does.

**In the library** the median song has 3 000 notes that count, a tenth of the songs under 450 and a tenth over 7 500. *Tubular Bells*, Part One, has 39 000. Less than half sure are 11 % of the notes of the piano, 13 of the bass, 18 of the saxophone, 32 of the voice and 33 of the electric guitar.

**What else was tried.** *Harmonica* (Ou et al. 2026) is made for one separated instrument at a time, and has 0.7 million numbers, a twentieth of Dettato's. It reads ten times faster than the music on one thread of a processor, so nobody would need a graphics card. For the bass it is as good, for the piano nearly. But it never learnt singing, and finds fewer of a singer's notes than the program's own reader does. A second network of Dettato's, which corrects the first, added nothing.

## What is read from them

- **[The painted score](parts.md#the-painted-score)** draws each note from its start to its end, and the less sure ones as outlines.
- **[The tune](instruments.md#from-the-finer-notes)**, where an instrument leads, is the highest of its notes. That is so in Timelines and in the [portrait of who leads](portraits.md#the-portrait-of-who-leads).
- **[The band wheel](portraits.md#the-band-wheel)** is bright at the places of the bar where notes start.

A picture takes a part's notes from one reader for the whole song, never half and half, and says which. In all three, the tick **Finer notes** goes back to the program's own, to compare.

**[Walks that mix parts](mixed-walks.md)** use them twice. They change song where [no held note is cut](mixed-walks.md#notes-that-finish), and when a [section comes back](shaping-walks.md#sections-that-come-back) they tell by these notes how alike two passages are.

**What does not use them**, because it was measured and nothing was gained:

- **Who sings.** A voice glides, and a note does not. In the 26 540 sung beats of RWC's songs, the program's own [line](parts.md#the-tune-and-the-bass-note) is within a semitone of the singer in 87 %, and Dettato's notes in 79.
- **Who leads.** It is found from how loud, how high and how often each one plays, and with the finer notes it would be right in 89.5 % of the beats instead of 92.0.
- **The [chords](chords.md)** that Tsumugi and BTC hear, which gain less than half a point from them.
- **The [statistics](song-statistics.md).** *Tune pitch* must mean the same in every song, whether its finer notes have been read or not. With them it would move by 2.2 semitones on average.
- **[What comes back](inside-one-song.md#what-comes-back-of-each-part)** in a song, and what fits together in a walk, are told beat by beat, by the program's own notes. Whether the finer ones would help there has not been measured.

## Where it fails

- **A singer who slides** into a note gets only the note that is reached.
- **Electric guitars and synthesisers** remain hard, with their distortion, chords and effects: the starts score 44 and 32 %.
- **Percussion** has little pitch. In half of the 29 songs that have it, the network hears 65 notes or fewer, so the pictures of rhythm keep to its hits.
- **What the separation got wrong** is wrong here too: a guitar that has leaked into the piano gives notes to the piano. What is loud enough to pass the rule of silence is read as played.
- **On a processor** the network takes longer than the music lasts, for each part, so there it is not offered.

What it costs is under [Storage, caching and cost](storage-and-cost.md#reading-the-finer-notes).

---

← [The instruments of a song](instruments.md) · [Contents](index.md) · [A mix of a song's parts](mixing.md) →
