[How it works](index.md) › The instruments of a song

# The instruments of a song

The [four parts](parts.md) of a song are few. In a rock song they are nearly all there is to tell apart, but in jazz the saxophone and the piano stay together in *the rest*, and Miles Davis's trumpet is taken for a *voice*, because the network was taught nothing else.
This page describes how a second, larger network opens the rest into the **instruments** each song has, how a song chooses its own, how the **backing voices** are told from the lead, and how the program finds out which of them **leads**, so that the [tune](inside-one-song.md#the-tune) can pass from a singer to a saxophone and on to a piano.

It is an option of the separation, *Four parts, the instruments and the backing voices* ([user guide](../user-guide/parts.md#the-instruments)), and for a graphics card only. A song separated so has the four parts as well, better ones, so all that reads them goes on as before.
The code is in `parts/pair.py`, `parts/instruments.py`, `parts/voices.py`, `parts/mega.py` and `parts/mega_model.py`, and for who leads in `analysis/lead.py`. The trials behind it are in New ideas [§13.13](../new-ideas/instruments.md#1313-spike-more-instruments-better-separated), [§13.17](../new-ideas/instruments.md#1317-spike-solos-hits-and-what-comes-back) and [§13.23](../new-ideas/instruments.md#13236-lead-and-backing-voices), and the plans are [M48](../gui-plan/m48.md), [M49](../gui-plan/m49.md) and [M58](../gui-plan/m58.md).
Measurements on the library are those of the 680 songs (52 hours) of the development PC, all separated with their instruments.

## The second network

The network is **Mega 53** (Solovyev et al. 2023, whose collection of networks it belongs to), a **BS-RoFormer** (Lu et al. 2023) that gives 53 sounds: instruments, groups of them, and pieces of the drum kit. It works on the STFT of the stereo sound at 44.1 kHz, in frames of **2 048** samples every **512**
(46 ms every 12 ms), and it is a transformer, a network in which every place of a sequence looks at all the others and takes from each as much as it finds useful (Vaswani et al. 2017). Three ideas make that possible for music:

- **Bands instead of frequencies.** The 1 025 rows of the spectrum are cut into **62** bands, narrow where instruments are told apart by single overtones (43 Hz each up to 1 kHz) and wide at the top (2.8 kHz), and each band at each moment becomes a vector of **256** numbers.
- **Two directions, one after the other.** **12** times over, each band is read along time, which tells how a sound goes on, and then each moment along the bands, which tells which overtones belong together.
- **Distances instead of places.** What matters is how far apart two moments are, not when they happen. So the vectors that are compared, $`\mathbf{q}`$ at place $`m`$ and $`\mathbf{k}`$ at place $`n`$, are first turned by an angle that grows with their place (Su et al. 2021). With $`R(m)`$ the turn of each
  pair of coordinates $`j = 0, \dots, 31`$ by $`m \, 10\,000^{-2j/64}`$,

```math
\bigl\langle R(m)\,\mathbf{q},\ R(n)\,\mathbf{k} \bigr\rangle = \bigl\langle R(m - n)\,\mathbf{q},\ \mathbf{k} \bigr\rangle ,
```

so their product depends only on the distance between them.

What comes out is common to all 53 sounds. Each has a **head** of its own, a small network for each band, that makes of it a mask $`M_a(f, t)`$, complex, so that it can move the phase too; and the sound is the inverse transform of the masked mix, $`\hat{s}_a = \mathrm{STFT}^{-1}(M_a \, X)`$.
The common part has 26 million numbers and each head 12, which makes a file of 1.4 GB, thirty times SCNet's. But only the heads that are asked for have to work.

It is written again for 441Hz with PyTorch alone, after its authors' code, and gives the same numbers: the difference lies 44–68 dB below the sound in pieces of 10 s. In longer pieces the published code does worse than it could: it numbers the moments in half precision, where whole numbers above 2 048 are rounded,
and after 24 s neighbouring moments begin to share a place. Numbered exactly, pieces of 28 s lose 0.5 dB in the bass instead of 3.

## Two networks, one song

`parts/pair.py`.

No network is best at everything. On the [50 songs](parts.md#how-good-it-is) whose true parts are known, SI-SDR against SCNet alone (mean change and its standard error, in dB):

| | Drums | Bass | Rest | Voice |
|---|---|---|---|---|
| Mega 53 alone | −5.3 ± 0.7 | +2.1 ± 0.5 | −3.3 ± 0.5 | +2.1 ± 0.2 |
| **The two together** | **0** | **+1.9 ± 0.3** | **+0.5 ± 0.3** | **+2.1 ± 0.2** |

So both are run, and each gives what it does well. With $`x`$ the song, $`d_1`$ and $`b_1`$ SCNet's drums and bass, and $`b_2`$ and $`v_2`$ Mega 53's bass and voice,

```math
\hat{d} = d_1, \qquad \hat{b} = \tfrac{1}{2} (b_1 + b_2), \qquad \hat{v} = v_2, \qquad \hat{r} = x - \hat{d} - \hat{b} - \hat{v} .
```

The mean of the two basses is as good as the better one and varies less from song to song. And as the rest is a difference, the four parts now **add up to the song exactly**, which SCNet's alone do not. From them the tune is within a semitone in 86.2 % of the sung beats instead of 85.2, and the bass note in 92.7 % instead of 91.3.

The greatest gain is not in the table. **The voice is now a singer's**: in 26 pieces without one, SCNet's *voice* had 4 % of the sound in jazz since 1959, 15 % in recordings from 1923 to 1945 and 92 % in Kala Ramnath's violin; Mega 53's has none in any of them.

What it learnt from has not been published, so it may have heard some of the 50 songs before.

## Which instruments a song has

`parts/instruments.py`.

The 53 sounds cannot be taken as they come. Many are the same sound twice: *keys* and *piano* agree wholly in songs that have both, and so do *guitar* and *electric guitar*. And all 53 always give something, a faint trace at least, whatever plays. So the question is which few of them a song is made of.

The answer is the **fewest that add up to it**. Leave out the outputs for whole groups and for the pieces of the kit, and **34** candidates $`\hat{s}_a`$ remain, voice, drums and bass among them. The set $`A`$ chosen is the one that makes

```math
J(A) = \frac{\bigl\lVert x - \sum_{a \in A} \hat{s}_a \bigr\rVert^2}{\lVert x \rVert^2} + c \, |A|, \qquad c = 0.01,
```

least. The first term is the share of the song's sound that the chosen ones do not explain, and each of them costs **1 %** of it, so it must explain at least that much by itself. A sound that is taken twice makes the difference grow, not shrink, so of two that are the same only one stays.

Written out, $`J`$ needs nothing but products. With $`g_{ab} = \hat{s}_a \cdot \hat{s}_b`$ and $`g_{ax} = \hat{s}_a \cdot x`$, divided by $`\lVert x \rVert^2`$,

```math
J(A) = 1 - 2 \sum_{a \in A} g_{ax} + \sum_{a, b \in A} g_{ab} + c \, |A| ,
```

and those are a table of 54 × 54 numbers, whatever the length of the song. The set begins empty. At each step the output is added, dropped or exchanged for another that lowers $`J`$ most, until nothing does, which takes a third of a millisecond. The table is filled from **six excerpts of 10 s**, spread evenly over the song: in 12 songs they gave the same
instruments as the whole song in 96 % (those shared among all named), against 78 % with one. Only the chosen ones are then separated for the whole length.

Neighbours that the network confuses are added up under one name that can be trusted, 13 in all, and an instrument with less than **2 %** of the song's sound is not worth a name:

| Family | Instruments | Songs that have each |
|---|---|---|
| Winds | trumpet; saxophone; woodwinds (flute, oboe, clarinet, bassoon, harmonica, accordion); low brass (trombone, French horn, tuba) | 97; 142; 97; 78 |
| Guitars | electric guitar; acoustic guitar; plucked strings (harp, banjo, mandolin, ukulele, dobro, sitar) | 277; 113; 48 |
| Keyboards | piano (and harpsichord); synthesiser; organ | 280; 71; 47 |
| Strings | violins (and violas); cellos | 72; 54 |
| | percussion (and timpani, marimba, bells, glockenspiel) | 71 |

What the instruments do not explain is kept as **what is left**, $`\hat{r} - \sum_i \hat{s}_i`$, so nothing is lost and the sum is again exact. In the library a song has 2.1 instruments besides voice, bass and drums: none in 2 % of the songs, one in 34, two in 29, three in 21, and more in 13.
The line-ups are right nearly wherever the band is known, in recordings of 1925 as well: saxophone and piano for John Coltrane in 12 of 12, piano for Art Tatum in 38 of 38, electric guitar for Meshuggah in 20 of 20.

## On the card

Both networks take pieces of **20 s** that share 4 s, joined [as those of four parts](parts.md#a-song-in-pieces). Mega 53 learnt from 10 s at a time and does as well up to 20; SCNet, which likes them longer, loses less than 0.1 dB. It runs in half precision, and a piece that overflows it is done again in full. The heads take their turns, so that the card never holds 53 answers:
the choice needs 2.1 GB of its memory and a song 2.8.

Two songs at once go about **30 times** faster than the music, so the 52 hours of the library took **1 hour and 45 minutes**, storing included ([Cost](storage-and-cost.md#separating-into-parts)). A processor would need longer than the music lasts, so there it is not offered.

## How good they are

An instrument out of thirteen is harder than a part out of four. It was judged where every instrument is known: in trios of real single notes (TinySOL; Cella et al. 2020) over real drums and basses, and in the 20 songs of BabySlakh (Manilow et al. 2019), played by samplers, with 6 to 16 parts each. The figure is the SI-SDR of the part that fits each true instrument best:

| | Four families, as the network gives them | **As a song chooses** |
|---|---|---|
| 60 trios | 0.8 dB, two instruments in one part for 71 % | **2.3 dB**, for 38 % |
| 20 songs of BabySlakh | −3.6 dB, 72 % | **−2.5 dB**, 47 % |

At 0 dB there is as much of the others as of the instrument itself. So an instrument is not as clean as a voice or a bass (9–12 dB); it can be followed by ear, and its level and its notes can be read, which is what 441Hz wants it for.

- **Whether it plays** is judged as for the [four parts](parts.md#how-loud-each-part-plays), above −30 dB beside the song over half a second. On BabySlakh that is right in **90 %** of the half seconds, for the families that were found.
- **The names are the network's guess.** Dorothy Ashby's harp is mostly *ukulele* to it (hence *plucked strings*), a choir of boys is *woodwinds* in some of Purcell's anthems, and Jimmie Noone's clarinet a *voice*. The sound is apart all the same.

## Lead and backing voices

`parts/voices.py`.

In many songs several people sing: one has the tune, and the others answer, hold long notes behind it or double it higher up. To sing the lead with the others still there, or to follow what these do, the *voice* has to be opened too.

Mega 53 also gives the **backing voices** by themselves, $`\hat{b}`$. As it runs for the instruments anyway, asking for one more sound takes no longer. The **lead voice** is the voice without them,

```math
\hat{l} = \hat{v} - \hat{b} .
```

So the two add up to the voice exactly, and the lead needs no file: whoever plays it or reads [its notes](parts.md#the-tune-and-the-bass-note) takes the one from the other. The network has an output for the lead as well, but that is no better. To eight singers of MUSDB18 (Rafii et al. 2017) two more voices were added, a third higher and a fourth lower, 6 dB softer. SI-SDR, medians in dB:

| | The whole voice as it is | $`\hat{v} - \hat{b}`$ | The network's own lead |
|---|---|---|---|
| The lead, while the others sing | 5.5 | **9.8** | 9.9 |
| The lead, while it sings alone | **13.2** | 7.0 | 6.9 |

The backing voices themselves reach 3.8 dB, less than a part and more than most instruments. The last row says why the **whole voice stays** as it is for all that used it before (who leads, the tune, the statistics): where one sings alone, dividing only does harm.

**Which songs have them.** The network gives something for the backing voices in every song: an echo, a breath, and now and then the lead itself. So the levels decide. Let $`L_j`$, $`B_j`$ be the power of the lead and of the backing voices in the half second $`j`$, and $`\bar e`$ the mean power of the song. Somebody sings in

```math
S = \bigl\{\, j : L_j + B_j > 10^{-3}\, \bar e \,\bigr\} ,
```

which is the [−30 dB](parts.md#how-loud-each-part-plays) of all parts. A song has backing voices if

```math
\frac{\bigl|\{\, j \in S : B_j > 10^{-1.2} L_j \,\}\bigr|}{|S|} \ge 0.1
\qquad \text{and} \qquad
\sum_{j \in S} B_j \le 0.5 \sum_{j \in S} (L_j + B_j) ,
```

provided that $`S`$ is at least **5 %** of the song. In words:

- **They are heard as such** in at least **a tenth** of the singing: no more than **12 dB** softer than the lead. A single singer is mostly 66 to 79 dB above what the network gives for the others.
- **They do not hold more than half of the voice.** If they do, the network has taken the lead for them. That is clear nearly always: in 60 songs heard whole, real backing voices hold 29 % at most (*Dream On* by The Chemical Brothers), and what is wrong 61 % or more, as in *Music Response* by the same and Massive Attack's *Spying Glass*.
- **Somebody sings at all.** In *Waltz New*, which Michel Petrucciani plays without a singer, the network took a few seconds for a voice, and some of that for backing voices. In instrumental jazz such moments are less than 2 % of a song, and in *Tubular Bells*, Part One, where there are voices, 8 %.

To ask that the backing voices be loud by themselves as well made no difference.

Some 155 of the 297 sung songs of the library have them, by an estimate from those 60. Of a song that has none only that is kept, so it is not looked for again.

**Songs separated before** have all the rest already, so only the voices are made, by Mega 53 alone, and only in the pieces of 20 s in which somebody sings, 83 in 100. That takes 0.4 of the time of a whole separation: 16 songs, 65 minutes of music, took 59 s instead of 143. They got the same answer as when separated anew, all 16, and the same levels.

## Who leads

`analysis/lead.py`; the *Tune* track of Timelines, the [portrait of who leads](portraits.md#the-portrait-of-who-leads) and the song statistics *Tune pitch* and *Tune comes back*.

With the trumpet no longer in the voice, somebody has to say who carries the tune of a jazz record. The loudest is not always the one: a piano that fills in between two phrases may be louder than the breath it covers. So the candidates $`i`$, the voice and the song's instruments, are weighed at every beat $`b`$ by several **clues**, each read over the **17** beats
around it, two bars to either side:

| Clue | Unit | Weight |
|---|---|---|
| How loud it is, beside the song | 10 dB | 0.44 |
| … beside the loudest of the others | 10 dB | 0.71 |
| How much of the time it plays | from 0 to 1 | 0.15 |
| How high its line lies, from F4 | octaves | 0.26 |
| … above the highest line of the others | octaves | 0.48 |
| How much of what it plays is in one note at a time | from 0 to 1 | 0.12 |
| What it is: voice, winds, bowed strings, percussion, guitars, keyboards | one of them | 1.60, 0.61, −0.04, 0.04, −0.33, −0.88 |

The last row says what everybody knows, that a piano mostly accompanies and a trumpet hardly ever does. With $`\mathbf{x}_i(b)`$ the clues and $`\mathbf{w}`$ the weights, the chance that $`i`$ leads is again that of a conditional logistic regression (McFadden 1974), one choice among those offered,

```math
p_i(b) = \frac{\exp\bigl(\mathbf{w} \cdot \mathbf{x}_i(b)\bigr)}{\sum_j \exp\bigl(\mathbf{w} \cdot \mathbf{x}_j(b)\bigr)} ,
```

and as a tune is not handed over at every breath, the leaders are the path $`i(b)`$ that maximises

```math
\sum_b \ln p_{i(b)}(b) - C \cdot \#\{\, b : i(b) \ne i(b - 1) \,\}, \qquad C = 16 .
```

A change has to pay for itself: another candidate must be better by $`C`$ in all, over the beats it takes over. Where the leader rests there is no tune, rather than somebody else's.

**How it was fitted.** Two collections mark who plays the solos of jazz records: JAAH (Eremenko et al. 2018) names the soloist of each section, and the Weimar Jazz Database (Pfleiderer et al. 2017) has solos written down note by note. The library has 67 of their recordings with a single soloist named somewhere, in 17 186 beats. The weights are fitted to them, but for one: few sing in those records, and a loud guitar would
have taken the tune from a soft singer elsewhere, so the voice's was raised by 1, at no cost to the solos.

**How good it is.**

- The leader is right in **92 %** of the beats, each song judged by weights fitted to the others. The loudest part would be right in 80 %, and without the clues of height, or without the kinds of instruments, 89 %. Of the errors left, some are of name only: the trombone in one of Ellington's records lies in the part called *trumpet*, and is followed there.
- Where someone sings, it is the voice: in the 314 songs sung for 40 % or more, it leads in **98.9 %** of the beats where it sounds.

### Solos of the bass and the drums

The bass and the drums are not among the candidates. They play nearly all the time and hardly ever lead, so a loud bass would take the tune from a soft trumpet. But they have solos, and without a rule of their own these went to whoever could faintly be heard meanwhile: the bass solo of Art Blakey's *Moanin'* to a "voice" that is not there.

When they do lead, the others are silent or nearly so, and the levels alone can tell. Let $`D`$, $`P`$, $`B`$, $`V`$ and $`R`$ be the power of the drums, the percussion, the bass, the voice and the rest, averaged over **9** beats. The drums, with the percussion, play a solo where they are 8 dB louder than everybody else together,

```math
10 \log_{10} \frac{D + P}{(R - P) + V + B} > 8 \text{ dB} ,
```

and the bass plays one where it is 10 dB louder than all who could lead, $`C`$ (the voice and the instruments), and at most 3 dB softer than what is left, $`N`$ (counted as no more than $`R - P + V`$):

```math
10 \log_{10} \frac{B}{C} > 10 \text{ dB} \quad \text{and} \quad 10 \log_{10} \frac{B}{N} > -3 \text{ dB} .
```

What is left may hide an instrument without a name, which then leads. But it may also hold a half of the bass itself, hence the 3 dB. Three more conditions keep chance out:

- a solo lasts at least **16** beats, and a pause of less than **8** does not end it;
- the soloist is no more than 20 dB below the song;
- in a drum solo the drums are no more than 10 dB below the percussion. Else the percussion may be a vibraphone, which has a tune.

In a bass solo the tune is the line of the bass. A drum solo has none, so there the tune breaks.

On the jazz records whose solos were marked by people, the rule finds 3 of 4 drum solos and 1 of 2 bass solos, and takes 0.06 % of the beats of the others. Six solos are few to judge by, but the library agrees: it finds 30 minutes of drum solos in 50 songs, such as *St. Thomas* and *Blue 7*, and 34 minutes of the bass in 58, such as the opening of *Haitian Fight Song*.
In rock and electronic music it also finds the places where the bass is left alone with its riff, as it should: nobody else leads there.

## The tune of who leads

The line of each candidate is read [as that of the voice is](parts.md#the-tune-and-the-bass-note), from the notes of its own part. The voice, the winds and the bowed strings share the weights made for a voice. Guitars and keyboards play several notes at a time, and of two notes those weights prefer the lower, which gives the bottom of a chord; theirs are the weights made for a whole mix,
which look higher up. On the known top notes of BabySlakh they are right in 42 % of the cases instead of 37 for guitars, and 32 instead of 21 for keyboards. A song in which those who lead play in less than a **fifth** of the beats has its tune read the old way.

So it is for every song. If a network has read the notes of its parts, an instrument that leads has a better line in the pictures, told [below](#from-the-finer-notes).

On 20 real solos written down by others, by Armstrong, Beiderbecke, Hawkins, Parker, Davis, Coltrane, Rollins, Henderson and others:

| The tune, read from | Within a semitone | Median pitch of the solo |
|---|---|---|
| The whole mix | 63 % of the beats | 2.2 semitones off, correlation 0.42 |
| **Whoever leads, as found** | **81 %** | **0.9 semitones off, 0.97** |
| The soloist's own part, if one knew it | 81 % | |

So knowing the soloist beforehand would gain nothing more, and the statistic *Tune pitch*, which said little of an instrumental song, now does.

In the library somebody is known to lead in 679 of the 680 songs; in 16 of them it is a voice alone, as in Purcell's anthems, where no instrument has a name. It is the voice in 40 % of the beats, winds in 22, keyboards in 16, guitars in 14, bowed strings in 4, and the bass, the drums and the percussion in about 1 each. In 459 songs at least two share the lead, with a tenth of it each. *So What* passes from Davis's trumpet to the two saxophones, the piano and at the end the bass, which has its theme, and *The Girl From Ipanema* from the singers to Stan Getz, the piano and back.

### From the finer notes

`analysis/top_line.py`.

The line above fails where an instrument plays several notes at a time. In a piano the strongest note is often an inner voice or the bass, while the tune is mostly on top. If a network has read [the notes of the parts](notes.md), the tune can be taken from there: it is the **highest** note that sounds.

Let the notes that count be $`n`$, each with its pitch $`q_n`$, from $`t_n`$ to $`t'_n`$. The top line at the moment $`t`$, in steps of a hundredth of a second, is

```math
q(t) = \max \bigl\{\, q_n : t_n \le t < t'_n \,\bigr\} .
```

Between two notes of a tune there is often a short gap, and in it the line would fall to a lower note that is still held. So over a gap of up to **0.05 s** between two higher notes the first of them goes on. Without that the line falls 27 times a minute, with it 12 times, and in written music it does 16 times.

Drawn by beats, the line needs one note for each. With $`T_b(q)`$ how long it is on the pitch $`q`$ during beat $`b`$, which lasts $`d_b`$,

```math
q_b = \arg\max_q\, T_b(q) \quad \text{if} \quad \sum_q T_b(q) \ge \tfrac15\, d_b ,
```

and otherwise there is a gap. Drawn per frame it is $`q(t)`$ itself, so each note starts where it starts, and no sound has to be analysed for it.

**How good it is.** On the 100 pop songs of RWC (Goto et al. 2002), whose notes are written down, against the highest written note, in this share of the beats within a semitone:

| | Songs | Line of the part | Highest note |
|---|---|---|---|
| Piano | 60 | 16 % | **72 %** |
| Electric guitar | 47 | 27 % | **43 %** |
| Acoustic guitar | 24 | 14 % | **46 %** |
| Synthesiser | 9 | 34 % | **44 %** |
| Organ | 3 | 38 % | **55 %** |
| *All 147 parts* | | 22 % | **56 %** |

Eight beats off, by chance, it would still get 25 %. In the 20 jazz solos it is right in 83 % of the beats instead of 81, which could be chance. But a beat is often longer than a note there. Moment by moment, in 21 solos, it is on the right note for 86 % of the time instead of 77. In *God Save The Queen*, where the line of the part wandered through an inner voice of the guitar, it plays the anthem's first verse note for note.

**Not for everything.**

- **A singer keeps the line of the part.** A voice glides, and a note does not: on RWC's sung beats that line is within a semitone in 87 %, and the network's notes in 79.
- **Who leads** is found as before, since the new lines do not help there (89.5 % of the beats right on the 67 records, instead of 92.0).
- **The statistics** *Tune pitch* and *Tune comes back* go on as before, so that they mean the same in every song. The new line would move *Tune pitch* by 2.2 semitones on average, mostly up.

The tick **Finer notes** goes back to the line of the part. It is there only where it changes something: in songs with instruments whose notes have been read.

## A colour for each

`gui/part_colours.py`.

Every picture that shows who plays gives an instrument the same colour: the rows and curves of Timelines, the [river](parts.md#the-river-of-the-band), [question and answer](parts.md#question-and-answer), the [painted score](parts.md#the-painted-score), the [portrait of who leads](portraits.md#the-portrait-of-who-leads), the [band wheel](portraits.md#the-band-wheel) and [what comes back](inside-one-song.md#what-comes-back-of-each-part). So an instrument that has been learnt in one is known in the others.

The voice, the bass, the drums and the rest have the colours of the [portrait's lanes](portraits.md#parts-and-repeats), and what is left is grey, as nobody knows what it is. The lead has the green of the voice, and the backing voices a duller one. The other thirteen had to meet two wishes that pull apart. Instruments of one family should have near colours, so that all winds look like winds; and instruments that play together should have colours that nobody confuses. So they were
searched for by a program: each within the hues of its family, in OKLCH (Ottosson 2020), so that those found together in many songs differ most, both to normal eyes and to colour-blind ones as simulated by Machado et al. (2009). The winds are spread wider than a family should be, since they take their solos one after another.

Any two that share 20 songs or more are at least 11.4 apart (distances in OKLab, × 100, where 2 is about the least one can see); the closest are the electric guitar and the backing voices. To colour-blind eyes some stay close, most of all the bass and the voice (3.4). And nobody tells seventeen colours apart, although a song has only some six. So **a colour never stands alone**: the name is in the picture, in its legend or under the mouse.

## What is read from them

- **[Their notes](notes.md)**, by a third network, if it is asked. They serve the painted score, the tune and the band wheel.
- **[Timelines](../user-guide/timelines.md)**: *Who plays* has a row for each instrument of the song shown, under *The rest*, and the [river](parts.md#the-river-of-the-band) a stream. [Question and answer](parts.md#question-and-answer) tells which of them take turns, and the [painted score](parts.md#the-painted-score) draws their notes, with those of who leads bright. The *Tune* follows who leads, and the mouse names them. Drawn per frame, the instruments that lead are analysed again from their stored sound, as the voice is.
- **[The portrait of who leads](portraits.md#the-portrait-of-who-leads)** draws the tune of the whole song round a circle, and its ring plays a solo when it is clicked.
- **[The band wheel](portraits.md#the-band-wheel)** has a ring for each, bright at the places of the bar where its notes start.
- **[What comes back](inside-one-song.md#what-comes-back-of-each-part)** shows where each of them plays the same again.
- **[Songs side by side](portraits.md#songs-side-by-side)** compares who leads, what comes back, the band wheels, the rivers, the two sides and the scores of several songs.
- **[The player](../user-guide/window.md#the-player)** can play one instrument, or what is left, in place of the song. In the [Mixer](mixing.md) each has a slider, and [whoever leads](mixing.md#whoever-leads) one that goes from player to player. Both can do the same with the lead and the backing voices.
- **[Song statistics](song-statistics.md#sound-harmony-tune-and-parts)**: *Winds*, *Guitars*, *Keyboards* and *Strings*, the share of the song in which each family plays, *Tune comes back*, and *Turns*, which finds the two sides among the instruments; and from there the [Map](songs-as-points.md#axes-layout).
- **[Walks that mix parts](mixed-walks.md#who-plays)** can give the harmony and the tune to any of them: a trumpet over the piano of another song. An instrument takes the tune only where it leads its own.

In the lanes round a portrait and in a walk of whole songs the four parts stay: there the rows must be the same for all, and thirteen would be too thin to read. With [several songs in Timelines](inside-one-song.md#timelines-of-several-songs) each has its own instruments, told by their colours.

## Where it fails

- **An orchestra** is not made of soloists. In Holst's *Planets* some 40 % of the sound is given to no instrument, and strings are found in two of the seven. The network has an output for bowed strings in general, but it hardly hears them either, and takes the double bass of jazz records instead (70 % of the sound of *Mr. P.C.*), so it is left out.
  Much electronic music is in the same case. In the median song what is left holds 7 % of the sound, and in one song of five more than 15 %. There the statistics show an instrument family that was not found as not known, instead of 0 %.
- **An instrument may be missed.** In Joe Henderson's *Punjab* the saxophone was not chosen, so his solo has the wrong line.
- **Drums twice.** SCNet gives congas and the like to the drums, and Mega 53 to *percussion*. As what is left is a difference, they are then in it upside down, softly. It happened in 2 of 24 songs.
- **Equal partners are not told apart.** In Pavarotti's duets from *The Pearl Fishers* and *La bohème* both singers are the lead.
- **A lead may be taken for a backing voice**, for some lines or all through. If it is all through, the song counts as having none.
- **A solo may be missed** if the networks take the soloist for somebody else. In *I Got Rhythm* Slam Stewart plays his bass with the bow and hums along, and they hear a cello and a saxophone.

---

← [A song in four parts](parts.md) · [Contents](index.md) · [The notes of the parts](notes.md) →
