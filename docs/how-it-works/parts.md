[How it works](index.md) › A song in four parts

# A song in four parts

Everything on the other pages is measured on the whole mix, and a mix hides who is playing. The loudness of a beat does not say whether
the drums stopped or the singer did; the [bass note](analysis.md#pitch-across-octaves) may be a kick drum's; the [tune](inside-one-song.md#the-tune) slips onto the guitar. Yet
the entry of a voice, or eight bars without drums, is often what a listener notices first. This page describes how a song is separated into its **drums**, its
**bass**, its **voice** and **the rest**, how the loudness of each is measured, how the tune, the bass note and the chords are read from them, and how far all that can be trusted. With a graphics card the rest can be opened further, into [the instruments of the song](instruments.md), and a third network can read [the notes](notes.md) of every part. Both have a page of their own; what is said here of the network and its scores is about the four parts alone.

Separating is **optional**. It needs a trained network, much more computing than the analysis, and room on the disk, so a song is separated only when asked to be
([Songs in four parts](../user-guide/parts.md) in the user guide). Nothing else in 441Hz depends on it: the spaces, the states and the ordinary walks are the same with parts or without.
The code is in `parts/`, which knows nothing of the window, `features/part_notes.py`, `analysis/parts.py` and `analysis/harmony.py`.

## The network

A mix is a sum. If $`x`$ is the song and $`s_p`$ its four parts, $`x = \sum_p s_p`$: one signal is known and four are wanted, so countless answers add up to the
same mix, and only knowing how drums, basses and voices sound tells the right one. The program's own clues (what is steady, what is struck, what is in the middle
of the stereo image) were tried first, and fall 4–9 dB short of a trained network ([New ideas §13.8](../new-ideas/instruments.md#138-spike-separating-the-parts)).

The network is **SCNet** (Tong et al. 2024), with the weights its author published. It works on the STFT of the stereo sound at 44.1 kHz, in frames of **4 096** samples
every **1 024** (93 ms every 23 ms), and gives the complex spectrogram of each part, magnitude and phase, from which the inverse transform makes the sound. Three
ideas keep it small, 10 million parameters in a file of 43 MB:

- **Most of the sound is low.** The spectrum is cut in three bands, up to 3.9 kHz, up to 12.5 kHz and above, and an encoder shortens each along the
  frequencies in three steps, by **1**, **4** and **16** a step: the low band keeps its detail, the high one is summed up. A decoder undoes it.
- **Two directions, one after the other.** Between them, **6** layers of recurrent units read the summary first along the frequencies, which tells an instrument by
  its overtones, then along time, which tells it by how it moves.
- **Turns between time and rhythm.** Every other layer reads the Fourier transform of its input along time instead, where what repeats stands out.

It learnt from the songs of MUSDB18 (Rafii et al. 2017), whose true parts are known. These four parts are what the collection has, so every instrument must
go to one of them, and a trumpet that leads like a singer goes to the **voice** (with the [second network](instruments.md#two-networks-one-song) it does not). The four are found side by side and nothing makes them add up to the mix: on three songs
(*Burning Down the House*, Miles Davis's *Catembe*, Art Tatum's *Apollo Boogie*) what their sum misses lies 16, 17 and 21 dB below the song. (With the instruments, they do add up, by the way they are made.)

## A song in pieces

The network's memory grows with the length it is given, so a song goes through in pieces of $`L = `$ **28 s** that overlap by $`F = `$ **4 s** at least (`parts/scnet.py`). For a song of
length $`T > L`$ there are

```math
K = \left\lceil \frac{T - F}{L - F} \right\rceil \text{ pieces, starting at } a_k = \frac{k\,(T - L)}{K - 1}, \qquad k = 0, \dots, K - 1 .
```

They are spread evenly from the first sample to the last, instead of one after another with a last one half empty, because the network does better the more music it
hears round each moment. With $`\hat{s}_{p,k}`$ the part $`p`$ found in piece $`k`$, the pieces are joined by a weighted mean,

```math
\hat{s}_p(t) = \frac{\sum_k w_k(t)\, \hat{s}_{p,k}(t)}{\sum_k w_k(t)},
```

where the weight $`w_k`$ is 1 inside piece $`k`$, rises in a straight line over its first 4 s and falls over its last 4 s (but for the start and the end of the song), so that one piece gives way to the next without a step.
What no later piece can change is written to the disk at once, and an hour-long song needs no more of the four parts in memory than a short one.

## Card or processor

A graphics card separates some ten times as fast as a processor, but not everybody has one that can, so there are two ways to run the same network (`parts/engines.py`):

- on the **processor**, with ONNX Runtime, a few songs at once: as many as fit on 60 % of its threads, which is where more of them stop gaining, and in the free memory at 4 GB a song;
- on a graphics **card**, with PyTorch, in half precision, which is 1.6 times as fast (a piece that overflows it is done again in full), and two songs at once, one being read or written while the other is separated.

They sound the same: the differences between them lie 46–59 dB below the parts. PyTorch takes several gigabytes and its right build depends on the
card, so it may live in **another Python** than the program's. The separation runs in processes of its own (`parts/run.py`, `parts/worker.py`), which has other uses: a cancel is
immediate, the memory is given back, and a file or a driver that crashes one costs a single song.

The network's file is downloaded the first time, from a fixed address, and used only if its SHA-256 is the expected one. From then on nothing leaves the
computer or comes into it.

## How good it is

The parts were judged on 50 songs of MUSDB18 kept for that, by the **scale-invariant signal-to-distortion ratio** (Le Roux et al. 2019), which compares an estimate $`\hat{s}`$ with
the true part $`s`$ scaled to fit it best:

```math
\mathrm{SI\text{-}SDR} = 10 \log_{10} \frac{\lVert \alpha s \rVert^2}{\lVert \alpha s - \hat{s} \rVert^2}, \qquad \alpha = \frac{\hat{s} \cdot s}{\lVert s \rVert^2} .
```

At 0 dB there is as much error as music, at 10 dB a tenth of it. As it runs in 441Hz, the medians are **11.7 dB** for the drums, **9.0** for the bass, **5.9** for the rest and **10.8** for the
voice. The rest is the hardest: it is whatever the others are not, and gets their errors too. Demucs (Défossez 2021), much better known and larger, does as well on the same songs (10.8, 9.1, 5.3 and 9.5 dB, in a run where SCNet
gave 11.3, 8.7, 5.6 and 10.7), but its weights are offered for scientific purposes only.

## How loud each part plays

The sound of the parts is kept, but what the views read is how loud each is (`analysis/parts.py`). While a song is separated, the mean square of each part, and of the mix, is
taken over every **0.1 s** and stored beside the sound. The grid is one of time, not of beats, so that it outlives a change in how beats are found.

Let $`e_p(t)`$ be that power for part $`p`$, and $`\bar{e}`$ the mean power of the whole mix over the song. Over a beat that starts at $`t_b`$ and lasts $`d_b`$, the part's **level** is

```math
\ell_{pb} = \max\!\left(-60,\ 10 \log_{10} \frac{1}{\bar{e}\, d_b} \int_{t_b}^{t_b + d_b} e_p(t)\, dt \right) \text{ dB},
```

so that at 0 dB the part is as loud there as the song is on the whole. Dividing by the song's own loudness makes a quiet record and a loud one comparable, and averaging the power rather than
the decibels keeps one silent instant from pulling a beat down.

A part **plays** where its level over half a second is above **−30 dB**, and the share of the song's half seconds in which it does is a [song statistic](song-statistics.md#sound-harmony-tune-and-parts). A
threshold is needed because no part is ever quite silent: a little of the others always leaks into it.

Against the true parts of the 50 songs, a minute of each:

| | Drums | Bass | Rest | Voice |
|---|---|---|---|---|
| Level over half a second, median error | 0.4 dB | 0.5 dB | 0.8 dB | 0.4 dB |
| Plays or not, told right | 99 % | 96 % | 99 % | 97 % |

The levels are thus more reliable than the sound itself: an error at a tenth of a part's power is easy to hear, and changes its level by less than half a decibel.

*Where it fails.* The **voice** says that something leads as a voice does, not that someone sings. By the level alone, 64–66 % of *Catembe* has a voice, which is a trumpet, and 86 % of Kala Ramnath's
*Meera Bhajan*, a violin. A second network, trained to name instruments, tells the trumpet from a singer but misses choirs, and gets hardly more moments right on songs with marked voices
(94.5 % against 93.8 %), so it was left out. In music without any of the three, such as Art Tatum's solo piano, all is in the rest, as it should be.

## The river of the band

`analysis/river.py`, `gui/river.py`; the *River* and *Shares* tracks of Timelines, and the *River* of [songs side by side](portraits.md#songs-side-by-side) (`gui/river_view.py`).

The rows of *who plays* answer whether a part plays at some moment. How the band is made up, who fills the sound and who only colours it, is harder to see in rows that are all equally high. In the **river** each part or instrument is a stream as wide as it is loud, one lying upon another round a middle line. Pictures of this kind are called *streamgraphs* (Byron & Wattenberg 2008). The river as a whole is as wide as the band is loud, so it narrows in a quiet
verse and swells in the chorus.

**How wide.** The width of part $`p`$ at beat $`b`$ is its amplitude, from its level $`\ell_{pb}`$:

```math
w_p(b) = \begin{cases} 10^{\,\ell_{pb}/20} & \ell_{pb} > -30 \text{ dB} \\ 0 & \text{otherwise.} \end{cases}
```

It is 1 where the part is as loud as the song is on the whole, a third of that at −10 dB and a tenth at −20. In decibels themselves a part that one can hardly hear would be half as wide as the loudest.

**Where it lies.** With $`W(b) = \sum_p w_p(b)`$, the upper edge of the $`k`$-th stream from the foot, in a picture of height 1, is

```math
e_k(b) = \frac{1}{2} + \frac{1}{\max(W(b),\, H)} \left( \sum_{p \le k} w_p(b) - \frac{W(b)}{2} \right) .
```

- **River**: $`H`$ is almost the greatest width of the song, the 99.7th percentile of $`W`$ once it is averaged over a couple of beats. Taken from single beats, one loud hit made the whole river of *So What* half as high.
- **Shares**: $`H = 0.15`$, so that the streams always fill the height and show how the band is shared out, whatever its loudness. Only where hardly anybody plays do they not, or a rest would show who is loudest in it.

**Soft edges.** The widths are first averaged round each moment with a Gaussian window of 1.5 beats, or of 4 pixels if that is more, or the drums would tear the river into threads. So a whole song shows its shape, and a few bars show who enters when.

**One order.** The streams lie in the same order in every song: the drums and the bass at the foot, those who accompany in the middle, and those who sing and lead at the top. So two rivers can be compared, at the price of some waves that another order would spare.

**Every song has its own height.** In both views the fullest moment of a song fills the height, so two rivers side by side do not say which song is the louder. One height for all was looked into. With 1 the width of a part that is as loud as the song on the whole, the fullest moment is between 1.9 and 3.3 wide in eight songs of ten, and 2.5 in the median one. The extremes are Jelly Roll Morton's *King Porter Stomp*, for piano alone (1.3), and Holst's *Mercury*, soft but for a few moments (7.5). As every width is measured beside the song's own loudness, one height for all would show only how far a song swells beyond its own average, and would be read as how loud it is.

The instruments, with what is left, take the place of the rest. A walk has a river too, of the four parts. In a walk that [mixes parts](mixed-walks.md#its-timeline) these come from different songs, and every instrument that is heard has a stream. Several songs have theirs one under the other in [Timelines](inside-one-song.md#timelines-of-several-songs), or [side by side](portraits.md#songs-side-by-side). Drawing it takes about 10 ms, and moving the playhead over it 1 ms.

## Question and answer

`analysis/turns.py`, `gui/talk.py`; the *Question and answer* track of Timelines, the picture of that name [side by side](portraits.md#songs-side-by-side), and the statistic [*Turns*](song-statistics.md#sound-harmony-tune-and-parts).

In a blues the singer sings a line and an instrument answers it. In much jazz the whole band plays a phrase and one player replies. The ear follows such a conversation at once, but in the river it is lost among everybody else who plays. This picture puts two **sides** of the band face to face, one above a line and the other below it, each as wide as it is loud. They are bright where they take turns, that is, where one grows loud as the other falls silent.

**How much they take turns.** The level of side $`A`$ is that of its parts together, their powers added, and no lower than the −30 dB under which nobody plays:

```math
a(b) = \max\!\left(-30,\ 10 \log_{10} \sum_{p \in A} 10^{\,\ell_{pb}/10}\right) \text{ dB},
```

smoothed with a Gaussian of **0.7** beats, or every breath would count as an answer. Let $`c(b)`$ be the same of the other side. In a window of **48** beats round each beat (twelve bars of four, a whole round of a blues) the two are compared:

```math
s(b) = \begin{cases} -\,\mathrm{corr}_{48}(a, c) & \text{if the standard deviation of both is above 4 dB there} \\ 0 & \text{otherwise.} \end{cases}
```

It is 1 where one goes up exactly as the other goes down, 0 where they have nothing to do with each other, and negative where they come and go together. Two sides **take turns** where $`s(b) > 0.6`$.

**Who is on each side** is not known beforehand, so it is searched for. Over a song of $`B`$ beats two sides talk by

```math
S = \frac{1}{B} \sum_{b=1}^{B} \max\bigl(2\,s(b) - 1,\ 0\bigr) .
```

Every pair of parts is tried, among those that are louder than −20 dB in more than 5 % of the beats. The drums are left out, as they play nearly all the time. The pair with the largest $`S`$ is kept. Then the part that raises $`S`$ most joins its side, and another after it, as long as $`S`$ grows by 2 % and 0.002 at least. The voice goes above the line, and in a song without one the side that lies higher in the river. If no pair ever takes turns, the two loudest parts are shown. All of it takes a millisecond a song.

It finds the famous conversations by itself: Bessie Smith and the cornet that answers her in *St. Louis Blues* and *Lost Your Head Blues*, who take turns in 88 % of the song, and Dylan's voice and harmonica in *Pledging My Time* (75 %). In *So What* it sets the bass against the piano and the saxophones, bright at the theme and at its return. The sides are only a proposal, and one's own can be chosen in their place.

**When it is clear.** Two parts that have nothing to do with each other also alternate now and then. Chance was measured by moving one side against the other by some random time: then 5 % of the songs take turns in more than a **tenth** of their length. So from a tenth on the turns are called clear, as they are in 255 of the 680 songs of the development library. With less, the picture says *No clear turns*.

**How it is drawn.** The widths are those of the [river](#the-river-of-the-band). Both sides have one scale, the 99.7th percentile of the wider one, so that the louder side is also the wider. The colours go from 0.28 of their strength to all of it as $`s(b)`$, averaged over 4 beats, goes from 0.25 to 0.6, or they would flicker.

*Where it fails.* Only loudness is compared. A singer and the band that plays between the verses count as a conversation, and so does one instrument that the networks have divided between two names. And two melodies that go on at the same time, each answering the other, as in a fugue, do not count, because neither falls silent.

## What is read from them

- The [Timelines](../user-guide/timelines.md) show *who plays* as four rows (and one more for each instrument), the level of each part as a curve, on one scale and beside every other measure, all of them as the [river](#the-river-of-the-band), two sides of them as [question and answer](#question-and-answer), and their notes as the [painted score](#the-painted-score), or better, [read by a network](notes.md).
- The [Song panel](inside-one-song.md#what-comes-back-of-each-part) shows where each part plays the same again.
- The [song statistics](song-statistics.md#sound-harmony-tune-and-parts) *Voice*, *Drums* and *Bass* are the shares above, with those of four [families of instruments](instruments.md#which-instruments-a-song-has) if these were separated too; *Bass comes back* tells how much of its line the bass repeats, and *Turns* in how much of the song [two sides answer each other](#question-and-answer). They can all be axes of the [Map](songs-as-points.md#axes-layout).
- The [portrait](portraits.md#parts-and-repeats) has a lane for each part outside its rim, and the [band wheel](portraits.md#the-band-wheel) a ring for each, with the places of the bar where it starts its notes.
- The player can play one part in place of the song. It changes the file under the playhead, about 10 ms of silence, which is why the parts have exactly the length of the song.
- The [Mixer](mixing.md) makes each of them softer or louder while the song plays, starting from the song itself.
- The Timelines' *Tune* and *Bass note* come from the voice and the bass, as the next section explains, and their *Chords* from all but the drums, if [no network has heard them](chords.md).
- [Walks that mix parts](mixed-walks.md) play the parts of different songs together, and choose them by their chords, their notes, their levels and their groove.
- Other walks can [let singers finish](walks.md#singers-finish): they change songs where the voice pauses.

The spaces, the states and nearly all the song statistics still read the whole mix, for every song. (The exceptions are those named here, and *Tune pitch* and *Tune comes back* where [who leads](instruments.md#the-tune-of-who-leads) is known.) If the notes of separated songs came from their parts, two songs could lie apart only
because one of them has been separated.

## The tune and the bass note

`features/part_notes.py`, `analysis/tune.py`; the *Tune* and *Bass note* tracks of Timelines.

In the mix the singer is one of many, and the line that follows [the tune](inside-one-song.md#the-tune) has to guess at each beat which note is whose. Alone, the voice has nobody to be mistaken for. So the bass, the rest and
the voice each go through the same [note estimate](analysis.md#pitch-across-octaves) as the mix, in the mix's tuning, and are averaged over the song's own beats. That is done once, in the background, and
[stored beside the parts](storage-and-cost.md#separated-parts). The song's instruments go through it too, and so do its [lead voice and its backing voices](instruments.md#lead-and-backing-voices), for the walks with more lanes that are [being built](../gui-plan/m58.md). The drums have no notes worth the name, so what is kept of them is [their hits](#the-hits-of-the-drums).

The line is then followed as in the mix: nine clues for every semitone, the chance $`p_t(q)`$ they give it, and the path that best joins the beats. Two things change, the range and the weights:

| | Range | Strongest weights |
|---|---|---|
| Tune, in the mix | D3 to D6 | its energy (2.92), energy a semitone below and above (1.89, 1.67) |
| Tune, in the voice | A2 to D6 | its height (−1.85: of two notes, rather the lower), the note's strength (1.81), energy a semitone above (1.03) |
| Bass note, in the bass | C♯1 to C4 | the note's strength (2.93), energy a semitone below (1.87), second partial (1.73) |
| Bass note, in the mix | C♯1 to C4 | its energy (3.72), second partial (2.94), the note's strength (1.85) |

The voice can be let down to A2 because no bass or guitar waits there to catch the line. The three new sets of weights were fitted once, to a minute of each of 50 songs of MUSDB18 (Rafii et al. 2017) separated by the program itself. The truth is the
pitch that `pyin` (Mauch & Dixon 2014), a tracker made for one voice alone, finds in the *true* voice and the *true* bass. On those songs, each judged by weights fitted to others, the line is within a semitone in this share of the beats:

| | Whole mix | The part alone |
|---|---|---|
| Tune, where someone sings | 58 % | **86 %** |
| Bass note, where a bass plays | 83 % | **91 %** |

For the bass the plain reading, the strongest low note, is right in 56 % of the beats of the mix and 75 % of those of the bass alone. Its usual mistake is an octave: the second partial of a bass string is often stronger than the note itself. The clues
bring that from 15 % of the beats down to 3 %. As they do well in the mix too, every song has a bass note, separated or not.

**Where a line comes from.** The part is read only where it [plays](#how-loud-each-part-plays); elsewhere there is a gap, so a tune that stops is a singer who stops. And a part that plays in **less than a fifth of the song** carries neither line. What the
network took for a voice in Holst's *Planets* or in Art Tatum's piano is a leak, now and then, so their tune is still read from the mix. Of the 542 songs the development library had when only the four parts were separated, 452 had a voice that carries the tune
and 371 a bass that carries the bass note.

**Per frame**, the voice and the bass are analysed again from their stored sound, 0.6 s each for a song of four minutes. The mix is analysed first, so the line is drawn by beats for a moment, then by frames.

*Where it fails.* The tune is the voice's, so a guitar solo in a sung song is a gap, where the tune of the mix often followed it. If the song's instruments are separated too, there is no gap: the tune is then the line of [whoever leads](instruments.md#who-leads), and the voice is one of the candidates. A choir, or two singers, is still one line. And whatever the network got wrong is wrong here too.

## The hits of the drums

`features/hits.py`.

To tell whether the drums play the same again, one must know what they play. They have no notes; what there is to describe is what is hit, when, and how hard. At each frame $`t`$ (46 ms of sound, every 6 ms) and in each of three bands of frequency $`k`$, the **rise** is how much louder the sound has become since the frame before,

```math
r_k(t) = \frac{1}{|k|} \sum_{m \in k} \max\bigl(L_m(t) - L_m(t - 1),\ 0\bigr) ,
```

with $`L_m`$ the level of mel band $`m`$ in dB, none lower than 60 dB under the song's loudest, so that the noise of the stored sound in a pause is no hit. The bands are below 150 Hz, up to 2.5 kHz and above, roughly where the kick, the snare and the cymbals are.

Each beat is divided into **12** places, the first on the beat itself, and each place keeps the strongest rise that is nearer to it than to the next one. The rise of a hit comes 15 ms before the hit is heard, as the window begins to hold it, and a beat [starts 8 ms before its own hit](analysis.md#segments). Both are allowed for, so the hit that a beat was placed at falls in the middle of its first place. That makes 36 numbers a beat. Twelve can be divided by four and by three, so sixteenths, triplets and swing all fall on a place.

Of the ways that were tried, this one tells best what drummers repeat. Two passages of 8 beats from the same part of a song's form are more alike than two from different parts in 64.5 cases of 100, against 61 for the [groove](analysis.md#the-percussive-part-and-the-groove) stored of the mix, and places a whole number of bars apart more than others in 64.5, against 61 again
([New ideas §13.17.2](../new-ideas/instruments.md#13172-how-to-keep-the-drums-hits)). The numbers are low because a drummer often plays the same in the verse and in the chorus.

The hits are read with the notes, a third of a second a song. They are what the Song panel compares to show [what comes back](inside-one-song.md#what-comes-back-of-each-part) of the drums, and the three inner rings of the [band wheel](portraits.md#the-band-wheel).

## The starts of the notes

`features/hits.py`, `features/part_notes.py`.

How a band plays *together* lies in the moments at which each one comes in: the bass on the first beat, the guitar between the beats. The note estimate does not tell them. It says which notes sound, not when one is struck again, and it is kept by beats. But a note that starts is a sudden rise of loudness, as a hit of the drums is, so it is heard in the same way: at each frame the mean of the three rises,

```math
r(t) = \tfrac13 \sum_{k=1}^{3} r_k(t) .
```

Only its **peaks** count, those that nothing within **35 ms** on either side exceeds, or a note would also light the place beside its own. Each of the 12 places of a beat keeps the strongest of them, so each part has 12 numbers a beat.

It was tried on 20 songs whose notes are known (BabySlakh, Manilow et al. 2019), separated by the program as any other song, and on 19 jazz solos of the library that the Weimar Jazz Database has written down (Pfleiderer et al. 2017). The AUC is the chance that a place where a note starts has a stronger rise than one where none does (50 % is guessing). The other number is the correlation of the average bar, which is what the [band wheel](portraits.md#the-band-wheel) draws, with the true one:

| Part | AUC | Average bar |
|---|---|---|
| Bass | 97 % | 0.92 |
| Piano | 94 % | 0.92 |
| Acoustic guitar | 91 % | 0.87 |
| Electric guitar | 91 % | 0.84 |
| Trumpet | 94 % | 0.75 |
| Real solos of saxophone and trumpet | 84 % | 0.75 |
| Synthesiser | 65 % | 0.38 |
| Voice (a sampled choir) | 68 % | 0.29 |
| Woodwinds | 64 % | 0.02 |
| Violins | 59 % | 0.01 |

It reads well what is struck, plucked or blown hard, and hardly what **swells**: strings, soft woodwinds and pads. These songs have no real singer. Those of the RWC collection do, and there, [judged more strictly](portraits.md#the-band-wheel), a singer's average bar has 0.65 and a bass's 0.84. Seven other ways were tried, among them one that forgives a vibrato (Böck & Widmer 2013). None does better, and following the program's own notes does worst. A trained network does better: if one has read [the notes of the parts](notes.md), the band wheel takes their starts instead, and the strings and winds light up.

As with the hits, the time by which a rise comes early is allowed for. It matters, as a place lasts only 42 ms at 120 beats a minute: before a beat's own head start of 8 ms was counted too, 46 % of the hits of the snare near a beat fell on its very place, and now 58 % do (57 songs).

## The notes at quarters of a beat

`features/fine_notes.py`.

For chords and tunes one reading a beat is enough. To draw what a soloist plays it is not, as two or three notes a beat are common in jazz. So the notes of each part are kept a second time, averaged over each quarter of a beat. Of 22 solos that the Weimar Jazz Database has written down, this much is found:

| Steps a beat | Written notes that appear | Time with the right note |
|---|---|---|
| 1 | 37 % | 48 % |
| 2 | 51 % | 59 % |
| 3 | 58 % | 64 % |
| **4** | **63 %** | **67 %** |
| 6 | 67 % | 69 % |

Four steps give most of what can be gained. To save room, the strength of a note is kept as its share $`h`$ of the level of its part, in one byte, $`127 \sqrt{h}`$, and what is under 2 % is left out. A song grows by some 100 kB.

With them goes the **line** of each part, the one note it plays if it plays one at a time, followed step by step as [the tune and the bass note](#the-tune-and-the-bass-note) are. The networks sometimes leave a bass note without its lowest partial, and then the line finds a note that no bass has. So a note below **E1**, the lowest string of a double bass, whose octave is more than 15 dB louder is taken an octave up. Of 1 864 notes of BabySlakh's basses that moves none.

A network reads [the notes of the parts](notes.md) better than this, if it is asked. These stay all the same. They are there for every separated song, with a graphics card or without, and what is compared from song to song is measured by them.

## The painted score

`analysis/score.py`, `gui/score.py`; the *Painted score* track of Timelines and the picture of that name [side by side](portraits.md#songs-side-by-side).

A score says who plays which note, and when, but one must have learnt to read it. The roll of a player piano says the same to anybody: time runs to the right, high notes lie high, and a long note is a long bar. Coloured by instrument, such rolls have long made music visible to listeners who read none (Malinowski 1990). The painted score is one drawn from the separated parts, with the notes of [who leads](instruments.md#who-leads) bright and thick, and the others behind them.

**Whose notes.** Those of the bass, the voice and the instruments, or of the rest while its instruments are not known. In a song with [backing voices](instruments.md#lead-and-backing-voices) whose finer notes have been read, the voice's are those of the lead, and the backing voices are one more part, in a green of their own. The drums have none, and what is left is nobody's.

**Who read them.** There are two readers, and a song has all its notes from one of them. If a network has read [the finer notes](notes.md), those are drawn, unless the tick **Finer notes** is taken away. Else the program draws its own, [at quarters of a beat](#the-notes-at-quarters-of-a-beat).

### From the finer notes

Each note is drawn from its start to its end, and again when it is struck again. Overtones need no care, as the network has learnt to tell them from notes; what counts is told by [four rules](notes.md#which-notes-count). In the solo of *Bohemian Rhapsody* the runs of the guitar go up and down where the program's own notes give a cloud of specks, and at the opening of *Tubular Bells* all 30 notes of its pattern are there, round after round.

**How strong a note looks** says how loud its part is at the beat in which it starts, from its level $`\ell`$ beside the song:

```math
v = \mathrm{clip}\!\left(\frac{\ell + 30}{27},\ 0,\ 1\right) ,
```

0 where the part does not play, and 1 where it is at most 3 dB softer than the song on the whole.

**Who leads** is told by beats, and a note may begin or end between them. So a note is bright and thick if its part leads for more than half of its time. It is never cut.

**Less sure notes.** Of those that the network is less than **50 %** sure of, [about half are right](notes.md#how-good-they-are). They are drawn as **outlines**. A paler note would have said *softer*, and a thinner one *does not lead*. An outline takes room, 3 pixels of thickness and 4 of length at least; smaller notes are drawn as all others, and the mouse says how sure each is. They can also be drawn like the others, or left out.

### From the program's own

**Without overtones.** A string that sounds also sounds at twice, three times, four times its frequency, and the note estimate hears some of these as notes. Drawn, they would be a second tune that nobody plays.

- A part that plays **one note at a time** is drawn by its line, which leaves them out. For the bass of BabySlakh 91 % of the notes of the line are right, and 29 % of all the notes read; for the trumpet, 94 % and 38 %.
- A part that plays **chords** (the keyboards, the guitars and other plucked strings, and a rest that is not divided) keeps the notes with at least 5 % of its level and 15 % of the strongest note of the moment. Of those, one is dropped if there is a stronger one 12, 19, 24, 28, 31, 34 or 36 semitones below it, where its second to eighth partials lie. With the electric guitar, whose false notes are mostly overtones, that raises the notes that are right from 40 to 51 %. The piano (70 %) and the acoustic guitar (59 %) gain next to nothing.

**How strong a note looks** depends also on its share $`h`$ of its part's level, which is 1 on a line:

```math
v = \min\bigl(\sqrt{h},\ 1\bigr)\ \mathrm{clip}\!\left(\frac{\ell + 30}{27},\ 0,\ 1\right) .
```

What is under 0.06 is left out.

**Two finenesses.** From 12 pixels a beat on, the quarters are drawn, and below that the beats, or a whole song would be dust. By beats a line has the note on which it is longest. The median song has 970 notes by beats and 2 000 by quarters. A note goes on as long as it is there, but it is cut where its part begins or ceases to lead, so that only the share of the lead is bright.

### How high, and how far to trust it

In Timelines the notes drawn fill the height, two octaves at least. Side by side, every song goes from **C1** to **C7**, so that their heights can be compared. That leaves out more than 5 % of what is played in 34 of the 680 songs, always above.

*Where it fails.* The notes are guessed from the sound. Read them as a picture of who is where, and how they move, not as something to play from.

- **With the program's own notes**, three to five in ten of those of chords are wrong, and more than a third of the notes of a jazz solo are missing. A note struck again and again on the same pitch is drawn as one long note, as only the pitch is followed from step to step.
- **With the finer notes**, a tenth of those of a solo are missing, and the electric guitar remains the hardest ([more](notes.md#where-it-fails)). A singer who slides into a note gets only the note that is reached, where the program's own have some short ones on the way.

In a song that is separated into the four parts only, or in which [nobody is known to lead](instruments.md#who-leads), the voice stands for who leads.

A score takes some 30 ms to make, most of it to find who leads, and 4 ms to draw. The finer one is made faster, though it may have six times as many notes.

## The chords

The notes of the rest, the voice and the bass also give the **chords** of a song, major or minor, with how sure each is: right 76 % of the time on songs of the Beatles and Queen. Since [M46](../gui-plan/m46.md) small networks can listen for the chords instead, in the whole mix and better, so a song need not be separated for that. Both ways, and how far to
trust them, are on the page of the [chords](chords.md); this one is under [From the notes of the parts](chords.md#from-the-notes-of-the-parts).

What needs the parts all the same is a [walk that mixes them](mixed-walks.md): it plays them, and names the chords of what it plays from their notes.

---

← [Inside one song](inside-one-song.md) · [Contents](index.md) · [The instruments of a song](instruments.md) →
