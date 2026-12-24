[How it works](index.md) › A song in four parts

# A song in four parts

Everything on the other pages is measured on the whole mix, and a mix hides who is playing. The loudness of a beat does not say whether
the drums stopped or the singer did; the [bass note](analysis.md#pitch-across-octaves) may be a kick drum's; the [tune](inside-one-song.md#the-tune) slips onto the guitar. Yet
the entry of a voice, or eight bars without drums, is often what a listener notices first. This page describes how a song is separated into its **drums**, its
**bass**, its **voice** and **the rest**, how the loudness of each is measured, how the tune, the bass note and the chords are read from them, and how far all that can be trusted.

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
go to one of them, and a trumpet that leads like a singer goes to the **voice**. The four are found side by side and nothing makes them add up to the mix: on three songs
(*Burning Down the House*, Miles Davis's *Catembe*, Art Tatum's *Apollo Boogie*) what their sum misses lies 16, 17 and 21 dB below the song.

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

## What is read from them

- The [Timelines](../user-guide/timelines.md) show *who plays* as four rows and the level of each part as a curve, on one scale and beside every other measure.
- The [song statistics](song-statistics.md#sound-harmony-tune-and-parts) *Voice*, *Drums* and *Bass* are the shares above, and can be axes of the [Map](songs-as-points.md#axes-layout).
- The [portrait](portraits.md#parts-and-repeats) has a lane for each part outside its rim.
- The player can play one part in place of the song. It changes the file under the playhead, about 10 ms of silence, which is why the parts have exactly the length of the song.
- The Timelines' *Tune* and *Bass note* come from the voice and the bass, and their *Chords* from all but the drums, as the next two sections explain.
- [Walks that mix parts](mixed-walks.md) play the parts of different songs together, and choose them by their chords, their levels and their groove.

The spaces, the states and the song statistics other than those three still read the whole mix, for every song. If the notes of separated songs came from their parts, two songs could lie apart only
because one of them has been separated.

## The tune and the bass note

`features/part_notes.py`, `analysis/tune.py`; the *Tune* and *Bass note* tracks of Timelines.

In the mix the singer is one of many, and the line that follows [the tune](inside-one-song.md#the-tune) has to guess at each beat which note is whose. Alone, the voice has nobody to be mistaken for. So the bass, the rest and
the voice each go through the same [note estimate](analysis.md#pitch-across-octaves) as the mix, in the mix's tuning, and are averaged over the song's own beats. That is done once, in the background, and
[stored beside the parts](storage-and-cost.md#separated-parts). The drums are left out, as they have no notes worth the name.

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
network took for a voice in Holst's *Planets* or in Art Tatum's piano is a leak, now and then, so their tune is still read from the mix. Of the 542 songs of the development library, 452 have a voice that carries the tune
and 371 a bass that carries the bass note.

**Per frame**, the voice and the bass are analysed again from their stored sound, 0.6 s each for a song of four minutes. The mix is analysed first, so the line is drawn by beats for a moment, then by frames.

*Where it fails.* The tune is the voice's, so a guitar solo in a sung song is a gap; the tune of the mix often followed it. A choir, or two singers, is still one line. And whatever the network got wrong is wrong here too.

## The chords

`analysis/harmony.py`; the *Chords* track of Timelines, for separated songs.

A **chord** is the few notes that sound together under a tune, named by its root, the note it is built on, and by its third: four semitones above the root in a **major** chord, three in a **minor** one, with the fifth, seven semitones up, in both. Its notes are shared out among the players: the bass
often has the root, the guitar or the piano most of it, and the singer may be on any note, or on none of them. That is why the mix is a poor place to read it, and why three parts are read apart.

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

**From beats to chords.** One beat says little, and a chord lasts longer than a beat. So the song's chords are the likeliest path through its beats (Viterbi 1967) when a chord stays from one beat to the next with a chance of **0.2** and changes to any of the 24
others with the rest. That is a light hand: the notes of a beat already decide most of it, and the chords last 4.2 beats, against 4.1 in the published ones.

**How sure it is.** The *certainty* of a chord is its chance given all the beats of the song and not only its own, computed on the same model by the forward–backward algorithm (Rabiner 1989).

**How good it is.** The weights were fitted to 22 songs of the Beatles and Queen whose chords are published (Mauch et al. 2009), minor chords counting double because they are four times rarer. Each song judged by weights fitted to the other 21, the name is right for

- **76 %** of the time: 82 % of the major chords, 54 % of the minor ones, 74 % of the time without a chord. From the whole mix it was 70 % ([New ideas §13.9](../new-ideas/instruments.md#139-spike-chords-from-the-parts));
- **91 %** of the half of the time in which it is surest.

The certainty can be taken nearly at its word:

| Certainty it gives, on average | 22 % | 41 % | 61 % | 82 % | 97 % |
|---|---|---|---|---|---|
| Right | 40 % | 49 % | 61 % | 76 % | 91 % |

**Other music.** Those 22 songs are pop and rock, and no other was measured, for want of published chords. What can be told is how sure the reader is. Over two songs of each album of the development library, its certainty averages 0.85 on *Sgt. Pepper's* and on the Lemon Twigs' *Everything Harmony*, 0.71 on Purcell's
funeral music, 0.55 on Art Tatum's *Tea For Two* and on Meshuggah's *Nothing*, and 0.50 on Jimi Hendrix's *Band Of Gypsys*. It is highest, 0.91, on the *Sacred Chants Of Shiva*, which rest on one chord for most of their length.

*Where it fails.*

- **There are only major and minor.** A seventh or a sixth is read as the triad it is built on; a diminished, augmented or suspended chord takes the nearest name. In jazz, where most chords have more than three notes, the name is a rough one.
- **A chord without a third has no quality**, and still gets one. Metal riffs are often roots and fifths, or one line: the four songs of Meshuggah looked at come out major 97 % of the time.
- **The commonest mistakes are chords that share notes with the right one**: a chord a fifth away (5 % of the time), the relative one, as A minor for C major (4 %), and the same root with the wrong third (3 %).
- **Blue notes**, between the minor and the major third, confuse it: the worst of the 22 songs is *Fixing a Hole*, 46 % right.

**In Timelines** the chords are a band (`gui/chord_band.py`). The *hue* is the chord's place on the circle of fifths, as in the [portraits](portraits.md#colour), where a minor chord shares the place of its relative major: C major and A minor are both red. The *lightness* tells the two apart,
the minor one being darker; all major chords have one lightness and all minor ones another, set in OKLCH (Ottosson 2020), a colour space where equal steps look equal. The *height* is the certainty. (Faintness would have been the obvious way to draw a doubt, but a faint major chord looks like a minor one.) Under
50 % a chord goes without its name.

---

← [Inside one song](inside-one-song.md) · [Contents](index.md) · [Across songs and state statistics](across-songs.md) →
