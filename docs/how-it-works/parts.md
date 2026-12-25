[How it works](index.md) › A song in four parts

# A song in four parts

Everything on the other pages is measured on the whole mix, and a mix hides who is playing. The loudness of a beat does not say whether
the drums stopped or the singer did; the [bass note](analysis.md#pitch-across-octaves) may be a kick drum's; the [tune](inside-one-song.md#the-tune) slips onto the guitar. Yet
the entry of a voice, or eight bars without drums, is often what a listener notices first. This page describes how a song is separated into its **drums**, its
**bass**, its **voice** and **the rest**, how the loudness of each is measured, how the tune, the bass note and the chords are read from them, and how far all that can be trusted. With a graphics card the rest can be opened further, into [the instruments of the song](instruments.md), which has a page of its own; what is said here of the network and its scores is about the four parts alone.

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

## What is read from them

- The [Timelines](../user-guide/timelines.md) show *who plays* as four rows (and one more for each instrument) and the level of each part as a curve, on one scale and beside every other measure.
- The [song statistics](song-statistics.md#sound-harmony-tune-and-parts) *Voice*, *Drums* and *Bass* are the shares above, with those of four [families of instruments](instruments.md#which-instruments-a-song-has) if these were separated too, and can be axes of the [Map](songs-as-points.md#axes-layout).
- The [portrait](portraits.md#parts-and-repeats) has a lane for each part outside its rim.
- The player can play one part in place of the song. It changes the file under the playhead, about 10 ms of silence, which is why the parts have exactly the length of the song.
- The Timelines' *Tune* and *Bass note* come from the voice and the bass, as the next section explains, and their *Chords* from all but the drums, if [no network has heard them](chords.md).
- [Walks that mix parts](mixed-walks.md) play the parts of different songs together, and choose them by their chords, their levels and their groove.

The spaces, the states and nearly all the song statistics still read the whole mix, for every song. (The exceptions are those shares, and *Tune pitch* where [who leads](instruments.md#the-tune-of-who-leads) is known.) If the notes of separated songs came from their parts, two songs could lie apart only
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
network took for a voice in Holst's *Planets* or in Art Tatum's piano is a leak, now and then, so their tune is still read from the mix. Of the 542 songs the development library had when only the four parts were separated, 452 had a voice that carries the tune
and 371 a bass that carries the bass note.

**Per frame**, the voice and the bass are analysed again from their stored sound, 0.6 s each for a song of four minutes. The mix is analysed first, so the line is drawn by beats for a moment, then by frames.

*Where it fails.* The tune is the voice's, so a guitar solo in a sung song is a gap, where the tune of the mix often followed it. If the song's instruments are separated too, there is no gap: the tune is then the line of [whoever leads](instruments.md#who-leads), and the voice is one of the candidates. A choir, or two singers, is still one line. And whatever the network got wrong is wrong here too.

## The chords

The notes of the rest, the voice and the bass also give the **chords** of a song, major or minor, with how sure each is: right 76 % of the time on songs of the Beatles and Queen. Since [M46](../gui-plan/m46.md) small networks can listen for the chords instead, in the whole mix and better, so a song need not be separated for that. Both ways, and how far to
trust them, are on the page of the [chords](chords.md); this one is under [From the notes of the parts](chords.md#from-the-notes-of-the-parts).

What needs the parts all the same is a [walk that mixes them](mixed-walks.md): it plays them, and names the chords of what it plays from their notes.

---

← [Inside one song](inside-one-song.md) · [Contents](index.md) · [The instruments of a song](instruments.md) →
