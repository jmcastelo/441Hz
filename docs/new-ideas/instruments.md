[New ideas](index.md) › 13. Instruments and voice

# 13. Instruments and voice

> **Status: spiked** (2026-12-22 and 23), as designed in 13.4 and with the melody added. The tune is built as
> [M42](../gui-plan/m42.md); the parts of a song (drums, bass, voice and the rest), from a small trained
> network, are built as [M43](../gui-plan/m43.md) (13.8). The tagger was left out (13.14).
> The tune, the bass note and the chords read from the parts are built as [M44](../gui-plan/m44.md) (13.9).
> Walks that mix the parts of different songs are spiked (13.10) and built as [M45](../gui-plan/m45.md).
> More kinds of chords, read by two trained networks, are spiked (13.11) and built as [M46](../gui-plan/m46.md).
> Chords read with the help of the song's other rounds are spiked (13.12) and built as [M47](../gui-plan/m47.md).
> More instruments, with a newer network, are spiked (13.13) and built as [M48](../gui-plan/m48.md), with the tune of whichever leads.
> What else the parts could be used for is gathered in 13.15, and the pictures that could be drawn from them, eight of them sketched, in 13.16.
> Three of those pictures, with the solos of the bass and the drums, are spiked (13.17) and built as [M49](../gui-plan/m49.md). They can be compared for several songs since [M50](../gui-plan/m50.md).
> Three more are spiked (13.18) and built as [M51](../gui-plan/m51.md): a rhythm wheel with a ring for each part, parts that answer each other, and a painted score.
> Walks that let singers finish, and instruments in the walks that mix parts, are spiked (13.19) and built as [M52](../gui-plan/m52.md).
> A mixer in the player is spiked (13.20) and built as [M53](../gui-plan/m53.md).
> Notes found by a trained network are spiked (13.21) and built as [M56](../gui-plan/m56.md), and so is the note under a chord, which came out of it.
> Walks that mix parts and that one can shape, with marks, sections and a song as a model, are **built** as [M57](../gui-plan/m57.md) (spike: 13.22).
> More lanes in such walks, and pieces as long as they fit, are spiked (13.23) and planned as [M58](../gui-plan/m58.md).

## 13.1 The Idea

Every beat is described by its timbre (19 MFCCs, their mean and spread over the beat), its
spectral shape (64 mel bands), its modulation spectrum, its notes and its percussive part. The
spaces and the sound states already gather similar timbres: a solo piano state, a choir state, a
distorted guitar state. But nothing in the program can say *which* instrument a state, a passage or
a song holds, or whether someone is **singing**. Could it name the instruments and the voice from
the signals?

That would give the program a vocabulary every listener uses: a song with voice or instrumental, a
passage for piano alone, the moment the strings come in. It could become Timelines tracks (voice,
and the main instrument families, over time), song statistics (the share of the song with voice,
its instruments), a Map item and a search ("instrumental songs near this one"), and something for
walks to keep or avoid (a walk that keeps the voice, or a shadow voice without it).

## 13.2 What the Stored Features Hold

MFCCs describe a frame's **spectral envelope**, the broad shape of its spectrum that gives a sound
its colour, without its pitch. They are the classic input of instrument recognition: Eronen &
Klapuri (2000), Herrera-Boyer, Peeters & Dubnov (2003) and Essid, Richard & David (2006) reach
roughly 70–90 % on **isolated notes or solo recordings**, telling families apart (strings, brass,
woodwind, piano, guitar, voice). Three things limit what they can do here:

1. **Mixes.** One MFCC vector of a band is the envelope of the *sum* of its instruments: piano
   under strings under a voice does not decompose back into its parts. Recognition in polyphonic
   music became a multi-label problem ("which instruments are present") or a predominant-instrument
   problem, solved with networks trained on mel spectrograms (Han, Kim & Lee 2017, on the IRMAS
   dataset of Bosch et al. 2012; OpenMIC-2018, Humphrey, Durand & McFee 2018, 20 instruments).
2. **Averaging over the beat.** The attack is among the strongest cues to an instrument (a plucked
   or struck onset against a bowed or blown one), and a beat's mean MFCC smooths it away. The
   within-beat spread, the onset strength and the per-frame analysis keep a little of it.
3. **No labels.** The library has tags (artist, album, genre, year) but no instruments. Without
   examples, or a model trained on someone else's, nothing can attach a name to a timbre.

Some of it the program measures already, without names: the percussive part (the drums' level,
share and timbre), the bass amount, the register and pitch spread of the notes, and the modulation
spectrum, whose 3–12 Hz rows light up with vibrato and the rate of syllables (chant and song, in
[Things to try](../user-guide/things-to-try.md)). **Voice** is the most promising target for the
stored features: singing has vibrato near 5–7 Hz, a syllable rhythm, a formant envelope and a
register of its own, and singing voice detection is a well studied task (from MFCCs with classical
classifiers to networks; Lehner, Widmer & Sonnleitner 2014; Schlüter & Grill 2015).

## 13.3 Routes

| Route | What it needs | What it could give | Doubts |
|---|---|---|---|
| **A. The stored features, with a few labels** | Passages marked by the user ("voice", "solo piano", "flute"…), or weak labels from the library; a nearest-neighbour or logistic classifier on the stored per-beat features (MFCC mean and spread, spectral shape, modulation spectrum, register, pitch spread, the percussive part) | Voice / no voice; solo instrument / ensemble; a few families when they are exposed. No dependency, no re-analysis | Instruments inside a full band; how many labels are needed; per-beat averages blur attacks |
| **B. A pretrained audio tagger** | A model trained on AudioSet (Gemmeke et al. 2017), such as PANNs' CNN14 (Kong et al. 2020), run with **ONNX Runtime** (a much lighter dependency than PyTorch); every song decoded again (32 kHz for PANNs) | Tags about every second for 527 classes, among them dozens of instruments, *singing*, *male* and *female singing*, *choir*: per-beat or per-section tracks, statistics, a Map item | The cost (to be measured; probably seconds of one core a song), a model file of a few hundred MB, the weights' licence; whether its per-second tags are steady enough to show |
| **C. Source separation** | A separation model (Demucs; Défossez 2021) giving a vocal stem, drums, bass and the rest | Voice and accompaniment apart, each analysable on its own | PyTorch, minutes a song without a GPU: out of proportion for a library-wide feature, as [§4.2](generative-models.md#42-non-negative-matrix-factorization-nmf-stem-decompositions) found |

Essentia's TensorFlow models (Alonso-Jiménez et al. 2020) include instrument taggers trained on
MTG-Jamendo (Bogdanov et al. 2019, 40 instruments) and voice / instrumental classifiers; they would
fit route B as well, but bring TensorFlow and a non-commercial licence.

## 13.4 A Spike

Read only, on the reference library (161 songs by 15 artists), in two parts.

**(a) How far the stored features go.** The library has natural weak labels by artist and song:
solo piano (Art Tatum, Nils Frahm), a choir (Henry Purcell's anthems), a jazz guitar trio (Wes
Montgomery), a solo violin (Kala Ramnath, on the development PC's library), songs with and without
vocals. Measure:

- how well the stored per-beat features separate these groups, validated across songs (never a
  beat of a song in both training and test) and across albums, so that a classifier cannot learn
  an artist's production instead of an instrument;
- which feature groups carry it (MFCC alone; with the spectral shape; with the modulation spectrum;
  with the notes);
- **voice**: on a few songs whose sung verses and instrumental breaks are marked by hand, the
  per-beat accuracy of a voice detector trained on the others, and whether the modulation
  spectrum's 3–12 Hz rows help;
- how many labelled passages a user would need for a new class to work.

**(b) A pretrained tagger.** PANNs' CNN14 through ONNX Runtime on the same songs:

- its cost a minute of music on one core of the reference processor, and its memory;
- whether its tags agree with what the songs are known to contain (the groups above, the hand-marked
  voice passages);
- how steady its per-second tags are, and at what scale (a beat, a section) they read best;
- how much its instrument and voice tags add to the program's own features (ρ with the closest
  summaries, the artist's $`\eta^2`$, as in [§12](dynamical-systems.md)).

Part (b) decides whether naming instruments is worth a dependency; part (a) says how much the
program knows already without one, above all about the voice.

## 13.5 Assessment before the spike

Naming the instruments of a full mix from the stored MFCCs is not realistic: the literature needed
trained networks for it, and the program has neither labels nor a network. **Voice / no voice** and
**solo / ensemble** may be within reach of the stored features with a few labels, at no cost; a
pretrained tagger through ONNX Runtime is the only light route to instrument names in mixes, and its
cost and reliability on this library are unknown. Worth the two-part spike before any plan.

## 13.6 Spike: the tune

Melody pitch was listed beside the voice, as an idea for a new analysis with the pitch tracker `pyin` (Mauch & Dixon 2014).
It was tried first, because the stored notes might do without one (2026-12-22 and 23).

**The data.** 32 clips with annotated melody (ADC2004 and MIREX05, the public sets of the melody extraction evaluations; Poliner et
al. 2007): pop, jazz, opera, and tunes sung or played by synthesisers. And MIR-1K (Hsu & Jang 2010): 1 000 clips of 110 Chinese
karaoke songs by 19 amateur singers, the voice and the accompaniment on separate channels, so they can be mixed at any level.
A line is judged where the annotation has a melody, by how often it lies **within a semitone** of it, and how often
on the very semitone (*exact*), octave errors counting as errors.

**First look: `pyin` is the wrong tool.** Frame by frame, on the public clips:

| Method | Within a semitone | Computing, a minute of music |
|---|---|---|
| `pyin` on the mix | 29 % | 3.0 s |
| Harmonic sum over the pitch energies | 55 % | |
| **Path through the strongest stored notes** | **71 %** | 0.6 s, already part of the analysis |

`pyin` is made for one voice alone. So nothing needs to be analysed again: what is left is to read the notes better.

**Which of the notes?** The first version followed the strongest note, with a cost on leaps. Drawn under *Love Of My
Life*, it followed the piano, not the singer. The nine clues of [The tune](../how-it-works/inside-one-song.md#the-tune) replaced it,
weighed by a conditional logistic regression (McFadden 1974) fitted to MIR-1K at three levels of the voice, each song also transposed by −4, +5 and +10
semitones, and tested on singers left out (four folds):

| Beats | Strongest note: within / exact | Clues: within / exact |
|---|---|---|
| MIR-1K, all levels (12 729 beats) | 66 / 55 % | **73 / 59 %** |
| voice at −5 dB | 52 / 42 % | **61 / 48 %** |
| voice at 0 dB | 66 / 56 % | **74 / 61 %** |
| voice at +5 dB | 81 / 68 % | **83 / 68 %** |
| ADC2004 and MIREX05, untouched by the fit | 76 / 69 % | **78 / 71 %** |

On the public clips it does well on a synthesised voice (0.96), jazz (0.88; strongest note 0.90), women's opera (0.83; 0.80) and MIREX05
(0.83; 0.73); poorly on pop (0.63; 0.62) and men's opera (0.28; 0.24); and it loses on synthesised instruments (0.68; 0.85). Per frame it reaches
77 % (69 % exact). One trap on the way: a fit that forgives a neighbouring semitone learns to land beside the note, because that is where a voice's
energy spreads (exact 53 % on MIR-1K); the target is therefore narrow, a quarter of a semitone.

**It cannot tell singing from playing.** A threshold on the note's strength keeps 91 % of the sung beats and also 75 % of
the unsung ones. So the threshold leaves out near-silence only, and *whether* someone sings is a question for 13.7.

**Real mixes, and a lower limit that was not worth it** (2026-12-23). Men often sing under D3, and 13 % of the sung beats of MIR-1K lie there, so the
line was tried down to A2 with its weights refitted. On karaoke songs and men's opera it helps. But a karaoke accompaniment is thin, so
the question was asked again of real mixes: MUSDB18 (Rafii et al. 2017) has 150 pop and rock songs with the voice also on a track of its own. There
`pyin` does what it is made for, and gives the sung pitch of the voice alone. An excerpt of 8 or 12 s was judged in each place, over the beats whose
sung pitch holds steady: 1 609 beats of 136 songs, none of them used by these fits.

| Lowest note | Weights | MIR-1K | Public clips | Real mixes, mean of the songs |
|---|---|---|---|---|
| **D3** | **as built** | 73 % | 78 % | **58 %** |
| C3 | fitted the same way | 75 % | 77 % | 57 % |
| B2 | fitted the same way | 76 % | 77 % | 56 % |
| A2 | fitted the same way | 77 % | 77 % | 56 % |
| A2 | fitted without the transposition by +10 | 77 % | 76 % | 56 % |

- **Little is won below D3.** In real mixes 10 % of the sung beats lie there, and from A2 the line finds only 8–12 % of those: the bass and the
  guitars are louder. (These pitches are also the least sure, as `pyin` itself can fall an octave.)
- **More is lost above it**: in 8–11 % of the other sung beats the line now drops under D3, onto the accompaniment. Song by song, the loss from D3 to A2 is
  0.8 to 4.6 points (90 % interval) with weights fitted the same way.
- **The weights of height are a compromise.** Without the transposition by +10 semitones men's opera rises from 28 to 47 %, and synthesised tunes
  fall from 68 to 53 %, over the same range. A register found for each song would serve both, and with the true one the clips reach 83 %; but found
  from the notes it is sometimes the bass's, and the clips fall to 67 %.

So the tune stays between D3 and D6. The real mixes also say how good it is there: 58 % of the sung beats, against 48 % for the strongest note, and
less the fainter the voice. Its usual mistake is still to follow the accompaniment, which calls for telling *whose* each note is.

**Two statistics from it**, judged as in [§12](dynamical-systems.md) on the 161 songs of the reference library:

| Statistic | Halves agree (ρ) | Artist $`\eta^2`$ | Explained by known measures ($`R^2`$) | Verdict |
|---|---|---|---|---|
| *Tune pitch*, the median | 0.69 | 0.51 | 0.28 | **Built** |
| *Tune moves*, how much it steps from beat to beat | | | | No: *Harmonic change* says the same (ρ 0.77), and what is left does not repeat between halves (0.33) |

**Built** as [M42](../gui-plan/m42.md).

## 13.7 Spike: the voice and the instruments

**(a) The stored features.** The voice marks of the Jamendo corpus (93 songs; Ramona, Richard & David 2008) train a detector on the per-beat
features: 77 songs to learn from, the 16 of its test set to judge by. The best (boosted trees) reaches an AUC of 0.85 and tells **78 %** of the beats right, where always
answering the commoner class gets 53 %; it stops improving at about 40 songs, so more labels would not help. On the
library it fails in a telling way: it hears a voice in 51 % of Wes Montgomery's beats (a guitarist) and 48 % of Muriel Grossmann's (a saxophonist), where
nobody sings, and in 29 % of Melody Gardot's, who does. Trained on the library's own artists it does no better on an artist left out
(AUC 0.72–0.76): it learns how a record sounds, not a voice. The doubts of 13.2 were right.

**(b) A pretrained tagger.** PANNs' CNN14 has become a heavy choice; **EfficientAT**'s `mn10` (Schmid, Koutini & Widmer 2023), a small
network taught by large ones, gives the same 527 AudioSet tags from a file of 20 MB, under the MIT licence. It was run with ONNX
Runtime over the library and the Jamendo corpus, a reading every 0.32 s:

| | Stored features | The model's *singing* tags as they come | A logistic detector on its embedding |
|---|---|---|---|
| Jamendo test songs: AUC | 0.85 | 0.92 | **0.97** |
| … readings told right | 78 % | 86 % | **91 %** |
| Library: songs with voice against instrumental, AUC | | 1.00 | 1.00 |
| … songs told right (a voice in at least 15 % of the song) | | 98.7 % | 99.3 % |

(Which library songs have a voice was marked from knowledge of the songs, not by listening to each.)

- **Cost**: about 1.5 s of one core for a 4-minute song, some four minutes for the library, less in parallel; 0.64 GB of
  memory while it runs; 20 MB of model, and ONNX Runtime as a new dependency.
- **Instruments**: the tags fit what the artists play when an instrument is exposed. Mean tag strengths: Lambert's piano 0.40, Montgomery's
  guitar 0.47 and drums 0.21, Grossmann's saxophone 0.18 and guitar 0.17, Orff's orchestra 0.24 and choir 0.18, Purcell's choir 0.21, Holst's orchestra 0.27.
  Inside full mixes they are weak, and some sounds escape them (Nils Frahm's felted piano only 0.11). They say what is prominent, not everything that plays.

## 13.8 Spike: separating the parts

Separation was set aside in 13.3 as out of proportion. Two things changed that: a much smaller network, and the size of what clean parts would give. Tried on
2026-12-23, on the development PC.

**How it is judged.** MUSDB18 (Rafii et al. 2017) has songs with their true drums, bass, voice and rest; 50 of them were kept for judging. The
score is the scale-invariant signal-to-distortion ratio (SI-SDR): the estimate $`\hat{s}`$ is compared with the true part $`s`$, scaled to fit it best,

```math
\mathrm{SI\text{-}SDR} = 10 \log_{10} \frac{\lVert \alpha s \rVert^2}{\lVert \alpha s - \hat{s} \rVert^2},
\qquad \alpha = \frac{\hat{s} \cdot s}{\lVert s \rVert^2}
```

At 0 dB there is as much error as music; at 10 dB, a tenth of it.

**(a) The program's own clues.** First, what can be done without a network: every point of the spectrogram shared among the four parts from its harmonic, percussive and
stereo clues. A second pass, in which each part once found helps to clean the others, was then added.

**(b) Two trained networks**, Demucs (Défossez 2021) and SCNet (Tong et al. 2024).

| Median SI-SDR, dB | Drums | Bass | Rest | Voice |
|---|---|---|---|---|
| Own clues | 4.6 | 1.2 | 0.1 | 4.2 |
| Demucs | 10.8 | 9.1 | 5.3 | 9.5 |
| **SCNet** | **11.3** | 8.7 | **5.6** | **10.7** |

The second pass added at most 0.4–0.65 dB. A confidence for each share, instead of shares that add up to one, was well calibrated but added almost nothing. Knowing
the true notes and which instrument played each (on BabySlakh, songs rendered from their scores; Manilow et al. 2019) would add about 2 dB to
the bass and the rest, and a perfectly known drum kit 3.4 dB to the drums: not enough to catch up. The clues were left there.

SCNet has 10 million parameters in a file of 43 MB. Its author has confirmed that the weights are under the MIT licence; Demucs's are offered for scientific purposes
only. It learnt from MUSDB18, which is for non-commercial use.

**What the parts are good for**, on one minute of each of the 50 songs:

| | From the mix | From SCNet's parts | From the true parts |
|---|---|---|---|
| Level of a part every half second, median error (drums, bass, rest, voice) | | 0.4, 0.5, 0.8, 0.4 dB | |
| Does the part play (above −30 dB of the song's loudness), told right | | 99, 96, 99, 97 % | |
| *Tune* within a semitone, sung beats | 63 % | **83 %** | 85 % |
| Bass note | 59 % | **77 %** | |

The *Tune* read from the voice part is nearly as good as read from the singer's own track. (The 58 % of 13.6 is on 136 songs, these 63 % on 50.) Storing the parts compressed,
at 340 kbit/s for the four, changes nothing in the table.

**Is someone singing?** The voice part also takes what resembles a voice: a trumpet, a violin. So the tagger of 13.7 was given that part to hear instead of the mix. On the 16 test
songs of the Jamendo corpus:

| | AUC | Moments told right |
|---|---|---|
| The level of the voice part alone | 0.975 | 93.8 % |
| The detector on the mix | 0.971 | 91.1 % |
| **The detector on the voice part** | **0.983** | **94.5 %** |

On 30 songs of the library, one an artist, the share found to be sung:

| | Level alone | Detector on the voice part | Detector, or singing tags above 0.4 |
|---|---|---|---|
| Miles Davis, *Catembe* (trumpet) | 64 % | 2 % | 19 % |
| Kala Ramnath, *Meera Bhajan* (violin) | 86 % | 31 % | 36 % |
| Orff, *Carmina Burana* (choir) | 100 % | 34 % | 75 % |
| Purcell, *O God, thou art my God* (choir) | 95 % | 77 % | 91 % |
| Craig Pruess, *Sri Suktam* (chant) | 86 % | 51 % | 57 % |
| Jamendo test songs, moments told right | 93.8 % | 94.5 % | 93.8 % |

Pianos, Holst and Vivaldi's sinfonia fall to 0 % with the detector. It learnt from pop songs and does not know choirs; the model's own singing tags do, and joining both is the best
compromise found if one had to tell singing from the rest. (No library song has its sung passages marked: these are judged by knowing the songs.)

**Naming the other instruments.** Given the rest instead of the mix, the tags tell better whether an instrument plays in 8 families of 9 (BabySlakh, AUC: piano 0.67 → 0.75,
guitar 0.68 → 0.74, strings 0.50 → 0.60, brass 0.82 → 0.85, flute 0.63 → 0.66, saxophone 0.59 → 0.49). That is still too weak moment by moment, though these
are sampled instruments, not recorded ones. Over a whole song the strongest name is sensible: piano for Art Tatum and Hiromi, harp for Dorothy Ashby, guitar for the Pixies, Meshuggah and
The Who.

**Cost**, for the 41.3 hours of the development PC's library:

| | Speed | The library | Memory | Installed |
|---|---|---|---|---|
| Processor, 12 songs at once (ONNX Runtime) | 11 × real time | nearly 4 hours | 3.5 GB a song | about 300 MB |
| Graphics card, RX 9070 XT (PyTorch, half precision) | 120 × real time | about 20 minutes, half an hour with the tagger | 1.2 GB of the card | 6.5 GB |

Both give the same sound. Through WebGPU, which would serve any card without PyTorch, the card was slower than eight threads of the processor: the network's recurrent layers
take 85 % of the time there.

## 13.9 Spike: chords from the parts

The tune and the bass note are read better from the parts than from the mix (13.8). Are chords too? 441Hz reads none today, so a reader had to be made for the test. Tried on 2026-12-23.

**The songs.** The published chords of the Beatles and of Queen (Mauch et al. 2009) cover 22 songs of the library beyond doubt: 20 of *Magical Mystery Tour* and *Sgt. Pepper's*, whose
annotations had been fitted to the library's releases for the bars ([§12.5.5](dynamical-systems.md#1255-where-the-bar-starts)), and *You're My Best Friend* and *Bohemian Rhapsody*, fitted here by the speed and offset at which the chords match the mix best. Each annotated
chord is reduced to major, minor or none; what is neither (diminished, augmented, suspended) is not judged. The score is the share of the time with the right name, averaged over the songs.

**The reader.** For beat $`b`$, let $`x_b`$ hold the shares of the twelve pitch classes in each part read, square-rooted, and $`\rho_r(x_b)`$ the same counted from the root $`r`$ instead of from C. A chord with
root $`r`$ and quality $`q`$, major or minor, scores

```math
s_b(r, q) = w_q \cdot \rho_r(x_b) + \beta_q ,
```

with the same weights $`w_q`$ for the twelve roots, so that a chord learnt in one key is known in all; *none* has a score of its own, from how loud the notes are. The weights are a logistic regression, and
the chords are the path through the beats with the highest sum of $`\ln p_b`$, less a cost for each change (Viterbi). A song is always judged by weights fitted to others.

**What to read.** Twenty Beatles songs, each judged by weights fitted to the other 19:

| Read from | Chord right | Root right | Likeness to plain triads, nothing learnt |
|---|---|---|---|
| The mix, its bass apart | 68.7 % | 73.5 % | 62.2 % |
| The song without drums | 69.0 % | 73.8 % | 62.9 % |
| The rest with the voice; the bass | 67.4 % | 71.7 % | 62.4 % |
| The rest; the bass | 71.8 % | 76.1 % | 70.8 % |
| **The rest; the voice; the bass** | **73.3 %** | **76.8 %** | 67.1 % |
| The mix; the rest; the voice; the bass | 74.1 % | 78.1 % | 62.2 % |

- **Without the drums nothing changes**: the note estimates already leave out what is percussive.
- **The voice has to be apart**: mixed with the rest it does harm, since a singer passes through notes that are not in the chord; on its own it is weighed as what it is.
- The mix beside the parts adds less than a point, not worth a fourth thing to read.

**What else could help.** With a finer choice of the cost of a change, and weights fitted to 16 songs at a time:

| | Beatles, 20 songs | Better / worse than the first row | *You're My Best Friend* | *Bohemian Rhapsody* |
|---|---|---|---|---|
| The mix | 69.6 % | | 56 % | 54 % |
| The mix, and the beats around | 70.5 % | 14 / 5 | 63 % | 60 % |
| **The parts** | **74.7 %** | **17 / 3** | **68 %** | **66 %** |
| The parts, and the beats around | 75.0 % | 18 / 2 | 68 % | 67 % |
| The parts, and the song's key | 74.5 % | 17 / 3 | 65 % | 66 % |

The gain of the parts is 5.1 points, with a standard error of 1.2. The Queen songs were never fitted to, and gain twice as much.

**What goes wrong.** Over the 22 songs the parts bring every kind of mistake down but one. The commonest that is left is a chord a fifth away, which shares a note with the right one (8 % of the time; from the mix 9 %). Minor chords, a fifth of the
time, were hardly found: 20 % of them from the mix, 33 % from the parts. Weighing them double in the fit finds 50 % and raises the whole to 76 % (from the mix, 70 %); three times, 59 % and 75 %. The surest
half of the beats is right 88 % of the time. The worst song is *Fixing a Hole* (27 %), in F minor and full of blue notes, which are neither major nor minor.

**What is not known**: how it does on any other music. Published chords for the rest of the library were not looked for.

**And the sound of the parts.** Heard alone, they seemed a little muted. The network keeps the treble: its four parts add up to the song within 1 dB at every pitch. The compression does not: 5 to 10 dB are lost above
16 kHz, and above 4 kHz the sound is coarser. In eight blind pairs of excerpts, before and after compression, hardly any difference was heard, so the parts stay as they are, at 6 GB for the library instead of 9.

**The tune and the bass note, with weights of their own.** The figures of 13.8 came from the weights of the mix's tune for the voice, and from the strongest low note for the bass. Read alone, a part has no
accompaniment beside it, so other clues may count. On the same 50 minutes of MUSDB18, the nine clues of [the tune](../how-it-works/inside-one-song.md#the-tune) were fitted again to the separated voices and basses, each fifth of the songs
judged by weights fitted to the others. The truth is what `pyin` finds in the true voice and the true bass, where these sound (above −30 dB of the song's loudness) and hold a pitch for some 0.4 s:

| Right within a semitone | Whole mix | The part alone |
|---|---|---|
| Tune, weights of [M42](../gui-plan/m42.md), from D3 | 58 % | 80 % |
| The same, from A2 | | 84 % |
| **Tune, weights fitted to voices, from A2** | | **86 %** |
| The same, from E2 | | 86 % |
| Bass, the strongest note | 56 % | 75 % |
| **Bass, the clues, weights fitted to basses** | **83 %** | **91 %** |

- **Lower notes can be let in** once nothing plays under the voice, which was not worth it in the mix (13.6). From D3 to C5 the line is right in 91–94 % of the beats. Lower than that it seems to fail, but there it is the reference
  that does: it often places at A2, or an octave too low, voices that sing around C4.
- **The bass was mostly read an octave too high**, as its second partial can be stronger than the note itself: 15 % of the beats with the strongest note, 3 % with the clues.
- **The clues also find the bass in a whole mix**, so songs that are not separated can have a bass note too.
- Frame by frame, the tune from the voice is right 74 % of the time with the new weights, 70 % with the old ones.

**Do the parts help to find a song's sections?** A singer who comes in, or drums that stop, often mark a new one. The method in use
([Labelled structure](../how-it-works/inside-one-song.md#labelled-structure)) was given two things more: how much the levels of the parts change at a bar, and the notes of the rest, the voice and the bass, each apart,
in place of the mix's. On the 20 Beatles songs, each judged by weights fitted to the other 19, and on the section starts of 12 other songs judged by ear for [M40](../gui-plan/m40.md):

| | Starts, F within 0.5 s | within 3 s | Letters, F | Starts by ear found, of 21 |
|---|---|---|---|---|
| As it is | 0.38 | 0.51 | 0.69 | 16 |
| With who plays | 0.42 | 0.52 | 0.67 | 15 |
| With the parts' notes | 0.37 | 0.48 | 0.66 | 14 |
| With both | 0.43 | 0.50 | 0.67 | 12 |

The differences from the first row have standard errors of about 0.03, so nothing here is a gain that can be trusted, and by ear it is rather a loss. When a player comes in, the loudness, the brightness and the drums
measured on the mix change too, and those are among the clues already. One thing did improve: with the parts' notes the harmony alone tells two sections with the same letter from two others better (AUC 0.88 against 0.84), but
the sound, the drums and the harmony together do not (0.86 both ways). In *Burning Down the House* knowing who plays does find the stretch without voice, A B C B becoming A B C B C B. The form stays as it is; the lanes round the portrait show who plays beside it.

**The same chords elsewhere.** Two songs that share nothing in their sound can go through the same chords, each in its own key. *Similar passages* cannot tell, as it compares sound. So 16 beats of a song were looked for in
all the others, in the twelve keys (2026-12-24). With $`p_b(c)`$ the chance of the chord $`c`$ at beat $`b`$, given its whole song, the beat $`b`$ of one passage and $`b'`$ of the other have the same chord,
once the first is moved up by $`r`$ semitones, with the chance

```math
a_r(b, b') = \sum_{c} p_b(c - r)\, p_{b'}(c) .
```

Two passages are as alike as the mean of $`a_r`$ over their 16 pairs of beats, in the best key. An unsure chord spreads its chances and so counts less. The mean gives every chord the same weight, however long it lasts, or a long
chord would be matched by anything that stays on it; it is taken with the weights of one passage and of the other, and the lower one counts.

The 22 annotated songs tell whether what is found is right. From 973 passages with three changes of chord or more, each looked for in the other 21 songs:

| Compared by | The first found is right, when a right one exists |
|---|---|
| **Chances of the chords, every chord the same** | **33 %** |
| Chances of the chords, every beat the same | 29 % |
| Pitch classes of the mix, in any key | 10 % |

Right means that three quarters of the published chords agree, counted by chords too. With every beat the same in this count as well, the chances find 39 %, the bare names of the chords 33 %, and the notes of the parts 13 %.
Letting a chord come a beat early or late made it worse, and so did longer passages.

- **The same song again is another matter.** Of seven pieces that the library has in two recordings, the pitch classes of the mix find the other one first in 54 % of the passages, the chances of the chords (every beat the same) in 24 %: there the tune
  and the playing are alike too. The second takes of Art Tatum are hardly ever found by their chords.
- **A third of the sung passages has a match above 0.6**, and half of them none above 0.52. The rest of the list is as good as it gets, not good.
- **It finds other songs**: of its 15, *Similar passages* has 0.6 on average.
- *With a Little Help from My Friends*, *Stop Stop*, *Once in a Lifetime* and *Ride a White Horse* turn out to go round the same three chords, in different keys.

*By ear.* If two passages have the same chords, the voice of one can be sung over the accompaniment of the other. For eight sung passages with a match above 0.55, the voice was put on the beats and in the key and tuning of
three other songs: the one found by the chords, the one found by the pitch classes of the mix, and a random one in its best key. Judged blind:

| Accompaniment | Fits | Partly | Does not fit |
|---|---|---|---|
| **Found by the chords** | **7** | 1 | 0 |
| Found by the mix | 5 | 3 | 0 |
| Random | 1 | 4 | 3 |

Against the random one the chords' is better in six passages and level in two, which chance would do once in 64 times. Against the mix's it is better in two and level in six: too few to tell them apart by ear.

**Chords across a walk's jump.** A walk compares what would have come next with where it may land, on nine [blocks of measures](../how-it-works/walks.md#blocks) of the mix, three of which are about notes. Do the parts do better?
After 577 cuts in the 22 annotated songs, each way of judging picked its three best landings in the other 21 songs (look back 4, look ahead 2), whose published chord was then compared with the one that was due (2026-12-24):

| Judged on | The chord due | where it changes there | Distance on the blocks that are not about notes |
|---|---|---|---|
| At random | 8 % | 8 % | 0.89 |
| *Present* | 36 % | 34 % | 0.61 |
| Its three blocks of notes, twice the weight | 42 % | 39 % | 0.64 |
| The notes of the parts in their place, same weight | 37 % | 34 % | 0.60 |
| The chords in their place, same weight | 60 % | 49 % | 0.64 |
| **The chords added to them, at 3** | **62 %** | 53 % | 0.66 |

The standard errors are about 4 points. The expectation was the opposite one: that the notes of the parts would do best, as they hold every seventh and need no name. But a beat's notes depend on who plays what, and the reader has learnt what to leave out.

*By ear.* Ten jumps from the same cut, chosen among 30 for a large difference in harmony, and four walks of 40 s from the same start, judged blind with *Present* and with the chords added:

| | As it is | With chords | No difference |
|---|---|---|---|
| Ten jumps | 4 | 3 | 3 |
| Four walks | 3 | 1 | 0 |

So the right chord is not what makes a jump please, or not alone; one note says of a preferred walk that it "keeps the same artist", which the chords make rarer (5.4 artists in 45 s against 4.1). It is offered as an option.

## 13.10 Spike: walks that mix parts

A [walk](../how-it-works/walks.md) plays one piece of one song at a time. With the parts apart ([13.8](#138-spike-separating-the-parts)) it could play the drums of one song under the bass of a second and the voice of a third. DJs do
this by hand and call it a mashup; programs that look for songs to combine compare their beats, harmony and loudness [90], or learn from separated parts which of them go together [91]. Here the beats, the bars, the chords and the level of each part are already
known. Three things have to be found out: how often two passages agree in their chords, whether they must be moved to another key for it, and how far the sound can be bent.

**Two forms.** In a *handover* one song plays at a time, and the next comes in part by part: its drums first, then its bass, its rest and its voice. In a *patchwork of parts* each part goes from song to song by itself, and the changes fall at different moments.

**What has to fit.** All parts play on one steady beat, that of the first song, and every piece begins on a bar's first beat. A piece $w$ of $n$ beats, moved by $r$ semitones, is judged against what already sounds, $q$, by the agreement of the
[chord search](../how-it-works/across-songs.md#the-same-chords), from 0 to 1 and good from 0.6 on, less a little for bending it:

$$v(w, r) = \mathrm{agreement}_r(q, w) - 0.05\,\frac{|\log_2(d_w/d_0)|}{\log_2 1.12} - 0.015\,|r|$$

where $d_w$ is the length of its beat and $d_0$ that of the walk's. A piece whose beat differs by more than 12 % is left out, and so is one in which the part that is wanted does not play.

**How often a passage finds company.** For 120 passages of 16 beats with at least two changes of chord, the best agreement among 53 319 windows of the library (2026-12-24): the median, and the share of passages that reach 0.6.

| The beat may differ by | 5 % | 10 % | 20 % | 50 % |
|---|---|---|---|---|
| Keys as recorded | 0.48 (21 %) | 0.49 (23 %) | 0.52 (28 %) | 0.54 (31 %) |
| Moved by up to 1 semitone | 0.52 (27 %) | 0.53 (30 %) | 0.55 (37 %) | 0.56 (38 %) |
| Up to 2 | 0.53 (28 %) | 0.55 (35 %) | 0.56 (43 %) | 0.59 (46 %) |
| Up to 3 | 0.54 (33 %) | 0.55 (40 %) | 0.58 (47 %) | 0.60 (49 %) |
| Any key | 0.55 (37 %) | 0.58 (45 %) | 0.60 (51 %) | 0.61 (53 %) |

So **moving the key matters more than bending the tempo**: two or three semitones take the good fits from a quarter to a good third of the passages, and stretching beyond 10–20 % adds little. A walk does better than these figures, as it also chooses *when* to change.
From 24 starts, walks of about a minute were planned in both forms (medians):

| | Agreement, keys as recorded | Moved by up to 3 semitones | Songs heard | Stretch |
|---|---|---|---|---|
| Handover | 0.62 | **0.74** | 6 | 3 % |
| Patchwork of parts | 0.51 | **0.59** | 21 | 3 % |

The patchwork is the harder of the two: every new piece has to agree with a harmony that it did not choose. All the same, of six walks heard afterwards (four from one song, two from another), the patchwork was much the more interesting to the user.

**The sound.** Sixteen of these walks were rendered, 384 pieces in all, with the Rubber Band program: each beat moved to its place on the steady beat, the drums' pitch left alone. The attacks fall where they should (median error 0 ms) and the pitch is right to 4 cents
in the median; the few pieces for which these could not be read well were nearly silent ones, but for one, right when measured another way. What was learnt:

- **Every beat has to be placed, not only every piece.** A piece stretched by a single ratio has the right length, but its inner beats stray from the steady beat by 48 ms in the median piece and by 109 ms in one of ten, as players do not keep perfect time. Two drummers 50 ms apart are heard as two.
- **The program's own tools are enough.** Walks already stretch with a phase vocoder; moving the key is that and a change of sampling rate. Measured by how sharp the attacks stay (1: as recorded), on 151 pieces:

  | | Rubber Band | Phase vocoder, window of 2048 samples | Window of 512 (drums) or 4096 |
  |---|---|---|---|
  | Drums | 0.95 | 0.78 | 0.89 |
  | Bass | 1.05 | 1.09 | 1.05 |
  | Rest | 1.01 | 0.96 | 1.01 |
  | Voice | 1.01 | 1.01 | 1.12 |

  The drums need the short window; the vocoder takes 0.01 s for each second of a part, a sixth of the other's time. Attacks are not everything: how the two compare by ear has not been tried.
- **A silent part must not be made louder.** Bringing each part to the level of the same part in the first song raised the faint remains of other instruments in parts where nothing plays. In a handover the whole song gets one gain, which also keeps its own balance.

## 13.11 Spike: more kinds of chords

The reader of [13.9](#139-spike-chords-from-the-parts) knows major, minor and none. A fourth note can stand on a triad, most often a **seventh**, counted from the root: C–E–G–B♭ is a *dominant seventh* (C7), a tense chord that wants to move on and the plain chord of the blues; C–E♭–G–B♭ a
*minor seventh* (Cm7), softer than the minor; C–E–G–B a *major seventh* (Cmaj7), the dreamy one. In a *diminished* chord (C–E♭–G♭) the fifth is lowered too. In pop they colour a song, in jazz they are the language. Can they be named? Tried on 2026-12-24.

**The songs.** 25 songs of pop and rock with published chords (the 22 of 13.9, two from the Billboard set [92] and one from USPop) and 68 jazz recordings, from King Oliver to John Coltrane, whose chords were written down by musicians for the JAAH set [93], fitted to the library's releases as before.
How often each kind sounds:

| | Major or minor | Dominant seventh | Minor seventh | Major seventh | Sixth | Diminished |
|---|---|---|---|---|---|---|
| Pop and rock | 71 % | 6 % | 8 % | 1 % | 4 % | 1 % |
| Jazz | 22 % | **39 %** | 12 % | 5 % | 9 % | 5 % |

The rest is silence, or suspended and augmented chords.

Two scores, both shares of the time, averaged over the songs. **Plain chord**: the right major, minor or none, whatever is added to it. **Full name**: the seventh right too, or its absence, where the published chord is major, minor, one of the three sevenths or none.

**Our own reader does not reach them.** Fitted to sevenths, song left out, it found 22 % of them in pop, and 22 % of those it named were right. The note is there: with the root known, its strength tells a dominant seventh from a plain major in 77 % of pairs, a major seventh in 91 %. But among all chords and roots
that is not enough, and how long chords last, their repeats and which chord follows which, counted on 1192 annotated songs, did not help. In jazz today's reader has even the plain chord right only **42 %** of the time.

**Trained networks.** First two with small weights under a free licence, then, after a search for what is newest, the two most promising of 2026:

- five small networks of 0.5 million numbers each, by Jiang et al. (2019), which split a chord into its triad, bass and added notes [94];
- BTC, a transformer of 3 million numbers (Park et al. 2019 [95]), with the weights retrained by Phan et al. (2026 [96]) on a thousand hours of music labelled by an earlier network, and then on published chords;
- [Tsumugi-Chords](https://huggingface.co/anime-song/Tsumugi-Chords) (November 2026), of 17 million, which first learnt to write down notes, then the chords of mostly Japanese pop;
- SheetSage2 (Jiang et al. 2026 [97]), of 677 million, which writes a whole lead sheet, chord after chord.

On all 93 songs, read beat by beat, with the most likely path as in 13.9:

| | Jazz: plain chord | Jazz: full name | Pop: plain chord | Pop: full name |
|---|---|---|---|---|
| Today's reader | 42 % | 18 % | 78 % | 67 % |
| Five small networks, BTC and today's reader | 58 % | 47 % | 85 %* | 75 %* |
| BTC and today's reader | 56 % | 43 % | 85 %* | 73 %* |
| Tsumugi | 62 % | 51 % | 85 % | 68 % |
| **Tsumugi and BTC** | **62 %** | **52 %** | **87 %**\* | **74 %**\* |
| SheetSage2 | 65 % | 47 % | 84 % | 68 % |
| SheetSage2, Tsumugi and BTC | 65 % | 54 % | 87 %* | 72 %* |

\* Flattering: the small networks and BTC learnt from published sets to which some of these songs belong. None of them names a jazz set among its sources, so the jazz is a fair test.

- **Two networks do better than six.** Beside the pair, neither the small ones nor our reader adds anything worth having. Against the six, the pair has more full names right in 55 of the 68 jazz recordings and fewer in 11.
- **They correct each other.** Tsumugi hears sevenths everywhere: alone, in pop, only 31 % of its dominant sevenths are right. BTC is the more careful one.
- **It is little even so.** SheetSage2 has the best published score for this jazz set. By its authors' own count, on these 68 recordings, it has the plain chord right 65.6 % of the time, and the pair 62.3 %.
- **Found and right**, for each kind, with the pair:

  | | Dominant seventh | Minor seventh | Major seventh | Diminished |
  |---|---|---|---|---|
  | Jazz: found | 60 % | 27 % | 30 % | 22 % |
  | Jazz: right, when named | 52 % | 33 % | 39 % | 46 % |
  | Pop: found | 73 % | 42 % | 52 % | 64 % |
  | Pop: right, when named | 33 % | 48 % | 73 % | 71 % |

  Sixths, suspended and augmented chords are found too seldom to be named.

**How the two are joined.** Each gives the chance $`p(c)`$ of every chord at every instant. Folded into the same ten kinds on twelve roots, and none, their logarithms are averaged over a beat and added,

```math
s_b(c) = 0.6\, \overline{\ln p_{\text{Tsumugi}}(c)} + 0.7\, \overline{\ln p_{\text{BTC}}(c)} ,
```

and the path through the beats is found as before. Weights fitted to the songs, with a leaning for each kind, were no better on songs left out.

**How sure.** Two networks that agree are too sure of themselves. If $`s_b`$ is multiplied by 0.35 before the certainties are worked out, what is said and what is so differ by 5 points in jazz and in pop alike, for the plain chord, and by 5 to 6 for the full name. The surest half of the beats is right 81 % of the time in jazz and 97 % in pop (full name: 63 % and 86 %).

**When a seventh may be named.** Let $`q`$ be the chance of a seventh, or of a diminished chord, given the plain chord, over the beats the chord lasts. In jazz it is honest: where it says 75 %, the seventh is there 82 % of the time. In pop it is not: 41 %. Perhaps the networks hear sevenths that a voice or a guitar only passes through, which those who
write pop chords down leave out. No single threshold serves both, but the song shows which music it is by the share $`m`$ of its time in which sevenths are heard: half of the time in the median jazz recording, a tenth in pop. So

```math
\mathrm{logit}\, q' = u_0 + u_1\, \mathrm{logit}\, q + u_2\, \mathrm{logit}\, m ,
```

fitted with jazz and pop counting alike, and the seventh is named when $`q' > \tfrac{1}{2}`$. On songs left out, with the pair, the names are right for this share of the time:

| | Jazz | Pop |
|---|---|---|
| $`q > 0.5`$ | 49.4 % | 71.8 % |
| $`q > 0.8`$ | 44.4 % | 73.7 % |
| $`q' > 0.5`$ | 49.1 % | 74.6 % |

A leaning of its own for each kind made pop worse (73.0 %).

**What they need.**

- *Neither the parts nor the beats.* They listen to the whole mix, so songs that are not separated can have chords as well. Tsumugi can be told the beats, the bars and the key, but beside BTC this brings less than a point, within chance.
- *The tuning.* With the small networks two songs collapsed until they were given it, so BTC was given it from the start. Tsumugi hardly minds (0.3 points).
- *Time.* On the card, the whole library (680 songs, 52 hours) would take Tsumugi about half an hour; on the processor about seven hours. BTC takes minutes on the processor.
- SheetSage2 asks for a download of 2.7 GB and 4 GB of the card's memory, for two points in jazz.

**Not tried:** ChordFormer [98], the best of this year's MIREX comparison on most sets, whose author has withdrawn the weights; and JSIR [99], 267 more jazz recordings with chords, published in October without the sound.

## 13.12 Spike: chords from the song's other rounds

With the two networks of [13.11](#1311-spike-more-kinds-of-chords) the plain chord is wrong 38 % of the time in jazz. What could still be had without another network? Tried on 2026-12-24 on the same 93 songs, 25 of pop and rock and 68 of jazz. The gains are the mean over the songs of the share of beats that are right, with its uncertainty; the first line of each is 86.6 % in pop and 61.2 % in jazz, counted by beats.

**Passages without a chord** are 3.5 % of the time in pop and 6.4 % in jazz. The networks give a chord to 0.5 and 3.1 % of the time that should have none, which is all that could be won. The parts know something about it: in jazz the level of the louder of the bass and the rest tells such a beat from another in 80 % of pairs. But the networks do in 90 %, and
adding the level to them, in some 60 ways, brought at most 0.2 ± 0.1 points in jazz and nothing in pop. Most of these passages are breaks of a few seconds in which a soloist goes on alone, and *is* playing the chord.

**The bar.** In pop a chord changes on the first beat of a bar 64 % of the time and on the third 24 %, on the others 5 or 6 %; in jazz 57, 33 and 20 %. A path that prefers those beats, by seven different amounts, gained at most 0.4 ± 0.2 points in jazz. Where the change lies the networks have already heard.

**The other rounds.** The chords of a tune come back with it: at every chorus in jazz, every twelve bars in a blues, every verse in a song. So the places of the song whose 64 beats go through the same chords are looked for, and what the networks say there is added.

| | Pop and rock | Jazz |
|---|---|---|
| The most alike places, added at half weight | −0.6 ± 0.6 | +2.6 ± 0.5 |
| The same at double weight | −8.2 ± 1.9 | +0.2 ± 0.9 |
| Places that stand out from their neighbours (ridges), at half weight | −0.6 ± 0.8 | +3.4 ± 0.5 |
| **Ridges, the more the less sure the beat is** | **−0.1 ± 0.5** | **+3.7 ± 0.6** |
| The same, only ridges over 0.05 | +0.1 ± 0.4 | +3.4 ± 0.5 |
| The same, only ridges over 0.15 | +0.2 ± 0.4 | +0.7 ± 0.2 |
| A second time, from the better chords | −0.2 ± 0.6 | +3.7 ± 0.6 |

- **Likeness is not enough.** In pop many places are alike because the song has few chords. A round that comes back at one distance and not at the next stands out from its neighbours, and that is what tells.
- **The rounds of jazz stand out little**: the highest ridge of a beat is 0.15 in the median recording, against 0.23 in pop, as the chords are read badly to begin with. A strict limit takes the gain away.
- **It hardly depends on the numbers**: with windows of 24 to 96 beats, one to four ridges, and neighbours of 4 to 12 beats the gain in jazz is between 2.8 and 3.9 points.
- **It is as good as a far larger network.** SheetSage2, of 677 million numbers, had the plain chord right three points more often than the pair.
- **Every reader gains**: the notes of the parts 4 points in jazz, BTC with or without them 3 to 4.

**What compares chords.** The landings of a walk gain as the chords do. The first of the *Similar passages* does not: 43 ± 2 against 48 % in pop, 19 % in jazz as before. The help makes the passages of one song alike, and with them their mistakes.

**Not tried:** rounds in another key, as when the last verse goes up a semitone; the same tune in other recordings of the library.

## 13.13 Spike: more instruments, better separated

The four parts of [13.8](#138-spike-separating-the-parts) have two limits. **The rest** is everything that is not drums, bass or voice, so in jazz the saxophone and the piano stay together. And **the voice** takes what sings without being a singer, such as Miles Davis's trumpet. Networks have moved on since SCNet. Which of the newer ones that can be downloaded do better, and how
many instruments can be told apart? Tried on 2026-12-24 on the development PC, whose library now has 680 songs, 52 hours.

**(a) The four parts.** The newer networks on the 50 test songs of 13.8 (one minute each, SI-SDR in dB): the first row is a median, the others the mean change over it. The last column is the time for the whole library on the card.

| | Drums | Bass | Rest | Voice | 52 hours |
|---|---|---|---|---|---|
| Today: SCNet small, 10 million numbers | 11.0 | 8.7 | 6.1 | 10.0 | 0.5 h |
| SC-Former small, 20 million numbers [100] | +0.6 ± 0.1 | +0.5 ± 0.3 | +0.6 ± 0.3 | +1.0 ± 0.2 | 0.4 h |
| SCNet XL [88, 100] | +1.4 ± 0.3 | −0.1 ± 0.5 | +1.0 ± 0.4 | +0.2 ± 1.2 | 2.3 h |
| SubRoFormer [101] | +1.7 ± 0.4 | −0.1 ± 0.5 | +1.4 ± 0.4 | +3.0 ± 0.2 | 3 to 5 h |
| Mega 53 [100] | −5.3 ± 0.7 | +2.1 ± 0.5 | −3.3 ± 0.5 | +2.1 ± 0.2 | 2 h |
| **Today's and Mega 53** | **0** | **+1.9 ± 0.3** | **+0.5 ± 0.3** | **+2.1 ± 0.2** | **2.5 h** |
| SC-Former and Mega 53 | +0.6 ± 0.1 | +2.0 ± 0.4 | +0.8 ± 0.4 | +2.1 ± 0.2 | 2.4 h |
| SC-Former, SubRoFormer and Mega 53 | +1.8 | +2.0 | +1.8 | +3.1 | 6 to 8 h |

In the joint rows the drums are the first network's (or the mean of two), the bass is the mean of two, the voice is Mega 53's, and the rest is the mix without the other three, so the four add up to the song.

- **One new network is enough.** Mega 53, a band-split transformer [102] with one output for each of 53 instruments, joined to the network already there, gives nearly all that two more would.
- **The voice is a singer's.** In 26 pieces without one, the voice had 4 % of the sound in jazz since 1959, 15 % in recordings from 1923 to 1945 (48 % in Count Basie's *Taxi War Dance*) and 92 % in Kala Ramnath's violin. With Mega 53 it has none in any of them.
- **As the program reads them**: the tune right in 86.2 % of the sung beats instead of 85.2 (+0.9 ± 0.5; from the true voices 87.6), the bass note in 92.7 % instead of 91.3 (+1.4 ± 0.7; from the true basses 94.5).
- **It needs the card.** On eight threads of the processor it takes longer than the music lasts (0.77 × real time, before the overlaps).
- What it learnt from has not been published, so it may know some of these 50 songs.

**(b) The narrow parts cannot be taken as they are.** Many of the 53 carry the same sound twice. *Keys* and *piano* agree wholly (1.00) in the songs that have both, *guitar* and *electric guitar* too, and *harmonica* is also the name for much of what an oboe or a flute plays. With melodies made of real single notes from TinySOL [103], two instruments at a time over real drums
and basses, the families come apart well (6 to 16 dB with an instrument of another family beside), and so do most instruments: tuba, violin, cello and bassoon 10–11 dB, trombone and horn 8, flute, oboe, trumpet and clarinet 5–6, saxophone 3.5. A viola alone goes to the violin.

**(c) A song chooses its own.** So the parts of a song are the fewest that add up to it. With $`x`$ the mix and $`\hat{s}_a`$ the narrow parts, the set $`A`$ is the one that makes

```math
J(A) = \frac{\bigl\lVert x - \sum_{a \in A} \hat{s}_a \bigr\rVert^2}{\lVert x \rVert^2} + c \, |A|, \qquad c = 0.01
```

least: each part has to explain 1 % of the sound that no other explains. A sound taken twice makes the difference grow, so of two parts that are the same only one stays. Everything comes from the products $`\hat{s}_a \cdot \hat{s}_b`$, a table of 54 × 54 numbers, and the search, adding, dropping and exchanging one part at a time, takes a millisecond or two. Then neighbours that are easily confused are added up into one instrument
with a name that can be trusted, and an instrument with less than 2 % of the song's sound goes back to what is left.

| Shown | Made of |
|---|---|
| Trumpet, saxophone, organ, electric guitar, acoustic guitar, synthesiser | themselves |
| Low brass | trombone, French horn, tuba |
| Woodwinds | flute, oboe, clarinet, bassoon, harmonica, accordion |
| Violins, cellos | violin and viola; cello |
| Piano | piano, harpsichord |
| Plucked strings | harp, banjo, mandolin, ukulele, dobro, sitar |
| Percussion | percussion, timpani, marimba, bells, glockenspiel |

Judged where every instrument is known: the 20 songs of BabySlakh, sampled (40 s each), and 60 trios of TinySOL's instruments over real drums and basses (10 s each).

| | True instruments: SI-SDR of the part that fits best, mean | Two instruments in one part | Parts that are none |
|---|---|---|---|
| *BabySlakh*: four families (winds, guitars, keyboards, bowed strings) | −3.6 dB | 72 % | 3 % |
| the narrow parts chosen | −0.3 | 28 % | 24 % |
| **and added up, with 2 % or more** | **−2.5** | **47 %** | **13 %** |
| *Trios*: four families | 0.8 | 71 % | 6 % |
| the narrow parts chosen | 3.5 | 24 % | 30 % |
| **and added up, with 2 % or more** | **2.3** | **38 %** | **17 %** |

- **Choosing is worth it**: 1 to 3 dB more for every instrument than the families, and far fewer pairs sharing a part.
- **The parts that are none** are nearly all a *synthesiser* or a *percussion* with 2 % of the sound. The limit halves them; what it loses is soft, and stays in what is left.
- **Six excerpts of 10 s are enough** to choose: in 12 whole songs they gave the same instruments as the whole song in 96 % (shared among all named), against 78 % with one. The choice so costs 3 s a song, and only the parts chosen are then computed for the whole of it.
- **In pieces of 10 to 20 s.** The network learnt on 10 s at a time. Up to 20 s its voice is the same within 0.05 dB; in the 28 s pieces that SCNet is given it lost 3.3 dB here, and the bass 2.7. Most of that turned out to be a flaw of the published code, which numbers the moments of a piece in half precision and rounds them after 24 s. With exact numbers 28 s cost 0.2 dB in the voice and 0.5 in the bass (17 songs), so 20 s remains the better length. SCNet loses less than 0.1 dB in them, and one cutting serves both.

**(d) The library.** Every song, by two excerpts of 10 s:

- Besides voice, bass and drums, 39 % of the songs get one instrument, 33 % two, 17 % three, 7 % four or more and 4 % none.
- What is left has 6 % of the sound in the median song and more than 20 % in 8 % of them: orchestras (Holst 26 %) most of all.
- Songs that have each: piano 262, electric guitar 261, saxophone 124, acoustic guitar 99, trumpet 84, woodwinds 77, percussion 69, low brass 60, violins 59, synthesiser 50, plucked strings 48, cellos 40, organ 35.
- **The line-ups are right** nearly wherever the band is known, in recordings of 1925 as well: John Coltrane saxophone and piano in 12 of 12, Art Tatum piano in 38 of 38, Meshuggah electric guitar in 20 of 20, the Modern Jazz Quartet with its vibraphone (as percussion), Benny Goodman's trio with its clarinet, Louis Armstrong and Earl Hines a trumpet and a piano.
- **An orchestra's strings are not heard.** The choice leaves out the outputs for whole groups, and one of them is for bowed strings in general. As a candidate beside the others (tried for step 5 of M48) it gives strings to 48 more songs, but to half of them wrongly, as it takes the bowed or walking double bass of jazz (70 % of *Mr. P.C.*); in Holst's *Planets* it has 1 to 13 % of the sound, and in Björk's
  songs next to nothing. The output *strings* means everything with strings, and takes the guitars. Neither is used.
- **Where the names fail**: Dorothy Ashby's harp is mostly *ukulele* to the network, hence the plucked strings, which gather it; a choir of boys gives *woodwinds* (Purcell); Jimmie Noone's clarinet is a *voice*. The sound is apart all the same.

**(e) The tune, when an instrument leads.** Today a song whose voice part hardly plays has its tune read from the whole mix. With the trumpet no longer in the voice, that would be most jazz without a singer. Fourteen instruments playing real single notes, three melodies each, 3 dB under a real accompaniment:

| Tune within a semitone, read from | |
|---|---|
| The whole mix | 65 ± 4 % |
| Today's voice part | 14 ± 4 % |
| Today's rest | 44 ± 5 % |
| **The leading instrument's part** (its family) | **94 ± 1 %** |
| The instrument by itself | 96 ± 1 % |

Real players slide, breathe and overlap more than single notes do, so in real recordings it will be less. But it is the largest gain found here.

*On real solos* (step 4 of M48). Two collections mark who plays the solos of jazz records: JAAH names the soloist of each section [93], and the Weimar Jazz Database has solos written down note by note [109]. The library has 74 recordings of theirs whose marks fit, 67 with a single soloist named somewhere, in 17 186 beats; and 20 solos with their notes, by Armstrong, Beiderbecke, Hawkins,
Parker, Davis, Coltrane, Rollins, Henderson and others.

| Who leads, right in | |
|---|---|
| The loudest part over 17 beats | 80 % of the beats |
| **From seven clues** (level, height, which kind of instrument, …), each song left out of its own fit | **92 %** |

| Tune within a semitone in the 20 solos, read from | |
|---|---|
| The whole mix | 63 % |
| **Whoever leads, as found** | **81 %** |
| The soloist's part, if one knew it | 81 % |

The clues are weighed as the notes of a tune are, by a conditional logistic regression (McFadden 1974 [84]). Height counts nearly as much as loudness (without it 89 %), and so does the kind of instrument (89 %), as a piano mostly accompanies. Of the errors left, many are of name only: Ellington's trombone lies in the part called *trumpet*, and is followed there.
In one solo, Henderson's in *Punjab*, the choice of instruments had missed the saxophone, and only 12 % is right.

**(f) The drum kit.** Mega 53 also gives kick, snare, hi-hat and toms. On BabySlakh, whose every hit is known, within 50 ms and with one threshold for all songs (F, the balance of hits found and hits right):

| | Kick | Snare | Hi-hat | Toms (3 songs) |
|---|---|---|---|---|
| Listening to the mix | 71 | 77 | 81 | 39 |
| Listening to the true drums | **86** | 77 | 80 | 43 |

Good enough to be worth a look for the rhythm wheels, once the drums are apart; not the toms.

**Not judged**: lead and backing voices, which it also separates (backing voices have 4 % of the sound or more in 16 % of the songs), for want of songs with both apart. **Not tried**: networks whose files are not public.

## 13.14 Verdicts

| Idea | Verdict |
|---|---|
| Melody pitch with `pyin` | No: 29 % right in a mix |
| The tune from the stored notes | **Built** ([M42](../gui-plan/m42.md)) |
| The tune followed down to A2 | No: better on karaoke songs, worse in real mixes |
| Voice from the stored features | No: it learns records, not voices |
| Voice from a small pretrained model | No, once the parts are separated: the level of the voice part alone tells 93.8 % of the moments, with the model 94.5 %; a leading trumpet or violin counts as voice |
| Instrument names from the same model | No: too unsure moment by moment, no help in separating, and whoever listens knows |
| Separation from the program's own clues | No: 4 to 9 dB below a trained network, whatever was added |
| **Separation by a small trained network (SCNet)** | **Built** ([M43](../gui-plan/m43.md)): optional, on the card or the processor, stored apart |
| **The rest in the instruments each song has, by a larger network (Mega 53) beside SCNet** | **Built** ([M48](../gui-plan/m48.md)): 1.9 dB more in the bass, 0.5 in the rest and 2.1 in the voice; 2.1 instruments a song besides voice, bass and drums; on a card only |
| Newer networks for the four parts (SC-Former, SCNet XL, SubRoFormer) | Not now: once Mega 53 is there, 0.6 dB more in the drums for one more network, or 1.8 in drums and rest for two and three times as long |
| **Tune from whoever leads** | **Built** ([M48](../gui-plan/m48.md)): 81 % right against 63 % from the mix, on 20 real solos; who leads right in 92 % of the beats |
| Tune and bass note from the parts | **Built** ([M44](../gui-plan/m44.md)): the tune 86 % against 58 % from the mix, the bass note 91 % against 83 %, all with weights fitted to them |
| Chords from the parts | **Built** ([M44](../gui-plan/m44.md)): 76 % on pop and rock; less sure of itself on jazz, funk and metal, and it shows |
| Sevenths from the program's own reader | No: 22 % found, 22 % right |
| **More kinds of chords, and in songs not separated, by two trained networks** | **Built** ([M46](../gui-plan/m46.md)): in jazz the plain chord 62 % against 42 %, the name as written 49 % against 20 % |
| Chords from six networks together | No: two newer ones do better |
| **Chords read with the song's other rounds** | **Built** ([M47](../gui-plan/m47.md)): in jazz the plain chord 66 % against 62 %, in pop no change |
| Chords from the two networks, with better notes of the parts | No: 0.4 points in jazz, nothing in pop (13.21) |
| **The note under a chord (C/E)** | **Built** (13.21): in pop told 6 % of the time, four in five right; not told in songs full of sevenths |
| Notes of the parts by a trained network, Dettato | **Built** ([M56](../gui-plan/m56.md)): in real pop songs 56 % of the starts right, against 27 %; in jazz solos 82 %, against 51 % (13.21) |
| The same by a much smaller network, Harmonica | No: 6 to 9 points behind, and weak with singers (13.21) |
| The tune from these notes | **Built** for instruments, as the highest note ([M56](../gui-plan/m56.md)): 56 % of the beats right in pop, against 22 %; not for singers, 79 % against 87 (13.21) |
| The band wheel from these notes | **Built** ([M56](../gui-plan/m56.md)): the average bar right with 0.87 in pop, against 0.74 from the rises, and strings and woodwinds show (13.21) |
| Chords that change with the bar; no chord where the parts are faint | No: 0.4 and 0.2 points in jazz, nothing in pop |
| The same chords elsewhere, in any key | **Built** ([M44](../gui-plan/m44.md)), in *Similar passages*: a third of the passages has a good match; 7 of 8 of these fit by ear, 1 of 8 random ones |
| Walks judged on chords too | **Built** as an option ([M44](../gui-plan/m44.md)): the chord due 62 % of the time against 36 %, but not preferred by ear |
| Walks that mix the parts of different songs | **Built** ([M45](../gui-plan/m45.md)) in two forms, as an option: chords agree 0.74 in a handover and 0.59 in a patchwork, once pieces may change key |
| Pieces that do not cut held notes | **Built** ([M57](../gui-plan/m57.md)): the harmony cut in 8 % of the pieces instead of 37, at no cost (13.22.1) |
| Wishes at chosen moments of such a walk: key, tempo, how busy, who plays | **Built** ([M57](../gui-plan/m57.md)), with loudness and rounds of chords: with a key asked for, 89 % of the chords are in it instead of 46 (13.22.2) |
| Sections that come back, as variations | **Built** ([M57](../gui-plan/m57.md)), in four ways: walks hold together more like a song (13.22.4) |
| A walk that goes as a given song goes | **Built** ([M57](../gui-plan/m57.md)): 207 of 334 songs can be followed for 70 % of the time or more (13.22.6) |
| Pieces as long as they fit, in walks that mix parts | **Built** ([M58](../gui-plan/m58.md)): with the same mean length, chords agree 0.78 against 0.71 in the bass and 0.69 against 0.62 in the tune (13.23.1) |
| More lanes: an instrument on its own, a second singer, a section of winds | **Being built** ([M58](../gui-plan/m58.md)): planned and played, but the program does not offer them yet. Lanes that hear each other clash in 3 to 6 % of the pieces instead of 12 to 27 (13.23.5), and partners play in time nearly as real ones do |
| Lead and backing voices | **Separated** ([M58](../gui-plan/m58.md), step 3): told apart by Mega 53 at no cost in time; about 155 of 297 sung songs have backing voices (13.23.6). As lanes of a walk: played, but not offered yet |
| Pieces from the same letter of their own song | No, but from a section with the same role: loud for loud, busy for busy (13.22.7) |
| Chords from the song without its drums | No: as from the mix |
| Sections found with the help of the parts | No: no gain beyond chance on 20 songs, and a little worse by ear |

The tagger would be worth another look for something other than names: its inner description of a sound as a space of its own, for instance, which nobody has tried here.

## 13.15 Ideas: what the parts could be used for

**Status.** Of (b), the ring that plays a solo is **built** ([M49](../gui-plan/m49.md)); a button in the player that goes to the next one is not. (j) is **built** as [question and answer](../how-it-works/parts.md#question-and-answer), with the statistic *Turns* ([M51](../gui-plan/m51.md)). (c), for singers, is **built** as [*Singers finish*](../how-it-works/walks.md#singers-finish), and (d) as [*Who plays*](../how-it-works/mixed-walks.md#who-plays) ([M52](../gui-plan/m52.md), after the spike in [13.19](#1319-spike-walks-that-hear-who-plays)). (a) is **built** as [the Mixer](../how-it-works/mixing.md) ([M53](../gui-plan/m53.md), after the spike in [13.20](#1320-spike-a-mixer-in-the-player)). The others are open.

Once a song is apart into its parts and instruments, they can serve more than *Tune*, *Who plays*, the chords and the walks that mix them. These ideas were gathered during [M48](../gui-plan/m48.md) (2026-12-25), and the user wants all of them looked into.
Only the last, (k), has been measured, and briefly.

**Listening**

- **(a) A mixer in the player.** A slider for each part: the voice down to sing over the band, the piano forward, the drums off. The player can now play one part *in place of* the song. As the parts add up to the song, all of them at full level should be the song itself (not quite, as they are stored: [13.20.1](#13201-the-parts-do-not-quite-add-up-to-the-song)). Walks that mix parts already play several at once,
  so much of what it needs is there. **Built** as [M53](../gui-plan/m53.md), with a slider for whoever leads and one for each lane of such a walk: [A mix of a song's parts](../how-it-works/mixing.md).
- **(b) Go to the solos.** M48 finds who carries the tune at every beat. The stretches of one leader could be a ring of the portrait, as the phrases are, and a track of Timelines; a click plays that stretch, and only that.

**Walks**

- **(c) Jumps that cut nobody off.** An ordinary walk does not know that somebody is singing or playing a solo where it leaves a song. Let $`\ell(b)`$ be the level of the leading part at beat $`b`$, in dB beside the song's loudness, and $`q`$ a level that counts as rest. A jump from beat $`a`$ to beat $`b`$ could cost

  $`c = \lambda \, [\max(0, \ell(a) - q) + \max(0, \ell(b) - q)]`$

  more, so that walks change songs where the leader breathes. Walks that mix parts do this for the voice already ([M45](../gui-plan/m45.md)). How many good jumps are left was measured in [13.19.1](#13191-jumps-that-cut-nobody-off): enough if only singers count, too few for every leader.
- **(d) Walks that mix instruments**: a trumpet over the piano of another song. First in line after M48.
- **(e) Following an instrument.** A walk from solo to solo, or one that hands the tune from the trumpet to a saxophone: (b) says where they are, and the instruments' names serve to choose.

**Exploring the library**

- **(f) The same tune elsewhere.** A tune is known by its steps rather than by its notes, whatever the key, the speed and the instrument. With the line read from the leader, 81 % right in 20 real solos where the mix gives 63 % (M48), melodies could be looked for as chords are in *Similar passages* ([13.9](#139-spike-chords-from-the-parts)),
  in the twelve keys. Finding versions of a piece is an old problem, mostly solved with chroma (Serrà et al. 2008 [104]). The library has several versions of *Body and Soul* and of *Dinah* to try it on. To be found out: whether one wrong note in five is few enough, and how often players leave the tune as written.
- **(g) Similar passages by one part**: other songs with this bass, or these drums, whatever is played over them.

**Rhythm**

- **(h) Who plays ahead, who plays behind.** Much of what is called swing, or *laid back*, is a player landing a little after the others. In 456 jazz solos the soloists' downbeats come on average some 30 ms late, and delaying them that much made jazz musicians far likelier to call a performance swinging, though they could not tell
  what had changed (Nelias et al. 2022 [105]). On records measured by hand, too, the soloists' downbeats come after the drummer's (Friberg & Sundström 2002 [106]). With the parts apart, it is the median over the beats of

  $`\delta_p = \mathrm{med}_b \, (t_p(b) - t_{\text{drums}}(b))`$

  where $`t_p(b)`$ is the moment at which part $`p`$ starts the note nearest to beat $`b`$. To be found out first: whether the separation keeps the starts of the notes sharp enough for 10 ms, which songs whose true parts are known (MUSDB18) can tell.
- **(i) The drum kit in the rhythm wheels**: kick, snare and hi-hat, found right 77 to 86 times of 100 ([13.13](#1313-spike-more-instruments-better-separated)).
- **(j) Conversations**: who answers whom, as the piano answers the horns in *So What*. When one part's level follows another's rests, their levels correlate negatively at a lag of a few beats. It is not clear yet what one would do with it.

**(k) Measures and spaces for each part.** The analysis describes each beat of a song by [257 numbers](../how-it-works/spaces.md), all read from the mix. The same can be read from a part alone, which would give a space of drums, one of basses, one of voices, and everything built on spaces with them: the 3D view, the Map, the neighbours of a song, walks.
It is worth doing only if the parts say something that the mix does not. So 240 of the songs already separated were tried, two excerpts of 30 s from each. The 109 with all four parts sounding in both (16 artists) were described by timbre, brightness, activity and the pattern within the beat, from the mix and from each part:

| Described by | An excerpt finds the other one of its song first, among 109 | Of a song's 10 nearest, also nearest by the mix | Distances, against the mix's (ρ) |
|---|---|---|---|
| The mix | 76 % | | |
| Drums | 76 % | 32 % | 0.58 |
| Bass | 70 % | 20 % | 0.34 |
| The rest | 73 % | 37 % | 0.69 |
| Voice | 57 % | 22 % | 0.35 |

- **Each part has a character of its own**: by the bass alone a song is known nearly as well as by the whole mix. Chance would be 1 %. Part of it may be the sound of the record rather than of the player, as it was with voices ([13.7](#137-spike-the-voice-and-the-instruments)).
- **And it is news**: two thirds to four fifths of the nearest songs are others than by the mix. The parts also differ among themselves (ρ from 0.11, bass and voice, to 0.44, drums and the rest).
- **The four parts first.** Every separated song has them, so all songs can be compared. A space of trumpets would hold only the 84 songs that have one. The instruments could share a single space instead, with a point for each instrument of each song.
- **Not every measure suits every part.** Drums have no harmony, and the percussive measures say little about a voice. Beats in which a part rests must be left out: they would all lie at one point.
- **What it costs.** The analysis takes 444 MB for 681 songs, half of it notes and energies per semitone, which the parts have already. The other half for four parts would be some 0.9 GB, or half of that in half precision. The time is to be measured.
- **How to begin**: spaces of the four parts at the level of songs, as [perspectives of the Map](../how-it-works/songs-as-points.md), and (g). Spaces by beat, which the 3D view and the walks need, after that if the first ones are liked.

**In this order**: (b), nearly free with step 4 of M48; (c), which would make every walk better; (a), the most direct pleasure of having parts; then (k) and (g), which share their measures; (d) and (e); and the ones that need a spike first, (f), (h) and (i).

## 13.16 Ideas: pictures from the parts

**Status.** 3, 8 and 1 are **built** as [M49](../gui-plan/m49.md): the [portrait of who leads](../how-it-works/portraits.md#the-portrait-of-who-leads), [what comes back](../how-it-works/inside-one-song.md#what-comes-back-of-each-part) and the [river](../how-it-works/parts.md#the-river-of-the-band). The three can stand [side by side](../how-it-works/portraits.md#songs-side-by-side) for several songs ([M50](../gui-plan/m50.md)), as every picture made from now on will. 4, 6 and 2 are spiked ([13.18](#1318-spike-starts-of-notes-turns-and-finer-notes)) and **built** as [M51](../gui-plan/m51.md): the [band wheel](../how-it-works/portraits.md#the-band-wheel), [question and answer](../how-it-works/parts.md#question-and-answer) and the [painted score](../how-it-works/parts.md#the-painted-score). 5 and 7 are left out.

The pictures of 441Hz ([14](portraits.md)) show the sound of a whole song: how loud, how high, how bright, in which key. None shows *who* makes it. With the parts apart, a picture can give each player a colour or a place of its own, and the band itself can be seen: who comes in, who leads, who keeps repeating and who never does.

Eight pictures were sketched on real songs (2026-12-25), among them *So What*, *Bohemian Rhapsody*, *The Girl From Ipanema* and *Lonely Boy*. The leading part is the one found by M48.

1. **River of the band.** Time runs from left to right, and each part is a band as thick as it is loud, one upon another around a middle line. This is a *streamgraph* (Byron & Wattenberg 2008 [107]), first made for a person's listening history. The river of *So What* tells its story at a glance: bass and piano, the trumpet, a long stretch of saxophones,
   the piano, and the bass alone at the end. It could be a track of Timelines, taller than *Who plays* and easier to read from afar. The levels it needs are stored already.
2. **Painted score.** The notes of all parts, pitch upwards and time to the right, each part in its colour and the leading line bright over the others. Scores drawn this way, with a colour for each instrument, are known from the *Music Animation Machine* (Malinowski 1990 [108]), which knows the notes beforehand; here they are read from the record.
   In *So What* the walking bass draws zigzags under the trumpet. What gets in the way are the overtones, which leave faint copies of a line an octave or more above it.
3. **Portrait by who leads.** The [portrait](portraits.md#143-the-pictures), with other meanings for the same shape: the ribbon's distance from the centre is the height of the leading line, its thickness how loud the leader is, and its colour which instrument it is. A ring on the rim shows the stretches of each leader, and a click would play that stretch, idea (b) of
   [13.15](#1315-ideas-what-the-parts-could-be-used-for). *The Girl From Ipanema* goes from the singers to the saxophone, the piano and back to the singers. The drum solo of *St. Thomas* shows as if the percussion had a tune, which a drum solo has not: there the ribbon should break.
4. **Band wheel.** The [rhythm wheel](portraits.md#143-the-pictures) with a ring for each part, the bass inside and the voice outside. Each ring shows at which of 16 places of a beat its part starts its notes, on average over all the song's bars. In *The Girl From Ipanema* the bass falls on 1 and 3, and the guitar and the piano play around it.
   It shows how a groove is shared out, which the wheel of the mix cannot. It needs the starts of the notes of each part, which are not stored, and could take in the pieces of the drum kit, idea (i).
5. **Line-up flowers.** A flower for each song, with a petal for each part: always at the same angle, as long as the part's share of the song and as wide as it is loud. Among 20 songs drawn side by side, a solo piano, a jazz quartet, an orchestra and a rock band are told apart without reading a word. Small enough for the herbarium, or for the points of the Map from near.
6. **Question and answer.** The levels of two groups of parts, one above a line and the other below it. The theme of *So What*, in which the horns and the piano answer the bass, comes out perfectly. Few songs are built like that, though, and one must know beforehand which parts to put on which side. (Both turned out otherwise: [13.18.2](#13182-parts-that-answer-each-other).)
7. **Return map of a melody.** Each note against the next one: steps lie near the diagonal, leaps far from it. As a portrait of a soloist it says less than hoped. In *So What*, Davis, Coltrane and Adderley move by one or two semitones 51, 60 and 52 % of the time, and leap by five or more 12, 17 and 12 %.
8. **A tapestry for each part.** A square in which each point compares two moments of the song, as in the recurrence plot, but made from a single part. Lines beside the diagonal are passages that come back. The parts of one song weave very different cloths: in *Lonely Boy* the bass repeats a short figure from beginning to end, while the voice returns only with the verses and the choruses.

**How much a part comes back** is a measure that the eighth picture suggests. Let $`x_p(b)`$ be the notes that part $`p`$ plays in the eight beats from $`b`$ on, folded onto the 12 pitch classes, less their mean over the song. The part comes back at $`b`$ if something at least eight beats away is nearly the same,

```math
\max_{|b' - b| \ge 8} \; \cos\big(x_p(b), x_p(b')\big) > 0.7
```

and its return is the share of the beats at which it does, among those where it plays:

| Song | Bass | Accompaniment | Voice | Saxophone |
|---|---|---|---|---|
| *Lonely Boy* | 100 % | guitar 92 % | 74 % | |
| *The Girl From Ipanema* | 97 % | guitar 92 % | 94 % | 10 % |
| *Bohemian Rhapsody* | 81 % | piano 66 % | 19 % | |
| *Burning Down the House* | 99 % | synthesiser 44 % | 8 % | |
| *So What* | 85 % | piano 22 % | | 7 % (trumpet 15 %) |
| *St. Thomas* | 75 % | piano 6 % | | 27 % |

The singers of *The Girl From Ipanema* sing the same tune in every round, and Stan Getz hardly plays the same thing twice; the soloists of *So What* and *St. Thomas* repeat little too. So a low value may mean that a part is improvised, but not only that. The half-spoken voice of *Burning Down the House* has 8 %, perhaps as its notes are never quite the same,
and the bass of *So What*, improvised as well, has 85 %, as it walks up and down the same few notes. The value also depends on the limit, which was not tuned: at 0.6 the saxophone of *The Girl From Ipanema* has 35 %, at 0.8 it has 2 %. On the jazz solos whose places are known it does tell a solo from a theme ([13.17.3](#13173-what-comes-back-tells-a-theme-from-a-solo)).
So it can serve as a [perspective of the Map](../how-it-works/songs-as-points.md) too. For the drums, compared by the starts of their hits, it says little yet (43 % in *Lonely Boy*, whose beat hardly changes), so they need a better description ([13.17.2](#13172-how-to-keep-the-drums-hits)).

**Thought of but not drawn**

- **A braid**: a strand for each part, at its height and as thick as it is loud, that cross when one part climbs over another.
- **The parts in the 3D view**: a point for each part, moving at the same time, near one another when they sound alike. It needs the spaces of idea (k).
- **A pitch helix with a strand for each part**, on the helix of [14.3](portraits.md#143-the-pictures).
- **Phrases laid over one another**: all the phrases of a soloist from a common start, to see the shapes they prefer.

**What they share.** Up to 17 parts can appear in a library, and nobody tells 17 colours apart. In the sketches bass and percussion came out almost the same. A song has some six of them at most, so the names must be on the picture or appear on hover, and near colours should go to instruments of one family.

**In this order**, after looking at the sketches: the portrait by who leads (3), with its ring to click, as it gives (b) its place; the tapestry for each part (8) with its measure, the one that says most that no other picture says; the river (1), as nothing new must be read; the band wheel (4), together with the drum kit; the question and answer (6),
once the program can find by itself which parts answer each other, as those whose loudness goes up when that of the others goes down; and the painted score (2), once the overtones are dealt with.

Two are left out. The flowers (5) did not attract. The return map of a melody (7) has to be explained before it can be read, and even then the soloists look much alike on it; what it does say fits in two numbers, how often a part moves by step and how often it leaps.

## 13.17 Spike: solos, hits and what comes back

**Status.** **Built** as [M49](../gui-plan/m49.md). How it works today is in [How it works](../how-it-works/instruments.md#solos-of-the-bass-and-the-drums).

Three of the pictures of [13.16](#1316-ideas-pictures-from-the-parts) were drawn again on nine songs (2026-12-25), with one colour for each instrument: the portrait by who leads, the river and the returns of each part. Drawing them raised three questions, which were measured on the library of the development PC (680 songs).

### 13.17.1 Solos of the bass and the drums

Who leads ([13.13](#1313-spike-more-instruments-better-separated)) is chosen among the voice and the instruments. The bass and the drums are not candidates, as they play nearly all the time and lead hardly ever. So a bass solo went to whoever was heard faintly meanwhile: in *Moanin'* to a "voice" that is not there. A drum solo went to the percussion, with a tune that it has not.

When they do lead, the others are silent or nearly so. That can be read from the levels alone. Let $`D`$, $`P`$, $`B`$, $`V`$ and $`R`$ be the power of the drums, the percussion, the bass, the voice and the rest, averaged over 9 beats. The **drums** play a solo where

```math
10 \log_{10} \frac{D + P}{(R - P) + V + B} > 8 \; \mathrm{dB}
```

The percussion is taken out of the rest because it belongs with the drums. *What is left* would not do in its place: the hits that the first network has already given to the drums are in it upside down ([M48](../gui-plan/m48.md), step 1), and in the solo of *St. Thomas* it is only 3 dB softer than the drums. The **bass** plays one where

```math
10 \log_{10} \frac{B}{\sum_i P_i} > 10 \; \mathrm{dB} \quad \text{and} \quad 10 \log_{10} \frac{B}{L} > -3 \; \mathrm{dB}
```

with $`P_i`$ the power of each of those who could lead, the percussion among them as it may be a vibraphone, and $`L`$ that of what is left, but no more than $`(R - P) + V`$. What is left may hold an instrument without a name, which then leads, and not the bass. It may also hold a half of the bass itself, as in the solos of Paul Chambers with John Coltrane, so it is allowed to be a little louder. In both cases it must last 16 beats, a pause of less than 8 does not end it, and the soloist must be no more than 20 dB below the song. In a drum solo the drums themselves must be no more than 10 dB below the percussion, or it may be a tuned one.

On the jazz records whose sections were marked by people, the same ones as in 13.13:

| | Marked solos found | Beats of others' solos taken by mistake |
|---|---|---|
| Drums | 3 of 4 | none of 17,895 |
| Bass | 1 of 2 | 0.06 % |

The drum solo that was missed lasts 16 beats. The bass solo that was missed is Slam Stewart's in *I Got Rhythm*: he bows and hums along, and the networks hear a cello and a saxophone. Six marked solos are few to go by. But the library says the same: the rule finds 30 minutes of drums in 50 songs, among them the solos of *Blue 7* and *Pent-Up House* and the opening of *Countdown*, and 34 minutes of bass in 58, among them the
opening of *Haitian Fight Song* and the solos of *Cousin Mary* and *Moanin'*. In rock and electronic music it also finds the places where the bass is left alone with its riff, which is as it should be: nobody else leads there.

### 13.17.2 How to keep the drums' hits

The drums have no notes, so what they play is described by their hits: how strongly the sound rises at some places of each beat. To see which description is best, pairs of places of a song were compared, each 8 beats long, at the same place of the bar. Two that belong to the same part of the form (two choruses) should be more alike than two that do not. And at a distance of whole bars they should be more alike than at others. In 106 songs, as the
chance in 100 that the right pair is the more alike (50 is blind guessing):

| Description | Same part of the song | Same place of the bar |
|---|---|---|
| The mix's groove, 8 places a beat (stored) | 61.1 | 60.6 |
| The timbre of the mix's hits (stored) | 66.2 | 56.5 |
| One band, 16 places | 62.2 | 62.1 |
| One band, 16 places, the strongest in each | 63.0 | 62.5 |
| Three bands, 16 places, the strongest in each | 64.3 | 64.4 |
| **Three bands, 12 places, the strongest in each** | **64.5** | **64.5** |

The bands are below 150 Hz, up to 2.5 kHz and above, roughly where the kick, the snare and the cymbals are. Twelve places can be divided by 4 and by 3, so they fit sixteenths as well as triplets and swing. The numbers are low since a drummer often plays the same in the verse and in the chorus. The timbre of the hits tells the parts of a song apart better still, as a chorus is often louder and has more cymbals, but it hardly knows where in the bar it is: it hears what is hit, not the pattern. Of the patterns, the last row is the best in both columns.

The hits are read from the stored sound of the drums, a third of a second a song besides decoding it, and take 36 numbers a beat.

### 13.17.3 What comes back tells a theme from a solo

The measure of 13.16, *how much a part comes back*, had an open question: does a low value mean improvising? In 37 of the jazz records both the themes and the solos are marked. For whoever leads:

| | Comes back in the themes | Comes back in the solos |
|---|---|---|
| **Who leads** | 36 % | 8 % |
| The bass | 58 % | 47 % |

For who leads the theme comes back more in 33 of the 37 songs. The bass, which walks under both, hardly tells them apart. So for the leading line the measure says what one would hope, how much of a song is played again and how much is made up on the way.

**The drums need another limit.** For notes, two passages are the same if their cosine is above 0.7. Hits are never as alike: each falls a little early or late, now louder and now softer. With that limit, only 18 % of a drum machine came back. A fair limit is one that chance passes as seldom. In passages of *another* song nothing really comes back, so what is found there is chance. In 226 songs, each compared with itself and with another one:

| | Limit | Comes back in its own song | Found in another song |
|---|---|---|---|
| Bass | 0.7 | 77 % | 4 % |
| Voice | 0.7 | 48 % | 1 % |
| Drums | 0.7 | 27 % | 0.1 % |
| **Drums** | **0.5** | **66 %** | **2 %** |

Other ways to compare the hits were tried: spread over the neighbouring places, without the weak ones, with their mean left in or half of it. None finds more in the same song for as much found by chance.

As song statistics both are worth having. Over the library, *the tune comes back* goes from 6 % to 77 % (10th to 90th percentile, median 39) and *the bass comes back* from 33 to 99 (median 82). They depend on the artist more than *Repeats* does, which reads the whole sound (η² 0.53 and 0.56, against 0.40), and are not the same as it (ρ 0.49 and 0.65).

### 13.17.4 One colour for each instrument

Voice, bass and drums keep the colours of the portrait's lanes. The other thirteen were searched for in OKLCH, each within the hues of its family, so that those that play together in many songs differ most, to normal and to colour-blind eyes (the simulation of Machado, Oliveira & Fernandes 2009 [110]). The winds are spread wider than a family should be, as they take their solos one after another.

Pairs found together in 20 songs or more are at least 11.9 apart (OKLab, × 100); the closest are the electric guitar and the voice. For colour-blind eyes some stay close, the bass and the voice most of all (3.4). So a colour never stands alone: the name is on the picture, in the legend or under the mouse.

## 13.18 Spike: starts of notes, turns and finer notes

The next three pictures of [13.16](#1316-ideas-pictures-from-the-parts), the band wheel, the question and answer and the painted score, each needed something that was not known: when a part starts its notes, which parts answer each other, and which of the notes read are only overtones. The three were tried (2026-12-25) on songs whose notes are known, and then the pictures were drawn on songs of the library. They are built as [M51](../gui-plan/m51.md).

### 13.18.1 When a part starts its notes

A note that starts is a sudden rise of loudness. So the measure of the drums' hits ([13.17.2](#13172-how-to-keep-the-drums-hits)) was tried on every part: each 6 ms, how much louder the sound has become, in dB, here averaged over the three bands into which the drums are divided. Of each beat, 12 places are kept, each with the strongest rise that falls in it.

Two things were asked. Does the measure tell a place where a note starts from one where none does (AUC: 50 is guessing, 100 is perfect)? And does the *average bar*, which is what the wheel would draw, look like the true one (their correlation *r* over the 48 places of a bar of 4 beats)? The truth comes from one minute of each of the 20 songs of BabySlakh, separated by the program as any other song, and from 19 jazz solos of the library that the Weimar Jazz Database has written down note by note [109].

| Part | Songs | AUC | *r* of the average bar |
|---|---|---|---|
| Bass | 19 | 97 | 0.92 |
| Piano | 18 | 94 | 0.92 |
| Electric guitar | 11 | 91 | 0.84 |
| Acoustic guitar | 8 | 91 | 0.87 |
| Trumpet | 2 | 94 | 0.75 |
| Percussion | 2 | 94 | 0.54 |
| Drums, all pieces in one number | 20 | 75 | 0.67 |
| Voice (a sampled choir) | 7 | 68 | 0.29 |
| Synthesiser | 7 | 65 | 0.38 |
| Woodwinds | 4 | 64 | 0.02 |
| Violins | 9 | 59 | 0.01 |
| **Real solos** of saxophone and trumpet | 19 | 84 | 0.75 |

So it reads well what is struck, plucked or blown hard, and hardly what swells: strings, soft woodwinds and pads. How well it reads a real singer is not known, for want of songs whose sung notes are written down.

- **Seven other ways were tried**, among them the flux that forgives a vibrato (SuperFlux, Böck & Widmer 2013), a flux weighted by loudness, the rises of each semitone, and those of the notes already read. The best two do about as well as this one; the rises of the notes are the worst nearly everywhere. So the simplest stays, which the program has already.
- **Only the peaks count**, those that nothing exceeds within 35 ms on either side. Without this, a note also lights the place beside its own. The average bar gains a little (piano 0.89 → 0.92, solos 0.72 → 0.75).
- **A drone must stay dark.** Beside its own strongest rise, a bass that holds one note through the song lights the whole ring, as nothing in it stands out. So a rise is measured against at least 2 dB. The bass's notes begin with some 2.2 dB in the median of 64 songs, and the drone of *Love Respect Truth* has 0.3.
- **What is left has no ring**: it mostly echoes the starts of the others.

### 13.18.2 Parts that answer each other

Two parts talk to each other if one grows louder where the other falls silent, and by turns. Let $`a(b)`$ and $`c(b)`$ be the levels of two sides at beat $`b`$, in dB, not below −30 dB beside the song, and smoothed over 0.7 beats. In a window of 48 beats around $`b`$,

```math
s(b) = -\,\mathrm{corr}_{48}(a, c) \quad \text{if both vary by at least 4 dB (standard deviation), else } 0
```

is near 1 where they alternate. How much a song *talks* is

```math
S = \frac{1}{B} \sum_{b=1}^{B} \max\big(2\,s(b) - 1,\; 0\big)
```

with $`B`$ its beats. The two sides are found by trying every pair of parts, without the drums, and keeping the pair with the largest $`S`$. Then every other part may join either side, its power added, as long as $`S`$ grows by it. That takes 1 to 3 ms a song.

**It finds the famous conversations by itself.** First come *Pledging My Time*, Dylan's voice and the harmonica (which the networks call woodwinds), and *St. Louis Blues* and *Lost Your Head Blues*, Bessie Smith and the cornet that answers her. In *So What* it is the bass against the piano and the saxophones, above all at the theme and at its return.

**They are not as rare as 13.16 says.** Chance was measured by moving one side against the other by some random time, 20 times for each song. Of 660 songs, 315 talk more than in any of the 20 cases, where chance alone would give some 31. In 226 songs the parts take turns ($`s > 0.6`$) in more than a tenth of the song, in 114 in more than a fifth, and in 57 in more than 30 %.

It is only the loudness that is compared. A singer and the band that plays between the verses count as a conversation, and so does a part that the networks have divided between two names. The ear must say whether it is one.

### 13.18.3 The notes of a painted score

**One line where there is one.** The notes stored of a part hold its overtones as well. For a part that plays one note at a time, the line that the program already follows ([13.6](#136-spike-the-tune)) leaves them out. Against BabySlakh, 91 % of the notes of the bass's line are right and it finds 81 % of them; without the line, 29 % are right. (The basses of BabySlakh sound an octave below what is written, which was put right first.) For the trumpet, 94 % are right in place of 38 %.

**Without overtones where there are chords.** A note is dropped if another one is at least as strong 12, 19, 24, 28, 31, 34 or 36 semitones below it, where its overtones lie. That helps the electric guitar, whose false notes are overtones in 70 % of the cases: 40 % of its notes were right, and now 51 % are, while it still finds 57 % instead of 59 %. The piano (70 % right) and the acoustic guitar (59 %) gain next to nothing.

**A beat is too coarse for a solo.** The notes are stored once a beat, but the soloists play 2.4 notes a beat. Read again at more steps a beat, on 22 solos of the Weimar Jazz Database:

| Steps a beat | Written notes that appear | Time with the right note |
|---|---|---|
| 1 (as stored) | 37 % | 48 % |
| 2 | 51 % | 59 % |
| 3 | 58 % | 64 % |
| **4** | **63 %** | **67 %** |
| 6 | 67 % | 69 % |

Four steps give most of the gain. Kept whole they would take four times the room, some 2 to 3 MB a song. With one byte a note, and nothing where hardly anything sounds, they take 50 to 90 kB.

**Notes that no bass plays.** In a sample of 76 songs, 4 % of the bass's notes lie below E1, the lowest string of a double bass. In half of them the note itself hardly sounds, but the octave above it does, more than 15 dB louder: the ear would hear that one. Taken an octave up, they fall into place, in *Giant Steps* for one, and none of the 1 864 notes of BabySlakh's basses is moved.

## 13.19 Spike: walks that hear who plays

Two wishes for the walks met here (2026-12-26): (c) of [13.15](#1315-ideas-what-the-parts-could-be-used-for), jumps that cut nobody off, and (d), instruments in the [walks that mix parts](../how-it-works/mixed-walks.md). Both were measured on the 680 songs of the development library. They are built as [M52](../gui-plan/m52.md), where the numbers were measured again; "now" is before it. On the way the walks that mix parts were found to need more: notes that fit (13.19.3), a tempo that is not imposed (13.19.4) and sounds that go together (13.19.5). Section 13.19.6 is about the sound of the instruments themselves.

### 13.19.1 Jumps that cut nobody off

A jump leaves a song after one beat and lands on another somewhere else. It cuts a singer off if the voice sounds on both sides of the place where the song is left, or of the place where the next one is entered. So for every beat $`r`$ let

```math
\ell(r) = \min\bigl( \ell_{-}(r),\ \ell_{+}(r) \bigr) ,
```

where $`\ell_{-}`$ and $`\ell_{+}`$ are the voice's mean levels in the 0.2 s before the beat starts and in the 0.2 s after, in dB beside the song. Above −25 dB, a cut there is counted as an interruption. The same can be asked of [whoever leads](../how-it-works/instruments.md#who-leads), a singer or an instrument.

**How many places are left.** Only 18 % of all beats interrupt no leader, and half the time the next such beat is more than 4 s away, one time in ten more than 45 s. Guitars and pianos hardly ever pause. If only singers count, 67 % of the beats are free, because in many songs, or for long stretches, nobody sings.

**What it costs at a single cut.** From 120 cuts of each of three presets, the best jump of all was set beside the best one that interrupts nobody:

| | Jumps that interrupt nobody already | Cuts with no such jump | [Seam](../how-it-works/walks.md#the-seam) higher by |
|---|---|---|---|
| Whoever leads | 3–8 % | 40–59 % | 5–11 points |
| **A singer** | **55–60 %** | **9–18 %** | **1–3 points** |

**What it costs over whole walks.** Walks from the same 66 starts (22 for each of *Patchwork*, *Drift* and *DJ*), with a cost for interrupting, half of it for leaving and half for landing. Each half grows from nothing at −30 dB to its whole at −15 dB:

```math
k(r) = \mathrm{clip}\Bigl( \frac{\ell(r) + 30}{15},\ 0,\ 1 \Bigr), \qquad C = \tfrac12 \bigl[ k(a + 1) + k(c) \bigr]
```

for a jump from beat $`a`$ to beat $`c`$, in units of the cut's typical score, as the other [steering costs](../how-it-works/walks.md#steering). *Bar* was on, as it is by default.

| | Jumps that cut a singer off | Share of the walk that is sung | Seam |
|---|---|---|---|
| Walks as now | 49 % | 41 % | |
| With this cost | 3 % | **13 %** | +2.1 ± 1.4 |
| **With the cost below as well** | **4 %** | **39 %** | **+4.5 ± 1.3** |

**The catch.** The surest way never to interrupt a singer is to go where nobody sings, and that is where the walks went: the share of the walk that is sung fell from 41 % to 13 %. So a landing where nobody is about to sing has to cost something too, less than an interruption, and a singer's pause becomes the best place of all:

```math
C = \tfrac12 \Bigl[ k(a + 1) + \max\bigl( k(c),\ \beta\,(1 - \sigma(c)) \bigr) \Bigr] ,
```

with $`\sigma(c)`$ the share of the 8 beats from $`c`$ on in which a singer leads. How large $`\beta`$ must be depends on the preset, as short pieces find a stretch without singing more easily. The singing stays as it was (within 5 points) with 0.3 in *Patchwork* and 0.2 in *Drift* and *DJ*:

| | Seam, $`\beta = 0.1`$ | 0.2 | 0.3 | Sung, now | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|
| Patchwork | −6.3 | −3.2 | **+0.9** | 42 % | 12 % | 27 % | **37 %** |
| Drift | +2.7 | **+5.8** | +9.6 | 39 % | 26 % | **42 %** | 52 % |
| DJ | +6.3 | **+6.6** | +8.4 | 41 % | 29 % | **38 %** | 46 % |

Each value may be off by 2 to 3 points (the seam) or 4 to 5 (the singing). So the price is next to nothing in *Patchwork* and some 6 points in *Drift* and *DJ*, twice that of [*Bar*](../how-it-works/walks.md#keeping-the-bar). The pieces last hardly longer than before, and *Bar* is kept as well as without.

**Whoever leads is not worth it.** The walks can avoid interrupting the leader too, in 89 % of the jumps instead of 5 %, but the seams are 6.7 ± 1.5 points higher, and some 9 in *Drift* and *DJ* (measured without *Bar*), before anything is done to keep the singing. A guitar that is cut in the middle of a riff is also less of an accident than a word cut in two.

This is all read from the levels of the separated voices, not judged by ear.

### 13.19.2 Instruments in the walks that mix parts

A [patchwork of parts](../how-it-works/mixed-walks.md#the-patchwork) has four lanes, and each can play only one thing: the drums, the bass, the rest, the voice. Since [M48](../gui-plan/m48.md) the rest is separated into its instruments. So a trumpet could take the place of the singer, and a piano alone that of the whole rest.

**There are enough of them.** A piece of 16 beats needs a song with bars of four beats, in which the instrument plays loud enough (−20 dB), in 90 % of the beats to carry the harmony, or in 65 % to carry the tune, half of them as the leader:

| | Harmony: songs | Tune: songs | | Harmony: songs | Tune: songs |
|---|---|---|---|---|---|
| Voice | – | 391 | Piano | 261 | 172 |
| Trumpet | 90 | 84 | Organ | 40 | 14 |
| Low brass | 72 | 35 | Synthesiser | 67 | 34 |
| Saxophone | 137 | 122 | Electric guitar | 251 | 205 |
| Woodwinds | 82 | 68 | Acoustic guitar | 96 | 20 |
| Violins | 56 | 43 | Plucked strings | 38 | 30 |
| Cellos | 41 | 7 | Percussion | 61 | 24 |

In 543 songs some instrument leads for such a stretch, more than the 391 with a singer who does.

**Their chords agree as well.** A trial planner gave the lanes of the harmony and of the tune to other parts. It made a walk of a minute from each of 48 starts, with pieces of 8 s. In the first row are the walks as they are now:

| Harmony | Tune | Agreement, bass | Agreement, tune |
|---|---|---|---|
| The rest | The voice | 0.66 | 0.56 |
| The rest | Whoever leads | 0.65 | 0.55 |
| The rest | Instruments only | 0.66 | 0.47 |
| Electric or acoustic guitar | The voice | 0.67 | 0.53 |
| Any guitar or keyboard | Whoever leads | 0.66 | 0.56 |
| Piano | Trumpet, saxophone, woodwinds, low brass | 0.67 | 0.46 |
| Violins or cellos | The voice | 0.64 | 0.51 |

No lane was ever left without a piece. Instruments agree a little less, since there are fewer of them to choose from. With *Whoever leads* three pieces in four are still sung.

**A trumpet is no piano.** In a quarter of the places where a piece could start, two or more instruments of the song play enough to carry the harmony. On chords they all tie, as the chords are the song's. But a wind plays one note at a time and a piano whole chords. The stored notes tell how much of the harmony each really plays: with $`c_b`$ the three pitch classes of the song's chord at beat $`b`$ and $`Y_b`$ those that the instrument plays there, let

```math
H = \frac{1}{3n} \sum_{b=1}^{n} \lvert c_b \cap Y_b \rvert
```

over the $`n`$ beats of the piece. A beat without a chord counts 0. Medians over the places where each could carry the harmony:

| | $`H`$ | | $`H`$ | | $`H`$ |
|---|---|---|---|---|---|
| Acoustic guitar | 0.52 | Organ | 0.47 | Low brass | 0.34 |
| The whole rest | 0.49 | Synthesiser | 0.47 | Woodwinds | 0.34 |
| Piano | 0.47 | Plucked strings | 0.40 | Violins | 0.34 |
| Electric guitar | 0.47 | Cellos | 0.39 | Saxophone, trumpet | 0.28, 0.27 |

So in the program ([M52](../gui-plan/m52.md), step 3) a piece for the harmony loses $`0.1\,(1 - H)`$ of its worth, once anything but the rest may carry it. Over walks of a minute from 36 starts, with any guitar or keyboard for the harmony:

| Cost | $`H`$ of the walks' harmony | Agreement of the harmony | bass | tune |
|---|---|---|---|---|
| 0 | 0.54 | 0.72 | 0.65 | 0.56 |
| **0.1** | **0.65** | **0.76** | **0.66** | **0.57** |
| 0.2 | 0.72 | 0.79 | 0.66 | 0.57 |

The harmony becomes fuller and the agreement loses nothing. More would do no harm to the chords either, but the choice would lean ever more on the few songs with the fullest playing.

**Four lanes are enough.** While somebody sings, a wind or a bowed string sounds beside the voice in 18 % of the beats, and two guitars or keyboards sound together in 14 % of all beats. A second tune would be the exception in the records too.

### 13.19.3 The notes as well as the chords

A tune can agree with the chord and still sit a semitone beside a note that sounds, which is what is heard as wrong. The notes of every part are stored, so this can be asked directly. At each beat let $`x_i`$ be how strongly the piece plays the pitch class $`i`$, moved to its new key, and $`Y`$ the pitch classes that the harmony's lane plays, both leaving out what is weaker than 0.3 of the strongest. Then

```math
F = \frac{\sum_b \sum_{i \in Y_b} x_{bi} \;-\; \sum_b \sum_{i \in N_b} x_{bi}}{\sum_b \sum_i x_{bi}} ,
```

where $`N_b`$ holds the pitch classes a semitone beside one of $`Y_b`$ that are not in $`Y_b`$ themselves. The first sum is what falls **on** a note of the harmony, the second what falls **beside** one.

The measure tells what belongs together. In the songs themselves, 38 % of a voice's notes fall on a note of the rest and 19 % beside one; with the rest of another passage drawn at random, 22 % and 32 %. For the bass it is 51 % and 22 %, against 23 % and 31 %.

The walks of now lie in between. Adding $`0.25\,F`$ to the worth of a piece for the bass or the tune, for the 400 best by the chords:

| | Bass on | beside | Tune on | beside | Agreement, bass | tune |
|---|---|---|---|---|---|---|
| Chords only, as now | 47 % | 24 % | 31 % | 25 % | 0.66 | 0.56 |
| **Notes too, 0.25** | **59 %** | **17 %** | **47 %** | **15 %** | **0.64** | **0.53** |
| Notes too, 0.5 | 65 % | 13 % | 59 % | 11 % | 0.61 | 0.51 |

So a quarter takes away more than a third of the tune's clashes and hardly touches the chords, and the same holds for every choice of instruments above (the tune beside a note: 11–15 % instead of 20–25 %). At a half the notes begin to win over the chords. It adds some 0.2 s to the planning of a minute. As the pieces are chosen by the measure that judges them here, the ear has the last word.

In the program ([M52](../gui-plan/m52.md), step 2) the notes count for every key a piece could be moved to, and not only after the chords have chosen one. Then the chords of the tune lose nothing at all (0.54 with the notes and without them, over 100 other starts).

**Who leads takes 33 ms a song** to work out, 23 s for the library, too long to wait for at each start. It has to be kept.

### 13.19.4 The tempo of the harmony

Songs that sound together must share a beat, so a walk that mixes parts has one steady tempo, and everybody is bent to it. That is felt as a loss: a song that breathes is put on a grid, and one that is set too fast drags all the others along. But the shared beat need not be steady. It can be that of **one** of the songs, the one that carries the harmony. It then plays exactly as it was recorded, not stretched at all, and the others are laid on its beats, which costs nothing new, as every beat is put in its place already.

When the harmony goes on to another song, the tempo becomes that song's. Medians over 48 starts, walks of a minute:

| *Stretch by* | The others stretched by, steady | following | The tempo steps by | From the first song to the last | Agreement of the bass, steady | following |
|---|---|---|---|---|---|---|
| 12 % | 3.3 % | 3.4 % | 3.9 % | 7.7 % | 0.63 | 0.65 |
| 6 % | 2.4 % | 2.2 % | 3.0 % | 6.4 % | 0.64 | 0.63 |
| 3 % | 1.4 % | 1.5 % | 1.9 % | 3.8 % | 0.60 | 0.62 |

So nothing is lost by following, and nobody is bent more than before. The limit now holds for the steps of the tempo as well. Even at 3 % no lane is ever left without a piece. By ear, in walks from the same starts, following sounds **more natural** than the steady tempo, even though it changes a little: it becomes the choice at first, and the steady tempo stays as an option.

### 13.19.5 Sounds that are alike

Nothing told a walk that mixes parts [which sounds go together](../how-it-works/mixed-walks.md#where-it-fails): the voice of a Baroque aria could come over a metal guitar, if the chords allowed it. The blocks on which ordinary walks judge their jumps can tell. Six of them describe the sound and not the harmony: spectrum, timbre, register, dynamics, percussion and modulation. For two passages $`p`$ and $`h`$, with $`\bar{\mathbf{x}}_k`$ the mean coordinates of a passage in block $`k`$ and $`s_k`$ the block's typical distance, let

```math
D(p, h) = \frac16 \sum_{k=1}^{6} \frac{\lVert \bar{\mathbf{x}}_k(p) - \bar{\mathbf{x}}_k(h) \rVert}{s_k} ,
```

and $`u`$ the share of random pairs of passages that are closer than that. A piece for the bass, the drums or the tune loses $`w\,u`$, with $`h`$ what the harmony plays meanwhile, and one for the harmony too, with $`h`$ the last 8 beats of its piece before. The passages are heard whole, as their songs play them, not only the part that is taken.

The songs' genres, as their files give them, were the judge. Gathered into five families (rock and pop, jazz, classical, metal, electronic), they are known for 469 of the 680 songs. Over 60 starts, walks of a minute:

| $`w`$, bass, drums and tune | harmony | Heard together, of one family | The harmony stays in its family | Agreement of the harmony | bass | tune |
|---|---|---|---|---|---|---|
| 0, as now | 0 | 49 % | 53 % | 0.71 | 0.64 | 0.53 |
| 0.3 | 0 | 60 % | 54 % | 0.72 | 0.63 | 0.52 |
| 0 | 0.3 | 59 % | 61 % | 0.77 | 0.67 | 0.54 |
| 0.6 | 0.3 | 63 % | 59 % | 0.75 | 0.63 | 0.51 |
| 0.6 | 0.6 | 64 % | 71 % | 0.75 | 0.61 | 0.51 |

Two passages at random are of one family in 30 % of the cases. The shares may be off by 3 to 5 points. So the sound can count for next to nothing in the chords, and the number of songs and artists in a walk hardly changes either (18 songs, 10 artists). More than 0.6 adds little.

Staying near the sound of the **starting song**, as *Anchor* does, works less well: with 0.6 the pieces of the starting song's family go from 42 % to 50 %. Few songs fit at once in chords, beat and bars, and choosing the walk's **Songs** does it surely.

By ear, a walk with $`w = 0.3`$ for all **holds together better** than one from the same start with whatever sound comes. So it is on at first, and can be turned off.

### 13.19.6 A window for each instrument

When a piece is [laid on the walk's beat](../how-it-works/mixed-walks.md#laying-a-part-on-the-beat), its sound is taken apart in short windows and put together again. A long window smears the attacks, a short one blurs the notes. The drums, the voice, the bass and the rest have theirs already (1 024, 2 048, 4 096 and 4 096 samples), and the instruments need one each.

So 14 passages of 16 beats of every instrument, each from another song, were stretched or squeezed by 6 or 10 % and moved by one or two semitones, with each of the three windows. The **attacks** are the rises of the level, and their likeness is the correlation of the rises before and after. The **notes** are the spectrum with three bins a semitone, and their likeness is the mean cosine between the spectra before and after, the loud moments counting more. Medians, attacks and notes:

| | 1 024 | 2 048 | 4 096 |
|---|---|---|---|
| Trumpet | 0.92 · 0.995 | **0.91 · 0.995** | 0.90 · 0.995 |
| Low brass | 0.87 · 0.979 | **0.82 · 0.995** | 0.77 · 0.997 |
| Saxophone | 0.92 · 0.995 | **0.91 · 0.997** | 0.87 · 0.997 |
| Woodwinds | 0.92 · 0.993 | **0.91 · 0.997** | 0.90 · 0.998 |
| Violins | 0.92 · 0.988 | **0.90 · 0.995** | 0.86 · 0.997 |
| Cellos | 0.83 · 0.976 | **0.79 · 0.993** | 0.76 · 0.997 |
| Organ | 0.85 · 0.977 | **0.80 · 0.994** | 0.71 · 0.998 |
| Plucked strings | 0.92 · 0.972 | **0.85 · 0.989** | 0.80 · 0.996 |
| Percussion | 0.96 · 0.977 | **0.94 · 0.983** | 0.87 · 0.996 |
| Electric guitar | 0.83 · 0.957 | 0.68 · 0.982 | **0.63 · 0.991** |
| Synthesiser | 0.83 · 0.911 | 0.77 · 0.980 | **0.61 · 0.994** |
| Piano | 0.90 · 0.930 | 0.84 · 0.979 | **0.77 · 0.994** |
| Acoustic guitar | 0.86 · 0.865 | 0.79 · 0.943 | **0.66 · 0.986** |
| *For comparison:* the voice | 0.90 · 0.981 | **0.86 · 0.987** | 0.80 · 0.990 |
| the rest | 0.80 · 0.910 | 0.71 · 0.965 | **0.56 · 0.986** |

With 2 048 samples nine of the instruments keep their notes about as well as the voice does, and more of their attacks than with a longer window. The piano, the synthesiser and the guitars play low notes and several at a time, as the rest does, and get its window. Nobody has compared them by ear.

## 13.20 Spike: a mixer in the player

2026-12-26. The idea is (a) of [13.15](#1315-ideas-what-the-parts-could-be-used-for): a slider for each part, to turn the voice down and sing over the band, or to bring the piano forward. It is **built** as [M53](../gui-plan/m53.md), as [A mix of a song's parts](../how-it-works/mixing.md) describes. Everything was measured on the 680 songs of the development PC, all of them separated.

### 13.20.1 The parts do not quite add up to the song

When a song is separated, its four parts add up to it exactly. But they are then stored in Ogg Vorbis, which, as MP3 does, leaves out what the ear should not miss. Each part is coded by itself, with its own errors, and the errors add up too. In 20 s of 120 songs, the sum of the four stored parts is 19 dB above what it lacks (5–95 %: 15–25), and that is not the same at every height:

| | Under 200 Hz | 200 Hz – 2 kHz | 2–8 kHz | 8–16 kHz |
|---|---|---|---|---|
| The sum above its error | 25 dB | 21 dB | 11 dB | 6 dB |

A part alone hides this, as each was coded to sound right by itself. But a mixer that added up the parts, with every slider at full, would play a slightly rough copy of a song whose file is at hand. The instruments add up to the rest no better (19 dB).

There is a better way. **Start from the song itself, and add or take away only what the sliders change.** Let $`x`$ be the song as its file has it, $`\hat{s}_p`$ the stored part $`p`$, and $`g_p`$ what its slider says: 1 at full, 0 off. For any number $`g_0`$ the mix can be written as

```math
y = g_0\, x + \sum_p (g_p - g_0)\, \hat{s}_p .
```

If the parts were perfect, $`g_0`$ would not matter. As they are not, each brings its error $`e_p`$ in proportion to how far its slider is from $`g_0`$: the error of the mix is $`\sum_p (g_p - g_0)\, e_p`$. With $`g_0 = 0`$ the parts are simply added up. With $`g_0 = 1`$ and all the sliders at full nothing is added, and the mix **is** the song. A choice in between is the mean of the sliders, each counting by the power $`P_p`$ of its part:

```math
g_0 = \frac{\sum_p g_p P_p}{\sum_p P_p} .
```

To compare them, the stored parts stood for the true ones and were coded once more. The mix of the first is what should be heard, that of the second what would be. Both were cut into short moments (46 ms) and thirds of an octave. The table says in how many of these pieces the error is less than 13 dB below the music, which is where it has a chance of being heard. (The mark is for comparing, and not a threshold of hearing.) Medians over 12 s of 70 songs with a singer:

| | Parts added up | From the song, $`g_0 = 1`$ | $`g_0`$ the mean of the sliders |
|---|---|---|---|
| All at full | 37 % | **0** | **0** |
| Voice 6 dB down | 38 % | 4 % | **2 %** |
| Voice 6 dB up | 38 % | 2 % | **1 %** |
| Voice off | 41 % | 19 % | **17 %** |
| Drums off | 40 % | 19 % | **18 %** |
| Bass off | 40 % | 4 % | **3 %** |
| The rest off | 41 % | 38 % | **32 %** |
| Bass and drums only | **46 %** | 66 % | 58 % |
| Voice alone | **54 %** | 78 % | 71 % |
| Bass alone | **52 %** | 78 % | 67 % |

So the song is the better start as long as most of it still plays. When little is left, it is the parts: taking nearly everything away from the song leaves all the errors behind.

*When to change over.* 56 songs with the first eight mixes that change something and eight drawn at random gave 893 mixes. For each the best of nine rules was found, and how much worse each rule is. The winner takes the mean of the sliders, but $`g_0 = 0`$ when the parts that are off hold **more than half** of the power. It has 0.7 points more than the best, and 4.8 at worst in 95 % of the mixes. Always taking the mean costs 2.4 points, a change-over at a third 1.2, and always adding up the parts 23.

*With the instruments.* The rest is stored twice, as itself and as its instruments. Should a mix that turns down the piano correct the song with the piano only, or go from the song to the rest and from there to its instruments? In 768 mixes of 64 songs with three instruments or more, the first is better (21.9 % of the pieces against 24.1 %), as it brings fewer errors in. So the file of the rest is not needed where the instruments are.

*Gradually.* With the instruments the best place for the change-over is a little later, at 70 or 80 % of the power, while with the four parts it is at 50 to 60. Going over from the song to the parts gradually, between 50 and 70 %, is within 0.2 points of the best for both, and leaves no sudden step while a slider is moved.

### 13.20.2 What it takes

- **Reading the files is cheap.** A song has six sound files if its instruments were separated, ten at most. To open them all, find a place and read the first half second takes 6 ms, and each second of music 4 ms.
- **But the end of an Ogg file is a trap.** Whoever jumps into the last page of one with `libsndfile` lands up to 1 024 samples (23 ms) off, as the library counts back from an end that has been cut. It happens in the last 6 s of a song, in 22 % of the jumps into its last half second and in 1 to 5 % of those before. A part taken away 23 ms out of step is not taken away at all. Jumping to the page before and reading on from there is always right (280 files).
  `ffmpeg`, which reads the parts for the walks, does not have the flaw.
- **The song's own file** is read by `ffmpeg`, in stretches. A stretch takes some 40 ms, whether of one second or of four. Stretches of 4 s join without a seam: in 60 MP3, 60 FLAC and 7 WAV files the first 50 ms after a join differ from the same place read in one go by no more than any other moment does (100 dB below the music, 63 at worst).
- **The song and its parts are in step**, to the sample, in all three formats.
- **A song with one channel** would come 3 dB too soft beside its parts, as `ffmpeg` lowers it when it makes two of it. The library has none, so a test must have one.
- **The limiter of the walks will not do.** It bends whatever is above 0.8 of full scale, and records are mastered up to 1. It would change a song with all its sliders at full.

### 13.20.3 A slider for whoever leads

The voice is not always what one wants to turn down. In a jazz record it is the soloist, who is now the trumpet and then the piano. Since [M48](../gui-plan/m48.md) the program knows [who leads](../how-it-works/instruments.md#who-leads) at every beat, so one slider could follow the lead from one player to the next. That makes sense only if the lead does not flicker. In the 679 songs where somebody leads:

- The lead changes **0.8 times a minute**, and in 95 % of the songs less than twice.
- A turn lasts 43 s in the median song, and in 95 % of them at least 16 s.
- One song in five has one leader throughout, 44 % have two, and 3 % more than four.
- Who leads has 42 % of the power while leading (median), so turning them off is no small change, and mostly one that leaves enough of the song to start from it.

So the slider can follow, with a short fade at each change.

**Where the fade should lie** was measured when it was built, on the 2 387 changes of the lead in 664 songs. A player is taken as playing in a beat if they are within 12 dB of their own usual level while they lead:

| | two beats before | one beat before | at the change | one beat after |
|---|---|---|---|---|
| Whoever comes plays in | 46 % | 63 % | 95 % | 94 % |
| Their level, beside their usual one (median) | −19 dB | −7 dB | 0 dB | 0 dB |
| Whoever goes plays in | 52 % | 48 % | 44 % | 41 % |
| Their level, beside their usual one (median) | −10 dB | −14 dB | −17 dB | −23 dB |

The change lies where the new one begins, often after a pick-up in the beat before. The old one stops earlier, or goes on softly behind the new one. A fade across the change would let the first notes of a solo through with *Take the solos*. So whoever comes counts as the leader from one beat before the change, and is faded over the beat before that. Whoever goes is faded back over the beat after it.

## 13.21 Spike: notes from a network, and the note under a chord

*Tried on 28 December 2026.* The notes that 441Hz finds in the parts are the weak place of the painted score and of the tune: they come from the strengths in a spectrum, so overtones pass for notes and quick notes run together. In 2026 two small and open networks that write notes were published, MuScriptor [112] and Dettato [111], and a plugin that runs either, NeuralNote [113].
Three questions were asked. Are their notes better than ours? Do better notes make better chords? And who can tell the note *under* a chord?

NeuralNote does not separate sound. It writes down the notes of a whole mix and says of each which instrument it takes it for. 441Hz has the parts already, so only the finding of notes is of use here. That is the first of Dettato's four networks, with 15.3 million numbers (61 MB, Apache 2.0).

### 13.21.1 The notes

**On real solos.** 21 jazz solos that have been written down note by note [109], read from the separated part of the soloist:

| | Ours | Dettato |
|---|---|---|
| Written notes that appear | 58 % | **91 %** |
| Starts within 50 ms (F, both misses and inventions counted) | 51 % | **82 %** |

It is better in every one of the 21. **On BabySlakh** [89], songs played by a computer from known notes, the time with the right note (F):

| Part | Ours | Dettato |
|---|---|---|
| All of the rest | 51 % | **78 %** |
| Piano | 54 % | **71 %** |
| Acoustic guitar | 50 % | **76 %** |
| Violins | 29 % | **67 %** |
| Woodwinds | 55 % | **70 %** |
| Electric guitar | 46 % | 45 % |
| Voice (a choir) | 44 % | 49 % |
| Bass | 81 % | 70 %, and 84 % with only the lowest note that is sure |

The rule for the bass was chosen on these same songs; real singers were tried afterwards ([below](#13214-a-smaller-network-and-real-records)). Dettato's second network, which corrects the first, added nothing. On the card a part is read at 65 times real time with 5.3 GB of its memory; on the processor at 0.6 times, which is too slow to offer.

### 13.21.2 The chords from better notes

A chord is a set of notes, so whoever knows the notes should know the chord. They were put to the test on the 93 songs of [13.11](#1311-spike-more-kinds-of-chords), with weights fitted to other songs than the one judged. The plain chord is right:

| | Pop and rock | Jazz |
|---|---|---|
| Our notes alone | 65.6 % | 42.8 % |
| Dettato's notes alone | 77 % | 56 % |
| BTC | 83.5 % | 56.8 % |
| BTC and our notes | +0.3 | +2.3 |
| BTC and Dettato's notes | +1.5 | +4.3 |
| **Tsumugi and BTC** | **86.7 %** | **66.2 %** |
| Tsumugi, BTC and our notes | −0.1 | −0.3 |
| Tsumugi, BTC and Dettato's notes | −0.1 ± 0.4 | +0.4 ± 0.2 |

Better notes make much better chords when they are all there is, and still help the smaller network. To the two together they add nothing worth the trouble. The reason shows where the two are wrong. In jazz the notes there fit the chord that was read in 53 % of the beats and the published one in 27 %. So the players seem to play something else there than what is written: they leave out
the root, put other chords in place, and pass through notes. No list of notes, however good, tells how somebody would name that. A small network over the beats of the song did worse still, by 0.7 to 1.7 points: 93 songs are too few to teach one.

### 13.21.3 The note under a chord

In the published chords the lowest note is not the root for 12.8 % of the time in pop and 2.3 % in jazz. Tsumugi gives it, and 441Hz threw it away.

| In pop, told by | Share of the time | Right |
|---|---|---|
| Dettato, from the separated bass | 2.7 % | 70 % |
| Tsumugi, one note for each chord, its third or fifth | 4.1 % | 84 % |
| Both, where they agree | 2.7 % | 94 % |
| **Tsumugi, a path along each chord, sevenths too** | **6.2 %** | **79 %** |

The last one leaves the lowest note right for the most time, 87.8 % against 83.6 % when it is always taken for the root. In jazz none of them is of use, because a walking bass touches all the notes of a chord. **Verdict**: built with the last, which needs nothing but Tsumugi ([how](../how-it-works/chords.md#the-note-under-the-chord)).

### 13.21.4 A smaller network, and real records

**Harmonica** [114] was published in September 2026 for exactly this case: the notes of one instrument that has been separated, several at a time if it plays chords. Its trick is that each layer looks, for every pitch, also at the places of its overtones and of the notes it may be an overtone of. So it does with few numbers: 0.68 million in the *medium* size, a twentieth of Dettato, which on a phone's processor
reads 7 times faster than the music. In its authors' own tests, on recordings like those it learnt from, it finds piano, guitar, strings and winds better than a network hundreds of times larger.

The authors have not published its trained numbers. Somebody else has trained it again after the paper, and comes within one to three points of it [115]. Those numbers have no licence so far. And neither version learnt from singing.

**On 100 real pop songs.** RWC Popular [116] comes with the notes of every instrument. The songs were separated as any other, and all three readers read the parts. How many written notes appear, and how many starts are right within 50 ms (F):

| Part | Ours | Harmonica *medium* | Dettato |
|---|---|---|---|
| All of the rest | 38 % · 18 % | 63 % · 44 % | **79 % · 56 %** |
| Voice | 72 % · 37 % | 54 % · 40 % | **75 % · 57 %** |
| Bass | 77 % · 47 % | 83 % · 79 % | 83 % · 79 % |
| Piano | 57 % · 42 % | 80 % · 77 % | **83 % · 83 %** |
| Electric guitar | 36 % · 12 % | 55 % · 38 % | **63 % · 44 %** |
| Acoustic guitar | 35 % · 13 % | 69 % · 39 % | 69 % · 43 % |

For its size Harmonica is remarkable, and one thread of a processor reads 10 times faster than the music with it. But in songs it finds fewer of a singer's notes than our own way does, and its largest version changes little. On the recordings of single singers in vocadito [117] the starts are right in 61 % for Harmonica, 67 % for Dettato and 37 % for ours; two people who wrote the same notes down agree on 72 %.

Dettato needs three rules. A voice sings one note at a time, so of notes that sound together only the surest stays. It hears some basses an octave too high; our own reader knows the octave, and asked for every 10 seconds it repairs that: the starts in the bass rise from 73 to 78 %, measured on the 66 songs that had no part in making the rule. And it hears notes in the faint remains of other instruments, where a part is silent. In the voice 31 of 100 notes lay more than 40 dB below the song's loud moments, and none of them was right, so what is there is not even listened to.

It also needs the record in tune. All it learnt from was at A = 440 Hz. Seven of the jazz solos, raised by 30 cents, lose 13 points of their starts, and raised by 42 cents 31 points. Brought back to 440 Hz first, they lose nothing. Of the user's 181 songs, 74 are more than 10 cents off.

**Verdict**: Dettato, for the painted score, the tune of instruments ([below](#13215-the-tune-from-the-notes)) and the band wheel ([M56](../gui-plan/m56.md), whose step 1 this was). Question and answer would gain nothing, as it only compares how loud the parts are.

### 13.21.5 The tune from the notes

*Tried on 29 December 2026.* The tune is one note at a time, that of whoever leads. Our own line is found in the strengths of a part's spectrum, as the path that is strong and does not leap ([how](../how-it-works/inside-one-song.md#the-tune)). Can a tune be taken from Dettato's list of notes instead, and by which rule?

**A singer: no.** On RWC's 100 songs the pitch of the voice was measured by its makers, and 26 540 beats are sung:

| Within a semitone of the voice | By beats | By moments of 10 ms |
|---|---|---|
| **Our line** | **87.2 %** | **86.3 %** |
| Dettato's notes, one at a time | 79.0 % | 73.1 % |

Dettato is worse in 90 songs and better in 9. A voice slides, and a note cannot. But Dettato knows better *when* a note starts: 75 % of the moves of its line are written starts, against 41 % of ours, which also follows vibrato and slides.

**An instrument: yes, if one takes the highest note.** A piano or a guitar plays several notes at a time, and the tune is mostly on top. Our line follows the strongest, often an inner voice or the bass. So at each moment take the highest note of Dettato's that sounds; across a gap of up to 0.05 s stay on the note before, instead of falling to a lower one that is still held; and give a beat the note that it is on the longest. Against the highest of the written notes, in 147 parts of RWC, that is right within a semitone in 56 % of the beats, where our line is in 22 %. For the piano it is 72 % against 16. By chance, eight beats off, the two would get 25 % and 11 %.

The gap matters. Without it the line falls to a lower note 27 times a minute, with it 12 times, and in the written notes it does so 16 times.

**In solos of wind instruments**, which play one note at a time, there is less to gain. In 20 jazz solos it is right in 83.1 % of the beats, against 80.6 % (+2.5 ± 1.8). By moments, in the 21 solos above, the gain is larger, as a beat is often longer than a note: 86 % of the time against 77, and 90 % of the starts right against 78.

**Who leads** is found from how loud, how high and how often each one plays. Fitted anew with the finer lines, each record left out in turn, it is right in 89.5 % of the beats of the 67 marked records, against 92.0 % today.

**Verdict**: the singer keeps our line, an instrument that leads gets the top line of its notes, and who leads is found as before ([M56](../gui-plan/m56.md), step 4). *Tune pitch*, in the statistics, stays with our line: the other would move it by 2.2 semitones on average, and not every song has it.

### 13.21.6 The band wheel from the notes

*Tried on 29 December 2026.* The rings of the band wheel are lit where a part grows louder, which strings, soft woodwinds and pads hardly do when they start a note ([13.18.1](#13181-when-a-part-starts-its-notes)). Dettato gives the starts themselves. So let a place be 1 if one of its notes starts there and 0 if none does; the average bar is then the share of the bars with a note at that place. Against the written notes and bars of RWC, by the correlation *r* of the 48 places of the average bar:

| Part | Songs | From the rises | From the notes |
|---|---|---|---|
| Voice | 100 | 0.65 | **0.82** |
| Bass | 90 | 0.84 | **0.93** |
| Piano | 60 | 0.85 | **0.93** |
| Electric guitar | 49 | 0.65 | **0.84** |
| Acoustic guitar | 24 | 0.77 | **0.86** |
| Synthesiser | 9 | 0.70 | 0.71 |
| Violins, saxophone, trumpet, woodwinds | 1 each | −0.44, 0.74, 0.48, 0.28 | 0.83, 0.94, 0.60, 0.74 |
| All 339 parts | | 0.74 | **0.87** |
| *Violins of BabySlakh* | 9 | −0.20 | **0.58** |
| *Woodwinds of BabySlakh* | 4 | −0.28 | 0.29 |

So this answers what 13.18.1 left open: a real singer is read with 0.65 from the rises, better than BabySlakh's choir, and with 0.82 from the notes.

**The clocks must agree.** The written notes of RWC lie up to 70 ms beside the record, differently in each song. So each song gets one shift, the best one for all its parts and for both ways of reading together. (13.18.1 gave each part its own, which is kinder: read from the rises, the basses of BabySlakh have 0.93 in that way and 0.69 with one shift a song.) Then Dettato's notes start 15 ms before the rise of the same note, for whatever is struck, plucked, bowed or blown, but not for a singer. The program moves them by as much, for its beats are set by the rises of the drums.

**Nothing is gained by asking for more.** With how sure the network is as the strength, or how hard the sound rises at the note, or the mean of both ways of reading, *r* stays between 0.86 and 0.87. A note divided between the two places nearest to it does no better either.

**Percussion stays with the rises.** It has little pitch, and in half of the songs that have it the network hears next to nothing.

**Verdict**: built ([M56](../gui-plan/m56.md), step 5).

## 13.22 Spike: walks one can shape

*Tried on 29 December 2026.* A [walk that mixes parts](../how-it-works/mixed-walks.md) chooses well what sounds together, but nothing in it leads anywhere: it is as loud at the end as at the beginning, nobody rests, and nothing comes back. Two questions were asked. Can one tell such a walk what should happen, and when? And as this takes knowledge that not everybody has, can the walk learn it from a song?

*Measured on* walks of the patchwork from the 181 songs separated so far, and from 277 once more had been added. The scripts and all numbers are in `~/441hz-sounds/walk-cuts`. The *agreement* of two passages is that of their [chords](../how-it-works/mixed-walks.md#the-chords): 1 is best, and 0.6 is already good.

### 13.22.1 Held notes that are not cut

A piece can start in the middle of a note, and its beginning is then missing. With the notes that Dettato heard (13.21) this can be counted. A cut lies *inside held notes* if at least half of the notes that sound there began more than 0.1 s before it and go on for more than 0.1 s after it.

| Pieces that start inside held notes | Now | By chance | With the cost below |
|---|---|---|---|
| Bass | 25 % | 15 % | **5 %** |
| Harmony | 38 % | 33 % | **9 %** |
| Tune | 10 % | 27 % | **3 %** |

The bass and the harmony are cut more often than by chance. The tune is not, because the walk already looks for a quiet place in it.

Let $`h_i`$ be the share of the notes sounding at beat $`i`$ that a cut there would break in this way, and $`\bar h`$ its mean over the song. A piece from beat $`s`$ to beat $`e`$ then costs

```math
c = 0.1\,\bigl[(h_s - \bar h) + (h_e - \bar h)\bigr],
```

in units of the agreement.

- **It costs nothing else.** The chords and the notes agree as well as before, as many songs are heard, and their notes are as long as before.
- **The mean matters.** Without $`\bar h`$ the walks flee to music with short notes: a typical bass note goes from 0.37 to 0.28 s.
- **The sound confirms it for the bass and the harmony.** Pieces that begin with hardly anything new in the spectrum, as a note that was sounding already does, fall from 56 to 47 % and from 60 to 49 %. For the tune there is no gain (48 and 54 %, give or take 3).
- **It cannot replace the quiet places of the tune.** Without them the chords would agree by 0.07 more, but 60 % of the pieces would start inside a phrase, instead of 26 %.

In a handover the harmony enters inside held notes in 27 % of the cases, the bass in 11 and the voice in 4. No remedy was tried there.

### 13.22.2 Wishes at chosen moments

A wish is one more term in what a piece is chosen by. Three were tried, for a piece of $`n`$ beats from beat $`s`$:

```math
w_{\text{key}} = 0.4\, k_s, \qquad
w_{\text{tempo}} = -0.4\, \frac{\lvert \log_2 (b_s / b) \rvert}{\log_2 1.12}, \qquad
w_{\text{busy}} = -0.3\, \lvert q_s - q \rvert .
```

- $`k_s`$ is how much of the piece's chords belongs to the key asked for: its six common triads, which are C, F, G, Dm, Em and Am for C major or A minor.
- $`b_s`$ is the length of its beats and $`b`$ the one asked for. A beat 12 % longer or shorter costs 0.4.
- $`q_s`$ is how many notes a beat it has, as a rank among all places where that part plays (0 is the calmest, 1 the busiest), and $`q`$ the rank asked for.

The key and the tempo are asked of the harmony alone, as the other lanes follow it. Walks of 240 beats, some two minutes, from 56 starts:

| Asked for | Got | Without asking |
|---|---|---|
| The home key in the first half | 89 % of the chords inside it | 46 % |
| then a key a fifth up | 88 % | 36 % |
| or a key a tone up | 80 % | 32 % |
| A tempo that rises by 20 % | +11 % half way, +19 % at the end | +6 %, +6 % |
| Busy 0.2, then 0.8 | 0.27, then 0.64 | 0.43, then 0.41 |
| All three at once | 85 and 84 %; +18 %; 0.28 and 0.60 | |

- **The lanes agree no worse, and better with a key**: the bass 0.71 instead of 0.64, the tune 0.61 instead of 0.54.
- **A key is not kept by staying on one chord.** Pieces on a single chord go from 1 to 7 %, and the chord changes 2.1 times in 16 beats instead of 2.5.
- **The strength sets how much one gets.** For the bass, asked for the calm rank 0.15, a weight of 0.1 brings it from 0.36 to 0.29, and one of 0.4 to 0.19.

**Written chords** are harder. One chord a bar for four bars, moved by up to 2 semitones, this is how many of 167 songs have a harmony that agrees by 0.6 or more (the median of the twelve keys; with its own chords a song reaches 0.85):

| Chords, in C | Songs |
|---|---|
| Dm G C C | 40 |
| C F C G | 38 |
| C Am F G | 12 |
| C G Am F | 9 |
| Cm Fm Cm G | 7 |
| Cm B♭ A♭ G | 2 |
| four at random | 2 |

**Rounds** that are there already are easier: in 93 of the 167 songs the harmony somewhere plays the chords of four bars twice running, and in 69 those of eight bars. **A steady tempo** can be kept, with 12 % of stretch, by 11 songs at 80 beats a minute, 43 at 100, 113 at 120, 98 at 140 and 48 at 160.

### 13.22.3 An instrument asked for

What instruments a library has is known, so a walk could be asked for one at a given moment. The best piece for it, at random moments of finished walks of the 181 songs:

| | Songs that have it | As the harmony: best agreement | As the tune, where it leads its song |
|---|---|---|---|
| Electric guitar | 58 | 0.80 | 0.53 |
| Acoustic guitar | 29 | 0.80 | 0.44 |
| Piano | 43 | 0.79 | 0.42 |
| Synthesiser | 28 | 0.78 | 0.54 |
| Violins | 27 | 0.75 | 0.43 |
| Saxophone | 23 | 0.62 | 0.44 |
| Woodwinds | 17 | 0.63 | 0.43 |
| Trumpet | 5 | 0.46 | 0.33 |
| *Voice* | 120 | | 0.77 |

There is nearly always one: at more than nine moments of ten for all of these. As the harmony it fits. As the tune it often does not, because a solo is made for the chords of its own song. It helps a little if the harmony before it is chosen with the solo in mind, among 40 pieces: the woodwinds go from 0.33 to 0.41 and the electric guitar from 0.41 to 0.47.

**A solo can bring the harmony of its own song along.** The harmony's piece is then one in which the instrument leads its song, and the lane of the tune rests, because the solo is in that piece already. It was tried in the planner of [M57](../gui-plan/m57.md), with a solo of 30 s after a minute, from 23 starts. The harmony of another song was chosen with the solo in mind, among 40 pieces:

| | Agreement of the solo with another song's harmony | The harmony goes on from what was before: another song's | its own | Songs to choose from, for its own |
|---|---|---|---|---|
| Electric guitar | 0.56 | 0.80 | 0.74 | 29 |
| Synthesiser | 0.59 | 0.82 | 0.77 | 21 |
| Piano | 0.46 | 0.80 | 0.64 | 15 |
| Saxophone | 0.37 | 0.81 | 0.51 | 10 |
| Woodwinds | 0.48 | 0.79 | 0.57 | 9 |
| Violins | 0.48 | 0.83 | 0.60 | 8 |
| Acoustic guitar | 0.37 | 0.81 | 0.55 | 6 |
| Trumpet | 0.35 | 0.78 | 0.43 | 2 |
| Organ | 0.26 | 0.84 | 0.50 | 1 |

So one trades a solo beside its chords for a rougher change to it and from it. The bass also agrees a little less with such a harmony, by 0.54 to 0.78 instead of 0.66 to 0.74. For the guitar and the synthesiser there is hardly anything to lose. Which is better is a matter of taste, so it became an option of the mark. Where no song can do it, the instrument plays over another song's harmony, and the walk says so.

### 13.22.4 Sections that come back

A song's chorus comes back, seldom note for note. For a walk the user proposed the same: when section A returns, take the pieces that come nearest to those of its first time. How near two pieces are is told by their notes. With $`X`$ and $`Y`$ the pitch classes that sound in the two, one set for each quarter of a beat, it is the share that they have in common, the coefficient of Dice [119]:

```math
\ell = \frac{2\,\lvert X \cap Y \rvert}{\lvert X \rvert + \lvert Y \rvert}.
```

A return was chosen by $`a + 0.5\,\ell - 0.125\,u`$, where $`a`$ is the agreement with the chords of the first time and $`u`$ how unlike the two sound (0.5 is two passages at random). Medians of 200 pieces of four bars:

| | Notes alike, $`\ell`$: its own songs allowed | other songs only | as chosen now | Chords agree: own | other |
|---|---|---|---|---|---|
| Bass | **0.72** | 0.44 | 0.25 | 0.66 | 0.56 |
| Harmony | **0.75** | 0.60 | 0.52 | 0.65 | 0.57 |
| Tune | **0.46** | 0.26 | 0.06 | 0.65 | 0.55 |

So the songs that played A hold real variations of it, and other songs hold relatives. Where nothing is near enough (0.35 for the bass, 0.45 for the harmony, 0.3 for the tune) the first time is played again as it was. What returns is compared with the first time and not with the last, or it would drift away.

**Heard.** From two starts, four walks each: as now, and three with an introduction and *A B A B C B*, whose returns were exact, variations or relatives. The three hold together more like a song than the first. Between them there is hardly any difference. And A, B and C were too much alike.

### 13.22.5 What made them all alike

A section and the next one, in songs and in these walks:

| | Songs: a section and the next | a section and its own return | Walks of 13.22.4: A and B | Walks of 13.22.6 |
|---|---|---|---|---|
| Difference in loudness | 3.2 dB | 1.7 dB | **0.45 dB** | 3.1 dB |
| A lane comes or goes | 46 % | 17 % | **0 %** | 46 % |
| Chords that both have | 46 % | 71 % | 39 % | 44 % |
| The tune higher or lower by | 3.5 semitones | 2.1 | 4.5 | 3.8 |

The chords and the tunes of A and B differed as much as in songs. What was missing is the *arrangement*: that the band gets louder, and that somebody falls silent or joins in.

### 13.22.6 A walk that goes as a song goes

Musical mosaicing (Zils and Pachet 2001 [120]) rebuilds a target sound from pieces of others. The same can be done with the parts: take a song as the *model*, and let other songs play what it does. The walk has the beats and the sections of the model. In pieces of four bars, each lane plays as loudly as the model's part does there and rests where that rests. What it plays is chosen by the chords of the model at that place, by its notes ($`0.25\,\ell`$) and, for the drums, by its groove. When a section returns, so does what was heard, as in 13.22.4. The model itself is not heard.

- **Of 259 songs, 105 can be followed well**: the harmony agrees with the model's by 0.6 or more, and in 44 by 0.7. The medians are 0.53 for the bass, 0.57 for the harmony and 0.45 for the tune.
- **It depends on the chords.** *Back to Black* reaches 0.85. *Creep*, with rarer chords, a major one that turns minor among them, reaches 0.45. So a list of songs should say how well each can be followed.
- **The contrast is there** (the last column above). The loud and soft sections follow the model's because the levels are copied.
- **It is quick**: 0.3 to 2 s for a walk of nearly three minutes.
- **Keeping a lane of the model**: with its own harmony, the bass of *Back to Black* agrees by 0.86 instead of 0.77 and the tune by 0.64 instead of 0.57. In *Creep* it makes no difference. This was not listened to.
- **Heard**: two walks, like *Number 1* and like *Moon*. They sound good.

### 13.22.7 The same section, by letter or by role

Should a piece for the model's section B come from a section B of its own song? This was the user's idea. A letter only says which sections of *one* song are alike, so B is a chorus here and a bridge there. What can be compared between songs is the *role* of a section. Four numbers $`r_j`$ describe it: how much louder, busier and higher in its tune it is than its song as a whole, and how much of the song its returns fill. Each is divided by its typical size (2.1 dB, 0.47 notes a beat, 1.2 semitones, 0.26 of the song). A piece from a section with the role $`r'`$ then costs

```math
c = \frac{0.1}{4} \sum_{j=1}^{4} \lvert r_j - r'_j \rvert .
```

The letter tells little of the role: 10 % of the variance of the loudness, 6 of how busy, 3 of how high, 15 of how often it returns. In 56 walks like a song, the correlation between the role of the model's section and that of the sections that the pieces come from:

| | Loudness | Busy | Height | Returns | Chords agree: bass, harmony, tune |
|---|---|---|---|---|---|
| As above | 0.02 | 0.03 | 0.05 | 0.03 | 0.52, 0.56, 0.47 |
| By letter, 0.1 | 0.10 | 0.10 | 0.04 | 0.08 | 0.51, 0.55, 0.46 |
| **By role, 0.1** | **0.37** | **0.39** | **0.27** | **0.34** | 0.51, 0.55, 0.46 |
| By role, 0.15 | 0.47 | 0.49 | 0.38 | 0.45 | 0.50, 0.54, 0.45 |

So the idea holds by role. A loud section is then played by music that was meant to be loud, and not only turned up. Within one song the letter is right by itself: of the variations of 13.22.4 that come from the same song, 81 % come from the same section of it, without being asked to.

### 13.22.8 What the library knows about chords

In the 277 songs, with every song moved to C major or A minor, and leaving out the artist who is being looked at:

| After | comes most often |
|---|---|
| F | C 33 %, G 24 %, Am 8 %, Em 7 % |
| G | C 37 %, F 18 %, Am 12 %, Dm 11 % |
| Am | Dm 25 %, F 17 %, G 17 %, C 12 % |
| Dm | G 29 %, Am 16 %, C 15 %, F 11 % |
| Em | Am 29 %, F 17 %, Dm 16 %, C 8 % |

That F leads home to C nearly as readily as G does is known of rock: in 100 classic songs, more of the ways to C come from F than from any other chord (de Clercq and Temperley 2011 [118]).

- **The walks need no help with this.** At their joins a change of chord is as usual as it is within songs, and rare ones (fewer than 1 in 50) are 7 % in both.
- **It is of use to whoever writes chords**: what usually follows, and which rounds there are. In 113 songs 120 different rounds of four bars are played twice running. The most common are C C G G (10 songs), C C F F and Dm Am Dm Am (6 each).
- **One chord back is enough.** Knowing the last two chords predicts no better, with this number of songs.

### 13.22.9 More songs, and endings

**More songs help.** With 90, 181 and 277 songs to choose from, the bass agrees by 0.60, 0.63 and 0.66 and the tune by 0.51, 0.53 and 0.56. The more is asked for, the more it matters: at a steady 85 beats a minute the tune goes from 0.24 to 0.36 and 0.51.

**Songs end slowly.** In 239 songs, the time from the usual loudness to 30 dB below it is 5.8 s in the median song, and 10 s or more in a quarter of them. A walk with a set length fades over its last two bars, some 4 s.

**Verdict**: built as [M57](../gui-plan/m57.md): marks for wishes at chosen moments, sections that come back, a walk like a song, and what the library knows as advice.

## 13.23 Spike: more lanes, and pieces as long as they fit

*Tried on 1 January 2027.* A [walk that mixes parts](../how-it-works/mixed-walks.md) has four lanes, and their pieces all have the same length. Both are limits that music does not have. A band can have two singers and three horns, and a phrase lasts as long as it lasts. So two questions were asked. Can each piece be as long as it fits? And can a walk have more lanes, for an instrument on its own, a second singer, or two winds that play together?

*Measured on* the 355 songs separated so far, 334 of which can play in such walks. The scripts and all numbers are in `~/441hz-sounds/walk-cuts/lengths`, and those on voices in `~/441hz-sounds/voices`. The *agreement* of two passages is that of their [chords](../how-it-works/mixed-walks.md#the-chords): 1 is best, and 0.6 is already good.

### 13.23.1 As long as they fit

A piece from another song agrees with what sounds for a while, and then its chords go elsewhere. So short pieces agree better than long ones. Under the harmony of 42 walks of a minute and a half, the best piece of each length was sought at every bar:

| Beats | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|
| Bass | 0.86 | 0.82 | 0.77 | 0.71 | 0.65 | 0.59 | 0.55 | 0.53 |
| Tune | 0.85 | 0.79 | 0.69 | 0.62 | 0.55 | 0.51 | 0.47 | 0.44 |

If each piece simply took the length at which it agrees best, nearly all would last one bar, and the walk would be a collage. **A change has to have a price.** Let $`w`$ be the [worth](../how-it-works/mixed-walks.md#the-patchwork) of a piece (the agreement of its chords, plus what its notes add, less what stretching, other keys, and cuts inside phrases and held notes cost), and $`n`$ its length in beats. Of all ways to cut the walk into pieces, the best has the greatest

```math
\sum_i \left( n_i\, w_i - C \right),
```

where $`C`$ is the price of one change, in beats of full worth. Two ways to get there were tried:

- **Step by step**: at each change, take the piece with the greatest $`w - C/n`$. The price is spread over the beats of the piece, so that a long one pays less for each.
- **The best cutting**: if $`V_t`$ is the most that can be had from beat $`t`$ to the end of what is planned, and $`w_{t,n}`$ the worth of the best piece of $`n`$ beats there, then

  ```math
  V_t = \max_n \left( n\, w_{t,n} - C + V_{t+n} \right).
  ```

  Worked out from the end to the beginning, this finds the best of all cuttings (Jackson et al. 2005 [121]). A short piece is then taken where it leads to a good long one.

| Pieces of some 16 beats | Bass: agreement | worth | Tune: agreement | worth |
|---|---|---|---|---|
| All of 16 beats, as now | 0.710 | 0.744 | 0.615 | 0.561 |
| Different lengths, drawn at random | 0.683 | 0.727 | 0.581 | 0.524 |
| As they fit, step by step ($`C = 3`$) | 0.739 | 0.800 | 0.644 | 0.616 |
| As they fit, the best cutting ($`C = 4`$) | **0.779** | **0.846** | **0.685** | **0.668** |

- **Fitting helps, variety alone does not.** With the same mixture of lengths in random places the walks agree less than with equal pieces. The best cutting agrees better than equal pieces in 38 of the 42 walks for the bass, and in 35 for the tune.
- **Looking ahead is worth more than half of it**: 0.07 in all, of which 0.03 step by step.
- **The tune finds phrases by itself.** It takes 8, 16, 24 and 32 beats in 26, 28, 11 and 12 % of its pieces, and 12 and 20 beats in 12 and 6 %. Nobody told it that phrases last two, four or eight bars. Its cuts fall in quieter places too.
- **The price sets the average.** If the worth falls by $`b`$ with every beat, $`w = a - b\,n`$, then $`w - C/n`$ is greatest at $`n = \sqrt{C/b}`$. The walks follow this rule: their mean length is $`8\sqrt C`$ beats within 12 % for $`C`$ from 1 to 6. So a walk can be given a mean length, as it is today, and starts from $`C = (\bar n / 8)^2`$.

| $`C`$ | 0.5 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| Bass: mean length, in beats | 6.3 | 7.9 | 10.9 | 13.3 | 15.5 | 20.0 |
| Tune | 7.0 | 8.2 | 10.6 | 13.4 | 16.5 | 21.8 |

**Not tried**: the lengths of the harmony, which nobody in the walk precedes, and of the drums, which have no chords. They need a measure of their own, such as where a phrase or a section of their own song ends. Nor was it tried with the options that make walks varied, which here were off. (Both were tried since, while it was built: see steps 1 and 2 of [M58](../gui-plan/m58.md#steps).)

### 13.23.2 What looking ahead costs

To cut the next 32 beats well, pieces of eight lengths have to be judged at eight places for each lane. One such judgement takes some 20 ms, and a whole walk of a minute 0.8 s today. So not all can be judged in full.

Most of the worth is known much faster. The chords of every beat are compared once with those that are to sound at each of the next 32, and added up along the piece. This gives the agreement of all places, at all lengths and in five keys, in one pass. If only the best 1000 places by this estimate are then judged in full, the piece is the same one in 88 to 98 % of the cases, and otherwise loses 0.005 of worth or less. With the best 300 it is the same in 45 to 91 %.

### 13.23.3 How many play at once

Counting voice, drums, bass and every instrument that a song has, the number that sounds in a beat is:

| At once | 1 | 2 | 3 | 4 | 5 | 6 or more |
|---|---|---|---|---|---|---|
| Share of the beats | 8 % | 17 % | 24 % | 29 % | 15 % | 5 % |

So real songs have room for one or two more than the four lanes, and seldom for more. And the voice rests in 31 % of the beats of the songs that are sung, which is room for somebody to answer.

The library has enough to choose from. Songs with four bars in which these play nearly all the time, and how loud they usually are beside their whole song:

| | Songs | Level | | Songs | Level |
|---|---|---|---|---|---|
| Voice | 280 | −6 dB | Low brass | 31 | −13 dB |
| Electric guitar | 141 | −10 | Woodwinds | 31 | −13 |
| Piano | 123 | −12 | Plucked strings | 29 | −11 |
| Synthesiser | 61 | −10 | Organ | 24 | −14 |
| Acoustic guitar | 56 | −12 | Cellos | 18 | −18 |
| Violins | 36 | −13 | Trumpet | 8 | −13 |
| Saxophone | 35 | −8 | Percussion | 34 | −14 |

### 13.23.4 An instrument on its own

A fifth lane was laid on the harmony of real walks, with one instrument at a time. Its best piece agrees by:

| Beats | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| Piano, electric guitar, acoustic guitar | 0.86 | 0.81 | 0.66 | 0.49 |
| Synthesiser | 0.85 | 0.76 | 0.61 | 0.44 |
| Violins | 0.85 | 0.75 | 0.55 | 0.39 |
| Organ | 0.83 | 0.68 | 0.50 | 0.37 |
| Woodwinds | 0.84 | 0.70 | 0.50 | 0.37 |
| Saxophone | 0.82 | 0.65 | 0.47 | 0.34 |
| Trumpet | 0.75 | 0.57 | 0.37 | 0.25 |

**The rarer an instrument, the shorter its pieces have to be.** A guitar fits as well as the bass does. A trumpet, with eight songs to choose from, fits for a bar or two. So lanes for single instruments need the lengths of 13.23.1, and those come first.

### 13.23.5 Two that hear each other

Two tunes at once are a duet or a quarrel. The [notes' fit](../how-it-works/mixed-walks.md#the-notes) tells them apart: it is above 0 where two parts play notes that go together, and below where they clash. A second piece was laid beside a first one, in pieces of 8 beats. Either it was chosen only by the harmony, or it heard the notes of the first as well:

| | Agreement with the harmony | Notes' fit | Clashes |
|---|---|---|---|
| Two voices, the second does not hear the first | 0.76 | 0.17 | 27 % |
| Two voices, it does | 0.75 | 0.48 | **6 %** |
| Two winds, the second does not hear the first | 0.69 | 0.29 | 12 % |
| Two winds, it does | 0.67 | 0.53 | **3 %** |

- **Hearing each other costs next to nothing**, and takes away three clashes in four.
- **A wind section has to be put together.** Trumpet and saxophone play at once in two songs of the library, John Coltrane's *Countdown* and Miles Davis's *Helen Butte*. But those put together from different songs fit as well as real ones:

  | Real pairs in one song | Notes' fit | Clashes |
  |---|---|---|
  | Trumpet and saxophone | 0.72 | 2 % |
  | Trumpet and woodwinds | 0.60 | 5 % |
  | Saxophone and woodwinds | 0.48 | 8 % |
  | Low brass and woodwinds | 0.29 | 10 % |
  | Trumpet and low brass | 0.20 | 29 % |

- **Playing together in time takes the starts of the notes.** A section plays the same rhythm. Preferring pieces that sound in the same quarters of a beat changed hardly anything: they do so 88 % of the time, against 85 % without. Winds sound most of the time where they play at all, so this does not tell one rhythm from another. The starts of the notes do, as [step 5 of M58](../gui-plan/m58.md#steps) has found since: with them, winds of different songs play nearly as much together as real ones.

### 13.23.6 Lead and backing voices

Mega 53, the network that separates the instruments (13.13), also gives a *lead* and a *backing* voice, which the program does not use so far. They take no more time: a piece of 20 s takes 0.33 to 0.36 s with three outputs or with five.

**With a known answer.** To eight singers of MUSDB18 (Rafii et al. 2017 [87]) two voices were added: the same voice a major third higher and a fourth lower, 6 dB softer, a little late, and to the sides. The numbers are the SI-SDR, which says how far what is wrong lies below what is right (Le Roux et al. 2019 [122]). They are medians in dB, and more is better.

| | The network's own output | The whole voice as it is |
|---|---|---|
| The lead, while the others sing | 9.9 | 5.5 |
| The same, as the whole voice less the backing | 9.8 | 5.5 |
| The backing voices | 3.8 | −7.0 |
| The lead, while it sings alone | 6.9 | **13.2** |
| The same, as the whole voice less the backing | 7.0 | **13.2** |

- **They can be told apart.** The lead gains 4 dB, and the backing voices can be used, though they are less clean.
- **But splitting costs something where nobody else sings.** So the whole voice has to stay as it is, for all that uses it now.
- **The whole voice less the backing is as good as the lead's own output**, and then the two add up to the voice exactly.

**In real songs** the network knows when there is a backing voice at all. It is 4 to 14 dB below the lead in songs of Queen, the Beatles and the Lemon Twigs, in *Rumor Has It* and in *Give Me the Night*. With a single singer it is mostly 66 to 79 dB below, which is silence.

- **Many songs have them.** (Since counted again over whole songs, see [step 3 of M58](../gui-plan/m58.md#steps).) In three pieces of 20 s from each of the 297 sung songs, backing voices come within 12 dB of the lead in more than a tenth of the singing in **128 songs**, and never in 136. Where they are, they sing in a third of it. Nine of 12 songs by Goldfrapp have them, 11 of 12 by the Lemon Twigs and 9 of 11 by Queen, but none of 13 by Simone Kermes.
- **They sing something else.** While both sing, the backing has another note than the lead for 65 to 97 % of the time in most songs (23 % in *Two of Us*). They sing alone for 13 % of the time.
- **Equal partners are not told apart.** In Pavarotti's duets from *The Pearl Fishers* and *La bohème*, both singers count as the lead.
- **Some leads are taken for backing voices.** In Massive Attack's *Karmacoma* and *Spying Glass* nearly all that is sung goes there.

**To be laid on another beat** they need a window, as the instruments do ([13.19.6](#13196-a-window-for-each-instrument)). It was chosen in the same way (2027-01-02), from 40 passages of 16 beats each. Likeness of the attacks and of the notes, medians:

| | 1 024 | 2 048 | 4 096 |
|---|---|---|---|
| The whole voice | 0.88 · 0.989 | **0.87 · 0.993** | 0.80 · 0.994 |
| The lead | 0.86 · 0.990 | **0.85 · 0.991** | 0.83 · 0.992 |
| The backing voices | 0.90 · 0.982 | **0.87 · 0.990** | 0.81 · 0.992 |

The backing voices are often several at a time, as a piano's notes are, but they keep their notes with the shorter window. So both get that of the whole voice.

**Verdict**: planned as [M58](../gui-plan/m58.md): lengths that fit first, then lanes one can add, among them lead and backing voices and sections of winds.

---

← [12. Songs as dynamical systems](dynamical-systems.md) · [Contents](index.md) · [14. Seeing a song: portraits and other pictures](portraits.md) →
