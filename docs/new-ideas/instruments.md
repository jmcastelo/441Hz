[New ideas](index.md) › 13. Instruments and voice

# 13. Instruments and voice

> **Status: idea** (2026-12-17; not spiked). The question, what the program already knows, the
> possible routes and a spike to decide between them.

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

## 13.5 Assessment

Naming the instruments of a full mix from the stored MFCCs is not realistic: the literature needed
trained networks for it, and the program has neither labels nor a network. **Voice / no voice** and
**solo / ensemble** may be within reach of the stored features with a few labels, at no cost; a
pretrained tagger through ONNX Runtime is the only light route to instrument names in mixes, and its
cost and reliability on this library are unknown. Worth the two-part spike before any plan.

---

← [12. Songs as dynamical systems](dynamical-systems.md) · [Contents](index.md) · [14. Seeing a song: portraits and other pictures](portraits.md) →
