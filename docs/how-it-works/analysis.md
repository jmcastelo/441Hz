[How it works](index.md) › Analysis: from audio to measures

# Analysis: from audio to measures

## Decoding

`audio.py`. Every file is decoded by ffmpeg to **mono, 22 050 Hz, 32-bit float** (first audio
stream only, so embedded cover art is ignored). Without ffmpeg, libsndfile is used and the signal
resampled by librosa. 22 050 Hz keeps everything up to 11 kHz, which holds the information about
pitch, harmony and timbre, at half the cost of CD rate.

## Frames

`features/extract.py`. The signal is analysed in overlapping windows with a short-time Fourier
transform (STFT, explained [below](#the-stft-mel-bands-and-the-cepstrum)): **2048 samples (93 ms)
per window, a new window every 512 samples (23 ms)**, so about 43 frames per second. From the
magnitude spectrum of each frame:

| Feature | Computation | Size |
|---|---|---|
| log-mel spectrum | power spectrum on **64 mel bands from 30 Hz to 11 kHz**, in dB relative to an absolute reference (not to each song's maximum, so levels compare across songs), floored at −100 dB | 64 |
| pitch energy | power per semitone from C1 to B7, in dB (see below) | 84 |
| notes | note estimates from C1 to B7 (see below) | 84 |
| chroma | the notes folded into one octave: per pitch class (C, C♯, … B), the strongest 1 | 12 |
| MFCC | 20 mel-frequency cepstral coefficients of the log-mel spectrum | 20 |
| RMS | root-mean-square amplitude | 1 |
| spectral centroid | the spectrum's centre of mass, in Hz | 1 |
| spectral flatness | geometric / arithmetic mean of the spectrum: near 1 for noise, near 0 for tones | 1 |
| onset strength | rise of energy across mel bands from one frame to the next (how much "starts" here) | 1 |

### The STFT, mel bands and the cepstrum

Three ideas behind the table above, in the order they are applied.

**STFT (short-time Fourier transform).** A Fourier transform says how much of each frequency a
signal contains, but over the whole signal, so a song would give one spectrum with no notion of
time. The STFT cuts the signal into short overlapping windows and transforms each one, giving a
spectrum per moment: a spectrogram. Here:
- each window is 2048 samples (93 ms), tapered to zero at both ends (a Hann window), because a
  sharp cut would add frequencies that are not in the sound;
- each spectrum has 1025 *bins* from 0 to 11 025 Hz, 10.8 Hz apart (22 050 Hz ÷ 2048), each with an
  amplitude (its magnitude; its square is the power) and a phase, which is not used;
- windows start every 512 samples (23 ms), so consecutive windows share 75 % of their samples.

The window length is a trade-off. A longer window separates close frequencies better but blurs
when things happen; a shorter one is sharp in time and coarse in frequency. 93 ms resolves drum
hits and note changes, and separates semitones from about 180 Hz (F3) up. That is why pitch, which
needs semitones in the bass, uses its own transform (below).

**Mel bands.** Hearing does not resolve pitch evenly in hertz. From 100 to 200 Hz is a whole
octave, while from 1 600 to 1 700 Hz is about a semitone. The *mel scale* follows hearing instead:
roughly even in hertz below 1 kHz and logarithmic (even in musical intervals) above it. The
spectrum is grouped into **64 bands evenly spaced on that scale**, from 30 Hz to 11 kHz:
- each band is a triangular filter that sums the power of the bins under it, overlapping its
  neighbours by half;
- the bands are narrow in the bass (a few bins each) and wide in the treble (hundreds of hertz);
- the 64 sums, in dB, are the *log-mel spectrum*.

It describes the spectrum's broad shape the way the ear groups it: how much energy is low, middle
or high, and where it peaks. It is not fine enough to tell notes apart in the treble, which is
not its job. The log-mel spectrum gives the *Spectral shape* measure, the onset strength, the
MFCCs, and the spectrograms in Timelines and the 3D surface.

**Cepstrum and MFCCs.** *Cepstrum* is an anagram of *spectrum*: the "spectrum of a spectrum". Read a
frame's 64 log-mel levels as a curve running from low to high frequency, and break that curve
into a sum of cosine waves of increasing ripple (a discrete cosine transform). The weight of each
wave is one *mel-frequency cepstral coefficient* (MFCC):
- **c0**: the curve's average height, i.e. the overall level (loudness);
- **c1**: one half-wave across the range, the tilt: more bass than treble or the reverse (dark or
  bright);
- **c2, c3, …**: bends and humps, finer as the number grows.

Keeping the first 20 keeps the smooth outline of the spectrum, its *envelope*: the resonances that
make a voice, a trumpet or a distorted guitar sound like themselves whatever note they play. The
fast ripples are dropped, and they are mostly the individual harmonics, i.e. the pitch. MFCCs
therefore describe **timbre** while largely ignoring the note. They are also compact (20 numbers
for 64 bands) and nearly uncorrelated with each other. The *Timbre* measure drops c0, so that
loudness is left to the *Loudness* measure.

**Pitch across octaves** (`features/pitch.py`). The STFT's bins are 10.8 Hz apart, wider than a
semitone below about 180 Hz (F3), so it cannot tell bass notes apart. Pitch is measured instead
with a **variable-Q transform**: bins spaced in semitones, 3 per semitone, from C1 (32.7 Hz) to B7
(3.95 kHz), tuned to the song (the recording's offset from A = 440 Hz, estimated from the
spectrum's peaks), with windows long enough to separate semitones in the bass yet shorter there
than a constant-Q transform's (about 1.6 s at C1), so the bass stays sharp in time.

- **Pitch energy**: the power of each semitone, in dB. It shows what sounds, overtones included: a
  single A2 also lights A3, E4, A4, C♯5…
- **Notes**: the notes that would explain what sounds.
  1. The harmonic part only: a harmonic–percussive separation (median filters along time keep
     sustained tones; along frequency they keep broadband hits), its mask computed per semitone, so
     drum hits do not become notes.
  2. The broadband background removed: each bin minus the mean of the 1½ octaves around it.
  3. A non-negative fit to 84 note templates, each a note with 12 overtones at 12·log₂h semitones
     above it, of amplitude 0.6^(h−1), for every frame at once (multiplicative updates, 60
     iterations), with a penalty on the total, relative to the frame's level, that prefers a few
     notes to many faint ones. On linear magnitudes: on a log scale the overtones flatten out and
     come back as extra notes an octave or a twelfth up.
  4. A median over 5 frames (0.1 s).
  
  The values are magnitudes above the background, so they follow loudness. On synthetic tones the
  fit finds a lone A2 as A2 (its octave gets about 1 % of its weight), and a chord E1, G♯3, B4 as
  those three notes.
- **Chroma** is the notes folded into one octave. Its bass is clean, and a note's overtones (its
  fifth and third) do not count as pitch classes. On 19 songs of known key, the Krumhansl–Kessler
  key profiles (as in state names) found 10 keys from it, against 8 from the STFT chroma used
  before (`chroma_stft`), and fitted the key more clearly in most songs.

The pitch analysis costs about 0.4 s per 4-minute song, more than the rest of the frame analysis.

## Segments

Frames are too short and too many to compare songs with, and their timing depends on tempo.
Frames are therefore grouped into **segments, one per beat**:

- the beats are tracked by librosa (`beat_track`) on the onset strength;
- beats shorter than **0.2 s** are merged with the next one (tempo doubling on fast songs);
- if fewer than 4 beats, or fewer than one beat every 3 s, are found (ambient music, speech, noise), the song is cut
  instead into **fixed 0.5 s segments**.

Beat segments make the analysis tempo-invariant: the same riff played faster gives the same
sequence of segments, only shorter. A 4-minute song at 120 beats per minute gives about 480
segments.

## Features

For each segment, each frame feature is **averaged** over the segment's frames. For the four
single-number features, the **standard deviation within the segment** is stored too, measured on
the same scale as the measure uses (dB for RMS, log₂ Hz for the centroid, log₁₀ for flatness).
It separates a held chord (steady) from an arpeggio or a drum fill (fluctuating) that average to
the same values.

**The percussive part** (`features/extract.py: percussive_groups`; feature version 5). The STFT
power is summed into a mel spectrogram of 192 bands (three per band of the log-mel) and split into a
harmonic and a percussive part by median filtering (Fitzgerald 2010, librosa's `hpss`; medians over
31 frames for the harmonic part, 17 bands for the percussive one). From the percussive part, folded
into the 64 bands: its **onset strength**, its **MFCC**, its **share** of the energy, and its
**loudness** (the loudness times the square root of the share, so it reads in the units of
loudness). Per beat, the **groove**: the percussive onset strength at the middle of each eighth of
the beat, over their mean (8 numbers, all 1 when the beat is even; a kick on the beat reads as a
peak at the first). Per frame (Meters, Timelines) it is read over the beat-long stretch from each
frame. Separating the full STFT took seven times as long (5 s a song) and agreed with this to
0.98 (groove), 0.97 (loudness), 0.93 (share), 0.98 (onsets) and 0.93 (timbre); this costs about as
much again as the rest of the analysis (0.7 s a song, against 0.8).

**Running the analysis** (`features/batch.py`). Songs are analysed in worker processes, one per
processor core but one, each using a single thread for its numerical libraries. librosa compiles
parts of its code with numba the first time they run and caches the result on disk; since several
processes writing that cache at once can corrupt it, songs are analysed one at a time until the
first one succeeds, and only then by all the workers. If that first process crashes, the cache is
taken to be corrupt: librosa's cached code is deleted and the song retried (three songs crashing
before any succeeds stop the run: the installation is then suspect). Later, a song that crashes
its worker breaks the pool: the songs that were in progress are rerun one at a time, the one that
crashes is recorded as failed ("the analysis process crashed on this file"), and a new pool goes
on with the rest. Files shorter than about 0.4 s fail with "audio too short". Every song's result
is recorded as soon as it arrives, so a cancelled run resumes where it stopped.

## Measures

`embedding/measures.py`. The stored features are turned into **measures**, the units a space is
built from:

| Measure | From | Transform | Size |
|---|---|---|---|
| Spectral shape | log-mel | each segment's mean level subtracted, so it describes the shape of the spectrum, not its loudness | 64 |
| Harmony (chroma) | chroma | — | 12 |
| Pitch (notes over octaves) | notes | each note's share of the segment's notes, square-rooted (so distances are Hellinger distances between note distributions, and a few strong notes do not swamp the rest); 0 without notes | 84 |
| Bass (pitch classes) | notes | the notes below C3 folded into one octave, as shares of all the segment's notes: which pitch classes the bass plays, and how much bass there is | 12 |
| Timbre (MFCC) | MFCC | first coefficient dropped (it is essentially loudness) | 19 |
| Loudness | RMS | 20 log₁₀(rms), in dB | 1 |
| Brightness | centroid | log₂(Hz): one unit per octave | 1 |
| Noisiness | flatness | log₁₀ | 1 |
| Rhythmic activity | onset strength | — | 1 |
| Loudness / Brightness / Noisiness / Rhythmic variation | within-segment standard deviations (section 4) | — | 1 each |
| Register | notes | the mean pitch of the notes (MIDI number, shown as a note name), each weighted by its magnitude, notes weaker than a tenth of the strongest left out | 1 |
| Pitch spread | notes | the standard deviation of the notes' pitch around the register, in semitones | 1 |
| Harmonic change | notes | how far the segment's Tonnetz (below) moved from the previous segment's (Euclidean distance); 0 at a song's start and next to a segment without notes; in *all*, sharing harmony's weight | 1 |
| Groove (rhythm in the beat) | groove (section 4) | — | 8 |
| Percussive timbre (MFCC) | percussive MFCC | first coefficient dropped | 12 |
| Percussive loudness | percussive RMS | 20 log₁₀, in dB | 1 |
| Percussive share | percussive share of the energy | — (0–1) | 1 |
| Percussive activity | percussive onset strength | — | 1 |

Spectral shape, harmony, pitch, bass, timbre, groove and percussive timbre are **vector
measures**; the fourteen others are **scalar measures**, which can also be used directly as display
axes. The five percussive measures share one weight (the *percussion* block), so in *all* the drums
count as much as the eight dynamics measures together, not three times as much; they make the
*percussion* space, and walks and the shadow also add them to any space's coordinates ([the shadow voice](shadow-voice.md), [walks](walks.md)). A segment "has notes" when
their total reaches 2 % of the song's 90th percentile; register and spread of a segment without
notes (a drum break, noise, silence) take the song's median, so they do not jump to some arbitrary
pitch.

**The Tonnetz** (`features/pitch.py: tonnetz`; Harte, Sandler & Gasser 2006). Each segment's notes
folded into one octave, as shares of its notes, are placed on three circles: of **fifths** (pitch
class *l* at angle 7π*l*/6: C, G, D… one step apart), **minor thirds** (3π*l*/2) and **major thirds**
(2π*l*/3, radius ½ as in librosa): six numbers, 0 without notes. A single pitch class lies on the
rims; a chord or a scale inside, towards what its notes share, so a song's mean position on the
circle of fifths orders songs by key (on 96 songs it lay one fifth, sometimes two, above the key
the chroma suggested: a scale's centre of mass lies between tonic and dominant).

It is **not a measure of the spaces**: it is a linear function of the pitch-class shares, so a
space with harmony holds it already (on 96 songs the harmony space's 16 components predicted each
of its six numbers with R² 0.92–0.94). But not in its first components (R² 0.19 at most from
PC1–3), so the circle of fifths is nowhere in the 3D view: the Tonnetz is offered as six **display
axes** ([display axes](spaces.md#display-axes)) instead.

**Harmonic change** follows the change of the harmony: on the same songs its rank correlation
with the *Speed* colour in the harmony space was 0.84 (0.61 in *all*). As a measure it can be an
axis, a Meters reading, a Timelines curve and a song statistic. It was kept out of the standard
spaces at first, so adding it refitted none; since the percussive analysis (which refits every
space anyway) it is in *all*, with harmony's weight. Per frame (Meters, Timelines) it compares the mean Tonnetz of
the beat ending at each frame with the beat before it (the song's typical beat), so per-frame
values have the per-beat scale. Spaces fitted before it existed get its values, and the Tonnetz,
from the stored notes when first loaded (about 4 s for a million segments), saved with the space.

## Silence

A segment whose loudness is below **−50 dB** (music typically sits around −20 dB) is **silent**.
Silent segments are kept in the trajectories (so time stays continuous) but left out of fitting,
of the sound states (their state is "silence"), of the correlations, and of the searches for
similar sounds and passages: all silences sound alike, so they would only match each other and
pull components towards "is it silent?". (Self-similarity, novelty and the alignment of two songs
use every segment, so their time axes stay whole.) The threshold is a per-space setting; song
summaries always use the default.

---

← [The pipeline at a glance](pipeline.md) · [Contents](index.md) · [Spaces, axes and layouts](spaces.md) →
