[How it works](index.md) › Analysis: from audio to measures

# Analysis: from audio to measures

Everything 441Hz shows, from the 3D view to the walks, rests on one representation: for every
beat of every song, a fixed list of numbers that says how that beat sounds. This page explains how
an audio file becomes such lists. The computation runs in five stages, each with a section below:

1. **Decoding**: the file, whatever its format, becomes a single sequence of samples.
2. **Frames**: the samples are analysed in short overlapping slices, about 43 a second, and each
   slice is described by its spectrum and by quantities computed from it (loudness, brightness,
   pitch, notes…).
3. **Segments**: the frames are grouped into beats, so that songs at different tempos can be
   compared beat by beat.
4. **Features**: each frame quantity is averaged over each beat. These per-beat values are what is
   stored on disk.
5. **Measures**: the stored features are transformed (to decibels, to shares, to octaves…) into
   the units from which [spaces](spaces.md) are built.

A last section explains how **silent** beats are recognised and set aside.

All the analysis parameters are fields of `FeatureConfig` in `config.py`. Every distinct set of
parameters gets its own cache key (a hash of the fields), so features computed with different
settings are never mixed. The field `version` (currently 8) is raised whenever the feature set
changes; old caches are then ignored and the library must be analysed again.

## Decoding

**The problem.** Music files come in many containers and codecs (MP3, FLAC, Ogg, Opus, AAC/M4A,
WMA, WAV, AIFF), at different sampling rates (44.1, 48, 96 kHz…) and with one, two or more
channels. They may also carry other streams, such as embedded cover art. The analysis needs a
single, uniform representation: a sequence of numbers $`x(n)`$, the amplitude of the sound wave
sampled at regular intervals.

**What is done** (`audio.py`, `load_audio`). Every file is decoded by ffmpeg to **mono, 22 050 Hz,
32-bit float**: only the first audio stream is read (`-map 0:a:0`), so embedded cover art is
ignored; the channels are mixed down to one (the analysis describes the sound, not its stereo
image); and the signal is resampled to the analysis rate. The result is an array of samples
between −1 and 1. Without ffmpeg, libsndfile (through the `soundfile` package) is used instead:
the channels are averaged and the signal is resampled by librosa. Both decoders can also decode
just a part of a file (an offset and a duration, by seeking), which the per-frame analysis of
excerpts uses.

**Why 22 050 Hz.** A signal sampled at a rate $`f_s`$ can represent frequencies up to half that
rate, the *Nyquist frequency*:

```math
f_{\max} = \frac{f_s}{2} = \frac{22\,050\ \text{Hz}}{2} = 11\,025\ \text{Hz}.
```

So 22 050 Hz keeps everything up to 11 kHz. That range holds the information about pitch, harmony
and timbre: the highest note analysed (B7) is at 3.95 kHz, and the overtones that colour a sound
lie mostly below 11 kHz. What is lost above it is mainly the "air" of a recording and the top of
cymbals. The rate is half that of a CD (44 100 Hz), so every later step processes half as many
samples.

## Frames

**The problem.** A song is not one sound but a succession of them: a chord changes, a drum hits, a
voice enters. To describe the sound moment by moment, the signal is cut into short slices, each
analysed as if the sound were steady within it. These slices are the **frames**.

**What is done** (`features/extract.py`, `frame_groups`). The signal is analysed in overlapping
windows with a short-time Fourier transform (STFT, explained
[below](#the-stft-mel-bands-and-the-cepstrum)): **2048 samples (93 ms) per window, a new window
every 512 samples (23 ms)**, so about 43 frames per second:

```math
\text{frame rate} = \frac{f_s}{H} = \frac{22\,050}{512} \approx 43.07\ \text{frames/s},
\qquad
\text{window} = \frac{N}{f_s} = \frac{2048}{22\,050} \approx 92.9\ \text{ms},
```

where $`N`$ is the window length and $`H`$ the hop between windows. From the magnitude spectrum of
each frame (and, for pitch, from a second transform), the following *frame features* are computed.
The first column names the feature, the second says how it is computed (each is defined precisely
in the subsections that follow), and the third gives how many numbers it contributes per frame.

| Feature | Computation | Size |
|---|---|---|
| log-mel spectrum | power spectrum on **64 mel bands from 30 Hz to 11 kHz**, in dB relative to an absolute reference (not to each song's maximum, so levels compare across songs), floored at −100 dB | 64 |
| pitch energy | power per semitone from C1 to B7, in dB (see [Pitch across octaves](#pitch-across-octaves)) | 84 |
| notes | note estimates from C1 to B7 (see [Pitch across octaves](#pitch-across-octaves)) | 84 |
| chroma | the notes folded into one octave: per pitch class (C, C♯, … B), the strongest 1 | 12 |
| MFCC | 20 mel-frequency cepstral coefficients of the log-mel spectrum | 20 |
| RMS | root-mean-square amplitude | 1 |
| spectral centroid | the spectrum's centre of mass, in Hz | 1 |
| spectral flatness | geometric / arithmetic mean of the spectrum: near 1 for noise, near 0 for tones | 1 |
| onset strength | rise of energy across mel bands from one frame to the next (how much "starts" here) | 1 |

The percussive features (the percussive part of the sound, its onsets, timbre, share and loudness)
are also computed per frame from the same spectrum; they are described with the
[Features](#features), together with the groove that is read from them per beat.

### The STFT, mel bands and the cepstrum

Three ideas behind the table above, in the order they are applied. Good general introductions to
all three are Müller (2021) and Lerch (2022); Smith (2011) covers the STFT and its windows in depth.

**STFT (short-time Fourier transform).** A Fourier transform says how much of each frequency a
signal contains, but over the whole signal, so a song would give one spectrum with no notion of
time. The STFT cuts the signal into short overlapping windows and transforms each one, giving a
spectrum per moment: a *spectrogram*. Frame $`t`$ is centred on sample $`tH`$, and its spectrum is

```math
X_t(k) = \sum_{n=0}^{N-1} w(n)\, x\!\left(n + tH - \tfrac{N}{2}\right) e^{-2\pi i k n / N},
\qquad k = 0, 1, \dots, \tfrac{N}{2},
```

with $`N = 2048`$, $`H = 512`$, and the signal padded with zeros by $`N/2`$ samples at each end, so
that the first frame is centred on the song's first sample and a song of $`L`$ samples gives
$`1 + \lfloor L/H \rfloor`$ frames. The window $`w`$ is a **Hann window**,

```math
w(n) = \tfrac12\left(1 - \cos\frac{2\pi n}{N}\right), \qquad n = 0, \dots, N-1,
```

which tapers the slice smoothly to zero at both ends. A sharp cut would add frequencies that are
not in the sound (the abrupt edges themselves have a broad spectrum, an effect called *spectral
leakage*); the Hann window keeps that leakage low (Harris 1978). In practice:
- each spectrum has 1025 *bins* $`k`$ from 0 to 11 025 Hz, at frequencies
  $`f_k = k f_s / N`$, so 10.8 Hz apart (22 050 Hz ÷ 2048);
- each bin has an amplitude, its *magnitude* $`|X_t(k)|`$ (its square $`|X_t(k)|^2`$ is the
  *power*), and a phase, which is not used;
- windows start every 512 samples (23 ms), so consecutive windows share 75 % of their samples.

The window length is a trade-off. A longer window separates close frequencies better but blurs
when things happen; a shorter one is sharp in time and coarse in frequency. The frequency spacing
$`f_s/N`$ and the duration $`N/f_s`$ are reciprocal, so one cannot be improved without worsening
the other. 93 ms resolves drum hits and note changes. Two notes a semitone apart differ in
frequency by a factor $`2^{1/12}`$, that is by $`(2^{1/12} - 1)\,f \approx 0.059\,f`$ at
frequency $`f`$; this gap exceeds the 10.8 Hz bin spacing only above about 180 Hz (F3). So the
STFT separates semitones from about F3 up, and pitch, which needs semitones in the bass, uses its
own transform ([Pitch across octaves](#pitch-across-octaves)).

**Mel bands.** Hearing does not resolve pitch evenly in hertz. From 100 to 200 Hz is a whole
octave, while from 1 600 to 1 700 Hz is about a semitone. The *mel scale* (Stevens, Volkmann &
Newman 1937) follows hearing instead: roughly even in hertz below 1 kHz and logarithmic (even in
musical intervals) above it. librosa uses by default the formula of Slaney's *Auditory Toolbox*
(Slaney 1998), which is exactly linear below 1 kHz and exactly logarithmic above:

```math
m(f) =
\begin{cases}
\dfrac{3f}{200}, & f < 1000\ \text{Hz},\\[6pt]
15 + \dfrac{27}{\ln 6.4}\,\ln\dfrac{f}{1000}, & f \ge 1000\ \text{Hz}.
\end{cases}
```

The spectrum is grouped into **64 bands evenly spaced on that scale**, from 30 Hz to 11 kHz.
Concretely, 66 points $`\varphi_0 < \varphi_1 < \dots < \varphi_{65}`$ are placed evenly in mel
between $`m(30\ \text{Hz}) = 0.45`$ and $`m(11\,000\ \text{Hz}) \approx 49.9`$ (a step of about
0.76 mel), and band $`b`$ ($`b = 1, \dots, 64`$) is a triangle rising from $`\varphi_{b-1}`$ to a
peak at $`\varphi_b`$ and falling back to zero at $`\varphi_{b+1}`$:

```math
M_b(f) = \frac{2}{\varphi_{b+1} - \varphi_{b-1}}
\max\!\left(0,\ \min\!\left(\frac{f - \varphi_{b-1}}{\varphi_b - \varphi_{b-1}},\ \frac{\varphi_{b+1} - f}{\varphi_{b+1} - \varphi_b}\right)\right),
\qquad
P_t(b) = \sum_k M_b(f_k)\, |X_t(k)|^2 .
```

Each band thus sums the power of the bins under it, weighted by the triangle. The factor in front
(Slaney's normalisation) gives every triangle the same area, so a wide treble band does not read
louder than a narrow bass band merely because it covers more bins. In practice:
- each band overlaps its neighbours by half (a band's edges are its neighbours' peaks);
- the bands are narrow in the bass and wide in the treble: below 1 kHz (about the first 19 bands)
  their peaks are 50.7 Hz apart, about five STFT bins; above, each peak is 5.4 % above the
  previous one (about 0.9 semitone), so the top band spans 9.9 to 11 kHz;
- the 64 band powers, in dB, are the *log-mel spectrum*:

```math
L_t(b) = \max\!\Big(10 \log_{10} \max\big(P_t(b),\ 10^{-10}\big),\ -100\Big)\ \text{dB}.
```

The reference is a fixed power of 1 (not each song's maximum), so a quiet song has a lower
log-mel spectrum than a loud one, and levels compare across songs. The log-mel spectrum describes
the spectrum's broad shape the way the ear groups it: how much energy is low, middle or high, and
where it peaks. It is not fine enough to tell notes apart in the treble, which is not its job.
The log-mel spectrum gives the *Spectral shape* measure, the onset strength, the MFCCs, and the
spectrograms in Timelines and the 3D surface.

**Cepstrum and MFCCs.** *Cepstrum* is an anagram of *spectrum*: the "spectrum of a spectrum". Read a
frame's 64 log-mel levels as a curve running from low to high frequency, and break that curve
into a sum of cosine waves of increasing ripple (a *discrete cosine transform*, DCT). The weight of
each wave is one *mel-frequency cepstral coefficient* (MFCC; Davis & Mermelstein 1980). With
$`B = 64`$ bands, the orthonormal DCT (type II) used by librosa gives

```math
c_t(j) = \sqrt{\frac{2 - \delta_{j0}}{B}}\ \sum_{b=0}^{B-1} L_t(b) \cos\!\left(\frac{\pi j\,(b + \tfrac12)}{B}\right),
\qquad j = 0, 1, \dots, 19,
```

where $`\delta_{j0}`$ is 1 for $`j = 0`$ and 0 otherwise (bands are numbered from 0 here). Cosine
$`j`$ makes $`j`$ half-waves across the range of bands, so:
- **c0**: the curve's average height, i.e. the overall level (loudness); with this normalisation
  it is exactly $`\sqrt{B} = 8`$ times the mean log-mel level;
- **c1**: one half-wave across the range, the tilt: more bass than treble or the reverse (dark or
  bright);
- **c2, c3, …**: bends and humps, finer as the number grows.

Keeping the first 20 keeps the smooth outline of the spectrum, its *envelope*: the resonances that
make a voice, a trumpet or a distorted guitar sound like themselves whatever note they play. The
fast ripples are dropped, and they are mostly the individual harmonics, i.e. the pitch. MFCCs
therefore describe **timbre** while largely ignoring the note (Logan 2000 showed that this works
for music as well as for the speech they were designed for). They are also compact (20 numbers
for 64 bands) and nearly uncorrelated with each other, because the cosines are orthogonal. The
*Timbre* measure drops c0, so that loudness is left to the *Loudness* measure.

### Loudness, brightness, noisiness and onsets

Four frame features are single numbers. They summarise aspects of the sound that a listener names
directly: how loud, how bright, how noisy, how much is starting. Standard definitions of all of
them are in Peeters (2004) and Lerch (2022); librosa computes them from the STFT as follows.

**RMS (loudness).** The root-mean-square amplitude of the frame. It is computed from the spectrum,
using Parseval's theorem (the energy of a frame equals the energy of its spectrum):

```math
\mathrm{rms}_t
= \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} \Big(w(n)\, x\big(n + tH - \tfrac N2\big)\Big)^2}
= \frac{1}{N} \sqrt{|X_t(0)|^2 + 2 \sum_{k=1}^{N/2-1} |X_t(k)|^2 + |X_t(N/2)|^2}.
```

It is the RMS of the *windowed* frame, so for a steady sound it reads $`\sqrt{3/8} \approx 0.61`$
of the true RMS (the mean of $`w^2`$ is $`3/8`$), a constant −4.3 dB that cancels whenever two
sounds are compared: a full-scale sine wave reads 0.43 (−7.3 dB) rather than 0.71 (−3 dB). The
*Loudness* measure is this RMS in decibels, $`20 \log_{10} \mathrm{rms}`$ (see
[Measures](#measures)). It is a physical level, not a perceptual loudness model: it does not
weight frequencies as hearing does.

**Spectral centroid (brightness).** The centre of mass of the magnitude spectrum:

```math
\mathrm{centroid}_t = \frac{\sum_k f_k\, |X_t(k)|}{\sum_k |X_t(k)|}\quad \text{Hz}.
```

A sound with much energy in the treble has a high centroid. Grey & Gordon (1978) showed that the
centroid tracks perceived *brightness*, which is how the *Brightness* measure uses it. Because the
centroid moves in proportion to frequency (an octave up doubles it), the measure takes its
logarithm in base 2.

**Spectral flatness (noisiness).** The ratio of the geometric to the arithmetic mean of the power
spectrum, over the $`K = 1025`$ bins:

```math
\mathrm{flatness}_t = \frac{\exp\!\Big(\frac1K \sum_k \ln P_t(k)\Big)}{\frac1K \sum_k P_t(k)},
\qquad P_t(k) = \max\big(|X_t(k)|^2,\ 10^{-10}\big).
```

The geometric mean never exceeds the arithmetic mean, with equality only when all the values are
equal, so the flatness lies between 0 and 1. White noise, whose spectrum is flat, comes close to 1;
a few pure tones, whose power is concentrated in a few bins, come close to 0 (Dubnov 2004). The
*Noisiness* measure takes its logarithm in base 10, since musically relevant values span several
orders of magnitude.

**Onset strength (rhythmic activity).** How much new energy appears from one frame to the next,
summed over the frequency bands. This is the *spectral flux* (Bello et al. 2005), here computed on
the log-mel spectrum as in Böck & Widmer (2013):

```math
o_t = \frac{1}{64} \sum_{b} \max\big(0,\ L_t(b) - L_{t-1}(b)\big).
```

Only rises count (the $`\max(0, \cdot)`$): a note that starts raises the curve, one that fades does
not lower it. Working on decibels makes a rise from a quiet level count as much as the same
relative rise from a loud one. librosa's function also offers Böck & Widmer's maximum filter
against vibrato; it is not used here (its size is 1). librosa places each value three frames later
than the formula's index (the lag of 1 plus $`N/2H = 2`$ frames), because a centred 2048-sample
window already reaches an onset two frames before the frame centred on it; the peak then falls on
the frame of the onset itself. The onset strength drives the beat tracker
([Segments](#segments)) and gives the *Rhythmic activity* measure.

### Pitch across octaves

**The problem.** The STFT's bins are 10.8 Hz apart, wider than a semitone below about 180 Hz (F3),
so it cannot tell bass notes apart. Its chroma (the usual `chroma_stft`, which folds the spectrum
into 12 pitch classes) inherits that blur in the bass, and it also counts a note's overtones as
pitch classes of their own. The module `features/pitch.py` therefore measures pitch on a semitone
grid over seven octaves, from C1 (32.7 Hz) to B7 (3.95 kHz), and from it estimates which notes are
being played.

**The variable-Q transform.** A *constant-Q transform* (CQT; Brown 1991) places its bins
geometrically, like the keys of a piano, and gives each bin a bandwidth proportional to its
frequency, so that every bin spans the same musical interval. Its price is the window length: to
resolve a fixed interval at a low frequency, the window must be long. A *variable-Q transform*
(VQT; Schörkhuber et al. 2014; the efficient implementation follows Schörkhuber & Klapuri 2010)
adds a constant to the bandwidths, which widens the low bins and shortens their windows. Here
(`vqt`, through `librosa.vqt`):
- 252 bins, **3 per semitone**, from C1 to B7; the centre bin of each triple lies on the note, the
  two others a third of a semitone below and above it;
- the grid is **tuned to the song**: its offset $`\theta`$ from A = 440 Hz, in fractions of a semitone
  (between −½ and ½), is estimated by `librosa.estimate_tuning` from the STFT's spectral peaks
  (the most common deviation of the strong peaks from the equal-tempered grid), and the whole grid
  moves by that offset (see the formula below). `librosa.vqt` reads a tuning in fractions of one of
  its own bins, a third of a semitone here, so the offset is passed as $`3\theta`$. (Until feature
  version 6 it was passed as $`\theta`$, and the grid moved by only a third of the offset: on the
  development library, 30 % of the songs stayed more than 0.1 semitone off the grid, 5 % more than
  0.2, and the median song 0.05.)
- a hop of 512 samples, so the VQT's frames coincide with the STFT's.

Bin $`j`$ ($`j = 0, \dots, 251`$) has centre frequency and bandwidth

```math
f_j = 32.70\ \text{Hz} \cdot 2^{(j-1)/36} \cdot 2^{\theta/12},
\qquad
B_j = \alpha f_j + \gamma,
```

with $`\alpha = (r^2 - 1)/(r^2 + 1) \approx 0.0193`$ for $`r = 2^{1/36}`$, the relative bandwidth
of a constant-Q filter at 36 bins per octave. librosa chooses $`\gamma`$ so that the bandwidths
follow the *equivalent rectangular bandwidth* (ERB) of the ear's auditory filters,
$`\mathrm{ERB}(f) = 24.7 + 0.108 f`$ Hz (Glasberg & Moore 1990):

```math
\gamma = \frac{24.7\,\alpha}{0.108} \approx 4.4\ \text{Hz},
\qquad\text{so}\qquad
B_j = \frac{\alpha}{0.108}\,\mathrm{ERB}(f_j).
```

Each bin's window lasts $`1/B_j`$ seconds. With $`\gamma = 0`$ (a constant-Q transform) that would
be about **1.6 s at C1**, long enough to smear a bass line over several bars; with the variable-Q
it is about 0.2 s at C1, 0.11 s at C4, and 12 ms at B7. So the bass stays sharp in time. The price
is resolution in the lowest octave: at C1 a bin is about 5 Hz wide while the next semitone lies
1.9 Hz away, so there the bins blur over two or three semitones. The bandwidth falls below a
semitone's gap ($`B_j < 0.059 f_j`$) from about 110 Hz (A2) up, against about 180 Hz for the
STFT. Below that, the note fit below still tells bass notes apart, mostly through their overtones,
which lie higher, where the bins are sharp.

**Pitch energy.** The power of each semitone (the sum of its three bins' powers), in dB on the
same absolute scale as the log-mel spectrum:

```math
E_t(s) = \max\!\Big(10 \log_{10} \max\big({\textstyle\sum_{j \in s}} |C_t(j)|^2,\ 10^{-10}\big),\ -100\Big),
\qquad s = 0, \dots, 83,
```

where $`C_t(j)`$ is the VQT of frame $`t`$ and $`j \in s`$ are the three bins of semitone $`s`$. It
shows what sounds, overtones included: a single A2 also lights A3, E4, A4, C♯5…

**Notes.** The notes that would explain what sounds. Four steps (`notes`):

1. *The harmonic part only*, so that drum hits do not become notes. A harmonic–percussive
   separation by median filtering (Fitzgerald 2010) is applied to the semitone magnitudes
   $`S_t(s) = \sqrt{\sum_{j \in s} |C_t(j)|^2}`$: a median along time over 17 frames (0.39 s)
   keeps sustained tones, a median along frequency over 5 semitones keeps broadband hits.
2. *The broadband background removed*: from each bin, the mean of the 1½ octaves (18 semitones,
   54 bins) centred on it is subtracted, keeping only the excess. Noise and the overall spectral
   tilt then do not become notes either.
3. *A non-negative fit to 84 note templates*, one per note, for every frame at once.
4. *A median over 5 frames* (0.12 s) along time, for each note, which removes isolated flickers.

In formulas, step 1 compares the two filtered versions, $`\tilde H`$ (the time median, sustained)
and $`\tilde P`$ (the frequency median, percussive), through a *soft mask* (with power 2 and margin
1, librosa's defaults; on margins see Driedger, Müller & Disch 2014):

```math
\mathcal{M}_t(s) = \frac{\tilde H_t(s)^2}{\tilde H_t(s)^2 + \tilde P_t(s)^2},
\qquad
A_t(j) = \mathcal{M}_t(s(j))\, |C_t(j)|,
```

so a semitone dominated by a steady tone keeps its magnitude ($`\mathcal{M} \approx 1`$) and one
dominated by a hit loses it ($`\mathcal{M} \approx 0`$). The mask is computed per semitone and
applied to the three bins of each: on the development library this was 3.5 times faster than a
mask per bin and gave nearly the same notes (correlation 0.96). Step 2 then gives the input of the
fit,

```math
V_t(j) = \max\!\big(0,\ A_t(j) - \bar A_t(j)\big),
\qquad \bar A_t(j) = \text{mean of } A_t \text{ over the 54 bins centred on } j .
```

For step 3, the template of note $`k`$ (C1 = 0, …, B7 = 83) is a harmonic series of 12 partials, as
in the harmonic templates of Vincent, Bertin & Badeau (2010). Partial $`h`$ of a note has $`h`$ times
its frequency, so it lies $`12 \log_2 h`$ semitones above it (12 for the octave, 19.02 for the
twelfth, 24 for the double octave, 27.86 for the major third above that…), with an amplitude that
decays geometrically, $`0.6^{\,h-1}`$. On the grid of 3 bins per semitone, partial $`h`$ falls at
the fractional bin $`p_{kh}`$ and is shared between the two nearest bins by linear interpolation:

```math
W_{jk} \propto \sum_{h=1}^{12} 0.6^{\,h-1}\, \Lambda\big(j - p_{kh}\big),
\qquad p_{kh} = 3\,(k + 12 \log_2 h) + 1,
\qquad \Lambda(u) = \max(0,\ 1 - |u|),
```

where partials above the top bin are dropped and each column is scaled to unit length
($`\lVert W_{\cdot k} \rVert = 1`$). The fit looks for non-negative note activations $`H_{kt}`$ such
that $`WH \approx V`$: each frame's spectrum as a sum of note templates. This is a non-negative
matrix factorisation (NMF; Lee & Seung 1999) whose dictionary $`W`$ is fixed rather than learnt, as
in Smaragdis & Brown (2003). It minimises the squared error plus a penalty on the total activation
(an $`L_1`$ sparsity term, in the spirit of Hoyer 2004):

```math
J(H) = \tfrac12 \lVert V - WH \rVert_F^2 + \sum_t \lambda_t \sum_k H_{kt},
\qquad H \ge 0,
\qquad \lambda_t = 0.05\,\max_j V_{jt}.
```

The gradient of $`J`$ is $`W^\top W H - W^\top V + \lambda`$. Following Lee & Seung (2001), each
activation is multiplied by the ratio of the negative part of its gradient to the positive part:

```math
H_{kt} \leftarrow H_{kt}\ \frac{(W^\top V)_{kt}}{(W^\top W H)_{kt} + \lambda_t}.
```

All factors are non-negative, so $`H`$ stays non-negative; an activation grows while its template
explains more of the frame than the current fit plus the penalty, and shrinks otherwise; at a fixed
point the gradient vanishes wherever $`H_{kt} > 0`$. The fit starts from $`H = 0.1`$ everywhere and
runs **60 iterations**. Three choices matter:
- *The penalty* prefers a few notes to many faint ones: a note must explain enough of the frame to
  pay its cost $`\lambda_t`$. Because $`\lambda_t`$ is relative to the frame's level, scaling a frame
  by a factor scales its notes by the same factor: the sparsity acts alike on quiet and loud
  frames.
- *Linear magnitudes*, not decibels. On a log scale a note's overtones flatten out (a partial
  10 dB weaker than the fundamental is no longer 3 times weaker, only a little lower), and the fit
  explains them as extra notes an octave or a twelfth up. On a synthetic A2, the log fit put 34 %
  of the note's weight on A3 and E4; the linear fit 1 %.
- *All frames at once*: $`W^\top V`$ and $`W^\top W`$ are computed once, and each iteration is two
  matrix products for the whole song.

The values are magnitudes above the background (0 = no note), so they follow loudness: the
displays show them through a square root, and the measures normalise them (shares of a beat's
notes). On synthetic tones the fit finds a lone A2 as A2 (its octave gets about 1 % of its weight),
and a chord E1, G♯3, B4 as those three notes. A chord can leave a small phantom root an octave
below its own (3–7 % of its weight in synthetic tests).

**Chroma** is the notes folded into one octave (the *pitch class profile* of Fujishima 1999), each
frame scaled so that its strongest pitch class is 1:

```math
\mathrm{chroma}_t(l) = \frac{\sum_{o=0}^{6} N_t(12 o + l)}{\max_{l'} \sum_{o=0}^{6} N_t(12 o + l')},
\qquad l = 0 \ (\text{C}), \dots, 11 \ (\text{B}),
```

where $`N_t(k)`$ are the frame's notes (a frame without notes gets 0 everywhere). Its bass is clean,
and a note's overtones (its fifth and third) do not count as pitch classes. On 19 songs of known
key, the Krumhansl–Kessler key profiles (Krumhansl & Kessler 1982; as in state names) found 10 keys
from it, against 8 from the STFT chroma used before (`chroma_stft`), and fitted the key more
clearly in most songs (in *Here Comes Your Man*, a correlation of 0.95 with the best key's profile
against 0.83).

The pitch analysis, tuning estimate included, costs about 0.27 s of one processor core per minute
of audio, some 40 % of the whole analysis (about 0.7 s a minute; times are given on one core of a
reference processor, see [Cost](storage-and-cost.md#cost)).

## Segments

**The problem.** Frames are too short and too many to compare songs with: a 4-minute song has
more than 10 000 of them. Their timing also depends on tempo: the same riff played faster covers
fewer frames. Musically, the natural unit is the **beat**.

**What is done** (`features/beats.py`, `track_beats`; `features/extract.py`, `segment_boundaries`).
Frames are grouped into **segments, one per beat**:

- the song's **tempo** is followed along the song, from the onset strength;
- the **beats** are tracked by librosa (`beat_track`) at that tempo, to the very ends of the song;
- each beat is **placed at its hit**, to a few milliseconds;
- beats shorter than **0.2 s** are merged with the next one (tempo doubling on fast songs);
- if fewer than 4 beats, or fewer than one beat every 3 s, fall on clear onsets (ambient music, speech,
  noise), the song is cut instead into **fixed 0.5 s segments**.

**The tracker** is that of Ellis (2007). Given the beat period $`T_t`$ expected at each frame, it
chooses beat times $`t_1 < t_2 < \dots`$ that fall on strong onsets while keeping their spacing close
to the period, by maximising

```math
C(\{t_i\}) = \sum_i o(t_i) + \kappa \sum_{i > 1} F(t_i - t_{i-1},\ T_{t_i}),
\qquad
F(\Delta, T) = -\left(\ln \frac{\Delta}{T}\right)^2,
```

where $`o`$ is the onset strength and $`\kappa`$ (librosa's *tightness*, 100) weighs regularity
against onsets. The penalty $`F`$ is zero for a spacing equal to the period and grows with the
logarithm of the ratio, so a beat half or twice as long as expected is equally penalised. The
maximum is found exactly by dynamic programming.

**The tempo's path.** The tracker is only as good as the period it is given. librosa's default is one
period for the whole song, the lag at which the onset strength repeats best on average, with a
leaning towards 120 beats per minute. A song that changes tempo is then counted wrongly for part of
its length, and one whose onsets half agree with 120 may be counted wrongly throughout, its beats
falling now on the pulse, now between. So the period is a path through time (`tempo_path`). With
$`r_s(l)`$ the autocorrelation of the onset strength at a lag of $`l`$ frames, over 8 s around second
$`s`$ (averaged over 4 s), and $`b(l)`$ that lag's tempo, the path maximises

```math
\sum_s \left[\, r_s(l_s) - 0.05 \left(\frac{\log_2 b(l_s) - \log_2 b_0}{0.5}\right)^2 \right]
 - 10 \sum_{s > 1} \left|\log_2 \frac{b(l_s)}{b(l_{s-1})}\right|,
```

again exactly, by dynamic programming (the Viterbi algorithm), over the lags from 30 to 287 beats per
minute. The first term asks for a lag at which the onsets repeat *there*; the second leans weakly
towards the whole song's tempo $`b_0`$ (librosa's estimate), to settle ties between a tempo and its
double; the third makes a change of tempo cost, 1.4 for a change of 10 %, the gain of seven seconds
that repeat better by 0.2. So the tempo moves only where the onsets keep asking for it.

*On the library* (535 songs), the beats change little or not at all in 450 songs against one tempo, and
clearly in 85: in 48 another tempo holds throughout (*Lonely Boy*: 83 beats per minute, not 112), in 37
the tempo moves within the song (*A Quick One, While He's Away*). On 400 joins of two steady excerpts
with tempos 7–37 % apart, both halves were tracked well (F-measure above 0.8, within 70 ms) in 73 % of
the joins, against 17 % with one tempo. How it was chosen, and heard: [M35](../gui-plan/m35.md).

**The ends of a song.** By default librosa also drops the beats at both ends whose onsets are weak: under half
the root mean square of the onset strength at the song's beats. In a fade, a held chord or a quiet coda that
drops them all, and what is left after the last beat made a single segment: 310 audible endings longer
than two beats, 84 s in *I Am the Walrus*. The beats are all kept instead (`trim=False`). But at these ends
the tracker mostly carries the tempo on rather than hears it: in only 39 of the 263 songs with enough of these
beats did they fall on stronger onsets than beats tracked in the same ending with its frames
shuffled. They are good for cutting an ending into comparable pieces, not for measuring a pulse. So
the number of segments outside the clear beats is stored for each end (`TrackFeatures.ends`; per
beat in a space, `Embedding.pulse`), and tempo, unsteadiness, drift ([Song
statistics](song-statistics.md#tempo)) and the rhythm wheels' measures ([Portraits](portraits.md))
leave them out. They are 2 % of the audible beats.

**Beats at their hits.** The tracked beats have two faults of time. They lie on frames, 23 ms apart,
about 5 % of a beat at 120 beats per minute, while players move a beat by 1–2 % (Hennig et al. 2011).
And they come late: the 93 ms window that separates notes well smears a hit in time, and over a dense
sound the onset strength peaks only when the hit is well inside it. On synthetic drums with known
times the beats fall 24 to 39 ms after the hits, later the denser the sound around, and on the library 39 ms (35–42
from the 10th to the 90th percentile of songs).

A shorter window tells the time better, and one is computed already: the [modulation
spectrum](#the-modulation-spectrum) reads the amplitude envelopes $`e_j`$ of six frequency bands every
5.8 ms, through windows of 12 and 23 ms. From them comes the **rise** of the sound,

```math
\rho(i) = \sum_{j=1}^{6} \max\bigl(0,\ \ln e_j(i) - \ln e_j(i - 2)\bigr),
```

each envelope kept above a thousandth of its peak (`rises`). For each beat (`find_hits`):

1. the highest rise from 90 ms before the tracked beat to 40 ms after it is found, and the median over the song
   of how far it lies from the beat is the song's **usual delay**;
2. the highest rise is found again, weighted by a Gaussian of 20 ms around the usual delay, so that a
   beat takes its own hit and not a neighbouring one; a parabola through the peak places it between values;
3. if that rise is over 3 times the song's median one, it is a **clear hit**; otherwise (a soft
   entry, a held chord) the beat moves by the usual delay of the song's clear hits.

A beat then starts **8 ms before its hit** (`LEAD`), so that whatever plays from a beat, a loop, a
walk's piece or a click on a point, begins with the attack. On synthetic drums played with deviations
of 10 ms, the error falls from 8.6 ms (a robust standard deviation) to 0.5. On the library, 81 % of a song's
segments start at a clear hit (41–96 %); which ones is stored (`TrackFeatures.hits`). How it was
chosen, and heard: [M36](../gui-plan/m36.md).

The segments are then formed from the beats:
- the first segment starts at frame 0, so the lead-in before the first beat is a segment too;
- the averages below are taken over whole frames, each start rounded to the nearest;
- walking through the beats in order, a beat starts a new segment only if it lies at least
  9 frames (0.2 s) after the start of the previous one; otherwise it is dropped and the short beat
  joins the one after it;
- a remainder shorter than 9 frames after the last beat joins it;
- the beat grid is used only if at least $`\max(4,\ D/3)`$ beats lie between the first and the last
  on clear onsets, $`D`$ being the song's duration in seconds; otherwise the fixed grid takes its place, a segment every 22 frames
  (0.51 s), and the song's tempo is recorded as 0.

Beat segments make the analysis tempo-invariant: the same riff played faster gives the same
sequence of segments, only shorter. A 4-minute song at 120 beats per minute gives about 480
segments.

## Features

**The problem.** Each segment now spans a number of frames, from about 9 (a fast beat) to dozens
(a slow one). To compare segments, each must be described by the same fixed list of numbers,
whatever its length.

**What is done** (`features/extract.py`, `extract_features`). For each segment, each frame feature
is **averaged** over the segment's frames. If $`F_i`$ is the set of frames of segment $`i`$ and
$`y_t`$ a frame feature,

```math
\bar y_i = \frac{1}{|F_i|} \sum_{t \in F_i} y_t .
```

The average is taken on the scale on which the frame feature is computed: the log-mel spectrum
and pitch energy in dB (so their mean is that of the decibels), RMS, centroid and flatness on
their natural scales (the measures convert the averages afterwards), chroma after each frame was
scaled to a strongest pitch class of 1.

For the four single-number features, the **standard deviation within the segment** is stored too,
measured on the same scale as the measure uses (dB for RMS, log₂ Hz for the centroid, log₁₀ for
flatness). With $`g`$ that scale,

```math
s_i = \sqrt{\frac{1}{|F_i|} \sum_{t \in F_i} g(y_t)^2 - \left(\frac{1}{|F_i|} \sum_{t \in F_i} g(y_t)\right)^2},
```

with $`g(y) = 20 \log_{10} \max(y, 10^{-5})`$ for RMS, $`\log_2 \max(y, 20)`$ for the centroid,
$`\log_{10} \max(y, 10^{-6})`$ for flatness and $`g(y) = y`$ for the onset strength. It separates a
held chord (steady) from an arpeggio or a drum fill (fluctuating) that average to the same values.

The stored *feature groups* are therefore: the averages of the frame features of the table above
and of the percussive ones below, the four standard deviations (`rms_std`, `centroid_std`,
`flatness_std`, `onset_std`), the groove, and the modulation spectrum (below). With each song are also stored the segments' start
times and durations, the tempo, the grid used (beats or fixed), and the song-wide values the
per-frame analysis depends on (`frame_song`: the tuning, the song's level of notes, the register
and spread that beats without notes take, and the tops to which the meters scale pitch energy and
notes), so that an excerpt can later be analysed frame by frame exactly as the whole song was,
and the song's ten [scaling exponents](#scaling-exponents) (`scaling`, since feature version 8).

**Per frame.** The Meters and Timelines look at one song more closely. For them the song's audio is
analysed again with the same code (`features/frames.py`), so every measure is also available per
frame, in the same units, and nothing more is stored. The within-segment standard deviations then
become a rolling standard deviation over a centred window of the song's typical beat (its median
segment duration, kept between 0.2 and 2 s), so that their values have the per-beat scale; the
modulation spectrum is read over the window centred on each frame instead of each beat.

### The percussive part and the groove

**The problem.** The features above describe the sound as a whole. But the drums of a song carry
much of its character independently of the harmony and the instruments on top: how loud the kit
is against the rest, what it sounds like (a dry kit, claps, shakers, a drum machine), and where in
the beat the hits fall. To describe that, the percussive part of the sound is separated from the
sustained part, and described on its own.

**The separation** (`features/extract.py`, `percussive_groups`; feature version 5). It uses the
same principle as the harmonic mask of the notes (Fitzgerald 2010; librosa's `hpss`). In a
spectrogram, a sustained tone is a horizontal line (one frequency, many frames) and a drum hit a
vertical line (one moment, many frequencies). A median filter along time keeps the horizontal
lines and removes the vertical ones; along frequency, the reverse. Here:
- the STFT power is summed into a mel spectrogram $`Y`$ of **192 bands** (three per band of the
  log-mel), with the same formula and range as above;
- the harmonic estimate $`\tilde H`$ is a median over **31 frames** (0.72 s) along time; the
  percussive estimate $`\tilde P`$ a median over **17 bands** along frequency;
- soft masks with power 2 split each value between the two parts:

```math
\mathcal{H}_t(b) = Y_t(b)\, \frac{\tilde H_t(b)^2}{\tilde H_t(b)^2 + \tilde P_t(b)^2},
\qquad
\mathcal{P}_t(b) = Y_t(b)\, \frac{\tilde P_t(b)^2}{\tilde H_t(b)^2 + \tilde P_t(b)^2},
```

so that $`\mathcal{H} + \mathcal{P} = Y`$ exactly: every bit of power is assigned, in proportion, to
one part or the other.

**From the percussive part**, four frame features:
- its **share** of the energy, the fraction of the frame's power assigned to the percussive part:

```math
\mathrm{share}_t = \frac{\sum_b \mathcal{P}_t(b)}{\sum_b \mathcal{P}_t(b) + \sum_b \mathcal{H}_t(b)} \in [0, 1];
```

- its **loudness**, the loudness times the square root of the share,
  $`p_t = \mathrm{rms}_t \sqrt{\mathrm{share}_t}`$, so it reads in the units of loudness. The share
  is a ratio of powers and the RMS an amplitude; the square root turns the first into an amplitude
  ratio, so that in decibels $`20 \log_{10} p_t = 20 \log_{10} \mathrm{rms}_t + 10 \log_{10} \mathrm{share}_t`$:
  the drums' level is the overall level minus how much of it is not drums;
- its **onset strength**, with the formula above, on the percussive part folded into the 64 bands
  (each band the sum of three fine bands, then in dB with the same reference and floor as the
  log-mel spectrum);
- its **MFCC**, 13 coefficients of the same folded log spectrum: the timbre of the hits.

**The groove.** Per beat, the **groove** is the percussive onset strength at the hit and at each
eighth of the beat after it, over their mean. For a segment spanning frames $`a`$ to $`b`$ (at least 2
frames), the eight places are

```math
q_m = a + \delta + (b - a)\,\frac{m}{8}, \qquad m = 0, \dots, 7,
```

with $`\delta`$ 41 ms in frames: the beat starts 8 ms before its hit, and the percussive onset strength
peaks 33 ms after a hit (27–36 from the 10th to the 90th percentile of 60 songs; `ONSET_LAG`). There
the percussive onset strength $`\hat o`$ is read by linear interpolation between frames, and the
groove is

```math
g_m = \frac{\hat o(q_m)}{\frac18 \sum_{m'=0}^{7} \hat o(q_{m'})}
```

(the denominator kept above $`10^{-6}`$). These are 8 numbers whose mean is 1: all 1 when the beat
is even, and a kick on the beat reads as a peak at the first. Dividing by the mean makes the
groove describe *where* in the beat the hits fall, not how strong they are (which is the percussive
activity's role). It follows the rhythm descriptions of the literature (Gouyon & Dixon 2005; Paulus
& Klapuri 2002), in particular the bar-length onset patterns of Dixon, Gouyon & Widmer (2004),
but within one beat, since bars cannot be read reliably here. Per frame (Meters, Timelines) it is
read over the beat-long stretch from each frame (the song's typical beat).

**Accuracy and cost.** The cheaper separation of a mel spectrogram was chosen against separating
the full STFT, which took seven times as long and agreed with this to
0.98 (groove), 0.97 (loudness), 0.93 (share), 0.98 (onsets) and 0.93 (timbre); this costs about
0.27 s of one core per minute of audio, some 40 % of the whole analysis (see
[Cost](storage-and-cost.md#cost)). The 192 bands, three times 64,
are what lets the percussive part fold into the bands of the log-mel spectrum, three fine bands to
each.

### The modulation spectrum

**The problem.** Every feature so far describes a beat's sound as a whole, or (the four standard
deviations) how much one number moves within it. None says **how the sound flickers**: how strongly
the loudness of each frequency band rises and falls within about a second, and how fast. Yet that
is where several things a listener notices at once live, and where hearing itself draws lines
(Zwicker & Fastl 2007): slow fluctuations, up to about 20 Hz and strongest to the ear around 4 Hz,
are heard *as* fluctuation (the *fluctuation strength* of a tremolo, a vibrato, a Leslie speaker,
the syllables of a voice, the notes of a fast run); faster ones, from about 15 to 300 Hz, are no
longer heard as a movement but as a **roughness** of the sound itself (close or beating tones,
distortion, a growl). Speech is modulated mostly around 4–5 Hz, the rate of syllables, music
lower, around the rate of its notes and beats (Ding et al. 2017). The ear is thought to analyse
each band's envelope with a bank of modulation filters (Dau, Kollmeier & Kohlrausch 1997), and the
same idea, a **modulation spectrum** of each band's envelope, is a standard description of audio
(Atlas & Shamma 2003; McKinney & Breebaart 2003; in music, the *fluctuation patterns* of Pampalk,
Rauber & Merkl 2002).

**The envelopes** (`features/extract.py`, `modulation_envelopes`; feature version 7). The frames
above come 43 times a second, so their values could show fluctuations only up to half that,
21.5 Hz, which leaves out roughness. So the signal is analysed again, more finely in time: by a
short-time Fourier transform with a hop of $`h = 128`$ samples, $`r = f_s / h \approx 172`$ values
a second, which can represent fluctuations up to 86 Hz. (128 is a quarter of the frames' hop, so
that an excerpt, which starts on the frames' grid, has its envelope values exactly where the whole
song has them.) The power of the bins of each of six bands $`B_b`$, from 30–150 Hz (bass) through
150–400, 400–1 000, 1 000–2 500, 2 500–6 000 to 6 000–11 000 Hz (treble), is summed:

```math
e_b(m) = \sqrt{\frac{2}{N \sum_n w(n)^2} \sum_{k \in B_b} \left|X_m(k)\right|^2},
```

with $`X_m(k)`$ the transform of frame $`m`$ with a Hann window $`w`$ of $`N`$ samples. By
Parseval's theorem the factor makes $`e_b(m)^2`$ the mean square of the band's part of the signal
around that moment, so $`e_b`$ is its **rms amplitude envelope**. The window is a compromise
between frequency and time: $`N = 256`$ samples (11.6 ms) follows fluctuations well beyond 48 Hz,
but resolves frequency only to 86 Hz, too coarse for the two lowest bands, which take $`N = 512`$
(23 ms) instead.

**The spectrum of the envelope** (`modulation_at`). For a segment, a window of $`W = 1.5`$ s
($`L = 259`$ envelope values) is centred on its middle, with Hann weights $`v(l)`$. Within it, each
band's envelope is divided by its weighted mean $`\bar e_b = \sum_l v(l)\, e_b(l) / \sum_l v(l)`$,
less 1: the **modulation depth**,

```math
d_b(l) = \frac{e_b(l)}{\bar e_b} - 1,
```

which is the same for a loud and a quiet copy of a sound: the modulation spectrum describes the
movement, not the level. Its one-sided power spectrum is

```math
D_b(f) = \frac{2 \left|\sum_l v(l)\, d_b(l)\, e^{-2\pi i f l / r}\right|^2}{L \sum_l v(l)^2},
```

scaled (again by Parseval) so that its sum over all rates $`f > 0`$ is the window-weighted mean
square of the depth: a 50 % sinusoidal tremolo, $`d(l) = 0.5 \sin(2\pi f_0 l / r)`$, puts
$`0.5^2/2 = 0.125`$ (an rms depth of 35 %) at its rate $`f_0`$. The power is summed over five octave
bands of rate, $`[R_q, R_{q+1})`$ with $`R = 1.5, 3, 6, 12, 24, 48`$ Hz, and stored as a logarithm:

```math
M_i(b, q) = \log_{10}\left(\sum_{R_q \le f < R_{q+1}} D_b(f) + 10^{-5}\right),
```

30 numbers a segment, the five rates of each band together, slowest first. Octaves, because the
ear's modulation filters are roughly a constant ratio wide (Dau, Kollmeier & Kohlrausch 1997). The
rates cover the beat and its divisions (1.5–6 Hz), tremolo and vibrato (3–12 Hz), flutter and fast
figures (6–24 Hz) and the low end of roughness (24–48 Hz). The window of 1.5 s is long enough to
hold two cycles of the slowest rate, and centred on the segment it overlaps its neighbours', so the
values change smoothly from beat to beat (lag-1 autocorrelation within songs 0.58, like timbre's).

**Silence and masking.** A band whose window mean $`\bar e_b`$ is below $`10^{-5}`$ (−100 dB), or
more than 50 dB below the loudest band of the same window, is set to the floor, $`-5`$: its
fluctuations, if any, are inaudible, masked by the rest. The second condition also keeps a pure
tone's neighbouring bands, which hold only the leakage of the STFT window (30 to 60 dB down), from
reading as modulated.

**Accuracy and cost.** In the spike (M24), the same quantity was computed the textbook way, with
band-pass filters (fourth-order Butterworth) and the Hilbert envelope of each band over the whole
song: about 1.7 s of one core per minute of audio. The short STFTs give the same values,
correlation 0.93–0.98 per value up to 48 Hz, for about 0.05 s a minute, some 7 % of the whole
analysis (see [Cost](storage-and-cost.md#cost)).
Above 48 Hz the two methods agreed less (0.74–0.93), and there the measure changes meaning: in a
band a few hundred hertz wide, the harmonics of a low note lie one fundamental apart, so the
band's envelope beats at the note's pitch (a note at 80 Hz flickers at 80 Hz). That rate band would
measure pitch as much as roughness, so it is left out.

**New information.** In the spike, the 30 values were predicted from the beat's 296 other stored
feature values (ridge regression, five folds by song): R² 0.40 on average, 0.19–0.31 in the middle
bands at 6–48 Hz, where tremolo and roughness sit; the closest single feature, rhythmic activity or
its variation, correlates at |r| 0.25–0.49. Song by song, the nearest other song is by the same
artist for 54 % of songs with the modulation spectrum alone, 66 % with the other features and 70 %
with both.

### Scaling exponents

**The problem.** The per-beat features say how loud or bright a song is and how much that varies;
they do not say *how* it varies. Two songs with the same dynamic range may get there differently:
one in smooth swells, the level drifting over several beats, the other choppily, jumping from
moment to moment. Physics measures this difference by how a quantity's fluctuations grow with the
time scale. Voss & Clarke (1975) found that the loudness and pitch of music fluctuate as
**$`1/f`$ noise**, a power spectrum falling as the inverse of the frequency, between the
predictability of a slow drift and the randomness of white noise; the timing of human rhythm
(Hennig et al. 2011) and the rhythms of composed music (Levitin, Chordia & Menon 2012) do too. Each
song now gets the **scaling exponent** of ten of its frame series.

**What is done** (`features/fluctuation.py`, at analysis time; feature version 8).
**Detrended fluctuation analysis** of order 1 (DFA; Peng et al. 1994; Kantelhardt et al. 2001)
of a series $`x_1, \dots, x_N`$ at the analysis's 43 frames a second integrates it into its
**profile**

```math
Y(k) = \sum_{i=1}^{k} (x_i - \bar x), \qquad k = 1, \dots, N,
```

cuts the profile into $`N_s = \lfloor N / s \rfloor`$ non-overlapping windows of $`s`$ frames from
its start, fits a straight line $`y_\nu(k)`$ to each window $`\nu`$ by least squares, and measures
what is left:

```math
F(s) = \sqrt{\frac{1}{N_s\, s} \sum_{\nu=0}^{N_s - 1} \sum_{k=1}^{s} \bigl(Y(\nu s + k) - y_\nu(k)\bigr)^2} .
```

Removing the line in each window removes slow trends, a crescendo say, that would otherwise
dominate. When $`F(s) \propto s^{\alpha}`$, the exponent $`\alpha`$ is the slope of $`\log F(s)`$
against $`\log s`$, fitted by least squares over the scales used. It says what kind of fluctuation
the series has:

| $`\alpha`$ | Fluctuation | Musically |
|---|---|---|
| 0.5 | white noise: each value independent of the last | a level that jumps at random from moment to moment |
| below 0.5 | anti-persistent: a rise tends to be followed by a fall | spiky series, such as an onset envelope |
| 1 | $`1/f`$ noise | Voss and Clarke's music |
| 1.5 | a random walk (Brownian): each value the last plus a step | a level that wanders slowly, in swells |

For a series whose power spectrum falls as $`f^{-\beta}`$, $`\alpha = (1 + \beta)/2`$ (for
$`0 < \beta < 2`$), so white noise ($`\beta = 0`$), $`1/f`$ noise ($`\beta = 1`$) and a random walk
($`\beta = 2`$) give 0.5, 1 and 1.5. On synthetic series of each kind the program's exponents are
0.47–0.52, 0.96–1.01 and 1.45–1.52.

**Why the short scales.** The exponent is fitted over **8 scales** spaced logarithmically from
**16 frames (0.37 s) to 86 frames (2 s)**, 16, 20, 26, 33, 42, 53, 68 and 86 (`DFA_SCALES`): how
the level moves within a bar or two. The second spike of M28
([New ideas §12.3.6](../new-ideas/dynamical-systems.md#1236-checks-on-a-second-library); 535 songs
on the development PC, DFA at 40 scales from 8 frames to a quarter of the song) found that
$`\log F(s)`$ is not one straight line: two lines with a breakpoint fit a song with 40 % less error
than one (median error 0.098 against 0.163), the breakpoint anywhere from 1.2 to 19 s, and within
a song the slopes below 2 s and above 4 s are **unrelated** (ρ −0.01 for loudness and for
brightness). A single exponent over all scales mixes two numbers. Which scales to keep was decided
by **reliability**, the agreement (Spearman ρ) between the exponents of a song's two halves, and by
how much of the variation the artist explains ($`\eta^2`$ on ranks):

| Scales | Loudness: halves ρ | $`\eta^2`$ | Brightness: halves ρ | $`\eta^2`$ |
|---|---|---|---|---|
| 8 frames (0.19 s) to a quarter of the song | 0.61 | 0.30 | 0.66 | 0.30 |
| **0.37–2 s** | **0.66** | **0.40** | **0.75** | **0.38** |
| 0.37–4 s | 0.61 | 0.38 | 0.73 | 0.38 |
| 0.37–8 s | 0.61 | 0.36 | 0.70 | 0.37 |
| 4 s to a quarter | 0.29 | 0.20 | 0.31 | 0.18 |
| 8 s to a quarter | 0.20 | 0.19 | 0.18 | 0.14 |

The long scales alone are mostly noise: a song has few windows of them. Below 0.37 s the slope is
steep (1.27 at 0.19 s, 1.18 at 0.26 s), since the 2 048-sample analysis window, four hops long,
smooths neighbouring frames. A song needs at least four windows of the longest scale, 344 audible
frames (8 s; `MIN_FRAMES`), and a series that does not vary has no exponent.

**The ten series.** From the frames the analysis computes anyway, between the song's first and last
frame at or above the silence level (−50 dB):

- **loudness**: the frame RMS in dB, clipped at −50 dB, so that a rest is a floor rather than a
  plunge to −100 dB;
- **brightness**: $`\log_2`$ of the spectral centroid (at least 20 Hz);
- **noisiness**: $`\log_{10}`$ of the spectral flatness;
- **onset strength**;
- the percussive part's **loudness** (clipped as the loudness), **share** and **onset strength**;
- **register** and **pitch spread**: the mean and spread, in semitones, of the frame's notes
  (without the faint ones, as the per-beat measures), held through frames without notes;
- **chroma change**: one minus the cosine of consecutive frames' chroma, the chroma held through
  frames without notes.

A song without notes has no exponent for the last three. Rests barely matter: silent frames are
0.2 % of a song's frames (median; 2.7 % at the 90th percentile), and clipping the loudness or
dropping them changes the exponents' ranks little (ρ 0.99 and 0.96).

**On the library.** The second spike's ten exponents (535 songs; most like: the closest of the song
summaries' columns; the last column, their correlation with loudness's and brightness's
exponents):

| Series | 10th / median / 90th | $`\eta^2`$ | Halves ρ | Most like (song summaries) | ρ with loudness's, brightness's |
|---|---|---|---|---|---|
| loudness | 0.77 / 0.96 / 1.22 | 0.39 | 0.64 | percussive share, 0.65 | 1, 0.61 |
| brightness | 0.75 / 0.94 / 1.16 | 0.38 | 0.75 | modulation spectrum, 0.66 | 0.61, 1 |
| noisiness | 0.71 / 0.90 / 1.11 | 0.40 | 0.74 | onset variation, 0.71 | 0.65, **0.91** |
| onset strength | 0.22 / 0.33 / 0.52 | 0.43 | 0.76 | percussive share, 0.62 | 0.67, 0.66 |
| percussive loudness | 0.58 / 0.74 / 0.98 | 0.43 | 0.72 | percussive share, 0.63 | **0.86**, 0.66 |
| percussive share | 0.49 / 0.66 / 0.86 | 0.48 | 0.85 | modulation spectrum, **0.74** | 0.71, 0.62 |
| percussive onsets | 0.21 / 0.31 / 0.44 | 0.33 | 0.75 | onset variation, 0.58 | 0.59, 0.59 |
| register | 1.04 / 1.16 / 1.30 | 0.36 | 0.64 | timbre spread, 0.51 | 0.52, 0.52 |
| pitch spread | 0.99 / 1.09 / 1.18 | 0.22 | 0.50 | percussive share, 0.47 | 0.43, 0.40 |
| chroma change | 0.48 / 0.57 / 0.67 | 0.31 | 0.66 | harmonic change, 0.49 | 0.22, 0.14 |

Loudness and brightness are close to $`1/f`$, as Voss and Clarke found, and their exponents are new
information: their closest existing columns correlate at 0.65–0.66. They are highest for smooth
swells (Purcell's *Thou knowest, Lord* and Kala Ramnath's alaps, 1.48–1.58) and lowest for choppy,
punchy songs (Pixies' *Vamos* and *Dead*, Goldfrapp's *Ride A White Horse* and *Number 1*,
0.59–0.65). The level and texture series are one family (noisiness repeats brightness at 0.91, the
percussive loudness the loudness at 0.86), measuring how choppy or smooth the sound is within a bar
or two. Onset strength is anti-persistent (median 0.33): an onset envelope is spiky, a peak followed
by a drop; its exponent is high for music without attacks (the alaps, 0.88–0.92) and low for the
steadiest beats (Summoning's *Orthanc* 0.10). Only chroma change is a different axis (at most 0.27
with the others), but its extremes do not read as anything yet. So only loudness's and brightness's
exponents become [song statistics](song-statistics.md#sound-harmony-tune-and-parts), *Loudness smoothness* and
*Brightness smoothness*; all ten are stored and summarised, so that a later choice among them needs
no second analysis.

On the reference library (161 songs, feature version 8) loudness's exponent is 0.84 / 1.09 / 1.28
and brightness's 0.81 / 1.03 / 1.22 (10th / median / 90th), the artist explaining 51 % and 54 % of
their variation, the two correlating at ρ 0.68; onset strength's is 0.27 / 0.40 / 0.59 and chroma
change's 0.49 / 0.58 / 0.68. The lowest loudness exponents are The Who's *Silas Stingy* and Wes
Montgomery's *The Trick Bag* (0.68–0.69), the highest Purcell's two settings of *Thou knowest, Lord*
(1.48–1.51), as on the larger library.

**Stored.** The exponents are stored per song in the feature file's metadata
(`TrackFeatures.scaling`, a dictionary from the series' names, `SCALING_SERIES`, to their
exponents, a missing one absent), and the [song summaries](songs-as-points.md#summaries) carry them
as ten columns. The ten take about 15 ms of one core a song. They are computed from the audio rather
than from the stored per-beat values: per beat, a song has only about 1.5 decades of scale, and the
first spike's per-beat exponents agreed with the per-frame ones at only ρ 0.64 (loudness) and 0.81
(brightness).

### Running the analysis

`features/batch.py`. Songs are analysed in worker processes, one per processor core but one, each
using a single thread for its numerical libraries (parallelism comes from running many processes).
The work thus divides among the physical cores: on the reference processor of
[Cost](storage-and-cost.md#cost) (4 cores, 8 threads), its 7 workers analysed the library 3.1 times as
fast as one, since the second thread of each core adds little.
librosa compiles parts of its code with numba the first time they run and caches the result on
disk; since several processes writing that cache at once can corrupt it, songs are analysed one at
a time until the first one succeeds, and only then by all the workers. If that first process
crashes, the cache is taken to be corrupt: librosa's cached code is deleted and the song retried
(three songs crashing after that, before any succeeds, stop the run: the installation is then
suspect). Later, a song that crashes its worker breaks the pool: the songs that were in progress
are rerun one at a time, the one that crashes is recorded as failed ("the analysis process crashed
on this file"), and a new pool goes on with the rest. Files shorter than about 0.4 s (four windows,
8 192 samples) fail with "audio too short". Every song's result is recorded as soon as it arrives,
so a cancelled run resumes where it stopped.

## Measures

**The problem.** The stored features are raw: linear amplitudes, hertz, magnitudes that grow with
loudness. Distances between beats should instead follow perceived differences (a doubling of
loudness or of frequency should count the same wherever it happens) and each aspect of the sound
should be separable from the others (the shape of a spectrum from its level, the harmony from the
loudness of the notes). The **measures** are the features transformed for that purpose; they are
the units a space is built from ([Spaces](spaces.md#spaces)).

**What is done** (`embedding/measures.py`). In the table, the first column is the measure's name
as the program shows it; the second, the stored feature it is computed from; the third, the
transform applied per segment (— means none); the fourth, how many numbers it contributes.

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
| Loudness / Brightness / Noisiness / Rhythmic variation | within-segment standard deviations ([Features](#features)) | — | 1 each |
| Register | notes | the mean pitch of the notes (MIDI number, shown as a note name), each weighted by its magnitude, notes weaker than a tenth of the strongest left out | 1 |
| Pitch spread | notes | the standard deviation of the notes' pitch around the register, in semitones | 1 |
| Harmonic change | notes | how far the segment's Tonnetz (below) moved from the previous segment's (Euclidean distance); 0 at a song's start and next to a segment without notes; in *all*, sharing harmony's weight | 1 |
| Groove (rhythm in the beat) | groove ([Features](#the-percussive-part-and-the-groove)) | — | 8 |
| Percussive timbre (MFCC) | percussive MFCC | first coefficient dropped | 12 |
| Percussive loudness | percussive RMS | 20 log₁₀, in dB | 1 |
| Percussive share | percussive share of the energy | — (0–1) | 1 |
| Percussive activity | percussive onset strength | — | 1 |
| Modulation (bands × rates) | modulation spectrum ([Features](#the-modulation-spectrum)) | — (log₁₀ power of the depth) | 30 |
| Modulation depth | modulation spectrum | how much the middle bands flicker: the log₁₀ of their rms depth | 1 |
| Modulation rate | modulation spectrum | how fast: the centre of mass of their modulation over the rates, in octaves (shown in Hz) | 1 |

Spectral shape, harmony, pitch, bass, timbre, groove, percussive timbre and modulation are
**vector measures**; the sixteen others are **scalar measures**, which can also be used directly as
display axes. The five percussive measures share one weight (the *percussion* block), so in *all*
the drums count as much as the eight dynamics measures together, not three times as much; they make
the *percussion* space, and walks and the shadow also add them to any space's coordinates ([the shadow voice](shadow-voice.md), [walks](walks.md)).
The three modulation measures likewise share one weight (the *modulation* block) and make the
*modulation* space. A segment "has notes" when
their total reaches 2 % of the song's 90th percentile; register and spread of a segment without
notes (a drum break, noise, silence) take the song's median, so they do not jump to some arbitrary
pitch.

### The transforms in formulas

Write $`\bar L_i(b)`$ for segment $`i`$'s mean log-mel level in band $`b`$ and $`n_i(k) \ge 0`$ for
its mean note estimate of note $`k`$ ($`k = 0`$ for C1, …, 83 for B7; its MIDI number is
$`\mu_k = 24 + k`$). The total of its notes is $`T_i = \sum_k n_i(k)`$.

**Spectral shape.** Subtracting the mean level removes a gain (in dB a gain is an offset added to
every band), so two segments with the same spectral shape at different volumes coincide:

```math
\mathrm{shape}_i(b) = \bar L_i(b) - \frac{1}{64} \sum_{b'} \bar L_i(b').
```

**Which segments have notes.** The note estimates follow loudness, and a fit always leaves some
residue, so a threshold is needed. With $`Q_{90}`$ the 90th percentile of $`T_i`$ over the song's
segments, segment $`i`$ *has notes* when $`T_i > 0.02\, Q_{90}`$. The measures below that need notes
are 0, or take the song's median, where it has none. (When frames of an excerpt are analysed,
$`Q_{90}`$ and the medians come from the whole song, through the stored `frame_song`.)

**Pitch.** The square root of each note's share:

```math
\pi_i(k) = \sqrt{\frac{n_i(k)}{T_i}} .
```

The shares form a probability distribution over the 84 notes, and on the square-root scale the
Euclidean distance between two segments is, up to a factor $`\sqrt2`$, the **Hellinger distance**
between their note distributions (Hellinger 1909):

```math
\lVert \pi_i - \pi_{i'} \rVert^2 = \sum_k \left(\sqrt{p_k} - \sqrt{q_k}\right)^2 = 2\left(1 - \sum_k \sqrt{p_k q_k}\right).
```

Dividing by the total removes loudness; the square root compresses large shares, so a few strong
notes do not swamp the rest.

**Bass.** The notes from C1 to B2 (below C3, MIDI 48) folded into one octave, divided by *all* the
segment's notes:

```math
\beta_i(l) = \frac{n_i(l) + n_i(l + 12)}{T_i}, \qquad l = 0\ (\text{C}), \dots, 11\ (\text{B}).
```

The 12 values say which pitch classes the bass plays (root, inversions) and, through their sum, how
much of the segment's notes is bass.

**Register and pitch spread.** The note fit leaves a few percent of weight here and there, which
would pull a lone note's mean pitch upwards; on a synthetic A2 it moved the register to B♭2. So the
notes weaker than a tenth of the segment's strongest are left out first:
$`\tilde n_i(k) = n_i(k)`$ if $`n_i(k) \ge 0.1 \max_{k'} n_i(k')`$, and 0 otherwise. Then

```math
r_i = \frac{\sum_k \mu_k\, \tilde n_i(k)}{\sum_k \tilde n_i(k)},
\qquad
\sigma_i = \sqrt{\frac{\sum_k \mu_k^2\, \tilde n_i(k)}{\sum_k \tilde n_i(k)} - r_i^2},
```

the weighted mean and standard deviation of the notes' MIDI numbers: the register (shown as a note
name) and the spread in semitones. A segment without notes takes the song's median register and
spread over the segments that have notes; a song without any notes, C4 (MIDI 60) and 0. Unlike
brightness, which noise and drums also raise, the register follows only the notes.

**Scalars.** Loudness, brightness and noisiness are logarithms of the segment means (written
$`\langle\cdot\rangle_i`$ here, the $`\bar y_i`$ of [Features](#features)), each with a floor so that silence gives a
finite value:

```math
\text{loudness}_i = 20 \log_{10} \max(\langle\mathrm{rms}\rangle_i,\ 10^{-5})\ \text{dB},
\qquad
\text{brightness}_i = \log_2 \max(\langle\mathrm{centroid}\rangle_i,\ 20\ \text{Hz}),
\qquad
\text{noisiness}_i = \log_{10} \max(\langle\mathrm{flatness}\rangle_i,\ 10^{-6}).
```

The loudness floor is −100 dB. Logarithms make equal ratios count equally: a step of 6 dB is a
doubling of amplitude at any level, one unit of brightness an octave at any register. Percussive
loudness is $`20 \log_{10} \max(\bar p_i, 10^{-5})`$ in the same way. Rhythmic activity, the four
variations, the percussive share and activity, the groove and the modulation spectrum are used as
stored.

**Modulation depth and rate.** From the modulation spectrum $`M_i(b, q)`$ ([Features](#the-modulation-spectrum)),
with $`P_i(b, q) = 10^{M_i(b, q)}`$ its power, over the three middle bands $`b \in \{3, 4, 5\}`$
(400 Hz–6 kHz, where voices and most instruments are; the bass and treble stay in the spectrum):

```math
\text{depth}_i = \tfrac12 \log_{10}\left(\frac13 \sum_{b=3}^{5} \sum_{q} P_i(b, q)\right),
\qquad
\text{rate}_i = \frac13 \sum_{b=3}^{5} \frac{\sum_q \rho_q\, P_i(b, q)}{\sum_q P_i(b, q)},
```

with $`\rho_q = \log_2 \sqrt{R_q R_{q+1}}`$ the centre of rate band $`q`$ in octaves. The depth is
the logarithm of an rms depth (shown in percent, $`100 \cdot 10^{\text{depth}}`$: a 50 % sinusoidal
tremolo in all three bands reads 35 %); the rate is a centre of mass in octaves, like brightness
(shown in hertz, $`2^{\text{rate}}`$). They answer *how much* and *how fast*, as loudness and
brightness do for the spectrum. Single rate bands make poorer measures: in the spike, the middle
bands' power at 1.5–6, 3–12, 6–24 and 24–48 Hz correlated with each other at Spearman ρ 0.39–0.89,
all led by the same songs, since a sound that flickers strongly does so at many rates; depth and
rate correlate at ρ −0.62 (deep flicker tends to be slow). The 11 other scalars predict the depth
at R² 0.51 and the rate at only 0.18. Over songs, the rate runs from the syllables of chant and song
(Deya Dova's *The Basket Makers* 3.6 Hz; Melody Gardot 5.1 Hz by artist) to the shimmer of drones and
ambient pieces (Aindulmedir's *Silvery Fields* 12.8 Hz; Nils Frahm 10.2 Hz by artist); the depth is
greatest in Wes Montgomery's recordings (59 % by artist) and least in organ voluntaries and drones
(about 18 %). With no modulation at all (a steady tone, silence) the floor is flat over the rates,
and the rate reads the middle of its range, about 8.5 Hz.

### Weighting the measures: blocks

A space concatenates the columns of its measures, and a PCA then finds the directions of greatest
variance ([Spaces](spaces.md#spaces)). Without care, the result would depend on how many columns a
measure happens to have and on their units: the 84 columns of pitch would outweigh the 12 of
harmony, and a scalar in hertz would outweigh one in decibels. Two steps prevent this
(`space_weights`, and the fit in `embedding/model.py`).

First, every column $`j`$ is **standardised**: its mean $`m_j`$ and standard deviation $`s_j`$ are
estimated on a sample of the non-silent segments, and $`z_j = (x_j - m_j)/s_j`$ has variance 1 (a
constant column is left at 0).

Second, the measures belong to **blocks**, and every column of block $`b`$ is multiplied by

```math
w_j = \frac{1}{\sqrt{n_b}}, \qquad n_b = \text{number of columns of block } b \text{ in the space}.
```

A weighted column then has variance $`w_j^2 = 1/n_b`$, so each block's columns together have
total variance

```math
\sum_{j \in b} w_j^2 \mathrm{Var}(z_j) = n_b \cdot \frac{1}{n_b} = 1,
```

the same for every block, whatever its size. Each vector measure is a block of its own, except
that the two percussive vectors share a block with the percussive scalars, and the modulation
spectrum one with its depth and rate; the scalars are grouped
as the table below shows. Grouping matters: when each scalar had its own share, four 1-number
measures dominated the first three components.

| Block | Measures | Columns in *all* | Weight of a column in *all* |
|---|---|---|---|
| spectrum | Spectral shape | 64 | 1/8 |
| harmony | Harmony, Harmonic change | 13 | 0.277 |
| pitch | Pitch | 84 | 0.109 |
| bass | Bass | 12 | 0.289 |
| timbre | Timbre | 19 | 0.229 |
| dynamics | Loudness, Brightness, Noisiness, Rhythmic activity and their four variations | 8 | 0.354 |
| register | Register, Pitch spread | 2 | 0.707 |
| percussion | Groove, Percussive timbre, loudness, share and activity | 23 | 0.209 |
| modulation | Modulation, Modulation depth and rate | 32 | 0.177 |

The first column is the block's name, the second the measures it holds, the third how many columns
it has in the *all* space (which holds every measure), and the fourth the resulting weight
$`1/\sqrt{n_b}`$ of each of its columns there. In a space with fewer measures, $`n_b`$ counts only
the columns present.

### The Tonnetz and harmonic change

**The Tonnetz** (`features/pitch.py: tonnetz`; Harte, Sandler & Gasser 2006). Chroma says which
pitch classes sound, but treats the 12 as unrelated: C is as far from G as from C♯. Music theory
arranges them by intervals instead, in a lattice called the *Tonnetz* ("tone network"; Cohn 1998),
where the consonant intervals (fifths and thirds) are short steps. Harte, Sandler & Gasser turned
this into six numbers per frame: each segment's notes folded into one octave, as shares of its
notes, are placed on three circles: of **fifths** (pitch
class *l* at angle 7π*l*/6: C, G, D… one step apart), **minor thirds** (3π*l*/2) and **major thirds**
(2π*l*/3, radius ½ as in librosa): six numbers, 0 without notes. In formulas, with the pitch-class
shares $`c_i(l) = \sum_{o=0}^{6} n_i(12o + l)\,/\,T_i`$ (which sum to 1),

```math
\boldsymbol{\zeta}_i = \sum_{l=0}^{11} c_i(l)\, \boldsymbol{\phi}_l,
\qquad
\boldsymbol{\phi}_l =
\begin{pmatrix}
\cos \frac{7\pi l}{6} \\[2pt] \sin \frac{7\pi l}{6} \\[2pt]
\cos \frac{3\pi l}{2} \\[2pt] \sin \frac{3\pi l}{2} \\[2pt]
\frac12 \cos \frac{2\pi l}{3} \\[2pt] \frac12 \sin \frac{2\pi l}{3}
\end{pmatrix},
```

that is, $`\boldsymbol\zeta_i = \Phi\, \mathbf{c}_i`$ with the $`6 \times 12`$ matrix
$`\Phi = [\boldsymbol\phi_0 \cdots \boldsymbol\phi_{11}]`$ (`TONNETZ_BASIS`, with librosa's radii
1, 1 and ½). How the three angles arrange the pitch classes:
- *Fifths*: a fifth is 7 semitones, and $`7 \cdot 7\pi/6 = 8\pi + \pi/6`$, so each fifth up turns by
  $`\pi/6`$ (30°): C, G, D, A, E… lie one step apart, and the 12 pitch classes go once round the
  circle of fifths.
- *Minor thirds*: each minor third (3 semitones) turns by $`9\pi/2 \equiv \pi/2`$, a quarter turn; C,
  E♭, F♯, A go round the circle, and pitch classes a major third apart share a place.
- *Major thirds*: each major third (4 semitones) turns by $`8\pi/3 \equiv 2\pi/3`$, a third of a
  turn; C, E, G♯ go round the circle, and pitch classes a minor third apart share a place.

Since the shares are non-negative and sum to 1, $`\boldsymbol\zeta_i`$ is a weighted average of
points on the circles. A single pitch class lies on the
rims; a chord or a scale inside, towards what its notes share, so a song's mean position on the
circle of fifths orders songs by key (on 96 songs it lay one fifth, sometimes two, above the key
the chroma suggested: a scale's centre of mass lies between tonic and dominant).

It is **not a measure of the spaces**: it is a linear function of the pitch-class shares, so a
space with harmony holds it already (on 96 songs the harmony space's 16 components predicted each
of its six numbers with R² 0.92–0.94). But not in its first components (R² 0.19 at most from
PC1–3), so the circle of fifths is nowhere in the 3D view: the Tonnetz is offered as six **display
axes** ([display axes](spaces.md#display-axes)) instead.

**Harmonic change** measures how far the harmony moves from one beat to the next: the Euclidean
distance between consecutive Tonnetz positions, a per-beat version of Harte, Sandler & Gasser's
*harmonic change detection function*:

```math
\Delta_i =
\begin{cases}
\lVert \boldsymbol\zeta_i - \boldsymbol\zeta_{i-1} \rVert & \text{if segments } i \text{ and } i-1 \text{ both have notes},\\ 0 & \text{otherwise, and for a song's first segment.}
\end{cases}
```

A held chord gives 0; a move to a closely related chord (sharing notes, a fifth away) a small value;
a move to a distant harmony a large one. On the development library its median was 0.45 and its
90th percentile 0.95. It follows the change of the harmony: on the same songs its rank correlation
with the *Speed* colour in the harmony space was 0.84 (0.61 in *all*). As a measure it can be an
axis, a Meters reading, a Timelines curve and a song statistic. It was kept out of the standard
spaces at first, so adding it refitted none; since the percussive analysis (which refits every
space anyway) it is in *all*, with harmony's weight. Per frame (Meters, Timelines) it compares the
mean Tonnetz of the beat ending at each frame with the beat before it (the song's typical beat),
so per-frame values have the per-beat scale: with $`\ell`$ the typical beat in frames and
$`\bar{\boldsymbol\zeta}(t)`$ the mean of the frames' Tonnetz over the $`\ell`$ frames ending at
$`t`$, the value at frame $`t`$ is $`\lVert \bar{\boldsymbol\zeta}(t) - \bar{\boldsymbol\zeta}(t - \ell) \rVert`$
(0 where either beat mostly lacks notes). Spaces fitted before it existed get its values, and the
Tonnetz, from the stored notes when first loaded (about 0.4 s of one core for a million segments,
plus reading the notes), saved with the space.

## Silence

**The problem.** Songs contain silences: the lead-in before the music starts, pauses, the fade at
the end. They carry no information about the music, yet a space fitted with them would spend part
of its variance on telling silence from sound.

**What is done** (`embedding/model.py`, `DEFAULT_SILENCE_DB`). A segment whose loudness is below
**−50 dB** (music typically sits around −20 dB) is **silent**:

```math
\text{silent}_i \iff 20 \log_{10} \max(\langle\mathrm{rms}\rangle_i,\ 10^{-5}) < -50\ \text{dB},
```

that is, a mean RMS $`\langle\mathrm{rms}\rangle_i`$ below about 0.003 of full scale. Silent segments are kept in the trajectories
(so time stays continuous) but left out of fitting, of the sound states (their state is "silence"),
of the correlations, and of the searches for similar sounds and passages: all silences sound alike,
so they would only match each other and pull components towards "is it silent?". (Self-similarity,
novelty and the alignment of two songs use every segment, so their time axes stay whole.) The
threshold is a per-space setting; song summaries always use the default.

---

← [The pipeline at a glance](pipeline.md) · [Contents](index.md) · [Spaces, axes and layouts](spaces.md) →
