# References

The papers, books, websites and software behind 441Hz. Each entry says **where it is used**,
and the headings point to the section of [How it works](how-it-works/index.md) that explains that
step in this program's own terms. Start with [the general introductions](#1-where-to-start) if
the field is new to you. Then read the papers for the steps you want to understand in depth.

Citations give authors, year, title and venue. Repositories and websites are linked.

---

## 1. Where to start

Books and courses that cover most of what 441Hz does.

- **Müller, M. (2021).** *Fundamentals of Music Processing: Using Python and Jupyter Notebooks*
  (2nd ed.). Springer. The textbook closest to this program: the STFT and log-frequency
  spectra, chroma, self-similarity and novelty, DTW, tempo and beats, structure analysis. Its free
  companion is the **FMP notebooks**, <https://www.audiolabs-erlangen.de/resources/MIR/FMP/C0/C0.html>.
- **Lerch, A. (2022).** *An Introduction to Audio Content Analysis: Music Information Retrieval
  Tasks and Applications* (2nd ed.). Wiley–IEEE Press. Low-level features (spectral centroid,
  flatness, MFCCs, loudness), onsets, tempo, pitch and key.
- **Knees, P., & Schedl, M. (2016).** *Music Similarity and Retrieval: An Introduction to Audio-
  and Web-based Strategies*. Springer. Describing songs by their sound and comparing them, which
  is the program's whole subject.
- **Klapuri, A., & Davy, M. (Eds.) (2006).** *Signal Processing Methods for Music Transcription*.
  Springer. Pitch, multiple notes and rhythm from audio (background for the notes of §4).
- **Bishop, C. M. (2006).** *Pattern Recognition and Machine Learning*. Springer. PCA, k-means,
  Gaussian mixtures and EM, hidden Markov models (Viterbi, forward–backward): the machinery of
  the spaces and sound states.
- **Hastie, T., Tibshirani, R., & Friedman, J. (2009).** *The Elements of Statistical Learning*
  (2nd ed.). Springer. Free at <https://hastie.su.domains/ElemStatLearn/>. PCA, clustering,
  hierarchical clustering, BIC.
- **Smith, J. O. (2011).** *Spectral Audio Signal Processing*. W3K Publishing. Free at
  <https://ccrma.stanford.edu/~jos/sasp/>. The STFT, windows, and the phase vocoder used for
  time-stretching.
- **The librosa documentation**, <https://librosa.org/doc/latest/>. Most of the analysis calls
  are librosa functions, and its pages describe their parameters and cite their sources.
- **ISMIR**, the International Society for Music Information Retrieval, <https://ismir.net/>.
  Its yearly proceedings and the journal *TISMIR* (<https://transactions.ismir.net/>) are where
  most of the music papers below appeared or are discussed.

## 2. Decoding, frames and spectra

How it works: [Decoding](how-it-works/analysis.md#decoding), [Frames](how-it-works/analysis.md#frames), [the STFT, mel bands and the cepstrum](how-it-works/analysis.md#the-stft-mel-bands-and-the-cepstrum).

- **FFmpeg**, <https://ffmpeg.org/>. Decodes every audio format to mono 22,050 Hz.
- **Harris, F. J. (1978).** On the use of windows for harmonic analysis with the discrete Fourier
  transform. *Proceedings of the IEEE*, 66(1). Background on the Hann window of the STFT.
- **Stevens, S. S., Volkmann, J., & Newman, E. B. (1937).** A scale for the measurement of the
  psychological magnitude pitch. *Journal of the Acoustical Society of America*, 8(3). The mel scale
  behind the 64 bands of the spectrum.
- **Slaney, M. (1998).** *Auditory Toolbox*, version 2. Technical Report 1998-010, Interval
  Research Corporation. The mel filter bank formula that librosa uses by default.
- **Davis, S. B., & Mermelstein, P. (1980).** Comparison of parametric representations for
  monosyllabic word recognition in continuously spoken sentences. *IEEE Transactions on Acoustics,
  Speech, and Signal Processing*, 28(4). Introduces MFCCs, the timbre measure.
- **Logan, B. (2000).** Mel frequency cepstral coefficients for music modeling. *Proc. ISMIR*.
  Why MFCCs work for music too.

## 3. Loudness, brightness, noisiness, rhythm, percussion, modulation

How it works: [Features](how-it-works/analysis.md#features) and [Measures](how-it-works/analysis.md#measures) (the scalar measures, the percussive part
and the groove, [the modulation spectrum](how-it-works/analysis.md#the-modulation-spectrum)).

- **Peeters, G. (2004).** *A large set of audio features for sound description (similarity and
  classification) in the CUIDADO project*. IRCAM technical report. Standard definitions of the
  spectral centroid (brightness), spectral flatness (noisiness) and many others.
- **Grey, J. M., & Gordon, J. W. (1978).** Perceptual effects of spectral modifications on musical
  timbres. *Journal of the Acoustical Society of America*, 63(5). Shows that the spectral centroid
  tracks perceived brightness.
- **Dubnov, S. (2004).** Generalization of spectral flatness measure for non-Gaussian linear
  processes. *IEEE Signal Processing Letters*, 11(8). Spectral flatness as a measure of how noisy
  or tonal a sound is.
- **Bello, J. P., Daudet, L., Abdallah, S., Duxbury, C., Davies, M., & Sandler, M. B. (2005).** A
  tutorial on onset detection in music signals. *IEEE Transactions on Speech and Audio
  Processing*, 13(5). Covers spectral flux, the onset strength behind rhythmic activity.
- **Böck, S., & Widmer, G. (2013).** Maximum filter vibrato suppression for onset detection.
  *Proc. DAFx*. The log-mel spectral flux variant that librosa's `onset_strength` implements; tried also for
  [where a part starts its notes](how-it-works/parts.md#the-starts-of-the-notes).
- **EBU R 128** (loudness normalisation) and **ITU-R BS.1770** (the loudness measure and its
  gating), <https://tech.ebu.ch/publications/r128>. The audition decks' loudness matching uses
  their 0.4 s blocks and gating, without the K-weighting filter
  ([Across songs](how-it-works/across-songs.md#across-songs)).
- **Fitzgerald, D. (2010)**, above in [§4](#4-pitch-over-octaves-the-variable-q-transform-and-notes).
  The same median-filtering separation (librosa's `hpss`, on a mel spectrogram of 192 bands) gives
  the percussive part, from which come the percussive loudness, share, activity and timbre
  (feature version 5).
- **Gouyon, F., & Dixon, S. (2005).** A review of automatic rhythm description systems. *Computer
  Music Journal*, 29(1). Onsets, tempo, metre and rhythmic patterns: the background of the
  groove measure.
- **Paulus, J., & Klapuri, A. (2002).** Measuring the similarity of rhythmic patterns. *Proc.
  ISMIR*. Comparing rhythms by their patterns of accents within a bar.
- **Dixon, S., Gouyon, F., & Widmer, G. (2004).** Towards characterisation of music via rhythmic
  patterns. *Proc. ISMIR*. Bar-length patterns of onset energy as a description of a song's
  rhythm. The groove does the same within one beat: the percussive onsets at 8 places across it,
  over their mean (bars cannot be read reliably here, so it stays within the beat).
- **Zwicker, E., & Fastl, H. (2007).** *Psychoacoustics: Facts and Models* (3rd ed.). Springer.
  How the ear hears a sound's fluctuations: as *fluctuation strength* up to about 20 Hz (strongest
  around 4 Hz), as *roughness* from about 15 to 300 Hz. The rate bands of the modulation spectrum
  and the names given to them (tremolo, flutter, roughness).
- **Dau, T., Kollmeier, B., & Kohlrausch, A. (1997).** Modeling auditory processing of amplitude
  modulation. I. Detection and masking with narrow-band carriers. *Journal of the Acoustical
  Society of America*, 102(5). The ear's bank of modulation filters, roughly a constant ratio wide:
  why the rates are pooled in octaves.
- **Atlas, L., & Shamma, S. A. (2003).** Joint acoustic and modulation frequency. *EURASIP Journal
  on Applied Signal Processing*, 2003(7). The modulation spectrum: a Fourier transform of each
  band's envelope, the representation behind the modulation measures.
- **McKinney, M. F., & Breebaart, J. (2003).** Features for audio and music classification.
  *Proc. ISMIR*. Modulation features of auditory bands for telling genres and kinds of audio apart.
- **Pampalk, E., Rauber, A., & Merkl, D. (2002).** Content-based organization and visualization of
  music archives. *Proc. ACM Multimedia*. *Fluctuation patterns*: the modulation of loudness per
  band, up to 10 Hz, as a description of a song for maps of a music library.
- **Ding, N., Patel, A. D., Chen, L., Butler, H., Luo, C., & Poeppel, D. (2017).** Temporal
  modulations in speech and music. *Neuroscience & Biobehavioral Reviews*, 81. Speech is modulated
  mostly around 5 Hz (syllables), music lower: what the modulation rate tells apart.

## 4. Pitch over octaves: the variable-Q transform and notes

How it works: [Features](how-it-works/analysis.md#features), and the module notes of `features/pitch.py`.

- **Brown, J. C. (1991).** Calculation of a constant Q spectral transform. *Journal of the
  Acoustical Society of America*, 89(1). The constant-Q transform: frequency bins spaced like
  semitones.
- **Schörkhuber, C., & Klapuri, A. (2010).** Constant-Q transform toolbox for music processing.
  *Proc. Sound and Music Computing Conference (SMC)*. The efficient CQT that librosa follows.
- **Schörkhuber, C., Klapuri, A., Holighaus, N., & Dörfler, M. (2014).** A Matlab toolbox for
  efficient perfect reconstruction time-frequency transforms with log-frequency resolution.
  *Proc. AES 53rd International Conference on Semantic Audio*. The variable-Q transform
  (`librosa.vqt`): wider bands at low pitches, so the bass stays sharp in time.
- **Glasberg, B. R., & Moore, B. C. J. (1990).** Derivation of auditory filter shapes from
  notched-noise data. *Hearing Research*, 47. The ERB scale behind the VQT's bandwidths.
- **Fitzgerald, D. (2010).** Harmonic/percussive separation using median filtering. *Proc. DAFx*.
  The harmonic–percussive mask applied before note fitting, so drum hits do not become notes
  (and the percussive part of [§3](#3-loudness-brightness-noisiness-rhythm-percussion-modulation)).
- **Driedger, J., Müller, M., & Disch, S. (2014).** Extending harmonic–percussive separation of
  audio signals. *Proc. ISMIR*. The separation margins that librosa's `hpss` offers.
- **Lee, D. D., & Seung, H. S. (1999).** Learning the parts of objects by non-negative matrix
  factorization. *Nature*, 401.
- **Lee, D. D., & Seung, H. S. (2001).** Algorithms for non-negative matrix factorization.
  *Advances in Neural Information Processing Systems 13*. The multiplicative updates that fit
  the 84 note templates.
- **Hoyer, P. O. (2004).** Non-negative matrix factorization with sparseness constraints. *Journal
  of Machine Learning Research*, 5. Sparsity in NMF: preferring a few notes to many faint ones.
- **Smaragdis, P., & Brown, J. C. (2003).** Non-negative matrix factorization for polyphonic music
  transcription. *Proc. IEEE WASPAA*. NMF applied to finding the notes in music.
- **Vincent, E., Bertin, N., & Badeau, R. (2010).** Adaptive harmonic spectral decomposition for
  multiple pitch estimation. *IEEE Transactions on Audio, Speech, and Language Processing*,
  18(3). Note templates built from harmonic partials, as here.
- **Benetos, E., Dixon, S., Duan, Z., & Ewert, S. (2019).** Automatic music transcription: an
  overview. *IEEE Signal Processing Magazine*, 36(1). A survey of note estimation, and of how
  far a template fit like this one is from full transcription.

**The tune** (How it works: [The tune](how-it-works/inside-one-song.md#the-tune), `analysis/tune.py`):

- **Salamon, J., Gómez, E., Ellis, D. P. W., & Richard, G. (2014).** Melody extraction from polyphonic music signals.
  *IEEE Signal Processing Magazine*, 31(2). The survey: a salience for every pitch, then a path through it, as here.
- **McFadden, D. (1974).** Conditional logit analysis of qualitative choice behavior. In *Frontiers in Econometrics*,
  Academic Press. The regression that weighs the clues: a choice of one among several.
- **Hsu, C.-L., & Jang, J.-S. R. (2010).** On the improvement of singing voice separation for monaural recordings using the
  MIR-1K dataset. *IEEE Transactions on Audio, Speech, and Language Processing*, 18(2). The sung songs the weights were fitted to.
- **Poliner, G. E., et al. (2007).** Melody transcription from music audio: approaches and evaluation. *IEEE Transactions
  on Audio, Speech, and Language Processing*, 15(4). The public clips it was tested on.
- **Rafii, Z., Liutkus, A., Stöter, F.-R., Mimilakis, S. I., & Bittner, R. (2017).** *The MUSDB18 corpus for music separation*.
  Zenodo. The real mixes it was tested on, with the voice on its own track.
- **Viterbi (1967)**, below: the path.

## 5. Harmony: chroma, keys, the circle of fifths

How it works: [Measures](how-it-works/analysis.md#measures), [Display axes](how-it-works/spaces.md#display-axes),
[State statistics](how-it-works/across-songs.md#state-statistics),
[Songs as points](how-it-works/songs-as-points.md), [Holding the key](how-it-works/walks.md#holding-the-key).

- **Fujishima, T. (1999).** Realtime chord recognition of musical sound: a system using Common
  Lisp Music. *Proc. ICMC*. The pitch class profile, origin of chroma features.
- **Bartsch, M. A., & Wakefield, G. H. (2005).** Audio thumbnailing of popular music using
  chroma-based representations. *IEEE Transactions on Multimedia*, 7(1). Chroma as a
  description of harmony in popular music.
- **Gómez, E. (2006).** *Tonal Description of Music Audio Signals*. PhD thesis, Universitat
  Pompeu Fabra. Pitch-class profiles (HPCP), key estimation and tonal strength.
- **Krumhansl, C. L., & Kessler, E. J. (1982).** Tracing the dynamic changes in perceived tonal
  organization in a spatial representation of musical keys. *Psychological Review*, 89(4). The
  key profiles used to name a state's key, the "Key" items of the Map and the walks' key track.
- **Krumhansl, C. L. (1990).** *Cognitive Foundations of Musical Pitch*. Oxford University Press.
  The profiles, and key-finding by correlating with them.
- **Temperley, D. (1999).** What's key for key? The Krumhansl–Schmuckler key-finding algorithm
  reconsidered. *Music Perception*, 17(1). Strengths and limits of profile correlation.
- **Harte, C., Sandler, M., & Gasser, M. (2006).** Detecting harmonic change in musical audio.
  *Proc. 1st ACM Workshop on Audio and Music Computing Multimedia*. The 6-dimensional Tonnetz
  (circle of fifths, minor and major thirds) behind the circle-of-fifths axes, the Map's
  "fifths" item, and the **harmonic change** measure (their harmonic change detection function,
  here over one beat).
- **Cohn, R. (1998).** Introduction to neo-Riemannian theory: a survey and a historical
  perspective. *Journal of Music Theory*, 42(2). The Tonnetz in music theory.
- **Quinn, I. (2006).** General equal-tempered harmony (introduction and part I). *Perspectives
  of New Music*, 44(2). Pitch-class sets described by their discrete Fourier components: the
  circles of fifths and thirds of the Tonnetz are components 5, 3 and 4. The fifth component's
  phase and magnitude are the [key path](how-it-works/portraits.md#key-paths)'s point.
- **Yust, J. (2015).** Schubert's harmonic language and Fourier phase space. *Journal of Music
  Theory*, 59(1). Keys and chords placed by the phases of those Fourier components.
- **Amiot, E. (2016).** *Music Through Fourier Space: Discrete Fourier Transform in Music Theory*.
  Springer. The Fourier view of pitch-class distributions in full.
- **Noland, K., & Sandler, M. (2006).** Key estimation using a hidden Markov model. *Proc. 7th
  ISMIR*. Keys followed through a piece by a hidden Markov model over key profiles, as the walks'
  key track does.
- **Chew, E. (2000).** *Towards a Mathematical Model of Tonality*. PhD thesis, MIT. The spiral
  array, another geometric model of pitch, chords and keys.

## 6. Beats, self-similarity, sections

How it works: [Segments](how-it-works/analysis.md#segments), [Inside one song](how-it-works/inside-one-song.md).

- **Ellis, D. P. W. (2007).** Beat tracking by dynamic programming. *Journal of New Music
  Research*, 36(1). The beat tracker (`librosa.beat.beat_track`), given a tempo that may
  change along the song; its beats are the program's segments.
- **Foote, J. (1999).** Visualizing music and audio using self-similarity. *Proc. ACM Multimedia*.
  The self-similarity matrix of the Song panel.
- **Foote, J. (2000).** Automatic audio segmentation using a measure of audio novelty. *Proc. IEEE
  ICME*. The checkerboard kernel and novelty curve. Its peaks are the section boundaries.
- **Foote, J., & Uchihashi, S. (2001).** The beat spectrum: a new approach to rhythm analysis. *Proc. IEEE
  ICME*. The likeness of a song to itself against the lag, whose peaks are its rhythm's periods; the
  rhythm wheel's [group](how-it-works/portraits.md#rhythm-wheels) is read from one counted in beats.
- **Goto, M. (2001).** An audio-based real-time beat tracking system for music with or without drum-sounds.
  *Journal of New Music Research*, 30(2). Finds the bar from drum patterns and from where chords change, two of the clues to
  a [bar's first beat](how-it-works/portraits.md#rhythm-wheels).
- **Böck, S., Krebs, F., & Widmer, G. (2016).** Joint beat and downbeat tracking with recurrent neural networks.
  *Proc. ISMIR*. A trained network followed by a probabilistic model of the bar; the program keeps the second idea, with simple
  clues in the network's place.
- **Mauch, M., Cannam, C., Davies, M., Dixon, S., Harte, C., Kolozali, S., Tidhar, D., & Sandler, M. (2009).** OMRAS2
  metadata project 2009. *Proc. ISMIR (late-breaking)*. The Isophonics annotations; their beats and bars of the
  Beatles' songs set the weights of the clues, and their chords, of the Beatles and of Queen, judged the
  [chords read from the parts](new-ideas/instruments.md#139-spike-chords-from-the-parts).
- **Ravignani, A., & Norton, P. (2017).** Measuring rhythmic complexity: a primer to quantify and compare
  temporal structure in speech, movement, and animal vocalizations. *Journal of Language Evolution*, 2(1).
  Among other tools, the phase space plot: each interval between events against the next, as in the
  [rhythm map](new-ideas/dynamical-systems.md#1254-return-maps-of-rhythm) tried here.
- **Paulus, J., Müller, M., & Klapuri, A. (2010).** Audio-based music structure analysis.
  *Proc. ISMIR*. A survey of finding sections, repetitions and homogeneous parts.
- **Nieto, O., Mysore, G. J., Wang, C., Smith, J. B. L., Schlüter, J., Grill, T., & McFee, B.
  (2020).** Audio-based music structure analysis: current trends, open challenges, and
  applications. *Transactions of the ISMIR*, 3(1). The newer survey.
- **McFee, B., & Ellis, D. P. W. (2014).** Learning to segment songs with ordinal linear
  discriminant analysis. *Proc. IEEE ICASSP*. Discussed in [new ideas §3.4](new-ideas/index.md).

**Labelled structure** (How it works: [Inside one song](how-it-works/inside-one-song.md),
`analysis/structure.py`): sections named by what comes back, as in A B A B C B, for song walks.

- **Serrà, J., Müller, M., Grosche, P., & Arcos, J. L. (2014).** Unsupervised music structure annotation by time
  series structure features and segment similarity. *IEEE Transactions on Multimedia*, 16(5). Sections begin and end where
  the set of returns, written by beat and lag, changes; and sections are named by their likeness. Both ideas are used.
- **Mauch et al. (2009)**, above: the annotated sections the weights were fitted to.
- **Sokal & Michener (1958)**, below: average linkage, which groups the sections alike.
- **Müller, M., & Kurth, F. (2006).** Enhancing similarity matrices for music audio analysis.
  *Proc. IEEE ICASSP*. Smoothing a similarity matrix along its diagonals so repeated passages stand
  out: `librosa.segment.path_enhance`.
- **McFee, B., & Ellis, D. P. W. (2014).** Analyzing song structure with spectral clustering.
  *Proc. ISMIR*. The method used until M40 (as in librosa's example): a recurrence matrix joined with
  links between consecutive beats, the first eigenvectors of its normalised Laplacian, clustered
  into labels. The three below belong to it.
- **Shi, J., & Malik, J. (2000).** Normalized cuts and image segmentation. *IEEE Transactions on
  Pattern Analysis and Machine Intelligence*, 22(8).
- **Ng, A. Y., Jordan, M. I., & Weiss, Y. (2002).** On spectral clustering: analysis and an
  algorithm. *Advances in Neural Information Processing Systems 14*.
- **von Luxburg, U. (2007).** A tutorial on spectral clustering. *Statistics and Computing*,
  17(4). Why the eigenvectors of a graph's Laplacian separate its groups; the clearest
  introduction.

**Recurrence plots and scaling exponents** (How it works: [Recurrence plots](how-it-works/inside-one-song.md#recurrence-plots),
`analysis/recurrence.py`; [Scaling exponents](how-it-works/analysis.md#scaling-exponents),
`features/fluctuation.py`): whether a song comes back as loops or by staying in one sound, and how
its loudness and brightness fluctuate within a bar or two. The spikes behind them are in
[new ideas §12](new-ideas/dynamical-systems.md).

- **Eckmann, J.-P., Kamphorst, S. O., & Ruelle, D. (1987).** Recurrence plots of dynamical
  systems. *Europhysics Letters*, 4(9). The recurrence plot of the Song panel, and the model of the picture of
  [what comes back](how-it-works/inside-one-song.md#what-comes-back-of-each-part) of each part.
- **Zbilut, J. P., & Webber, C. L. (1992).** Embeddings and delays as derived from quantification
  of recurrence plots. *Physics Letters A*, 171(3–4). Recurrence quantification analysis.
- **Webber, C. L., & Zbilut, J. P. (1994).** Dynamical assessment of physiological systems and
  states using recurrence plot strategies. *Journal of Applied Physiology*, 76(2). Determinism and
  the lengths of diagonal lines.
- **Marwan, N., Romano, M. C., Thiel, M., & Kurths, J. (2007).** Recurrence plots for the analysis
  of complex systems. *Physics Reports*, 438(5–6). The review: the threshold, the Theiler window,
  DET, $`L`$, LAM, the recurrence rate by lag, windowed measures; REP, *Repeats*, is a variant of
  DET without the lines of held sounds.
- **Theiler, J. (1986).** Spurious dimension from correlation algorithms applied to limited
  time-series data. *Physical Review A*, 34(3). The window that leaves out pairs of moments too
  close in time.
- **Peng, C.-K., Buldyrev, S. V., Havlin, S., Simons, M., Stanley, H. E., & Goldberger, A. L.
  (1994).** Mosaic organization of DNA nucleotides. *Physical Review E*, 49(2). Detrended
  fluctuation analysis, which gives the scaling exponents.
- **Kantelhardt, J. W., Koscielny-Bunde, E., Rego, H. H. A., Havlin, S., & Bunde, A. (2001).**
  Detecting long-range correlations with detrended fluctuation analysis. *Physica A*, 295(3–4).
  DFA's orders and what its exponents mean.
- **Voss, R. F., & Clarke, J. (1975).** '1/f noise' in music and speech. *Nature*, 258. The
  loudness and pitch of music fluctuate as $`1/f`$.
- **Hennig, H., Fleischmann, R., Fredebohm, A., Hagmayer, Y., Nagler, J., Witt, A., Theis, F. J., &
  Geisel, T. (2011).** The nature and perception of fluctuations in human musical rhythms. *PLoS
  ONE*, 6(10). The timing of human playing fluctuates as $`1/f`$, and listeners prefer it.
- **Levitin, D. J., Chordia, P., & Menon, V. (2012).** Musical rhythm spectra from Bach to Joplin
  obey a 1/f power law. *Proceedings of the National Academy of Sciences*, 109(10).

## 7. Comparing and aligning songs

How it works: [Across songs](how-it-works/across-songs.md#across-songs).

- **Sakoe, H., & Chiba, S. (1978).** Dynamic programming algorithm optimization for spoken word
  recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 26(1). Dynamic
  time warping, used to align two songs.
- **Müller, M. (2007).** *Information Retrieval for Music and Motion*. Springer. DTW and
  subsequence DTW (locating a short song inside a longer one), with their step sizes and costs.
- **Dixon, S., & Widmer, G. (2005).** MATCH: a music alignment tool chest. *Proc. ISMIR*.
  Aligning different performances of the same piece.
- **Serrà, J., Gómez, E., Herrera, P., & Serra, X. (2008).** Chroma binary similarity and local
  alignment applied to cover song identification. *IEEE Transactions on Audio, Speech, and
  Language Processing*, 16(6). Cross-similarity between two songs and local alignment.

## 8. Spaces: PCA and block weights

How it works: [Spaces](how-it-works/spaces.md#spaces), [Reading the components](how-it-works/spaces.md#reading-the-components).

- **Pearson, K. (1901).** On lines and planes of closest fit to systems of points in space.
  *Philosophical Magazine*, 2(11).
- **Hotelling, H. (1933).** Analysis of a complex of statistical variables into principal
  components. *Journal of Educational Psychology*, 24. The two founding papers of PCA.
- **Jolliffe, I. T. (2002).** *Principal Component Analysis* (2nd ed.). Springer.
- **Jolliffe, I. T., & Cadima, J. (2016).** Principal component analysis: a review and recent
  developments. *Philosophical Transactions of the Royal Society A*, 374. A short modern review.
- **Ross, D. A., Lim, J., Lin, R.-S., & Yang, M.-H. (2008).** Incremental learning for robust
  visual tracking. *International Journal of Computer Vision*, 77. The incremental PCA of
  scikit-learn's `IncrementalPCA`, which fits a space a chunk of beats at a time.
- **Escofier, B., & Pagès, J. (1994).** Multiple factor analysis (AFMULT package). *Computational
  Statistics & Data Analysis*, 18(1).
- **Abdi, H., Williams, L. J., & Valentin, D. (2013).** Multiple factor analysis: principal
  component analysis for multitable and multiblock data sets. *WIREs Computational Statistics*,
  5(2). Weighting blocks of variables before a joint PCA, so that a block with many columns does
  not outvote the others. The spaces and the Map give each measure the same total variance,
  in the same spirit.
- **Gabriel, K. R. (1971).** The biplot graphic display of matrices with application to principal
  component analysis. *Biometrika*, 58(3). The arrows of the Map and the component names.

## 9. Sound states: clustering and hidden Markov models

How it works: [Sound states](how-it-works/sound-states.md), [State statistics](how-it-works/across-songs.md#state-statistics).

- **Lloyd, S. P. (1982).** Least squares quantization in PCM. *IEEE Transactions on Information
  Theory*, 28(2). k-means.
- **Arthur, D., & Vassilvitskii, S. (2007).** k-means++: the advantages of careful seeding.
  *Proc. ACM–SIAM SODA*. The initialisation scikit-learn uses.
- **Sculley, D. (2010).** Web-scale k-means clustering. *Proc. WWW*. Mini-batch k-means, used to fit
  states on the whole library.
- **Hubert, L., & Arabie, P. (1985).** Comparing partitions. *Journal of Classification*, 2, 193–218. The adjusted Rand index: how
  far two ways of grouping the same beats agree, beyond chance.
- **Chakrabarti, D., Kumar, R., & Tomkins, A. (2006).** Evolutionary clustering. *Proc. KDD*, 554–560. Groups that follow
  changing data without leaving the earlier ones needlessly; in the same spirit, the states go on from those a space had when it is fitted again.
- **Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977).** Maximum likelihood from incomplete data
  via the EM algorithm. *Journal of the Royal Statistical Society B*, 39(1). EM, which fits the
  Gaussian mixture states.
- **Schwarz, G. (1978).** Estimating the dimension of a model. *Annals of Statistics*, 6(2). The
  BIC, which suggests a number of states.
- **Rabiner, L. R. (1989).** A tutorial on hidden Markov models and selected applications in speech
  recognition. *Proceedings of the IEEE*, 77(2). HMMs, the forward–backward algorithm and Viterbi
  decoding.
- **Viterbi, A. J. (1967).** Error bounds for convolutional codes and an asymptotically optimum
  decoding algorithm. *IEEE Transactions on Information Theory*, 13(2).
- **Fox, E. B., Sudderth, E. B., Jordan, M. I., & Willsky, A. S. (2011).** A sticky HDP-HMM with
  application to speaker diarization. *Annals of Applied Statistics*, 5(2A). The "sticky" bonus
  for staying in a state, which keeps HMM states from flickering beat to beat.
- **Aucouturier, J.-J., & Pachet, F. (2002).** Music similarity measures: what's the use?
  *Proc. ISMIR*. Songs as distributions of frames (GMMs of MFCCs).
- **Aucouturier, J.-J., Defreville, B., & Pachet, F. (2007).** The bag-of-frames approach to audio
  pattern recognition: a sufficient model for urban soundscapes but not for polyphonic music.
  *Journal of the Acoustical Society of America*, 122(2). What a song's state shares capture,
  and what they miss (order in time).
- **Levy, M., & Sandler, M. (2008).** Structural segmentation of musical audio by constrained
  clustering. *IEEE Transactions on Audio, Speech, and Language Processing*, 16(2). Describes
  each beat by the histogram of HMM states around it, which is the idea behind
  [context spaces](how-it-works/sound-states.md#context-spaces).

## 10. Distances between distributions

How it works: [Across songs](how-it-works/across-songs.md#across-songs), [State statistics](how-it-works/across-songs.md#state-statistics), [Songs as points](how-it-works/songs-as-points.md) (similar songs, state shares, the Map).

- **Lin, J. (1991).** Divergence measures based on the Shannon entropy. *IEEE Transactions on
  Information Theory*, 37(1). The Jensen–Shannon divergence between songs' state shares.
- **Endres, D. M., & Schindelin, J. E. (2003).** A new metric for probability distributions. *IEEE
  Transactions on Information Theory*, 49(7). The square root of the Jensen–Shannon divergence
  is a metric (it is what `scipy.spatial.distance.jensenshannon` returns).
- **Hellinger, E. (1909).** Neue Begründung der Theorie quadratischer Formen von unendlichvielen
  Veränderlichen. *Journal für die reine und angewandte Mathematik*, 136. The Hellinger distance.
  Taking square roots of shares makes Euclidean distance a Hellinger distance, which context
  spaces and the Map's sound states use.
- **Sokal, R. R., & Michener, C. D. (1958).** A statistical method for evaluating systematic
  relationships. *University of Kansas Science Bulletin*, 38. Average-linkage (UPGMA)
  clustering, which orders the Map's distance matrix.
- **Bar-Joseph, Z., Gifford, D. K., & Jaakkola, T. S. (2001).** Fast optimal leaf ordering for
  hierarchical clustering. *Bioinformatics*, 17(suppl. 1). The leaf ordering that puts similar
  songs side by side in that matrix.

## 11. 3D layouts: UMAP, densMAP, PaCMAP, t-SNE

How it works: [3D layouts](how-it-works/spaces.md#3d-layouts); [new ideas §9](new-ideas/index.md).

- **McInnes, L., Healy, J., & Melville, J. (2018).** UMAP: Uniform Manifold Approximation and
  Projection for dimension reduction. *arXiv:1802.03426*. The UMAP layout.
- **McInnes, L., Healy, J., Saul, N., & Großberger, L. (2018).** UMAP: Uniform Manifold
  Approximation and Projection. *Journal of Open Source Software*, 3(29). The umap-learn package.
- **Narayan, A., Berger, B., & Cho, H. (2021).** Assessing single-cell transcriptomic variability
  through density-preserving data visualization. *Nature Biotechnology*, 39. densMAP: UMAP that
  keeps how dense each region is.
- **Dong, W., Charikar, M., & Li, K. (2011).** Efficient k-nearest neighbor graph construction for
  generic similarity measures. *Proc. WWW*. NN-descent, the approximate neighbour search inside
  UMAP (pynndescent).
- **Wang, Y., Huang, H., Rudin, C., & Shaposhnik, Y. (2021).** Understanding how dimension
  reduction tools work: an empirical approach to deciphering t-SNE, UMAP, TriMAP, and PaCMAP for
  data visualization. *Journal of Machine Learning Research*, 22(201). PaCMAP: near, mid-near and
  far pairs, to keep both clusters and the large-scale arrangement.
- **Johnson, J., Douze, M., & Jégou, H. (2021).** Billion-scale similarity search with GPUs. *IEEE
  Transactions on Big Data*, 7(3). Faiss, the nearest-neighbour library PaCMAP uses.
- **van der Maaten, L., & Hinton, G. (2008).** Visualizing data using t-SNE. *Journal of Machine
  Learning Research*, 9.
- **van der Maaten, L. (2014).** Accelerating t-SNE using tree-based algorithms. *Journal of
  Machine Learning Research*, 15. Barnes–Hut t-SNE, the method used for 3D layouts here.
- **Linderman, G. C., Rachh, M., Hoskins, J. G., Steinerberger, S., & Kluger, Y. (2019).** Fast
  interpolation-based t-SNE for improved visualization of single-cell RNA-seq data. *Nature
  Methods*, 16. FIt-SNE, openTSNE's other method (2D only, so not used here).
- **Kobak, D., Linderman, G., Steinerberger, S., Kluger, Y., & Berens, P. (2019).** Heavy-tailed
  kernels reveal a finer cluster structure in t-SNE visualisations. *Proc. ECML PKDD*. The
  degrees of freedom (`dof`) option: below 1, finer islands.
- **Kobak, D., & Berens, P. (2019).** The art of using t-SNE for single-cell transcriptomics.
  *Nature Communications*, 10. Practical choices: PCA initialisation, exaggeration, perplexity.
- **Kobak, D., & Linderman, G. C. (2021).** Initialization is critical for preserving global data
  structure in both t-SNE and UMAP. *Nature Biotechnology*, 39. Why the layouts start from PCA.
- **Böhm, J. N., Berens, P., & Kobak, D. (2022).** Attraction–repulsion spectrum in neighbor
  embeddings. *Journal of Machine Learning Research*, 23(95). t-SNE's exaggeration moves it
  towards UMAP-like pictures (the exaggeration option).
- **Poličar, P. G., Stražar, M., & Zupan, B. (2024).** openTSNE: a modular Python library for t-SNE
  dimensionality reduction and embedding. *Journal of Statistical Software*, 109(3).
- **Wattenberg, M., Viégas, F., & Johnson, I. (2016).** How to use t-SNE effectively. *Distill*,
  <https://distill.pub/2016/misread-tsne/>. Interactive examples of what cluster sizes and
  distances in a t-SNE picture do and do not mean.
- **Coenen, A., & Pearce, A.** Understanding UMAP. Google PAIR,
  <https://pair-code.github.io/understanding-umap/>. The same for UMAP, compared with t-SNE.

## 12. How far to trust a layout

How it works: [3D layouts](how-it-works/spaces.md#3d-layouts) (neighbours kept, ρ, ρ far).

- **Venna, J., & Kaski, S. (2001).** Neighborhood preservation in nonlinear projection methods: an
  experimental study. *Proc. ICANN*. Trustworthiness and continuity.
- **Venna, J., Peltonen, J., Nybo, K., Aidos, H., & Kaski, S. (2010).** Information retrieval
  perspective to nonlinear dimensionality reduction for data visualization. *Journal of Machine
  Learning Research*, 11. A layout's neighbours as retrieval: how many true neighbours are kept.
- **Lee, J. A., & Verleysen, M. (2009).** Quality assessment of dimensionality reduction:
  rank-based criteria. *Neurocomputing*, 72. Neighbour-rank measures, of which "neighbours kept"
  is the simplest.
- **Spearman, C. (1904).** The proof and measurement of association between two things. *American
  Journal of Psychology*, 15(1). The rank correlation ρ between distances in the space and in
  the layout.
- **Espadoto, M., Martins, R. M., Kerren, A., Hirata, N. S. T., & Telea, A. C. (2021).** Toward a
  quantitative survey of dimension reduction techniques. *IEEE Transactions on Visualization and
  Computer Graphics*, 27(3). Many layout methods compared with these measures.

## 13. Songs as points: maps of a music library

How it works: [Songs as points](how-it-works/songs-as-points.md) (and its
[neighbour layouts](how-it-works/songs-as-points.md#neighbour-layouts): the methods of section 11)
and [Song statistics](how-it-works/song-statistics.md).

- **Logan, B., & Salomon, A. (2001).** A music similarity function based on signal analysis.
  *Proc. IEEE ICME*. Songs summarised by their frame distributions and compared.
- **Pampalk, E. (2001).** *Islands of Music: Analysis, Organization, and Visualization of Music
  Archives*. Master's thesis, Vienna University of Technology. An early map of a music library
  in which songs that sound alike lie together.
- **Pampalk, E. (2006).** *Computational Models of Music Similarity and their Application in Music
  Information Retrieval*. PhD thesis, Vienna University of Technology. Which summaries of a song
  make similarity work, with evaluations.
- **McDonald, G.** *Every Noise at Once*, <https://everynoise.com/>. A large map of music genres
  placed by sound, in the same spirit as the Map.
- **Schönemann, P. H. (1966).** A generalized solution of the orthogonal Procrustes problem.
  *Psychometrika*, 31(1). The rotation that brings one configuration closest to another, by a
  singular value decomposition: how a neighbour layout of the songs is turned onto the PCA map.
- **Gower, J. C., & Dijksterhuis, G. B. (2004).** *Procrustes Problems*. Oxford University Press.
  Procrustes analysis with scaling and reflections, and its uses for comparing configurations.
- **Kruskal, J. B. (1964).** Multidimensional scaling by optimizing goodness of fit to a nonmetric
  hypothesis. *Psychometrika*, 29(1). Stress, the objective of multidimensional scaling.
- **Borg, I., & Groenen, P. J. F. (2005).** *Modern Multidimensional Scaling: Theory and
  Applications* (2nd ed.). Springer. Metric MDS and SMACOF, compared for the Map with PCA (no gain).
- **Fisher, R. A. (1925).** *Statistical Methods for Research Workers*. Oliver and Boyd. The
  correlation ratio $`\eta`$ and the analysis of variance: the share of a statistic's spread that
  lies between artists, which decided what the Statistics panel shows.
- **Kruskal, W. H., & Wallis, W. A. (1952).** Use of ranks in one-criterion variance analysis.
  *Journal of the American Statistical Association*, 47(260). The analysis of variance on ranks;
  $`\eta^2`$ on ranks is their statistic over $`n - 1`$.
- **Tukey, J. W. (1977).** *Exploratory Data Analysis*. Addison-Wesley. The box plot, drawn per
  group in the Statistics panel (with percentile whiskers).

## 14. Shadow voice and walks: playing pieces of other songs

How it works: [The shadow voice](how-it-works/shadow-voice.md), [Walks](how-it-works/walks.md), [Walks that mix parts](how-it-works/mixed-walks.md), [Shaping a walk](how-it-works/shaping-walks.md).

- **Schwarz, D. (2006).** Concatenative sound synthesis: the early years. *Journal of New Music
  Research*, 35(1).
- **Schwarz, D. (2007).** Corpus-based concatenative synthesis. *IEEE Signal Processing
  Magazine*, 24(2). Assembling new sound from units of a corpus chosen by their descriptors
  (target closeness) and how well they join (concatenation cost). These are the shadow's
  closeness and join and the walks' look-ahead and look-back.
- **Zils, A., & Pachet, F. (2001).** Musical mosaicing. *Proc. DAFx*. Rebuilding a target song
  from pieces of other recordings, as the shadow voice does.
- **Jehan, T. (2005).** *Creating Music by Listening*. PhD thesis, MIT Media Lab. Beat-synchronous
  segments, similarity between them, and music resynthesised from them.
- **Lamere, P. (2012).** *The Infinite Jukebox*. Music Machinery blog,
  <https://musicmachinery.com/>. Endless play of one song, jumping between beats that sound
  alike, a one-song ancestor of the endless walk.
- **Lowerre, B. T. (1976).** *The HARPY Speech Recognition System*. PhD thesis, Carnegie Mellon
  University. Beam search: of the partial paths, only the few best are carried on at each step, as
  walks [planning ahead](how-it-works/walks.md#planning-ahead) carry on their best routes and
  journeys theirs.
- **Mayne, D. Q., Rawlings, J. B., Rao, C. V., & Scokaert, P. O. M. (2000).** Constrained model
  predictive control: stability and optimality. *Automatica*, 36(6). The receding horizon: a plan
  over several steps is made, only its first step taken, and the plan made again from there, as a
  walk planning ahead plays the first piece of its best route.
- **Pollack, M. (1960).** The maximum capacity through a network. *Operations Research*, 8(5).
  The widest (bottleneck) path: the route whose worst step is best, as in the walk map's
  "best worst junction" to a goal.
- **Flanagan, J. L., & Golden, R. M. (1966).** Phase vocoder. *Bell System Technical Journal*,
  45(9).
- **Laroche, J., & Dolson, M. (1999).** Improved phase vocoder time-scale modification of audio.
  *IEEE Transactions on Speech and Audio Processing*, 7(3). The phase-vocoder time-stretching
  (`librosa.effects.time_stretch`) that brings pieces to a walk's tempo, pitch kept.
- **Puckette, M. (1995).** Phase-locked vocoder. *Proceedings of the IEEE Workshop on Applications
  of Signal Processing to Audio and Acoustics (WASPAA 1995)*. The phases carried on from what was
  written last and from the source one step earlier, as `lay.py` lays parts on a steady beat.
- **Driedger, J., & Müller, M. (2016).** A review of time-scale modification of music signals.
  *Applied Sciences*, 6(2). The trade-offs of time-stretching (phasiness, smeared drums), and so
  of song walks' tempos per part.

**Song walks** (How it works: [Walks](how-it-works/walks.md), `song.py`): a form whose parts
come back, a palette of a song's few sounds, and the percussion kept across jumps (*Present*'s
weight on the percussion block).

- **McFee & Ellis (2014)**, *Analyzing song structure with spectral clustering*, above in
  [§6](#6-beats-self-similarity-sections): the starting song's own form (*From the start's song*), until M40.
- **Shannon, C. E. (1948).** A mathematical theory of communication. *Bell System Technical
  Journal*, 27. Entropy: the "sounds used" of a song or a part is 2 to the entropy of its states,
  the number of equally used states that would be as varied.
- **Schwarz (2007)** and **Jehan (2005)**, above: target and concatenation costs, here the jump's
  closeness and join, measured on the blocks a walk weights; the palette, the quiet landings and the
  returns are further costs of the same
  kind.

**Walks that mix parts** (How it works: [Walks that mix parts](how-it-works/mixed-walks.md), `parts_walk.py`, `analysis/note_fit.py`, `lay.py`):

- **Davies, M. E. P., Hamel, P., Yoshii, K., & Goto, M. (2014).** AutoMashUpper: automatic creation of multi-song music mashups. *IEEE/ACM Transactions on Audio, Speech, and
  Language Processing*, 22(12). Songs to combine found by their rhythm, their harmony in any key and their loudness.
- **Huang, J., Wang, J.-C., Smith, J. B. L., Song, X., & Wang, Y. (2021).** Modeling the compatibility of stem tracks to generate music mashups. *Proc. AAAI*, 35(1). A network that learns
  from separated parts which go together; here chords, notes, levels, groove and likeness of sound decide.
- **Flanagan & Golden (1966); Puckette (1995); Laroche & Dolson (1999)**, above: the phase vocoder that puts every beat in its place.
- **Mauch et al. (2009)** (§6): the published chords behind the chances by which two passages are compared.

**Shaping a walk** (How it works: [Shaping a walk](how-it-works/shaping-walks.md), `wishes.py`, `parts_wishes.py`, `wished_chords.py`, `sections.py`, `analysis/alike.py`, `like_song.py`, `who_can.py`, `analysis/chord_habits.py`):

- **Zils & Pachet (2001)**, above: pieces of recordings chosen by what they should be and by how they join. A walk like a song does this with the song's chords, loudness and rests, and not with its sound.
- **Dice, L. R. (1945).** Measures of the amount of ecologic association between species. *Ecology*, 26(3), 297–302. Twice what two sets share over what each has: how much of its notes a section that comes back has in common with its first time.
- **de Clercq, T., & Temperley, D. (2011).** A corpus analysis of rock harmony. *Popular Music*, 30(1), 47–70. doi:10.1017/S026114301000067X. Which chord follows which in 100 songs, told in C: more of the ways to C come from F than from any other chord. In our own counts F leads to C nearly as readily as G does.

## 15. Portraits: songs as pictures

How it works: [Portraits](how-it-works/portraits.md)

- **Bertin, J. (1967).** *Sémiologie graphique*. Gauthier-Villars. English: *Semiology of Graphics*
  (1983), University of Wisconsin Press. The visual variables (position, size, value, colour…) and
  which kind of data each suits: why a portrait gives each measure its own channel.
- **Ware, C. (2012).** *Information Visualization: Perception for Design* (3rd ed.). Morgan
  Kaufmann. How colour and size are perceived, and why hue suits a circular quantity (the key) and
  lightness an ordered one (brightness).
- **Marks, L. E. (1974).** On associations of light and sound: the mediation of brightness, pitch,
  and loudness. *American Journal of Psychology*, 87(1–2). People match bright sounds with light
  colours: the portrait's lightness is the sound's brightness.
- **Tufte, E. R. (1990).** *Envisioning Information*. Graphics Press. Small multiples: many small,
  consistent pictures compared at a glance, the idea of the herbarium, of the tapestry's measures
  side by side and of [songs side by side](how-it-works/portraits.md#songs-side-by-side).
- **Gleicher, M., Albers, D., Walker, R., Jusufi, I., Hansen, C. D., & Roberts, J. C. (2011).** Visual comparison for
  information visualization. *Information Visualization*, 10(4), 289–309. doi:10.1177/1473871611416549. The three ways to compare in a picture: beside each
  other, one over the other, or the difference itself; *Side by side* is the first, *Compare two songs* the third.
- **Wattenberg, M. (2002).** Arc diagrams: visualizing structure in strings. *Proc. IEEE Symposium
  on Information Visualization*. *The Shape of Song*: repeats drawn as arcs, the precedent for the
  portrait's chords.
- **London, J. (2012).** *Hearing in Time: Psychological Aspects of Musical Meter* (2nd ed.). Oxford
  University Press. Metre felt as a cycle that comes round again, drawn as a circle: why a rhythm
  wheel folds a song on a group of beats.
- **Toussaint, G. T. (2013).** *The Geometry of Musical Rhythm: What Makes a "Good" Rhythm Good?*
  CRC Press. Rhythms as necklaces on a circle, whose shape is the rhythm: the wheel's angle, the
  groove signature, and the rings of the [band wheel](how-it-works/portraits.md#the-band-wheel).
- **Smith, N. J., & van der Walt, S. (2015).** A better default colormap for Matplotlib. *SciPy
  2015*. The design of viridis and its siblings, inferno among them: colour maps whose lightness
  rises evenly, so that equal steps of a value look equal, also in grey; the wheel's strengths and
  the tapestry's values.
- **CIE (1976).** CIE 1976 L\*a\*b\* colour space (now ISO/CIE 11664-4:2019). A colour space in which
  distances roughly match perceived differences: the tapestry's palette by sound places the states'
  colours in it, and the spike measured colour differences ΔE there.
- **Ottosson, B. (2020).** A perceptual color space for image processing. <https://bottosson.github.io/posts/oklab/>. OKLab, and its form by lightness, chroma
  and hue (OKLCH), in which colours of one lightness look equally light: the four lanes of a portrait, and the space in which the colours of the instruments were chosen.
- **Harte, Sandler & Gasser (2006); Quinn (2006)** (§5): the circle of fifths as one component of the
  pitch classes, the key path's circle.
- **Byron, L., & Wattenberg, M. (2008).** Stacked graphs – geometry & aesthetics. *IEEE Transactions on Visualization and
  Computer Graphics*, 14(6). <https://doi.org/10.1109/TVCG.2008.166>. The streamgraph, first made for a person's listening history: the
  [river](how-it-works/parts.md#the-river-of-the-band) of a band, and the two sides of [question and answer](how-it-works/parts.md#question-and-answer).
- **Malinowski, S. (1990).** *Music Animation Machine: First Demonstration Reel, Viewer's Guide*. <http://www.musanim.com/pdf/ViewersGuideMAM1990.pdf>.
  Scores for those who read none: bars of colour that go by as they sound, a colour for each instrument. The
  [painted score](how-it-works/parts.md#the-painted-score).
- **Machado, G. M., Oliveira, M. M., & Fernandes, L. A. F. (2009).** A physiologically-based model for simulation of color vision
  deficiency. *IEEE Transactions on Visualization and Computer Graphics*, 15(6). <https://doi.org/10.1109/TVCG.2009.113>. What
  colour-blind eyes see: used to choose [a colour for each instrument](how-it-works/instruments.md#a-colour-for-each).

## 16. Separating a song into parts

How it works: [A song in four parts](how-it-works/parts.md), `parts/`, `features/part_notes.py`, `features/hits.py`, `analysis/parts.py`, `analysis/river.py`, `analysis/harmony.py`.

- **Tong, W., Zhu, J., Chen, J., Kang, S., Jiang, T., Li, Y., Wu, Z., & Meng, H. (2024).** SCNet: sparse compression network for music source separation. *Proc. ICASSP*.
  <https://arxiv.org/abs/2401.13276>. The network, with the code and weights of its author, <https://github.com/starrytong/SCNet> (MIT licence).
- **Rafii et al. (2017)**, above: the songs it learnt from, and the 50 it was judged on here.
- **Le Roux, J., Wisdom, S., Erdogan, H., & Hershey, J. R. (2019).** SDR – half-baked or well done? *Proc. ICASSP*. <https://arxiv.org/abs/1811.02508>. The
  scale-invariant score.
- **Défossez, A. (2021).** Hybrid spectrogram and waveform source separation. *Proc. ISMIR 2021 Workshop on Music Source Separation*. <https://arxiv.org/abs/2111.03600>. Demucs, the network it was compared with.

**The instruments, and who leads**. How it works: [The instruments of a song](how-it-works/instruments.md), `parts/pair.py`, `parts/instruments.py`, `parts/mega_model.py`, `analysis/lead.py`; spiked in [New ideas §13.13](new-ideas/instruments.md#1313-spike-more-instruments-better-separated):

- **Lu, W.-T., Wang, J.-C., Kong, Q., & Hung, Y.-N. (2023).** Music source separation with band-split RoPE transformer. <https://arxiv.org/abs/2309.02612>. BS-RoFormer, the kind of network the second one is.
- **Solovyev, R., Stempkovskiy, A., & Habruseva, T. (2023).** Benchmarks and leaderboards for sound demixing tasks. <https://arxiv.org/abs/2305.07489>. Its repository, <https://github.com/ZFTurbo/Music-Source-Separation-Training>, has the code and the weights of MVSep Mega 53 (MIT licence).
- **Vaswani et al. (2017)**, below: the transformer.
- **Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021).** RoFormer: enhanced transformer with rotary position embedding. <https://arxiv.org/abs/2104.09864>. Places as angles, so that only distances count.
- **Manilow, E., Wichern, G., Seetharaman, P., & Le Roux, J. (2019).** Cutting music source separation some Slakh: a dataset to study the impact of training data quality and quantity. *Proc. WASPAA*. BabySlakh, 20 songs whose every instrument is known, is a part of it: the starts of the notes, the lines and the chords of the painted score were judged on it too.
- **Cella, C. E., Ghisi, D., Lostanlen, V., Lévy, F., Fineberg, J., & Maresz, Y. (2020).** OrchideaSOL: a dataset of extended instrumental techniques for computer-aided orchestration. *Proc. ICMC*. <https://arxiv.org/abs/2007.00763>. TinySOL, the real single notes of the trios, is a part of it.
- **McFadden (1974)** (§4); **Viterbi (1967)** (§9): the weights of the clues, and the path of the leaders.
- **Eremenko et al. (2018)**, below: who plays each section of the jazz recordings.
- **Pfleiderer, M., Frieler, K., Abeßer, J., Zaddach, W.-G., & Burkhart, B. (Eds.) (2017).** *Inside the Jazzomat: New Perspectives for Jazz Research*. Schott Campus. The Weimar Jazz Database, <https://jazzomat.hfm-weimar.de>: solos written down note by note, by which also the notes at quarters of a beat were chosen.

**The notes of the parts**. How it works: [The notes of the parts](how-it-works/notes.md), `notes/`, `analysis/top_line.py`; spiked in [New ideas §13.21](new-ideas/instruments.md#1321-spike-notes-from-a-network-and-the-note-under-a-chord):

- **Mills, N. (2026).** Dettato: multi-instrument audio-to-MIDI transcription. <https://github.com/kobimusic/dettato>, weights <https://huggingface.co/kobimusic/dettato> (both under Apache 2.0). The network, of which only the part that finds the notes is used.
- **Vaswani et al. (2017)**, below; **Su et al. (2021)**, above: the attention in it, and its places as angles.
- **Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014).** Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proc. EMNLP*. <https://arxiv.org/abs/1406.1078>. The GRU, the memory that walks along each key.
- **Goto, M., Hashiguchi, H., Nishimura, T., & Oka, R. (2002).** RWC Music Database: popular, classical, and jazz music databases. *Proc. ISMIR*. Its 100 pop songs, whose notes are written down: the notes, the tunes and the band wheels were judged on them. Audio <https://zenodo.org/records/18656623>, notes <https://github.com/rwc-music/rwc-annotations> (CC BY-NC 4.0).
- **Bittner, R., Pasalo, K., Bosch, J. J., Meseguer-Brocal, G., & Rubinstein, D. (2021).** vocadito: a dataset of solo vocals with f0, note, and lyric annotations. <https://arxiv.org/abs/2110.05580>. Singers alone, each written down by two people.
- **Manilow et al. (2019)**, above, and **Pfleiderer et al. (2017)**, above: strings and winds, and jazz solos.
- **Ou, L., Martel, H., Hennessy-Priest, J., & Cho, T. (2026).** Harmonica: accurate and lightweight instrument-agnostic music transcription. <https://arxiv.org/abs/2609.04640>. The much smaller network that was tried too, by the weights of <https://github.com/z-huang/harmonica>.

**A mix of the parts**. How it works: [A mix of a song's parts](how-it-works/mixing.md), `mix.py`; spiked in [New ideas §13.20](new-ideas/instruments.md#1320-spike-a-mixer-in-the-player):

- **Hämäläinen, P. (2002).** Smoothing of the control signal without clipped output in digital peak limiters. *Proc. DAFx*. <https://www.dafx.de/papers/DAFX02_Hamalainen_smoothing_peak_limiters.pdf>. A limiter whose gain is smooth and still low enough at every peak, by an order-statistics filter where it looks for the peaks.

**The tune, the bass note and the chords read from the parts**:

- **Mauch, M., & Dixon, S. (2014).** pYIN: a fundamental frequency estimator using probabilistic threshold distributions. *Proc. ICASSP*. The tracker for one voice alone, run on the true voices and basses to have something to fit and judge the lines by.
- **McFadden (1974)** (§4): the regression that weighs the clues of the lines, and of the chords.
- **Fujishima (1999)** (§5): chords read from the strengths of the twelve pitch classes.
- **Mauch et al. (2009)** (§6): the published chords of the Beatles and Queen the reader was fitted to.
- **Rabiner (1989); Viterbi (1967)** (§9): how sure each chord is, by the forward–backward algorithm, and the path through the beats.
- **Ottosson (2020)** (§15): one lightness for all major chords and another for all minor ones.

**Chords heard by networks**. How it works: [Chords](how-it-works/chords.md), `chords/`, `analysis/harmony.py`; spiked in [New ideas §13.11](new-ideas/instruments.md#1311-spike-more-kinds-of-chords):

- **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** Attention is all you need. *Proc. NeurIPS*. <https://arxiv.org/abs/1706.03762>. The transformer, which both networks are.
- **Park, J., Choi, K., Jeon, S., Kim, D., & Park, J. (2019).** A bi-directional transformer for musical chord recognition. *Proc. ISMIR*. <https://arxiv.org/abs/1907.02698>. BTC, the smaller of the two networks.
- **Phan, N., Jin, R., Liu, G., & Dong, X. (2026).** Enhancing automatic chord recognition via pseudo-labeling and knowledge distillation. <https://arxiv.org/abs/2602.19778>. ChordMini, whose weights of BTC are the ones used (MIT licence).
- **Tsumugi-Chords (2026)**, <https://huggingface.co/anime-song/Tsumugi-Chords>. The larger network, and the only one that tells the note under a chord: weights for non-commercial use (CC BY-NC 4.0), code under the MIT licence.
- **Eremenko, V., Demirel, E., Bozkurt, B., & Serra, X. (2018).** Audio-aligned jazz harmony dataset for automatic chord transcription and corpus-based research. *Proc. ISMIR*. JAAH: the jazz recordings the chords were judged on.
- **Burgoyne, J. A., Wild, J., & Fujinaga, I. (2011).** An expert ground truth set for audio chord recognition and music analysis. *Proc. ISMIR*. The Billboard set.
- **Mauch et al. (2009)** (§6): the published chords of the Beatles and Queen.
- **Mauch, M., Noland, K., & Dixon, S. (2009b).** Using musical structure to enhance automatic chord transcription. *Proc. ISMIR*. Chords read from all the repeats of a section at once: the idea behind the help of the song's other rounds.
- **Rabiner (1989); Viterbi (1967)** (§9): the certainty and the path, as for the chords of the parts.

## 17. Software

The libraries 441Hz is built on (see `pyproject.toml`), with the papers to cite them by.

**Estimating times**

- **Amdahl, G. M. (1967).** Validity of the single processor approach to achieving large scale
  computing capabilities. *Proc. AFIPS Spring Joint Computer Conference*, 30. A task's serial part
  limits what more processors gain: how the layouts' times are scaled to a machine's threads
  ([Cost](how-it-works/storage-and-cost.md#cost)).

**Analysis and computation**

- **NumPy**, <https://numpy.org/>. Harris, C. R., et al. (2020). Array programming with NumPy.
  *Nature*, 585.
- **SciPy**, <https://scipy.org/>. Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms
  for scientific computing in Python. *Nature Methods*, 17. Median filters, peaks, sparse graphs,
  hierarchical clustering, Jensen–Shannon distance, Spearman ρ.
- **scikit-learn**, <https://scikit-learn.org/>. Pedregosa, F., et al. (2011). Scikit-learn:
  machine learning in Python. *Journal of Machine Learning Research*, 12. IncrementalPCA,
  MiniBatchKMeans, GaussianMixture, NearestNeighbors.
- **librosa**, <https://github.com/librosa/librosa>. McFee, B., Raffel, C., Liang, D., Ellis,
  D. P. W., McVicar, M., Battenberg, E., & Nieto, O. (2015). librosa: audio and music signal
  analysis in Python. *Proc. 14th Python in Science Conference (SciPy 2015)*. STFT, mel, MFCC,
  VQT, tuning, HPSS, onset strength, beat tracking, DTW, time-stretching.
- **Numba**, <https://numba.pydata.org/>. Lam, S. K., Pitrou, A., & Seibert, S. (2015). Numba: a
  LLVM-based Python JIT compiler. *Proc. 2nd Workshop on the LLVM Compiler Infrastructure in HPC*.
  The sticky HMM's Viterbi and forward–backward kernels.
- **threadpoolctl**, <https://github.com/joblib/threadpoolctl>. Limits BLAS threads while songs
  are analysed in parallel.
- **umap-learn**, <https://github.com/lmcinnes/umap>, with **pynndescent**,
  <https://github.com/lmcinnes/pynndescent>. UMAP and densMAP.
- **PaCMAP**, <https://github.com/YingfanWang/PaCMAP>.
- **openTSNE**, <https://github.com/pavlin-policar/openTSNE>.
- **Faiss**, <https://github.com/facebookresearch/faiss>.

- **ONNX Runtime**, <https://onnxruntime.ai/>, and **PyTorch**, <https://pytorch.org/>. Both optional: they run the network that separates songs into parts, on the processor and on a
  graphics card; PyTorch also those for the instruments, their notes and the chords.
- **soxr**, <https://github.com/dofuuz/python-soxr>. Brings a part in tune before its notes are read, by playing it a little faster or slower.

**Audio and files**

- **FFmpeg**, <https://ffmpeg.org/>. Decoding.
- **python-soundfile**, <https://github.com/bastibe/python-soundfile>, on **libsndfile**,
  <https://libsndfile.github.io/libsndfile/>. Decoding when ffmpeg is missing, and writing WAV exports.
- **Mutagen**, <https://github.com/quodlibet/mutagen>. Reading tags (artist, album, genre,
  year).

**Interface**

- **Qt for Python (PySide6)**, <https://doc.qt.io/qtforpython-6/>. The window, panels and
  audio output (Qt Multimedia).
- **Qt Advanced Docking System**, <https://github.com/githubuser0xFFFF/Qt-Advanced-Docking-System>,
  and its Python binding **PySide6-QtAds**, <https://github.com/mborgerson/pyside6_qtads>. The
  dockable, tabbed panels.
- **pyqtgraph**, <https://www.pyqtgraph.org/>. 2D plots: timelines, matrices, the Map.
- **pygfx**, <https://github.com/pygfx/pygfx>, on **wgpu-py**, <https://github.com/pygfx/wgpu-py>
  (the WebGPU API, <https://www.w3.org/TR/webgpu/>, over Vulkan, Metal, Direct3D 12 or OpenGL),
  with **rendercanvas**, <https://github.com/pygfx/rendercanvas>. The 3D views.
- **pytest**, <https://pytest.org/>, with **pytest-xdist**, <https://github.com/pytest-dev/pytest-xdist>. The tests, in parallel.
- **Hypothesis**, <https://hypothesis.readthedocs.io/>. Makes up the examples for tests that state a rule.
- **Ruff**, <https://docs.astral.sh/ruff/>. The linter.
- **ty**, <https://docs.astral.sh/ty/>. Checks names and types without running the program.

## 18. Testing

[Testing](gui-plan/testing.md).

- **DeMillo, R. A., Lipton, R. J., & Sayward, F. G. (1978).** Hints on test data selection: help for the practicing programmer.
  *Computer*, 11(4), 34–41. <https://doi.org/10.1109/C-M.1978.218136>. Tests judged by whether they notice small planted mistakes.
- **MacIver, D. R., Hatfield-Dodds, Z., & many other contributors (2019).** Hypothesis: a new approach to property-based testing. *Journal of
  Open Source Software*, 4(43), 1891. <https://doi.org/10.21105/joss.01891>. Rules tried on made-up examples, and the simplest one that
  breaks them.
