[How it works](index.md) › Song statistics

# Song statistics

The other pages place a song in time (its timelines and parts), as a point (the Map) or beat by
beat (the meters). None of them answers questions about a **selection in numbers**: how many of its
songs are in G, how often they change key, how long their sections are, how steady their tempo is,
and how the selection differs from the whole library. Such questions came up again and again while
the walks learnt to hold their key ([Walks](walks.md#holding-the-key)), each answered by a table in
a scratch script. Some answers are worth having at hand (Bob Dylan holds his home key on 73 % of his
clear beats, Queen on 48 %), and so is sorting a selection by any of them. The **Statistics** panel
gives every song of a space 39 numbers and its home key, and shows them as a table, distributions,
groups, the home keys on the circle of fifths, the sections pooled and a profile of what sets the
selection apart; the Map can place songs by them.

`analysis/song_stats.py` computes the statistics from what a space already stores per beat, and
reads four (the bass amount, the tune's pitch and the two smoothnesses) from the [song summaries](songs-as-points.md#summaries),
and ten from the songs' separated parts, where there are any, so no song is analysed again and nothing new is stored; `gui/stats_panel.py` shows them (the
[Statistics panel](../user-guide/statistics.md)), and the Map reads them as a perspective item and
as axes ([below](#in-the-map)). Silent beats are left out throughout. Let song $`s`$ have the audible
beats $`t = 1, \dots, n_s`$ with durations $`\tau_t`$ and $`M_s = \sum_t \tau_t / 60`$ its length in
minutes.

## The statistics

The statistics come in nine groups, *Key*, *Sections*, *Recurrence*, *Tempo*, *Sound*, *Harmony*, *Tune*,
*Parts* and *Song* (the last five described together below), and each column header in the panel repeats
its definition.

### Key

From the key track of [Holding the key](walks.md#holding-the-key) (`analysis/keys.py`): each beat's
place $`k_t`$ on the circle of fifths (a major key with its relative minor, $`0`$ for C, $`1`$ for
G, …) and its clarity $`c_t`$; a beat is **clear** when $`c_t \ge 0.5`$. Let $`C_s`$ be the clear
beats of song $`s`$ and $`N_j = |\{t \in C_s : k_t = j\}|`$ the clear beats at place $`j`$.

- **Clear beats**: $`|C_s| / n_s`$, the share of the song where a key can be heard at all (drums,
  noise and chromatic runs are not clear).
- **Home key**: the most common clear place, $`h_s = \arg\max_j N_j`$, shown as *G major / E
  minor*; and the **home share** $`N_{h_s} / |C_s|`$.
- **Places used**: the places with at least **10 %** of the clear beats,
  $`|\{j : N_j \ge 0.1\, |C_s|\}|`$.
- **Key changes** a minute: the changes of place along a **section-scale** key track, divided by
  $`M_s`$. The beat-level track changes about 27 times a song, much of it chord motion between
  neighbouring places; the section-scale track is the same hidden Markov model with its evidence
  averaged over **32** beats instead of 8 and its clarity read on **32** instead of 16
  (`keys.SECTION_BEATS`), so that chords do not count as key changes.
- **Hold**: the median of the beats' holds $`h_t`$ (the beats before the key moves more than a step
  round the circle, at most **64**; [Holds](walks.md#holding-the-key)).
- **Major lean**: whether the song's notes sound major or minor. A place does not tell (G major and
  E minor share it), so the song's mean pitch-class shares over its clear beats,
  $`\bar{\mathbf{p}} = \frac{1}{|C_s|}\sum_{t \in C_s} \mathbf{p}_t`$, are compared with the
  Krumhansl–Kessler profiles (Krumhansl & Kessler 1982) of the home's major key and its relative
  minor:

```math
\lambda_s = \rho\bigl(\bar{\mathbf{p}}, \mathbf{a}^{(7h_s)}\bigr) - \rho\bigl(\bar{\mathbf{p}}, \mathbf{b}^{(7h_s - 3)}\bigr),
```

with $`\mathbf{a}`$, $`\mathbf{b}`$, the turned profiles and Pearson's $`\rho`$ as in
[Holding the key](walks.md#holding-the-key). Above 0 the song leans major, below 0 minor. On the
library The Who (+0.35) and The Doors (+0.30) lean furthest towards major, Summoning (−0.28) and
Goldfrapp (−0.26) towards minor (artists' medians).

A song with fewer than **16** clear beats, or a space without pitch classes, has no key statistics:
2 % of the library's songs.

### Sections

From the parts of each song's form (`Embedding.parts`, A B A C…, the same in every space;
[Labelled structure](inside-one-song.md#labelled-structure)). A **section** is a run of beats with
one label.

- **Sections**: how many the song has.
- **Section length**: their median length in beats (the seconds were measured too, and are
  redundant: Spearman ρ 0.95 with the beats).
- **Parts a minute**, **repetition** and **sounds used**: the three
  [form measures](inside-one-song.md#form-measures) (`Embedding.form`).

### Recurrence

From the song's [recurrence plot](inside-one-song.md#recurrence-plots) in the space: its audible
beats, a threshold of its own at which 5 % of the pairs of beats recur, pairs closer than 4 beats
left out, and lines of at least 4 beats (`analysis/recurrence.py`). A song needs 64 to 5 000
audible beats for these three.

- **Repeats**: REP, the share of the recurrences on diagonal lines that are not also on a vertical
  or horizontal line: passages that come back as passages, such as loops and riffs, not counting
  held sounds.
- **Stays**: LAM, the share of the recurrences on vertical lines: staying in one sound, such as held
  chords and drones, relative to the song's own range of sounds.
- **Repeat length**: $`L`$, the mean length of the diagonal lines in beats, how long a repeat runs
  before it parts. A rough figure: a mean over a song's few long lines (the two halves of a song
  agree on it at ρ 0.31–0.43).

*Repetition* counts both repeats and stays: on ranks it follows *Repeats* and *Stays* with weights of
one sign (0.69 and 0.39, $`R^2`$ 0.53, on the reference library; 0.85 and 0.51, $`R^2`$ 0.55, on the
development PC's), which tell them apart. On the reference library (*all*) *Repeats* is 0.02 /
0.05 / 0.12 (10th / median / 90th percentile), *Stays* 0.05 / 0.19 / 0.39 and *Repeat length* 4.7 /
5.4 / 6.9 beats; *Repeats* and *Stays* correlate at ρ −0.19, *Repeats* is most like *repetition*
(0.62) and *Stays* like *harmonic change* (0.56). Like the sections, they follow the panel's
**Space**: in *harmony*, *Repeats* finds chord loops and *Stays* held harmony; in *percussion*, groove
loops ([On the library](inside-one-song.md#on-the-library)).

These read the whole sound. Two more ask who repeats it, of the songs [separated into parts](parts.md) (the others have no value), and are the same in every space:

- **Tune comes back**: of the passages of 8 beats that whoever [leads](instruments.md#who-leads) plays, the share that is played again elsewhere in the song, by the same or by another, in any octave ([how it is measured](inside-one-song.md#what-comes-back-of-each-part)). It is high where verses and choruses return, and low where the tune is improvised or goes on changing. The song must be separated into its
  [instruments](instruments.md) too.
- **Bass comes back**: the same of the bass, near 100 % for a riff.

A song needs **48** whole passages for either. In the library on the development PC the tune has a value in 676 of 680 songs, 7 / 39 / 78 % (10th / median / 90th percentile), and the bass in 551, 33 / 83 / 99 %. In jazz records whose sections were marked by people, 36 % of the tune comes back in the themes and 8 % in the solos. Charlie Parker's *Embraceable You*, one long solo, is among the
lowest, and Talking Heads' *Once in a Lifetime*, on a single bass line, among the highest of the bass. They say something else than the three above: their rank correlation with *Repeats* is 0.49 and 0.65, and with each other 0.44.

### Tempo

From the durations $`\tau_t`$ of the audible beats on clear onsets (the beat tracker's; it may find
double or half the felt tempo, which shows here as it does everywhere).

- **Tempo**: $`60 / \tilde\tau`$ BPM, with $`\tilde\tau`$ the median beat duration.
- **Unsteadiness**: the interquartile range of the beat durations over their median,
  $`(\tau_{(75)} - \tau_{(25)}) / \tilde\tau`$; 0 for a steady beat.
- **Drift**: how the tempo changes over the song. A straight line fitted by least squares to the
  logarithm of the beat duration against time in minutes, $`\log \tau_t \approx \alpha + \gamma\, m_t`$
  (with $`m_t`$ the beat's start in minutes, for songs with at least 32 such beats), gives the
  change of the beat duration by a factor $`e^{\gamma}`$ a minute; the drift is the change of
  tempo, as a percentage a minute,

```math
\delta_s = -100\,\bigl(e^{\gamma} - 1\bigr),
```

positive when the song speeds up. A logarithm makes a speeding up and a slowing down by the same
ratio count alike, whatever the tempo.

The lead-in before the first clear beat and the beats of a fade or a held ending are left out, because
there the tracker carries the tempo on instead of hearing it ([Segments](analysis.md#segments)). A
line fitted by least squares follows its ends closely: with those beats in it, the drift of 35 of the
535 songs moves by more than 0.5 % a minute, by up to 3.8, and that of 47 changes sign.

Since the beats follow a tempo that may change, *Drift* sees changes it used to miss: its 10th and 90th
percentiles are −1.3 and +1.8 % a minute, where one tempo a song gave −0.7 and +1.1. The median
unsteadiness is 5 % either way.

Beats placed at their hits ([Segments](analysis.md#segments)) make *Unsteadiness* a measure of playing.
On whole frames it could only take a few values (0, 3, 5 %…); now, on every fifth song of the
library, it runs from 2.6 to 9.2 % (10th and 90th percentiles), lowest for machines (Goldfrapp's *You
Never Know*, 0.4 %) and high where the pulse is free (Art Tatum's *Kerry Dance*, 12 %) or the metre
changes (Meshuggah's *Transfixion*, 30 %).

#### Jitter

*Unsteadiness* mixes two things a listener tells apart: the tempo's changes, which are slow, and each beat
falling a little early or late, which is quick. A tight band that changes tempo and a loose one that keeps
it can have the same value. **Jitter** is the second alone (`analysis/timing.py`): how far a beat falls from
where the beats round it say it was due.

Take beat $`b`$, starting at $`t_b`$, and the $`n`$ beats at clear hits
([Segments](analysis.md#segments)) among the four before it and the four after it, at offsets
$`x_j \in \{-4, \dots, 4\} \setminus \{0\}`$ beats and times $`t_j`$. Over so few beats the tempo is taken as
even, so the times lie near a straight line; the line $`f + s\,x`$ fitted to them by least squares says that
beat $`b`$ was due at $`f`$. Its deviation is

```math
e_b = \frac{t_b - f}{\sqrt{1 + \dfrac{1}{n} + \dfrac{\bar x^2}{\sum_j (x_j - \bar x)^2}}} .
```

The root corrects for the line being fitted to beats that jitter too: if every beat strays independently
with the spread $`\sigma`$, $`t_b - f`$ has the spread $`\sigma`$ times that root, and $`e_b`$ has $`\sigma`$. The
song's jitter is the robust spread of its deviations, in milliseconds,

```math
J_s = 1.4826 \cdot \mathrm{med}_b \, \bigl| e_b - \mathrm{med}_{b'} e_{b'} \bigr| ,
```

which equals the standard deviation for normal deviations and ignores the odd beat placed on a wrong hit.

A beat counts if it lies at a clear hit inside the pulse, with at least two clear beats on each side, and
if all the beat lengths round it are within 25 % of their median: a missed beat or a new tempo is not
jitter. A song needs 40 such beats, and at least half of its beats at clear hits. That leaves 72 of the 535
songs without a value, mostly Purcell, Orff, Holst and Vivaldi, whose soft entries give no moment to
measure.

*On the library*: 5.7 / 12.8 / 24.7 ms (10th / median / 90th percentile). The lowest are machines
(Goldfrapp's *Fly Me Away* 0.9 ms, *Ride a White Horse* 1.1), so the measurement itself adds about a
millisecond at most when the hits are sharp; the highest play freely (Art Tatum's *Kerry Dance* 45). Artists'
medians run from Björk's 5.1 and Goldfrapp's 5.3 through The Beatles' 12.3 and Queen's 13.1 to Art Tatum's
27.7. The two halves of a song agree at ρ 0.87. It correlates with *Unsteadiness* at 0.75, and the songs where
the two part show what each means:

| Song | Jitter | Unsteadiness | |
|---|---|---|---|
| Queen, *Seven Seas of Rhye* | 9.3 ms | 12.3 % | tight, with changes of tempo |
| Miles Davis, *Big Time* | 27.0 ms | 3.7 % | an even tempo, loosely played |

Four beats on either side repeat best between halves (1, 2 and 8 were tried). Milliseconds were kept rather
than a share of the beat, which says more of what *Unsteadiness* already does (ρ 0.83).

Two limits. It describes a whole song: over stretches of 32 beats the even and the odd beats hardly
agree (ρ 0.30), so there is no Timelines track of it. And it is the jitter of the *hits found*: where a
beat's strongest attack is sometimes the kick and sometimes a hand drum beside it, their distance counts.
In *Big Time* a tenth of the beats lie more than a tenth of a beat off, probably on hits of another layer; without
them its jitter would be 23 ms.

The timing of human playing also has a memory, long fluctuations like $`1/f`$ (Hennig et al. 2011), which one
number a song does not describe.

### Sound, harmony, tune and parts

From the per-beat [measures](analysis.md#measures) of the space and its sound states.

- **Loudness**: the median loudness (dB); **dynamic range**: its 90th minus its 10th percentile
  (dB), a robust span that ignores the loudest and quietest tenth.
- **Loudness smoothness**: the short-scale [scaling exponent](analysis.md#scaling-exponents) of the
  loudness (DFA over 0.37–2 s, from the audio at analysis time, read from the summary): how the level
  moves within a bar or two, 0.5 at random from moment to moment, 1 for $`1/f`$ noise, 1.5 in smooth
  swells.
- **Brightness** and **onsets**: the medians of brightness (spectral centroid on a log scale) and
  onset strength; **brightness smoothness**: the scaling exponent of the brightness, as for the
  loudness. The two smoothnesses correlate at ρ 0.68 on the reference library, and do not depend on
  the space.
- **State changes** a minute: changes of [sound state](sound-states.md) between consecutive
  audible beats, divided by $`M_s`$.
- **Harmonic change**: the median of how far the [Tonnetz](analysis.md#the-tonnetz-and-harmonic-change)
  moves from beat to beat.
- **Bass amount**: the share of the song's notes below C3, from its
  [summary](songs-as-points.md#summaries) (a space stores no bass, and the summaries already hold
  it).
- **Tune pitch**: the median pitch of the song's [tune](inside-one-song.md#the-tune), the line of the voice or the
  lead, over the audible beats that have one (at least 20), shown as a note name. It says how
  high a song is sung or played. In a song separated into its instruments it is the line of [whoever leads](instruments.md#the-tune-of-who-leads) at each moment, 0.9 semitones off on average in 20 written-down solos; in the others it is read from the whole mix, by the summary, and is much less sure (2.2). On the reference library Orff's and Purcell's choirs are among the highest.
- **Voice**, **Drums** and **Bass**: the shares of the song in which each of these parts plays, for the songs [separated into parts](parts.md)
  (the others have no value). With $`e_w`$ the mean power of a part over the half second $`w`$ and $`e`$ that of the whole
  song, it plays where $`10 \log_{10}(e_w / e) > -30`$ dB; against the true parts of 50 songs this is right 96–99 % of the time. The voice may also be an
  instrument that leads like one: 65 % of *Burning Down the House*, but also 66 % of Miles Davis's *Catembe*, which is his trumpet. Art Tatum's
  solo piano has 0 % of all three.
- **Winds**, **Guitars**, **Keyboards** and **Strings**: the shares of the song in which these families of instruments play, for the songs separated into their
  [instruments](instruments.md#which-instruments-a-song-has). The powers of a family's instruments are added up and judged as above: *trumpet*, *low brass*, *saxophone* and *woodwinds* are winds; the electric and acoustic guitars and other *plucked strings*, such as a
  harp or a sitar, guitars; *piano*, *organ* and *synthesiser* keyboards; *violins* and *cellos* strings. On 20 songs whose instruments are known this is right in 90 % of the half seconds, for the families that were found.
  One that was not found has 0 %, unless more than 15 % of the song's sound was given to no instrument: it may be in there, and has no value. This concerns 133 of 680 songs, most of all orchestras, whose strings the network hardly knows.
  Bob Dylan's harmonica counts as a wind, and is heard in about half of his songs; the pianist Hiromi has 98 % keyboards and none of the other three.
- **Turns**: the share of the song in which [two sides of the band answer each other](parts.md#question-and-answer), one growing loud where the other falls silent, for the songs separated into parts. The program finds the sides itself, whatever is chosen in Timelines, and where there is nobody to answer, as in a piano solo, the
  value is 0 %. In the library on the development PC it is 0 / 6 / 28 % (10th / median / 90th percentile). Below **10 %** it means nothing, as chance alone brings one song in twenty that far; 255 of the 680 songs have more. Highest are *St. Louis Blues* and *Lost Your Head Blues* (88 % each), and, among the artists with eight songs or more, Simone Kermes's
  arias (32 %), between whose verses the orchestra plays, and Duke Ellington's orchestra (21 %). It says what no other statistic does: its highest rank correlation is 0.25, with *Winds*.
- **Duration**: $`M_s`$, without the silence.

A song needs at least **16** audible beats for any statistic (64 for the recurrence statistics, and
8 s of sound for the smoothnesses).

## Which statistics say what

A statistic can be useful in two ways: to compare selections (if artists differ in it) or to sort
and find songs within one (if songs differ widely in it, artist or not). To tell which, the spike
for this panel measured, on the library on the development PC (535 songs, 302 212 beats), how much
of each statistic's spread the artist explains, as the correlation ratio $`\eta^2`$ (Fisher 1925):
with $`r_i`$ the rank of song $`i`$'s value among all $`n`$ songs, $`\bar r`$ their mean, $`g`$ the
artists with $`n_g`$ songs and mean rank $`\bar r_g`$,

```math
\eta^2 = \frac{\sum_g n_g\, (\bar r_g - \bar r)^2}{\sum_i (r_i - \bar r)^2},
```

the share of the variation of the ranks that lies between artists; on ranks it is the
Kruskal–Wallis statistic divided by $`n - 1`$ (Kruskal & Wallis 1952), and outliers and skewed
statistics do not dominate it. It was computed over the 26 artists with at least 8 songs (519
songs).

| Statistics | Artist $`\eta^2`$ | Use |
|---|---|---|
| loudness, brightness, bass amount, jitter, sounds used, harmonic change, tune comes back, bass comes back | 0.51–0.75 | characterise artists |
| repeats, repetition, onsets, duration, loudness and brightness smoothness, dynamic range, turns, clear beats, stays, repeat length | 0.31–0.47 | both |
| state changes, unsteadiness, hold, sections, parts a minute, drift | 0.18–0.26 | vary from song to song |
| home share, places used, key changes, major lean, tempo, section length | 0.09–0.17 | vary from song to song |

(*Repeats* 0.47, the two smoothnesses 0.40 and 0.38, *Stays* and *Repeat length* 0.31: these five
from M28's second spike on the same songs, at feature version 7, the exponents from the audio.
*Drift* was measured with the first and last segments still in its line, and all three tempo statistics
with one tempo a song. *Jitter* came with M37: 0.55 over its 463 songs, on which *Unsteadiness*, measured
again, has 0.45. The three statistics of sections were measured again with M40's forms, on 542 songs: 0.21, 0.23 and, the length, 0.09. *Tune comes back* and *Bass comes back* came with M49: 0.54 on 560 songs of the 680 that the library has now, and 0.53 on 452. *Turns* came with M51: 0.33 on 564. *Tune pitch* came with M42: 0.51 on the
161 songs of the reference library, where a song's two halves agree on it at ρ 0.69 and the other measures explain little of
it, $`R^2`$ 0.28.)

Sound tells artists apart; key and form vary within an artist's songs, so they are better for
sorting and finding. Artists' medians show the range: Art Tatum uses 4.4 sound states and Queen
20.5; the Pixies' sections last 38 beats and those of Meshuggah and Summoning 64; the dynamic
range of Simone Kermes's Vivaldi is 14.3 dB, that of Summoning 4.1 dB.

Six candidates were dropped. Three were redundant (Spearman $`|\rho| \ge 0.8`$; Spearman 1904):
sound states used against the form measure *sounds used* (ρ 1.00), section length in seconds
against beats (0.95), and the share of clear beats away from home against the home share
(−0.85). Key changes on the beat-level track were dropped for the section-scale ones. Two said
too little with the parts of that time: the number of distinct parts (3 for 80 % of songs; with M40's forms it varies, $`\eta^2`$ 0.19) and the share of sections whose
length is a multiple of 4 beats ($`\eta^2`$ 0.07), which the pooled view below shows instead. M28
judged the recurrence and scaling candidates the same way, and dropped more: DET (it counts held
sounds, and REP does not), the longest diagonal and the entropy of the diagonals ($`L`$ says the
same), the repeat period (a song's halves agree on it for 44 % of the songs) and eight more
scaling exponents (they repeat loudness's and brightness's); see
[New ideas §12.4](../new-ideas/dynamical-systems.md#124-verdicts).

## Sections pooled

Over a selection, single songs matter less than the habits of its sections: whether sections
change key, by how much, and how long they last. `sections(emb, stats, track_id)` gives each
section its place on the section-scale key track (the most common place of its clear beats, if it
has at least **8**) and its signed offset from its song's home,

```math
o = \bigl((k - h_s + 6) \bmod 12\bigr) - 6 \in \{-6, \dots, 5\},
```

positive towards the dominant (one step up the circle: from C to G), negative towards the
subdominant. `pooled_sections` gathers the offsets and lengths of every section of the selection's
songs. Of the library's 4 232 sections (542 songs), 65 % of those with a clear key lie at their song's home, 10 % a fifth up and 9 % a
fifth down; 61 % last a multiple of 4 beats and 26 % one of 16, the phrases a score would show (27 % a multiple of 4 before M40, no more than chance). Pooling all of them takes
0.01 s, so the panel does it whenever it draws.

## Distributions and groups

The panel's *Distribution* view is a histogram of one statistic over the selection, as a
percentage of its songs, with the comparison (all the space's songs) behind it as a percentage of
theirs, so that selections of any size compare. It has $`\mathrm{clip}(\lceil 2\sqrt{n}\,\rceil, 8, 30)`$
bins for the larger of the two sets of $`n`$ songs, spread over their 1st to 99th percentiles (the
outliers fall in the end bins); a statistic in whole numbers (places used, sections) gets one bin
per value when there are at most 30. The selection's median and its 10th–90th percentiles are
marked.

The *Groups* view draws a box per artist, album, genre, decade or selection (the Map's
[groups](songs-as-points.md#groups)) with at least **3** songs, the 30 largest, highest median
first: the box spans the 25th to 75th percentiles and the line the 10th to 90th, a variant of
Tukey's box plot (Tukey 1977) whose whiskers are percentiles rather than 1.5 interquartile ranges,
so that every group's line means the same share of its songs.

## Profile

The *Profile* view answers "what sets these songs apart?" For each statistic, with $`m`$ the
selection's median and $`x_1, \dots, x_N`$ the values of the comparison's $`N`$ songs, the
**percentile** of the median among them counts ties as half,

```math
P = \frac{100}{N} \Bigl( \bigl|\{i : x_i < m\}\bigr| + \tfrac{1}{2} \bigl|\{i : x_i = m\}\bigr| \Bigr),
```

so a selection equal to the comparison sits at about 50 whatever the ties (places used takes only
a few values). The statistics are sorted by $`|P - 50|`$, most unusual first, and the selection's
10th and 90th percentiles are placed the same way, as a line around the median. A percentile is
used rather than a difference of medians in standard deviations because the statistics have very
different, often skewed, distributions, and a percentile reads the same for all of them.

## Few columns, or all

Nobody reads 39 columns at once, so the table opens with ten of them and the home key (*Overview*). How much do ten say
of the rest? Turn each statistic into the songs' ranks, standardised, with correlations $`C`$ between them, and
foretell every statistic from a chosen set $`S`$ by the best linear combination; the share of all their variance that
is foretold, over the $`n`$ statistics, is

```math
\frac{1}{n} \sum_{j=1}^{n} C_{jS}\, C_{SS}^{-1}\, C_{Sj}
```

which is 1 when the set tells everything. Over the 680 songs of the development PC, and 35 of the statistics (the four read
from the song summaries were left out), the best ten, each picked in turn for what it adds, tell 57 %; the ten of *Overview*,
picked because they are easy to read, 49 %. So nothing much is lost by choosing the readable ones, and no ten tell it all: the
statistics are largely independent. Only four pairs have a rank correlation above 0.65: *Repeats* with *Repetition* and
*Places used* with *Home share* (0.75 each), *Drums* with *Brightness* (0.68) and *Key changes* with *Home share* (0.66). That is
why the other presets show the statistics of one subject together, instead of fewer of all.

## In the Map

The 39 statistics are also a [perspective](songs-as-points.md#perspective) item of the Map, *Song
statistics (current space)*: each standardised as the other items, a missing value replaced by the
median so that a song without a clear key sits at the middle of the key statistics
([Missing values](songs-as-points.md#missing-values-standardising-and-capping)). On the scratch
library of 30 songs its first axis runs from many key changes to long holds. They are also choices
of the [Axes layout](songs-as-points.md#axes-layout), in their units, and the panel's **Show in the
Map** puts two of them there. The statistics of a space are computed once and kept for the last
4 spaces (`AppState.song_stats`), shared by the panel and the Map.

**Cost.** The recurrence statistics dominate: about 20 ms of one core a song, so 161 songs take
4.6 s on the reference processor. The rest is small: on the development PC, before M28, all 535
songs took 2.1 s, 1.9 s of it for the two key tracks; reading the pitch classes adds 0.7 s for a
space stored before they were. A space of at most **40** songs (`SONG_STATS_DIRECT`, about a
second), with at most 100 song summaries still to compute, is done at once; a larger one in **one
background job** (`AppState.song_stats_soon`) that the panel and the Map both wait for, the panel
saying so, the Map leaving its *Song statistics* item out meanwhile and drawing it when they
arrive. A job that fails or is cancelled is asked for again the next time either needs it. On the
reference library the panel's job takes 5.3 s. Songs separated into their instruments take 31 ms more each, to find who leads
and what comes back, and *Turns* takes 1 ms more; once a separation has ended and the notes are read, the statistics are computed again by themselves.

---

← [Songs as points](songs-as-points.md) · [Contents](index.md) · [The shadow voice](shadow-voice.md) →
