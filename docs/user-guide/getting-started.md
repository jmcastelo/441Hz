[User guide](index.md) › Getting started

# Getting started

## First start

1. Start the program (see [Installing](../install.md)). It asks **where your music is**. Take the folder it suggests, or
   **Choose a folder…**. One folder is enough, with all the folders inside it.
2. In a few seconds it lists the songs in it, with their tags (title, artist, album, genre, year, track number, duration), and
   asks which of them you want to explore:
   - **Everything**: all your songs are analysed, and so is every new one that you put in the folder later. It says how long
     this takes, and how much room it needs on the disk;
   - **Let me choose**: opens the [Library window](library.md), where you tick folders, artists, albums or single songs and press
     **Apply**. An album takes some seconds.

   Either way you can change your mind later: **Music → Library…** (Ctrl+L) is always there. If you close the question without an
   answer, it is asked again at the next start.
3. 441Hz then works in the background, with progress, an estimated time and a *Cancel*
   button in the status bar:
   - **Extracting features**: listens to every song, using all processor cores but one (the very
     first songs one at a time, while the analysis code is compiled). It takes about 0.7 s of one
     core per minute of music, measured on a 2020 desktop processor (an Intel Core i3-10105; a newer
     core is faster), shared among the cores: divide by the number of physical cores (the extra
     threads of hyperthreading add little). A 10,000-song library, some 650 hours of music, is
     about 8 hours of one core: about 2½ hours on 4 cores, about an hour on 8. Only new
     songs are analysed afterwards;
   - **Fitting**: builds the eight standard sound spaces, and labels every song's parts in each:
     about 5 s of one core a space, plus a few seconds for the parts, found once for all eight, so
     about a minute for 160 songs, a few minutes for 2 000.
4. When it finishes, the 3D view shows a cloud of points: every point is a moment of some song.
   Tick a song in the **Songs** panel to see its path, double-click its name to play it.

A tag that a file lacks, or one that only stands in for it ("Track 05", "Unknown artist"), is taken from its folders and name when
they follow a common pattern, such as `Artist/Artist - 1979 - Album/CD 2/05 - Title.mp3`, `Artist/Album/05 Title.flac` or
`Artist - Title.mp3`. These are never written into your files, and the song's tooltip in **Songs** says which were guessed. Real tags
always win.

Everything is kept, so later starts are immediate. Cancelling is safe: finished work is kept and
the next *Update library* continues from there.

## Ideas you will meet

**Segment.** Songs are cut into short pieces, one per beat (or every half second for music
without a clear beat). A segment is the smallest moment 441Hz knows about.

**Measures.** Each segment is described by measures of how it sounds: its spectral shape, its
harmony (which notes sound, as pitch classes), its pitch (which notes sound, octave by octave, from
C1 to B7), its bass (the pitch classes of the notes below C3), its timbre (tone colour), eight
single numbers: loudness, brightness, noisiness, rhythmic activity, and how much each of these
varies within the beat, and two more for the notes: their **register** (mean pitch, as a note
name) and **pitch spread** (how widely they spread, in semitones), and **harmonic change** (how
far the harmony moved since the previous beat). From the percussive part of the sound (drums and
other hits, separated from what is sustained): the **groove** (where in the beat the hits fall),
their timbre, loudness, share of the sound and activity. And how the sound **flickers**: the
**modulation** of each band's loudness within about a second, by rate (the pulse of the beat,
tremolo and vibrato, the shimmer of cymbals, roughness), with two single numbers drawn from it,
its **depth** (how much) and its **rate** (how fast). See [the measures](../how-it-works/analysis.md#measures).

**Space.** A choice of measures, condensed into 16 *components* (principal component analysis).
The **all** space uses every measure; **harmony**, **timbre**, **spectrum**, **pitch** (pitch,
bass, register and spread), **dynamics**, **percussion** (the groove and the drums) and
**modulation** (how the sound flickers) use one aspect each, so "sounds similar" can mean "same chords" or "same instruments". You choose the
space in the toolbar; every panel works in it. You can fit your own spaces.

**Selection.** A named set of your songs: some folders of your music, songs matching rules (artist,
year, genre…), or songs picked by hand. *All music* is always there. Each selection has its own
spaces and states, fitted on its songs only, so "the main contrast" or "a typical sound" means
typical *of that selection*. You choose the selection in the toolbar, next to the space.

**Component (PC1, PC2, …).** A direction in the space along which the library varies most, in
order: PC1 is the main contrast in your music, PC2 the next one independent of it, and so on.
What each one means depends on your music; the [Components](components-and-song.md#components) panel tells you.

**Trajectory.** A song drawn as a path, segment after segment, through the space. Choruses that
repeat come back to the same region; a song that changes character moves elsewhere.

**Sound state.** The library's sounds grouped into a vocabulary of typical sounds (64 by
default). Every non-silent segment belongs to one state, so a song becomes a sequence of states,
and songs can be compared by the states they use.

**Context space.** A space built from another space's states: each moment described by which
states sound around it (8 beats either side by default), so its place says what *passage* it is
in. Paths become smooth, and choruses of different songs meet. See
[Context spaces](spaces.md#context-spaces).

**Silence.** Segments quieter than −50 dB (adjustable per space). They are left out of fitting,
states and similarity searches, and drawn in grey.

---

[Contents](index.md) · [The library](library.md) →
