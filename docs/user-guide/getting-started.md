[User guide](index.md) › Getting started

# Getting started

441Hz listens to your music and turns every beat of it into a point in space. Beats that sound alike lie close together, so a song is a
path, and all your songs share one cloud. This page goes from the first start to your first song in it, and then shows how your library
grows. An album is enough to begin with, and takes less than a minute.

## First start

Start the program (see [Installing](../install.md)). It asks two things.

**Where is your music?** Take the folder it suggests, or **Choose a folder…**. If you keep all your music in one large folder, choose
that one. Every folder inside it is looked through too, and choosing it does not mean that everything in it is analysed.

In a few seconds it says how many songs there are, and asks the second thing.

**Which of them do you want to explore?**

- **Everything**: all your songs are analysed, and so is every new one that you put in the folder later. It says how long this takes and
  how much room it needs on the disk. You can go on using the computer meanwhile.
- **Let me choose**: opens the [Library window](library.md), which shows all your music with nothing ticked yet. Tick an album, or an artist, and
  press **Apply**. An album takes some 20 seconds the first time.

If you have a few hundred songs, take everything. If you have thousands, or want to see first what this is about, choose an album or two
that you know well. You can change your mind at any time: **Music → Library…** (Ctrl+L) is always there. If you close the question
without an answer, it is asked again at the next start.

### What happens then

The status bar, at the bottom, shows the progress, the time left and a **Cancel** button.

1. **Extracting features**: every song is listened to, much faster than it plays. The very first songs are done one at a time, while
   parts of the program are prepared, and then all processor cores but one join in.
2. **Fitting**: the *spaces* are made, in which the songs are then shown. There are eight, one for the whole sound and seven for one side of it
   each, such as harmony or timbre.

As a guide: three albums took half a minute on a fast desktop computer of 2023. 160 songs took five minutes on a modest one of 2020, and
10 000 would take it about three hours.

Everything is kept, so later starts are immediate, and only new songs are analysed afterwards. If you cancel, **Music → Update library**
(Ctrl+U) goes on from there.

### If the tags are poor

A tag that a file lacks, or one that only stands in for it ("Track 05", "Unknown artist"), is taken from its folders and name when
they follow a common pattern, such as `Artist/Artist - 1979 - Album/CD 2/05 - Title.mp3`, `Artist/Album/05 Title.flac` or
`Artist - Title.mp3`. These are never written into your files, and the song's tooltip in **Songs** says which were guessed. Real tags
always win.

## A first look

When it is ready, a cloud of points appears. Every point is one beat of one of your songs.

1. **Play a song.** At the left, in **Songs**, open an artist with the small arrow and double-click a song. A white dot moves through the
   cloud: that is where the music is now. A short line shows its way, a few seconds back and ahead. The points that light up are the
   beats, of all your songs, that sound most like this moment.
2. **Look around.** Drag with the left button to turn the cloud, scroll to come closer. Point at any dot to read which song it is from,
   and click it to hear that beat.
3. **Compare.** Tick two or three songs in **Songs**: each is drawn as a path in a colour of its own. Do they share a place, or does each
   have its own?
4. **Listen for company.** Click **Across songs** at the right edge of the window. While your song plays, its first tab lists the
   passages of other songs that sound most like it; the coloured diamonds in the cloud are the same ones. Click one in the list to hear
   it, and press **B** to go back and forth between the two.
5. **See the whole song.** Click **Portraits**, at the right edge too. The song is drawn as a ring, one turn from its start to its end: the
   colour is the key, the thickness the loudness, and the bands across it join passages that come back. Double-click anywhere on
   the ring to play on from there.

The tabs at the edges are the other panels. A panel slides out when you click its tab, and back when you click elsewhere. **View → Layouts** arranges
the window for one task at a time, such as [looking into one song](window.md#the-window).

To see other sides of the same songs, change the **Space** at the top: in *harmony* the beats with the same chords lie together,
in *timbre* those with the same instruments.

From here, take what attracts you from [Things to try](things-to-try.md). Its first half works with the songs you have now.

## Letting your library grow

All the music in your folders is your **collection**. What you have chosen from it is your **library**, and only that is analysed and
shown.

- **To add more**, open **Music → Library…** (Ctrl+L), tick what you want and press **Apply**. The line beside it says first how long it
  will take. A dozen songs take a few seconds, and the songs you had stay where they are.
- **To take songs out**, take away their ticks and press **Apply**. All that was worked out about them is kept, so they are back at once
  when you tick them again.
- **When you put new music in your folders**, a blue text in the status bar says so at the next start. Click it to see the songs. Those in a folder
  with a tick have joined your library already, and wait for **Music → Update library** (Ctrl+U).
- **When a blue *A refit is worth it* appears**, many songs have come since the spaces were made. Click it, and they are made anew
  for the library as it is now. With a few albums that takes seconds, and while your library is young it happens often. [More about it](spaces.md#new-songs-in-the-spaces).

You can also drop folders, files or playlists on the window.

You may rename and move your files, and edit their tags. 441Hz knows a song by its sound, so it finds it again with all its work.
Your music files are only read, never changed. [The library](library.md) tells the rest.

## Two extras

Two more things can be worked out for a song. Both are optional, need a network to be downloaded, and are asked for in the Library window, for the
songs, albums or artists you select there:

- **its [chords](chords.md)**, to read them while it plays and to find other songs that go through the same ones. The quick way needs
  nothing installed, and takes a few seconds for an album;
- **its [parts](parts.md)**: the voice, the drums, the bass and the rest, each to be seen and heard alone, or mixed anew. This needs
  [something else installed](../install.md#separating-songs-into-parts-optional), more time and more room. With a graphics card it is quick, the
  instruments can be told apart too, and their [notes](parts.md#finer-notes) read more finely.

If you want them for every song that joins, tick them in the Library window ([how](library.md#what-songs-get-when-they-join)).

## Ideas you will meet

**Collection and library.** The collection is all the music in your music folders. The library is what you chose from it.

**Selection.** A named set of songs of your library: some folders of your music, songs matching rules (artist,
year, genre…), or songs picked by hand. *All music* is always there. Each selection has its own
spaces and states, fitted on its songs only, so "the main contrast" or "a typical sound" means
typical *of that selection*. You choose the selection in the toolbar, next to the space.

**Segment.** Songs are cut into short pieces, one per beat (or every half second for music
without a clear beat). A segment is the smallest moment 441Hz knows about.

**Measures.** Each segment is described by measures of how it sounds ([all of them](../how-it-works/analysis.md#measures)):

- its **harmony**: which notes sound, whatever their octave, how far that moved since the previous beat (*harmonic change*), and the notes
  of the **bass**, below C3;
- its **pitch**: which notes sound, octave by octave, from C1 to B7, with their mean height (*register*, as a note name) and how
  widely they spread (*pitch spread*, in semitones);
- its **timbre** (tone colour) and its **spectral shape**: how the sound is divided between low and high;
- its **dynamics**: loudness, brightness, noisiness and rhythmic activity, and how much each of them varies within the beat;
- its **percussion**, from the drums and other hits, separated from what is sustained: where in the beat they fall (the *groove*), and their
  timbre, loudness, share of the sound and activity;
- its **modulation**, how the sound flickers: how much (*depth*) and how fast (*rate*), from the pulse of the beat through tremolo and vibrato to
  the shimmer of cymbals and to roughness.

**Space.** A choice of measures, condensed into 16 *components* (principal component analysis).
The **all** space uses every measure. **harmony**, **timbre**, **spectrum**, **pitch** (pitch,
bass, register and spread), **dynamics**, **percussion** and **modulation** use one side of the sound each, so
"sounds similar" can mean "same chords" or "same instruments". You choose the
space in the toolbar, and every panel works in it. You can fit your own spaces.

**Component (PC1, PC2, …).** A direction in the space along which the songs vary most, in
order: PC1 is the main contrast in your music, PC2 the next one independent of it, and so on.
What each one means depends on your music; the [Components](components-and-song.md#components) panel tells you.

**Trajectory.** A song drawn as a path, segment after segment, through the space. Choruses that
repeat come back to the same region; a song that changes character moves elsewhere.

**Sound state.** The sounds of all the songs grouped into a vocabulary of typical ones (64 by
default). Every non-silent segment belongs to one state, so a song becomes a sequence of states,
and songs can be compared by the states they use.

**Fitting and placing.** Fitting makes a space, with its components and its states, from the songs a selection has at that moment. Songs that come
later are placed in it as it is, until it is [worth fitting again](spaces.md#new-songs-in-the-spaces).

**Context space.** A space built from another space's states: each moment described by which
states sound around it (8 beats either side by default), so its place says what *passage* it is
in. Paths become smooth, and choruses of different songs meet. See
[Context spaces](spaces.md#context-spaces).

**Silence.** Segments quieter than −50 dB (adjustable per space). They are left out of fitting,
states and similarity searches, and drawn in grey.

---

[Contents](index.md) · [The library](library.md) →
