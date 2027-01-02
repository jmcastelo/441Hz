[User guide](index.md) › Songs in four parts

# Songs in four parts

441Hz can separate a song into its **drums**, its **bass**, its **voice** and **the rest**, to show who plays, how loudly and when, to follow its tune and its bass, and to let you hear each part alone or [mix them anew](mixer.md). With a graphics card it can also separate the rest into the **instruments** the song has: a saxophone, a piano, an electric guitar; and the voice into the lead and the **backing voices**. All this is
optional: it takes longer than the analysis, needs room on the disk and something else installed, and all the other panels work without it. [How it works](../how-it-works/parts.md) explains the
method and how far to trust it, for the [four parts](../how-it-works/parts.md) and for the [instruments](../how-it-works/instruments.md).

## Separating songs

Open **Music → Library…**, select the songs, albums or artists you want, and press **Separate into parts…**. With nothing selected, it is for all that is listed ([more](library.md#work-on-your-songs)). It asks:

- **Songs** says how many are left to separate. Those already separated are skipped.
- **Into** says what to separate them into: *Four parts*, or *Four parts, the instruments and the backing voices*, which only a graphics card can do ([below](#the-instruments)).
- **Runs on** says what does the work: a graphics card, if there is one that can, or the processor.
- Below, how much music that is, about how long it will take, and the room it needs. On a card that has not been used yet, the time is known only once it runs.
- **Separate** starts it, in the background. You can go on using the window; the status bar shows how far it is, and can cancel it. Songs already done are kept, and the next time it goes on
  with those that are left.

The first time, it downloads the network it uses (43 MB, and 1.4 GB more for the instruments; the dialog says from where). Your music files are only read.

As a guide, on the development PC (an RX 9070 XT card, an i5-14600K processor), an hour of music takes about half a minute on the card and six minutes on the processor. Each hour takes about
150 MB on the disk, some 10 MB a song. With the instruments it takes two minutes on the card and about 240 MB: 52 hours of music took 1 hour and 45 minutes, and 12 GB. Try it first on an album you know.

## The instruments

*Four parts, the instruments and the backing voices* runs a second, larger network beside the first. Three things change:

- **The four parts get better**, the bass and the voice most of all, and the *voice* is then a singer's: a trumpet or a violin that leads no longer passes for one.
- **The rest opens into the song's own instruments.** Each song is listened to first, in a few places, to find which it has, mostly one to three. They have thirteen names: trumpet, low brass, saxophone, woodwinds, violins, cellos, piano, organ, synthesiser, electric guitar, acoustic guitar, plucked strings and percussion. Whatever has no name of its own is kept as **What is left**, so nothing is lost.
- **The backing voices are told from the lead**, in songs that have them, about half of those with a singer. You can then [hear](window.md#the-player) either of them alone, or [sing the lead](mixer.md#ready-made-mixes) while the others go on behind you. The whole voice is there as before.

What to expect of them:

- They are less clean than the four parts. You will hear something of the others in each, but it is easy to follow one.
- The names are the network's guess. In bands of up to a handful of players they are nearly always right. A harp may be called *plucked strings*, and a harmonica counts among the *woodwinds*.
- **Two singers of the same weight**, as in a duet, both count as the lead. Now and then a line of the lead goes to the backing voices.
- An **orchestra** stays mostly in *What is left*, its strings above all, and so does much electronic music.

Songs that have only the four parts are separated again, which the dialog tells before you start. Each keeps the parts it had until the new ones are whole.

**If you separated your songs into instruments before January 2027**, they lack only their backing voices. Press **Separate into parts…** once more, with nothing selected: what they have stays, and only the voices are looked for. That takes less than half of the time, about one minute for an hour of music on the development PC. Songs without backing voices are not asked for again.

## Finer notes

441Hz guesses which notes each part plays, a quarter of a beat at a time. That is enough for the chords and for a singer's tune, but a fast solo loses four notes in ten, and a note that is struck again and again looks like a long one. With a graphics card, one more network can listen to the separated parts and write down their notes: which one, when it starts and when it ends.

In **Music → Library…**, select songs that are separated, or nothing for all that are listed, and press **Read the notes…**. The button is there only if some of them lack these notes. It asks:

- **Songs** says how many are left to read.
- **Runs on** is the graphics card, in 441Hz's own Python or in the one that separates your songs.
- Below, how long it will take, and the room it needs, which is little: some 30 kB a song.
- **Read them** starts it, in the background. As with the parts, songs already done are kept if you cancel it.

As a guide, the 14 hours of a library of 181 songs took 52 minutes on the development PC. The network, Dettato, is downloaded the first time (61 MB).

If a song has got its backing voices since its notes were read, it is asked for again, and only the lead and they are read.

**What changes.** Three kinds of picture use these notes as soon as they are there, for the songs that have them:

- the [painted score](timelines.md#timelines) shows each note from its start to its end, with the less sure ones as outlines. The backing voices have notes of their own in it;
- the **tune** of an instrument that leads is the highest of its notes, in Timelines and in the portrait of [who leads](portraits.md#who-leads). A singer's stays as it was, as it is the better one;
- in the wheel of [the band](portraits.md#the-band) the rings of the strings and the winds light up, which stay nearly dark without them.

Each has a tick, **Finer notes**, to go back to 441Hz's own notes and compare. [Walks that mix parts](walks.md#walks-that-mix-parts) use them too: with **Notes finish** they change songs where no long note is cut, and a [section that comes back](shaping-walks.md#sections) is compared with its first time by them. Who leads, the chords, the statistics and the mixer stay as they are.

**What to expect.** In a hundred pop songs whose notes are known, 79 of 100 written notes appear, against 38 with 441Hz's own, and 56 % of the starts are right instead of 18. The piano, the bass and solos of winds do best. Electric guitars with much distortion and synthesisers do worst. [How it works](../how-it-works/notes.md) tells the rest.

Songs that join your library later can get them without your asking: tick **and the notes of these** under [What songs get when they join](library.md#what-songs-get-when-they-join). If you separate a song again, its notes have to be read again too.

## What it needs

If the dialog says that nothing can run it yet, install one of these:

- **For the processor**: ONNX Runtime, in the Python that runs 441Hz, with `.venv/bin/pip install -e ".[parts]"` from the project folder.
- **For a graphics card**: PyTorch, in the build for your card. It takes several gigabytes on the disk, so it may be better in a Python of its own. The instruments need the card, and about 6 GB of its memory. So do the [finer notes](#finer-notes), with about 7 GB. **Another Python…** in the dialog then asks for that Python's program (such as
  `…/env/bin/python`) and remembers it. [Installing](../install.md#separating-songs-into-parts-optional) gives the steps.

## Where the parts show

- **[Timelines](timelines.md)**: the preset *Parts* puts in **who plays**, a row a part, and the level of each as a curve; the preset *River* draws the whole band as [one stream](timelines.md#timelines) in which each is as wide as it is loud. *Question and answer* sets two sides of the band against each other, bright where they take turns, and the *Painted score* draws their notes. The **tune** and the **bass note** follow the voice and the bass. With the instruments, *who plays* has a row for each of them, and the tune follows **whoever leads**, the singer or an instrument: the mouse tells who. *One track, several songs* puts any of these pictures of several songs one under the other.
- **[Walks](walks.md)**: **Mix parts** plays the parts of [different songs together](walks.md#walks-that-mix-parts), and with **Who plays** their instruments: a trumpet over the piano of another song. You can [say what should happen](shaping-walks.md), and when. In walks of whole songs, **Singers finish** changes songs where the singer pauses.
- **[Chords](chords.md)**: a separated song has its chords read from its parts, unless a network has heard them, which is better.
- **[Portraits](portraits.md#portrait)**: four lanes outside the rim, from the voice on the outside to the drums. With the instruments, a portrait of [who leads](portraits.md#who-leads), whose ring plays a solo when you click it. And the [rhythm wheel of the band](portraits.md#the-band), with a ring for each part.
- **[The Song panel](components-and-song.md#what-comes-back)**: *What comes back* shows where the tune, or each part or instrument, plays the same again.
- **[Side by side](side-by-side.md)**: who leads, what comes back, the band wheel, the river, question and answer and the painted score of several songs at once.
- **[Statistics](statistics.md#the-table)**: *Voice*, *Drums* and *Bass*, the share of each song in which they play; *Bass comes back*, how much of its line the bass repeats; *Turns*, in how much of the song two sides answer each other; and *Winds*, *Guitars*, *Keyboards* and *Strings*, and *Tune comes back*, if its instruments were separated too. From there, as any statistic, they can be an axis of the [Map](map.md#layouts).
- **[The player](window.md#the-player)**: the list in the bar plays one part, one instrument, the lead voice or the backing voices in place of the song, from the same moment.
- **[The Mixer](mixer.md)**: a slider for each part and instrument, for the lead and the backing voices, and for whoever leads: the voice down to sing along, the piano forward, everything but the drums.

A part or instrument has the same colour in all of them: the voice is green (the backing voices a duller green), the bass orange, the drums pink, a saxophone red, a trumpet yellow, a piano blue.

If only the four parts were separated, the *voice* may also be an instrument that leads like one, such as a trumpet or a violin. *The rest* is everything else: guitars, keyboards, strings, winds.

After a separation, 441Hz reads its own notes of the parts, when each one starts, and what the drums hit, in the background, a second or so a song; the status bar shows it. So it does with its instruments, and with the lead and the backing voices. (This is not the network of the [finer notes](#finer-notes), which only works when you ask for it.) The tune, the bass note, the chords and the pictures of the band are read from them. When a new version of the program needs more of them, it reads that by itself once, in the background, when it starts; nothing has to be separated again.

A song that has not been separated says so in its Timelines tracks (its tune and bass note are read from the whole song), has no lanes and no value in the statistics, and is heard whole.

## Removing the parts

**Delete work…** in the [Library window](library.md#deleting-work) says how much room the parts of the songs you select take, and deletes them if you tick them: the four parts, the instruments, the backing voices and their notes. The songs and their analysis stay. The networks' files can be ticked there too. Separating the songs again takes as long as the first time.

Renaming, moving or retagging a music file leaves the parts alone, and so does deleting it: otherwise they go only with the song, when you
[forget it](selections-and-songs.md#songs-that-are-not-found).

---

← [Spaces and the library](spaces.md) · [Contents](index.md) · [The Mixer](mixer.md) →
