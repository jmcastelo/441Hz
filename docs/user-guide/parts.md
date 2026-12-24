[User guide](index.md) › Songs in four parts

# Songs in four parts

441Hz can separate a song into its **drums**, its **bass**, its **voice** and **the rest**, to show who plays, how loudly and when, to follow its tune, its bass and its chords, and to let you hear each part alone. It is
optional: it takes longer than the analysis, needs room on the disk and something else installed, and all the other panels work without it. [How it works](../how-it-works/parts.md) explains the
method and how far to trust it.

## Separating songs

Choose **Music → Separate into parts…**:

- **Songs** says which ones: the current selection, all your music, or the songs checked in the Songs panel, with how many are left to separate. Songs already separated are
  skipped.
- **Runs on** says what does the work: a graphics card, if there is one that can, or the processor.
- Below, how much music that is, about how long it will take, and the room it needs. On a card that has not been used yet, the time is known only once it runs.
- **Separate** starts it, in the background. You can go on using the window; the status bar shows how far it is, and can cancel it. Songs already done are kept, and the next time it goes on
  with those that are left.

The first time, it downloads the network it uses (43 MB; the dialog says from where). Your music files are only read.

As a guide, on the development PC (an RX 9070 XT card, an i5-14600K processor), an hour of music takes about half a minute on the card and six minutes on the processor. Each hour takes about
150 MB on the disk, some 10 MB a song. Try it first on an album you know: check its songs and choose **Checked songs**.

## What it needs

If the dialog says that nothing can run it yet, install one of these:

- **For the processor**: ONNX Runtime, in the Python that runs 441Hz, with `.venv/bin/pip install -e ".[parts]"` from the project folder.
- **For a graphics card**: PyTorch, in the build for your card. It takes several gigabytes, so it may be better in a Python of its own. **Another Python…** in the dialog then asks for that Python's program (such as
  `…/env/bin/python`) and remembers it. [Installing](../install.md#separating-songs-into-parts-optional) gives the steps.

## Where the parts show

- **[Timelines](timelines.md)**: the preset *Parts* puts in **who plays**, a row a part, and the level of each as a curve. The preset *Chords* shows the **chords**, the **bass note** and the **tune**, read from the parts ([Timelines](timelines.md)).
- **[Similar passages](across-songs.md#similar-passages)**: *By chords* finds where else in the library the same chords are played, in any key.
- **[Walks](walks.md)**: the score *Present with Chords* makes jumps land on the chord that was due, and **Mix parts** plays the parts of [different songs together](walks.md#walks-that-mix-parts).
- **[Portraits](portraits.md#portrait)**: four lanes outside the rim, from the voice on the outside to the drums.
- **[Statistics](statistics.md#the-table)**: *Voice*, *Drums* and *Bass*, the share of each song in which they play. From there, as any statistic, they can be an axis of the [Map](map.md#layouts).
- **[The player](window.md#the-player)**: the list in the bar plays one part in place of the song, from the same moment.

The *voice* may also be an instrument that leads like one, such as a trumpet or a violin. *The rest* is everything else: guitars, keyboards, strings, winds.

After a separation, the notes of the parts are read in the background, a second or so a song; the status bar shows it. The tune, the bass note and the chords are read from them.

A song that has not been separated says so in its Timelines tracks (its tune and bass note are read from the whole song), has no lanes and no value in the statistics, and is heard whole.

## Removing the parts

**Music → Remove separated parts…** says how much room they take, asks, and deletes the parts of every song and the network's file. Your music and the analysis stay. Separating the songs again takes as
long as the first time.

When a music file changes or goes, **Update library** deletes its parts with its analysis: separate it again to have them back.

---

← [Spaces and the library](spaces.md) · [Contents](index.md) · [Saving and shortcuts](saving-and-shortcuts.md) →
