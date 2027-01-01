[User guide](index.md) › Chords

# Chords

441Hz can tell which **chords** a song goes through, beat by beat, and how sure it is of each: to read them under the music as it plays, to find other songs that go through the same ones, and to let walks change song without the harmony stumbling. You need not know any harmony to use them. If two passages have the same row of colours, they go
through the same chords.

This is optional. Small trained networks listen to your songs, once, when you ask them to. Nothing else depends on it, and the songs need **not** be [separated into parts](parts.md). [How it works](../how-it-works/chords.md) explains the method.

## Hearing the chords

Open **Music → Library…**, select the songs, albums or artists you want, and press **Hear the chords…**. With nothing selected, it is for all that is listed ([more](library.md#work-on-your-songs)). It asks:

- **How well** says who listens:
  - *Better: Tsumugi and BTC*, two networks that correct each other. For a graphics card, or for patience;
  - *Quick: BTC*, the smaller one alone. It needs nothing installed, and is quick on any computer. A song heard so can be heard better later: only what is missing is done.
- **Songs** says how many are left to hear. Songs that Tsumugi heard before 28 December 2026 count among them (*all again, for the note under each chord*), as it was not asked for [that note](#what-they-are-called) then. What they have stays in use until it is replaced.
- **Tsumugi runs on** says what does the larger part of the work: a graphics card or the processor. It is not asked for the quick way.
- Below, how long it will take, the room it needs, and what is downloaded the first time, from where and under which licence.
- **Hear them** starts it, in the background. The status bar shows how far it is and can cancel it; songs already done are kept, and the next time it goes on with the rest.

As a guide, on the development PC (an RX 9070 XT card, an i5-14600K processor with 20 threads) and for a library of 680 songs, 52 hours of music:

| | Time | On the disk |
|---|---|---|
| Quick | about a minute and a half | 90 MB |
| Better, on the card | 14 minutes | 220 MB |
| Better, on the processor | about 5 hours | 220 MB |

Songs that join your library later can get their chords without your asking: tick **chords** under [What songs get when they join](library.md#what-songs-get-when-they-join). It is ticked from the start if most of your library has them.

## What it needs

- *Quick* needs nothing but the download of BTC (36 MB, MIT licence).
- *Better* also needs Tsumugi (68 MB) and **PyTorch**, the same as [separating songs on a card](parts.md#what-it-needs). If you have set that up, it is found; if not, [Installing](../install.md#hearing-chords-optional) gives the steps. The authors of Tsumugi allow **non-commercial use only** (CC BY-NC 4.0).

The networks are not part of 441Hz: they come from their authors' pages. Your music never leaves the computer.

## What they are called

A plain chord is **major**, written *C*, or **minor**, written *Cm* and usually felt as the darker one. The letter is the note it is built on. Four more have names, each a plain chord with something to it:

| Name | What it is | How it often sounds |
|---|---|---|
| *C7* | C major with a minor seventh, the note two semitones under the C above | restless, about to move on; the chord of the blues |
| *Cm7* | C minor with the same note | softer than C minor |
| *Cmaj7* | C major with a major seventh, the note one semitone under that C | mellow, a little dreamy |
| *Cdim* | C minor with its fifth lowered (a *diminished* chord) | tense |

There are others, and they take the name of the nearest.

A chord may also stand on another of its notes than the one it is named after. *C/E*, read *C over E*, is C major with an E in the bass. In songs heard with *Better*, Timelines writes this too, if you leave [**Lowest notes**](timelines.md) ticked.

## Where they show

- **[Timelines](timelines.md)**: the track **Chords**, and the preset of that name, which puts the bass note and the tune under it. Zoom in to read the names.
- **[Similar passages](across-songs.md#similar-passages)**: *By chords* finds where else in the library the same chords are played, in any key.
- **[Walks](walks.md)**: the score *Present with Chords* makes jumps land on the chord that was due. Walks that [mix parts](walks.md#walks-that-mix-parts) choose by the chords, and by the notes, what sounds together (these songs must be separated too). You can also [ask them for chords](shaping-walks.md#chords), and hear which chords mostly follow which in your songs.

A [separated](parts.md) song that no network has heard still has chords, read from the notes of its parts: major and minor only, and less often right.

## How far to trust them

How often the plain chord is right, on songs whose chords have been written down by people:

| | Pop and rock | Jazz |
|---|---|---|
| Read from the parts | 79 % | 46 % |
| *Quick* | 84 % | 58 % |
| *Better* | 86 % | 66 % |

- **Look at the height of the band.** It is how sure the program is, and it can be taken nearly at its word: where the band fills more than four fifths of the track, the chord is right 94 % of the time in pop and 84 % in jazz. Only in passages without any chord, such as a drum solo, can it be sure of one that is not there.
- **A song that comes round helps itself.** Where a passage is hard to read, the program looks at the other verses or choruses with the same chords. A blues with many choruses gains most.
- **Jazz is hard**, most of all when it is fast, free or for piano alone. There take the chords as a hint.
- **Of the sevenths and diminished chords that are named, half are right.** The plain chord under the name is right more often: 87 % in pop and 63 % in jazz.
- **Of the notes under a chord, four in five are right** in pop and rock, but more than half of them go untold. In most jazz none are written.

## Removing them

**Delete work…** in the [Library window](library.md#deleting-work) says how much room the chords of the songs you select take, and deletes them if you tick them. The songs, their analysis and their separated parts stay. The two networks can be ticked there too. Otherwise what was heard in a song goes only when you [forget it](selections-and-songs.md#songs-that-are-not-found).

---

← [The Mixer](mixer.md) · [Contents](index.md) · [Saving and shortcuts](saving-and-shortcuts.md) →
