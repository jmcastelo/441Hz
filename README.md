# 441Hz

[![Tests](https://github.com/jmcastelo/441Hz/actions/workflows/tests.yml/badge.svg)](https://github.com/jmcastelo/441Hz/actions/workflows/tests.yml)
[![Python 3.12 or newer](https://img.shields.io/badge/python-3.12%2B-blue)](docs/install.md#requirements)
[![Platform: Linux](https://img.shields.io/badge/platform-Linux-lightgrey)](docs/install.md#requirements)
[![Licence: GPL v3 or later](https://img.shields.io/badge/licence-GPL--3.0--or--later-blue)](LICENSE)

— *A slightly sharp music explorer.*

Explore how the songs of your music library sound. 441Hz analyses every song you choose, places
every beat in a sound space shared by the whole library, and lets you:

- point it at **one large folder** with all your music and choose from it what to explore, by folder, artist, album, genre or decade, a few
  songs or thousands. More songs join in seconds. Songs are known by their sound, so they may be renamed, moved or given
  better tags without losing any work;
- watch songs as **trajectories in 3D** while they play, among a cloud of the whole library, on
  the space's main components, on axes you choose (any measure, time, the circle of fifths), or
  on a **3D layout** (UMAP, densMAP, PaCMAP or t-SNE) that sorts the beats into clearer groups,
  with measures of how far to trust it;
- describe the library as a **vocabulary of sound states**, and find songs made of the same sounds;
  **context spaces** place each beat by the states around it, so the sections of songs gather;
- find **passages that sound alike** anywhere in the library and switch between them (A/B);
- see a song's **structure**: self-similarity, sections, sound states, and its **form**, the parts
  that come back (A B A B C B), with how much it repeats, how many sounds it uses and how often it
  changes section, and its **recurrence plot**, which tells loops from sounds that stay and points
  at the longest passage it plays again;
- follow any of 24 measures (spectrum, harmony, notes over seven octaves, bass, timbre, loudness,
  brightness, harmonic change, the groove and the percussion, how the sound flickers…) **over time**, per beat or per frame, for one song or several
  aligned songs, or read them at the playing instant on **meters**;
- **align two songs** and jump between matching moments;
- see the whole selection on a **map**, one point per song, from the perspective you choose
  (everything, dynamics, timbre, key, circle of fifths, sound states, form…), in 2D, in 3D or as a
  distance matrix, placed by its main directions or by a layout that keeps each song beside its
  nearest (UMAP, densMAP, PaCMAP, t-SNE), grouped by artist, album, genre or decade; or one point per **section** of a
  song, so the choruses of different songs can be found side by side;
- read a selection **in numbers**: each song's home key and 39 statistics of its key, sections,
  loops and stays, tempo, tune and sound (down to how smoothly its loudness moves), sorted in a table, as distributions, by artist or album, on the circle of
  fifths, pooled over sections, or as a profile of what sets the selection apart;
- see a song as a **portrait**, seven of its measures round a circle (key as colour, brightness as
  lightness, register as height, loudness as thickness, its parts and its repeats), or a whole
  selection as a **herbarium** of small portraits; or its rhythm as a **rhythm wheel** (one ring a
  group of beats, spokes where the drums hit) and a selection as a herbarium of **groove signatures**; its
  beats as a **tapestry**, woven in rows and coloured by any of their measures side by side, to find
  what repeats and its period by eye; its harmony as a **key path** on the circle of fifths; all saved
  as PNG or SVG;
- separate songs into **drums, bass, voice and the rest** (optional, with a small trained network, on a graphics card or the processor), to see who plays, how loudly and when, and to hear
  each part alone in place of the song, from the same moment, or to **mix** them anew: a slider for each, to sing along without the singer or to take the soloist's place, live or saved as a WAV; and follow the tune in the voice and the bass note in the bass. With a graphics card, a larger network opens the rest into the **instruments** of each song,
  a saxophone, a piano, an electric guitar, to hear and see one by one, and tells the **backing voices** from the lead; the tune goes to whoever leads; and another one **writes down the notes** of each, from their start to their end;
- see **the band** in those songs, each instrument in a colour of its own: a **portrait of who leads**, whose ring plays a solo when it is clicked; a **river** in which each is a stream as wide as it is loud;
  **what comes back** of each, where the bass goes round its riff and the soloist never does; a **band wheel**, the bar as a circle with a ring for each player, that shows who comes in on the beat and who between;
  **question and answer**, two sides of the band that are bright where they take turns; and a **painted score** with everybody's notes, those of who leads bright;
- put songs **side by side** in up to twelve pictures at once, two takes of a tune or three bands on the same standard, each picture saying what may be compared in it, and save it all as one image;
- read the **chords** of any song under the music (optional, heard by one or two small trained networks), sevenths and diminished ones too, and the note under them where it is not their own (*C/E*), each with how sure it is, and find where else the same ones are played, in any key;
- compare songs **by ear** on up to six audition decks, each with its own cue and loop;
- play a song with a **shadow voice**: stretches of other songs close to it in a space, switching
  as it goes, from a choppy collage to long DJ-like passages, live or exported to a WAV file;
- **walk** through the library: new music stitched from pieces of its songs, each jump joining what
  was playing on the measures you choose (the rhythm, the chords, the timbre…), planned a few pieces
  ahead (holding its key if you like, as a song modulates), endless or as a journey to a chosen song, or as a **song walk** with a form (parts
  that come back, a few sounds, a steady groove, an intro and an ending), each walk read as a song
  (how much it loops and stays, against the library's songs), kept as a WAV, a recipe or a playlist. With separated songs, a walk can let singers finish before it jumps, or **mix parts**: the drums, the bass, the harmony and the tune of different songs together,
  a trumpet over another song's piano if you like, sharing one song's beat, with chords, notes and sounds that go together;
- **shape** such a walk: say what should happen and when (a key, a round of chords, faster, softer, the drums only after half a minute, a saxophone at 1:30), let sections come back as they were or as variations, and hear which
  chords mostly follow which in your songs. Or choose a song, and others play a walk with its sections, chords, tempo and loudness, under its own singer if you like;
- do all of this within **selections** of your library: some folders, songs matching tags, or songs picked by hand.

A PySide6 desktop program, successor of the C++/Qt5 *PitchExplorer*: librosa for analysis,
scikit-learn for spaces and states, umap-learn, PaCMAP and openTSNE for layouts, pygfx for 3D
and pyqtgraph for 2D.

## Quick start

Requires Python ≥ 3.12, ffmpeg, and a GPU with Vulkan, Metal, Direct3D 12 or OpenGL (wgpu falls
back to OpenGL when no Vulkan driver is installed).

```bash
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/441hz
```

It asks where your music is, lists it, and lets you take all of it or choose. The analysis runs in the background, shared among all processor
cores but one. It takes about 0.7 s of one core per minute of music (on a 2020 desktop processor; see
[Cost](docs/how-it-works/storage-and-cost.md#cost)): divide by your number of physical cores, so
10 000 songs take about 2½ hours on 4 cores, about an hour on 8.

## Documentation

- [Installing](docs/install.md): requirements, data location, troubleshooting
- [User guide](docs/user-guide/index.md): first start, choosing your library, every panel, fitting spaces, shortcuts
- [How it works](docs/how-it-works/index.md): features, spaces, states, similarity and alignment, in detail
- [Development notes](docs/gui-plan/index.md): architecture, milestones done and planned
- [New ideas](docs/new-ideas/index.md): proposals for further work, with what was built, measured or
  set aside
- [References](docs/references.md): the papers, books and software behind each step

## License

GPL-3.0-or-later.
