# 441Hz

*A slightly sharp music explorer* — one hertz above concert pitch.

Explore how the songs of your music library sound. 441Hz analyses every song, places
every beat in a sound space shared by the whole library, and lets you:

- watch songs as **trajectories in 3D** while they play, among a cloud of the whole library;
- find **passages that sound alike** anywhere in the library and switch between them (A/B);
- see a song's **structure**: self-similarity, sections, sound states;
- follow any measure **over time**, per beat or per frame, for one song or several aligned songs,
  down to the notes sounding over seven octaves, from the bass line up;
- **align two songs** and jump between matching moments;
- describe the library as a **vocabulary of sound states**, and find songs made of the same sounds;
- see the whole selection on a **map**, one point per song, grouped by artist, album, genre or decade,
  in 2D or 3D;
- compare songs **by ear** on up to six audition decks, each with its own cue and loop;
- play a song with a **shadow voice**: stretches of other songs close to it in a space, switching
  as it goes, from a choppy collage to long DJ-like passages, live or exported to a WAV file;
- **walk** through the library: new music stitched from pieces of its songs, each jump joining what
  was playing, endless or as a journey to a chosen song; kept as a WAV, a recipe or a playlist;
- do all of this within **selections**: some folders, songs matching tags, or songs picked by hand.

A PySide6 desktop program (pygfx for 3D, pyqtgraph for 2D, librosa for analysis), successor of
the C++/Qt5 *PitchExplorer*.

## Quick start

Requires Python ≥ 3.11, ffmpeg, and a GPU with Vulkan, Metal, Direct3D 12 or OpenGL (wgpu falls
back to OpenGL when no Vulkan driver is installed).

```bash
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/441hz
```

Add your music folders when asked; analysis runs in the background (about 30 songs per second
on 20 cores).

## Documentation

- [Installing](docs/install.md): requirements, data location, troubleshooting
- [User guide](docs/user-guide.md): the window, every panel, fitting spaces, shortcuts
- [How it works](docs/how-it-works.md): features, spaces, states, similarity and alignment, in detail
- [Development notes](docs/gui-plan.md): architecture, milestones done and planned

## License

GPL-3.0-or-later.
