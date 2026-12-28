# 441Hz documentation

441Hz (*a slightly sharp music explorer*) is a desktop program for exploring how the songs of a music library sound. It
analyses the songs you choose, places every beat of them in a shared "sound space", and lets you
look at songs as paths through that space, listen to them, and find what sounds alike: passages
across the library, the structure inside a song, songs made of the same sounds.

| Page | For |
|---|---|
| [Installing](install.md) | requirements, installation, where data is kept, troubleshooting |
| [User guide](user-guide/index.md) | first start, choosing your library, the window, every panel, fitting spaces, shortcuts |
| [How it works](how-it-works/index.md) | what is computed, step by step: features, spaces, states, similarity, alignment, the shadow voice, walks |
| [Development notes](gui-plan/index.md) | architecture, technology choices, how to test, the milestones done and those planned |
| [New ideas](new-ideas/index.md) | proposals for further work, and the status of each: built, to do, later or not |
| [References](references.md) | papers, books, websites and software behind each step, by topic |

## In short

1. **Collection and library.** All the music in your folders is listed, which takes seconds, and you choose from it what is
   analysed. Songs are known by their sound, so renaming or moving them loses nothing, and new ones are placed among the others in seconds.
2. **Analysis.** Every song is decoded, cut into beats, and each beat described by its spectral
   shape, harmony, the notes sounding over seven octaves (with their register and the bass line),
   timbre, loudness, brightness, noisiness, rhythmic activity, how much the harmony changes, the
   drums, and how the sound flickers (its modulation: tremolo, syllables, shimmer, roughness).
3. **Spaces.** These descriptions are condensed by principal component analysis into a few
   components per beat, in one space shared by all songs of a **selection** (all your music, some
   folders, songs matching tags, or picked by hand). Different spaces weigh different aspects
   (harmony only, timbre only, everything).
4. **States.** The library's beats are grouped into a vocabulary of typical sounds, so songs become
   sequences of states that can be compared. A **context space** places each beat by the states
   around it, so whole sections of songs gather.
5. **Views.** A 3D view of the space with song trajectories and the library as a cloud, on its
   components, on chosen axes (the circle of fifths among them) or on a 3D layout (UMAP, densMAP,
   PaCMAP, t-SNE); inside one
   song (self-similarity, sections, its form of parts that come back and how it is built, timelines of
   any measure per beat or per frame, meters at the playing instant); across songs (similar passages, aligned
   comparison of two songs, similar songs); listening side by side (decks switched, sequenced or mixed, loudness-matched); a shadow voice
   playing stretches of other songs that sound like the playing one, along with it; walks
   stitching new music from consecutive pieces of the library's songs, endless or as journeys; the states of the whole library;
   and a map of the songs, each one point, placed by the measures you choose, in 2D, in 3D or as a
   distance matrix, with groups by artist, album, genre or decade, or a map of the songs' sections.
6. **Parts** (optional). A small trained network separates songs into drums, bass, voice and the rest, which show who plays,
   how loudly and when, can each be heard alone or mixed anew with a slider for each, and give the tune, the bass note and the chords. On a graphics card a larger one opens the rest into the instruments of each song, and the tune follows whichever leads. The whole song can then be seen as its band: a portrait of who leads, a river of all of them, what each plays again, where in the bar each one comes in, who answers whom, and the notes of all as a painted score. And a walk can play the drums, the bass, the harmony and the tune of different songs together.
   Several songs can stand side by side in these pictures, and in those of their sound, rhythm, harmony and form.
7. **Chords** (optional). Two small trained networks hear the chords of any song, better than its parts give them, to be read in the timelines, looked for in other songs
   and followed by the walks.
