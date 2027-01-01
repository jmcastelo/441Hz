[How it works](index.md) › The pipeline at a glance

# The pipeline at a glance

The diagram follows a song from its audio file to what the program shows. Read it from the top.
The file is decoded and cut into **frames**, short overlapping slices of a few hundredths of a
second, each described by its spectrum; in parallel, a variable-Q transform estimates the notes
sounding, and a harmonic–percussive separation isolates the drums and other hits. The frames are
then grouped into **segments**, one per beat, and each segment receives its **measures**: its
spectral shape, harmony, pitch, bass, timbre, dynamics, register, percussion and modulation. Segments too quiet
to be heard are marked as silence and left out of fitting and searching.

The measures of every song in a selection feed a **space**, a weighted principal component
analysis that gives every segment a few coordinates; it is the common ground of almost everything
that follows: sound states, 3D layouts, similarity and alignment, the shadow voice, walks and the recurrence plot of a song's path, which says
whether it comes back as loops or by staying in one sound. From the measures themselves, the bars of a song are found, and from the
bars its labelled structure, the same in every space (which in turn gives song walks their form, the songs' form measures
and sections of songs as points of their own). The measures also feed
**song summaries**, one vector of statistics per song, from which the Map places whole songs; the
summaries also carry each song's scaling exponents, how its loudness, brightness and eight other
frame series fluctuate within a bar or two, computed from the frames at analysis time.

Apart from all this, and only when asked, a trained network separates a song into its drums, bass, voice and the rest, whose
levels say [who plays](parts.md), and whose notes give the tune, the bass note and the chords. With a graphics card, a second one opens the rest into the [instruments](instruments.md) of the song, and the tune follows whichever leads. A third can listen to every part and write down [its notes](notes.md), finer than the program's own, for the pictures of the band. Where the parts play the same again is asked of their notes, and of the drums' hits. The [pictures of the band](portraits.md#the-band-wheel) are drawn from the levels of the parts, their notes and the moments at which these start. Walks can [let singers finish](walks.md#singers-finish), or [play the parts and instruments of different songs together](mixed-walks.md), as [one asks for, or as a song does](shaping-walks.md), and the player can [mix those of one song](mixing.md). Two smaller networks can listen for the [chords](chords.md) in the whole mix instead, better, and in songs that are not separated. Nothing else in the diagram depends on either.

Each box is explained on the pages of [How it works](index.md): the left half of the diagram in
[Analysis](analysis.md), the space in [Spaces, axes and layouts](spaces.md), and each reader of the
coordinates on its own page.

```mermaid
flowchart TB
    file(["Audio file"])
    file -->|"ffmpeg: mono, 22 050 Hz"| frames["Frames every 23 ms<br/>spectrum, mel bands, MFCC, onsets"]
    file --> pitch["Pitch<br/>notes C1–B7 (variable-Q)"]
    frames --> segments["Segments<br/>one per beat (librosa)"]
    pitch --> segments
    frames --> perc["Percussive part<br/>groove, drums' timbre and level"]
    perc --> segments
    file --> mod["Modulation<br/>how each band flickers, 1.5–48 Hz"]
    mod --> segments
    segments --> measures["Measures<br/>spectrum, harmony, pitch, bass, timbre,<br/>dynamics, register, percussion, modulation"]
    measures -.->|"below −50 dB"| silence["Silence<br/>left out of fits and searches"]
    measures --> space["Space<br/>weighted PCA of chosen measures"]
    measures --> summaries["Song summaries"]
    frames --> scaling["Scaling exponents<br/>DFA over 0.37–2 s"]
    scaling --> summaries
    space --> coords(["Coordinates of every segment"])
    summaries --> map["Songs as points (Map)"]
    coords --> states["Sound states"]
    coords --> layouts["3D layouts<br/>UMAP, densMAP, PaCMAP, t-SNE"]
    coords --> compare["Similarity, novelty,<br/>passages, alignment"]
    coords --> shadow["Shadow voice"]
    coords --> walks["Walks and song walks"]
    measures --> bars["Bars<br/>which beat is the first"]
    bars --> walks
    bars --> structure["Labelled structure<br/>(A B A B C B)"]
    measures --> structure
    structure --> walks
    structure --> form["Form measures,<br/>sections as points"]
    form --> map
    coords --> recurrence["Recurrence plots<br/>repeats, stays"]
    recurrence --> map
    file -.->|"optional: stereo, 44.1 kHz"| parts["A song in four parts<br/>drums, bass, voice, the rest"]
    parts -.->|"optional, on a card"| instruments["The instruments of the rest"]
    parts -.-> levels["Who plays, how loudly"]
    instruments -.-> levels
    parts -.-> lines["Tune, bass note"]
    parts -.->|"optional, on a card"| finer["The notes of the parts"]
    instruments -.-> finer
    finer -.->|"where an instrument leads"| lines
    instruments -.->|"who leads"| lines
    file -.->|"optional: heard by networks"| heard["Chords"]
    parts -.->|"otherwise, from their notes"| heard
    heard -.-> passages["Similar passages<br/>by chords"]
    heard -.-> walks
    parts -.-> mix["A mix of the song"]
    file -.-> mix
    instruments -.-> mix
    lines -.->|"who leads"| mix
    parts -.-> mixed["Walks that mix parts"]
    instruments -.-> mixed
    lines -.->|"who leads, the notes"| mixed
    levels -.->|"where singers pause"| walks
    heard -.-> mixed
    bars --> mixed
    finer -.->|"held notes, returns"| mixed
    structure -.->|"a song to be like"| mixed
    levels -.-> map
    parts -.-> again["What comes back<br/>of each part"]
    lines -.-> picture["Portrait of who leads"]
    finer -.-> band["Painted score,<br/>band wheel"]
    parts -.->|"otherwise"| band
    again -.-> map
```

---

[Contents](index.md) · [Analysis: from audio to measures](analysis.md) →
