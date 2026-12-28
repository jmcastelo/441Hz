# GUI plan

441Hz is a desktop application only: no command line, no notebooks. Everything — adding
music, extracting features, fitting spaces, exploring — happens in the GUI. The library code
(`library`, `features`, `embedding`, `analysis`) stays free of Qt so it can be tested on its own;
the GUI is a layer on top of it.

## After M7

The milestones from ideas gathered after M7, all done. Each started with the riskiest part as a
short spike, so a dead end would show up before the rest was built. Order: M8 is small and settles
the window; M9 changes how data is organised, so it comes before the views that live inside it;
M10 and M11 share the frame-level analysis of one song; M12 builds on M11's meters; M13 adds a
view of whole songs.

## Contents

- [Stack and architecture](stack-and-architecture.md)
  - [Stack](stack-and-architecture.md#stack)
  - [Architecture](stack-and-architecture.md#architecture)
- Milestones (each usable on its own, building on the ones before)
  - [M1 – Explore the space (done)](m01.md)
  - [M2 – The pipeline in the GUI (done)](m02.md)
  - [M3 – Navigate by sound (done)](m03.md)
  - [M4 – Inside one song (done)](m04.md)
  - [M5 – Across songs (done)](m05.md)
  - [M6 – The library as a whole (done)](m06.md)
  - [M7 – Panels with QtAds (done)](m07.md)
  - [M8 – The 3D view as a panel, and several 3D views (done)](m08.md)
  - [M9 – Selections (done)](m09.md)
  - [M10 – Time (done)](m10.md)
  - [M11 – Meters (done)](m11.md)
  - [M12 – Listening side by side (done)](m12.md)
  - [M13 – The song map (done)](m13.md)
  - [M14 – Pitch across octaves (done)](m14.md)
  - [M15 – Shadow voice (done)](m15.md)
  - [M16 – Walks: songs made of other songs (done)](m16.md)
  - [M17 – Layouts that can be trusted (done)](m17.md)
  - [M18 – Several layouts per space (done)](m18.md)
  - [M19 – Context spaces: beats placed by the states around them (done)](m19.md)
  - [M20 – The circle of fifths and harmonic change (done)](m20.md)
  - [M21 – Song walks: walks with a form, a palette and a groove (done)](m21.md)
  - [M22 – A walk's timeline (done)](m22.md)
  - [M23 – Song form (done)](m23.md)
  - [M24 – Modulation (done)](m24.md)
  - [M25 – Song layouts: UMAP, densMAP, PaCMAP and t-SNE in the Map (done)](m25.md)
  - [M26 – Walks that hold their key (done)](m26.md)
  - [M27 – Statistics: a selection of songs in numbers (done)](m27.md)
  - [M28 – Recurrence: how songs return, stay and fluctuate (done)](m28.md)
  - [M29 – Portraits: a song as a picture, a library as a herbarium (done)](m29.md)
  - [M30 – Rhythm wheels: how a song moves, and a herbarium of grooves (done)](m30.md)
  - [M31 – Tapestries and key paths: a song's sounds in bars, its harmony as a line (done)](m31.md)
  - [M32 – Tunable chords: a song's repeats, found as the user chooses (done)](m32.md)
  - [M33 – Returns in the Song panel: the recurrence plot read with the chord options (done)](m33.md)
  - [M34 – Walks redesigned: jumps judged on chosen measures, one length in seconds, planning ahead (done)](m34.md)
  - [M35 – Beats that follow the tempo, to a song's very ends (done)](m35.md)
  - [M36 – Beats at their hits (done)](m36.md)
  - [M37 – Jitter: how tightly a song is played (done)](m37.md)
  - [M38 – The beats a rhythm takes to come round (done)](m38.md)
  - [M39 – Where the bar starts (done)](m39.md)
  - [M40 – Sections that begin on a bar (done)](m40.md)
  - [M41 – Phrases round the portrait (done)](m41.md)
  - [M42 – The tune (done)](m42.md)
  - [M43 – Who plays: a song in four parts (done)](m43.md)
  - [M44 – Tune, bass and chords from the parts (done)](m44.md)
  - [M45 – Walks that mix parts (done)](m45.md)
  - [M46 – More kinds of chords (done)](m46.md)
  - [M47 – Chords read with the song's other rounds (done)](m47.md)
  - [M48 – The instruments of the rest (done)](m48.md)
  - [M49 – Three pictures of the band (done)](m49.md)
  - [M50 – Songs side by side (done)](m50.md)
  - [M51 – Three more pictures of the band (done)](m51.md)
  - [M52 – Walks that hear who plays (done)](m52.md)
  - [M53 – A mixer in the player (done)](m53.md)
  - [M54 – One collection, and a library inside it (done)](m54.md)
  - [M55 – Faster and sharper tests](m55.md)
- [Remembered controls (done)](remembered-controls.md)
- [Open, decided and scale notes](open.md)
  - [Open](open.md#open)
  - [Ideas that need a new analysis](open.md#ideas-that-need-a-new-analysis)
  - [Decided](open.md#decided)
  - [Scale notes](open.md#scale-notes)
