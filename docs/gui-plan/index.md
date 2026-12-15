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
- Milestones
  - [M1–M7 – The first milestones (done)](m01-m07.md)
    - [M1 – Explore the space (done)](m01-m07.md#m1--explore-the-space-done)
    - [M2 – The pipeline in the GUI (done)](m01-m07.md#m2--the-pipeline-in-the-gui-done)
    - [M3 – Navigate by sound (done)](m01-m07.md#m3--navigate-by-sound-done)
    - [M4 – Inside one song (done)](m01-m07.md#m4--inside-one-song-done)
    - [M5 – Across songs (done)](m01-m07.md#m5--across-songs-done)
    - [M6 – The library as a whole (done)](m01-m07.md#m6--the-library-as-a-whole-done)
    - [M7 – Panels with QtAds (done)](m01-m07.md#m7--panels-with-qtads-done)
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
- [Remembered controls (done)](remembered-controls.md)
- [Open, decided and scale notes](open.md)
  - [Open](open.md#open)
  - [Decided](open.md#decided)
  - [Scale notes](open.md#scale-notes)
