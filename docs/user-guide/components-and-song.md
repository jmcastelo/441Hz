[User guide](index.md) › Components and Song

# Components and Song

## Components

What the current space's components (16 unless the space was fitted with another number) are made
of. The title says how much of the variation they explain together.

- **Top**: for each component, the share of each measure in it (stacked bars). A component mostly
  made of harmony follows chords and key; one made of spectrum and timbre follows instrumentation.
- **Bottom**: how each component correlates with the single measures (red = rises with it,
  blue = falls). This names components: one strongly red on loudness is a loudness axis.
- **Hover** a component for details (its share of the variation, main measures, strongest
  correlations); **click** it for a menu that shows it on X, Y or Z of the 3D view you used last.

## Song

The focused song (or, when none is or it is not in the current space, the first checked one),
seen from inside.

- **Self-similarity matrix** (left): both axes are time; a bright point at (x, y) means the
  moments x and y sound alike. Repeated sections show as bright squares and diagonal stripes
  parallel to the main diagonal.
- **State strip**: the sound state of every moment, in the state colours.
- **Novelty**: how much the sound changes around each moment. Its peaks, marked by dashed orange
  lines across all strips, are the boundaries between sections. **Section scale** (default 10 s)
  sets how long a passage must be to count as a section (2 to 60 s): smaller finds more, shorter
  sections.
- Every view follows the playhead; **click** anywhere to play from that moment. Scroll and drag
  zoom and move in time, in the matrix and the strips.

The spectrogram and every other measure over time are in [Timelines](timelines.md#timelines).

---

← [Selections and the Songs panel](selections-and-songs.md) · [Contents](index.md) · [Timelines](timelines.md) →
