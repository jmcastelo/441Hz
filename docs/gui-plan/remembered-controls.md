[Development notes (GUI plan)](index.md) › Remembered controls (done)

# Remembered controls (done)
An audit of every control against what is saved at quit. Newly saved, through `gui/persist.py`
(`remember(widget, key)`: restores now, saves on each change; QCheckBox, QComboBox by item data,
spin boxes, sliders, QSplitter, QTabWidget):
- Each 3D view (`views/<key>/…`): State map, Links, Colour, Cloud and its size, the cloud's songs
  (`cloud_from`, restored when the space's list is filled), Hide silence, Similar sounds, Follow
  playhead.
- Timelines: the follow window and the list/plots splitter. Song: section scale, splitter. States:
  both combos, splitter. Across songs: the tab, the counts, Same song too, Alignment path.
  Audition: mode, "each … s", Match loudness (restored after the handlers, so the mixer follows).
  The transport volume.
- Left transient: the Songs search and opened groups, Audition decks, the shadow on/off switch,
  Across's Follow playback (auditioning a match switches it off), the songs to compare, and the
  Fit, Layouts and Selection dialogs (filled from the spaces and selections themselves).
- Test: a window's controls changed, closed, a new window shows them (and the mixer, the path and
  the player follow).

---

← [M34 – Walks redesigned: jumps judged on chosen measures, one length in seconds, planning ahead (done)](m34.md) · [Contents](index.md) · [Open, decided and scale notes](open.md) →
