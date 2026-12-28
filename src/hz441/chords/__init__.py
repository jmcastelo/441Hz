"""The chords of a recording, heard by two small trained networks: BTC and Tsumugi-Chords.

Optional: they need their files, downloaded on request. BTC runs on the processor and needs nothing installed; Tsumugi
needs PyTorch, and is quick on a graphics card.

- `models`: the networks' files: where they come from and under which licences.
- `weights`: their numbers, read as plain numbers: nothing in a downloaded file is ever run.
- `btc`: BTC and the spectrum it reads, in NumPy (from ChordMini's code, MIT licence).
- `tsumugi`: a whole song through Tsumugi, in windows.
- `tsumugi_model`: the network for PyTorch (from its author's code, MIT licence).
- `store`: what they heard, on the disk.
- `run`: many songs, in processes of their own (it belongs to the program, not to a Python made for a card).

Both give the chances of `CLASSES` chords against time: ten kinds on each of the twelve roots, and no chord. Tsumugi also says which
note lies lowest (`NOTES`).

The modules here, but for `run`, import only NumPy and each other when loaded (librosa when BTC's spectrum is made, PyTorch when Tsumugi is
opened), so that a Python made just for a graphics card can run Tsumugi without the rest of 441Hz.
"""

# The kinds of chords, in the order of the classes: class 12 * kind + root, with root 0 for C.
KINDS = ("maj", "min", "7", "min7", "maj7", "6", "min6", "dim", "aug", "sus")
NO_CHORD = 12 * len(KINDS)
CLASSES = NO_CHORD + 1
NOTES = 13                  # of what may lie lowest: the twelve pitch classes from C on, and none
