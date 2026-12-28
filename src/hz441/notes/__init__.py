"""The notes of a song's separated parts, heard by a trained network: Dettato (M56).

Optional: it needs its file, downloaded on request, a graphics card and PyTorch, and songs that have been separated.

- `models`: the network's file: where it comes from and under which licence.
- `dettato`: a part through the network, in windows, and its answers read as notes.
- `dettato_model`: the network for PyTorch (after its author's code, Apache 2.0).
- `song`: all the parts of a song; they are kept beside its parts (`parts.store`).
- `rules`: which of the notes count, and how a voice and a bass are read.
- `run`: many songs, in processes of their own (it belongs to the program, not to a Python made for a card).

The notes that 441Hz finds by itself are in `features.part_notes`: at every quarter of a beat, and without a card.
The modules here, but for `run`, import only NumPy and each other when loaded, so that a Python made just for a graphics card can run
them without the rest of 441Hz.
"""
