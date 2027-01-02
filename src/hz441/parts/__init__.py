"""A song in four parts: drums, bass, voice and the rest, separated by a small trained network (SCNet). On a graphics card
a larger one beside it (Mega 53) separates them better, and the instruments of the rest.

Optional: it needs ONNX Runtime (`pip install .[parts]`, on the processor) or PyTorch (on a graphics card),
and the network's file, downloaded on request.

- `models`: the network's files: where they come from, their check, their download.
- `engines`: what can run the network here; `open_engine`.
- `scnet`: a whole song in pieces, joined; the spectrogram the network reads.
- `onnx_engine`, `torch_engine`: the network on the processor and on a graphics card.
- `instruments`: which ones a song has, from a few excerpts; `mega`: Mega 53 on a graphics card; `pair`: the two networks.
- `voices`: whether a song has backing voices beside the lead.
- `store`: the parts on the disk, with their levels.
- `run`, `worker`: many songs, in processes of their own (`run` belongs to the program, not to that Python).
- `scnet_model`, `mega_model`: the networks for PyTorch (from their authors' code, MIT licence).

The modules here, but for `run`, import only NumPy and each other when loaded (the engines' libraries when an engine is opened), so
that a Python made just for a graphics card can run them without the rest of 441Hz.
"""

PARTS = ("drums", "bass", "rest", "voice")      # in the order the network gives them
SAMPLE_RATE = 44100
