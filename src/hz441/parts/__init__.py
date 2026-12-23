"""A song in four parts: drums, bass, voice and the rest, separated by a small trained network (SCNet).

Optional: it needs ONNX Runtime (`pip install .[parts]`, on the processor) or PyTorch (on a graphics card),
and the network's file, downloaded on request.

- `models`: the network's files: where they come from, their check, their download.
- `engines`: what can run the network here; `open_engine`.
- `scnet`: a whole song in pieces, joined; the spectrogram the network reads.
- `onnx_engine`, `torch_engine`: the network on the processor and on a graphics card.
- `scnet_model`: the network for PyTorch (from its author's code, MIT licence).

The modules here import only NumPy and each other when loaded (the engines' libraries when an engine is opened), so
that a Python made just for a graphics card can run them without the rest of 441Hz.
"""

PARTS = ("drums", "bass", "rest", "voice")      # in the order the network gives them
SAMPLE_RATE = 44100
