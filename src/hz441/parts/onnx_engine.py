"""SCNet on the processor, by ONNX Runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import PARTS
from .scnet import istft, padding, stft


class OnnxEngine:
    name = "processor"

    def __init__(self, model: str | Path, threads: int = 1, session=None):
        if session is None:
            import onnxruntime as ort

            ort.disable_telemetry_events()      # only Windows builds have any
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.log_severity_level = 3
            session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self._session = session

    def separate(self, piece: np.ndarray) -> np.ndarray:
        n = piece.shape[1]
        spec = stft(np.pad(piece, ((0, 0), (0, padding(n)))))
        # In: (1, 4, bins, frames), the real and imaginary parts of the left channel, then the right's.
        # Out: (8, bins, frames, 2), the two channels of each part in turn, real and imaginary last.
        x = np.stack([spec[0].real, spec[0].imag, spec[1].real, spec[1].imag])[None].astype(np.float32)
        y = self._session.run(None, {"spec": x})[0]
        if y.shape != (len(PARTS) * 2, *spec.shape[1:], 2):
            raise ValueError(f"the network gave an array of an unexpected shape, {y.shape}")
        return istft((y[..., 0] + 1j * y[..., 1]).reshape(len(PARTS), 2, *spec.shape[1:]), n)
