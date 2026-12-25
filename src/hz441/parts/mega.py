"""Mega 53 on a graphics card, by PyTorch: any of its 53 instruments from a piece of a song."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


class Mega:
    def __init__(self, checkpoint: str | Path, device: str = "cuda"):
        import torch

        from .mega_model import BSRoformer

        self._torch, self._device = torch, torch.device(device)
        self._net = BSRoformer(torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)).eval().to(self._device)

    def separate(self, piece: np.ndarray, parts: Sequence[Sequence[int]]) -> np.ndarray:
        """Each of the `parts` (its outputs added up) of a stereo piece (2, samples) at 44.1 kHz: (parts, 2, samples)."""
        torch = self._torch
        with torch.inference_mode():
            y = self._run(piece, lambda sounds: torch.stack([sum(sounds(o) for o in outputs) for outputs in parts]))
            return y.cpu().numpy()

    def products(self, piece: np.ndarray) -> np.ndarray:
        """All the outputs of a piece and the piece itself, each multiplied by each and added up: (outputs + 1, the same)."""
        torch = self._torch
        with torch.inference_mode():
            mix = torch.from_numpy(piece).to(self._device).flatten()
            y = self._run(piece, lambda sounds: torch.stack([sounds(o).flatten() for o in range(len(self._net.heads))] + [mix]))
            return (y @ y.T).double().cpu().numpy()

    def _run(self, piece: np.ndarray, gather):
        """gather(sounds), where sounds(k) is the output k, one at a time so that they need not all lie on the card at once.
        In half precision; a piece it cannot hold is done again in full."""
        torch = self._torch
        x = torch.from_numpy(piece).to(self._device)

        def once(half: bool):
            with torch.autocast(self._device.type, torch.float16, enabled=half):
                heard = self._net.hear(x)
                return gather(lambda k: self._net.sound(heard, k, x.shape[1]))

        if self._device.type == "cuda" and torch.isfinite(y := once(half=True)).all():
            return y
        self._net.float()
        try:
            return once(half=False)
        finally:
            self._net.half()
