"""SCNet on a graphics card, by PyTorch (NVIDIA's cards, and AMD's with a ROCm build)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import PARTS
from .scnet import HOP, N_FFT, padding


class TorchEngine:
    def __init__(self, checkpoint: str | Path, device: str = "cuda"):
        import torch

        from .scnet_model import SCNet

        self._torch, self._device = torch, torch.device(device)
        self.name = torch.cuda.get_device_name(self._device) if self._device.type == "cuda" else device
        weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
        weights = weights.get("state", weights.get("state_dict", weights))
        net = SCNet()
        net.load_state_dict({name.removeprefix("module."): w for name, w in weights.items()})
        self._net = net.eval().to(self._device)

    def separate(self, piece: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            n = piece.shape[1]
            x = torch.from_numpy(piece).to(self._device)
            x = torch.nn.functional.pad(x, (0, padding(n)))
            ones = torch.ones(N_FFT, device=self._device)       # no window, as the network was trained
            spec = torch.stft(x, N_FFT, HOP, window=ones, center=True, normalized=True, return_complex=True)
            spec = torch.view_as_real(spec).permute(0, 3, 1, 2).reshape(1, 4, *spec.shape[1:])
            # Half precision is 1.6 times faster and sounds the same; a piece it cannot hold is done again in full.
            y = self._run(spec, half=self._device.type == "cuda")
            if not torch.isfinite(y).all():
                y = self._run(spec, half=False)
            y = y.reshape(len(PARTS) * 2, 2, *spec.shape[2:]).permute(0, 2, 3, 1).contiguous()
            out = torch.istft(torch.view_as_complex(y), N_FFT, HOP, window=ones, center=True, normalized=True)
            return out[:, :n].reshape(len(PARTS), 2, n).cpu().numpy()

    def _run(self, spec, half: bool):
        with self._torch.autocast(self._device.type, self._torch.float16, enabled=half):
            return self._net(spec)[0]
