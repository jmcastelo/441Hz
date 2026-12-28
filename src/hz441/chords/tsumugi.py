"""Whole songs through Tsumugi-Chords (anime-song 2026), by PyTorch, on a graphics card or on the processor.

A song goes through in windows of 30 s, each keeping its middle 20 s: the 5 s on either side are there to be heard.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from ..parts.engines import CARD, PROCESSOR, EngineInfo, card_name
from . import CLASSES, KINDS, NO_CHORD, NOTES
from .weights import read_safetensors

SAMPLE_RATE = 25600
RATE = 25                       # answers a second
FIRST = 0.0                     # s: where the first one starts
WINDOW, CONTEXT = 30 * RATE, 5 * RATE           # answers
EACH = SAMPLE_RATE // RATE      # samples of an answer
LEAST = 1e-6                    # added to every chance, so that one moment cannot rule a chord out for a whole beat

# The network's 62 qualities, in its order, as the kinds of 441Hz: notes added further up are left out, and what has no kind of
# its own goes to the nearest (a fifth alone to the major chord, as in the most annotations; a diminished seventh to dim).
_ITS_KINDS = (
    "maj", "maj", "maj", "min", "dim", "aug", "sus", "sus", "6", "7", "maj7", "min6", "min7", "min", "7", "dim",
    "aug", "aug", "sus", "dim", "maj", "min", "6", "7", "7", "7", "7", "7", "7", "7", "maj7", "maj7", "maj7",
    "maj7", "min6", "min7", "min7", "min7", "min7", "min", "min", "aug", "aug", "maj", "dim", "7", "7", "7",
    "7", "7", "7", "7", "7", "7", "7", "min7", "min7", "maj7", "maj7", "7", "7", "maj7",
)


def available() -> list[EngineInfo]:
    """What this Python can run the network on, the fastest first; empty without PyTorch."""
    if find_spec("torch") is None:
        return []
    card = card_name()
    return [EngineInfo(CARD, card)] * (card is not None) + [EngineInfo(PROCESSOR, "the processor")]


def pieces(frames: int) -> list[tuple[int, int, int]]:
    """The windows of a song of so many answers: where each starts, and the first and last answer kept of it."""
    core = WINDOW - 2 * CONTEXT
    return [(min(max(0, a - CONTEXT), max(0, frames - WINDOW)), a, min(a + core, frames)) for a in range(0, frames, core)]


class Tsumugi:
    def __init__(self, weights: str | Path, device: str = "cuda", threads: int = 0):
        import torch

        from .tsumugi_model import DETAIL, TsumugiChords

        self._torch, self._device = torch, torch.device(device)
        card = self._device.type == "cuda"
        self.name = torch.cuda.get_device_name(self._device) if card else "the processor"
        if threads and not card:
            torch.set_num_threads(threads)
        self._batch = 2 if card else 1        # (more would take more of the card's memory, and no less time)
        net = TsumugiChords()
        net.load_state_dict({name: torch.from_numpy(w.copy()) for name, w in read_safetensors(weights)[0].items()})
        self._net = net.eval().to(self._device)
        into = torch.zeros(DETAIL, CLASSES)
        for k, kind in enumerate(_ITS_KINDS):
            for root in range(12):
                into[12 * k + root, 12 * KINDS.index(kind) + root] = 1
        into[DETAIL - 1, NO_CHORD] = 1
        self._into = into.to(self._device)

    def chances(self, signal: np.ndarray, progress: Callable[[int, int], None] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The logarithms of the chances of each chord, (answers, `CLASSES`), and of each note as the lowest, (answers, `NOTES`:
        the pitch classes from C on, and none), `RATE` a second, from a stereo `signal` (2, samples) at `SAMPLE_RATE`.
        `progress(windows done, windows)` may raise to stop."""
        torch = self._torch
        frames = max(signal.shape[1] // EACH, 1)
        signal = np.pad(signal, ((0, 0), (0, max(0, WINDOW * EACH - signal.shape[1]))))
        todo = pieces(frames)
        out = np.empty((frames, CLASSES + NOTES), np.float32)
        for k in range(0, len(todo), self._batch):
            if progress is not None:
                progress(k, len(todo))
            some = todo[k:k + self._batch]
            sound = np.stack([signal[:, s * EACH:(s + WINDOW) * EACH] for s, _, _ in some]).astype(np.float32)
            with torch.inference_mode():
                scores = self._run(torch.from_numpy(sound).to(self._device))
                chords, lowest = scores.float().split([self._into.shape[0], NOTES], -1)
                chances = torch.cat((torch.softmax(chords, -1) @ self._into, torch.softmax(lowest, -1)), -1)
                chances = torch.log(chances + LEAST).cpu().numpy()
            for (start, first, last), own in zip(some, chances):
                out[first:last] = own[first - start:last - start]
        if progress is not None:
            progress(len(todo), len(todo))
        return out[:, :CLASSES], out[:, CLASSES:]

    def _run(self, sound):
        """The network's scores. On a card in half precision, nearly twice as fast and with the same chords; what it cannot hold
        is done again in full. Never in bfloat16, which is reported to hang some cards and rounds more."""
        torch = self._torch
        if self._device.type == "cuda":
            with torch.autocast("cuda", torch.float16):
                scores = self._net(sound)
            if torch.isfinite(scores).all():
                return scores
        return self._net(sound)
