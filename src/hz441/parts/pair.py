"""SCNet and Mega 53 together: the four parts, better separated, and the instruments of the rest.

The drums are SCNet's, the bass is the mean of the two, the voice is Mega 53's, and the rest is the song without these three.
What is left is the rest without its instruments. So the four parts add up to the song, and the instruments with what is left
add up to the rest, exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Protocol

import numpy as np

from . import SAMPLE_RATE
from .instruments import BASS, EXCERPT, VOICE, choose, excerpts
from .scnet import Engine, separate_blocks

PIECE = 20 * SAMPLE_RATE        # samples at once: Mega 53, which learnt from 10 s, loses quality in longer pieces
LEFT = "left"                   # the name of what is left of the rest


class Many(Protocol):
    """What runs Mega 53 (`mega.Mega`)."""
    def separate(self, piece: np.ndarray, parts) -> np.ndarray: ...
    def products(self, piece: np.ndarray) -> np.ndarray: ...


class Pair:
    def __init__(self, four: Engine, many: Many):
        self._four, self._many = four, many
        self.name = four.name

    def instruments(self, signal: np.ndarray) -> dict[str, tuple[int, ...]]:
        """The instruments of a stereo `signal` (2, samples) at 44.1 kHz, as `choose` gives them, from a few excerpts."""
        products = 0.0
        for start in excerpts(signal.shape[1]):
            piece = np.zeros((2, EXCERPT), np.float32)      # one length for all, as for the pieces
            sound = signal[:, start:start + EXCERPT]
            piece[:, :sound.shape[1]] = sound
            products = products + self._many.products(piece)
        return choose(products)

    def separate_blocks(self, signal: np.ndarray, instruments: dict[str, tuple[int, ...]],
                        progress: Callable[[int, int], None] | None = None) -> Iterator[np.ndarray]:
        """As `scnet.separate_blocks`, with rows for `PARTS`, the `instruments` and what is `LEFT`."""
        return separate_blocks(_Both(self._four, self._many, instruments), signal, progress, PIECE)


class _Both:
    """The two networks as the engine of one song, whose instruments are known."""
    def __init__(self, four: Engine, many: Many, instruments: dict[str, tuple[int, ...]]):
        self._four, self._many, self.name = four, many, four.name
        self._asked = [(BASS,), (VOICE,), *instruments.values()]

    def separate(self, piece: np.ndarray) -> np.ndarray:
        drums, bass, _, _ = self._four.separate(piece)          # in the order of `PARTS`
        its_bass, voice, *instruments = self._many.separate(piece, self._asked)
        bass = (bass + its_bass) / 2
        rest = piece - drums - bass - voice
        return np.stack([drums, bass, rest, voice, *instruments, rest - sum(instruments)])
