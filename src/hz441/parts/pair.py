"""SCNet and Mega 53 together: the four parts, better separated, and the instruments of the rest.

The drums are SCNet's, the bass is the mean of the two, the voice is Mega 53's, and the rest is the song without these three.
What is left is the rest without its instruments. So the four parts add up to the song, and the instruments with what is left
add up to the rest, exactly. The backing voices are Mega 53's, and the lead is the voice without them (`voices`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Protocol

import numpy as np

from . import SAMPLE_RATE
from .instruments import BACK, BASS, EXCERPT, VOICE, choose, excerpts
from .scnet import FADE, Engine, separate_blocks, starts
from .voices import WINDOW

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
        """As `scnet.separate_blocks`, with rows for `PARTS`, the `instruments`, what is `LEFT` and the backing voices."""
        return separate_blocks(_Both(self._four, self._many, instruments), signal, progress, PIECE)

    def voice_blocks(self, signal: np.ndarray, sings: np.ndarray,
                     progress: Callable[[int, int], None] | None = None) -> Iterator[np.ndarray]:
        """The same with rows for the backing voices and the whole voice alone, for a song that has all the others. Pieces in which
        nobody `sings`, as `voices.sings` says it, are not heard: they are silence here."""
        half = WINDOW * SAMPLE_RATE // 10
        heard = [bool(sings[start // half:-(-(start + PIECE) // half)].any()) for start in starts(signal.shape[1], PIECE, FADE)]
        return separate_blocks(_Voices(self._many, heard), signal, progress, PIECE)


class _Both:
    """The two networks as the engine of one song, whose instruments are known."""
    def __init__(self, four: Engine, many: Many, instruments: dict[str, tuple[int, ...]]):
        self._four, self._many, self.name = four, many, four.name
        self._asked = [(BASS,), (VOICE,), (BACK,), *instruments.values()]

    def separate(self, piece: np.ndarray) -> np.ndarray:
        drums, bass, _, _ = self._four.separate(piece)          # in the order of `PARTS`
        its_bass, voice, backing, *instruments = self._many.separate(piece, self._asked)
        bass = (bass + its_bass) / 2
        rest = piece - drums - bass - voice
        return np.stack([drums, bass, rest, voice, *instruments, rest - sum(instruments), backing])


class _Voices:
    """The larger network as the engine for the voices of one song, whose pieces come in their order."""
    name = "voices"

    def __init__(self, many: Many, heard: list[bool]):
        self._many, self._heard = many, iter(heard)

    def separate(self, piece: np.ndarray) -> np.ndarray:
        return self._many.separate(piece, [(BACK,), (VOICE,)]) if next(self._heard) else np.zeros((2, *piece.shape), np.float32)
