"""The notes of a whole separated song by Dettato: its bass, its voice, the rest and its instruments, one after the other; and those of
the lead and of the backing voices, if it has any."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..audio import load_audio
from ..parts import PARTS
from ..parts import SAMPLE_RATE as PARTS_RATE
from ..parts.pair import LEFT
from ..parts.store import STEP, PartsStore
from ..parts.voices import BACKING, LEAD_VOICE
from . import dettato, rules

NO_NOTES = ("drums", LEFT)              # the drums have hits, and what is left of the rest may be anything
LEVEL = STEP * dettato.SAMPLE_RATE // PARTS_RATE        # samples of a level here


class SongReader:
    def __init__(self, weights: str | Path, store: PartsStore, device: str = "cuda"):
        self.network, self.store = dettato.Dettato(weights, device), store

    def read(self, song: int, tuning: float | None = None, progress: Callable[[int, int], None] | None = None) -> None:
        """Hear the notes of a separated `song` and keep them in the store, with those it has already: only the parts that lack theirs are
        listened to. `tuning`: how many cents off the whole song is, if that is known. `progress(parts done, parts)` may raise to stop."""
        levels = self.store.levels(song)
        parts = dict(zip(PARTS, levels))
        if instruments := self.store.instruments(song):
            parts |= zip(instruments, self.store.instrument_levels(song))
        if voices := self.store.voices(song):
            parts |= zip(voices, self.store.voice_levels(song))
        found = self.store.all_played(song, parts)
        heard = {part: rules.sounds(level, levels[-1]) for part, level in parts.items() if part not in (*NO_NOTES, *found)}

        def sound(part: str) -> tuple[np.ndarray, float] | None:
            if not heard[part].any():
                return None
            return dettato.in_tune(self._signal(song, part), tuning)

        with ThreadPoolExecutor(1) as ahead:            # the next part is read and tuned while the card hears this one
            for k, (part, coming) in enumerate(zip(heard, ahead.map(sound, heard))):
                if progress is not None:
                    progress(k, len(heard))
                found[part] = np.zeros((0, 4)) if coming is None else self.network.notes(*coming, heard[part], LEVEL)
        self.store.save_played(song, found)
        if progress is not None:
            progress(len(heard), len(heard))

    def _signal(self, song: int, part: str) -> np.ndarray:
        """The sound of a part; of the lead, which has no file, the voice without the others."""
        if part != LEAD_VOICE:
            return load_audio(self.store.sound(song, part), dettato.SAMPLE_RATE)
        voice, others = (load_audio(self.store.sound(song, name), dettato.SAMPLE_RATE) for name in ("voice", BACKING))
        return voice - others
