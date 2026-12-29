"""Whole separated parts through Dettato (KobiMusic 2026), by PyTorch on a graphics card: which notes, from when to when, how sure.

A part goes through in windows of 8 s, one every 4 s, and what they say of a moment is averaged, the middle of a window counting
most. A window in which the part is silent is not looked at. The answers are then read as notes (`decoded`), as the author does.

A record that is not in tune with A 440 is played a little faster or slower first (`in_tune`), and the times are put right again:
otherwise one that is 30 cents off loses 14 of 100 right starts, and one that is 42 cents off 31.
The modules here import only NumPy when loaded, so that a Python made just for a graphics card can run them.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import numpy as np

from ..chords.weights import read_safetensors
from ..parts.engines import CARD, EngineInfo, card_name

SAMPLE_RATE = 16000
WINDOW, EVERY = 8 * SAMPLE_RATE, 4 * SAMPLE_RATE        # samples
FRAME = 320                     # samples of an answer: 20 ms
KEYS, LOWEST = 88, 21           # what it can hear: the keys of a piano, from this MIDI number on
BATCH = 4                       # windows at once: 3.4 GB of the card's memory. Twice as many are 9 % faster, but two processes gain more

# Of the answers, for the first and the second voice on a key: how likely a note has to start, or to end, and how likely it has to go on
STARTS, ENDS, GOES_ON = (0.25, 0.3), 0.3, 0.4
APART = 3                       # frames: of two starts nearer than this only the likelier counts
SHORTEST = 0.02                 # s

CENTS, SURE = 10.0, 0.12        # a part is brought in tune if it is so far off, and that so clearly


def available() -> list[EngineInfo]:
    """The graphics card, if this Python can run the network on it: with PyTorch, and with soxr, which brings a part in tune."""
    card = card_name() if find_spec("soxr") is not None else None
    return [] if card is None else [EngineInfo(CARD, card)]


# --- what is in the answers -----------------------------------------------------------------------

def _peaks(p: np.ndarray, least: float) -> np.ndarray:
    """Where each column of `p` has a maximum of at least so much; of equal neighbours the first."""
    around = np.pad(p, ((1, 1), (0, 0)), constant_values=-1)
    return (p >= least) & (p > around[:-2]) & (p >= around[2:])


def _between(p: np.ndarray, at: np.ndarray, key: int) -> np.ndarray:
    """How far from the middle of its frame each peak lies, by its two neighbours, in frames."""
    here = p[at, key]
    before, after = (p[np.clip(at + by, 0, len(p) - 1), key] for by in (-1, 1))
    steep = 2 * (here - np.minimum(before, after))
    return np.clip(np.divide(after - before, steep, out=np.zeros_like(here), where=steep > 1e-6), -0.5, 0.5)


def decoded(chances: np.ndarray) -> np.ndarray:
    """(notes, 4): start and end (s), pitch (MIDI) and how sure, in the order of their starts, from the `chances` (6, frames, `KEYS`):
    that a note starts, sounds and ends, for the first voice on each key and for a second one.

    A note starts at each peak of the first. It ends at the next peak of the last, or where it no longer sounds for two frames, or
    where the same key is struck again, whichever comes first."""
    found, frames = [np.zeros((0, 4))], chances.shape[1]
    for (start, sounds, end), least in zip(chances.astype(np.float64).reshape(2, 3, frames, KEYS), STARTS):
        starts, ends = _peaks(start, least), _peaks(end, ENDS)
        quiet = sounds < GOES_ON
        quiet[:-1] &= quiet[1:]
        for key in np.flatnonzero(starts.any(axis=0)).tolist():
            at = _apart(np.flatnonzero(starts[:, key]), start[:, key])
            silent, over = (np.append(np.flatnonzero(x[:, key]), frames) for x in (quiet, ends))
            again = np.append(at[1:], frames)
            silent, over = silent[np.searchsorted(silent[:-1], at + 1)], over[np.searchsorted(over[:-1], at + 2)]
            first = np.maximum(at + _between(start, at, key), 0)
            last = np.where(silent <= again, silent - 0.5, again + np.append(_between(start, at[1:], key), 0))
            ended = (over < frames) & (over <= np.minimum(silent, again))
            last[ended] = over[ended] + _between(end, over[ended], key)
            sure = start[np.clip(np.round(first).astype(int), 0, frames - 1), key]
            on, off = first * FRAME / SAMPLE_RATE, last * FRAME / SAMPLE_RATE
            found.append(np.column_stack((on, np.maximum(off, on + SHORTEST), np.full(len(at), LOWEST + key), sure)))
    notes = np.concatenate(found)
    return notes[np.lexsort((notes[:, 2], notes[:, 1], notes[:, 0]))]


def _apart(at: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """The frames `at` without those within `APART` of a likelier one that stays."""
    if len(at) < 2 or np.diff(at).min() > APART:
        return at
    stays = np.ones(len(at), bool)
    for i in np.argsort(-chance[at]):
        if stays[i]:
            near = np.abs(at - at[i]) <= APART
            near[i] = False
            stays &= ~near
    return at[stays]


# --- in tune --------------------------------------------------------------------------------------

def tuning(signal: np.ndarray, size: int = 8192, hop: int = 1024) -> tuple[float, float]:
    """(how many cents above A 440 a sound is tuned, −50 to 50; how clearly, 0 to 1).

    In each piece the strongest pitches are looked for, each by its first six harmonics, and it is asked how far from the nearest
    note of a piano they lie: the mean of that, on a circle on which 100 cents are one turn."""
    if len(signal) < size:
        return 0.0, 0.0
    pieces = np.lib.stride_tricks.sliding_window_view(signal, size)[::hop]
    cents = np.arange(1200 * np.log2(65 / 440), 1200 * np.log2(1000 / 440), 5.0)
    window, total = np.hanning(size).astype(np.float32), 0j
    weight = 0.0
    for some in np.array_split(pieces, range(512, len(pieces), 512)):
        spectrum = np.sqrt(np.abs(np.fft.rfft(some * window, axis=1))).T.astype(np.float32)
        strong = np.zeros((len(cents), len(some)), np.float32)
        for h in range(1, 7):
            at = h * 440 * 2 ** (cents / 1200) * size / SAMPLE_RATE
            low = at.astype(int)
            part = (at - low)[:, None].astype(np.float32)
            strong += 0.85 ** (h - 1) * ((1 - part) * spectrum[low] + part * spectrum[low + 1])
        before, here, after = strong[:-2], strong[1:-1], strong[2:]
        i, t = np.nonzero((here > before) & (here >= after) & (here > strong.max(axis=0) / 2))
        a, b, c = before[i, t], here[i, t], after[i, t]
        exact = cents[i + 1] + 5.0 * np.clip((a - c) / (2 * (a - 2 * b + c) - 1e-12), -1, 1)
        total += (b * np.exp(2j * np.pi * exact / 100)).sum()
        weight += float(b.sum())
    return (float(np.angle(total) * 50 / np.pi), float(np.abs(total) / weight)) if weight > 0 else (0.0, 0.0)


def in_tune(signal: np.ndarray, song: float | None = None) -> tuple[np.ndarray, float]:
    """A mono `signal` in tune with A 440, and how many times faster it goes for that; as it is if it is in tune, or if one cannot tell.

    `song`: how many cents off the whole song is, if that is known. A part tells more exactly, but one that is half a semitone off may be
    called sharp and another flat, and then they would lie a semitone apart: the song says which of the two."""
    cents, clearly = tuning(signal)
    if clearly < SURE:
        cents = song or 0.0
    elif song is not None:
        cents += 100 * round((song - cents) / 100)
    if abs(cents) < CENTS:
        return signal, 1.0
    import soxr

    faster = 2.0 ** (-cents / 1200)
    return soxr.resample(signal, SAMPLE_RATE, SAMPLE_RATE / faster, quality="HQ").astype(np.float32), faster


# --- the network ----------------------------------------------------------------------------------

def windows(samples: int, sounds: np.ndarray, step: int) -> list[int]:
    """Where the windows start that are looked at, in samples, the first before the sound does and the last reaching its end: those in
    which it `sounds`, which says so for every `step` samples."""
    heard = np.append(0, np.cumsum(sounds))
    return [a for a in range(-WINDOW // 2, samples, EVERY)
            if heard[min(-(-(a + WINDOW) // step), len(sounds))] > heard[min(max(a, 0) // step, len(sounds))]]


class Dettato:
    def __init__(self, weights: str | Path, device: str = "cuda"):
        import torch

        from .dettato_model import Dettato as Network

        self._torch, self._device = torch, torch.device(device)
        self.name = torch.cuda.get_device_name(self._device) if self._device.type == "cuda" else "the processor"
        net = Network()
        net.load_state_dict({name: torch.from_numpy(w.copy()) for name, w in read_safetensors(weights)[0].items()})
        self._net = net.prepare().eval().to(self._device)
        self._counts = torch.hann_window(WINDOW // FRAME + 2, periodic=False)[1:-1].to(self._device)

    def chances(self, signal: np.ndarray, starts: list[int]) -> np.ndarray:
        """(6, frames, `KEYS`): that a note starts, sounds and ends, for the first and the second voice on each key, from the windows
        of a mono `signal` that begin at `starts`; nothing anywhere else."""
        torch, each = self._torch, WINDOW // FRAME
        frames = -(-len(signal) // FRAME)
        total = torch.zeros(6, frames + 2 * each, KEYS, device=self._device)        # (a window may begin before it and end after it)
        weight = torch.zeros(frames + 2 * each, device=self._device)
        around = np.pad(signal.astype(np.float32), WINDOW)
        for i in range(0, len(starts), BATCH):
            some = starts[i:i + BATCH]
            sound = torch.from_numpy(np.stack([around[a + WINDOW:a + 2 * WINDOW] for a in some])).to(self._device)
            with torch.inference_mode():
                for a, own in zip(some, torch.sigmoid(self._run(sound).float())):
                    at = slice(a // FRAME + each, a // FRAME + 2 * each)
                    total[:, at] += own * self._counts[:, None]
                    weight[at] += self._counts
        return (total / weight.clamp(min=1e-6)[:, None])[:, each:each + frames].cpu().numpy()

    def _run(self, sound):
        """The network's scores. On a card in half precision; what that cannot hold is done again in full. Never in bfloat16, in which the
        author runs it: it hangs some cards."""
        torch = self._torch
        if self._device.type == "cuda":
            with torch.autocast("cuda", torch.float16):
                scores = self._net(sound)
            if torch.isfinite(scores).all():
                return scores
        return self._net(sound)

    def notes(self, signal: np.ndarray, faster: float = 1.0, sounds: np.ndarray | None = None, step: int = SAMPLE_RATE // 10) -> np.ndarray:
        """(notes, 4): start and end (s), pitch and how sure, of a mono `signal` that goes so many times `faster` than the record
        (`in_tune`). `sounds`: whether the part is heard, for every `step` samples of the record; what lies where it is not is left out."""
        if sounds is None:
            sounds = np.ones(-(-round(len(signal) * faster) // step), bool)
        found = decoded(self.chances(signal, windows(len(signal), sounds, max(round(step / faster), 1))))
        found[:, :2] *= faster
        return found[_heard(found, sounds, step / SAMPLE_RATE)]


def _heard(notes: np.ndarray, sounds: np.ndarray, step: float) -> np.ndarray:
    """Which of the `notes` begin, last or end where something `sounds`."""
    heard = np.append(0, np.cumsum(sounds))
    first, last = (np.clip(x, 0, len(sounds)).astype(int) for x in (np.floor(notes[:, 0] / step) - 1, np.floor(notes[:, 1] / step) + 2))
    return heard[last] > heard[first]
