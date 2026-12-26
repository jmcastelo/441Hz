"""Listening to several songs side by side: decks, excerpts, loudness matching and the mixer.

A *deck* holds a song, a cue point and optionally a loop. Its audio is an excerpt decoded around the
cue (two minutes, stereo, 44.1 kHz). The `Mixer` renders blocks of samples for the audio device:

- **switch**: one deck sounds at a time; switching keeps the offset from each cue (or, for two
  aligned decks, jumps to the moment the alignment path matches), with a 10 ms crossfade;
- **sequence**: each deck in turn for a given number of seconds, from its cue, round and round;
- **mix**: all decks together, each with volume, pan, mute and solo.

Every deck has an *origin*, the sample at which its offset from the cue was zero; modes differ only
in how they set origins and gains. Alignment never resamples audio (no pitch change): it only
decides where a deck resumes. Loudness matching brings every excerpt to the same loudness, since
the louder of two otherwise tends to sound better.

No Qt here; the panel runs the mixer in an audio thread (`gui/audition_panel.py`).
"""

from __future__ import annotations

import itertools
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import DecodeError, ffmpeg_input, go_to

SR = 44100
EXCERPT_SECONDS = 120.0       # decoded after the cue
PRE_SECONDS = 2.0             # decoded before it (aligned decks may resume a little earlier)
RAMP = int(0.010 * SR)        # crossfade when gains change
EDGE = int(0.004 * SR)        # fade at loop and excerpt boundaries (against clicks)
MAX_DECKS = 6
TARGET_DB = -20.0             # loudness every excerpt is brought to
GAIN_LIMITS = (-24.0, 12.0)   # dB
LOUDNESS_SECONDS = 30.0       # measured over the loop, or this long from the cue
MODES = ("switch", "sequence", "mix")

_ids = itertools.count(1)


def decode_excerpt(path: str | Path, start: float, seconds: float) -> np.ndarray:
    """Stereo int16 samples (n, 2) at 44.1 kHz from `start` (s), at most `seconds` long."""
    path = Path(path)
    start = max(0.0, float(start))
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", *ffmpeg_input(path, start, seconds),
               "-map", "0:a:0", "-ac", "2", "-ar", str(SR), "-f", "s16le", "-"]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            msg = proc.stderr.decode(errors="replace").strip().splitlines()
            raise DecodeError(msg[-1] if msg else f"ffmpeg failed on {path}")
        return np.frombuffer(proc.stdout, dtype=np.int16).reshape(-1, 2).copy()
    import soundfile as sf

    with sf.SoundFile(str(path)) as f:
        go_to(f, int(start * f.samplerate))
        data = f.read(int(seconds * f.samplerate), dtype="float32", always_2d=True)
        sr = f.samplerate
    data = np.repeat(data, 2, axis=1) if data.shape[1] == 1 else data[:, :2]
    if sr != SR:
        import librosa

        data = librosa.resample(data.T, orig_sr=sr, target_sr=SR).T
    return (np.clip(data, -1, 1) * 32767).astype(np.int16)


def loudness_db(x: np.ndarray, sr: int = SR) -> float | None:
    """Gated loudness in dB of a signal (n, channels): mean power of 0.4 s blocks, leaving out
    near-silence and blocks 10 dB below the average (as in EBU R128, without its weighting filter)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    block = int(0.4 * sr)
    n = len(x) // block
    if n == 0:
        return None
    power = (x[:n * block].reshape(n, block) ** 2).mean(axis=1)
    db = 10 * np.log10(np.maximum(power, 1e-12))
    keep = db > -70
    if not keep.any():
        return None
    gate = 10 * np.log10(power[keep].mean()) - 10
    keep &= db > gate
    return float(10 * np.log10(power[keep].mean()))


KNEE = 0.8                      # of full scale: louder peaks are bent


def soft_clip(x: np.ndarray, knee: float = KNEE) -> np.ndarray:
    """Unchanged below `knee`; above it, bent smoothly so the output never exceeds 1."""
    a = np.abs(x)
    over = a > knee
    if over.any():
        x = x.copy()
        x[over] = np.sign(x[over]) * (knee + (1 - knee) * np.tanh((a[over] - knee) / (1 - knee)))
    return x


def apply_pan(x: np.ndarray, pan: float) -> np.ndarray:
    """Pan a stereo block: -1 = all left, 1 = all right. The source is folded towards mono as it
    moves to one side, so a fully panned deck keeps both of its channels."""
    if pan == 0:
        return x
    width = 1.0 - abs(pan)
    mono = x.mean(axis=1, keepdims=True)
    y = width * x + (1 - width) * mono
    return y * np.array([min(1.0, 1.0 - pan), min(1.0, 1.0 + pan)], dtype=np.float32)


@dataclass
class DeckSpec:
    """A request to put a song on a deck (from any panel)."""
    track_id: int
    cue: float
    # Aligned with an earlier spec of the same request: (its index, times there, matching times here).
    align: tuple[int, np.ndarray, np.ndarray] | None = None


@dataclass
class Deck:
    track_id: int
    cue: float                                   # seconds in the song
    loop: float | None = None                    # loop length (s), or None to play on
    loop_beats: int = 0                          # how the loop was chosen (0: in seconds)
    volume: float = 1.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False
    # Alignment with another deck: (its id, times there, matching times here), increasing.
    align: tuple[int, np.ndarray, np.ndarray] | None = None
    id: int = field(default_factory=lambda: next(_ids))
    audio: np.ndarray | None = None              # (n, 2) int16, from song time `start`
    start: float = 0.0
    loudness: float | None = None                # dB of what the deck plays
    error: str | None = None

    def covers(self, t: float) -> bool:
        return self.audio is not None and self.start <= t <= self.start + len(self.audio) / SR - 1.0

    def region(self) -> tuple[float, float]:
        """Song times decoded for this deck."""
        return max(0.0, self.cue - PRE_SECONDS), EXCERPT_SECONDS + PRE_SECONDS

    def measure(self) -> None:
        """Loudness of what the deck plays (its loop, or the first half minute)."""
        if self.audio is None:
            self.loudness = None
            return
        a = int(round((self.cue - self.start) * SR))
        b = a + int(round((self.loop or LOUDNESS_SECONDS) * SR))
        self.loudness = loudness_db(self.audio[max(0, a):max(0, b)].astype(np.float32) / 32768.0)


class Mixer:
    """Renders the decks into stereo float32 blocks; thread-safe (the audio thread renders while
    the window changes decks, modes and settings)."""

    def __init__(self):
        self.lock = threading.RLock()
        self.decks: list[Deck] = []
        self.mode = "switch"
        self.active = 0
        self.seq_seconds = 8.0
        self.match = True
        self.t = 0                                  # samples rendered since the last restart
        self._origin: dict[int, int] = {}
        self._gain: dict[int, float] = {}
        self._turn_start = 0
        self.levels: dict[int, float] = {}          # deck id -> RMS of its last block (after gains)

    # --- decks ------------------------------------------------------------------------

    def index(self, deck_id: int) -> int:
        return next((i for i, d in enumerate(self.decks) if d.id == deck_id), -1)

    def add(self, deck: Deck) -> None:
        with self.lock:
            ref = self.decks[self.active] if self.decks else None
            self.decks.append(deck)
            self._origin[deck.id] = self._origin.get(ref.id, 0) if ref is not None else 0

    def remove(self, deck_id: int) -> None:
        with self.lock:
            i = self.index(deck_id)
            if i < 0:
                return
            del self.decks[i]
            for d in self.decks:
                if d.align is not None and d.align[0] == deck_id:
                    d.align = None
            self._gain.pop(deck_id, None)
            self.levels.pop(deck_id, None)
            if i < self.active or self.active >= len(self.decks):
                self.active = max(0, self.active - 1)

    def clear(self) -> None:
        with self.lock:
            self.decks.clear()
            self._gain.clear()
            self._origin.clear()
            self.levels.clear()
            self.active = 0
            self.t = 0

    # --- transport --------------------------------------------------------------------

    def restart(self) -> None:
        """Every deck back to its cue."""
        with self.lock:
            self.t = 0
            self._turn_start = 0
            self._origin = {d.id: 0 for d in self.decks}
            if self.mode == "sequence":
                self.active = 0

    def set_mode(self, mode: str) -> None:
        with self.lock:
            if mode != self.mode:
                self.mode = mode
                self.restart()

    def switch(self, i: int) -> None:
        """Make deck i the sounding one (switch, sequence) or the selected one (mix)."""
        with self.lock:
            if not 0 <= i < len(self.decks) or i == self.active:
                self.active = i if 0 <= i < len(self.decks) else self.active
                return
            a, b = self.decks[self.active], self.decks[i]
            if self.mode == "switch":
                tb = self._mapped(a, b, self.song_time(a))
                if tb is None:
                    self._origin[b.id] = self._origin.get(a.id, 0)       # same offset from each cue
                else:
                    self._origin[b.id] = self.t - int(round((tb - b.cue) * SR))
            elif self.mode == "sequence":
                self._origin[b.id] = self.t
                self._turn_start = self.t
            self.active = i

    @staticmethod
    def _mapped(a: Deck, b: Deck, ta: float) -> float | None:
        """Time in b matching time `ta` in a, if the two decks are aligned."""
        if b.align is not None and b.align[0] == a.id:
            return float(np.interp(ta, b.align[1], b.align[2]))
        if a.align is not None and a.align[0] == b.id:
            return float(np.interp(ta, a.align[2], a.align[1]))
        return None

    def offset(self, deck: Deck, t: int | None = None) -> float:
        """Seconds from the deck's cue at sample t (now by default), wrapped by its loop."""
        t = self.t if t is None else t
        off = (t - self._origin.get(deck.id, 0)) / SR
        return off % deck.loop if deck.loop else off

    def song_time(self, deck: Deck, t: int | None = None) -> float:
        return deck.cue + self.offset(deck, t)

    # --- rendering --------------------------------------------------------------------

    def gain_of(self, deck: Deck) -> float:
        """Loudness-matching gain (linear)."""
        if not self.match or deck.loudness is None:
            return 1.0
        return 10 ** (np.clip(TARGET_DB - deck.loudness, *GAIN_LIMITS) / 20)

    def _targets(self) -> list[float]:
        if self.mode == "mix":
            solo = any(d.solo for d in self.decks)
            return [0.0 if d.mute or (solo and not d.solo) else d.volume * self.gain_of(d) for d in self.decks]
        return [self.gain_of(d) if i == self.active else 0.0 for i, d in enumerate(self.decks)]

    def _read(self, deck: Deck, n: int) -> np.ndarray:
        offs = self.t + np.arange(n, dtype=np.int64) - self._origin.get(deck.id, 0)
        env = np.ones(n, dtype=np.float32)
        if deck.loop:
            length = max(1, int(round(deck.loop * SR)))
            offs = offs % length
            env = np.minimum(env, np.minimum(offs, length - offs) / EDGE)
        idx = offs + int(round((deck.cue - deck.start) * SR))
        total = len(deck.audio)
        env = np.clip(np.minimum(env, (total - idx) / EDGE), 0, 1)        # no click where the excerpt ends
        ok = (idx >= 0) & (idx < total)
        x = np.zeros((n, 2), dtype=np.float32)
        x[ok] = deck.audio[idx[ok]] * (1 / 32768)
        return x * env[:, None]

    def render(self, n: int) -> np.ndarray:
        """The next n stereo frames (float32, within ±1)."""
        with self.lock:
            out = np.zeros((n, 2), dtype=np.float32)
            if self.decks and self.mode == "sequence" and self.t - self._turn_start >= self.seq_seconds * SR:
                self.switch((self.active + 1) % len(self.decks))
            ramp = np.minimum(1.0, np.arange(1, n + 1, dtype=np.float32) / RAMP)
            for deck, g1 in zip(self.decks, self._targets()):
                g0 = self._gain.get(deck.id, 0.0)
                if deck.audio is None or (g0 == 0 and g1 == 0):
                    self._gain[deck.id] = g1 if deck.audio is not None else 0.0
                    self.levels[deck.id] = 0.0
                    continue
                x = apply_pan(self._read(deck, n), deck.pan) * (g0 + (g1 - g0) * ramp)[:, None]
                out += x
                self._gain[deck.id] = g1
                self.levels[deck.id] = float(np.sqrt((x ** 2).mean()))
            self.t += n
            return soft_clip(out)

    def snapshot(self, latency: int = 0) -> list[tuple[int, float, bool]]:
        """(track id, song time, sounding) of every deck, as heard `latency` samples behind."""
        with self.lock:
            t = max(0, self.t - latency)
            targets = self._targets()
            return [(d.track_id, self.song_time(d, t), g > 0) for d, g in zip(self.decks, targets)]


def typical_moment(emb, track_id: int) -> float:
    """Start (s) of the moment that sounds most like the whole song: the non-silent segment closest to
    the song's average in the space, leaving out the first and last tenth (intros, fades)."""
    sl = emb.rows(track_id)
    coords, times = emb.coords[sl], emb.times[sl]
    ok = ~emb.silent[sl]
    end = float(times[-1] + emb.durations[sl][-1]) if len(times) else 0.0
    inner = ok & (times >= 0.1 * end) & (times <= 0.9 * end)
    ok = inner if inner.any() else ok
    if not ok.any():
        return 0.0
    d = np.linalg.norm(coords - coords[ok].mean(axis=0), axis=1)
    d[~ok] = np.inf
    return float(times[int(np.argmin(d))])


def beat_loop(times: np.ndarray, cue: float, beats: int) -> tuple[float, float]:
    """(cue snapped to the beat it falls in, length of `beats` beats from there), from a song's
    segment start times."""
    times = np.asarray(times, dtype=float)
    i = int(np.clip(np.searchsorted(times, cue, side="right") - 1, 0, len(times) - 1))
    j = i + beats
    if j < len(times):
        return float(times[i]), float(times[j] - times[i])
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
    return float(times[i]), float(times[-1] - times[i] + step * (j - len(times) + 1))
