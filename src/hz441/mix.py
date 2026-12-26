"""A song as its sliders say (M53): one part softer, another louder or off, heard as it is made.

A separated song's parts add up to it, but they are stored as Vorbis makes them, each with its own errors: their sum is some
19 dB above what it lacks. So a mix does not add them up. It starts from the song's own file x, and adds or takes away what the
sliders change. With the gain g_p of each part's slider, and s_p the part as stored, for any g₀

    y = g₀ x + Σ (g_p − g₀) s_p

is the mix, with an error Σ (g_p − g₀) e_p. The mean of the gains, each weighing the power of its part, makes that small, and
with all sliders at full it is the song, sample by sample. When what is off holds most of the power, nearly all of the song would
have to be taken away again, and the parts alone (g₀ = 0) are the better start: between `HALF` and `MOST` of the power, one goes
over into the other (`of_the_song`; New ideas §13.20).

The parts are here a song's **players**: the drums, the bass, the voice, and the instruments of the rest, or the rest itself in
a song in which none were separated. Each has a slider in the songs where it is heard at all, and the rest one for all of its
instruments: the song's **rows**. What is set for a part that has no row in a song does nothing there.

- `Sliders`: what is set, by the names of the parts, for whatever song plays; a `Desk` holds those in force.
- `SongMix`: a song to be mixed, by a desk. `open()` makes the sound, a `MixSource`: `render(n)` gives the next frames, wherever
  the sliders are by then.
- `Loudness`: how loud each row is, moment by moment, for the bars under the sliders.
- `Stretches` reads the files ahead, in a few threads, and `Limiter` keeps what is raised under full scale.
- `write_mix` writes a whole song as mixed. No Qt.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_for
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from .analysis.parts import FLOOR, STEP, plays, relative_db, song_power, under_the_rest
from .audio import DecodeError, go_to, load_audio
from .audition import SR
from .parts import PARTS
from .parts.pair import LEFT
from .parts.store import PartsStore

HIGHEST = 2.0           # the most a slider can raise: 6 dB
GRID = SR // 50         # frames (20 ms): a slider's move is heard from the next of these steps on, and is whole at its end
STRETCH = 4             # s read at a time: whole seconds, where the song's file and the parts are in step to the sample
LONG = STRETCH * SR
HEARD = 0.01            # the share of a song in which a part must play to have a slider
READERS = 4             # threads that read
AROUND = 8.0            # s over which the power of each part is taken
HALF, MOST = 0.5, 0.7   # of the power is off: up to the first a mix starts from the song, from the second on from the parts
AHEAD = SR // 200       # frames (5 ms) that the limiter sees ahead
RECOVERY = 1.0 / SR     # of full scale a frame: how fast it lets go again


# --- the sliders --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sliders:
    """What has been set, by the names of the parts. Nothing set: as recorded."""

    level: Mapping[str, float] = field(default_factory=dict)    # {part: gain, 0 to `HIGHEST`}; 1 where nothing is said
    off: frozenset[str] = frozenset()
    alone: frozenset[str] = frozenset()                         # if any: only these are heard

    def moved(self, part: str, gain: float) -> Sliders:
        return replace(self, level={**self.level, part: float(np.clip(gain, 0.0, HIGHEST))})

    def turned_off(self, part: str, off: bool = True) -> Sliders:
        return replace(self, off=self.off | {part} if off else self.off - {part}, alone=self.alone - {part})

    def left_alone(self, part: str, alone: bool = True) -> Sliders:
        return replace(self, alone=self.alone | {part} if alone else self.alone - {part}, off=self.off - {part})

    def among(self, rows: Iterable[str]) -> Sliders:
        """Only what is set for these."""
        rows = frozenset(rows)
        return Sliders({name: gain for name, gain in self.level.items() if name in rows}, self.off & rows, self.alone & rows)

    def silent(self, player: str) -> bool:
        """Whether a player is kept from being heard, wherever its slider is. The rest's *off* and *alone* are for all its
        instruments; one that is *alone* itself is heard though the rest is off."""
        own = _own(player)
        if self.alone:
            return not self.alone & own or player in self.off or (player not in self.alone and bool(self.off & own))
        return bool(self.off & own)

    def gain(self, player: str) -> float:
        """How much of a player is heard. The rest's slider is for all its instruments."""
        return 0.0 if self.silent(player) else float(np.prod([self.level.get(name, 1.0) for name in _own(player)]))

    def heard_again(self, part: str, rows: Iterable[str]) -> Sliders:
        """`part` not silent any more, whatever kept it so, and nothing else changed among the `rows` of the song. *Off* is taken
        from it; beside others that are *alone* it is *alone* too; and if the rest is off, its other instruments are in its place."""
        rows = set(rows)
        instruments = rows - set(PARTS)
        its = instruments if part == "rest" and instruments else {part}

        def quiet(sliders: Sliders) -> bool:
            here = sliders.among(rows)
            return all(here.silent(name) for name in its)

        out = self
        if quiet(out):
            out = replace(out, off=out.off - {part} - (its if its <= out.off else set()))
        if quiet(out) and out.alone & rows:
            out = replace(out, alone=out.alone | {part})
        if quiet(out):
            out = replace(out, off=out.off - {"rest"} | instruments - {part})
        return out

    def text(self) -> str:
        """To be kept; `read` makes sliders of it again."""
        return json.dumps({"level": dict(self.level), "off": sorted(self.off), "alone": sorted(self.alone)})

    @classmethod
    def read(cls, text: str) -> Sliders:
        """Nothing set, if it is not a `text`."""
        try:
            kept = json.loads(text)
            level = {str(name): float(np.clip(float(gain), 0.0, HIGHEST)) for name, gain in kept["level"].items()}
            return cls(level, frozenset(map(str, kept["off"])), frozenset(map(str, kept["alone"])))
        except (ValueError, TypeError, KeyError, AttributeError):
            return cls()


def _own(player: str) -> set[str]:
    """The rows whose sliders are for a player: its own, and the rest's for an instrument."""
    return {player} if player in PARTS else {player, "rest"}


class Desk:
    """The sliders in force. Whoever moves them puts new ones here, and the sound that is being made finds them."""

    def __init__(self, sliders: Sliders | None = None):
        self.sliders = sliders or Sliders()


def players(instruments: Sequence[str]) -> tuple[str, ...]:
    """Whose sound adds up to a song with these `instruments`, what is left of the rest among them."""
    named = any(name != LEFT for name in instruments)
    return *(part for part in PARTS if part != "rest"), *(instruments if named else ("rest",))


def player_levels(store: PartsStore, track_id: int) -> tuple[tuple[str, ...], np.ndarray]:
    """The players of a separated song, and (players and the whole song, steps) the mean square of each in every `STEP`
    seconds."""
    names, levels = players(store.instruments(track_id)), store.levels(track_id)
    rows = dict(zip(PARTS, levels))
    if "rest" not in names:
        rows |= dict(zip(store.instruments(track_id), store.instrument_levels(track_id)))
    return names, np.stack([*(rows[name] for name in names), levels[-1]])


def rows(names: Sequence[str], levels: np.ndarray) -> tuple[str, ...]:
    """From top to bottom, what has a slider in a song with these players (`player_levels`)."""
    on = plays(levels)
    heard = {name for name, x in zip(names, on) if x.size and x.mean() >= HEARD}
    own = [name for name in names if name not in PARTS]
    return tuple(name for name in under_the_rest(own) if name in heard or (name == "rest" and heard & set(own)))


class Loudness:
    """How loud each row of a song is, moment by moment."""

    def __init__(self, names: Sequence[str], levels: np.ndarray):
        """As from `player_levels`."""
        self.names, self.rows = tuple(names), rows(names, levels)
        self._power, self._song = np.asarray(levels[:-1], np.float64), song_power(levels)
        self._of = np.array([[name == row or (row == "rest" and name not in PARTS) for name in names] for row in self.rows], float)

    def at(self, seconds: float, gains: Sequence[float]) -> dict[str, float]:
        """In dB beside the song's own loudness, with these gains of the players. The rest is what its instruments are together."""
        if not self._power.shape[1] or not self.rows:
            return dict.fromkeys(self.rows, FLOOR)
        at = float(np.clip(seconds / STEP - 0.5, 0, self._power.shape[1] - 1))          # (each level is that of 0.1 s)
        i = int(at)
        power = self._power[:, i] + (self._power[:, min(i + 1, self._power.shape[1] - 1)] - self._power[:, i]) * (at - i)
        return dict(zip(self.rows, relative_db(self._of @ (power * np.square(gains)), self._song).tolist()))


def of_the_song(gains: np.ndarray, power: np.ndarray) -> float:
    """g₀: how much of the song itself is in a mix of players with this power each."""
    if np.ptp(gains) == 0:
        return float(gains[0])                          # (all alike: the song itself, that loud)
    whole = float(power.sum())
    if whole <= 0:
        return 0.0
    off = float(power[gains == 0].sum()) / whole
    return float(gains @ power) / whole * float(np.clip((MOST - off) / (MOST - HALF), 0.0, 1.0))


# --- over full scale -----------------------------------------------------------------------------


class Limiter:
    """Lowers what would go over full scale, from a little before to a little after; all else passes as it is.

    The gain a frame needs is 1 ÷ its peak. The least of the next `AHEAD` frames is taken, let go no faster than `RECOVERY`, and
    averaged over the last `AHEAD`: so the gain slides down before the peak instead of cutting it, and is low enough at it."""

    def __init__(self):
        self._held = np.zeros((0, 2), np.float32)       # what has come and was not given back yet
        self._gain = np.ones(AHEAD)                     # over the last frames given back, before the average

    def push(self, y: np.ndarray) -> np.ndarray:
        """Takes the next frames, and gives back all but the last `AHEAD`."""
        y = np.concatenate([self._held, y])
        n = max(0, len(y) - AHEAD)
        self._held = y[n:]
        peak = np.abs(y).max(axis=1, initial=0.0).astype(np.float64)
        if not n or (peak.max() <= 1.0 and self._gain.min() == 1.0):
            return y[:n]
        need = 1.0 / np.maximum(peak, 1.0)
        least = minimum_filter1d(need, 2 * (AHEAD // 2) + 1, mode="nearest")[AHEAD // 2:][:n]
        up = RECOVERY * np.arange(n)
        least = np.minimum(self._gain[-1] + RECOVERY, np.minimum.accumulate(least - up)) + up
        least = np.concatenate([self._gain, np.minimum(least, 1.0)])
        total = np.cumsum(np.concatenate([[0.0], least]))
        gain = (total[AHEAD + 1:] - total[:-AHEAD - 1]) / (AHEAD + 1)
        self._gain = least[-AHEAD:]
        return np.clip(y[:n] * gain[:, None], -1.0, 1.0).astype(np.float32)


# --- the files ------------------------------------------------------------------------------------


class Stretches:
    """The song and its players in stretches of `STRETCH` seconds, read a little before they are needed, several at once."""

    def __init__(self, song: str, sounds: Sequence[Path], frames: int):
        self.song, self.sounds, self.frames = song, [str(path) for path in sounds], frames
        self._readers = ThreadPoolExecutor(READERS, "mix")
        self._asked: dict[int, list[Future]] = {}

    def near(self, k: int) -> None:
        """Have the stretch `k` and the next one read, and forget all but them and the last."""
        for old in [i for i in self._asked if not k - 1 <= i <= k + 1]:
            for reading in self._asked.pop(old):
                reading.cancel()
        for i in (k, k + 1):
            if i not in self._asked and 0 <= i * LONG < self.frames:
                self._asked[i] = [self._readers.submit(_song, self.song, i),
                                  *(self._readers.submit(_directly, path, i) for path in self.sounds)]

    def ready(self, k: int, wait: float | None = 0.0) -> bool:
        """Whether one of these has been read, or lies past the end; `wait` so many seconds for it, or as long as it takes (None)."""
        return k * LONG >= self.frames or not wait_for(self._asked[k], wait).not_done

    def __getitem__(self, k: int) -> tuple[np.ndarray | None, list[np.ndarray | None]]:
        """The song and each of its players, (frames, 2), in a stretch that is `ready`; None for what cannot be read."""
        song, *sounds = (reading.result() for reading in self._asked[k])
        return song, sounds

    def close(self) -> None:
        self._readers.shutdown(wait=False, cancel_futures=True)


def _song(path: str, k: int) -> np.ndarray | None:
    """A stretch of any file. FLAC and WAV are read directly, which gives the same samples, without starting ffmpeg."""
    x = _directly(path, k) if path.lower().endswith((".flac", ".wav")) else None
    try:
        x = _to_length(load_audio(path, SR, k * STRETCH, STRETCH, stereo=True).T) if x is None else x
    except (DecodeError, OSError):
        return None
    return np.clip(x, -1.0, 1.0)                # (as any player does with an MP3 that goes over)


def _directly(path: str, k: int) -> np.ndarray | None:
    """A stretch of a file that libsndfile can read, if it needs no resampling."""
    import soundfile as sf

    try:
        with sf.SoundFile(path) as file:
            if file.samplerate != SR or file.channels > 2:
                return None
            go_to(file, k * LONG)
            return _to_length(file.read(LONG, dtype="float32", always_2d=True)[:, [0, -1]])
    except (sf.SoundFileError, OSError):
        return None


def _to_length(x: np.ndarray) -> np.ndarray:
    x = x[:LONG]
    return np.ascontiguousarray(x if len(x) == LONG else np.pad(x, ((0, LONG - len(x)), (0, 0))), np.float32)


# --- the sound ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SongMix:
    """A song to be played as a desk's sliders say. Two are equal if they would read the same files."""

    track_id: int
    song: str
    made: int                                           # when it was separated
    store: PartsStore = field(compare=False, repr=False)
    desk: Desk = field(compare=False, repr=False)

    @classmethod
    def of(cls, store: PartsStore, track_id: int, song: str, desk: Desk) -> SongMix:
        """`song`: its own file. It must have been separated."""
        made = (store.path(track_id) / "info.json").stat().st_mtime_ns
        return cls(track_id, str(song), made, store, desk)

    def open(self) -> MixSource:
        names, levels = player_levels(self.store, self.track_id)
        return MixSource(self.song, names, [self.store.sound(self.track_id, name) for name in names], levels, self.desk)


class MixSource:
    """The mix of a song as it plays: what a `gui.sounds.StreamSound` asks of its source. One call at a time."""

    def __init__(self, song: str, names: Sequence[str], sounds: Sequence[Path], levels: np.ndarray, desk: Desk):
        """`names` and `levels`: as from `player_levels`; `sounds`: the players' files."""
        import soundfile as sf

        self.names, self.rows, self.desk = tuple(names), rows(names, levels), desk
        self.frames = sf.info(str(sounds[0])).frames
        self.length = self.frames / SR
        self.files = Stretches(song, sounds, self.frames)
        power = np.asarray(levels[:-1], np.float64)
        self._power = uniform_filter1d(power, round(AROUND / STEP), axis=1, mode="nearest") + 1e-6 * power.mean(axis=1, keepdims=True)
        self._seen: Sliders | None = None               # the sliders that `_gains` are from
        self._gains = np.ones(len(self.names))          # of the players
        self.seek(0.0)

    def seek(self, seconds: float) -> None:
        self._at = self._made = max(0, round(seconds * SR))         # given out, and mixed for the limiter to look ahead
        self._limiter = Limiter()
        self._step: int | None = None                   # the step of `GRID` frames that `_from` and `_to` are the ends of
        self.files.near(self._at // LONG)

    @property
    def position(self) -> float:
        return self._at / SR

    def close(self) -> None:
        self.files.close()

    def ready(self, wait: float = 0.0) -> bool:
        """Whether the next sound is at hand; `wait` for it, so many seconds at most."""
        return self.files.ready(self._made // LONG, wait)

    def render(self, n: int, wait: bool = False) -> np.ndarray:
        """The next `n` frames, (n, 2) float32: silence past the end, and, without moving on, while they have not been read, unless
        it may `wait` for them."""
        if n > LONG // 2:                               # (more than the two stretches that are kept might be needed)
            return np.concatenate([self.render(min(LONG // 2, n - i), wait) for i in range(0, n, LONG // 2)])
        end = self._at + n + AHEAD
        self.files.near(self._made // LONG)
        if not all([self.files.ready(k, None if wait else 0.0) for k in range(self._made // LONG, (end - 1) // LONG + 1)]):
            return np.zeros((n, 2), np.float32)
        out = self._limiter.push(self._mixed(self._made, end))
        self._at, self._made = self._at + n, end
        return out

    def _mixed(self, start: int, end: int) -> np.ndarray:
        """The frames from `start` to `end`, before the limiter."""
        out = np.zeros((end - start, 2), np.float32)
        at = start
        while at < min(end, self.frames):
            step, i = divmod(at, GRID)
            n = min(GRID - i, end - at)
            if step != self._step:
                follows = self._step is not None and step == self._step + 1
                self._from = self._to if follows else self._weights(step)
                self._to, self._step = self._weights(step + 1), step
            k, here = divmod(at, LONG)
            along = ((i + np.arange(n, dtype=np.float32)) / GRID)[:, None]
            song, sounds = self.files[k]
            weights = zip(*(_at_hand(w, song, sounds) for w in (self._from, self._to)))
            for (a, b), sound in zip(weights, (song, *sounds)):
                if a or b:
                    out[at - start:at - start + n] += sound[here:here + n] * (np.float32(a) if a == b else a + (b - a) * along)
            at += n
        return out

    def _weights(self, step: int) -> np.ndarray:
        """g₀, and then the gains of the players, at the beginning of a step, by the sliders of now."""
        if self.desk.sliders is not self._seen:
            self._seen = self.desk.sliders
            here = self._seen.among(self.rows)
            self._gains = np.array([here.gain(name) for name in self.names])
        power = self._power[:, min(int(step * GRID / SR / STEP), self._power.shape[1] - 1)]
        return np.concatenate([[of_the_song(self._gains, power)], self._gains]).astype(np.float32)


def _at_hand(weights: np.ndarray, song: np.ndarray | None, sounds: list[np.ndarray | None]) -> np.ndarray:
    """How much of the song and of each player to add up. What cannot be read is done without: without the song, the players add
    up; without a player, its share of the song stays as recorded."""
    out = weights.copy()
    if song is None:
        out[0] = 0.0
    out[1:] -= out[0]
    out[1:][[sound is None for sound in sounds]] = 0.0
    return out


def write_mix(path: str | Path, mix: SongMix, go_on: Callable[[float], bool] = lambda share: True) -> bool:
    """The whole song as mixed, in a WAV file. `go_on` is told the share that is done, and may stop it: then nothing is left."""
    import soundfile as sf

    source = replace(mix, desk=Desk(mix.desk.sliders)).open()       # as the sliders are now, whatever is done to them meanwhile
    whole = False
    try:
        with sf.SoundFile(str(path), "w", SR, 2, "PCM_16") as file:
            for at in range(0, source.frames, SR):
                if not go_on(at / source.frames):
                    break
                file.write(source.render(min(SR, source.frames - at), wait=True))
            else:
                whole = True
    finally:
        source.close()
        if not whole:
            Path(path).unlink(missing_ok=True)
    return whole
