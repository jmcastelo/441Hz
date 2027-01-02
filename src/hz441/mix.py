"""A song as its sliders say (M53): one part softer, another louder or off, heard as it is made.

A separated song's parts add up to it, but they are stored as Vorbis makes them, each with its own errors: their sum is some
19 dB above what it lacks. So a mix does not add them up. It starts from the song's own file x, and adds or takes away what the
sliders change. With the gain g_p of each part's slider, and s_p the part as stored, for any g₀

    y = g₀ x + Σ (g_p − g₀) s_p

is the mix, with an error Σ (g_p − g₀) e_p. The mean of the gains, each weighing the power of its part, makes that small, and
with all sliders at full it is the song, sample by sample. When what is off holds most of the power, nearly all of the song would
have to be taken away again, and the parts alone (g₀ = 0) are the better start: between `HALF` and `MOST` of the power, one goes
over into the other (`of_the_song`; New ideas §13.20).

Whoever **leads** has a slider too (`LEAD`), in songs of which it is known: it works on top of the leader's own, and goes from one
to the next as the lead does (`analysis.lead`, `Leading`).

The parts are here a song's **players**: the drums, the bass, the voice, and the instruments of the rest, or the rest itself in
a song in which none were separated. Where there are backing voices the lead and they are two players in the voice's place; the
lead has no file, and is made as it sounds, from the voice's and theirs (`_at_hand`). Each player has a slider in the songs where it
is heard at all, and the rest one for all of its instruments, as the voice for both of its own: the song's **rows**. What is set for
a part that has no row in a song does nothing there.

- `Sliders`: what is set, by the names of the parts, for whatever song plays; a `Desk` holds those in force. `MIXES` are the
  ready-made ones.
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

from .analysis.lead import turns
from .analysis.parts import FLOOR, STEP, from_top, plays, relative_db, song_power
from .audio import DecodeError, go_to, load_audio
from .audition import SR
from .features.part_notes import leaders, part_leader
from .features.store import FeatureStore
from .parts import PARTS
from .parts.pair import LEFT
from .parts.store import PartsStore
from .parts.voices import BACKING, LEAD_VOICE, SINGERS

LEAD = "lead"            # the row of whoever leads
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
    only_with: str | None = None                                # a row: in songs without it, nothing of all this is done …
    instead: Sliders | None = None                              # … but this, if it is given

    def by_hand(self, rows: Iterable[str]) -> Sliders:
        """These, to go on from by hand in a song with these `rows`: then they are for any song."""
        if self.only_with is None:
            return self
        return replace(self if self.only_with in rows else self.instead or Sliders(), only_with=None, instead=None)

    def moved(self, part: str, gain: float) -> Sliders:
        return replace(self, level={**self.level, part: float(np.clip(gain, 0.0, HIGHEST))})

    def turned_off(self, part: str, off: bool = True) -> Sliders:
        return replace(self, off=self.off | {part} if off else self.off - {part}, alone=self.alone - {part})

    def left_alone(self, part: str, alone: bool = True) -> Sliders:
        return replace(self, alone=self.alone | {part} if alone else self.alone - {part}, off=self.off - {part})

    def among(self, rows: Iterable[str]) -> Sliders:
        """Only what is set for these."""
        rows = frozenset(rows)
        if self.only_with is not None and self.only_with not in rows:
            return self.instead.among(rows) if self.instead else Sliders()
        return Sliders({name: gain for name, gain in self.level.items() if name in rows}, self.off & rows, self.alone & rows)

    def silent(self, player: str, leads: bool = False) -> bool:
        """Whether a player is kept from being heard, wherever its slider is, while it `leads` or while it does not. The rest's
        *off* and *alone* are for all its instruments, and the voice's for the lead and the backing voices; one that is *alone*
        itself, or as the leader, is heard though the rest is off."""
        its = {player, LEAD} if leads else {player}
        own = its | own_rows(player)
        if self.alone:
            return not self.alone & own or bool(self.off & its) or (not self.alone & its and bool(self.off & own))
        return bool(self.off & own)

    def gain(self, player: str, leads: bool = False) -> float:
        """How much of a player is heard. The rest's slider is for all its instruments, that of the lead for whoever leads."""
        own = own_rows(player) | ({LEAD} if leads else set())
        return 0.0 if self.silent(player, leads) else float(np.prod([self.level.get(name, 1.0) for name in own]))

    def quiet(self, row: str, rows: Iterable[str]) -> bool:
        """Whether nothing is heard of what a row stands for, among the `rows` of a song."""
        here = self.among(rows)
        return all(here.silent(player, row == LEAD) for player in whose(row, rows))

    def changes(self, rows: Iterable[str]) -> bool:
        """Whether a song with these `rows` is heard otherwise than as it was recorded."""
        here = self.among(rows)
        return any(here.gain(player, leads) != 1.0 for row in rows for player in whose(row, rows) for leads in (False, True))

    def heard_again(self, part: str, rows: Iterable[str]) -> Sliders:
        """`part` not silent any more, whatever kept it so, and nothing else changed among the `rows` of the song. *Off* is taken
        from it; beside others that are *alone* it is *alone* too; and if the rest is off, its other instruments are in its place, as
        are the other voices if the voice is."""
        rows, its, out = set(rows), set(whose(part, rows)), self
        if out.quiet(part, rows):
            out = replace(out, off=out.off - {part} - (its if its <= out.off else set()))
        if out.quiet(part, rows) and out.alone & rows:
            out = replace(out, alone=out.alone | {part})
        for whole in ("rest", "voice"):
            if out.quiet(part, rows) and its & (several := set(whose(whole, rows)) - {whole}):
                out = replace(out, off=out.off - {whole} | several - its)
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


RECORDED = "As recorded"
SOFTER = 10 ** (-3 / 20)        # everybody, while the soloist is forward: so the song stays about as loud, and the limiter idle
MIXES: dict[str, Sliders] = {
    RECORDED: Sliders(),
    "Sing along": Sliders(off=frozenset({"voice"})),
    "Sing the lead": Sliders(off=frozenset({LEAD_VOICE}), only_with=LEAD_VOICE, instead=Sliders(off=frozenset({"voice"}))),
    "Without the drums": Sliders(off=frozenset({"drums"})),
    "Without the bass": Sliders(off=frozenset({"bass"})),
    "Take the solos": Sliders(off=frozenset({LEAD})),
    "Soloist forward": Sliders({**dict.fromkeys(PARTS, SOFTER), LEAD: HIGHEST}, only_with=LEAD),
    "Bass and drums": Sliders(alone=frozenset({"bass", "drums"})),
}


def own_rows(player: str) -> set[str]:
    """The rows whose sliders are for a player: its own, and the rest's for an instrument, or the voice's for one of its two."""
    return {player} if player in PARTS else {player, "voice" if player in SINGERS else "rest"}


def whose(row: str, rows: Iterable[str]) -> tuple[str, ...]:
    """The players that a row of a song stands for, all its `rows` being these: the rest for its instruments, if it has some, the voice
    for the lead and the backing voices, and whoever leads for those who carry a tune (and not for the bass and the drums, which lead
    in a solo of theirs only, unless there is nobody else)."""
    rows = tuple(rows)
    singers = tuple(name for name in SINGERS if name in rows)
    instruments = tuple(name for name in rows if name not in (*PARTS, *SINGERS, LEAD))
    if row == LEAD:
        carry = tuple(name for name in (LEAD_VOICE if singers else "voice", *instruments) if name in rows and name != LEFT)
        return carry or tuple(name for name in ("bass", "drums") if name in rows)
    return {"rest": instruments, "voice": singers}.get(row) or (row,)


class Desk:
    """The sliders in force. Whoever moves them puts new ones here, and the sound that is being made finds them."""

    def __init__(self, sliders: Sliders | None = None):
        self.sliders = sliders or Sliders()


def players(instruments: Sequence[str], voices: Sequence[str] = ()) -> tuple[str, ...]:
    """Whose sound adds up to a song with these `instruments`, what is left of the rest among them, and with these `voices`, if it was
    found to have several."""
    named = any(name != LEFT for name in instruments)
    return "drums", "bass", *(voices or ("voice",)), *(instruments if named else ("rest",))


def players_of(store: PartsStore, track_id: int) -> tuple[str, ...]:
    return players(store.instruments(track_id), store.voices(track_id))


def sound_of(store: PartsStore, track_id: int, player: str) -> Path:
    """The file of a player; for the lead voice, which has none, that of the whole voice."""
    return store.sound(track_id, "voice" if player == LEAD_VOICE else player)


def player_levels(store: PartsStore, track_id: int) -> tuple[tuple[str, ...], np.ndarray]:
    """The players of a separated song, and (players and the whole song, steps) the mean square of each in every `STEP`
    seconds."""
    names, levels = players_of(store, track_id), store.levels(track_id)
    rows = dict(zip(PARTS, levels))
    if "rest" not in names:
        rows |= zip(store.instruments(track_id), store.instrument_levels(track_id))
    if "voice" not in names:
        rows |= zip(store.voices(track_id), store.voice_levels(track_id))
    return names, np.stack([*(rows[name] for name in names), levels[-1]])


def rows(names: Sequence[str], levels: np.ndarray, leading: Leading | None = None) -> tuple[str, ...]:
    """From top to bottom, what has a slider in a song with these players (`player_levels`), and where it is known who is
    `leading`."""
    on = plays(levels)
    heard = {name for name, x in zip(names, on) if x.size and x.mean() >= HEARD}
    if BACKING in names:                # (they are heard, or they would not have been kept)
        heard |= {"voice", *SINGERS}
    own = [name for name in names if name not in PARTS]
    found = [name for name in from_top(own) if name in heard or (name == "rest" and heard.intersection(own) - {*SINGERS})]
    return (LEAD, *found) if leading is not None and found else tuple(found)


class Leading:
    """Who leads in a song, moment by moment: its singer or one of its instruments, and in a solo the bass or the drums.

    The slider of the lead goes from one to the next. Whoever comes begins on the first beat of the turn, and in most turns with a
    pick-up in the beat before; more than half of those who go have stopped by then (New ideas §13.20.3). So a leader counts as one
    from a beat before its turn to the end of it, and the slider is faded over the beat before that and the beat after."""

    def __init__(self, names: Sequence[str], found: Sequence[tuple[int, int, str]], times: np.ndarray, durations: np.ndarray, frames: int):
        """`names`: the song's players; `found`: (first beat, end beat, who) of the turns; and of the song its beats and length."""
        edges = np.append(times, times[-1] + durations[-1]).astype(np.float64)
        self._turns = [(edges[a], edges[b], who) for a, b, who in found]
        self._share = np.zeros((len(names), frames // GRID + 2), np.float32)
        steps = np.arange(self._share.shape[1]) * (GRID / SR)
        for a, b, who in found:
            up = (edges[a - 2], edges[a - 1]) if a > 1 else (-1.0, 0.0)
            down = (edges[b], edges[min(b + 1, len(edges) - 1)] + 1e-3)
            row = self._share[names.index(who)]
            np.maximum(row, np.interp(steps, [*up, *down], [0.0, 1.0, 1.0, 0.0]), out=row)

    def at(self, step: int) -> np.ndarray:
        """(players,) how far each counts as the leader at the beginning of a step of `GRID` frames: 0 to 1."""
        return self._share[:, min(max(step, 0), self._share.shape[1] - 1)]

    def who(self, seconds: float) -> str | None:
        return next((who for start, end, who in self._turns if start <= seconds < end), None)


def leading(store: PartsStore, features: FeatureStore, track_id: int, names: Sequence[str], frames: int) -> Leading | None:
    """Who leads in a song with these players; None if it is not known, or nobody does. Of its voices it is always the lead."""
    try:
        song = features.load(track_id, groups=())
        kept = part_leader(store, track_id, features.cfg, song.n_segments) if store.instruments(track_id) else None
    except (OSError, KeyError, ValueError):             # not analysed, or damaged
        return None
    if kept is None:
        return None
    who = [LEAD_VOICE if name == "voice" and LEAD_VOICE in names else name for name in leaders(store, track_id)]
    found = [(a, b, who[i]) for a, b, i in turns(kept) if who[i] in names]
    return Leading(names, found, song.times, song.durations, frames) if found else None


class Loudness:
    """How loud each row of a song is, moment by moment."""

    def __init__(self, names: Sequence[str], levels: np.ndarray, leading: Leading | None = None):
        """`names` and `levels`: as from `player_levels`."""
        self.names, self.rows, self.leading = tuple(names), rows(names, levels, leading), leading
        self._power, self._song = np.asarray(levels[:-1], np.float64), song_power(levels)
        self._of = np.array([[row in own_rows(name) for name in names] for row in self.rows], float)

    def at(self, seconds: float, gains: Sequence[float], as_leader: Sequence[float] | None = None) -> dict[str, float]:
        """In dB beside the song's own loudness, with these gains of the players, and these of whoever leads. The rest is what its
        instruments are together."""
        if not self._power.shape[1] or not self.rows:
            return dict.fromkeys(self.rows, FLOOR)
        at = float(np.clip(seconds / STEP - 0.5, 0, self._power.shape[1] - 1))          # (each level is that of 0.1 s)
        i = int(at)
        power = self._power[:, i] + (self._power[:, min(i + 1, self._power.shape[1] - 1)] - self._power[:, i]) * (at - i)
        power = power * np.square(_as_they_lead(gains, as_leader, self.leading, int(seconds * SR / GRID)))
        out = self._of @ power
        if self.leading is not None:
            who = self.leading.who(seconds)
            out[self.rows.index(LEAD)] = 0.0 if who is None else power[self.names.index(who)]
        return dict(zip(self.rows, relative_db(out, self._song).tolist()))


def _as_they_lead(gains: Sequence[float], as_leader: Sequence[float] | None, leading: Leading | None, step: int) -> np.ndarray:
    """The gains of the players at a step of `GRID` frames: those they have, and those they have as leaders, by how far they are."""
    gains = np.asarray(gains, np.float64)
    return gains if leading is None or as_leader is None else gains + (np.asarray(as_leader) - gains) * leading.at(step)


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

    @property
    def held(self) -> int:
        """Frames that it has taken and not given back."""
        return len(self._held)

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
    made: tuple[int, int | None, bool]                  # when it was separated, when its notes were read, and if it has backing voices
    store: PartsStore = field(compare=False, repr=False)
    desk: Desk = field(compare=False, repr=False)
    features: FeatureStore | None = field(default=None, compare=False, repr=False)
    only: str = ""                                      # the one player that the desk leaves to be heard, if that is what it is for

    @classmethod
    def of(cls, store: PartsStore, track_id: int, song: str, desk: Desk, features: FeatureStore | None = None) -> SongMix:
        """`song`: its own file. It must have been separated. `features`: where its beats are, for whoever leads."""
        made = (store.path(track_id) / "info.json").stat().st_mtime_ns
        read = None if features is None else store.notes_written(track_id, features.cfg.key)
        return cls(track_id, str(song), (made, read, bool(store.voices(track_id))), store, desk, features)

    def as_it_is(self) -> SongMix:
        """With the sliders where they are now, whatever is done to them later."""
        return replace(self, desk=Desk(self.desk.sliders))

    def players(self) -> tuple[tuple[str, ...], np.ndarray, Leading | None]:
        """As `player_levels`, and who leads, if it is known."""
        names, levels = player_levels(self.store, self.track_id)
        frames = levels.shape[1] * round(STEP * SR)
        return names, levels, None if self.features is None else leading(self.store, self.features, self.track_id, names, frames)

    def open(self) -> MixSource:
        names, levels, leading = self.players()
        return MixSource(self.song, names, [sound_of(self.store, self.track_id, name) for name in names], levels, self.desk, leading)


class MixSource:
    """The mix of a song as it plays: what a `gui.sounds.StreamSound` asks of its source. One call at a time."""

    def __init__(self, song: str, names: Sequence[str], sounds: Sequence[Path], levels: np.ndarray, desk: Desk,
                 leading: Leading | None = None):
        """`names` and `levels`: as from `player_levels`; `sounds`: the players' files (`sound_of`)."""
        import soundfile as sf

        self.names, self.rows, self.desk, self.leading = tuple(names), rows(names, levels, leading), desk, leading
        self.frames = sf.info(str(sounds[0])).frames
        self.length = self.frames / SR
        self.files = Stretches(song, sounds, self.frames)
        self._voices = (names.index(LEAD_VOICE), names.index(BACKING)) if BACKING in names else None
        power = np.asarray(levels[:-1], np.float64)
        self._power = uniform_filter1d(power, round(AROUND / STEP), axis=1, mode="nearest") + 1e-6 * power.mean(axis=1, keepdims=True)
        self._seen: Sliders | None = None               # the sliders that `_gains` are from
        self._gains = self._as_leader = np.ones(len(self.names))        # of the players, and while they lead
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
            weights = zip(*(_at_hand(w, song, sounds, self._voices) for w in (self._from, self._to)))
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
            self._gains, self._as_leader = (np.array([here.gain(name, leads) for name in self.names]) for leads in (False, True))
        gains = _as_they_lead(self._gains, self._as_leader, self.leading, step)
        power = self._power[:, min(int(step * GRID / SR / STEP), self._power.shape[1] - 1)]
        return np.concatenate([[of_the_song(gains, power)], gains]).astype(np.float32)


def _at_hand(weights: np.ndarray, song: np.ndarray | None, sounds: list[np.ndarray | None], voices: tuple[int, int] | None = None
             ) -> np.ndarray:
    """How much of the song and of each player's file to add up. What cannot be read is done without: without the song, the players add
    up; without a player, its share of the song stays as recorded. `voices`: which are the lead and the backing voices. The lead's file
    is the whole voice, which has the others in it: as much as it gives of them is taken from theirs."""
    out = weights.copy()
    if song is None:
        out[0] = 0.0
    out[1:] -= out[0]
    missing = [sound is None for sound in sounds]
    out[1:][missing] = 0.0
    if voices is not None and not missing[voices[1]]:
        out[1 + voices[1]] -= out[1 + voices[0]]
    return out


def write_mix(path: str | Path, mix: SongMix, go_on: Callable[[float], bool] = lambda share: True) -> bool:
    """The whole song as mixed, in a WAV file. `go_on` is told the share that is done, and may stop it. The file is there once it is
    whole, in place of any other of that name, and not before."""
    import soundfile as sf

    path = Path(path)
    partial = path.with_name(path.name + ".part")
    source = mix.as_it_is().open()
    whole = False
    try:
        with sf.SoundFile(str(partial), "w", SR, 2, "PCM_16", format="WAV") as file:
            for at in range(0, source.frames, SR):
                if not go_on(at / source.frames):
                    break
                file.write(source.render(min(SR, source.frames - at), wait=True))
            else:
                whole = True
        if whole:
            partial.replace(path)
    finally:
        source.close()
        partial.unlink(missing_ok=True)
    return whole
