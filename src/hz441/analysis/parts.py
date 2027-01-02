"""Who plays, and how loudly (M43): the levels of a song's separated parts.

The store (`parts.store`) keeps the mean square of the drums, the bass, the rest, the voice and the whole mix in every
0.1 s of the songs that have been separated. Here they become

- **levels** in dB beside the song's own loudness L = 10 log₁₀ (mean square of the whole mix): a part at 0 dB is as
  loud at that moment as the song is on the whole. Over a beat the power is averaged, not the dB;
- whether a part **plays**: over `WINDOW`, its level is above `PLAYS`. Against the true parts of 50 songs this is right
  96–99 % of the time (New ideas §13.8);
- the **shares** of a song in which the voice, the drums and the bass play, for the song statistics.

The *voice* is what the separation takes for one: also a trumpet or a violin that leads like a singer, unless the song's
instruments were separated too (`parts.pair`): then these lie apart, and their levels are read in the same way. Four families
of them (`FAMILIES`) have shares too: right in 90 % of the half seconds of 20 songs whose instruments are known, where the
family was found at all. One that was not found has a share of 0; but the networks do not know every sound, an orchestra's
strings least of all, so where more than `NAMELESS` of the song's sound was given to no instrument, its share is missing (New
ideas §13.13). No Qt.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from ..parts import PARTS
from ..parts.pair import LEFT
from ..parts.voices import SINGERS

STEP = 0.1              # seconds of a stored level
WINDOW = 5              # steps over which a part is judged to play (half a second)
PLAYS = -30.0           # dB beside the song's loudness
FLOOR = -60.0           # dB: anything quieter, and silence
LABELS = {"voice": "Voice", "rest": "The rest", "bass": "Bass", "drums": "Drums"}    # from top to bottom
LEFT_LABEL = "What is left"      # of the rest, without its instruments
SHARES = {"voice_share": "voice", "drums_share": "drums", "bass_share": "bass"}      # song statistic → part
KINDS = {"voice": ("voice",), "winds": ("trumpet", "low brass", "saxophone", "woodwinds"), "bowed strings": ("violins", "cellos"),
         "guitars": ("electric guitar", "acoustic guitar", "plucked strings"), "keyboards": ("piano", "organ", "synthesiser"),
         "percussion": ("percussion",)}         # what the voice and the instruments are
FAMILIES = {"winds_share": "winds", "guitars_share": "guitars", "keyboards_share": "keyboards",
            "strings_share": "bowed strings"}   # song statistic → kind of instrument
NAMELESS = 0.15         # of the song's sound given to no instrument: from there on a family not found may be in it


def label(part: str) -> str:
    """The name of a part, or of an instrument, for people."""
    return LABELS.get(part) or (LEFT_LABEL if part == LEFT else part.capitalize())


def from_top(own: Iterable[str]) -> list[str]:
    """The parts from top to bottom, with a song's `own` sounds where they belong: its instruments under the rest, the lead and the
    backing voices under the voice."""
    own, out = list(own), []
    for part in LABELS:
        out.append(part)
        if part in ("voice", "rest"):
            out += [name for name in own if (name in SINGERS) == (part == "voice")]
    return out


def relative_db(power: np.ndarray, song: float) -> np.ndarray:
    """dB beside the song's mean power, not under `FLOOR`; all at `FLOOR` for a silent song."""
    if not song > 0:
        return np.full(np.shape(power), FLOOR, np.float32)
    return np.maximum(10 * np.log10(np.maximum(power / song, 1e-12)), FLOOR).astype(np.float32)


def song_power(levels: np.ndarray) -> float:
    return float(levels[-1].mean()) if levels.shape[1] else 0.0


def over_beats(levels: np.ndarray, times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(4, beats): each part's level in dB over each beat, in the order of `parts.PARTS` (or of any other rows, the whole mix
    the last of `levels`). A beat past the end of the sound is silent."""
    edges = STEP * np.arange(levels.shape[1] + 1)
    total = np.concatenate([np.zeros((len(levels) - 1, 1)), np.cumsum(levels[:-1].astype(np.float64), axis=1) * STEP], axis=1)
    start, end = np.asarray(times, np.float64), np.asarray(times, np.float64) + np.asarray(durations, np.float64)
    power = np.stack([np.interp(end, edges, t) - np.interp(start, edges, t) for t in total])
    return relative_db(power / np.maximum(end - start, 1e-9), song_power(levels))


def plays(levels: np.ndarray) -> np.ndarray:
    """(4, windows) whether each part plays, in each half second of the song (or each of any other rows, the mix the last)."""
    cuts = np.arange(0, levels.shape[1], WINDOW)
    if not len(cuts):
        return np.zeros((len(levels) - 1, 0), bool)
    sums = np.add.reduceat(levels[:-1].astype(np.float64), cuts, axis=1)
    return relative_db(sums / np.diff(np.append(cuts, levels.shape[1])), song_power(levels)) > PLAYS


def plays_at(levels: np.ndarray, row: int, times: np.ndarray) -> np.ndarray:
    """Whether the part in a `row` of the levels plays at each of these moments (seconds): in the half second they fall in. Not
    past the end."""
    on = np.append(plays(levels)[row], False)
    i = np.floor(np.asarray(times, np.float64) / (WINDOW * STEP) + 1e-9).astype(int)
    return on[np.where(i >= 0, np.minimum(i, len(on) - 1), len(on) - 1)]


def shares(levels: np.ndarray) -> dict[str, float]:
    """The share of the song in which each part of `SHARES` plays (NaN for a silent song)."""
    on = plays(levels)
    if not on.shape[1] or not song_power(levels) > 0:
        return dict.fromkeys(SHARES, float("nan"))
    return {key: float(on[PARTS.index(part)].mean()) for key, part in SHARES.items()}


def family_shares(levels: np.ndarray, names: Sequence[str]) -> dict[str, float]:
    """The share of the song in which each of the `FAMILIES` plays. `levels`: of its instruments, `names`, what is `LEFT` the
    last of them, and of the whole mix. NaN for a silent song, and for a family that was not found but may be in what is left."""
    song = song_power(levels)
    if not song > 0:
        return dict.fromkeys(FAMILIES, float("nan"))
    rows = [[i for i, name in enumerate(names) if name in KINDS[kind]] for kind in FAMILIES.values()]
    on = plays(np.stack([*(levels[r].sum(axis=0) for r in rows), levels[-1]]))
    absent = 0.0 if levels[names.index(LEFT)].mean() <= NAMELESS * song else float("nan")
    return {key: float(x.mean()) if r else absent for key, x, r in zip(FAMILIES, on, rows)}


def song_levels(store, track_id: int, times: np.ndarray, durations: np.ndarray) -> tuple[tuple[str, ...], np.ndarray]:
    """The four parts of a separated song and its instruments, if it has them, and (names, beats) how loud each is, in dB beside
    the song."""
    parts, own = store.levels(track_id), store.instruments(track_id)
    if own:
        parts = np.concatenate([parts[:-1], store.instrument_levels(track_id), parts[-1:]])
    return (*PARTS, *own), over_beats(parts, times, durations)


def players(store, track_ids: Iterable[int]) -> Counter[str]:
    """{instrument: how many of these separated songs have it}."""
    found: Counter[str] = Counter()
    for tid in track_ids:
        try:
            found.update(name for name in store.instruments(int(tid)) if name != LEFT)
        except (OSError, ValueError):           # removed meanwhile, or damaged
            continue
    return found


def library_shares(store, track_ids: Iterable[int]) -> dict[str, dict[int, float]]:
    """`shares` of the songs that have been separated, and `family_shares` of those with their instruments, as `song_stats`
    takes them: {statistic: {track id: value}}."""
    out: dict[str, dict[int, float]] = {key: {} for key in (*SHARES, *FAMILIES)}
    have = store.ids()
    for tid in (int(t) for t in track_ids):
        if tid not in have:
            continue
        try:
            levels = store.levels(tid)
            for key, value in shares(levels).items():
                out[key][tid] = value
            if names := store.instruments(tid):
                own = np.concatenate([store.instrument_levels(tid), levels[-1:]])
                for key, value in family_shares(own, names).items():
                    out[key][tid] = value
        except (OSError, ValueError):           # removed meanwhile, or damaged
            continue
    return out
