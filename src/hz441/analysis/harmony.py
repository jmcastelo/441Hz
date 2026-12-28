"""The chords of a song, beat by beat: from the notes of its rest, its voice and its bass if it is separated (M44), or from
what networks heard of it (M46).

(`analysis.chords` is another thing: the bands that join repeats in a portrait.)

Each of the three parts gives the shares of the twelve pitch classes at a beat, square-rooted (`VOICES`: which octaves of
each count): 36 numbers x_b. Counted from a root r instead of from C they are ρ_r(x_b), and a chord with that root scores

    s_b(r, q) = w_q · ρ_r(x_b) + β_q ,      q = major or minor,

with the same weights for the twelve roots: a chord known in one key is known in all. That no chord sounds has a score of
its own, from how strong the notes are beside the song's. The softmax of the scores gives the chances p_b of the 25
**chords**: 0–11 major on C, C♯ …, 12–23 minor, `NONE` = 24.

The weights are a logistic regression fitted once to 22 songs of the Beatles and Queen whose chords are published (New
ideas §13.9), in which a minor chord, four times rarer, counts double.

One beat says little, and a chord mostly outlasts it: the song's chords are the likeliest path through the beats when a
chord stays from one to the next with the chance `STAY` (Viterbi), and how sure each is, its chance given all the beats
under the same model (forward–backward).

Sevenths and sixths are read as the triad they are built on; diminished, augmented and suspended chords take the nearest
name.

**Heard by networks** (M46, `hz441.chords`). BTC and Tsumugi listen to the mix, and tell ten kinds of chord apart: `heard`
joins what they say, with today's reader where the song is separated and Tsumugi has not read it. The logarithms of the
chances are averaged over each beat and added up with weights,

    s_b(c) = Σ_k a_k · mean over the beat of ln p_k(c) ,      c = one of 121 (`chords.KINDS` on twelve roots, and none),

and the path is found as above. Readers that agree are too sure of themselves: the certainties come from g · s_b, with
g < 1 (`LEVELS`) so that what is said is what is so. Two answers come out of it:

- the *plain* chord, one of the same 25, a kind counting for the triad it stands on (`PLAIN`): all that compares chords uses it;
- a *kind* for a seventh or a diminished chord (`NAMED`), where it is likelier than not given the plain chord.

That chance, q over the beats a chord lasts, is right in jazz and far too high in pop, where sevenths are rare. Which music
it is shows in the song itself, in the share m of its time in which sevenths are heard, so it is corrected to

    logit q′ = u₀ + u₁ logit q + u₂ logit m ,

fitted to 68 recordings of jazz and 25 of pop and rock, which count alike (New ideas §13.11).

**The lowest note** (`lowest_notes`). A chord may stand on another of its notes than the root: C over E, written C/E. Tsumugi
also gives the chance of each note to lie lowest. Along a chord, the beats are told apart into those on the root, on each of
the notes in `UNDER`, and on any other, by the likeliest path as above; the chances of the notes are taken to the power `UNDER_HONEST`,
and one is told where its chance, given the beats of the chord, is over a half. Not in songs whose sevenths fill more than `WALKING` of
their time: there the bass walks around under a chord. Tried on the same 93 songs.

**With the other rounds** (M47, `analysis.rounds`): the verses or choruses that go through the same chords help to read each
other. The scores s_b are then changed before the path and the certainties are worked out, whatever they came from.

`best_chords` reads a song at the best level it allows, with its rounds. No Qt.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from ..chords import KINDS, NO_CHORD
from ..chords.store import LOWEST, ChordStore
from ..features.pitch import MIDI_LOW, NOTE_NAMES
from .rounds import with_other_rounds

VOICES = {"rest": (24, 96), "voice": (24, 96), "bass": (24, 60)}     # MIDI, from and up to (not included)
N_CHORDS, NONE = 25, 24
FLOOR = 0.05                # of a part's level: how much is added to a beat's total, so that a faint one has small shares
STAY = 0.2                  # small, as the notes of one beat already say much: 4.2 beats a chord, 4.1 in the published ones
SILENT = 1e-3               # of the song's level: with fewer notes there is no chord, whatever the scores
# From the root up in semitones: the root, the third (4 major, 3 minor) and the fifth (7) stand out.
MAJOR = np.array([
     4.7, -1.7,  0.4, -2.8,  3.8, -1.4, -1.5,  3.6, -1.6, -1.6,  0.1, -0.8,   # rest
     0.9, -0.8,  0.3, -0.9,  1.6, -0.6, -0.5,  1.5, -0.8, -0.2, -0.1,  0.2,   # voice
     1.7,  0.0, -0.4, -0.2,  0.4, -0.6, -0.1,  0.5, -0.7,  0.0, -0.3,  0.4,   # bass
])
MINOR = np.array([
     4.1, -2.7,  0.0,  3.5, -3.0, -0.2, -2.2,  2.8, -2.5, -1.1,  0.6, -1.3,   # rest
     1.4, -1.3,  0.1,  1.4, -1.2, -0.2, -0.3,  1.2, -1.5, -0.6,  0.1, -0.8,   # voice
     1.6, -0.5, -0.4,  0.9, -1.9, -0.5,  0.4,  0.6, -0.7, -0.9,  0.6,  0.6,   # bass
])
BIAS = np.array([-1.68, -1.12])           # of a major and a minor chord
NONE_WEIGHTS = np.array([2.80, -4.75])    # a constant, and the strength of the notes

# The networks' kinds: the triad each stands on (0 major, 1 minor), and those with a name of their own.
PLAIN = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 0])
NAMED = {KINDS.index("7"): ("7", "dominant seventh"), KINDS.index("min7"): ("m7", "minor seventh"),
         KINDS.index("maj7"): ("maj7", "major seventh"), KINDS.index("dim"): ("dim", "diminished")}
DIMINISHED = KINDS.index("dim")
# The same in plain words, after the root.
IN_WORDS = {KINDS.index("7"): "major with a minor seventh", KINDS.index("min7"): "minor with a minor seventh",
            KINDS.index("maj7"): "major with a major seventh", DIMINISHED: "minor with its fifth lowered"}
STAY_HEARD = 0.05           # as `STAY`, over the 121 chords of the networks

# The lowest note: semitones over the root of a major and of a minor chord, the third, the fifth and the two sevenths.
UNDER = ((4, 7, 10, 11), (3, 7, 10, 11))
STAY_UNDER = 0.5
UNDER_HONEST = 0.5
WALKING = 0.4


@dataclass(frozen=True)
class Level:
    """How well a song was listened to: what its chords are read from, and with which numbers (see above)."""
    label: str
    weights: dict[str, float]       # a, of the logarithms of each reader's chances
    honest: float                   # g
    named: tuple[float, float, float]       # u


LEVELS = {      # the better first
    "tsumugi": Level("Tsumugi and BTC", {"tsumugi": 0.6, "btc": 0.7}, 0.38, (0.45, 0.27, 0.45)),
    "btc+notes": Level("BTC and the parts' notes", {"btc": 0.85, "notes": 0.25}, 0.45, (1.1, 0.24, 0.68)),
    "btc": Level("BTC", {"btc": 1.0}, 0.45, (1.1, 0.24, 0.68)),
}
FROM_NOTES = "the parts' notes"         # what `chords` reads, as the labels above


def pitch_shares(notes: dict[str, np.ndarray]) -> np.ndarray:
    """(n, 3, 12): each part's square-rooted shares of the pitch classes at each beat, from its notes, (n, 84)."""
    out = []
    for part, (low, high) in VOICES.items():
        v = np.asarray(notes[part], np.float64)[:, low - MIDI_LOW:high - MIDI_LOW]
        v = v.reshape(len(v), (high - low) // 12, 12).sum(axis=1)       # (each range starts at a C)
        total = v.sum(axis=1, keepdims=True)
        level = np.percentile(total, 90) if len(total) else 0.0
        out.append(np.sqrt(v / np.maximum(total + FLOOR * level, 1e-12)))
    return np.stack(out, axis=1)


def strength(notes: dict[str, np.ndarray]) -> np.ndarray:
    """(n,): how strong the notes of the three parts are together, over the song's 90th percentile."""
    total = sum(np.asarray(notes[part], np.float64).sum(axis=1) for part in VOICES)
    level = np.percentile(total, 90) if len(total) else 0.0
    return total / level if level > 0 else np.zeros(len(total))


def from_roots(shares: np.ndarray) -> np.ndarray:
    """(n, 12, 36): `pitch_shares` counted from each of the twelve roots."""
    turned = np.stack([np.roll(shares, -r, axis=2) for r in range(12)], axis=1)
    return turned.reshape(len(shares), 12, 12 * len(VOICES))


def none_clues(strong: np.ndarray) -> np.ndarray:
    return np.stack([np.ones(len(strong)), np.sqrt(np.minimum(strong, 2.25))], axis=1)


def chances(notes: dict[str, np.ndarray]) -> np.ndarray:
    """(n, 25) the log chance of every chord at each beat, taken by itself."""
    x, strong = from_roots(pitch_shares(notes)), strength(notes)
    s = np.concatenate([x @ MAJOR + BIAS[0], x @ MINOR + BIAS[1], (none_clues(strong) @ NONE_WEIGHTS)[:, None]], axis=1)
    s[strong < SILENT, :NONE] = -50.0
    s -= s.max(axis=1, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=1, keepdims=True))


@njit(cache=True, nogil=True)
def _path(logp: np.ndarray, stay: float) -> np.ndarray:
    """The likeliest path (Viterbi): from any chord to any other with the same chance."""
    n, k = logp.shape
    keep, change = np.log(stay), np.log((1 - stay) / (k - 1))
    best, back = logp[0].copy(), np.zeros((n, k), np.int64)
    for t in range(1, n):
        top = best.argmax()
        moved = best[top] + change                  # read before `best` is written over
        for c in range(k):
            stayed = best[c] + keep
            back[t, c] = c if stayed >= moved else top
            best[c] = max(stayed, moved) + logp[t, c]
    path = np.zeros(n, np.int64)
    path[-1] = best.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


@njit(cache=True, nogil=True)
def _posterior(p: np.ndarray, stay: float) -> np.ndarray:
    """The chance of each chord at each beat given all the beats (forward–backward)."""
    n, k = p.shape
    change = (1 - stay) / (k - 1)
    ahead, behind = np.empty((n, k)), np.ones((n, k))
    ahead[0] = p[0] / p[0].sum()
    for t in range(1, n):
        a = (change + (stay - change) * ahead[t - 1]) * p[t]          # (ahead[t − 1] adds up to 1)
        ahead[t] = a / a.sum()
    for t in range(n - 2, -1, -1):
        q = p[t + 1] * behind[t + 1]
        b = change * q.sum() + (stay - change) * q
        behind[t] = b / b.sum()
    out = ahead * behind
    for t in range(n):
        out[t] /= out[t].sum()
    return out


@dataclass(frozen=True)
class Chords:
    """A song's chords: at each beat, which (`NONE` for none), and the chance of every one, given the whole song.
    Heard by networks, also the kind to name where it is not the plain chord's."""
    chord: np.ndarray       # (n,)
    chances: np.ndarray     # (n, 25)
    kind: np.ndarray | None = None          # (n,) of `NAMED`, or −1: the plain chord's name
    kind_sure: np.ndarray | None = None     # (n,) its chance if the plain chord is right
    alone: np.ndarray | None = None         # (n, 25) the chances without the help of the song's other rounds, if it had it
    lowest: np.ndarray | None = None        # (n,) the pitch class under the chord where it is not its root, or −1
    lowest_sure: np.ndarray | None = None   # (n,) its chance if the plain chord is right

    @property
    def sure(self) -> np.ndarray:
        """(n,) the chance of the plain chord."""
        return np.take_along_axis(self.chances, self.chord[:, None], axis=1)[:, 0]


def chords(notes: dict[str, np.ndarray], rounds: bool = False) -> Chords:
    """The chords from {part: (n, 84) notes} of the rest, the voice and the bass (`features.part_notes`); `rounds`: of a whole
    song, whose other rounds help."""
    logp = chances(notes)
    if not len(logp):
        return Chords(np.zeros(0, np.int64), np.zeros((0, N_CHORDS)))
    alone = _posterior(np.exp(logp), STAY)
    if not rounds:
        return Chords(_path(logp, STAY), alone)
    logp = _normal(with_other_rounds(logp, alone))
    return Chords(_path(logp, STAY), _posterior(np.exp(logp), STAY), alone=alone)


def level(btc: bool, tsumugi: bool, notes: bool) -> str | None:
    """The best level (`LEVELS`) that what there is of a song allows; None: no network has heard it."""
    if not btc:
        return None
    return "tsumugi" if tsumugi else "btc+notes" if notes else "btc"


def over_beats(logp: np.ndarray, first: float, rate: float, times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(n, 121): the mean of a network's answers (frames, 121) over each beat. Answer k is about the time from
    `first` + k / `rate` (s) to the next; each counts for the part of it that lies in the beat."""
    done = np.concatenate([np.zeros((1, logp.shape[1])), np.cumsum(logp, axis=0, dtype=np.float64)])

    def until(t: np.ndarray):
        x = np.clip((t - first) * rate, 0, len(logp))
        k = np.minimum(x.astype(np.int64), len(logp) - 1)
        return x, k, done[k] + (x - k)[:, None] * logp[k]

    start, k, before = until(np.asarray(times, np.float64))
    end, _, after = until(np.asarray(times, np.float64) + durations)
    span = (end - start)[:, None]
    # (A beat past the last answer takes that one.)
    return np.where(span > 1e-6, (after - before) / np.maximum(span, 1e-6), logp[k])


def _normal(s: np.ndarray) -> np.ndarray:
    s = s - s.max(axis=1, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=1, keepdims=True))


def of_kinds(logp: np.ndarray) -> np.ndarray:
    """(n, 121): the 25 chances of `chances`, each kind having its triad's: that reader does not tell them apart."""
    return np.concatenate([logp[:, 12 * q:12 * q + 12] for q in PLAIN] + [logp[:, NONE:]], axis=1)


def plain(chord: np.ndarray) -> np.ndarray:
    """The networks' chords, 0–120, as one of the 25."""
    kind = np.minimum(chord // 12, len(KINDS) - 1)
    return np.where(chord == NO_CHORD, NONE, 12 * PLAIN[kind] + chord % 12)


def in_plain(p: np.ndarray) -> np.ndarray:
    """(n, 25): the chances of the plain chords, from those of the networks' 121."""
    out = np.zeros((len(p), N_CHORDS))
    out[:, NONE] = p[:, NO_CHORD]
    for kind, triad in enumerate(PLAIN):
        out[:, 12 * triad:12 * triad + 12] += p[:, 12 * kind:12 * kind + 12]
    return out


def heard(btc: np.ndarray, tsumugi: np.ndarray | None = None, notes: dict[str, np.ndarray] | None = None,
          rounds: bool = False) -> Chords:
    """The chords of a song that networks have heard: the logarithms of their chances at each beat (`over_beats`), and the
    notes of its parts, as for `chords`, which count only without Tsumugi. `rounds`: its other rounds help."""
    if not len(btc):
        none = np.zeros(0, np.int64)
        return Chords(none, np.zeros((0, N_CHORDS)), none, np.zeros(0))
    by = LEVELS[level(True, tsumugi is not None, notes is not None)]
    said = {"btc": btc, "tsumugi": tsumugi}
    if "notes" in by.weights:
        said["notes"] = of_kinds(chances(notes))
    s = _normal(sum(a * said[name] for name, a in by.weights.items()))
    p = _posterior(np.exp(_normal(by.honest * s)), STAY_HEARD)
    folded, alone = in_plain(p), None
    if rounds:
        alone = folded
        s = _normal(with_other_rounds(s, alone))
        p = _posterior(np.exp(_normal(by.honest * s)), STAY_HEARD)
        folded = in_plain(p)
    path = _path(s, STAY_HEARD)
    chord = plain(path)
    kind, sure = _kinds(path, p, folded[np.arange(len(p)), chord], by.named)
    return Chords(chord, folded, kind, sure, alone)


def lowest_notes(found: Chords, logp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`Chords.lowest` and `lowest_sure` of a song, from the logarithms of the chances of each note to lie lowest at each
    beat (n, `NOTES`)."""
    n, sounds = len(found.chord), found.chord != NONE
    lowest, sure = np.full(n, -1), np.zeros(n)
    seventh = np.zeros(n, bool) if found.kind is None else (found.kind >= 0) & (found.kind != DIMINISHED)
    if seventh[sounds].sum() > WALKING * sounds.sum():
        return lowest, sure
    for a, b in _runs(found.chord):
        if not sounds[a]:
            continue
        root = found.chord[a] % 12
        told = np.r_[root, (root + np.array(UNDER[found.chord[a] // 12])) % 12]
        s = UNDER_HONEST * _normal(np.column_stack([logp[a:b, told], np.logaddexp.reduce(np.delete(logp[a:b], told, axis=1), axis=1)]))
        path, p = _path(s, STAY_UNDER), _posterior(np.exp(s), STAY_UNDER)
        for i, j in _runs(path):
            chance = p[i:j, path[i]].mean()
            if 0 < path[i] < len(told) and chance > 0.5:
                lowest[a + i:a + j], sure[a + i:a + j] = told[path[i]], chance
    return lowest, sure


def _runs(x: np.ndarray) -> list[tuple[int, int]]:
    """The stretches of equal numbers: from and up to (not included)."""
    cuts = np.flatnonzero(np.diff(x) != 0) + 1
    return list(zip(np.r_[0, cuts].tolist(), np.r_[cuts, len(x)].tolist())) if len(x) else []


def best_chords(track_id: int, store: ChordStore | None, times: np.ndarray, durations: np.ndarray,
                notes: Callable[[], dict[str, np.ndarray] | None], lowest: bool = False) -> tuple[Chords | None, str]:
    """The chords of a song at its beats from the best there is of it, and what that was: the networks' answers in `store`,
    else the `notes` of its parts, asked for only if they count; (None, "") if there is neither. Its rounds help. `lowest`: with
    the notes under them too, if they are known."""
    said = {}
    if store is not None:
        for network in ("btc", "tsumugi"):
            found = store.load(track_id, network)
            if found is None and network == "btc":
                break
            if found is not None:
                said[network] = over_beats(*found, times, durations)
    own = None if "tsumugi" in said else notes()
    by = level("btc" in said, "tsumugi" in said, own is not None)
    if by is not None:
        found = heard(said["btc"], said.get("tsumugi"), own, rounds=True)
        under = store.load(track_id, LOWEST) if store is not None and lowest and "tsumugi" in said else None
        if under is not None:
            found = replace(found, **dict(zip(("lowest", "lowest_sure"), lowest_notes(found, over_beats(*under, times, durations)))))
        return found, LEVELS[by].label
    return (None, "") if own is None else (chords(own, rounds=True), FROM_NOTES)


def _kinds(path: np.ndarray, p: np.ndarray, triad: np.ndarray, named: tuple[float, float, float]
           ) -> tuple[np.ndarray, np.ndarray]:
    """For each beat the kind to name, or −1, and its chance given the plain chord, of which `triad` is the chance: one
    answer for all the beats that a chord of the path lasts."""
    n = len(path)
    starts = np.flatnonzero(np.r_[True, path[1:] != path[:-1]])
    lasts = np.diff(np.r_[starts, n])
    q = np.repeat(np.add.reduceat(p[np.arange(n), path], starts) / np.add.reduceat(triad, starts), lasts)
    kinds = path // 12
    can = np.isin(kinds, list(NAMED))
    counted = (path != NO_CHORD) & (kinds != DIMINISHED)
    share = (q[counted & can].sum() + 0.5) / (counted.sum() + 2)        # of sevenths; a quarter if nothing is known
    x = named[0] + named[1] * _logit(q) + named[2] * _logit(share)
    sure = np.where(can, 1 / (1 + np.exp(-x)), 0.0)
    return np.where(sure > 0.5, kinds, -1), sure


def _logit(q):
    q = np.clip(q, 1e-3, 1 - 1e-3)
    return np.log(q / (1 - q))


def chord_name(chord: int, short: bool = False, kind: int = -1, lowest: int = -1) -> str:
    """"A minor", "E♭ major", "no chord"; `short`: "Am", "E♭", "–". With a `kind` (`Chords.kind`), that one's: "C dominant
    seventh", "C7". With the note under it (`Chords.lowest`): "C major over E", "C/E"."""
    if lowest >= 0 and chord != NONE:
        return chord_name(chord, short, kind) + ("/" if short else " over ") + NOTE_NAMES[lowest]
    if chord == NONE:
        return "–" if short else "no chord"
    root, minor = NOTE_NAMES[chord % 12], chord >= 12
    if kind >= 0:
        return root + NAMED[kind][0] if short else f"{root} {NAMED[kind][1]}"
    if short:
        return root + ("m" if minor else "")
    return f"{root} {'minor' if minor else 'major'}"
