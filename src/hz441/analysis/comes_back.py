"""What comes back of each part of a song (M49): where the bass, the piano or the singer plays the same again.

The recurrence plot (`analysis.recurrence`) asks this of the whole sound. Here it is asked of what one part plays, taken from its
separated sound:

- each beat b is a vector f(b): the part's notes by pitch class (12, so that the same tune an octave higher is the same), or for the
  drums their hits (3 bands × 12 places of the beat, `features.hits`). It is scaled to length 1, but for the softest fifth of the
  beats, which are left shorter; and the part's mean vector is taken away, so that what it plays all the time does not count;
- a **passage** p(i) is the `BEATS` beats from beat i on, one after another in one vector. Two passages are as alike as the angle
  between them says,

      s(i, j) = p(i) · p(j) / (|p(i)| |p(j)|)

  A tune that is played again draws a diagonal line, as in a recurrence plot;
- a passage **comes back** if another one that shares no beat with it is more alike than a limit, `ALIKE`; a part comes back in the
  share of its passages that do. Only passages in which it plays most of the time count (`MOST`).

Hits are never as alike as notes, as each falls a little early or late, so the drums have a lower limit, `DRUMS_ALIKE`. Both were
tried on passages of *another* song, where only chance finds a like one: it does for 4 % of the bass's, 1 % of the voice's and 2 % of
the drums'.

`tune_returns` asks it of the **tune**: of what each one plays while it leads (`analysis.lead`), whoever it is, so that a theme that
the trumpet takes over from the saxophone has come back. In jazz records whose sections are marked, 36 % of the tune comes back in the
themes, and 8 % in the solos (New ideas §13.17.3). How much of a song's tune and of its bass does are two of the song statistics
(`line_statistics`). No Qt.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..config import FeatureConfig
from ..features.part_notes import drum_hits, part_notes
from ..parts import PARTS
from ..parts.pair import LEFT
from ..parts.store import PartsStore
from ..progress import Progress, report
from .lead import Lead, who_leads
from .parts import PLAYS, over_beats, under_the_rest
from .tune import tune_pitch

TUNE = "tune"           # what whoever leads plays, beside the names of the parts
BEATS = 8               # of a passage
ALIKE = 0.7             # two passages more alike than this are the same played again …
DRUMS_ALIKE = 0.5       # … or than this, of the drums
MOST = 0.75             # of its beats: a part plays in a passage if it does in so many
SOFT = 20               # percentile: beats with less than this much in them stay shorter than the others
LEAST = 64              # beats that a part must play in a song to be read
PASSAGES = 48           # whole passages that a song statistic needs
_ROWS = 1024            # passages compared at a time


@dataclass(frozen=True, eq=False)
class Returns:
    """The passages of one part of a song, and which of them come back."""

    passages: np.ndarray            # (m, features) each of length 1; m = beats − `BEATS` + 1
    whole: np.ndarray               # (m,) whether the part plays in most of it
    best: np.ndarray                # (m,) how alike the most alike other passage is, −1 where there is none
    limit: float = ALIKE            # from where on two are the same
    _pooled: dict = field(default_factory=dict, repr=False)

    @property
    def share(self) -> float:
        """How much of what the part plays comes back, 0–1; NaN if it plays no whole passage."""
        return float((self.best[self.whole] > self.limit).mean()) if self.whole.any() else float("nan")

    def alike(self, i: np.ndarray | int, j: np.ndarray | int) -> np.ndarray:
        """How alike the passages from beats i and j on are (−1 to 1); NaN where there is none, or the part does not play."""
        i, j = np.broadcast_arrays(i, j)
        there = (i >= 0) & (j >= 0) & (i < len(self.whole)) & (j < len(self.whole))
        a, b = np.where(there, i, 0), np.where(there, j, 0)
        there = there & self.whole[a] & self.whole[b]
        return np.where(there, np.einsum("...k,...k->...", self.passages[a], self.passages[b]), np.nan)

    def pooled(self, cuts: np.ndarray) -> np.ndarray:
        """(k, k) the most alike of the pairs of passages that begin between two `cuts` (rising beats, from each to the next): what
        a point of a picture shows. NaN where there is none. Kept for the last `cuts` asked for."""
        key = np.asarray(cuts, np.int64).tobytes()
        if key not in self._pooled:
            self._pooled.clear()
            self._pooled[key] = _pool(self.passages, self.whole, np.asarray(cuts, np.int64))
        return self._pooled[key]


def _pool(p: np.ndarray, whole: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    out = np.full((len(cuts), len(cuts)), np.nan, np.float32)
    k = int(np.searchsorted(cuts, len(p)))          # the last passage begins some beats before the end
    if not k:
        return out
    ends = np.append(cuts[1:k], len(p))
    for a in range(0, k, _ROWS):
        rows = slice(int(cuts[a]), int(ends[min(a + _ROWS, k) - 1]))
        s = p[rows] @ p.T
        s[~whole[rows]] = -2
        s[:, ~whole] = -2
        if len(p) > k:
            s = np.maximum.reduceat(np.maximum.reduceat(s, cuts[:k], axis=1), cuts[a:a + _ROWS][:k - a] - cuts[a], axis=0)
        out[a:a + _ROWS, :k][:len(s)] = np.where(s < -1.5, np.nan, s)
    return out


def _best_other(p: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """(m,) the most alike of the passages that share no beat with each one."""
    m = len(p)
    out, at = np.full(m, -1.0, np.float32), np.arange(m)
    if not whole.any():
        return out
    for a in range(0, m, _ROWS):
        s = p[a:a + _ROWS] @ p.T
        s[np.abs(at[a:a + _ROWS, None] - at) < BEATS] = -1
        s[:, ~whole] = -1
        out[a:a + _ROWS] = s.max(axis=1)
    return np.where(whole, out, -1.0)


def returns(played: np.ndarray, on: np.ndarray, limit: float = ALIKE) -> Returns | None:
    """What comes back of a part, from what it plays at each beat ((beats, features) not negative) and whether it does; None if it
    plays less than `LEAST` beats."""
    on = np.asarray(on, bool)
    m = len(on) - BEATS + 1
    if on.sum() < LEAST or m < 1:
        return None
    f = np.where(on[:, None], played, 0).astype(np.float32)
    size = np.linalg.norm(f, axis=1)
    f /= np.maximum(size, max(float(np.percentile(size[on], SOFT)), 1e-9))[:, None]
    f -= f[on].mean(axis=0) * on[:, None]
    p = np.concatenate([f[k:k + m] for k in range(BEATS)], axis=1)
    p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9)
    whole = np.convolve(on, np.ones(BEATS), "valid") >= MOST * BEATS
    return Returns(p, whole, _best_other(p, whole), limit)


def pitch_classes(notes: np.ndarray) -> np.ndarray:
    """(beats, 12) the notes of each beat, whatever their octave, from (beats, 84) semitones."""
    return notes.reshape(len(notes), notes.shape[1] // 12, 12).sum(axis=1)


def song_returns(store: PartsStore, track_id: int, cfg: FeatureConfig, times: Sequence[float], durations: Sequence[float],
                 only: str | None = None) -> dict[str, Returns] | None:
    """{part or instrument: what comes back of it}, from top to bottom, of a song's voice, bass, drums, and its instruments or, if
    they were not separated, the rest; of the one called `only`, if given. Without those that hardly play; and without percussion
    unless it leads somewhere, as a vibraphone does, since its notes mean nothing else. None if the song is not separated, or its
    parts have not been read."""
    if not store.exists(track_id):
        return None
    times, durations = np.asarray(times), np.asarray(durations)
    own = store.instruments(track_id)
    names = [name for name in under_the_rest(own) if name != LEFT and not (name == "rest" and own) and only in (None, name)]
    hits = drum_hits(store, track_id, cfg, len(times))
    notes = part_notes(store, track_id, cfg, len(times), [name for name in names if name != "drums"])
    if hits is None or notes is None:
        return None
    if "percussion" in names:
        lead = who_leads(store, track_id, cfg, times, durations)
        if lead is None or not (np.array(lead.names)[lead.who] == "percussion").any():
            names.remove("percussion")
    parts = store.levels(track_id)
    everybody = (*PARTS, *own)
    power = np.concatenate([parts[:-1], store.instrument_levels(track_id), parts[-1:]]) if own else parts
    on = dict(zip(everybody, over_beats(power, times, durations) > PLAYS))
    found = {name: returns(hits.reshape(len(hits), -1), on[name], DRUMS_ALIKE) if name == "drums" else
             returns(pitch_classes(notes[name]["notes"]), on[name]) for name in names}
    return {name: r for name, r in found.items() if r is not None}


def tune_returns(lead: Lead, notes: Mapping[str, np.ndarray]) -> Returns | None:
    """What comes back of the tune: of the notes ({name: (beats, 84)}) of whoever leads at each beat. The drums' solos have none."""
    played, on = np.zeros((len(lead.who), 12), np.float32), np.zeros(len(lead.who), bool)
    for i, name in enumerate(lead.names):
        if name in notes:
            mine = lead.who == i
            played[mine] = pitch_classes(notes[name][mine])
            on[mine] = lead.levels[i, mine] > PLAYS
    return returns(played, on)


def song_tune(store: PartsStore, track_id: int, cfg: FeatureConfig, times: np.ndarray, durations: np.ndarray
              ) -> tuple[Returns, Lead] | None:
    """What comes back of a song's tune, and who leads in it; None if nobody is known to, or there is too little of it."""
    lead = who_leads(store, track_id, cfg, times, durations)
    if lead is None:
        return None
    notes = part_notes(store, track_id, cfg, len(times), [name for name in lead.names if name != "drums"])
    found = None if notes is None else tune_returns(lead, {name: v["notes"] for name, v in notes.items()})
    return None if found is None else (found, lead)


def _statistic(found: Returns | None) -> float:
    return found.share if found is not None and found.whole.sum() >= PASSAGES else float("nan")


def line_statistics(store: PartsStore, track_id: int, cfg: FeatureConfig, times: np.ndarray, durations: np.ndarray) -> dict[str, float]:
    """The song statistics of a song's tune and bass that are known: the median pitch of its tune and how much of it comes back, if
    somebody is known to lead; and how much of its bass does."""
    out, lead = {}, who_leads(store, track_id, cfg, times, durations)
    names = ("bass", *(name for name in lead.names if name not in ("bass", "drums"))) if lead is not None else ("bass",)
    notes = part_notes(store, track_id, cfg, len(times), names)
    if notes is None:
        return out
    notes = {name: v["notes"] for name, v in notes.items()}
    bass = over_beats(store.levels(track_id), times, durations)[PARTS.index("bass")] > PLAYS
    out["bass_returns"] = _statistic(returns(pitch_classes(notes["bass"]), bass))
    if lead is not None:
        out |= {"tune_pitch": tune_pitch(lead.tune), "tune_returns": _statistic(tune_returns(lead, notes))}
    return {key: float(v) for key, v in out.items() if np.isfinite(v)}


def lines_of_songs(store: PartsStore, cfg: FeatureConfig, emb, track_ids: Iterable[int],
                   progress: Progress | None = None) -> dict[int, dict[str, float]]:
    """The `line_statistics` of those of these songs of a space that are separated."""
    todo = sorted(store.ids().intersection(int(t) for t in track_ids))
    out = {}
    for i, tid in enumerate(todo):
        report(progress, "Tunes", i, len(todo))
        rows = emb.rows(tid)
        try:
            out[tid] = line_statistics(store, tid, cfg, emb.times[rows], emb.durations[rows])
        except (OSError, ValueError):           # removed meanwhile, or damaged
            continue
    return out
