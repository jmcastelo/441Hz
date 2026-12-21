"""Selection-wide facts about the sound states of one space, computed once and shared by the views."""

from __future__ import annotations

import numpy as np

from ..analysis.states import (changes, longest_run, state_histograms, state_profiles, state_shares, stretches,
                               transition_counts)
from ..analysis.state_colors import sound_order
from ..analysis.state_names import state_words
from ..embedding.measures import MEASURES
from ..embedding.model import Embedding

# Measures used to put a state into words: (scalar, word when low, word when high).
WORDS = [("loudness", "quiet", "loud"), ("brightness", "dark", "bright"), ("noisiness", "tonal", "noisy"),
         ("onset", "smooth", "percussive"), ("loudness_var", "steady", "pulsing"),
         ("register", "low register", "high register")]
PROFILE = [w[0] for w in WORDS]


class StateInfo:
    def __init__(self, emb: Embedding, model=None, cfg=None):
        """`model`: the space's fitted model, to name states from the space's own measures (see
        analysis/state_names.py); without it, states are named from six scalar measures."""
        self.emb = emb
        self.n = emb.n_states
        self.shares = state_shares(emb)                       # (K,) share of the selection's time
        self.profile = state_profiles(emb, PROFILE)           # (K, len(PROFILE)) percentiles 0..1
        self.counts = transition_counts(emb)                  # (K, K) incl. self-loops
        moves = self.counts.copy()
        np.fill_diagonal(moves, 0)
        self.moves = moves / np.maximum(moves.sum(axis=1, keepdims=True), 1e-9)   # where a state goes next
        stay = np.diag(self.counts) / np.maximum(self.counts.sum(axis=1), 1e-9)
        self.stay = stay                                       # chance of staying, per segment
        self.histograms = state_histograms(emb)                # (T, K)
        self.n_songs = (self.histograms > 0.01).sum(axis=0)    # songs spending >1 % of their time there
        # Order for displays: most used states first (or alike states together, `by_sound`).
        self.order = np.argsort(-self.shares)
        self._by_sound: np.ndarray | None = None
        self.named: list[str] | None = None
        if model is not None and emb.state_centers is not None:
            try:
                extra = {} if cfg is None else {"n_mels": cfg.n_mels, "fmin": cfg.fmin, "fmax": cfg.fmax}
                self.named = state_words(model, emb.state_centers, self.shares, **extra)
            except Exception:  # noqa: BLE001 - a model that does not fit the space: fall back
                self.named = None

    @property
    def by_sound(self) -> np.ndarray:
        """The states along a path through their colours by sound (`state_colors.sound_order`), so
        that alike states sit together; most used first without centres."""
        if self._by_sound is None:
            c = self.emb.state_centers
            self._by_sound = sound_order(c) if c is not None and len(c) == self.n else self.order
        return self._by_sound

    def words(self, s: int) -> str:
        """What the state sounds like, from its space's own measures (e.g. 'around A major', 'warm,
        deep bass'); without the space's model, from six scalar measures (see `scalar_words`)."""
        if self.named is not None and 0 <= s < len(self.named):
            return self.named[s]
        return self.scalar_words(s)

    def scalar_words(self, s: int) -> str:
        """e.g. 'loud, bright, percussive' (the clearly high or low measures), else e.g. 'rather
        loud' (the one that sets the state apart most), else 'middling'."""
        out = []
        for j, (_, low, high) in enumerate(WORDS):
            v = self.profile[s, j]
            if np.isfinite(v) and v >= 0.7:
                out.append(high)
            elif np.isfinite(v) and v <= 0.3:
                out.append(low)
        if out:
            return ", ".join(out)
        # Nothing clearly high or low: the measure that sets it apart most, if any does.
        dev = np.abs(np.nan_to_num(self.profile[s] - 0.5))
        j = int(np.argmax(dev)) if len(dev) else 0
        if len(dev) and dev[j] >= 0.08:
            _, low, high = WORDS[j]
            return "rather " + (high if self.profile[s, j] > 0.5 else low)
        return "middling"

    def name(self, s: int) -> str:
        """e.g. '3 · loud, bright, percussive' (the number keeps names unique)."""
        return f"{s} · {self.words(s)}"

    def top_songs(self, s: int, n: int = 3) -> list[tuple[int, float]]:
        col = self.histograms[:, s]
        idx = np.argsort(-col)[:n]
        return [(int(self.emb.track_ids[i]), float(col[i])) for i in idx if col[i] > 0]

    def next_states(self, s: int, n: int = 3) -> list[tuple[int, float]]:
        row = self.moves[s]
        idx = np.argsort(-row)[:n]
        return [(int(j), float(row[j])) for j in idx if row[j] > 0]

    def describe(self, s: int, label) -> str:
        """Multi-line tooltip text; `label(track_id)` names songs."""
        lines = [f"State {s}: {self.words(s)}",
                 f"{self.shares[s]:.1%} of the selection's time · in {self.n_songs[s]} songs · "
                 f"stays {self.stay[s]:.0%} of the time"]
        prof = " · ".join(f"{MEASURES[m].label.split(' (')[0].lower()} {self.profile[s, j]:.0%}"
                          for j, m in enumerate(PROFILE) if np.isfinite(self.profile[s, j]))
        if prof:
            lines.append(f"Percentile: {prof}")
        top = self.top_songs(s)
        if top:
            lines.append("Most in: " + "; ".join(f"{label(t)} ({h:.0%})" for t, h in top))
        nxt = self.next_states(s)
        if nxt:
            lines.append("Moves on to: " + ", ".join(f"{j} ({p:.0%})" for j, p in nxt))
        return "\n".join(lines)

    def examples(self, s: int, n: int = 6, prefer: int = -1, then: int | None = None) -> list[tuple[int, float]]:
        """(track, time) of long stretches of state `s` (followed by `then`, if given) in up to n songs:
        the preferred song first if it has one, then the songs that use the state most."""
        order = [int(self.emb.track_ids[i]) for i in np.argsort(-self.histograms[:, s])[:40 if then is None else 200]
                 if self.histograms[i, s] > 0]
        out = []
        for tid in dict.fromkeys(([prefer] if prefer >= 0 and prefer in self.emb else []) + order):
            t = longest_run(self.emb, tid, s, then)
            if t is not None:
                out.append((tid, t))
            if len(out) == n:
                break
        return out

    def where_to_hear(self, s: int, prefer: int = -1, then: int | None = None) -> tuple[int, float] | None:
        """(track, time) of a long stretch of state `s` (followed by `then`, if given): in the
        preferred song if it has one, else in the song that uses the state most."""
        candidates = ([prefer] if prefer >= 0 and prefer in self.emb else []) + \
            [int(self.emb.track_ids[i]) for i in np.argsort(-self.histograms[:, s])[:20 if then is None else 200]]
        for tid in candidates:
            t = longest_run(self.emb, tid, s, then)
            if t is not None:
                return tid, t
        return None

    # --- tours: excerpts to hear one after another, (track, start, end) in seconds ------------

    def _songs_using(self, s: int, prefer: int = -1, limit: int = 200) -> list[int]:
        order = [int(self.emb.track_ids[i]) for i in np.argsort(-self.histograms[:, s])[:limit]
                 if self.histograms[i, s] > 0]
        return list(dict.fromkeys(([prefer] if prefer >= 0 and prefer in self.emb else []) + order))

    def song_tour(self, track_id: int, s: int, min_length: float = 1.0) -> list[tuple[int, float, float]]:
        """Every stretch of state `s` in one song, in time order, at its own length; blips shorter
        than `min_length` are left out (unless there is nothing else)."""
        found = stretches(self.emb, track_id, s)
        long = [x for x in found if x[1] - x[0] >= min_length]
        if not long and found:
            long = [max(found, key=lambda x: x[1] - x[0])]
        return [(int(track_id), a, b) for a, b in long]

    def state_tour(self, s: int, n: int = 6, prefer: int = -1) -> list[tuple[int, float, float]]:
        """The longest stretch of state `s` in each of up to n songs (the preferred song first, then
        the songs that use it most): does the state sound the same in different songs?"""
        out = []
        for tid in self._songs_using(s, prefer, 40):
            found = stretches(self.emb, tid, s)
            if found:
                a, b = max(found, key=lambda x: x[1] - x[0])
                out.append((tid, a, b))
            if len(out) == n:
                break
        return out

    def change_tour(self, a: int, b: int, song: int = -1, n: int = 6, prefer: int = -1,
                    around: float = 4.0) -> list[tuple[int, float, float]]:
        """Places where state `a` turns into `b`, from `around` s before the change to `around` s
        after it (within the song, whatever the length of the two stretches: the state after a
        change often lasts only a beat): every one in `song` if given, else the one with the longest
        `a` stretch in each of up to n songs."""
        def window(tid, x):
            rows = self.emb.rows(tid)
            song_end = float(self.emb.times[rows][-1] + self.emb.durations[rows][-1])
            change = x[1]
            return int(tid), max(0.0, change - around), min(song_end, change + around)

        if song >= 0:
            return [window(song, x) for x in changes(self.emb, song, a, b)]
        out = []
        for tid in self._songs_using(a, prefer):
            found = changes(self.emb, tid, a, b)
            if found:
                out.append(window(tid, max(found, key=lambda x: x[1] - x[0])))
            if len(out) == n:
                break
        return out
