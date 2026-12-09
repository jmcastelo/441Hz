"""Selection-wide facts about the sound states of one space, computed once and shared by the views."""

from __future__ import annotations

import numpy as np

from ..analysis.states import (longest_run, state_histograms, state_profiles, state_shares, transition_counts)
from ..embedding.measures import MEASURES
from ..embedding.model import Embedding

# Measures used to put a state into words: (scalar, word when low, word when high).
WORDS = [("loudness", "quiet", "loud"), ("brightness", "dark", "bright"), ("noisiness", "tonal", "noisy"),
         ("onset", "smooth", "percussive"), ("loudness_var", "steady", "pulsing")]
PROFILE = [w[0] for w in WORDS]


class StateInfo:
    def __init__(self, emb: Embedding):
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
        # Order for displays: most used states first.
        self.order = np.argsort(-self.shares)

    def words(self, s: int) -> str:
        """e.g. 'loud, bright, percussive' (only the clearly high or low measures)."""
        out = []
        for j, (_, low, high) in enumerate(WORDS):
            v = self.profile[s, j]
            if np.isfinite(v) and v >= 0.7:
                out.append(high)
            elif np.isfinite(v) and v <= 0.3:
                out.append(low)
        return ", ".join(out) or "middling"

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
