"""Walks: new music stitched from consecutive pieces of the selection's songs.

From a starting beat the walk plays on in its song, then **jumps** to a beat of another song (or
elsewhere in the same one) that continues what was playing, and so on. A jump is judged on both
sides of the cut, as a weighted mean of distances in the space's full coordinates:

- **look ahead** (`look_ahead` beats): what *would have come next* in the song being left, against
  the candidate and its following beats, aligned beat by beat;
- **look back** (`look_back` beats): what was just played, against the candidate's preceding beats
  in its own song (`Corpus.junction`).

Each beat further from the cut weighs `DECAY` times less. Candidates are found by the window search
of `matching.py` on the whole context around the cut (the look-back beats and the next beats of the
song being left, as one window), then scored exactly.

**Pieces** last either a *fixed* number of beats, or (*adaptive*) between `min_piece` and
`max_piece` beats, cut at the beat whose best jump is best within that window. With a
`threshold` (a share, e.g. 0.3), a window whose best jump is not within the best 30 % of the
windows the walk has seen so far lets the piece carry on into the next window, so the walk jumps
only where it joins well (as long as its song lasts, for at most `CARRY_LIMIT` windows). The
threshold calibrates itself on the walk: jumps judged after other jumps (the look back then spans
several songs) score worse than any sample of jumps taken from songs as they are.

**Tempo**: beats at their own lengths (*free*), or every piece *stretched* (pitch kept) so its
beats last the walk's beat (set, or the starting song's), the ratio folded by factors of 2 into
[1/√2, √2] (`fold`): a song felt at double or half the tempo keeps its feel.

**Guard rails**: no beat played twice; a song is not jumped to within the last `no_repeat` pieces
(the song playing counts, so with `no_repeat` the walk never jumps within it: repeats of a chorus
would join too well); the pool; optionally never within the same song (nor to another version); at a song's end, before silence or before a beat
already played, the piece ends and the walk jumps. **Variety** picks among the best candidates
with a seed (`matching.pick`).

A `Walk` keeps its state, so it can be planned on and on (`more`): endless walks are planned a
stretch ahead while they play. Pieces are `shadow.Piece`s on the walk's own timeline (`at` from
0), gathered in a `ShadowPlan`, so the shadow's stream and renderer play them as they are.

**Keeping a walk**: `Walker.resume` rebuilds a walk from pieces kept (after removing one, or to
*re-roll* the jump after them: another destination, then planned on from there), and a walk is
saved as a *recipe* (`to_recipe`, `from_recipe`: its options and pieces as JSON-ready data).

No Qt here.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .matching import DECAY, Corpus, pick
from .shadow import Piece, ShadowPlan, _meta

PIECES = ("fixed", "adaptive")
TEMPOS = ("free", "stretch")
GAIN_LIMITS = (-12.0, 12.0)   # dB, a piece's loudness correction towards the start's
CANDIDATES = 60               # candidates scored per cut
HISTORY = 64                  # beats played kept for the look back
THRESHOLD_WARMUP = 8          # windows a walk sees before its threshold applies
CARRY_LIMIT = 8               # a piece carries on for at most this many windows past a bad one
REF_BEATS = 8                 # the start's loudness: over its first beats
RECIPE_VERSION = 1


@dataclass(frozen=True)
class WalkOptions:
    pieces: str = "adaptive"     # "fixed" or "adaptive"
    every: int = 4               # fixed: beats per piece
    min_piece: int = 4           # adaptive: shortest piece (beats)
    max_piece: int = 16          # adaptive: longest piece, unless carrying on past a bad window
    look_back: int = 4           # beats just played compared with the candidate's preceding beats
    look_ahead: int = 2          # beats that would have come next compared with the candidate's
    threshold: float = 0.0       # adaptive: jump only within the best share of jumps (0 = off)
    variety: int = 3             # pick among the best this many (1 = always the best)
    seed: int = 0
    no_repeat: int = 6           # a song is not jumped to within this many pieces
    other_songs: bool = False    # never jump within the same song
    crossfade: float = 0.04      # s at each jump
    crossfade_beats: float = 0.0  # if > 0: that many of the starting song's beats instead
    tempo: str = "free"          # "free": beats at their own lengths; "stretch": to a common beat
    beat: float = 0.0            # stretch: the common beat (s); 0 = the starting song's


PRESETS: dict[str, WalkOptions] = {
    "Collage": WalkOptions(pieces="fixed", every=1, look_back=0, look_ahead=1, crossfade=0.008),
    "Patchwork": WalkOptions(pieces="fixed", every=4, look_back=0, look_ahead=2, crossfade=0.02),
    "Drift": WalkOptions(pieces="adaptive", min_piece=4, max_piece=16, look_back=4, look_ahead=2, crossfade=0.04),
    "Wander": WalkOptions(pieces="adaptive", min_piece=2, max_piece=8, look_back=1, look_ahead=2, crossfade=0.04),
    "DJ": WalkOptions(pieces="adaptive", min_piece=16, max_piece=64, look_back=8, look_ahead=4, crossfade_beats=1.0),
}


@dataclass
class WalkPiece(Piece):
    row: int = -1        # its first beat (a row of the space)
    beats: int = 0


def fold(ratio: float) -> float:
    """A tempo ratio folded by factors of 2 into [1/√2, √2]: a song felt at double or half the
    tempo is not stretched twice as much."""
    while ratio > 2 ** 0.5:
        ratio /= 2
    while ratio < 2 ** -0.5:
        ratio *= 2
    return ratio


def _weights(n: int) -> np.ndarray:
    return DECAY ** np.arange(n)


class Walker:
    """Walks within one space (an `Embedding`) and a pool of songs; `tracks` as in `ShadowMatcher`.
    The search indexes are built on first use and kept for the next walks."""

    def __init__(self, emb, tracks: Mapping[int, object], pool: Iterable[int] | None = None):
        self.emb = emb
        self.corpus = Corpus(emb, pool)
        self.meta = [_meta(tracks[int(t)]) if int(t) in tracks else ("", f"#{t}") for t in emb.track_ids]
        self.loud = emb.scalar("loudness")

    def start(self, row: int, options: WalkOptions = WalkOptions()) -> Walk:
        """A walk from the beat at `row` (the next audible one if it is silent)."""
        if options.pieces not in PIECES:
            raise ValueError(f"unknown pieces '{options.pieces}'")
        if options.tempo not in TEMPOS:
            raise ValueError(f"unknown tempo '{options.tempo}'")
        return Walk(self, int(row), options)

    def walk(self, row: int, options: WalkOptions = WalkOptions(), seconds: float = 60.0) -> ShadowPlan:
        """A walk of at least `seconds` (shorter if it runs out of places to go)."""
        w = self.start(row, options)
        w.more(seconds)
        return w.plan

    def resume(self, pieces: list[WalkPiece], options: WalkOptions, avoid: Iterable[int] = (),
               attempt: int = 0) -> Walk:
        """A walk made of `pieces` (copies, re-timed one after the other from 0), going on from
        the end of the last with a jump picked anew: never to the rows in `avoid` (unless there is
        nowhere else), picked with a seed of its own (`options.seed`, the pieces kept, `attempt`)."""
        if not pieces:
            raise ValueError("no pieces to resume from")
        cp = self.corpus
        w = self.start(pieces[0].row, options)
        w.rng = np.random.default_rng([options.seed, len(pieces), attempt])
        kept: list[WalkPiece] = []
        for i, p in enumerate(pieces):
            rows = np.arange(p.row, p.row + max(1, p.beats))
            w.played[rows] = True
            w.history = (w.history + rows.tolist())[-HISTORY:]
            if i:
                w.recent.append(int(cp.song[p.row]))
            kept.append(dataclasses.replace(p, at=w.time))
            w.time += p.length
        w.plan.extend(kept)
        w.window_bests = [p.distance for p in kept[1:] if np.isfinite(p.distance)]
        last = kept[-1]
        q = last.row + max(1, last.beats) - 1
        avoid = set(int(r) for r in avoid)
        c, sc = self.jumps([(q, w.history)], options, w._song_ok(int(cp.song[q])), w.played)[0]
        if not len(c):                                   # recent songs allowed again
            relaxed = np.ones(cp.n_songs, bool)
            if options.other_songs:
                relaxed[int(cp.song[q])] = False
            c, sc = self.jumps([(q, w.history)], options, relaxed, w.played)[0]
        ok = np.array([int(r) not in avoid for r in c], bool)
        if ok.any():
            c, sc = c[ok], sc[ok]
        if len(c):
            i = pick(sc, options.variety, w.rng)
            w.next_row, w.next_score = int(c[i]), float(sc[i])
            w.recent.append(int(cp.song[w.next_row]))
        else:
            w.next_row = -1
        return w

    # --- jumps ------------------------------------------------------------------------------

    def _context(self, q: int, look_back: int, look_ahead: int) -> tuple[int, int, int]:
        """Around a cut after row q: (first row of the search window, beats before the cut in it,
        beats after it). The beats after are the ones that would have come next (audible, in q's
        song); with none, the window keeps at least q itself."""
        cp = self.corpus
        after = 0
        while after < look_ahead and q + 1 + after < cp.end[q] and cp.audible[q + 1 + after]:
            after += 1
        before = min(look_back, q - cp.start[q] + 1)
        if after == 0:
            before = max(before, 1)
        return q - before + 1, before, after

    def jumps(self, cuts: list[tuple[int, list[int]]], options: WalkOptions, song_ok: np.ndarray,
              played: np.ndarray, k: int = CANDIDATES) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each cut (q, history: rows played up to and including q), the candidate first rows
        of the next piece and their scores (lower is better)."""
        cp, X = self.corpus, self.corpus.X
        ctx = [self._context(q, options.look_back, options.look_ahead) for q, _ in cuts]
        out: list = [None] * len(cuts)
        by_n: dict[int, list[int]] = {}
        for i, (_w, before, after) in enumerate(ctx):
            by_n.setdefault(before + after, []).append(i)
        for n, idx in by_n.items():
            found = cp.candidates([ctx[i][0] for i in idx], n, song_ok, k=k)
            for i, windows in zip(idx, found):
                q, history = cuts[i]
                _w, before, after = ctx[i]
                c = windows + before
                ok = (c < cp.end[windows]) & (c != q + 1)
                c = c[ok]
                c = c[cp.audible[c] & ~played[c]]
                if not len(c):
                    out[i] = (c, np.zeros(0))
                    continue
                total = np.zeros(len(c))
                weight = 0.0
                if after:
                    wa = _weights(after)
                    nxt = X[q + 1:q + 1 + after]
                    d = np.linalg.norm(X[c[:, None] + np.arange(after)] - nxt[None], axis=2)
                    total += d @ wa
                    weight += wa.sum()
                back = options.look_back if after else max(1, options.look_back)
                if back:
                    wb = _weights(min(back, len(history))).sum()
                    total += cp.junction(history, c, back) * wb
                    weight += wb
                out[i] = (c, total / max(weight, 1e-12))
        return out


class Walk:
    """A walk in progress: its plan so far and what it needs to go on (`more`)."""

    def __init__(self, walker: Walker, row: int, options: WalkOptions):
        self.walker, self.options = walker, options
        cp, emb = walker.corpus, walker.emb
        self.rng = np.random.default_rng(options.seed)
        self.played = np.zeros(len(cp.X), bool)
        self.history: list[int] = []
        self.recent: list[int] = []          # song indexes jumped to, latest last
        row = int(row)
        while row < cp.end[row] - 1 and not cp.audible[row]:
            row += 1
        self.next_row = row if cp.audible[row] else -1     # first beat of the next piece (-1: the end)
        self.next_score = 0.0
        tid = int(cp.owner[row])
        song = emb.rows(tid)
        audible = [r for r in range(row, song.stop) if cp.audible[r]][:REF_BEATS]
        self.ref_loudness = float(walker.loud[audible].mean()) if audible else 0.0
        start_beat = float(np.median(emb.durations[song]))
        self.beat = options.beat if options.beat > 0 else start_beat     # stretch: every beat this long
        crossfade = options.crossfade
        if options.crossfade_beats > 0:
            crossfade = options.crossfade_beats * (self.beat if options.tempo == "stretch" else start_beat)
        self.plan = ShadowPlan(tid, options, crossfade=crossfade)
        self.recent.append(int(cp.song[row]))   # the song playing counts as recent: no jump within it
        self.time = 0.0
        self.window_bests: list[float] = []   # the best jump of every window seen (for the threshold)

    @property
    def ended(self) -> bool:
        return self.next_row < 0

    def _song_ok(self, current: int) -> np.ndarray:
        """Songs a jump may go to: in the pool, not jumped to lately, and (other songs only) not the
        one playing nor another version of it."""
        w = self.walker
        ok = np.ones(w.corpus.n_songs, bool)
        if self.options.no_repeat > 0:
            ok[self.recent[-self.options.no_repeat:]] = False
        if self.options.other_songs:
            title = w.meta[current][1]
            ok &= np.array([t != title for _, t in w.meta], bool)
            ok[current] = False
        return ok

    def _threshold(self) -> float:
        """The best jump a window needs for the walk to jump there: within the best `threshold`
        share of the windows this walk has seen (none needed before it has seen a few)."""
        share = self.options.threshold
        if self.options.pieces != "adaptive" or share <= 0 or len(self.window_bests) < THRESHOLD_WARMUP:
            return np.inf
        return float(np.quantile(self.window_bests, share))

    def _run_end(self, s: int) -> int:
        """The last beat a piece starting at s may reach: before its song's end, silence, or a beat
        already played."""
        cp = self.walker.corpus
        r = s
        while r + 1 < cp.end[s] and cp.audible[r + 1] and not self.played[r + 1]:
            r += 1
        return r

    def more(self, seconds: float, cancelled: Callable[[], bool] | None = None,
             extend: bool = True) -> list[WalkPiece]:
        """Plan at least `seconds` more (fewer if the walk ends) and add them to `plan` (unless not
        `extend`: a live walk is planned in a worker thread and its plan extended in the GUI thread,
        which plays it); returns the new pieces."""
        new: list[WalkPiece] = []
        goal = self.time + seconds
        while self.time < goal and not self.ended:
            if cancelled is not None and cancelled():
                break
            piece = self._step()
            if piece is None:
                break
            new.append(piece)
        if extend:
            self.plan.extend(new)
        return new

    def _step(self) -> WalkPiece | None:
        """One piece from `next_row`, and where the walk jumps after it."""
        w, cp, emb, o = self.walker, self.walker.corpus, self.walker.emb, self.options
        s = self.next_row
        last = self._run_end(s)
        song = int(cp.song[s])
        song_ok = self._song_ok(song)
        if o.pieces == "fixed":
            windows = [[min(s + max(1, o.every) - 1, last)]]
        else:
            lo, hi = max(1, o.min_piece), max(1, o.max_piece, o.min_piece)
            if s + lo - 1 >= last:
                windows = [[last]]
            else:
                windows, a = [], s + lo - 1
                for _ in range(CARRY_LIMIT + 1):
                    b = min(s + hi - 1 + len(windows) * (hi - lo + 1), last)
                    windows.append(list(range(a, b + 1)))
                    if b >= last:
                        break
                    a = b + 1
        best = None                                   # (score, q, candidates, scores)
        for window in windows:
            base = self.history[-HISTORY:]
            cuts = [(q, base + list(range(s, q + 1))) for q in window]
            for q, (c, sc) in zip(window, w.jumps(cuts, o, song_ok, self.played)):
                if len(sc) and (best is None or sc.min() < best[0]):
                    best = (float(sc.min()), q, c, sc)
            if best is None:
                continue
            passes = best[0] <= self._threshold()
            self.window_bests.append(best[0])
            if passes:
                break
        if best is None:                              # nowhere new to go: allow recent songs again
            q = windows[0][-1] if o.pieces == "fixed" else windows[0][0]
            cut = [(q, self.history[-HISTORY:] + list(range(s, q + 1)))]
            relaxed = np.ones(cp.n_songs, bool)
            if o.other_songs:
                relaxed[song] = False
            c, sc = w.jumps(cut, o, relaxed, self.played)[0]
            best = (float(sc.min()), q, c, sc) if len(sc) else (0.0, last, np.zeros(0, int), np.zeros(0))
        _, q, cands, scores = best
        # The piece s..q.
        rows = np.arange(s, q + 1)
        self.played[rows] = True
        self.history += rows.tolist()
        self.history = self.history[-HISTORY:]
        at, start = self.time, float(emb.times[s])
        length = float(emb.times[q] + emb.durations[q]) - start
        audible = rows[cp.audible[rows]]
        gain = float(np.clip(self.ref_loudness - w.loud[audible].mean(), *GAIN_LIMITS)) if len(audible) else 0.0
        source = 0.0
        if o.tempo == "stretch":                      # to the common beat, the ratio folded
            r = fold(self.beat * len(rows) / length)
            if abs(r - 1) > 1e-3:
                source, length = length, length * r
        piece = WalkPiece(at, length, int(cp.owner[s]), start, gain, self.next_score, self.next_score,
                          source_length=source, row=int(s), beats=len(rows))
        self.time += length
        # Where to next.
        if len(cands):
            i = pick(scores, o.variety, self.rng)
            self.next_row, self.next_score = int(cands[i]), float(scores[i])
            self.recent.append(int(cp.song[self.next_row]))
        else:
            self.next_row = -1
        return piece


def remove(pieces: list[WalkPiece], i: int) -> list[WalkPiece]:
    """The pieces without the i-th (for `Walker.resume`); the one that followed it joins another
    piece now, its junction unknown (NaN), and the first piece has none."""
    out = list(pieces[:i]) + list(pieces[i + 1:])
    if i < len(out):
        out[i] = dataclasses.replace(out[i], distance=0.0 if i == 0 else float("nan"),
                                     join=0.0 if i == 0 else float("nan"))
    return out


# --- recipes --------------------------------------------------------------------------------

def to_recipe(plan: ShadowPlan, options: WalkOptions, tracks: Mapping[int, object], space: str = "",
              pool: str = "") -> dict:
    """A walk as JSON-ready data: its options, its space and pool, and its pieces (each with its
    song's id and path, so it is found again after the library changes)."""
    def song(tid):
        t = tracks.get(tid)
        return {"track_id": tid, "path": getattr(t, "path", ""), "label": getattr(t, "label", f"#{tid}")}
    return {
        "pitchexplorer": "walk", "version": RECIPE_VERSION, "space": space, "pool": pool,
        "options": dataclasses.asdict(options),
        "pieces": [{**song(p.track_id), "start": p.start, "length": p.length,
                    "source_length": p.source_length, "gain_db": p.gain_db, "junction": p.distance,
                    "beats": getattr(p, "beats", 0)}
                   for p in plan.pieces],
    }


def recipe_options(data: dict) -> WalkOptions:
    """A recipe's options (unknown ones ignored, missing ones the defaults)."""
    if data.get("pitchexplorer") != "walk":
        raise ValueError("not a walk recipe")
    names = {f.name for f in dataclasses.fields(WalkOptions)}
    return WalkOptions(**{k: v for k, v in (data.get("options") or {}).items() if k in names})


def from_recipe(data: dict, emb, tracks: Mapping[int, object]) -> tuple[list[WalkPiece], list[str]]:
    """A recipe's pieces in a space: songs found by id (if the path agrees) or by path, rows
    found again in the space; and the labels of the pieces' songs that are missing (not in the
    library or not in the space: those pieces are left out)."""
    recipe_options(data)
    by_path = {str(Path(getattr(t, "path", ""))): tid for tid, t in tracks.items()}
    pieces: list[WalkPiece] = []
    missing: list[str] = []
    at = 0.0
    for d in data.get("pieces", []):
        tid = int(d.get("track_id", -1))
        path = str(Path(d.get("path", "")))
        t = tracks.get(tid)
        if t is None or (path and str(Path(getattr(t, "path", ""))) != path):
            tid = by_path.get(path, -1)
        if tid < 0 or tid not in emb:
            label = d.get("label", path)
            if label not in missing:
                missing.append(label)
            continue
        start, length = float(d["start"]), float(d["length"])
        junction = float(d.get("junction", 0.0))
        pieces.append(WalkPiece(at, length, tid, start, float(d.get("gain_db", 0.0)), junction, junction,
                                source_length=float(d.get("source_length", 0.0)),
                                row=emb.segment_at(tid, start + 1e-6), beats=int(d.get("beats", 1)) or 1))
        at += length
    return pieces, missing


def describe(plan: ShadowPlan, emb, label: Callable[[int], str]) -> str:
    """A walk as text: one line per piece (song @ time, beats, junction)."""
    def clock(t):
        return f"{int(t // 60)}:{int(t % 60):02d}"
    songs = plan.songs()
    lines = [f"{len(plan.pieces)} pieces from {len(songs)} songs, "
             f"{sum(p.length for p in plan.pieces):.0f} s"]
    for i, p in enumerate(plan.pieces):
        beats = getattr(p, "beats", 0)
        lines.append(f"{clock(p.at)}  {label(p.track_id)} @ {clock(p.start)}, {beats} beat{'s' * (beats != 1)}"
                     + ("   (start)" if i == 0 else f"   (junction {p.distance:.2f})"))
    return "\n".join(lines)
