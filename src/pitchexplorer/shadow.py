"""The shadow voice: stretches of other songs, close to the playing one in a space, under it.

The playing song is cut into **blocks** (a fixed number of beats, or runs of one sound state), and
each block is matched to an **aligned passage** of another song: a block of n beats against n
consecutive beats of the candidate, scored by their mean distance in the space's full
coordinates. Candidates come from the nearest neighbours of a few beats of the block, shifted back
to the block's start, and must stay inside one song.

Choices on the way:

- **pool**: the songs a shadow may come from; never the playing song, nor another version of it
  (same title once "(Live)", "- Remastered" and the like are cut off), optionally not its artist;
- **stickiness**: if simply continuing the previous shadow passage is nearly as close as the best
  match (within `1 + stickiness` of its distance), continue it: fewer cuts where the music allows;
- **no repeats**: a song is not picked again within the last N blocks (continuations excepted);
- **blocks**: every N beats, or at changes of sound state (a change starts a block once the current
  one has lasted `min_block` beats: states often change from beat to beat);
- **fit**: *cut and fill* plays only a passage's matched beats, cut at the block's end if they are
  longer; if they are shorter, the gap is filled by the best match for the main beats it covers
  (gaps under `MIN_FILL` let the passage run on instead); *free* plays the block's length from the
  matched moment.

Each piece's gain brings its stored loudness to the main block's (`gain_db`); playback then puts it a
set number of dB under the main song. The whole song is planned at once (`ShadowMatcher.plan`); the
plan is rendered offline here (`render`) and played live by the GUI.

No Qt here.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .audition import SR, apply_pan, decode_excerpt, soft_clip

MIN_FILL = 0.06        # s: shorter gaps are not filled (the passage runs on)
NEIGHBOURS = 80        # neighbours asked for per probe beat (more if too few are usable)
MAX_NEIGHBOURS = 1280
GAIN_LIMITS = (-24.0, 12.0)   # dB, a piece's loudness correction
FITS = ("cut_fill", "free")


@dataclass(frozen=True)
class ShadowOptions:
    every: int = 4               # beats per block; 0 = at changes of sound state
    stickiness: float = 0.2      # continue the previous passage while within (1 + this) × the best distance
    no_repeat: int = 4           # a song is not picked again within this many blocks
    fit: str = "cut_fill"        # "cut_fill" or "free"
    exclude_artist: bool = False  # leave out the playing song's artist
    min_block: int = 4           # with every = 0: a state change starts a block only after this many beats
    max_block: int = 32          # with every = 0: blocks longer than this are split


@dataclass
class Piece:
    at: float            # where it starts, in the playing song (s)
    length: float        # how long it plays (s)
    track_id: int        # the song it comes from
    start: float         # where it starts in that song (s)
    gain_db: float       # brings its loudness to the main block's
    distance: float      # of its match (mean over the aligned beats)
    fill: bool = False   # fills the gap left by a shorter passage
    continued: bool = False   # continues the previous passage (stickiness)


@dataclass
class ShadowPlan:
    track_id: int
    options: ShadowOptions
    pieces: list[Piece] = field(default_factory=list)

    def __post_init__(self):
        self._starts = [p.at for p in self.pieces]

    def piece_at(self, t: float) -> Piece | None:
        """The piece sounding at song time `t`, if any."""
        i = bisect.bisect_right(self._starts, t) - 1
        if i >= 0 and t < self.pieces[i].at + self.pieces[i].length:
            return self.pieces[i]
        return None

    def songs(self) -> set[int]:
        return {p.track_id for p in self.pieces}


def base_title(title: str) -> str:
    """A title without what tells versions apart: '(Live)', ' - 2011 Remaster', '[Demo]'."""
    return re.split(r" \(| - | \[", title.lower())[0].strip()


def _meta(track) -> tuple[str, str]:
    """(artist, base title) of a track-like object (artist, title, path attributes)."""
    title = getattr(track, "title", None) or Path(getattr(track, "path", "") or "").stem
    return (getattr(track, "artist", None) or "").strip().lower(), base_title(title)


class ShadowMatcher:
    """Plans shadows of songs within one space (an `Embedding`) and a pool of songs.

    `tracks` maps track ids to objects with `artist`, `title` and `path` (as `Project.tracks()`).
    The neighbour index is built once and reused for every song planned.
    """

    def __init__(self, emb, tracks: Mapping[int, object], pool: Iterable[int] | None = None):
        self.emb = emb
        self.owner = np.repeat(emb.track_ids, np.diff(emb.offsets))
        self.meta = {int(t): _meta(tracks[int(t)]) if int(t) in tracks else ("", f"#{t}") for t in emb.track_ids}
        allowed = np.ones(len(self.owner), bool) if pool is None else np.isin(self.owner, list(pool))
        self.rows = np.flatnonzero(allowed & ~emb.silent)
        self.nn = NearestNeighbors().fit(emb.coords[self.rows]) if len(self.rows) else None
        self.loud = emb.scalar("loudness")

    # --- blocks ---------------------------------------------------------------------------

    def blocks(self, track_id: int, options: ShadowOptions) -> list[tuple[int, int]]:
        """(first row, number of beats) of each block of a song; silent beats are left out (they cut blocks)."""
        emb = self.emb
        rows = emb.rows(track_id)
        n = rows.stop - rows.start
        if options.every <= 0 and emb.states is not None:
            # A block starts where the state changes, once the current block is min_block beats long;
            # shorter runs of other states join the current block. Long blocks are split.
            states = emb.states[rows]
            changes = [i for i in range(1, n) if states[i] != states[i - 1]]
            cuts = [0]
            for i in changes:
                if i - cuts[-1] >= max(1, options.min_block):
                    cuts.append(i)
            cuts.append(n)
            spans = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                spans += [(s, min(options.max_block, b - s)) for s in range(a, b, options.max_block)]
        else:
            every = max(1, options.every if options.every > 0 else 4)
            spans = [(s, min(every, n - s)) for s in range(0, n, every)]
        # Silence always cuts: each block keeps only its runs of audible beats.
        silent = emb.silent[rows]
        out = []
        for s, k in spans:
            i = s
            while i < s + k:
                if silent[i]:
                    i += 1
                    continue
                j = i
                while j < s + k and not silent[j]:
                    j += 1
                out.append((rows.start + i, j - i))
                i = j
        return out

    # --- matching -------------------------------------------------------------------------

    def _usable(self, track_id: int, options: ShadowOptions) -> np.ndarray:
        """Per track id of the space: may it shadow `track_id`?"""
        artist, title = self.meta[int(track_id)]
        ok = []
        for t in self.emb.track_ids:
            a, ti = self.meta[int(t)]
            ok.append(int(t) != int(track_id) and ti != title and not (options.exclude_artist and artist and a == artist))
        return np.array(ok, bool)

    def _score(self, row: int, n: int, j: int) -> float | None:
        """Mean distance between n beats from `row` and n beats from `j`; None if j's span leaves its song."""
        last = j + n - 1
        if j < 0 or last >= len(self.owner) or self.owner[j] != self.owner[last]:
            return None
        c = self.emb.coords
        return float(np.linalg.norm(c[j:j + n] - c[row:row + n], axis=1).mean())

    def matches(self, row: int, n: int, usable: np.ndarray) -> list[tuple[float, int]]:
        """Aligned passages for n beats from `row`: (distance, first row), best first."""
        if self.nn is None:
            return []
        index = {int(t): i for i, t in enumerate(self.emb.track_ids)}
        c = self.emb.coords
        probes = sorted({0, n // 4, n // 2, (3 * n) // 4})
        k = NEIGHBOURS
        while True:
            seen, out = set(), []
            for m in probes:
                _, idx = self.nn.kneighbors(c[row + m:row + m + 1], n_neighbors=min(k, len(self.rows)))
                for j in self.rows[idx[0]] - m:
                    j = int(j)
                    if j in seen or j < 0 or not usable[index[int(self.owner[j])]]:
                        continue
                    seen.add(j)
                    d = self._score(row, n, j)
                    if d is not None:
                        out.append((d, j))
            if out or k >= MAX_NEIGHBOURS or k >= len(self.rows):
                return sorted(out)
            k *= 4

    def plan(self, track_id: int, options: ShadowOptions = ShadowOptions(),
             cancelled: Callable[[], bool] | None = None) -> ShadowPlan:
        """The whole song's shadow."""
        if options.fit not in FITS:
            raise ValueError(f"unknown fit '{options.fit}'")
        emb, owner = self.emb, self.owner
        usable = self._usable(track_id, options)
        song_end = emb.rows(track_id).stop
        pieces: list[Piece] = []
        recent: list[int] = []
        follow: int | None = None     # row after the previous passage's matched beats
        for b, n in self.blocks(track_id, options):
            if cancelled is not None and cancelled():
                break
            found = []
            if options.no_repeat > 0 and recent:     # other songs first, searching wider if needed
                fresh = usable & ~np.isin(emb.track_ids, recent[-options.no_repeat:])
                found = self.matches(b, n, fresh)
            found = found or self.matches(b, n, usable)
            if not found:
                follow = None
                continue
            best = found[0]
            continued = False
            if follow is not None and options.stickiness > 0:
                d = self._score(b, n, follow)
                if d is not None and not emb.silent[follow:follow + n].all() and d <= best[0] * (1 + options.stickiness):
                    best, continued = (d, follow), True
            d, j = best
            if not continued:
                recent.append(int(owner[j]))
            follow = j + n
            at = float(emb.times[b])
            length = float(emb.times[b + n - 1] + emb.durations[b + n - 1]) - at
            matched = float(emb.times[j + n - 1] + emb.durations[j + n - 1] - emb.times[j])
            gain = self._gain(b, n, j)
            if options.fit == "free" or matched >= length - MIN_FILL:
                pieces.append(Piece(at, length, int(owner[j]), float(emb.times[j]), gain, d, continued=continued))
                continue
            pieces.append(Piece(at, matched, int(owner[j]), float(emb.times[j]), gain, d, continued=continued))
            # Fill the gap with the best match for the main beats it covers.
            gap_at = at + matched
            k = b + int(np.searchsorted(emb.times[b:b + n], gap_at, side="right")) - 1
            k = min(max(k, b), min(b + n - 1, song_end - 1))
            fills = self.matches(k, b + n - k, usable)
            fills = [f for f in fills if int(owner[f[1]]) != int(owner[j])] or fills
            if not fills:
                pieces[-1].length = length       # nothing to fill with: let the passage run on
                continue
            d2, j2 = fills[0]
            offset = max(0.0, gap_at - float(emb.times[k]))
            pieces.append(Piece(gap_at, at + length - gap_at, int(owner[j2]), float(emb.times[j2]) + offset,
                                self._gain(k, b + n - k, j2), d2, fill=True))
        return ShadowPlan(int(track_id), options, pieces)

    def _gain(self, row: int, n: int, j: int) -> float:
        main = self.loud[row:row + n][~self.emb.silent[row:row + n]]
        if not len(main):
            main = self.loud[row:row + n]
        return float(np.clip(main.mean() - self.loud[j:j + n].mean(), *GAIN_LIMITS))


# --- rendering ------------------------------------------------------------------------------

def _ramp(n: int) -> np.ndarray:
    return np.sqrt(np.linspace(0.0, 1.0, n, dtype=np.float32))[:, None]   # equal-power


def render_shadow(plan: ShadowPlan, paths: Mapping[int, str], span: tuple[float, float],
                  crossfade: float = 0.01, workers: int = 4) -> np.ndarray:
    """The shadow alone, stereo (n, 2) at SR, for song times span = (t0, t1); gains applied, not
    lowered under the main song. Each piece is decoded with half a crossfade on each side and
    faded in and out over it (equal power), so consecutive pieces cross-fade around their cut."""
    t0, t1 = span
    xf = max(1, int(crossfade * SR))
    out = np.zeros((int((t1 - t0) * SR) + xf, 2), np.float32)
    pieces = [p for p in plan.pieces if p.at < t1 and p.at + p.length > t0]

    def decode(p: Piece) -> tuple[int, np.ndarray]:
        lead = min(crossfade / 2, p.start)
        x = decode_excerpt(paths[p.track_id], p.start - lead, p.length + lead + crossfade / 2)
        x = x.astype(np.float32) / 32768 * 10 ** (p.gain_db / 20)
        m = min(xf, len(x) // 2)
        if m:
            x[:m] *= _ramp(m)
            x[-m:] *= _ramp(m)[::-1]
        return int(round((p.at - lead - t0) * SR)), x

    with ThreadPoolExecutor(workers) as ex:
        for i, x in ex.map(decode, pieces):
            if i < 0:
                x, i = x[-i:], 0
            x = x[:max(0, len(out) - i)]
            out[i:i + len(x)] += x
    return out[:int((t1 - t0) * SR)]


def render(plan: ShadowPlan, paths: Mapping[int, str], span: tuple[float, float] | None = None,
           level_db: float = 8.0, pan: float = 0.7, crossfade: float = 0.01) -> np.ndarray:
    """The playing song with its shadow, stereo (n, 2) at SR: the song as it is, centred; the shadow
    `level_db` under it (each piece already matched to the song's loudness), panned by `pan`
    (−1 left … 1 right). `span` = (t0, t1) in song seconds; the whole plan's reach if None."""
    if span is None:
        end = max((p.at + p.length for p in plan.pieces), default=0.0)
        span = (0.0, end)
    t0, t1 = span
    main = decode_excerpt(paths[plan.track_id], t0, t1 - t0).astype(np.float32) / 32768
    shadow = render_shadow(plan, paths, (t0, t0 + len(main) / SR), crossfade)
    n = min(len(main), len(shadow))
    mix = main[:n] + apply_pan(shadow[:n], pan) * 10 ** (-level_db / 20)
    return soft_clip(mix)


def write_wav(path: str | Path, audio: np.ndarray) -> None:
    import soundfile as sf

    sf.write(str(path), audio, SR, subtype="PCM_16")
