"""The shadow voice: stretches of other songs, close to the playing one in a space, under it.

The playing song is cut into **blocks**, and each block is matched to an **aligned passage** of
another song (a block of n beats against n consecutive beats; see `matching.py`, which also finds
the candidates by a search on whole windows of beats).

Blocks:

- *every* N beats;
- at changes of sound *state* (a change starts a block once the current one has lasted `min_block`
  beats: states often change from beat to beat; blocks longer than `max_block` are split);
- *adaptive*: between `min_block` and `max_block` beats, cut where the next block's best match is
  closest (looked over in advance for the whole window).

Silence always cuts a block and is never shadowed.

Each block's candidates are scored on two things: how close they are to the block, and how well they
**join** what the shadow has just played (their preceding beats against the last `look_back` beats
played; see `Corpus.junction`), mixed by `join` (0 = closeness only, 1 = joins only). Continuing
the previous passage joins perfectly, so it wins whenever it is also close: the smoothness knob.
Then:

- **pool**: the songs a shadow may come from; never the playing song, nor another version of it
  (same title once "(Live)", "- Remastered" and the like are cut off), optionally not its artist;
- **no repeats**: a song is not picked again within the last N blocks (continuations excepted);
- **longest run**: a passage is continued for at most `max_run` beats, then the shadow moves on
  (otherwise a strong join weight keeps it on one song for good);
- **variety**: among the best k scores, with a seed (`matching.pick`);
- **fit**: *cut and fill* plays only a passage's matched beats, cut at the block's end if they are
  longer; if they are shorter, the gap is filled by the best match for the main beats it covers
  (gaps under `MIN_FILL` let the passage run on instead); *free* plays the block's length from the
  matched moment; *stretch* time-stretches the matched beats to the block's length, pitch kept, so
  the shadow keeps the song's beat (beyond `MAX_STRETCH` either way, the passage plays free).

Each piece's gain brings its stored loudness to the main block's (`gain_db`); playback then puts it a
set number of dB under the main song, crossfading pieces over `crossfade` seconds (or beats of the
playing song). The whole song is planned at once (`ShadowMatcher.plan`); the plan is rendered
offline here (`render`), or live by a `ShadowStream` (pieces decoded a few seconds ahead,
mixed at a clock the GUI keeps with the main player). `PRESETS` name useful combinations.

No Qt here.
"""

from __future__ import annotations

import bisect
import re
import threading
import warnings
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audition import SR, apply_pan, decode_excerpt, soft_clip
from .matching import GROOVE_SHARE, Corpus, pick

MIN_FILL = 0.06        # s: shorter gaps are not filled (the passage runs on)
AHEAD = 6.0            # s of pieces decoded ahead of the live voice
KEEP_BEHIND = 1.0      # s of decoded pieces kept behind it (a short seek back finds them)
ENTER_FADE = int(0.005 * SR)   # fade-in of a piece first heard part-way (after a seek or a late decode)
EARLY = 0.02           # s: a crossfade's middle comes before the cut by half of it, at most this
BALANCE_DB = 30.0      # dB the balance control turns the quieter voice down at its ends (then off)
CANDIDATES = 100       # passages scored per block
GAIN_LIMITS = (-24.0, 12.0)   # dB, a piece's loudness correction
BLOCKS = ("every", "states", "adaptive")
FITS = ("cut_fill", "free", "stretch")
MAX_STRETCH = 2.0      # a piece is never sped up or slowed down by more than this (it plays free)


@dataclass(frozen=True)
class ShadowOptions:
    blocks: str = "every"        # "every", "states" or "adaptive"
    every: int = 4               # beats per block ("every")
    min_block: int = 4           # "states", "adaptive": shortest block (beats)
    max_block: int = 16          # "states", "adaptive": longest block (beats)
    look_back: int = 2           # beats played that a candidate's preceding beats are compared with
    join: float = 0.3            # weight of the join against closeness to the block (0–1)
    variety: int = 1             # pick among the best this many (1 = always the best)
    seed: int = 0
    no_repeat: int = 4           # a song is not picked again within this many blocks
    max_run: int = 32            # beats one passage may be continued before the shadow must move on
    fit: str = "cut_fill"        # "cut_fill", "free" or "stretch"
    exclude_artist: bool = False  # leave out the playing song's artist
    crossfade: float = 0.02      # s between pieces
    crossfade_beats: float = 0.0  # if > 0: that many of the playing song's beats instead
    groove: float = GROOVE_SHARE  # the percussive block's share in matching (the ShadowMatcher is made with it)


PRESETS: dict[str, ShadowOptions] = {
    "Collage": ShadowOptions(blocks="every", every=1, look_back=0, join=0.0, variety=3, crossfade=0.008),
    "Patchwork": ShadowOptions(blocks="every", every=4, look_back=1, join=0.3, crossfade=0.02),
    "Drift": ShadowOptions(blocks="adaptive", min_block=4, max_block=16, look_back=4, join=0.4, crossfade=0.04),
    "Sections": ShadowOptions(blocks="states", min_block=4, max_block=32, look_back=2, join=0.3, crossfade=0.06),
    "DJ": ShadowOptions(blocks="adaptive", min_block=16, max_block=64, look_back=8, join=0.5, fit="free",
                        max_run=64, crossfade_beats=1.0),
}


@dataclass
class Piece:
    at: float            # where it starts, in the playing song (s)
    length: float        # how long it plays (s)
    track_id: int        # the song it comes from
    start: float         # where it starts in that song (s)
    gain_db: float       # brings its loudness to the main block's
    distance: float      # aligned distance of its match to the block
    join: float = 0.0    # junction distance to what was played before it
    fill: bool = False   # fills the gap left by a shorter passage
    continued: bool = False   # continues the previous passage
    source_length: float = 0.0   # s it lasts in its own song, if stretched to `length` (0: not stretched)
    fade: tuple[float, float] = (0.0, 0.0)   # a fade-out's progress at its start and end (1: silent)


@dataclass
class ShadowPlan:
    track_id: int
    options: ShadowOptions
    pieces: list[Piece] = field(default_factory=list)
    crossfade: float = 0.02      # s, from the options (beats converted with the playing song's beat)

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

    def extend(self, pieces: Iterable[Piece]) -> None:
        """Append pieces (later in time): an endless walk grows while it plays. Indexes of the
        pieces already there do not change."""
        for p in pieces:
            self.pieces.append(p)
            self._starts.append(p.at)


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
    `groove`: the percussive block's share in matching (`matching.groove_coords`).
    The search indexes are built on first use and kept for the next songs.
    """

    def __init__(self, emb, tracks: Mapping[int, object], pool: Iterable[int] | None = None, groove: float = 0.0):
        self.emb = emb
        self.corpus = Corpus(emb, pool, groove)          # with `groove`: passages also match the groove
        self.meta = [_meta(tracks[int(t)]) if int(t) in tracks else ("", f"#{t}") for t in emb.track_ids]
        self.loud = emb.scalar("loudness")

    # --- blocks ---------------------------------------------------------------------------

    def _runs(self, track_id: int) -> list[tuple[int, int]]:
        """(first row, row after) of each run of audible beats of a song."""
        rows = self.emb.rows(track_id)
        audible = self.corpus.audible[rows]
        runs, i = [], 0
        while i < len(audible):
            if not audible[i]:
                i += 1
                continue
            j = i
            while j < len(audible) and audible[j]:
                j += 1
            runs.append((rows.start + i, rows.start + j))
            i = j
        return runs

    def blocks(self, track_id: int, options: ShadowOptions, song_ok: np.ndarray | None = None
               ) -> list[tuple[int, int]]:
        """(first row, number of beats) of each block of a song. Silence cuts blocks and is left out."""
        emb = self.emb
        lo, hi = max(1, options.min_block), max(1, options.max_block, options.min_block)
        out = []
        if options.blocks == "every" or (options.blocks == "states" and emb.states is None):
            rows = emb.rows(track_id)
            every = max(1, options.every)
            grid = [(rows.start + s, rows.start + min(s + every, rows.stop - rows.start))
                    for s in range(0, rows.stop - rows.start, every)]
            for a, b in self._runs(track_id):          # the grid, cut by silence
                out += [(max(a, g0), min(b, g1) - max(a, g0)) for g0, g1 in grid if g0 < b and g1 > a]
            return out
        if options.blocks == "states":
            for a, b in self._runs(track_id):
                states = emb.states[a:b]
                cuts = [0]
                for i in range(1, b - a):
                    if states[i] != states[i - 1] and i - cuts[-1] >= lo:
                        cuts.append(i)
                cuts.append(b - a)
                for c0, c1 in zip(cuts[:-1], cuts[1:]):
                    out += [(a + s, min(hi, c1 - s)) for s in range(c0, c1, hi)]
            return out
        if options.blocks != "adaptive":
            raise ValueError(f"unknown blocks '{options.blocks}'")
        # Adaptive: from each block's start, cut where the next block's best match is closest.
        if song_ok is None:
            song_ok = self._song_ok(track_id, options)
        for a, b in self._runs(track_id):
            starts = np.arange(a, max(a, b - lo + 1))
            quality = np.full(b - a + 1, np.inf)
            for s, cands in zip(starts, self.corpus.candidates(starts, lo, song_ok, k=20)):
                if len(cands):
                    quality[s - a] = float(self.corpus.aligned(int(s), lo, cands).min())
            s = a
            while s < b:
                if b - s <= hi:
                    out.append((s, b - s))
                    break
                window = np.arange(s + lo, min(s + hi, b - lo) + 1)
                if not len(window):
                    out.append((s, b - s))
                    break
                c = int(window[np.argmin(quality[window - a])])
                out.append((s, c - s))
                s = c
        return out

    # --- matching -------------------------------------------------------------------------

    def _song_ok(self, track_id: int, options: ShadowOptions) -> np.ndarray:
        """Per song of the space: may it shadow `track_id`?"""
        me = self.corpus.song_index(track_id)
        artist, title = self.meta[me]
        ok = np.array([ti != title and not (options.exclude_artist and artist and a == artist)
                       for a, ti in self.meta], bool)
        ok[me] = False
        return ok

    def plan(self, track_id: int, options: ShadowOptions = ShadowOptions(),
             cancelled: Callable[[], bool] | None = None) -> ShadowPlan:
        """The whole song's shadow."""
        if options.fit not in FITS:
            raise ValueError(f"unknown fit '{options.fit}'")
        if options.blocks not in BLOCKS:
            raise ValueError(f"unknown blocks '{options.blocks}'")
        emb, cp = self.emb, self.corpus
        song_ok = self._song_ok(track_id, options)
        blocks = self.blocks(track_id, options, song_ok)
        rng = np.random.default_rng(options.seed)
        crossfade = options.crossfade
        if options.crossfade_beats > 0:
            crossfade = options.crossfade_beats * float(np.median(emb.durations[emb.rows(track_id)]))
        plan = ShadowPlan(int(track_id), options, crossfade=crossfade)

        # Candidates of every block at once, grouped by block length (one search per length).
        found: dict[int, np.ndarray] = {}
        for n in sorted({n for _, n in blocks}):
            group = [b for b, k in blocks if k == n]
            for b, cands in zip(group, cp.candidates(group, n, song_ok, k=CANDIDATES)):
                found[b] = cands

        pieces: list[Piece] = []
        history: list[int] = []       # rows the shadow has played, in order
        recent: list[int] = []        # songs picked (not continued), for no repeats
        run = 0                       # beats the current passage has been continued
        for b, n in blocks:
            if cancelled is not None and cancelled():
                break
            cands = found[b]
            follow = history[-1] + 1 if history else -1
            if options.max_run > 0 and run + n > options.max_run:
                cands = cands[cands != follow]        # run used up: the continuation is not an option
                follow = -1
            elif (0 <= follow < len(cp.end) and follow + n <= cp.end[follow] and cp.audible[follow]
                    and song_ok[cp.song[follow]] and cp.in_pool[follow]):
                cands = np.unique(np.append(cands, follow))
            if options.no_repeat > 0 and recent:
                blocked = np.isin(cp.owner[cands], recent[-options.no_repeat:]) & (cands != follow)
                if blocked.all():         # all candidates recent: search wider among the others
                    fresh = song_ok & ~np.isin(emb.track_ids, recent[-options.no_repeat:])
                    more = cp.candidates([b], n, fresh, k=CANDIDATES)[0]
                    cands = np.unique(np.concatenate([cands, more]))
                    blocked = np.isin(cp.owner[cands], recent[-options.no_repeat:]) & (cands != follow)
                if not blocked.all():
                    cands = cands[~blocked]
            if not len(cands):
                continue
            close = cp.aligned(b, n, cands)
            joins = cp.junction(history, cands, options.look_back)
            w = options.join if options.look_back > 0 and history else 0.0
            scores = (1 - w) * close + w * joins
            i = pick(scores, options.variety, rng)
            j, continued = int(cands[i]), int(cands[i]) == follow
            run = run + n if continued else n
            if not continued:
                recent.append(int(cp.owner[j]))
            history += list(range(j, j + n))
            at = float(emb.times[b])
            length = float(emb.times[b + n - 1] + emb.durations[b + n - 1]) - at
            matched = float(emb.times[j + n - 1] + emb.durations[j + n - 1] - emb.times[j])
            piece = Piece(at, length, int(cp.owner[j]), float(emb.times[j]), self._gain(b, n, j),
                          float(close[i]), float(joins[i]), continued=continued)
            pieces.append(piece)
            if options.fit == "stretch":
                if 1 / MAX_STRETCH <= matched / length <= MAX_STRETCH and abs(matched - length) > 1e-3:
                    piece.source_length = matched
                continue
            if options.fit == "free" or matched >= length - MIN_FILL:
                continue
            piece.length = matched
            # Fill the gap with the best match for the main beats it covers.
            gap_at = at + matched
            k = b + int(np.searchsorted(emb.times[b:b + n], gap_at, side="right")) - 1
            k = min(max(k, b), b + n - 1)
            others = song_ok.copy()
            others[cp.song[j]] = False
            fills = cp.candidates([k], b + n - k, others if others.any() else song_ok, k=20)[0]
            if not len(fills):
                piece.length = length            # nothing to fill with: let the passage run on
                continue
            close2 = cp.aligned(k, b + n - k, fills)
            j2 = int(fills[int(np.argmin(close2))])
            offset = max(0.0, gap_at - float(emb.times[k]))
            pieces.append(Piece(gap_at, at + length - gap_at, int(cp.owner[j2]), float(emb.times[j2]) + offset,
                                self._gain(k, b + n - k, j2), float(close2.min()), fill=True))
            history += list(range(j2, j2 + b + n - k))
        plan.pieces = pieces
        plan.__post_init__()
        return plan

    def _gain(self, row: int, n: int, j: int) -> float:
        audible = self.corpus.audible[row:row + n]
        main = self.loud[row:row + n][audible] if audible.any() else self.loud[row:row + n]
        return float(np.clip(main.mean() - self.loud[j:j + n].mean(), *GAIN_LIMITS))


# --- rendering ------------------------------------------------------------------------------

def _ramp(n: int) -> np.ndarray:
    return np.sqrt(np.linspace(0.0, 1.0, n, dtype=np.float32))[:, None]   # equal-power


def stretch(x: np.ndarray, n: int) -> np.ndarray:
    """Stereo audio (m, 2) made n frames long, pitch kept (librosa's phase vocoder)."""
    import librosa

    if len(x) < 2 or n <= 0:
        return np.zeros((max(n, 0), 2), np.float32)
    with warnings.catch_warnings():
        # librosa's numba phasor warns of a cast on numpy 2.5 (the result is finite), and numba of a
        # repeated compilation when threads first call it together: both harmless.
        warnings.filterwarnings("ignore", "invalid value encountered in cast", RuntimeWarning)
        warnings.filterwarnings("ignore", ".*Compilation requested for previously compiled")
        y = librosa.effects.time_stretch(np.ascontiguousarray(x.T), rate=len(x) / n).T
    y = np.nan_to_num(y.astype(np.float32, copy=False))
    return y[:n] if len(y) >= n else np.concatenate([y, np.zeros((n - len(y), 2), np.float32)])


def _early(crossfade: float) -> float:
    """How long before a cut's middle its crossfade is centred: half of it, so that it ends at the cut and
    the new piece's first hit, just after it, comes in whole; up to `EARLY` for long ones."""
    return min(crossfade / 2, EARLY)


def crossfade_ends(crossfade: float) -> tuple[float, float]:
    """What a piece plays before its start and after its end (s), fading."""
    return crossfade / 2 + _early(crossfade), crossfade / 2 - _early(crossfade)


def piece_audio(p: Piece, path: str, crossfade: float) -> tuple[int, np.ndarray]:
    """A piece's sound, float32 stereo at SR, gain applied, decoded with the crossfades at its ends
    (`_early`: they end at the cuts, where the beats start) and faded in and out over them (equal power); and the sample of the playing song's time at
    which it starts. A stretched piece (`source_length`) is decoded at its own length, margins
    included, and stretched to `length`. A piece in a fade-out (`fade`) is faded along it."""
    k = p.source_length / p.length if p.source_length > 0 and p.length > 0 else 1.0
    lead, tail = crossfade_ends(crossfade)
    lead = min(lead, p.start / k)
    total = p.length + lead + tail                       # what it plays, margins included
    x = decode_excerpt(path, p.start - lead * k, total * k)
    x = x.astype(np.float32) / 32768
    if k != 1.0:                                         # (by the ratio: the song may end sooner)
        x = stretch(x, min(int(round(total * SR)), int(round(len(x) / k))))
    x *= np.float32(10 ** (p.gain_db / 20))
    return int(round((p.at - lead) * SR)), faded(x, p, crossfade, lead)


def faded(x: np.ndarray, p: Piece, crossfade: float, lead: float) -> np.ndarray:
    """A piece's sound, which starts `lead` s before it, faded in and out over the crossfade and along its `fade` (in place)."""
    m = min(max(1, int(crossfade * SR)), len(x) // 2)
    if m:
        x[:m] *= _ramp(m)
        x[-m:] *= _ramp(m)[::-1]
    if p.fade != (0.0, 0.0) and p.length > 0:
        a, b = p.fade
        t = np.arange(len(x)) / SR - lead              # s from the piece's start
        u = a + (b - a) * np.clip(t / p.length, 0.0, 1.0)
        x *= ((1 - np.clip(u, 0.0, 1.0)) ** 2).astype(np.float32)[:, None]
    return x


def render_shadow(plan: ShadowPlan, paths: Mapping[int, str], span: tuple[float, float],
                  crossfade: float | None = None, workers: int = 4, decode: Callable = piece_audio) -> np.ndarray:
    """The shadow alone, stereo (n, 2) at SR, for song times span = (t0, t1); gains applied, not
    lowered under the main song. Consecutive pieces cross-fade around their cut (`piece_audio`, or `decode`)."""
    t0, t1 = span
    crossfade = plan.crossfade if crossfade is None else crossfade
    xf = max(1, int(crossfade * SR))
    s0 = int(round(t0 * SR))
    out = np.zeros((int((t1 - t0) * SR) + xf, 2), np.float32)
    pieces = [p for p in plan.pieces if p.at < t1 and p.at + p.length > t0]
    with ThreadPoolExecutor(workers) as ex:
        for i, x in ex.map(lambda p: decode(p, paths[p.track_id], crossfade), pieces):
            i -= s0
            if i < 0:
                x, i = x[-i:], 0
            x = x[:max(0, len(out) - i)]
            out[i:i + len(x)] += x
    return out[:int((t1 - t0) * SR)]


def render(plan: ShadowPlan, paths: Mapping[int, str], span: tuple[float, float] | None = None,
           level_db: float = 0.0, pan: float = 1.0, crossfade: float | None = None,
           gains: tuple[float, float] | None = None) -> np.ndarray:
    """The playing song with its shadow, stereo (n, 2) at SR: the song as it is, centred; the shadow
    `level_db` under it (each piece already matched to the song's loudness), panned by `pan`
    (−1 left … 1 right). `gains` = (song, shadow), linear, replaces the level (`balance_gains`).
    `span` = (t0, t1) in song seconds; the whole song if None. `crossfade` (s) overrides the plan's."""
    if span is None:
        span = (0.0, 24 * 3600.0)                  # decoding stops at the song's end
    t0, t1 = span
    song_gain, shadow_gain = gains if gains is not None else (1.0, 10 ** (-level_db / 20))
    main = decode_excerpt(paths[plan.track_id], t0, t1 - t0).astype(np.float32) / 32768
    shadow = render_shadow(plan, paths, (t0, t0 + len(main) / SR), crossfade)
    n = min(len(main), len(shadow))
    mix = main[:n] * np.float32(song_gain) + apply_pan(shadow[:n], pan) * np.float32(shadow_gain)
    return soft_clip(mix)


def render_alone(plan: ShadowPlan, paths: Mapping[int, str], pan: float = 0.0, gain: float = 1.0) -> np.ndarray:
    """The whole shadow without the song (silent where it is), stereo (n, 2) at SR."""
    end = max((p.at + p.length for p in plan.pieces), default=0.0)
    return soft_clip(apply_pan(render_shadow(plan, paths, (0.0, end)), pan) * np.float32(gain))


def write_wav(path: str | Path, audio: np.ndarray) -> None:
    import soundfile as sf

    sf.write(str(path), audio, SR, subtype="PCM_16")


# --- live -----------------------------------------------------------------------------------

def balance_gains(balance: float) -> tuple[float, float]:
    """(song, shadow) linear gains for a balance between −1 (the song alone) and 1 (the shadow
    alone). In the middle both sound at full level, the shadow as loud as the song (its pieces are
    matched to the song's loudness); towards one end the other voice goes down, by up to
    `BALANCE_DB`, and is off at the end."""
    b = float(np.clip(balance, -1.0, 1.0))
    def gain(x: float) -> float:
        return 0.0 if x >= 1.0 else float(10 ** (-BALANCE_DB * x / 20))
    return (gain(b), 1.0) if b > 0 else (1.0, gain(-b))


class ShadowStream:
    """The shadow voice played live: `render(n)` gives the next n frames (stereo float32) at its own
    clock in the playing song's time, which `seek` sets (the GUI keeps it with the main player).
    Pieces are decoded a few seconds ahead (`prefetch`, in a small pool of threads); a piece not
    ready in time is silent until it is, then fades in. Safe to call `render` from an audio thread
    while the GUI thread seeks, prefetches and changes the plan, level or pan.

    `decode(piece, path, crossfade) -> (start sample, audio)` defaults to `piece_audio`."""

    def __init__(self, decode: Callable | None = None, workers: int = 3):
        self._decode = decode or piece_audio
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="shadow-decode")
        self.plan: ShadowPlan | None = None
        self._paths: Mapping[int, str] = {}
        self._clock = 0                  # next sample to render, in song time
        self._audio: dict[int, tuple[int, np.ndarray]] = {}   # piece index -> (start sample, audio)
        self._pending: set[int] = set()
        self._entered: set[int] = set()  # pieces already sounding
        self._leaving: list[tuple[int, np.ndarray]] = []        # pieces taken out while they sounded: faded out next
        self._gen = 0                    # bumped with each plan: late decodes of an old one are dropped
        self.level = 1.0                 # linear gain of the whole shadow
        self.pan = 1.0
        self._gain_now = 1.0
        self._closed = False

    # --- control (GUI thread) ------------------------------------------------------------

    def set_plan(self, plan: ShadowPlan | None, paths: Mapping[int, str] | None = None) -> None:
        with self._lock:
            self.plan, self._paths = plan, dict(paths or {})
            self._leaving = []
            self._audio.clear()
            self._pending.clear()
            self._entered.clear()
            self._gain_now = self.level
            self._gen += 1

    def decoded(self, plan: ShadowPlan, ahead: float = AHEAD) -> dict[int, tuple[int, np.ndarray]]:
        """What `plan` plays within `ahead` seconds from now and this voice has not, decoded in the thread that asks: {id of the piece: its
        audio}, for `revise`."""
        with self._lock:
            t, paths, mine = self._clock / SR, self._paths, {id(p) for p in (self.plan.pieces if self.plan is not None else ())}
        out, xf = {}, plan.crossfade
        for p in plan.pieces:
            if p.at - xf <= t + ahead and p.at + p.length + xf >= t and id(p) not in mine and p.track_id in paths:
                out[id(p)] = self._audio_of(p, paths[p.track_id], xf)
        return out

    def revise(self, plan: ShadowPlan, ready: Mapping[int, tuple[int, np.ndarray]] | None = None) -> None:
        """Play this plan from now on, which has other pieces here and there: what is decoded of the pieces they share stays,
        and one that sounds now and is gone fades out. `ready`: what is `decoded` of the others, which play at once."""
        with self._lock:
            old, where = self.plan, {id(p): i for i, p in enumerate(plan.pieces)}
            place = {} if old is None else {i: where.get(id(p)) for i, p in enumerate(old.pieces)}
            self._leaving += [a for i, a in self._audio.items() if place.get(i) is None and i in self._entered]
            self._audio = {place[i]: a for i, a in self._audio.items() if place.get(i) is not None}
            self._entered = {place[i] for i in self._entered if place.get(i) is not None}
            self._audio |= {where[i]: a for i, a in (ready or {}).items() if i in where}
            self._pending.clear()
            self.plan = plan
            self._gen += 1

    def seek(self, seconds: float) -> None:
        with self._lock:
            self._leaving = []
            self._clock = int(round(max(0.0, seconds) * SR))
            self._entered.clear()        # whatever sounds from here on starts part-way: fade it in
            self._gain_now = self.level

    @property
    def position(self) -> float:
        """Song time (s) of the next sample to render."""
        return self._clock / SR

    def piece_at(self, seconds: float) -> Piece | None:
        plan = self.plan
        return plan.piece_at(seconds) if plan is not None else None

    def prefetch(self, ahead: float = AHEAD, wait: bool = False) -> None:
        """Decode the pieces sounding within `ahead` seconds from the clock; forget those left
        behind. `wait`: until they are decoded (tests)."""
        futures = []
        with self._lock:
            plan = self.plan
            if plan is None or self._closed:
                return
            xf = plan.crossfade
            t = self._clock / SR
            for i in list(self._audio):
                start, x = self._audio[i]
                if (start + len(x)) / SR < t - KEEP_BEHIND or start / SR > t + 2 * ahead:
                    del self._audio[i]
            first = max(0, bisect.bisect_right(plan._starts, t - KEEP_BEHIND) - 1)
            for i in range(first, len(plan.pieces)):
                p = plan.pieces[i]
                if p.at - xf > t + ahead:
                    break
                if p.at + p.length + xf < t or i in self._audio or i in self._pending:
                    continue
                path = self._paths.get(p.track_id)
                if path is None:
                    continue
                self._pending.add(i)
                futures.append(self._pool.submit(self._load, self._gen, i, p, path, xf))
        if wait:
            for f in futures:
                f.result()

    def _audio_of(self, piece: Piece, path: str, crossfade: float) -> tuple[int, np.ndarray]:
        try:
            return self._decode(piece, path, crossfade)
        except Exception:  # noqa: BLE001 - an unreadable file: that piece stays silent
            return 0, np.zeros((0, 2), np.float32)

    def _load(self, gen: int, i: int, piece: Piece, path: str, crossfade: float) -> None:
        got = self._audio_of(piece, path, crossfade)
        with self._lock:
            if gen == self._gen:
                self._audio[i] = got
                self._pending.discard(i)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)

    # --- sound (audio thread) -----------------------------------------------------------

    def render(self, n: int) -> np.ndarray:
        out = self.mix(n)
        return soft_clip(apply_pan(out, float(self.pan)))

    def mix(self, n: int) -> np.ndarray:
        """The next n frames at the stream's level, not panned nor kept from clipping (`PartsStream` adds four)."""
        out = np.zeros((n, 2), np.float32)
        with self._lock:
            c0 = self._clock
            self._clock += n
            pieces = [(i, s, x) for i, (s, x) in self._audio.items() if s < c0 + n and s + len(x) > c0]
            entered = self._entered
            leaving, self._leaving = self._leaving, []
            target = float(self.level)
            g0 = self._gain_now
            self._gain_now = target
        for i, s, x in pieces:
            a = max(0, c0 - s)                 # first sample of the piece in this block
            b = min(len(x), c0 + n - s)
            o = s + a - c0                     # where it goes in the block
            y = x[a:b]
            if i not in entered:
                entered.add(i)
                if a > 0:                      # heard from part-way: fade in against a click
                    m = min(ENTER_FADE, len(y))
                    y = y.copy()
                    y[:m] *= np.linspace(0.0, 1.0, m, dtype=np.float32)[:, None]
            out[o:o + len(y)] += y
        for s, x in leaving:
            y = x[max(0, c0 - s):max(0, c0 - s + min(n, ENTER_FADE))]
            if c0 >= s and len(y):
                out[:len(y)] += y * np.linspace(1.0, 0.0, len(y), dtype=np.float32)[:, None]
        if g0 == target:
            out *= np.float32(target)
        else:                                  # a level change: ramp over the block
            out *= np.linspace(g0, target, n, dtype=np.float32)[:, None]
        return out
