r"""Walks: new music stitched from consecutive pieces of the selection's songs.

From a starting beat the walk plays on in its song, then **jumps** to a beat of another song (or
elsewhere in the same one) that continues what was playing, and so on. A jump is judged on both
sides of the cut, as a weighted mean of distances:

- **look ahead** (`look_ahead` beats): what *would have come next* in the song being left, against
  the candidate and its following beats, aligned beat by beat;
- **look back** (`look_back` beats): what was just played, against the candidate's preceding beats
  in its own song (`matching.junction`).

Each beat further from the cut weighs `DECAY` times less. The distances are measured in each of
the nine **blocks** of measures (`blocks.py`: spectrum, harmony, pitch, bass, timbre, dynamics,
register, percussion, modulation), each divided by its scale (the median distance between two
beats), and the blocks' scores (and, if weighted, that of the chords of separated songs) are averaged with the walk's `weights`: by default *Present*, the
space's own blocks at 1 and the percussion block raised (`blocks.present`). A score is so in units
of a typical distance between two beats, whatever the weights. Candidates are found by the window
search of `matching.py` on the weighted blocks joined (each block scaled by the square root of its
share of the weight over its scale), on the whole context around the cut (the look-back beats and
the next beats of the song being left, as one window), then scored exactly.

**Pieces** have one length, `piece` (seconds of walk, as played: stretched when the tempo is). Every
beat at which a piece from the next beat would end between `PIECE_WINDOW` times it (half to twice) is
a cut, each cut's jumps are found and steered, and the (cut, jump) pair of least cost is
taken (with variety): the walk cuts where it joins best. With `regularity` ($`\beta`$, 0–1), a length
away from `piece` costs $`\beta`$ times the cut's typical candidate score times
$`(\log_2(\ell / L))^2`$ (1 at half or twice the length), so pieces keep nearer it; without it, the
median piece is about 1.15 times `piece` (the window is wide so that planning ahead finds good cuts:
M34, step 3). A piece ends sooner
at its song's end, before silence, before a beat already played, or before its key breaks (holding
the key); if even its first beat is longer than the window, it is one beat.

**Planning ahead** (`plan_ahead`, $`H`$; 0 for off): instead of taking the best (cut, jump) pair of
the next piece alone, the walk looks $`H`$ pieces ahead. The `PLAN_BRANCH` best pairs are each
played out on a copy of the walk's state (beats played, recent songs, the pieces' places for
momentum, the states counted for the palette), and from each the `PLAN_BRANCH` best pairs of the
piece after, and so on, the `PLAN_ROUTES` routes of least cost kept at each piece; a route costs the
mean of its pieces' costs. The first move of the best routes is then picked with variety (at the
temperature relative to the piece's typical score), and the walk plays it and plans again from
there (a receding horizon). Two pieces ahead lower the median junction by 2–6 percentile points at
about five times the planning time (M34, step 3).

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

**Steering**: *momentum* (a cost for jumps going against the walk's heading in the space, from
the piece before to the one playing) and an *anchor* (a cost for landing far from a set of beats,
the starting song by default, plus a *tether*: a cost for landing where the way back to them is
much worse than usual, from the map below), each between 0 and its strength, in units of the
cut's typical candidate score. A *palette* keeps the walk to a song's few sounds: once it has
played as many sound states as the space's songs do (their median, `song_states`; or a size
set), a jump costs more the more of its candidate's next `PALETTE_AHEAD` beats are in states it has
not played (a song in the "all" space uses about 27 of its 48 states; a free walk
two or three times as many, a medley of sound worlds).

**Key** (`analysis.keys`: each beat's place on the circle of fifths, a major key with its relative
minor, and how clear it is): a walk that holds its key ends each piece before its key breaks (a
clear beat more than one step round the circle from where the piece started; `keys.holds`), and a
landing costs, times the strength, half of: the steps beyond one from the key the piece held, up to
`KEY_STEPS` of them, as a share of `KEY_STEPS`, times the landing's clarity; plus up to one for
landing where the key will not hold for a shortest piece. Journeys' and endings' pieces hold too; their routes know no keys. Needs the space's pitch
classes (`Embedding.pitch_classes`); without them the option does nothing.

**Bar** (`analysis.bars`: each beat's place in its bar and how sure it is): a landing on another beat of the
bar than the one due after the last beat played costs, times the strength (`bar`), how sure both places are, up
to one; between songs whose bars differ in length only a first beat after a whole bar is free. Beats whose bar
is not known join anything. Journeys' routes know no bars either. Needs the space's percussive measures.

**Singers finish** (`analysis.singers`: the voice of the separated songs at the edges of the beats): a jump that cuts a singer off,
in the song it leaves or in the one it enters, costs, times the strength (`singers`), up to a half for each; and a landing where
nobody is about to sing a little, so that walks do not flee the singing. Needs songs that have been separated into parts.
Journeys' routes know no singers.

**Quiet landings**: a landing whose next beats are more than `QUIET_DB` under the start's loudness
(more than the gain can make up) costs, times the strength (`quiet`), up to one, reached `QUIET_SPAN`
dB further down.

**Journeys** (`goals`: sets of beats, a song or the beats around a waypoint) route the walk through
them in order, with the walk's own pieces (a Collage journey jumps about every beat, a DJ one about every 12
seconds); the piece before the jump into a goal may wait for its best moment, up to `INTO_WINDOWS`
times its window's span. The route search is guided by a map of the space (`walk_map.WalkMap`, built once per look
back and ahead and weights): from where a route lands, the best worst junction with which the goal can still
be reached. At each jump the `BEAM` most promising routes go on, each to its `BRANCH` best songs;
the jump into the goal is tried from every cut of every route at once (`jumps_into_many`), waiting
in the song for its best moment. A route costs its worst junction plus `TIME_COST` per second; the
search stops when routes `STALL_SECONDS` longer find nothing better. The walk ends
`ARRIVAL_BEATS` after the last goal.

**A natural start and end**: a walk may start at its song's very beginning (`lead_in`: the first
piece from the song's first beat, a quiet lead-in included), and end at a song's end (an `Ending`:
from `Ending.after` seconds on, a journey to the song's last `ENDING_BEATS` audible beats, then the
song played on to its real end, fade and trailing silence included, at the level it is entered at).

**Keeping a walk**: `Walker.resume` rebuilds a walk from pieces kept (after removing one, or to
*re-roll* the jump after them: another destination, then planned on from there), and a walk is
saved as a *recipe* (`to_recipe`, `from_recipe`: its options and pieces as JSON-ready data).

No Qt here.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .analysis import bars as B
from .analysis import keys as K
from .analysis import singers as V
from .blocks import Blocks, Weights, as_weights, present
from .lanes import Added
from .matching import DECAY, Corpus, junction, pick
from .shadow import Piece, ShadowPlan, _meta

PIECE_WINDOW = (0.5, 2.0)     # pieces last from this times `piece` to this times it
PLAN_ROUTES = 4               # planning ahead: routes kept at each piece
PLAN_BRANCH = 4               # planning ahead: (cut, jump) pairs tried from each route at each piece
TEMPOS = ("free", "stretch")
GAIN_LIMITS = (-12.0, 12.0)   # dB, a piece's loudness correction towards the start's
CANDIDATES = 60               # candidates scored per cut
TEMPERATURE = 0.047           # variety: a pick's temperature, a share of the cut's typical candidate score
KEEP_JUDGES = 2               # weightings (their search indexes) a Walker keeps
KEY_STEPS = 3                 # key: steps beyond one from the key that cost the most
QUIET_DB = 12.0               # quiet landings: dB under the start's loudness that cost nothing (the gain's reach)
QUIET_SPAN = 12.0             # quiet landings: dB further down that cost the most
QUIET_AHEAD = 4               # quiet landings: the landing's beats whose loudness counts
HISTORY = 64                  # beats played kept for the look back
REF_BEATS = 8                 # the start's loudness: over its first beats
PALETTE_AHEAD = 8             # beats of a candidate whose states the palette looks at
ENDING_BEATS = 32             # an ending: the walk journeys to a song's last audible beats
ENDING_LEAD = 30.0            # s: the journey to an ending starts this long before the walk's length
WAYPOINT_BEATS = 16           # a waypoint is reached by landing this close to it (beats, its song)
ARRIVAL_BEATS = 32            # a journey ends with this much of its last goal
BEAM = 16                     # journeys: routes kept at each jump
BRANCH = 4                    # journeys: songs tried from each route at each jump
MAX_JUMPS = 96                # journeys: jumps at most between two goals
TIME_COST = 0.0011            # journeys: a route's cost is its worst junction plus this per second
INTO_WINDOWS = 3              # journeys: a jump into the goal may wait this many windows' span of a piece
BRIDGE_CUTS = 8               # journeys: cuts of a piece's window tried for jumps to other songs
STALL_SECONDS = 30.0          # journeys: the search stops after routes this much longer find nothing better
STEER_SAMPLE = 256            # anchor: beats of the anchor kept for distances
TETHER_SPAN = 0.14            # anchor: a way back this much worse than usual costs the most
RECIPE_VERSION = 2            # 2: pieces by length (`piece`), jumps on blocks (`weights`), quiet landings
OLD_BEAT = 0.47               # s: a typical beat, for a version 1 recipe's pieces in beats (no pieces to measure)


@dataclass(frozen=True)
class WalkOptions:
    piece: float = 4.0           # s: the pieces' length (from half of it to twice it)
    regularity: float = 0.0      # 0–1: lengths away from `piece` cost (pieces keep nearer it)
    plan_ahead: int = 2          # pieces looked ahead before each jump (0 or 1: the best jump of the next alone)
    look_back: int = 4           # beats just played compared with the candidate's preceding beats
    look_ahead: int = 2          # beats that would have come next compared with the candidate's
    variety: int = 3             # pick among the best this many (1 = always the best)
    seed: int = 0
    no_repeat: int = 6           # a song is not jumped to within this many pieces
    other_songs: bool = False    # never jump within the same song
    crossfade: float = 0.04      # s at each jump
    crossfade_beats: float = 0.0  # if > 0: that many of the starting song's beats instead
    tempo: str = "free"          # "free": beats at their own lengths; "stretch": to a common beat
    beat: float = 0.0            # stretch: the common beat (s); 0 = the starting song's
    momentum: float = 0.0        # 0–1: prefer jumps carrying on in the direction the walk heads
    anchor: float = 0.0          # 0–1: prefer jumps near the anchor (the starting song by default)
    palette: float = 0.0         # 0–1: prefer jumps into sound states the walk has played already
    palette_size: int = 0        # sound states played freely before new ones cost; 0: as the space's songs
    key: float = 0.0             # 0–1: hold the key (pieces end before it breaks; landings away from it cost)
    bar: float = 1.0             # 0–1: keep the bar (landings on another beat of it than the one due cost)
    quiet: float = 1.0           # 0–1: landings far quieter than the start (beyond the gain's reach) cost
    singers: float = 0.0         # 0–1: let singers finish (jumps that cut one off, in either song, cost)
    weights: Weights = ()        # (block, weight) pairs jumps are judged on; () = Present for the space
    mix: str = "off"             # "patchwork" or "handover": a walk that mixes the parts of songs (`parts_walk`)
    mix_keys: int = 2            # mixing: the most semitones a piece is moved
    mix_stretch: float = 0.12    # mixing: the most a piece's beat may differ from the walk's (a share)
    mix_steady: bool = False     # mixing: one beat from start to end; else the beats of the song that carries the harmony
    mix_beat: float = 0.0        # steady: that beat (s); 0 = the starting song's (not `beat`, which is that of `tempo`)
    mix_alike: float = 0.3       # mixing: what sounding unlike the harmony costs a piece, and the harmony unlike the one before; 0: nothing
    mix_harmony: str = "rest"    # patchwork: the parts and instruments that may carry the harmony, joined by commas,
    mix_tune: str = "voice"      # those that may carry the tune,
    mix_drums: str = "drums"     # and those that may take the place of the drums (`lanes.Lane.sources`)
    mix_finish: bool = True      # patchwork: cutting a note that is held costs, where the notes of the parts have been heard
    mix_few: float = 0.0         # patchwork: 0–1, how much the songs the walk has played already are preferred
    mix_fit: bool = True         # patchwork: pieces as long as they fit, `piece` on average (`parts_draft`); else all alike
    mix_beats: int = 0           # mixing: how long pieces are in beats; 0: as `piece` says, in seconds
    mix_fade: int = 2            # mixing: the bars a walk with a length fades over at its end; 0: it stops there
    mix_more: tuple[Added, ...] = ()        # patchwork: lanes beside the first four, from top to bottom


PRESETS: dict[str, WalkOptions] = {
    "Collage": WalkOptions(piece=0.5, look_back=0, look_ahead=1, crossfade=0.008),
    "Patchwork": WalkOptions(piece=2.0, look_back=0, look_ahead=2, crossfade=0.02),
    "Drift": WalkOptions(piece=4.0, look_back=4, look_ahead=2, crossfade=0.04),
    "Wander": WalkOptions(piece=2.0, look_back=1, look_ahead=2, crossfade=0.04),
    "DJ": WalkOptions(piece=12.0, look_back=8, look_ahead=4, crossfade_beats=1.0, key=1.0),
}


@dataclass
class WalkPiece(Piece):
    row: int = -1        # its first beat (a row of the space)
    beats: int = 0
    part: str = ""       # a song walk's part and its time ("B2"), "intro" or "outro"; "" in a walk


@dataclass
class Ending:
    """Where a walk ends: `rows` (a song's last audible beats, `song_end_rows`), journeyed to from
    `after` seconds of walk on (0: at once, as a journey's last goal), then their song played on to
    its real end."""
    rows: np.ndarray
    after: float = 0.0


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


def _functional(X: np.ndarray, start: np.ndarray, q: int, history: list[int], c: np.ndarray, back: int,
                after: int) -> np.ndarray:
    """A jump's score in coordinates X, after q to each candidate c: its `after` next beats against
    those that would have come next, and its junction with the last `back` beats of `history`, each
    beat further from the cut weighing `DECAY` times less."""
    total = np.zeros(len(c))
    weight = 0.0
    if after:
        wa = _weights(after)
        d = np.linalg.norm(X[c[:, None] + np.arange(after)] - X[q + 1:q + 1 + after][None], axis=2)
        total += d @ wa
        weight += wa.sum()
    if back:
        wb = _weights(min(back, len(history))).sum()
        total += junction(X, start, history, c, back) * wb
        weight += wb
    return total / max(weight, 1e-12)


def _functional_many(X: np.ndarray, start: np.ndarray, cuts: list[tuple[int, list[int]]], qs: np.ndarray,
                     after: np.ndarray, used: np.ndarray, G: np.ndarray) -> np.ndarray:
    """`_functional` for every cut (q, history; its beats after and of history compared) against
    every row of G at once: (cuts, rows)."""
    from scipy.spatial.distance import cdist

    Q = len(cuts)
    total = np.zeros((Q, len(G)))
    weight = np.zeros(Q)
    wa = _weights(int(after.max()))
    for k in range(int(after.max())):                       # what would have come next
        on = after > k
        total[on] += wa[k] * cdist(X[qs[on] + 1 + k], X[np.minimum(G + k, len(X) - 1)])
        weight[on] += wa[k]
    if used.max() > 0:                                       # what was just played (`matching.junction`)
        jt = np.zeros((Q, len(G)))
        jw = np.zeros((Q, len(G)))
        for i in range(1, int(used.max()) + 1):
            on = used >= i
            prev = G - i
            ok = prev >= start[G]
            d = cdist(X[[h[-i] for (_, h), o in zip(cuts, on) if o]], X[np.where(ok, prev, G)])
            jt[on] += DECAY ** (i - 1) * d * ok
            jw[on] += DECAY ** (i - 1) * ok
        has = used > 0
        first = cdist(X[[h[-1] if h else 0 for _, h in cuts]], X[G])
        joined = np.where(jw > 0, jt / np.maximum(jw, 1e-12), first)
        wb = np.array([_weights(int(n)).sum() for n in used])
        total += np.where(has[:, None], joined * wb[:, None], 0.0)
        weight += wb
    return total / np.maximum(weight, 1e-12)[:, None]


def song_states(emb) -> int:
    """The median number of sound states a song of the space plays (on its audible beats); 0 when
    the space has no states."""
    st = emb.states
    if st is None or not len(st) or st.max() < 0:
        return 0
    song = np.repeat(np.arange(len(emb.track_ids)), np.diff(emb.offsets))
    audible = st >= 0
    pairs = np.unique(song[audible].astype(np.int64) * (int(st.max()) + 1) + st[audible])
    per_song = np.bincount(pairs // (int(st.max()) + 1))
    per_song = per_song[per_song > 0]
    return int(round(np.median(per_song))) if len(per_song) else 0


class _Judge:
    """Jumps judged on weighted blocks: each block's coordinates and its coefficient (its share of
    the weight over its scale), and the window search on the blocks joined (each scaled by the square
    root of its coefficient times its scale, so that the search's squared distance is the weighted
    blocks' in quadrature)."""

    def __init__(self, walker: Walker, weights: Weights):
        blocks, emb = walker.blocks, walker.emb
        total = sum(w for _, w in weights)
        self.weights = weights
        judged = [(*blocks.judged_on(b), w / total) for b, w in weights]          # coordinates, scale, share
        self.terms = [(x, share / scale) for x, scale, share in judged]
        X = np.hstack([x * np.float32(np.sqrt(share) / scale) for x, scale, share in judged])
        self.search = Corpus(emb, (), X=X)
        self.search.in_pool = walker.corpus.in_pool


class Walker:
    """Walks within one space (an `Embedding`) and a pool of songs; `tracks` as in `ShadowMatcher`;
    `blocks`: the blocks' coordinates for the space's beats and the blocks the space chooses
    (`blocks.Blocks`, from `Project.walk_blocks`). Jumps are judged on weighted blocks (a walk's
    `WalkOptions.weights`, *Present* by default); momentum, the anchor and the map's regions are in
    the space's coordinates. The search indexes are built on first use and kept for the next walks
    (those of `KEEP_JUDGES` weightings). `voice`: reads the singers of the space's beats (`Project.singers`),
    called once, when a walk first asks for them."""

    def __init__(self, emb, tracks: Mapping[int, object], blocks: Blocks, pool: Iterable[int] | None = None,
                 voice: Callable[[], V.Singers | None] | None = None):
        self.emb = emb
        self.blocks = blocks
        self.corpus = Corpus(emb, pool)                  # the space's coordinates: momentum, anchor, rows
        self.meta = [_meta(tracks[int(t)]) if int(t) in tracks else ("", f"#{t}") for t in emb.track_ids]
        self.loud = emb.scalar("loudness")
        self._maps: dict[tuple, object] = {}
        self._judges: dict[Weights, _Judge] = {}
        self.song_states = song_states(emb)
        self._keys: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._bars: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._read_voice, self._singers = voice, None

    def weights(self, options: WalkOptions) -> Weights:
        """The blocks jumps are judged on and their weights: the options', or *Present* for the space."""
        w = as_weights(options.weights) if options.weights else ()
        return w or present(self.blocks.space)

    def judge(self, options: WalkOptions) -> _Judge:
        """The judge of these options' weights (made on first use; the last `KEEP_JUDGES` kept)."""
        w = self.weights(options)
        judge = self._judges.pop(w, None) or _Judge(self, w)
        self._judges[w] = judge
        while len(self._judges) > KEEP_JUDGES:
            self._judges.pop(next(iter(self._judges)))
        return judge

    @property
    def has_keys(self) -> bool:
        """Whether walks can hold their key (the space has its beats' pitch classes)."""
        return self._keys is not None or getattr(self.emb, "pitch_classes", None) is not None

    def keys(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Each beat's place on the circle of fifths, its clarity and its hold (`analysis.keys`),
        computed on first use (about a second for 300 000 beats); None without pitch classes."""
        if self._keys is None and self.has_keys:
            emb = self.emb
            places, clarity = K.key_track(emb.pitch_classes, emb.offsets, emb.silent)
            self._keys = (places, clarity, K.holds(places, clarity, emb.offsets, emb.silent))
        return self._keys

    @property
    def has_bars(self) -> bool:
        """Whether walks can keep the bar (the space has its beats' percussive measures)."""
        return self._bars is not None or getattr(self.emb, "percussive", None) is not None

    def bars(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Each beat's place in its bar, the bar's beats and how sure the place is (`analysis.bars`), computed on
        first use (about 1.5 s for 540 songs); None without percussive measures."""
        if self._bars is None and self.has_bars:
            self._bars = B.space_bars(self.emb)
        return self._bars

    def singers(self) -> V.Singers | None:
        """The voice at the edges of the beats (`analysis.singers`), read on first use (0.2 s for 680 songs); None
        if none of the space's songs is separated."""
        if self._read_voice is not None:
            self._singers, self._read_voice = self._read_voice(), None
        return self._singers

    def palette_size(self, options: WalkOptions) -> int:
        """Sound states a walk plays freely before new ones cost: the option, or the space's songs'."""
        return options.palette_size if options.palette_size > 0 else self.song_states

    def _map_key(self, options: WalkOptions) -> tuple:
        return options.look_back, options.look_ahead, self.weights(options)

    def has_map(self, options: WalkOptions) -> bool:
        return self._map_key(options) in self._maps

    @staticmethod
    def needs_map(options: WalkOptions, goals=(), ending: Ending | None = None) -> bool:
        """Journeys, endings and anchored walks use the map."""
        return bool(len(goals)) or ending is not None or options.anchor > 0

    def journey_map(self, options: WalkOptions, cancelled: Callable[[], bool] | None = None):
        """The map journeys are routed by (`walk_map.WalkMap`), for these options' look back and
        ahead and weights: built on first use (about 10 s for 300 songs), then kept."""
        from .walk_map import WalkMap

        key = self._map_key(options)
        if key not in self._maps:
            m = WalkMap(self, options, cancelled)
            if not m.complete:
                raise RuntimeError("cancelled")
            self._maps[key] = m
        return self._maps[key]

    def start(self, row: int, options: WalkOptions = WalkOptions(), goals: Iterable[np.ndarray] = (),
              anchor: np.ndarray | None = None, ending: Ending | None = None, lead_in: bool = False) -> Walk:
        """A walk from the beat at `row` (the next audible one if it is silent; with `lead_in`, the
        first piece from its song's first beat); a journey through `goals`; `anchor`: the rows the
        anchor option pulls towards; `ending`: where it ends (see `Walk`)."""
        if not options.piece > 0:
            raise ValueError(f"a piece needs a length (not {options.piece} s)")
        if options.tempo not in TEMPOS:
            raise ValueError(f"unknown tempo '{options.tempo}'")
        return Walk(self, int(row), options, goals, anchor, ending, lead_in)

    def walk(self, row: int, options: WalkOptions = WalkOptions(), seconds: float = 60.0) -> ShadowPlan:
        """A walk of at least `seconds` (shorter if it runs out of places to go)."""
        w = self.start(row, options)
        w.more(seconds)
        return w.plan

    def resume(self, pieces: list[WalkPiece], options: WalkOptions, avoid: Iterable[int] = (),
               attempt: int = 0, goals: Iterable[np.ndarray] = (), anchor: np.ndarray | None = None,
               ending: Ending | None = None) -> Walk:
        """A walk made of `pieces` (copies, re-timed one after the other from 0), going on from
        the end of the last with a jump picked anew, steered as any other: never to the rows in `avoid` (unless there is
        nowhere else), picked with a seed of its own (`options.seed`, the pieces kept, `attempt`).
        A journey (`goals`, as given to `start`) goes on to the goals its pieces have not reached; an
        `ending` is journeyed to if its time has come."""
        if not pieces:
            raise ValueError("no pieces to resume from")
        cp = self.corpus
        w = self.start(pieces[0].row, options, goals, anchor, ending)
        w.rng = np.random.default_rng([options.seed, len(pieces), attempt])
        kept: list[WalkPiece] = []
        for i, p in enumerate(pieces):
            rows = np.arange(p.row, p.row + max(1, p.beats))
            w.played[rows] = True
            w.history = (w.history + rows.tolist())[-HISTORY:]
            w._count_states(rows)
            w.positions = (w.positions + [cp.X[rows].mean(axis=0)])[-4:]
            if i:
                w.recent.append(int(cp.song[p.row]))
                w._ending_time(kept[-1].at)           # the jump into p was chosen as the piece before began
                if w.goals and w._in_goal(p.row):
                    w._reach()
            kept.append(dataclasses.replace(p, at=w.time))
            w.time += p.length
        w.plan.extend(kept)
        last = kept[-1]
        q = last.row + max(1, last.beats) - 1
        if w._arriving:                                  # the journey had arrived: it ends there
            w.next_row = -1
            return w
        w._ending_time(last.at)
        if w.goals:
            route = w._find_route(first_cut=q, avoid=avoid)
            if route:
                w._route = route[1:]
                w._jump(route[0][1], route[0][2])
                return w
            w.goals.pop(0)
            w.missed += 1
            w._ending_goal = w._ending_goal and bool(w.goals)
            w._arriving = w.journey and not w.goals and w._ending_due is None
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
            here = w.positions.pop()                     # steered as while planning: from the pieces before
            cost = w._steer(last.row, q, c, sc)
            w.positions.append(here)
            i = pick(cost, options.variety, w.rng, TEMPERATURE * float(np.median(sc)))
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
        cp = self.corpus
        search = self.judge(options).search
        ctx = [self._context(q, options.look_back, options.look_ahead) for q, _ in cuts]
        out: list = [None] * len(cuts)
        by_n: dict[int, list[int]] = {}
        for i, (_w, before, after) in enumerate(ctx):
            by_n.setdefault(before + after, []).append(i)
        for n, idx in by_n.items():
            found = search.candidates([ctx[i][0] for i in idx], n, song_ok, k=k)
            for i, windows in zip(idx, found):
                q, history = cuts[i]
                _w, before, after = ctx[i]
                c = windows + before
                ok = (c < cp.end[windows]) & (c != q + 1)
                c = c[ok]
                c = c[cp.audible[c] & ~played[c]]
                out[i] = (c, self._score(q, history, c, options, after))
        return out

    def _score(self, q: int, history: list[int], c: np.ndarray, options: WalkOptions, after: int) -> np.ndarray:
        """Scores of jumping after q to the candidates c (their `after` next beats in their song):
        each block's, over its scale, averaged with the weights."""
        if not len(c):
            return np.zeros(0)
        start = self.corpus.start
        back = options.look_back if after else max(1, options.look_back)
        total = np.zeros(len(c))
        for X, coef in self.judge(options).terms:
            total += coef * _functional(X, start, q, history, c, back, after)
        return total

    def jumps_into(self, q: int, history: list[int], rows: np.ndarray, options: WalkOptions,
                   played: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Like `jumps` for one cut, but to any of `rows` (a goal), every one scored exactly."""
        cp = self.corpus
        _w, _before, after = self._context(q, options.look_back, options.look_ahead)
        c = np.asarray(rows, int)
        c = c[(c != q + 1) & cp.audible[c] & ~played[c] & (c + after <= cp.end[c])]
        return c, self._score(q, history, c, options, after)

    def jumps_into_many(self, cuts: list[tuple[int, list[int]]], rows: np.ndarray, options: WalkOptions,
                        exclude: list[np.ndarray | None] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """For each cut (q, history), the best of `rows` (audible, not played: filtered by the
        caller) to jump to and its score, exactly as `jumps` scores (-1 and inf where none fits);
        `exclude`: per cut, a mask over `rows` it may not jump to (or None). All cuts at once (a
        journey's routes)."""
        cp = self.corpus
        G = np.asarray(rows, int)
        Q = len(cuts)
        if not Q or not len(G):
            return np.full(Q, -1), np.full(Q, np.inf)
        qs = np.array([q for q, _ in cuts])
        after = np.array([self._context(int(q), options.look_back, options.look_ahead)[2] for q in qs])
        back = np.where(after > 0, options.look_back, max(1, options.look_back))
        used = np.minimum(back, [len(h) for _, h in cuts])       # beats of history compared
        score = np.zeros((Q, len(G)))
        for X, coef in self.judge(options).terms:
            score += coef * _functional_many(X, cp.start, cuts, qs, after, used, G)
        bad = (G[None] == qs[:, None] + 1) | (G[None] + after[:, None] > cp.end[G][None])
        if exclude is not None:
            for i, ex in enumerate(exclude):
                if ex is not None:
                    bad[i] |= ex
        score[bad] = np.inf
        best = score.argmin(axis=1)
        val = score[np.arange(Q), best]
        return np.where(np.isfinite(val), G[best], -1), val

    # --- goals --------------------------------------------------------------------------------

    def goal_song(self, track_id: int) -> np.ndarray:
        return song_rows(self.emb, track_id)

    def goal_near(self, row: int, beats: int = WAYPOINT_BEATS) -> np.ndarray:
        return rows_near(self.emb, row, beats)


class _Route:
    """A route being searched for (a journey): its worst junction, its jumps (cut, landing, score),
    what playing them would change and how long it takes (s)."""
    __slots__ = ("worst", "hops", "s", "extra", "recent", "history", "time")

    def __init__(self, worst, hops, s, extra, recent, history, time):
        self.worst, self.hops, self.s, self.extra, self.recent, self.history = worst, hops, s, extra, recent, history
        self.time = time


class Walk:
    """A walk in progress: its plan so far and what it needs to go on (`more`).

    `goals` (arrays of rows, `Walker.goal_song` / `goal_near`) make it a journey: it is routed
    through them in order and ends a little after the last (`ARRIVAL_BEATS`). `anchor` (rows):
    where the anchor option pulls (the starting song by default). `ending`: from its time on, a
    journey to it (after any goals left), and the walk ends at its song's end. `lead_in`: the first
    piece plays from its song's first beat."""

    def __init__(self, walker: Walker, row: int, options: WalkOptions, goals: Iterable[np.ndarray] = (),
                 anchor: np.ndarray | None = None, ending: Ending | None = None, lead_in: bool = False):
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
        self.positions: list[np.ndarray] = []  # each piece's mean place in the space (momentum)
        n_states = int(emb.states.max()) + 1 if emb.states is not None and len(emb.states) else 0
        self.state_counts = np.zeros(n_states, int)   # beats played in each sound state (palette)
        self.palette_early = 0.0              # share of the palette's cost before its size is reached (song walks)
        # Journeys.
        self.goals = [np.unique(np.asarray(g, int)) for g in goals if len(g)]
        self.reached = 0                      # goals reached so far
        self.missed = 0                       # goals given up (no route found)
        self.journey = bool(self.goals)
        self._route: list[tuple[int, int, float]] = []   # jumps still to make: (cut, landing, score)
        self._arriving = False                # the last goal is reached: one more piece, then the end
        # A natural start and end.
        self.lead_in = int(song.start) if lead_in else -1   # the first piece from this beat (its song's first)
        self.ending = ending
        self._ending_due = ending.after if ending is not None else None   # s: when the journey to it starts
        self._ending_goal = False             # the journey's last goal is the ending
        self._final = False                   # the ending is reached: its song plays on to its end
        self._ending_time(0.0)
        if self.goals and self.next_row >= 0 and self._in_goal(self.next_row):
            self._reach()
        # Anchor.
        if anchor is None or not len(anchor):
            anchor = np.arange(song.start, song.stop)
        anchor = np.asarray(anchor, int)
        if len(anchor) > STEER_SAMPLE:
            anchor = anchor[np.linspace(0, len(anchor) - 1, STEER_SAMPLE).astype(int)]
        self.anchor_rows = anchor
        self._anchor_scale = 0.0
        self._tether_cost: np.ndarray | None = None

    @property
    def ended(self) -> bool:
        return self.next_row < 0

    def _song_ok(self, current: int, recent: list[int] | None = None) -> np.ndarray:
        """Songs a jump may go to: in the pool, not jumped to lately, and (other songs only) not the
        one playing nor another version of it."""
        w = self.walker
        recent = self.recent if recent is None else recent
        ok = np.ones(w.corpus.n_songs, bool)
        if self.options.no_repeat > 0:
            ok[recent[-self.options.no_repeat:]] = False
        if self.options.other_songs:
            title = w.meta[current][1]
            ok &= np.array([t != title for _, t in w.meta], bool)
            ok[current] = False
        return ok

    def _run_end(self, s: int, played: np.ndarray | None = None) -> int:
        """The last beat a piece starting at s may reach: before its song's end, silence, or a beat
        already played."""
        cp = self.walker.corpus
        played = self.played if played is None else played
        r = s
        while r + 1 < cp.end[s] and cp.audible[r + 1] and not played[r + 1]:
            r += 1
        keys = self.walker.keys() if self.options.key > 0 else None
        if keys is not None:                          # holding the key: before it breaks
            r = min(r, s + max(1, int(keys[2][s])) - 1)
        return r

    def _lengths(self, s: int, rows: np.ndarray) -> np.ndarray:
        """How long the piece from s to each of `rows` lasts in the walk (stretched: at the walk's beat,
        the ratio folded, as `_piece` plays it)."""
        emb = self.walker.emb
        ell = emb.times[rows] + emb.durations[rows] - emb.times[s]
        if self.options.tempo != "stretch":
            return ell
        out = ell.astype(float).copy()
        for i, (n, x) in enumerate(zip(rows - s + 1, ell)):
            r = fold(self.beat * n / x) if x > 0 else 1.0
            if abs(r - 1) > 1e-3:
                out[i] = x * r
        return out

    def _cuts(self, s: int, last: int, reach: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """The beats a piece from s may end at (up to `last`), and the piece's length at each: those
        within `PIECE_WINDOW` times `piece` (with `reach`, the window that many times as wide, from
        the same shortest: a journey waiting for the jump into its goal); else the last beat if even
        it is shorter, or the longest piece within the window's top (at least one beat)."""
        lo, hi = (f * self.options.piece for f in PIECE_WINDOW)
        hi = lo + reach * (hi - lo)
        emb = self.walker.emb
        stop = int(np.searchsorted(emb.times[s:last + 1] - emb.times[s], hi * 2.0 + 1.0, side="right"))
        rows = np.arange(s, min(last, s + max(stop, 1) - 1) + 1)     # (a stretched beat may be up to √2 longer)
        ell = self._lengths(s, rows)
        ok = (ell >= lo) & (ell <= hi)
        if ok.any():
            return rows[ok], ell[ok]
        if rows[-1] == last and ell[-1] < lo:
            return rows[-1:], ell[-1:]
        i = max(int(np.argmax(ell > hi)) - 1, 0) if (ell > hi).any() else len(rows) - 1
        return rows[i:i + 1], ell[i:i + 1]

    def _length_cost(self, ell: np.ndarray) -> np.ndarray:
        """0 at `piece`, 1 at half or twice it: (log2 of the length over `piece`) squared."""
        return np.log2(np.asarray(ell, float) / self.options.piece) ** 2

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

    # --- one piece --------------------------------------------------------------------------

    def _step(self) -> WalkPiece | None:
        """One piece from `next_row`, and where the walk jumps after it."""
        if self._arriving:                            # the last goal: a little of it, then the end
            s = self.next_row
            if self._final:                           # the ending: its song to its very end
                piece = self._piece(s, self._song_end(s), ending=True)
            else:
                piece = self._piece(s, min(self._run_end(s), s + ARRIVAL_BEATS - 1))
            self.next_row = -1
            return piece
        self._ending_time(self.time)
        if self.goals and not self._route:
            self._route = self._find_route()
            if not self._route:                       # no way there: the goal is given up
                self.goals.pop(0)
                self.missed += 1
                self._ending_goal = self._ending_goal and bool(self.goals)
                if not self.goals and self.journey and self._ending_due is None:
                    self._arriving = True
                    return self._step()
        if self._route:
            q, c, score = self._route.pop(0)
            piece = self._piece(self.next_row, q)
            self._jump(c, score)
            return piece
        return self._free_step()

    def _free_step(self) -> WalkPiece:
        """The next piece and its jump: of every cut within the piece's window and every jump found
        from it, the pair of least cost (steered, plus the length's cost with `regularity`), picked
        among the best `variety` at a temperature relative to the best's cut's typical score; or,
        planning ahead, the first move of the best routes."""
        o = self.options
        s = self.next_row
        found = self._next_pairs()
        if isinstance(found, int):                    # nowhere to go: the piece to its run's end
            piece = self._piece(s, found)
            self.next_row = -1
            return piece
        E, Q, C, S, M = found
        if o.plan_ahead >= 2:
            i = self._plan(found)
        else:
            i = pick(E, o.variety, self.rng, TEMPERATURE * float(M[int(np.argmin(E))]))
        piece = self._piece(s, int(Q[i]))
        self._jump(int(C[i]), float(S[i]))
        return piece

    def _next_pairs(self) -> tuple[np.ndarray, ...] | int:
        """Every (cut, jump) pair of the piece from `next_row` (`_pairs`; recent songs allowed again
        if there are none), or the last cut if there is nowhere to go."""
        w, cp, o = self.walker, self.walker.corpus, self.options
        s = self.next_row
        song = int(cp.song[s])
        cuts, ell = self._cuts(s, self._run_end(s))
        base = self.history[-HISTORY:]
        hist = [(int(q), base + list(range(s, int(q) + 1))) for q in cuts]
        pairs = self._pairs(s, cuts, ell, w.jumps(hist, o, self._song_ok(song), self.played))
        if pairs is None:                             # nowhere new to go: allow recent songs again
            relaxed = np.ones(cp.n_songs, bool)
            if o.other_songs:
                relaxed[song] = False
            pairs = self._pairs(s, cuts, ell, w.jumps(hist, o, relaxed, self.played))
        return int(cuts[-1]) if pairs is None else pairs

    def _plan(self, pairs: tuple[np.ndarray, ...]) -> int:
        """Planning ahead: the index (into `pairs`) of the first move chosen. Each of the
        `PLAN_BRANCH` best pairs is played on a copy of the walk, then the `PLAN_BRANCH` best pairs
        of each copy's next piece, up to `plan_ahead` pieces, the `PLAN_ROUTES` cheapest routes (the
        mean of their pieces' costs) kept at each; among the cheapest routes, one is picked with
        variety, its first move taken."""
        E, Q, C, S, M = pairs
        routes = []                                   # (costs, the walk after them, first move)
        for i in np.argsort(E, kind="stable")[:PLAN_BRANCH]:
            routes.append(([float(E[i])], self._ahead(int(Q[i]), int(C[i]), float(S[i])), int(i)))
        for _ in range(1, self.options.plan_ahead):
            routes = sorted(routes, key=lambda r: np.mean(r[0]))[:PLAN_ROUTES]
            grown = []
            for costs, walk, first in routes:
                nxt = walk._next_pairs()
                if isinstance(nxt, int):              # a dead end: as bad as its worst piece twice
                    grown.append((costs + [2 * max(costs)], walk, first))
                    continue
                e, q, c, sc, _m = nxt
                for j in np.argsort(e, kind="stable")[:PLAN_BRANCH]:
                    grown.append((costs + [float(e[j])], walk._ahead(int(q[j]), int(c[j]), float(sc[j])), first))
            routes = grown
        cost = np.array([np.mean(r[0]) for r in routes])
        best = int(np.argmin(cost))
        k = pick(cost, self.options.variety, self.rng, TEMPERATURE * float(M[routes[best][2]]))
        return routes[k][2]

    def _ahead(self, q: int, c: int, score: float) -> Walk:
        """A copy of the walk with the piece to q played and the jump to c made (planning ahead)."""
        k = copy.copy(self)
        k.played = self.played.copy()
        k.history = list(self.history)
        k.recent = list(self.recent)
        k.positions = list(self.positions)
        k.state_counts = self.state_counts.copy()
        k._piece(self.next_row, q)
        k._jump(c, score)
        return k

    def _pairs(self, s: int, cuts: np.ndarray, ell: np.ndarray, found) -> tuple[np.ndarray, ...] | None:
        """(cost, cut, landing, score, the cut's typical score) of every (cut, jump) pair; never back
        into the piece itself (its beats are marked played only when it is). None if there are none."""
        E, Q, C, S, M = [], [], [], [], []
        for q, length, (c, sc) in zip(cuts, ell, found):
            keep = ~((c >= s) & (c <= q))
            c, sc = c[keep], sc[keep]
            if not len(c):
                continue
            med = float(np.median(sc))
            e = self._steer(s, int(q), c, sc)
            if self.options.regularity > 0:
                e = e + self.options.regularity * med * float(self._length_cost(length))
            E.append(e)
            Q.append(np.full(len(c), q))
            C.append(c)
            S.append(sc)
            M.append(np.full(len(c), med))
        if not E:
            return None
        return tuple(np.concatenate(x) for x in (E, Q, C, S, M))

    def _piece(self, s: int, q: int, ending: bool = False) -> WalkPiece:
        """The piece s..q, played: on the walk's timeline (the first from its song's first beat with
        a lead-in; an `ending` at the level it starts at, not lifting its fade)."""
        w, cp, emb, o = self.walker, self.walker.corpus, self.walker.emb, self.options
        if self.lead_in >= 0:
            s, self.lead_in = min(s, self.lead_in), -1
        rows = np.arange(s, q + 1)
        self.played[rows] = True
        self.history = (self.history + rows.tolist())[-HISTORY:]
        self._count_states(rows)
        self.positions = (self.positions + [cp.X[rows].mean(axis=0)])[-4:]
        at, start = self.time, float(emb.times[s])
        length = float(emb.times[q] + emb.durations[q]) - start
        audible = rows[cp.audible[rows]]
        if ending:
            audible = audible[:REF_BEATS]
        gain = float(np.clip(self.ref_loudness - w.loud[audible].mean(), *GAIN_LIMITS)) if len(audible) else 0.0
        source = 0.0
        if o.tempo == "stretch":                      # to the common beat, the ratio folded
            r = fold(self.beat * len(rows) / length)
            if abs(r - 1) > 1e-3:
                source, length = length, length * r
        piece = WalkPiece(at, length, int(cp.owner[s]), start, gain, self.next_score, self.next_score,
                          source_length=source, row=int(s), beats=len(rows))
        self.time += length
        return piece

    def play_to(self, q: int) -> WalkPiece:
        """The next piece, played to row q (its song's), with no jump after it: the walk ends there
        (a song walk's intro, resumed from)."""
        piece = self._piece(self.next_row, q)
        self.plan.extend([piece])
        self.next_row = -1
        return piece

    def _jump(self, c: int, score: float) -> None:
        """The next piece starts at row c (a jump of that score); a goal landed in is reached."""
        self.next_row, self.next_score = int(c), float(score)
        self.recent.append(int(self.walker.corpus.song[c]))
        if self.goals and self._in_goal(c):
            self._reach()

    def _song_end(self, s: int) -> int:
        """The last beat of s's song, silent ones included (a beat already played stops it)."""
        cp = self.walker.corpus
        r = s
        while r + 1 < cp.end[s] and not self.played[r + 1]:
            r += 1
        return r

    def _ending_time(self, now: float) -> None:
        """From the ending's time on, it is the journey's last goal."""
        if self._ending_due is None or now < self._ending_due:
            return
        self._ending_due = None
        self.goals.append(np.unique(np.asarray(self.ending.rows, int)))
        self.journey = True
        self._ending_goal = True

    def _in_goal(self, row: int) -> bool:
        g = self.goals[0]
        i = np.searchsorted(g, row)
        return bool(i < len(g) and g[i] == row)

    def _reach(self) -> None:
        self.goals.pop(0)
        self.reached += 1
        self._route = []
        if not self.goals and self._ending_due is None:
            self._arriving = True
            self._final = self._ending_goal

    # --- steering -----------------------------------------------------------------------------

    def _steer(self, s: int, q: int, c: np.ndarray, sc: np.ndarray) -> np.ndarray:
        """Scores with momentum, anchor, palette, key, bar, quiet landings and singers added: each a cost from
        0 to 1 times its strength (the anchor's two), in units of the cut's typical candidate score."""
        o = self.options
        keys = self.walker.keys() if o.key > 0 else None
        bars = self.walker.bars() if o.bar > 0 else None
        singers = self.walker.singers() if o.singers > 0 else None
        if not len(c) or (o.momentum <= 0 and o.anchor <= 0 and o.palette <= 0 and o.quiet <= 0
                          and keys is None and bars is None and singers is None):
            return sc
        cp, X = self.walker.corpus, self.walker.corpus.X
        ahead = np.minimum(c[:, None] + np.arange(4), cp.end[c][:, None] - 1)
        where = X[ahead].mean(axis=1)                 # where each candidate goes (its next beats)
        cost = np.zeros(len(c))
        if o.momentum > 0 and self.positions:           # heading: from the piece before to this one
            here = X[s:q + 1].mean(axis=0)
            heading = here - self.positions[-1]
            step = where - here
            n = np.linalg.norm(heading) * np.linalg.norm(step, axis=1)
            cos = np.where(n > 1e-9, step @ heading / np.maximum(n, 1e-9), 0.0)
            cost += o.momentum * (1 - cos) / 2
        if o.anchor > 0:
            d = self._anchor_distance(where)
            cost += o.anchor * np.clip(d / self._anchor_scale, 0.0, 2.0) / 2
            cost += o.anchor * self._tether()[self.walker.journey_map(o).region[c]]
        if o.palette > 0:
            cost += o.palette * self._palette_cost(c)
        if keys is not None:
            cost += o.key * self._key_cost(s, c, keys)
        if bars is not None:
            cost += o.bar * B.broken(*bars, q, c)
        if o.quiet > 0:
            cost += o.quiet * self._quiet_cost(c)
        if singers is not None:
            cost += o.singers * V.cost(singers, q, c, V.unsung(o.piece))
        return sc + float(np.median(sc)) * cost

    def _key_cost(self, s: int, c: np.ndarray, keys) -> np.ndarray:
        """0–1 per candidate: half of its steps beyond one from the key the piece from s held (up to
        `KEY_STEPS`, as a share of them) times the landing's clarity, plus half of how far short of a
        shortest piece its key holds."""
        places, clarity, hold = keys
        shortest = self._beats_in(s, PIECE_WINDOW[0] * self.options.piece)
        away = np.minimum(np.maximum(K.steps(places[s], places[c]) - 1, 0), KEY_STEPS) / KEY_STEPS * clarity[c]
        short = np.maximum(shortest - hold[c].astype(np.int64), 0) / shortest
        return 0.5 * (away + short)

    def _beats_in(self, s: int, seconds: float) -> int:
        """Beats of s's song from s in a piece of `seconds` (at least one)."""
        emb, end = self.walker.emb, int(self.walker.corpus.end[s])
        t = emb.times[s:end] + emb.durations[s:end] - emb.times[s]
        return max(1, int(np.searchsorted(t, seconds, side="right")))

    def _quiet_cost(self, c: np.ndarray) -> np.ndarray:
        """0–1 per candidate: how far its next beats (`QUIET_AHEAD`, in its song) are under the
        start's loudness beyond `QUIET_DB`, as a share of `QUIET_SPAN`."""
        cp = self.walker.corpus
        ahead = np.minimum(c[:, None] + np.arange(QUIET_AHEAD), cp.end[c][:, None] - 1)
        under = self.ref_loudness - self.walker.loud[ahead].mean(axis=1)
        return np.clip((under - QUIET_DB) / QUIET_SPAN, 0.0, 1.0)

    def _count_states(self, rows: np.ndarray) -> None:
        if not len(self.state_counts):
            return
        st = self.walker.emb.states[rows]
        st = st[st >= 0]                                # silent beats have no state
        self.state_counts += np.bincount(st, minlength=len(self.state_counts))[:len(self.state_counts)]

    def _palette_cost(self, c: np.ndarray) -> np.ndarray:
        """0–1 per candidate: the share of its next beats (audible, in its song) in sound states the
        walk has not played, once it has played the palette's size of them (before: that times
        `palette_early`, 0 in a walk)."""
        used = self.state_counts > 0
        weight = 1.0
        if used.sum() < self.walker.palette_size(self.options):
            weight = self.palette_early
            if weight <= 0:
                return np.zeros(len(c))
        cp, states = self.walker.corpus, self.walker.emb.states
        ahead = c[:, None] + np.arange(PALETTE_AHEAD)
        inside = ahead < cp.end[c][:, None]
        ahead = np.minimum(ahead, cp.end[c][:, None] - 1)
        st = states[ahead]
        known = inside & (st >= 0)
        new = known & ~used[np.maximum(st, 0)]
        return weight * new.sum(axis=1) / np.maximum(known.sum(axis=1), 1)

    def _tether(self) -> np.ndarray:
        """Per region of the map, 0–1: how much harder than usual it is to get back to the anchor
        from there (its best worst junction back, `WalkMap.reach`); the anchor keeps the walk away
        from places it could not come back from smoothly."""
        if self._tether_cost is None:
            back = self.walker.journey_map(self.options).reach(self.anchor_rows)
            self._tether_cost = np.clip((back - np.median(back)) / TETHER_SPAN, 0.0, 1.0)
        return self._tether_cost

    def _anchor_distance(self, points: np.ndarray) -> np.ndarray:
        X = self.walker.corpus.X
        A = X[self.anchor_rows]
        if not self._anchor_scale:                     # a typical beat's distance to the anchor
            idx = np.linspace(0, len(X) - 1, 512).astype(int)
            self._anchor_scale = float(np.median(self._min_dist(X[idx], A))) or 1.0
        return self._min_dist(points, A)

    @staticmethod
    def _min_dist(P: np.ndarray, A: np.ndarray) -> np.ndarray:
        d2 = (P * P).sum(1)[:, None] - 2 * P @ A.T + (A * A).sum(1)[None]
        return np.sqrt(np.maximum(d2.min(axis=1), 0.0))

    # --- journeys -----------------------------------------------------------------------------

    def _find_route(self, first_cut: int | None = None, avoid: Iterable[int] = ()) -> list[tuple[int, int, float]]:
        """Jumps from `next_row` (or after the cut `first_cut` of the piece just played) to the
        next goal, with the walk's own pieces, guided by the space's map (`WalkMap.reach`): at each
        step the routes most promising by their worst junction so far and the map's best from where
        they land go on, `BEAM` of them, each to its `BRANCH` best songs; the jump into the goal is
        tried where the map knows a good one, waiting for its moment (up to the windows a piece may
        carry on into). A route costs its worst junction plus `TIME_COST` per second it takes;
        among the best `variety` one is picked. Empty if there is no way."""
        w, cp, emb, o = self.walker, self.walker.corpus, self.walker.emb, self.options
        goal = self.goals[0]
        m = w.journey_map(o)
        h = m.reach(goal)
        region = m.region
        goal_songs = np.unique(cp.song[goal])
        targets = goal[cp.audible[goal] & ~self.played[goal]]
        avoid_rows = np.array(sorted(int(r) for r in avoid), int)

        def took(s, q):
            return float(emb.times[q] + emb.durations[q] - emb.times[s])

        def key(r):
            return max(r.worst, float(h[region[r.s]])) + TIME_COST * r.time

        fixed = first_cut is not None
        s0 = self.plan.pieces[-1].row if fixed and self.plan.pieces else self.next_row
        routes = [_Route(0.0, [], s0, [], list(self.recent), list(self.history), 0.0)]
        done: list[tuple[float, float, list]] = []      # (cost, worst, jumps)
        last_best, since = np.inf, 0.0
        for depth in range(MAX_JUMPS):
            first = depth == 0
            plans = []                                   # per route: (cuts out, cuts into the goal)
            into, owner, exclude = [], [], []
            for k, r in enumerate(routes):
                played = self.played.copy()
                if r.extra:
                    played[r.extra] = True
                base = r.history[-HISTORY:]
                if first and fixed:
                    out = [(first_cut, base)]
                    wait = out
                else:
                    end = self._run_end(r.s, played)
                    out = [(int(q), base + list(range(r.s, int(q) + 1))) for q in self._cuts(r.s, end)[0]]
                    wait = [(int(q), base + list(range(r.s, int(q) + 1)))
                            for q in self._cuts(r.s, end, INTO_WINDOWS)[0]]
                    if len(out) > BRIDGE_CUTS:           # bridges from a few cuts of the window
                        out = [out[i] for i in np.linspace(0, len(out) - 1, BRIDGE_CUTS).astype(int)]
                ex = np.concatenate([np.asarray(r.extra, int), avoid_rows]) if first else np.asarray(r.extra, int)
                ex = np.isin(targets, ex) if len(ex) else None
                for c in wait:
                    into.append(c)
                    owner.append(k)
                    exclude.append(ex)
                plans.append((played, out))
            # Into the goal: every cut of every route at once, exactly.
            best_c, best_s = w.jumps_into_many(into, targets, o, exclude)
            for k, r in enumerate(routes):
                mine = [i for i, own in enumerate(owner) if own == k and best_c[i] >= 0]
                if not mine:
                    continue
                i = min(mine, key=lambda j: best_s[j] + TIME_COST * took(r.s, into[j][0]))
                q = into[i][0]
                worst = max(r.worst, float(best_s[i]))
                time = r.time + (0.0 if first and fixed else took(r.s, q))
                done.append((worst + TIME_COST * time, worst, r.hops + [(q, int(best_c[i]), float(best_s[i]))]))
            best_done = min((d[0] for d in done), default=np.inf)
            now = min(r.time for r in routes)
            if best_done < last_best - 1e-9:
                last_best, since = best_done, now
            elif now - since > STALL_SECONDS:            # no better route for a while: enough
                break
            # Through other songs.
            grown: list[_Route] = []
            for r, (played, out) in zip(routes, plans):
                song_ok = self._song_ok(int(cp.song[r.s]), r.recent)
                song_ok[goal_songs] = False
                best: dict[int, tuple[float, float, int, int]] = {}
                for (q, _hist), (c, sc) in zip(out, w.jumps(out, o, song_ok, played)):
                    for x, v in zip(c.tolist(), sc.tolist()):
                        if first and x in avoid:
                            continue
                        f = max(r.worst, v, float(h[region[x]]))
                        song = int(cp.song[x])
                        if song not in best or f < best[song][0]:
                            best[song] = (f, v, q, x)
                for _f, v, q, x in sorted(best.values())[:BRANCH]:
                    rows = [] if first and fixed else list(range(r.s, q + 1))
                    g = _Route(max(r.worst, v), r.hops + [(q, x, v)], x, r.extra + rows,
                               r.recent + [int(cp.song[x])], (r.history + rows)[-HISTORY:],
                               r.time + (took(r.s, q) if rows else 0.0))
                    if key(g) < best_done:
                        grown.append(g)
            grown.sort(key=key)
            routes = grown[:BEAM]
            if not routes:
                break
        if not done:
            return []
        costs = np.array([d[0] for d in done])
        return done[pick(costs, o.variety, self.rng, TEMPERATURE * float(np.median(costs)))][2]


def song_rows(emb, track_id: int) -> np.ndarray:
    """A song's audible beats (rows): a journey's goal (anywhere in it), or an anchor."""
    sl = emb.rows(track_id)
    r = np.arange(sl.start, sl.stop)
    return r[~np.asarray(emb.silent, bool)[r]]


def song_end_rows(emb, track_id: int, beats: int = ENDING_BEATS) -> np.ndarray:
    """A song's last audible beats: an ending's goal."""
    return song_rows(emb, track_id)[-beats:]


def rows_near(emb, row: int, beats: int = WAYPOINT_BEATS) -> np.ndarray:
    """The audible beats of a song around one of them: a waypoint's goal."""
    sl = emb.rows(int(emb.segment_owner(np.array([row]))[0]))
    r = np.arange(max(sl.start, row - beats), min(sl.stop, row + beats + 1))
    return r[~np.asarray(emb.silent, bool)[r]]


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
    song, `song_data`)."""
    return {
        "441hz": "walk", "version": RECIPE_VERSION, "space": space, "pool": pool,
        "options": dataclasses.asdict(options),
        "pieces": [{**song_data(p.track_id, tracks), **piece_data(p)} for p in plan.pieces],
    }


def song_data(track_id: int, tracks: Mapping[int, object]) -> dict:
    """A song as JSON-ready data, by which `finder` finds it again: after the library was made anew, and on another computer."""
    t = tracks.get(track_id)
    return {"track_id": track_id, "path": getattr(t, "path", ""), "sound": getattr(t, "sound", None) or "",
            "label": getattr(t, "label", f"#{track_id}")}


def piece_data(p: Piece) -> dict:
    """A piece as JSON-ready data (its song apart): where it plays from, how, its junction; a song
    walk's part and a fade-out when it has them."""
    d = {"start": p.start, "length": p.length, "source_length": p.source_length, "gain_db": p.gain_db,
         "junction": p.distance, "beats": getattr(p, "beats", 0)}
    if getattr(p, "part", ""):
        d["part"] = p.part
    if p.fade != (0.0, 0.0):
        d["fade"] = list(p.fade)
    return d


def recipe_options(data: dict) -> WalkOptions:
    """A recipe's options (unknown ones ignored, missing ones the defaults). A version 1 recipe's
    (pieces in beats, jumps on the space's coordinates with a groove share) are converted for
    planning on: jumps judged on *Present*, pieces of its pieces' median length, the bar and quiet landings off
    (as it was made), its threshold dropped (`recipe_notes`); its pieces stay as they are."""
    if data.get("441hz") != "walk":
        raise ValueError("not a walk recipe")
    names = {f.name for f in dataclasses.fields(WalkOptions)}
    raw = dict(data.get("options") or {})
    given = {k: v for k, v in raw.items() if k in names}
    if _version(data) < 2:
        given.update(piece=old_piece(raw, data.get("pieces") or []), bar=0.0, quiet=0.0, weights=(),
                     plan_ahead=0)
    if "weights" in given:
        given["weights"] = as_weights((str(b), float(w)) for b, w in given["weights"])
    if "mix_more" in given:
        given["mix_more"] = tuple(Added(one["key"], tuple(one["players"]), one["role"], one["beside"]) for one in given["mix_more"])
    return WalkOptions(**given)


def recipe_notes(data: dict) -> list[str]:
    """What converting a recipe's options left out (`recipe_options`)."""
    raw = dict(data.get("options") or {})
    if _version(data) < 2 and float(raw.get("threshold", 0) or 0) > 0:
        return [f"its threshold ({float(raw['threshold']):.0%}) is not used any more: pieces now end where "
                "they join best within their length"]
    return []


def _version(data: dict) -> int:
    try:
        return int(data.get("version", 1))
    except (TypeError, ValueError):
        return 1


def old_piece(raw: dict, pieces: list) -> float:
    """A version 1 recipe's piece length (s): its pieces' median; without them, from its beats
    (`OLD_BEAT` a beat: every N beats, or the geometric mean of its shortest and longest)."""
    lengths = [float(p.get("length", 0) or 0) for p in pieces if isinstance(p, dict)]
    lengths = [x for x in lengths if x > 0]
    if lengths:
        return round(float(np.median(lengths)), 2)
    if raw.get("pieces") == "fixed":
        beats = max(1, int(raw.get("every", 4) or 4))
    else:
        lo, hi = max(1, int(raw.get("min_piece", 4) or 4)), max(1, int(raw.get("max_piece", 16) or 16))
        beats = (lo * max(lo, hi)) ** 0.5
    return round(beats * OLD_BEAT, 2)


def from_recipe(data: dict, emb, tracks: Mapping[int, object]) -> tuple[list[WalkPiece], list[str]]:
    """A recipe's pieces in a space: songs found by id (if the path agrees) or by path, rows
    found again in the space; and the labels of the pieces' songs that are missing (not in the
    library or not in the space: those pieces are left out)."""
    recipe_options(data)
    return pieces_from_data(data.get("pieces", []), emb, tracks)


def finder(tracks: Mapping[int, object]) -> Callable[[dict], int]:
    """Finds a recipe's song (`song_data`): by its sound, or else by its id if the path agrees, or by its path; −1 if it is not
    there."""
    by_path = {str(Path(getattr(t, "path", ""))): tid for tid, t in tracks.items()}
    by_sound = {sound: tid for tid, t in tracks.items() if (sound := getattr(t, "sound", None))}

    def find(d: dict) -> int:
        if d.get("sound") in by_sound:
            return by_sound[d["sound"]]
        tid, path = int(d.get("track_id", -1)), str(Path(d.get("path", "")))
        t = tracks.get(tid)
        if t is None or (path and str(Path(getattr(t, "path", ""))) != path):
            return by_path.get(path, -1)
        return tid
    return find


def pieces_from_data(items: Iterable[dict], emb, tracks: Mapping[int, object]) -> tuple[list[WalkPiece], list[str]]:
    """Pieces from `to_recipe`'s data, as `from_recipe`."""
    find = finder(tracks)
    pieces: list[WalkPiece] = []
    missing: list[str] = []
    at = 0.0
    for d in items:
        tid = find(d)
        if tid < 0 or tid not in emb:
            label = d.get("label", str(Path(d.get("path", ""))))
            if label not in missing:
                missing.append(label)
            continue
        start, length = float(d["start"]), float(d["length"])
        junction = float(d.get("junction", 0.0))
        pieces.append(WalkPiece(at, length, tid, start, float(d.get("gain_db", 0.0)), junction, junction,
                                source_length=float(d.get("source_length", 0.0)),
                                fade=tuple(float(v) for v in d.get("fade", (0.0, 0.0)))[:2],
                                row=emb.segment_at(tid, start + 1e-6), beats=int(d.get("beats", 1)) or 1,
                                part=str(d.get("part", ""))))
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
