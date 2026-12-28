"""The search for a route of a walk to its goal (`Walk._find_route`), in a small made-up world: some songs of a beat a second, and a table
that says what each jump costs. What it finds is compared with a search of every route there is."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import hz441.walk as walk
from hz441.walk import Walk, WalkOptions

BEATS = 12              # of each song
PIECE = 4.0             # s; so a piece lasts 2 to 6 of them, and up to 14 before the goal


class World:
    """`cost[q, x]` of the jump after beat q to beat x (inf: it is not offered). The goal is the last song."""

    def __init__(self, songs, cost, **options):
        n = songs * BEATS
        self.n_songs, self.cost = songs, cost
        self.song = np.repeat(np.arange(songs), BEATS)
        self.end = (self.song + 1) * BEATS
        self.audible = np.ones(n, bool)
        self.corpus = self
        self.emb = SimpleNamespace(times=np.tile(np.arange(BEATS, dtype=float), songs), durations=np.ones(n))
        self.meta = [(str(s), str(s)) for s in range(songs)]
        self.options = WalkOptions(piece=PIECE, variety=1, no_repeat=100, other_songs=True, **options)
        self.goal = np.flatnonzero(self.song == songs - 1)
        self.region = np.arange(n)
        self.asked, self.asked_into = [], []            # (beat, beats heard before) of each jump asked for, to other songs and into the goal
        self.barred = {}                                # {beat: the beats played before the jump from it}

    def keys(self):
        return None

    def journey_map(self, _options):
        return self

    def reach(self, _goal):
        """What the map promises from each beat: the worst jump of the best way on, whatever was heard before."""
        best = np.full(len(self.region), np.inf)
        into = self.song == self.n_songs - 1
        while True:
            old = best.copy()
            for s in np.flatnonzero(~into):
                for reach, end in ((walk.INTO_WINDOWS, into), (1, ~into)):
                    q = np.arange(s, self.end[s])
                    q = q[(q - s >= 1) & (q - s + 1 <= 2 + 4 * reach)] if self.end[s] - s >= 2 else q
                    on = np.where(into, 0.0, best)
                    if len(q):
                        best[s] = min(best[s], np.maximum(self.cost[q], on)[:, end].min())
            if np.array_equal(best, old):
                return best

    def jumps(self, cuts, _options, song_ok, played, k=None):
        self.asked += cuts
        out = []
        for q, _ in cuts:
            self.barred[q] = set(np.flatnonzero(played).tolist())
            x = np.flatnonzero(np.isfinite(self.cost[q]) & song_ok[self.song] & ~played)
            out.append((x, self.cost[q, x]))
        return out

    def jumps_into_many(self, cuts, rows, _options, exclude=None):
        self.asked_into += cuts
        c = np.array([self.cost[q, rows] for q, _ in cuts])
        for i, ex in enumerate(exclude):
            if ex is not None:
                c[i, ex] = np.inf
        best = c.argmin(axis=1)
        score = c[np.arange(len(cuts)), best]
        return np.where(np.isfinite(score), rows[best], -1), score

    def walk(self, start=0, played=()):
        w = Walk.__new__(Walk)
        w.walker, w.options, w.goals, w.next_row = self, self.options, [self.goal], start
        w.played = np.zeros(len(self.song), bool)
        w.played[list(played)] = True
        w.recent, w.history = [int(self.song[start])], []
        w.plan = SimpleNamespace(pieces=[])
        w.rng = np.random.default_rng(0)
        return w

    # --- every route there is ---

    def every(self, start, first_cut=None, avoid=(), played=()):
        """(cost, worst jump, jumps) of each route."""
        def go(s, visited, hops, worst, time):
            first = not hops
            for into_goal in (True, False):
                if first and first_cut is not None:
                    cuts = [first_cut]
                else:
                    longest = 2 + (4 * (walk.INTO_WINDOWS if into_goal else 1))
                    last = next((r - 1 for r in range(s + 1, self.end[s]) if r in played), self.end[s] - 1)
                    cuts = [q for q in range(s, last + 1) if 2 <= q - s + 1 <= longest] or [last]
                for q in cuts:
                    t = time + (0 if first and first_cut is not None else q - s + 1)
                    for x in np.flatnonzero(np.isfinite(self.cost[q])):
                        song = int(self.song[x])
                        if (song == self.n_songs - 1) != into_goal or song in visited or x in played or first and x in avoid:
                            continue
                        jumps, w = hops + [(q, int(x))], max(worst, self.cost[q, x])
                        if into_goal:
                            yield w + walk.TIME_COST * t, w, jumps
                        else:
                            yield from go(int(x), visited | {song}, jumps, w, t)

        return list(go(start, {int(self.song[start])}, [], 0.0, 0))


def random_world(seed, songs=5, offered=0.06, **options):
    """Costs in steps of 0.1, more than the time of any route can make up for."""
    rng = np.random.default_rng(seed)
    n = songs * BEATS
    cost = np.where(rng.random((n, n)) < offered, rng.integers(1, 10, (n, n)) / 10, np.inf)
    return World(songs, cost, **options)


def table(songs, *jumps):
    """A world with only these jumps, (beat, beat, cost); beats as (song, beat)."""
    cost = np.full((songs * BEATS, songs * BEATS), np.inf)
    for (s, q), (t, x), c in jumps:
        cost[s * BEATS + q, t * BEATS + x] = c
    return World(songs, cost)


def row(song, beat):
    return song * BEATS + beat


def hops(route):
    return [(q, x) for q, x, _ in route]


# --- against every route ----------------------------------------------------------------------------------

# The search keeps one landing for each song and route, the one that promises most; that its way leads through a song already heard, the map
# does not know. So a better route may be missed; of these worlds, in one.
MISSED = {(2, 4)}


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("first_cut", [None, 4])
def test_no_route_is_better(seed, first_cut):
    world = random_world(seed)
    avoid = {row(s, 0) for s in range(5)} if seed % 2 else set()
    played = set(range(row(2, 6), row(2, 9))) if seed % 3 else set()
    every = world.every(0, first_cut, avoid, played)
    found = world.walk(0, played)._find_route(first_cut, avoid)
    if not every:
        assert found == []
        return
    known = {tuple(jumps): (cost, worst) for cost, worst, jumps in every}
    assert tuple(hops(found)) in known                                                  # one that there is
    best = min(w for _, w, _ in every)
    assert (known[tuple(hops(found))][1] > best + 1e-6) == ((seed, first_cut) in MISSED)    # and none has a better worst jump
    assert all(score == world.cost[q, x] for q, x, score in found)


def test_there_are_routes_to_compare():
    """The made-up worlds have some with a way through other songs, some with a direct one, and some with none."""
    best = [min(e)[2] if (e := random_world(seed).every(0)) else [] for seed in range(12)]
    assert {1, 2} <= {min(len(b), 2) for b in best}


# --- one thing at a time ------------------------------------------------------------------------------------

def test_the_worst_jump_counts_not_their_sum():
    world = table(4, ((0, 3), (3, 0), 0.6), ((0, 3), (1, 0), 0.5), ((1, 3), (2, 0), 0.5), ((2, 3), (3, 0), 0.5))
    assert hops(world.walk()._find_route()) == [(row(0, 3), row(1, 0)), (row(1, 3), row(2, 0)), (row(2, 3), row(3, 0))]


def test_of_jumps_as_good_the_soonest():
    world = table(2, *(((0, q), (1, 0), 0.5) for q in (3, 5, 8)))
    assert hops(world.walk()._find_route()) == [(row(0, 3), row(1, 0))]


def test_a_better_moment_is_waited_for_but_not_for_long():
    """A second costs `TIME_COST`: 5 s are worth 0.0055."""
    def cut(gain):
        world = table(2, ((0, 3), (1, 0), 0.5), ((0, 8), (1, 0), 0.5 - gain))
        return hops(world.walk()._find_route())[0][0]

    assert cut(6 * walk.TIME_COST) == row(0, 8) and cut(4 * walk.TIME_COST) == row(0, 3)


def test_routes_as_good_the_shortest():
    """Through another song only if it is worth the time, all of it: three pieces of 4 s against one."""
    def through(gain):
        c = 0.5 - gain
        world = table(4, ((0, 3), (3, 0), 0.5), ((0, 3), (1, 0), c), ((1, 3), (2, 0), c), ((2, 3), (3, 0), c))
        return len(world.walk()._find_route())

    assert through(9 * walk.TIME_COST) == 3 and through(7 * walk.TIME_COST) == 1


def test_a_piece_waits_longer_only_before_the_goal():
    late = table(3, ((0, 10), (2, 0), 0.1))
    assert hops(late.walk()._find_route()) == [(row(0, 10), row(2, 0))]
    assert table(3, ((0, 10), (1, 0), 0.1), ((1, 3), (2, 0), 0.1)).walk()._find_route() == []


def test_of_many_ends_of_a_piece_some_are_tried_from_the_first_to_the_last():
    world = table(3)
    world.options = WalkOptions(piece=8.0, variety=1, other_songs=True)          # 4 to 12 beats
    world.walk()._find_route()
    tried = [q for q, _ in world.asked[-walk.BRIDGE_CUTS:]]                      # (for the jumps to other songs, after those into the goal)
    assert len(set(tried)) == walk.BRIDGE_CUTS and (tried[0], tried[-1]) == (row(0, 3), row(0, 11))


def test_after_a_piece_that_is_played_already():
    """`first_cut`: the jump is from there, whatever its length; what it lasted costs nothing. Its landings to avoid count only once."""
    world = table(3, ((0, 0), (2, 0), 0.5), ((0, 0), (1, 0), 0.2), ((1, 3), (2, 0), 0.2), ((0, 3), (2, 0), 0.1))
    assert hops(world.walk()._find_route(0)) == [(0, row(1, 0)), (row(1, 3), row(2, 0))]
    assert hops(world.walk()._find_route(0, avoid=[row(1, 0)])) == [(0, row(2, 0))]
    assert hops(world.walk()._find_route(0, avoid=[row(2, 0)])) == [(0, row(1, 0)), (row(1, 3), row(2, 0))]
    assert world.walk()._find_route(0, avoid=[row(1, 0), row(2, 0)]) == []


def test_songs_heard_on_the_way_are_not_heard_again():
    """Song 1 leads to the goal only from its first half, to which song 2 would have to lead back."""
    world = table(4, ((0, 3), (1, 6), 0.1), ((1, 9), (2, 0), 0.1), ((2, 3), (1, 0), 0.1), ((1, 3), (3, 0), 0.1))
    assert world.walk()._find_route() == []


def test_the_look_back_hears_what_was_played():
    """Each jump is judged by the beats heard before it, across the jumps."""
    world = table(3, ((0, 3), (1, 5), 0.1), ((1, 8), (2, 0), 0.1))
    w = world.walk()
    w.history = [30, 31]
    w._find_route()
    for asked in (world.asked, world.asked_into):
        heard = {q: h for q, h in asked}
        assert heard[row(0, 3)] == [30, 31, 0, 1, 2, 3]
        assert heard[row(1, 8)] == [30, 31, 0, 1, 2, 3, *range(row(1, 5), row(1, 8) + 1)]
    assert world.barred[row(0, 3)] == set() and world.barred[row(1, 8)] == {0, 1, 2, 3}         # nor is it played again


def test_the_time_of_every_piece_counts():
    """The last one's too: 12 s to the goal against 2 + 2 through another song."""
    world = table(3, ((0, 11), (2, 0), 0.5), ((0, 1), (1, 0), 0.5), ((1, 1), (2, 0), 0.5))
    assert len(world.walk()._find_route()) == 2


@pytest.mark.parametrize("gain, jumps", [(5, 2), (3, 1)])
def test_the_time_of_the_piece_that_was_played_does_not(gain, jumps):
    """After a piece of 10 s, a way that takes 4 s more is worth it for the cost of more than 4 s."""
    c = 0.5 - gain * walk.TIME_COST
    world = table(3, ((0, 9), (2, 0), 0.5), ((0, 9), (1, 0), c), ((1, 3), (2, 0), c))
    assert len(world.walk()._find_route(9)) == jumps


def test_a_walk_goes_on_from_the_piece_played_last():
    """Which is of song 1, whatever was to be next: it is that song that is not jumped to."""
    world = table(3, ((1, 3), (1, 8), 0.1), ((1, 10), (2, 0), 0.1), ((1, 3), (0, 0), 0.4), ((0, 3), (2, 0), 0.4))
    w = world.walk()
    w.recent, w.plan.pieces = [], [SimpleNamespace(row=row(1, 0))]
    assert hops(w._find_route(row(1, 3))) == [(row(1, 3), row(0, 0)), (row(0, 3), row(2, 0))]


def test_the_goal_is_heard_once():
    """Beats of the goal played before are no goal."""
    world = table(2, ((0, 3), (1, 0), 0.1), ((0, 3), (1, 4), 0.3))
    assert hops(world.walk()._find_route()) == [(row(0, 3), row(1, 0))]
    assert hops(world.walk(played=[row(1, 0)])._find_route()) == [(row(0, 3), row(1, 4))]


def test_variety_takes_others_that_are_nearly_as_good():
    world = table(2, *(((0, q), (1, 0), 0.5) for q in (2, 3, 4)))
    world.options = WalkOptions(piece=PIECE, variety=3, no_repeat=100, other_songs=True)
    assert world.walk()._find_route()                          # (one route for each piece: the best of its cuts)
    many = table(5, *itertools.chain(*((((0, 3), (s, 0), 0.4), ((s, 3), (4, 0), 0.4)) for s in (1, 2, 3))))
    many.options = world.options
    w = many.walk()
    assert len({hops(w._find_route())[0][1] for _ in range(40)}) > 1
