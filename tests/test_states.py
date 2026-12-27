"""Sound states: given to beats that come later, and carried over when a space is fitted again."""

import dataclasses

import numpy as np
import pytest

from hz441.embedding.model import Embedding
from hz441.embedding.states import assign_states, can_assign, carry_states, fit_states

SPOTS = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10], [40, 40, 40]], np.float32)      # sounds far from each other
METHODS = ("kmeans", "gmm", "hmm")


def space(songs: dict[int, list[int]], beats: int = 60, seed: int = 0, spread: float = 0.5, turn=None) -> Embedding:
    """Songs that stay for `beats` beats at each of their spots, and end with a silent one."""
    coords, silent, offsets = [], [], [0]
    for t, spots in songs.items():
        noise = np.random.default_rng([seed, t]).normal(0, spread, (beats * len(spots), 3))
        coords += [np.repeat(SPOTS[spots], beats, axis=0) + noise, np.zeros((1, 3))]
        silent += [False] * (beats * len(spots)) + [True]
        offsets.append(len(silent))
    x, n = np.vstack(coords).astype(np.float32), len(silent)
    if turn is not None:
        x = (x @ turn).astype(np.float32)
    return Embedding(name="x", measures=("timbre",), coords=x, track_ids=np.array(list(songs), np.int64), offsets=np.array(offsets),
                     times=np.arange(n, dtype=np.float32), durations=np.ones(n, np.float32), explained_variance_ratio=np.ones(3, np.float32),
                     silent=np.array(silent), composition=np.ones((3, 1)), scalar_corr=np.zeros((3, 1)))


def spots_of(emb: Embedding, states=None) -> dict[int, set[int]]:
    """Which spots each state's beats lie at."""
    near = ((emb.coords[:, None] - SPOTS[None]) ** 2).sum(2).argmin(1)
    states = emb.states if states is None else states
    return {int(s): set(near[states == s].tolist()) for s in np.unique(states[states >= 0])}


TURN = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32)       # another fit may lay the axes otherwise
SONGS = {1: [0, 1, 0], 2: [0, 2], 3: [1, 3, 0]}


class TestFitting:
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("most", [[0, 1, 2, 3], [3, 0, 2, 1], [2, 3, 1, 0]])
    def test_numbered_by_how_common_they_are(self, method, most):
        """`most`: the spots, the one with the most beats first."""
        emb = fit_states(space({i: most[:4 - i] for i in range(4)}), 4, method)
        assert spots_of(emb) == {s: {spot} for s, spot in enumerate(most)}
        assert np.allclose(emb.state_centers, SPOTS[most], atol=0.3) and (emb.states[emb.silent] == -1).all()

    @pytest.mark.parametrize("method", METHODS)
    def test_what_the_mixtures_keep(self, method):
        emb = fit_states(space(SONGS), 4, method)
        mixture = method != "kmeans"
        assert (emb.state_weights is not None) == (emb.state_covariances is not None) == (emb.state_confidence is not None) == mixture
        assert (emb.state_transitions is not None) == (method == "hmm") and can_assign(emb) and emb.state_centers.dtype == np.float32
        if mixture:
            assert np.argmax(emb.state_weights) == 0 and emb.state_covariances.shape == (4, 3, 3)       # in the order of the states

    def test_from_a_mixture_to_centres(self):
        emb = fit_states(fit_states(space(SONGS), 4, "hmm"), 4, "kmeans")
        assert emb.state_weights is emb.state_covariances is emb.state_confidence is emb.state_transitions is None


class TestGivenToOtherBeats:
    @pytest.mark.parametrize("method", METHODS)
    def test_the_same_beats_get_the_same(self, method):
        fitted = fit_states(space(SONGS, spread=4.0), 6, method)            # (sounds that run into each other)
        again = space(SONGS, spread=4.0)
        assign_states(fitted, again)
        assert np.array_equal(again.states, fitted.states) and np.array_equal(again.state_centers, fitted.state_centers)
        if method != "kmeans":
            assert np.allclose(again.state_confidence, fitted.state_confidence, atol=1e-5)

    @pytest.mark.parametrize("method", METHODS)
    def test_another_song(self, method):
        fitted = fit_states(space(SONGS), 4, method)
        new = space({9: [3, 1]}, seed=5)
        assign_states(fitted, new)
        where = {min(spots): s for s, spots in spots_of(fitted).items()}
        assert new.states[:60].tolist() == [where[3]] * 60 and new.states[60:120].tolist() == [where[1]] * 60 and new.states[120] == -1

    def test_songs_do_not_lean_on_each_other(self):
        """The hidden Markov model starts anew in every song."""
        fitted = fit_states(space(SONGS, spread=4.0), 6, "hmm")
        both, one = space({8: [1], 9: [0]}, 3, 5, spread=4.0), space({9: [0]}, 3, 5, spread=4.0)
        assign_states(fitted, both), assign_states(fitted, one)
        assert np.array_equal(both.track(9), one.coords) and np.array_equal(both.state_confidence[both.rows(9)], one.state_confidence)

    @pytest.mark.parametrize("method", METHODS)
    def test_a_song_of_silence(self, method):
        new = space({9: [3]})
        new.silent[:] = True
        assign_states(fit_states(space(SONGS), 4, method), new)
        assert (new.states == -1).all()

    def test_a_space_without_states(self):
        new = space({9: [3]})
        assign_states(space(SONGS), new)
        assert new.states is None and can_assign(new)

    def test_a_mixture_saved_before_its_shape_was(self):
        old = dataclasses.replace(fit_states(space(SONGS), 4, "gmm"), state_weights=None, state_covariances=None)
        assert not can_assign(old)
        with pytest.raises(ValueError):
            assign_states(old, space({9: [3]}))


class TestCarriedOver:
    @pytest.mark.parametrize("method", METHODS)
    def test_they_keep_their_numbers(self, method):
        old = fit_states(space(SONGS), 4, method)
        old.states = np.where(old.states >= 0, 3 - old.states, -1)          # (any numbers will do)
        old.state_centers = old.state_centers[::-1]
        emb = carry_states(space({**SONGS, 4: [2, 3]}, turn=TURN), old)
        assert np.array_equal(emb.states[:len(old.states)], old.states)                 # though the axes have been turned
        assert spots_of(dataclasses.replace(emb, coords=emb.coords @ TURN.T)) == spots_of(old)
        assert emb.settings["state_model"] == method and emb.settings["n_states"] == emb.n_states == 4 and can_assign(emb)

    def test_songs_that_left_or_were_analysed_again(self):
        old = fit_states(space(SONGS), 4)
        emb = carry_states(space({2: [0, 2], 3: [1, 3]}), old)              # 1 is gone, 3 has other beats than it had
        assert np.array_equal(emb.track_states(2), old.track_states(2)) and set(spots_of(emb)) == {0, 1, 2, 3}

    def test_nothing_new_moves_nothing(self):
        old = fit_states(space(SONGS, spread=4.0), 6)
        emb = carry_states(space(SONGS, spread=4.0), old)
        means = np.stack([emb.coords[old.states == s].mean(0) for s in range(6)])
        assert np.allclose(emb.state_centers, means, atol=1e-4)             # each where its beats are, and not a step more

    @pytest.mark.parametrize("method", ["gmm", "hmm"])
    def test_nothing_new_moves_no_mixture(self, method):
        """Each state has the centre, the share and the shape of its beats; with a new song, it moves by one step."""
        old = fit_states(space(SONGS, spread=4.0), 4, method)
        emb = carry_states(space(SONGS, spread=4.0), old)
        for s in range(4):
            x = emb.coords[old.states == s]
            assert np.allclose(emb.state_centers[s], x.mean(0), atol=1e-4)
            assert np.allclose(emb.state_covariances[s], np.cov(x.T, bias=True) + 1e-4 * np.eye(3), atol=1e-3)
            assert np.isclose(emb.state_weights[s], len(x) / (~emb.silent).sum())
        assert len(set(np.round(emb.state_weights, 3))) > 1
        more = carry_states(space({**SONGS, 9: [2]}, spread=4.0), old)
        moved = np.linalg.norm(more.state_centers - emb.state_centers, axis=1)
        assert moved.min() > 1e-3 and moved.max() < 3

    def test_when_they_stop_moving(self, monkeypatch):
        """When a step brings the new songs less than a hundredth nearer, however much it does for the others."""
        from hz441.embedding import states

        ran = []
        monkeypatch.setattr(states, "_centers_of", lambda *a, real=states._centers_of: ran.append(1) or real(*a))

        def steps(new) -> int:
            ran.clear()
            states._move(x, centers, new)
            return len(ran) - 1                         # (the last one is not taken)

        x = np.random.default_rng(0).normal(0, 1, (6000, 6)).astype(np.float32)
        centers, new = x[:12].copy(), np.arange(len(x)) >= 5000
        x[new] = centers[0] + 0.01 * x[new]             # these have a centre already
        assert steps(new) == 0 and 3 <= steps(~new) < states.MAX_STEPS

    def test_new_songs_draw_the_states(self):
        """A new sound far from all the others: the states move until its beats have one of their own."""
        songs = {t: [0, 1] for t in range(1, 6)}
        old = fit_states(space(songs, spread=2.0), 6)
        new = space({**songs, 7: [4, 4, 4, 4]}, spread=2.0)
        placed = dataclasses.replace(new)
        assign_states(old, placed)
        emb = carry_states(new, old)
        far = lambda e: np.linalg.norm(e.track(7)[:-1] - e.state_centers[e.track_states(7)[:-1]], axis=1).mean()
        assert far(placed) > 40 and far(emb) < 5

    def test_songs_placed_before_count_as_new(self):
        songs = {t: [0, 1] for t in range(1, 6)}
        fitted, both = fit_states(space(songs, spread=2.0), 6), space({**songs, 7: [0, 1]}, spread=2.0)
        assign_states(fitted, both)
        both.placed, both.settings = np.array([False] * 5 + [True]), fitted.settings
        seen = {}
        from hz441.embedding import states

        real = states._move
        try:
            states._move = lambda x, c, new: seen.update(new=int(new.sum())) or real(x, c, new)
            carry_states(space({**songs, 7: [0, 1]}, spread=2.0), both)
        finally:
            states._move = real
        assert seen == {"new": 120}

    @pytest.mark.parametrize("method", METHODS)
    def test_a_state_that_has_lost_all_its_beats(self, method):
        """Its songs are gone: it goes where a sound is served worst."""
        old = fit_states(space({1: [0, 1], 2: [3]}), 3, method)
        emb = carry_states(space({1: [0, 1], 5: [4]}), old)
        assert sorted(map(sorted, spots_of(emb).values())) == [[0], [1], [4]]
        assert np.isfinite(emb.state_centers).all()

    def test_as_good_as_a_new_fit(self):
        rng = np.random.default_rng(3)
        def cloud(n):
            e = space({t: [0] for t in range(n)}, beats=200)
            e.coords = rng.normal(0, 1, e.coords.shape).astype(np.float32)       # no groups at all, as in music
            return e
        both = cloud(20)
        old = fit_states(both.only(set(range(10))), 12)
        fresh, carried = fit_states(dataclasses.replace(both, settings={}), 12), carry_states(dataclasses.replace(both, settings={}), old)
        def far(e):
            return ((e.coords - e.state_centers[e.states]) ** 2).sum(1)[~e.silent].mean()
        assert far(carried) < 1.05 * far(fresh)
        same = lambda e: (e.states[:len(old.states)] == old.states)[~old.silent].mean()
        assert same(carried) > 0.75 > 0.5 > same(fresh)
