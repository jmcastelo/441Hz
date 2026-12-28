"""Songs placed in spaces that were fitted without them."""

import json
import sqlite3

import numpy as np
import pytest
import soundfile as sf

from helpers import SR, ids_by_label, tone_song
from hz441.due import Due, space_due
from hz441.embedding import STANDARD_SPACES
from hz441.embedding.model import FARTHEST, Embedding, EmbeddingModel, _spread, load_model
from hz441.embedding.placing import place_songs, song_places
from hz441.embedding.states import can_assign

CONTEXT = "all context ±2"


@pytest.fixture
def short(own):
    """The space *all* fitted without `short.out`, a song that is back in the library since; no other standard space is wanted."""
    with own.library.db as db:
        db.execute("UPDATE selections SET standard = 'all'")
    own.ids = [int(t) for t in own.load_embedding("all").track_ids]
    own.out = own.ids[2]                    # (neither the first nor the last)
    own.choose([own.out], False)
    own.update_spaces()
    own.choose([own.out])
    return own


def stored(p, name="all") -> Embedding:
    return p.load_embedding(name, whole=True)


# --- one space --------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def whole(project):
    return project.load_embedding("all")


class TestASongInASpace:
    def again(self, project, whole, *songs, **more):
        """These songs taken out of the space, and placed in it again."""
        less = whole.only(set(whole.track_ids.tolist()) - set(songs))
        model = load_model(project.space_dir() / "all.model")
        return less, place_songs(less, song_places(less, model, project.store, list(songs)), **more)

    @pytest.mark.parametrize("which", [[0], [2], [4], [1, 3], [4, 0]])
    def test_it_lies_where_it_would(self, project, whole, which):
        """The space's model was fitted with them, so all has to be as it was."""
        songs = [int(whole.track_ids[i]) for i in which]
        _, emb = self.again(project, whole, *songs)
        for name in ("track_ids", "offsets", *whole._OF_ROWS, "form"):
            a, b = getattr(whole, name), getattr(emb, name)
            assert (a is None and b is None) or (a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")), name
        assert emb.placed.tolist() == [t in songs for t in emb.track_ids] and all(emb.is_placed(t) == (t in songs) for t in emb.track_ids)

    def test_what_belongs_to_the_space_stays(self, project, whole):
        _, emb = self.again(project, whole, int(whole.track_ids[2]))
        for name in ("name", "measures", "explained_variance_ratio", "composition", "scalar_corr", "state_centers", "settings"):
            assert getattr(emb, name) is getattr(whole, name), name

    def test_its_parts_and_phrases(self, project, whole, monkeypatch):
        """(The songs of the tests have none that repeat.)"""
        from hz441.embedding import placing

        monkeypatch.setattr(placing, "label_songs", lambda emb, _progress: (np.full(emb.n_segments, 5), np.full(emb.n_segments, 7)))
        song = int(whole.track_ids[1])
        _, emb = self.again(project, whole, song)
        for name, value in (("parts", 5), ("phrases", 7)):
            assert (getattr(emb, name)[emb.rows(song)] == value).all() and not (getattr(emb, name) == value).all()

    def test_placed_again_after_another(self, project, whole):
        """One after the other is as good as both at once, and a song that is placed twice is there once."""
        a, b = int(whole.track_ids[1]), int(whole.track_ids[3])
        model = load_model(project.space_dir() / "all.model")
        emb, _ = self.again(project, whole, a, b)
        for songs in ([b], [a], [b]):
            emb = place_songs(emb, song_places(emb, model, project.store, songs))
        assert np.array_equal(emb.coords, whole.coords) and np.array_equal(emb.states, whole.states) and emb.placed.sum() == 2

    def test_saved_and_read(self, project, whole, tmp_path):
        a = int(whole.track_ids[1])
        _, emb = self.again(project, whole, a)
        emb.save(tmp_path / "x.npz")
        back = Embedding.load(tmp_path / "x.npz")
        assert back.placed.tolist() == emb.placed.tolist() and back.only({a, int(whole.track_ids[4])}).placed.tolist() == [True, False]
        assert Embedding.songs_in(tmp_path / "x.npz") == {int(t): int(t) == a for t in whole.track_ids}
        whole.save(tmp_path / "y.npz")
        assert not any(Embedding.songs_in(tmp_path / "y.npz").values())


class TestSoundsThatWereNotThere:
    """What was the same in all the songs that a space was fitted on may be another in a later one."""

    def test_a_note_that_never_sounded(self):
        """But for rounding: it counts as constant, though another measure varies much less than its own."""
        columns = np.array([0, 0, 0, 1, 1, 2])
        spread = _spread(np.array([0.1, 1e-3, 1e-44, 5e-9, 0.0, 0.0]), columns)
        assert spread.tolist() == [0.1, 1e-3, 1.0, 5e-9, 1.0, 1.0]

    def test_no_farther_than_this(self):
        one = np.ones(2)
        model = EmbeddingModel(("timbre",), np.zeros(2, int), 0 * one, np.array([1.0, 1e-9]), one, 0 * one, np.eye(2), one / 2)
        assert model.transform([[50.0, 0.0], [3.0, 1.0], [-1e9, -1.0]]).tolist() == [[50, 0], [3, FARTHEST], [-FARTHEST, -FARTHEST]]

    @pytest.mark.slow("analyses a song")
    def test_a_song_with_other_notes(self, own, tmp_path):
        """The songs of the tests are pure tones, so most notes are in none of them."""
        sf.write(tmp_path / "music" / "new.wav", tone_song([200, 300], seconds_each=4.0, seed=9), SR)
        song, = own.scan().new
        own.extract()
        own.place_songs()
        emb = own.load_embedding("all")
        reach = np.abs(emb.only(set(own.analysed_ids()) - {song}).coords).max()
        assert emb.is_placed(song) and 0 < np.abs(emb.track(song)).max() < 20 * reach

    def test_a_fit_leaves_such_notes_out(self, project):
        model = load_model(project.space_dir() / "all.model")
        assert (model.scale == 1).any() and np.array_equal(_spread(model.scale, model.columns), model.scale)


class TestInTheLayouts:
    @pytest.fixture
    def space(self, project):
        """The test space with two made-up layouts: its first three components, and places that say nothing."""
        emb = project.load_embedding("all")
        emb.layouts = {"umap": emb.coords[:, :3].copy(), "tsne": np.random.default_rng(0).uniform(0, 100, (emb.n_segments, 3)).astype(np.float32)}
        return emb

    def placed(self, project, space, songs, less=None):
        less = less or space.only(set(space.track_ids.tolist()) - set(songs))
        return less, place_songs(less, song_places(less, load_model(project.space_dir() / "all.model"), project.store, songs))

    def test_among_its_nearest(self, project, space):
        song = ids_by_label(project, space)["mixed"]                        # (another one is there twice)
        less, emb = self.placed(project, space, [song])
        kept = np.repeat(emb.track_ids != song, np.diff(emb.offsets))
        assert all(np.array_equal(emb.layouts[n][kept], less.layouts[n]) for n in space.layouts)        # the others have not moved
        fitted = np.flatnonzero(~less.silent)
        x = emb.track(song)
        d = np.linalg.norm(x[:, None] - less.coords[fitted][None], axis=2)
        near = np.argsort(d, 1)[:, :8]
        w = 1 / np.maximum(np.take_along_axis(d, near, 1), 1e-6)
        mean = (less.layouts["umap"][fitted][near] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
        assert np.allclose(emb.layouts["umap"][emb.rows(song)], mean, atol=1e-3)
        gap = np.linalg.norm(emb.layouts["tsne"][emb.rows(song)] - less.layouts["tsne"][fitted][near[:, 0]], axis=1)
        mean = (less.layouts["tsne"][fitted][near] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
        off = np.linalg.norm(emb.layouts["tsne"][emb.rows(song)] - mean, axis=1)
        assert (gap > 0).all() and gap.mean() < 0.25 * off.mean()            # beside the nearest

    def test_not_among_silent_beats(self, project, space):
        song = int(space.track_ids[2])
        less = space.only(set(space.track_ids.tolist()) - {song})
        less.silent = less.silent.copy()
        less.silent[::2] = True
        less.layouts["umap"][less.silent] = 1e6
        _, emb = self.placed(project, space, [song], less)
        assert np.abs(emb.layouts["umap"][emb.rows(song)]).max() < 1e4

    def test_when_none_of_the_fitted_are_left(self, project, space):
        """All have been analysed again, or replaced: then among those that were placed."""
        *others, song = (int(t) for t in space.track_ids)
        less = space.only(set(others))
        less.placed = np.ones(len(others), bool)
        _, emb = self.placed(project, space, [song], less)
        _, usual = self.placed(project, space, [song])
        assert np.allclose(emb.layouts["umap"], usual.layouts["umap"], atol=1e-3)

    def test_when_there_is_nothing_but_silence(self, project, space):
        *others, song = (int(t) for t in space.track_ids)
        less = space.only(set(others))
        less.silent = np.ones_like(less.silent)
        _, emb = self.placed(project, space, [song], less)
        assert np.isfinite(emb.layouts["umap"]).all()

    def test_not_among_others_that_were_placed(self, project, space):
        """Their places are only worked out themselves."""
        a, b = int(space.track_ids[1]), int(space.track_ids[2])
        _, one = self.placed(project, space, [a, b])
        less, two = self.placed(project, space, [a], space.only(set(space.track_ids.tolist()) - {a, b}))
        two.layouts["umap"][two.rows(a)] = 1e6
        _, two = self.placed(project, two, [b], two)
        assert np.allclose(two.layouts["umap"][two.rows(b)], one.layouts["umap"][one.rows(b)], atol=1e-3)


# --- what is due ------------------------------------------------------------------------------------------

class TestWhatIsDue:
    @staticmethod
    def due(wanted, held, analysed=None, since=10.0) -> Due:
        return space_due(wanted, {t: 1.0 for t in wanted} | (analysed or {}), held, since)

    def test_nothing(self):
        assert self.due([1, 2], {1: False, 2: False}) == Due(fitted=2)

    def test_a_song_that_it_lacks(self):
        assert self.due([1, 2, 3], {1: False, 2: False}) == Due(place=(3,), late=1, fitted=2)

    def test_a_song_that_was_placed(self):
        assert self.due([1, 2, 3], {1: False, 2: False, 3: True}) == Due(late=1, fitted=2)

    def test_a_song_that_was_analysed_again(self):
        assert self.due([1, 2], {1: False, 2: False}, {2: 11.0}) == Due(place=(2,), late=1, fitted=2)
        assert self.due([1, 2], {1: False, 2: True}, {2: 11.0}) == Due(place=(2,), late=1, fitted=1)
        assert not self.due([1, 2], {1: False, 2: False}, {2: 10.0}).place

    def test_a_song_set_aside_that_was_analysed_again(self):
        """It is placed anew now: later the space would know of a newer analysis than its own."""
        assert self.due([1], {1: False, 2: False}, {2: 11.0}) == Due(place=(2,), gone=1, fitted=2)

    def test_songs_that_have_left(self):
        assert self.due([1], {1: False, 2: False, 3: True}) == Due(gone=1, fitted=2)

    @pytest.mark.parametrize("late,gone,worth", [(10, 0, False), (11, 0, True), (0, 11, True), (5, 5, False), (6, 5, True)])
    def test_when_a_new_fit_is_worth_it(self, late, gone, worth):
        """More than a tenth of the songs have come or gone."""
        held = {t: False for t in range(100)} | {t: True for t in range(100, 100 + late)}
        assert self.due(range(gone, 100 + late), held).worth_fitting == worth


# --- all the spaces ---------------------------------------------------------------------------------------

class TestPlacingInTheProject:
    def test_it_is_placed(self, short):
        before = stored(short)
        assert short.spaces_to_place() == ["all"] and short.spaces_to_fit(refit=False) == [] and short.spaces_to_fit() == ["all"]
        assert short.place_songs() == [short.out] and short.spaces_to_place() == [] == short.place_songs()
        emb = stored(short)
        assert emb.track_ids.tolist() == short.ids and emb.placed.tolist() == [t == short.out for t in short.ids]
        others = emb.only(set(short.ids) - {short.out})
        assert np.array_equal(others.coords, before.coords) and np.array_equal(others.states, before.states)
        info = short.space_info("all")
        assert info["placed"] == 1 and info["tracks"] == 5 and info["segments"] == emb.n_segments and info["tracks_signature"]
        assert info["silent_segments"] == int(emb.silent.sum()) and info["states_signature"]

    def test_a_refit_takes_its_place(self, short):
        """With the setting on, a space that songs were placed in is due."""
        short.place_songs()
        assert short.stale_spaces() == ["all"] == short.spaces_to_fit() and short.spaces_to_fit(refit=False) == []
        assert short.update_spaces(refit=False) == [] and short.update_spaces() == ["All music/all"]
        assert stored(short).placed is None and short.stale_spaces() == [] and not short.space_info("all").get("placed")

    def test_a_song_analysed_again(self, own):
        song = own.analysed_ids()[1]
        with own.library.db as db:
            db.execute("UPDATE features SET updated = updated + 1000 WHERE track_id = ?", (song,))
        assert own.dues()["all"].place == (song,) and own.place_songs() == [song] and not own.dues()["all"].place
        assert stored(own).is_placed(song) and len(stored(own).track_ids) == 5

    def test_a_song_set_aside_keeps_its_place(self, short):
        short.choose([short.ids[0]], False)
        short.place_songs()
        assert stored(short).track_ids.tolist() == short.ids and short.load_embedding("all").track_ids.tolist() == short.ids[1:]
        short.choose([short.ids[0]])
        assert short.spaces_to_place() == [] and short.load_embedding("all").track_ids.tolist() == short.ids

    def test_with_others_of_its_kind(self, short):
        """Spaces that took a song and spaces that were fitted with it go together, row by row."""
        short.fit("other", ["timbre"], n_components=3, n_states=3, per_track=100)
        short.place_songs()
        assert short.load_embedding("all").aligned_with(short.load_embedding("other")) and stored(short, "other").placed is None

    def test_a_standard_space_that_is_missing(self, short):
        short.delete_space("all")
        assert short.spaces_to_fit(refit=False) == ["all"] and short.spaces_to_place() == []
        assert short.update_spaces(refit=False) == ["All music/all"] and len(stored(short).track_ids) == 5

    def test_a_definition_that_has_changed(self, short, monkeypatch):
        monkeypatch.setitem(STANDARD_SPACES, "all", ("timbre", "harmony"))
        assert short.dues()["all"].fit and short.spaces_to_fit(refit=False) == ["all"] and short.spaces_to_place() == []

    @pytest.mark.parametrize("method", ["gmm", "hmm"])
    def test_mixtures(self, short, method):
        short.choose([short.out], False)
        short.fit("mix", ["timbre"], n_components=3, n_states=3, state_model=method, per_track=100)
        short.choose([short.out])
        assert short.spaces_to_place() == ["all", "mix"] and short.place_songs() == [short.out]
        emb = stored(short, "mix")
        assert can_assign(emb) and (emb.track_states(short.out) >= 0).any() and (emb.state_confidence[emb.rows(short.out)] > 0).any()
        path = short.space_dir() / "mix.json"                               # one that was saved before it could take others
        path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "placeable"}))
        assert short.spaces_to_fit(refit=False) == ["mix"]

    def test_in_a_selection(self, own):
        """Each selection has its own; what has left it goes from what is shown."""
        ids = own.analysed_ids()
        sel = own.library.add_selection("Some", "manual", track_ids=ids[:4], standard="all")
        own.update_spaces(sel=sel)
        own.library.update_selection(sel, name="Some", standard="all")
        with own.library.db as db:
            db.execute("DELETE FROM selection_tracks WHERE selection_id = ? AND track_id = ?", (sel, ids[0]))
            db.execute("INSERT INTO selection_tracks (selection_id, track_id) VALUES (?, ?)", (sel, ids[4]))
        assert own.spaces_to_place(sel) == ["all"] and own.place_songs(sel=1) == [] and own.place_songs(sel=sel) == [ids[4]]
        assert own.load_embedding("all", sel).track_ids.tolist() == ids[1:] == own.selection_ids(sel)

    def test_worth_a_refit(self, short):
        assert short.worth_refitting() == {1: ["all"]}                      # one more than four
        short.update_spaces()
        assert short.worth_refitting() == {}

    def test_songs_that_were_forgotten(self, short):
        short.forget([short.ids[0]])
        assert short.place_songs() == [short.out] and short.load_embedding("all").track_ids.tolist() == short.ids[1:]


class TestContextSpaces:
    @pytest.fixture
    def passages(self, short):
        short.choose([short.out], False)
        short.fit_context_space(CONTEXT, "all", window=2, n_components=3, n_states=3)
        short.choose([short.out])
        return short

    def test_after_their_source(self, passages):
        before = stored(passages, CONTEXT)
        assert passages.spaces_to_place() == ["all", CONTEXT] and passages.place_songs() == [passages.out]
        emb, source = stored(passages, CONTEXT), stored(passages)
        assert emb.aligned_with(source) and emb.is_placed(passages.out) and passages.spaces_to_fit(refit=False) == []
        assert np.array_equal(emb.only(set(passages.ids) - {passages.out}).coords, before.coords)
        assert np.ptp(emb.track(passages.out), axis=0).max() > 0 and passages.load_model(CONTEXT) is None

    def test_placed_as_the_others_were(self, passages):
        """A song that was fitted with, taken out and placed again, is where it was."""
        passages.update_spaces()
        whole, out = stored(passages, CONTEXT), passages.out
        whole.only(set(passages.ids) - {out}).save(passages.space_dir() / f"{CONTEXT}.npz")
        assert passages.spaces_to_place() == [CONTEXT] and passages.place_songs() == [out]
        emb = stored(passages, CONTEXT)
        assert np.allclose(emb.coords, whole.coords, atol=1e-5) and np.array_equal(emb.states, whole.states)

    def test_a_source_that_was_refitted(self, passages):
        passages.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=5, per_track=100)
        assert passages.spaces_to_fit(refit=False) == [CONTEXT] and passages.spaces_to_place() == []

    def test_a_source_that_has_to_be_fitted(self, passages):
        (passages.space_dir() / "all.model").unlink()
        assert passages.spaces_to_fit(refit=False) == ["all", CONTEXT] and passages.spaces_to_place() == []

    def test_a_song_that_was_set_aside_since(self, passages):
        """And was analysed again: it is placed anew in both."""
        passages.place_songs()
        with passages.library.db as db:
            db.execute("UPDATE features SET updated = updated + 1000 WHERE track_id = ?", (passages.ids[0],))
        passages.choose([passages.ids[0]], False)
        assert passages.place_songs() == [passages.ids[0]] and passages.place_songs() == []
        assert all(stored(passages, n).is_placed(passages.ids[0]) for n in ("all", CONTEXT))

    def test_one_that_was_saved_without_its_model(self, passages):
        (passages.space_dir() / f"{CONTEXT}.model").unlink()
        assert passages.spaces_to_fit(refit=False) == [CONTEXT] and passages.spaces_to_place() == ["all"]

    def test_one_whose_source_is_gone(self, passages):
        passages.fit("other", ["timbre"], n_components=3, n_states=3, per_track=100)
        passages.fit_context_space("lone", "other", window=2, n_components=3, n_states=3)
        passages.delete_space("other")
        assert passages.dues()["lone"] == Due() and "lone" not in passages.spaces_to_fit(refit=False) + passages.spaces_to_place()


# --- a refit that goes on from what there is ----------------------------------------------------------------

class TestARefitGoesOn:
    def test_after_an_update_but_not_when_it_is_forced(self, short, monkeypatch):
        from hz441 import project

        ran = []

        def spy(name, real):
            monkeypatch.setattr(project, name, lambda *a, **k: ran.append(name) or real(*a, **k))

        for name in ("fit_states", "carry_states"):
            spy(name, getattr(project, name))
        short.fit_context_space(CONTEXT, "all", window=2, n_components=3, n_states=3)
        ran.clear()
        assert len(short.update_spaces()) == 2 and ran == ["carry_states"] * 2
        ran.clear()
        assert len(short.update_spaces(force=True)) == 2 and ran == ["fit_states"] * 2
        ran.clear()
        short.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=6, per_track=100)             # by hand
        short.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=5, per_track=100, go_on=True)         # as many as before?
        short.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=5, per_track=100, go_on=True, state_model="gmm")
        short.fit("all", ["timbre"], n_components=8, n_states=5, per_track=100, go_on=True, state_model="gmm")
        assert ran == ["fit_states"] * 4

    def test_most_beats_keep_their_state(self, short):
        before = stored(short)
        short.update_spaces()
        after = stored(short).only(set(before.track_ids.tolist()))
        assert (before.states == after.states).mean() > 0.8 and not np.array_equal(before.coords, after.coords)

    def test_the_forms_are_not_found_again(self, short, monkeypatch):
        from hz441.analysis import structure

        monkeypatch.setattr(structure, "_known", {})
        found = []
        monkeypatch.setattr(structure, "song_form", lambda emb, t, real=structure.song_form: found.append(int(t)) or real(emb, t))
        before = stored(short)
        short.update_spaces()
        assert found == [short.out] and np.array_equal(stored(short).only(set(before.track_ids.tolist())).parts, before.parts)


def test_nothing_is_left_open(short):
    """Placing reads the catalogue, and writes none of it."""
    short.place_songs()
    db = sqlite3.connect(short.data_dir / "library.sqlite", timeout=0.1)
    db.execute("CREATE TABLE trial (x)")
    db.close()
