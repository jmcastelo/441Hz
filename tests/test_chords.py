"""The networks that hear chords: their files read as plain numbers, BTC in NumPy, Tsumugi in windows."""

import importlib.util
import json
import pickle
import subprocess
import sys
import types
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from hz441.chords import CLASSES, KINDS, NO_CHORD, NOTES, btc, models, tsumugi, weights


class _Saver(pickle.Pickler):
    """Writes arrays as PyTorch does its tensors: the numbers apart, and how they lie."""

    def __init__(self, file, storages):
        super().__init__(file, protocol=2)
        self.storages = storages

    def persistent_id(self, obj):
        if isinstance(obj, tuple) and obj and obj[0] == "numbers":
            self.storages.append(obj[1])
            return "storage", sys.modules["torch"].FloatStorage, str(len(self.storages) - 1), "cpu", obj[1].size
        return None


class _Tensor:
    def __init__(self, numbers, offset, shape, strides):
        self.how = ("numbers", np.asarray(numbers, "<f4")), offset, shape, strides

    def __reduce__(self):
        return sys.modules["torch._utils"]._rebuild_tensor_v2, (*self.how, False, None)


@pytest.fixture
def save(monkeypatch, tmp_path):
    """Saves something as PyTorch would, without PyTorch."""
    torch, utils = types.ModuleType("torch"), types.ModuleType("torch._utils")
    torch.FloatStorage = type("FloatStorage", (), {"__module__": "torch"})
    utils._rebuild_tensor_v2 = lambda *a: None
    utils._rebuild_tensor_v2.__module__ = "torch._utils"
    utils._rebuild_tensor_v2.__name__ = utils._rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    torch._utils = utils

    def saved(what):
        path, numbers = tmp_path / "net.pth", []
        with monkeypatch.context() as m, zipfile.ZipFile(path, "w") as z:
            m.setitem(sys.modules, "torch", torch)
            m.setitem(sys.modules, "torch._utils", utils)
            with z.open("net/data.pkl", "w") as f:
                _Saver(f, numbers).dump(what)
            for k, x in enumerate(numbers):
                z.writestr(f"net/data/{k}", x.tobytes())
        return path

    return saved


def test_checkpoint_without_pytorch(save):
    path = save({"a": _Tensor(range(8), 2, (2, 3), (3, 1)), "turned": _Tensor(range(6), 0, (3, 2), (1, 3)),
                 "deep": {"number": 3, "one": _Tensor([5], 0, (), ())}})
    got = weights.read_checkpoint(path)
    assert got["a"].tolist() == [[2, 3, 4], [5, 6, 7]] and got["a"].dtype == np.float32
    assert got["turned"].tolist() == [[0, 3], [1, 4], [2, 5]]
    assert got["deep"]["number"] == 3 and float(got["deep"]["one"]) == 5


def test_checkpoint_cannot_run_anything(save, tmp_path):
    class Harm:
        def __reduce__(self):
            return Path.touch, (tmp_path / "harm",)

    with pytest.raises(pickle.UnpicklingError, match="must not hold"):
        weights.read_checkpoint(save({"a": Harm()}))
    assert not (tmp_path / "harm").exists()
    with pytest.raises((TypeError, ValueError)):        # a tensor that reaches outside its numbers
        weights.read_checkpoint(save({"a": _Tensor(range(4), 2, (4,), (1,))}))


def test_safetensors(tmp_path):
    a, b = np.arange(6, dtype="<f4").reshape(2, 3), np.array([1, -2], "<i8")
    header = json.dumps({"__metadata__": {"by": "someone"},
                         "a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
                         "b": {"dtype": "I64", "shape": [2], "data_offsets": [24, 40]}}).encode()
    path = tmp_path / "net.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header + a.tobytes() + b.tobytes())
    arrays, notes = weights.read_safetensors(path)
    assert np.array_equal(arrays["a"], a) and np.array_equal(arrays["b"], b) and notes == {"by": "someone"}


def test_files_are_pinned():
    for f in (models.BTC, models.TSUMUGI):
        assert len(f.sha256) == 64 and f.url.startswith("https://") and "main" not in f.url and "licence" in f.about
    assert "non-commercial" in models.TSUMUGI.about


def test_only_numpy_when_loaded():
    """The Python that runs a graphics card may lack all the rest."""
    root = Path(importlib.util.find_spec("hz441").origin).parent
    code = ("import sys, types; p = types.ModuleType('hz441'); "
            f"p.__path__ = [{str(root)!r}]; sys.modules['hz441'] = p; "
            "import hz441.chords.btc, hz441.chords.models, hz441.chords.tsumugi; "
            "print([n for n in ('scipy', 'librosa', 'soundfile', 'PySide6', 'torch') if n in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


# BTC

@pytest.mark.parametrize("tuning", [0.0, 0.4])
def test_spectrum_follows_the_tuning(tuning):
    """A in the middle of the piano falls in the middle of its bin, however the song is tuned."""
    t = np.arange(4 * btc.SAMPLE_RATE) / btc.SAMPLE_RATE
    x = np.sin(2 * np.pi * 440 * 2 ** (tuning / 12) * t).astype(np.float32)
    bins = btc.spectrum(x, tuning)
    assert bins.shape == (len(x) // btc.HOP + 1, btc.BINS) and bins.dtype == np.float32
    middle = bins[len(bins) // 2]
    a = 2 * (69 - 24)                   # two bins to a semitone, from the C of 33 Hz
    assert middle.argmax() == a and middle[a - 1] == pytest.approx(middle[a + 1], abs=0.05)


@pytest.fixture
def network(monkeypatch):
    """BTC with made-up weights."""
    rng = np.random.default_rng(0)
    w = {}

    def add(name, *shape):
        w["module." + name] = rng.normal(0, 0.05, shape).astype(np.float32)

    d, first = btc.WIDTH, "self_attn_layers."
    add(first + "embedding_proj.weight", d, btc.BINS)
    norms = [first + "layer_norm"]
    for k in range(btc.LAYERS):
        for side in ("attn_block", "backward_attn_block"):
            block = f"{first}self_attn_layers.{k}.{side}."
            for m in ("query", "key", "value", "output"):
                add(f"{block}multi_head_attention.{m}_linear.weight", d, d)
            for c in range(2):
                add(f"{block}positionwise_convolution.layers.{c}.conv.weight", d, d, 3)
                add(f"{block}positionwise_convolution.layers.{c}.conv.bias", d)
            norms += [block + "layer_norm_mha", block + "layer_norm_ffn"]
        add(f"{first}self_attn_layers.{k}.linear.weight", d, 2 * d)
        add(f"{first}self_attn_layers.{k}.linear.bias", d)
    for n in norms:
        w[f"module.{n}.gamma"], w[f"module.{n}.beta"] = np.ones(d, np.float32), np.zeros(d, np.float32)
    add("output_layer.output_projection.weight", 170, d)
    add("output_layer.output_projection.bias", 170)
    saved = {"model_state_dict": w, "normalization": {"mean": np.float32(-2.0), "std": np.float32(2.0)}}
    monkeypatch.setattr(btc, "read_checkpoint", lambda path: saved)
    return btc.Btc("made up")


@pytest.mark.parametrize("n", [1, 53, 54, 108, 109, 1000])
def test_btc_answers_for_every_frame(network, n):
    x = np.random.default_rng(1).normal(-2, 2, (n, btc.BINS)).astype(np.float32)
    y = network.chances(x)
    assert y.shape == (n, CLASSES) and np.isfinite(y).all()
    assert np.allclose(np.exp(y).sum(1), 1, atol=1e-5)


def test_btc_blocks_look_one_way(network):
    """One at the past, the other at the future, but for the two frames that the convolutions reach."""
    x = np.random.default_rng(2).normal(0, 1, (1, btc.WINDOW, btc.WIDTH)).astype(np.float32)
    changed = x.copy()
    changed[:, 60] += np.random.default_rng(3).normal(0, 1, btc.WIDTH)
    past, future = network._layers[0]._blocks
    moved = [np.abs(b(changed) - b(x)).max(axis=(0, 2)) > 1e-5 for b in (past, future)]
    assert not moved[0][:58].any() and moved[0][60:].all()
    assert not moved[1][63:].any() and moved[1][:61].all()


def test_its_kinds_folded():
    own = np.full((4, 170), 1e-9)
    own[0, 14 * 7 + 9] = own[0, 14 * 7 + 0] = 0.5       # G7 and G minor
    own[1, 14 * 2 + 10] = own[1, 14 * 2 + 11] = 0.4     # the two diminished sevenths on D
    own[2, 169], own[2, 168] = 0.2, 0.8                 # none, and unknown, which counts for nothing
    own[3, 14 * 11 + 12] = 1.0                          # B sus2
    got = np.exp(btc.fold(np.log(own)))
    assert got[0, 12 * KINDS.index("7") + 7] == pytest.approx(0.5, abs=1e-4)
    assert got[0, 12 * KINDS.index("min") + 7] == pytest.approx(0.5, abs=1e-4)
    assert got[1, 12 * KINDS.index("dim") + 2] == pytest.approx(1, abs=1e-4)
    assert got[2, NO_CHORD] == pytest.approx(1, abs=1e-4)
    assert got[3, 12 * KINDS.index("sus") + 11] == pytest.approx(1, abs=1e-4)


# Tsumugi

@pytest.mark.parametrize("frames", [1, 499, 500, 750, 751, 1000, 6011])
def test_windows_cover_the_song(frames):
    todo = tsumugi.pieces(frames)
    kept = np.concatenate([np.arange(a, b) for _, a, b in todo])
    assert np.array_equal(kept, np.arange(frames))
    for start, a, b in todo:
        assert 0 <= start <= a < b <= start + tsumugi.WINDOW
        assert start + tsumugi.WINDOW <= max(frames, tsumugi.WINDOW)
        assert a - start >= tsumugi.CONTEXT or start == 0
        assert start + tsumugi.WINDOW - b >= tsumugi.CONTEXT or start + tsumugi.WINDOW >= frames


def test_tsumugi_kinds():
    assert len(tsumugi._ITS_KINDS) == 62 and set(tsumugi._ITS_KINDS) == set(KINDS)


def test_tsumugi_spectrum():
    """An A falls in its bin, three to a semitone from the piano's lowest."""
    torch = pytest.importorskip("torch")
    from hz441.chords import tsumugi_model as model

    t = np.arange(model.SAMPLE_RATE) / model.SAMPLE_RATE
    x = torch.from_numpy(np.sin(2 * np.pi * 440 * t).astype(np.float32))[None]
    z = model.ConstantQ(model.BINS)(x).abs()[0]
    assert z.shape == (model.BINS, 50) and int(z[:, 25].argmax()) == 4 * model.BINS_PER_OCTAVE


def test_tsumugi_song(monkeypatch):
    """Made-up weights: an answer for each moment, in windows that agree with the whole."""
    torch = pytest.importorskip("torch")
    from hz441.chords import tsumugi_model as model

    torch.manual_seed(0)
    net = model.TsumugiChords()
    saved = {name: w.numpy() for name, w in net.state_dict().items()}
    monkeypatch.setattr(tsumugi, "read_safetensors", lambda path: (saved, {}))
    engine = tsumugi.Tsumugi("made up", "cpu")
    x = np.random.default_rng(0).normal(0, 0.1, (2, 33 * tsumugi.SAMPLE_RATE + 100)).astype(np.float32)
    seen = []
    y, lowest = engine.chances(x, lambda done, total: seen.append((done, total)))
    assert y.shape == (33 * tsumugi.RATE, CLASSES) and lowest.shape == (len(y), NOTES) and seen == [(0, 2), (1, 2), (2, 2)]
    assert np.allclose(np.exp(y).sum(1), 1, atol=1e-3) and np.allclose(np.exp(lowest).sum(1), 1, atol=1e-3)
    assert [v.shape for v in engine.chances(x[:, :5000])] == [(4, CLASSES), (4, NOTES)]


@pytest.mark.parametrize("device, too_large, runs", [("cuda", False, ["float16"]), ("cuda", True, ["float16", "full"]), ("cpu", False, ["full"])])
def test_tsumugi_precision(device, too_large, runs):
    """Half precision only on a card, never bfloat16, and what does not fit in it is done again in full. (Needs no PyTorch.)"""
    now, done = ["full"], []

    @contextmanager
    def autocast(kind, dtype):
        assert kind == "cuda"
        now[0] = dtype
        yield
        now[0] = "full"

    def net(sound):
        done.append(now[0])
        return sound * (np.inf if too_large and now[0] != "full" else 2)

    engine = object.__new__(tsumugi.Tsumugi)
    engine._torch = types.SimpleNamespace(autocast=autocast, float16="float16", bfloat16="bfloat16", isfinite=np.isfinite)
    engine._device, engine._net = types.SimpleNamespace(type=device), net
    assert (engine._run(np.ones(3)) == 2).all() and done == runs


# The reader of what they say

C7, G7, AM7, F, D_DIM = 24, 24 + 7, 36 + 9, 5, 84 + 2       # classes: 12 * kind + root


def said(classes, sure=0.9, beats=4):
    """What a network says of a song whose chords last some beats each: `sure` of each, the rest among all the others (or,
    given as (class, other class, chance of the first), shared by two)."""
    out = []
    for c in classes:
        p = np.full(CLASSES, (1 - sure) / (CLASSES - 1))
        if isinstance(c, tuple):
            p[c[0]], p[c[1]] = sure * c[2], sure * (1 - c[2])
        else:
            p[c] = sure
        out += [np.log(p / p.sum())] * beats
    return np.array(out)


def test_answers_over_beats():
    from hz441.analysis.harmony import over_beats

    x = np.zeros((10, CLASSES))
    x[:, 0] = np.arange(10)
    got = over_beats(x, 0.0, 10.0, [0.0, 0.25, 0.9, 1.5], [0.25, 0.5, 0.5, 0.5])[:, 0]
    assert np.allclose(got, [(0 + 1 + 0.5 * 2) / 2.5, (0.5 * 2 + 3 + 4 + 5 + 6 + 0.5 * 7) / 5, 9, 9])
    centred = over_beats(x, -0.05, 10.0, [0.15], [0.1])[0, 0]       # the frame centred on 0.2 s
    assert centred == pytest.approx(2)


def test_heard_chords():
    from hz441.analysis.harmony import NONE, chord_name, heard

    song = [C7, F, AM7, G7, D_DIM, NO_CHORD]
    found = heard(said(song), said(song))
    assert found.chord[::4].tolist() == [0, 5, 21, 7, 14, NONE]     # a diminished chord stands on a minor one
    assert [chord_name(c, True, k) for c, k in zip(found.chord[::4], found.kind[::4])] == \
        ["C7", "F", "Am7", "G7", "Ddim", "–"]
    assert chord_name(0, kind=KINDS.index("7")) == "C dominant seventh"
    assert np.allclose(found.chances.sum(1), 1) and np.allclose(found.sure, found.chances.max(1))
    assert ((found.kind_sure > 0.5) == (found.kind >= 0)).all()
    assert heard(np.zeros((0, CLASSES))).kind.shape == (0,)


def test_kinds_count_for_their_triad():
    """Three readings of one chord, none of them likely: the plain chord is, and it alone is named."""
    from hz441.analysis.harmony import heard

    p = np.full(CLASSES, 0.1 / (CLASSES - 4))
    p[[0, 24, 48]], p[7] = 0.2, 0.3                                 # C, C7, Cmaj7; G alone is the likeliest
    found = heard(np.log(np.tile(p, (8, 1))))
    assert found.chances[:, 0].min() > found.chances[:, 7].max()


def test_sevenths_are_named_where_they_are_common():
    """The same doubtful seventh, among plain chords and among sevenths."""
    from hz441.analysis.harmony import heard

    doubtful = (C7, 0, 0.6)
    plain, jazz = [F, 7, 9, F, 7, 2], [24 + 5, G7, AM7, 24 + 5, G7, AM7]
    alone = heard(said([doubtful, *plain] * 3), said([doubtful, *plain] * 3))
    among = heard(said([doubtful, *jazz] * 3), said([doubtful, *jazz] * 3))
    assert alone.chord[0] == among.chord[0] == 0
    assert alone.kind[0] == -1 and among.kind[0] == KINDS.index("7")
    assert alone.kind_sure[0] < among.kind_sure[0]


def test_one_name_for_as_long_as_a_chord_lasts():
    from hz441.analysis.harmony import heard

    x = np.concatenate([said([(C7, 0, share)], beats=1) for share in (0.9, 0.55, 0.9, 0.6, 0.9, 0.55)])
    found = heard(x, x)
    assert len(set(found.kind)) == 1 and len(set(found.kind_sure)) == 1


def test_levels():
    from hz441.analysis import harmony

    assert harmony.level(False, True, True) is None
    assert [harmony.level(True, t, n) for t in (True, False) for n in (True, False)] == \
        ["tsumugi", "tsumugi", "btc+notes", "btc"]
    # Today's reader tells major from minor, and leaves the kinds to BTC.
    own = harmony.of_kinds(np.log(np.arange(1, 26))[None])[0]
    assert own[C7] == own[0] and own[AM7] == own[21] and own[NO_CHORD] == np.log(25) and own.shape == (CLASSES,)
    notes = {part: np.zeros((8, 84)) for part in harmony.VOICES}
    notes["rest"][:, [36, 40, 43]] = 1.0                            # C E G
    notes["bass"][:, 12] = 1.0
    undecided = said([(C7, 84, 0.5)], beats=8)                      # C7 or C diminished
    assert harmony.heard(undecided, notes=notes).chances[0, 0] > harmony.heard(undecided).chances[0, 0]


def test_the_best_there_is(tmp_path):
    """Each network's answers count when they are there; without BTC's, the notes; without any, nothing."""
    from hz441.analysis import harmony
    from hz441.analysis.timeline import chord_values
    from hz441.chords.store import ChordStore

    store, times, durations = ChordStore(tmp_path), np.arange(8) * 0.5, np.full(8, 0.5)
    notes = {part: np.zeros((8, 84)) for part in harmony.VOICES}
    notes["rest"][:, [36, 40, 43]] = notes["bass"][:, [12]] = 1.0   # C E G
    asked = []

    def best(own=None, store=store):
        return harmony.best_chords(7, store, times, durations, lambda: asked.append(1) or own)

    assert best() == best(store=None) == (None, "") and np.isnan(chord_values(None, 8)).all()
    store.save(7, "tsumugi", said([G7, G7]), 0.0, 2.0)
    found, source = best(notes)
    assert source == "the parts' notes" and (found.chord == 0).all()
    assert (chord_values(found, 8)[:, 2:] == [-1, 0, -1, 0]).all()
    store.save(7, "btc", said([G7, G7]), 0.0, 2.0)
    asked.clear()
    found, source = best(notes)
    assert source == "Tsumugi and BTC" and not asked and (found.chord == 7).all()
    values = chord_values(found, 8)
    assert values.shape == (8, 6) and (values[:, 4:] == [-1, 0]).all() and (values[:, 2] == KINDS.index("7")).all() and np.allclose(values[:, 3], found.kind_sure)
    store.path(7, "tsumugi").write_bytes(b"damaged")
    assert best(notes)[1] == "BTC and the parts' notes" and best()[1] == "BTC"


# The note under a chord

def under(notes, sure=0.9):
    """What Tsumugi says lies lowest at each beat: `sure` of a note, the rest among the others."""
    p = np.full((len(notes), NOTES), (1 - sure) / (NOTES - 1))
    p[np.arange(len(notes)), notes] = sure
    return np.log(p)


def lowest_of(chord, notes, kind=None, sure=0.9):
    from hz441.analysis.harmony import Chords, lowest_notes

    chord = np.asarray(chord)
    lowest, chance = lowest_notes(Chords(chord, np.zeros((len(chord), 25)), kind), under(notes, sure))
    assert ((chance > 0.5) == (lowest >= 0)).all() and (chance <= 1).all()
    return lowest.tolist()


@pytest.mark.parametrize("chord, note, said", [
    (0, 4, 4), (0, 7, 7), (0, 10, 10), (0, 11, 11),         # C major over its third, its fifth and the sevenths
    (0, 0, -1), (0, 3, -1), (0, 2, -1), (0, 12, -1),        # its root; notes that are not the chord's; none
    (21, 0, 0), (21, 1, -1), (21, 4, 4),                    # A minor over C, its third, and not over C♯
    (11, 3, 3), (24, 4, -1),                                # B major over D♯, past the end of the octave; no chord
])
def test_the_note_under_a_chord(chord, note, said):
    assert lowest_of([chord] * 4, [note] * 4) == [said] * 4


def test_the_note_under_a_chord_moves():
    """A bass that goes down under one chord is followed; each chord is read by itself; what is hardly sure is not told."""
    assert lowest_of([0] * 6 + [21] * 2, [0, 0, 11, 11, 10, 10, 4, 4]) == [-1, -1, 11, 11, 10, 10, 4, 4]
    assert lowest_of([0, 0, 2, 2], [4, 4, 4, 4]) == [4, 4, -1, -1]                 # E is no note of D major
    assert lowest_of([0] * 4, [4] * 4, sure=0.15) == [-1] * 4
    assert lowest_of([], []) == []


@pytest.mark.parametrize("sevenths, said", [(4, True), (5, False)])
def test_no_note_under_the_chords_of_jazz(sevenths, said):
    """Where sevenths fill more than two fifths of the time, the bass walks. Beats without a chord do not count."""
    chord, kind = np.array([0] * 10 + [24] * 5), np.full(15, -1)
    kind[:sevenths] = KINDS.index("7")
    assert (lowest_of(chord, [4] * 15, kind) == [4] * 10 + [-1] * 5) == said
    kind[:sevenths] = KINDS.index("dim")
    assert lowest_of(chord, [4] * 15, kind)[0] == 4


def test_the_note_under_a_chord_from_the_store(tmp_path):
    """Told with the chords of both networks, if it is asked for and known."""
    from hz441.analysis.harmony import best_chords, chord_name
    from hz441.chords.store import ChordStore

    store, x = ChordStore(tmp_path), said([0, F])
    times, lasts = np.arange(8.0), np.ones(8)

    def best(**how):
        found, _ = best_chords(1, store, times, lasts, lambda: None, **how)
        return None if found.lowest is None else found.lowest.tolist()

    store.save(1, "btc", x, 0.0, 1.0)
    store.save(1, "lowest", under([4] * 4 + [5] * 4), 0.0, 1.0)
    assert best(lowest=True) is None                        # (Tsumugi's chords are not there)
    store.save(1, "tsumugi", x, 0.0, 1.0)
    assert best(lowest=True) == [4] * 4 + [-1] * 4 and best() is None
    store.path(1, "lowest").unlink()
    assert best(lowest=True) is None
    assert [chord_name(0, short, lowest=4) for short in (False, True)] == ["C major over E", "C/E"]
    assert chord_name(0, True, KINDS.index("7"), 4) == "C7/E" and chord_name(24, True, lowest=4) == "–"


# The song's other rounds

def test_rounds_as_defined():
    """The best other places of each beat, against their definition written out."""
    from hz441.analysis import rounds as r

    rng = np.random.default_rng(5)
    tune = rng.dirichlet(np.full(25, 0.05), 40)
    p = 0.8 * np.concatenate([tune, tune, rng.dirichlet(np.full(25, 0.05), 15), tune]) + 0.2 / 25
    logp, n = rng.normal(size=(len(p), 30)), len(p)
    got = r.with_other_rounds(logp, p)
    changed = 0
    for i in (0, 3, 39, 60, 97, n - 1):
        agree = np.zeros(n)
        for j in range(n):
            k = np.arange(max(-r.AROUND, -min(i, j)), min(r.AROUND, n - 1 - max(i, j)) + 1)
            agree[j] = (p[i + k[k != 0]] * p[j + k[k != 0]]).sum() / max(len(k) - 1, 1) * min(len(k) / r.WHOLE, 1)
        ridge = {}
        for j in range(n):
            near = agree[max(j - 2, 0):j + 3]
            height = agree[j] - agree[max(j - r.RIVALS, 0):j + r.RIVALS + 1].mean()
            if abs(i - j) >= r.APART and agree[j] >= near.max() and height > r.LEAST:
                ridge[j] = height
        best = sorted(ridge, key=ridge.get)[-r.BEST:]
        if not best:
            assert np.allclose(got[i], logp[i], atol=1e-5)
            continue
        changed += 1
        other = sum(ridge[j] * logp[j] for j in best) / sum(ridge[j] for j in best)
        share = 1 - p[i].max()
        assert np.allclose(got[i], (logp[i] + share * other) / np.sqrt(1 + share), atol=1e-4)
    assert changed >= 3


def test_rounds_help_an_unsure_beat():
    """A bar that one chorus hides is read from the others; without them it is not. A song that never comes round, or is
    very short, stays as it is."""
    from hz441.analysis.harmony import heard

    rng = np.random.default_rng(1)
    chorus = [(int(c), int(o), 0.9) for c, o in zip(rng.permutation(24)[:12], rng.permutation(24)[12:])]
    hidden = list(chorus)
    right, wrong, _ = chorus[5]
    hidden[5] = (wrong, right, 0.55)
    x = said([*chorus, *hidden, *chorus])
    a = (12 + 5) * 4
    alone, helped = heard(x, x), heard(x, x, rounds=True)
    assert (alone.chord[a:a + 4] == wrong).all() and (helped.chord[a:a + 4] == right).all()
    assert (np.delete(alone.chord, np.s_[a:a + 4]) == np.delete(helped.chord, np.s_[a:a + 4])).all()
    assert alone.alone is None and np.allclose(helped.alone, alone.chances) and np.allclose(helped.chances.sum(1), 1)
    for song in (said(chorus), said([C7]), said([C7], beats=1)):
        assert np.allclose(heard(song, song).chances, heard(song, song, rounds=True).chances, atol=1e-6)


# What they said, kept

def test_store(tmp_path):
    from hz441.chords.store import STEP, ChordStore, halved

    store, x = ChordStore(tmp_path), said([C7, F, (AM7, 9, 0.7), NO_CHORD], beats=5)
    assert store.load(3, "btc") is None and store.size(3) == 0 and store.ids("btc") == set()
    store.save(3, "btc", x, -0.05, 10.8)
    got, first, rate = store.load(3, "btc")
    assert (first, rate) == (-0.05, 10.8) and got.dtype == np.float32 and np.abs(got - x).max() <= STEP / 2 + 1e-6
    store.save(3, "tsumugi", np.full((4, CLASSES), -40.0), 0.0, 12.5)       # less likely than what is kept
    assert (store.load(3, "tsumugi")[0] == -15).all()
    store.save(1203, "btc", x, 0.0, 10.8)
    assert store.ids("btc") == {3, 1203} and store.ids("tsumugi") == {3} and store.written(3, "tsumugi")
    assert not list(store.root.rglob("*.part*"))
    store.save(3, "lowest", np.log(np.eye(NOTES)[[4, 12]] + 1e-3), 0.0, 12.5)
    assert store.load(3, "lowest")[0].argmax(1).tolist() == [4, 12]
    assert store.complete("tsumugi") == {3} and store.complete("btc") == {3, 1203}
    store.save(1203, "lowest", x, 0.0, 12.5)                # not so many notes
    store.save(4, "tsumugi", x, 0.0, 12.5)
    assert store.load(1203, "lowest") is None and store.complete("tsumugi") == {3} != store.ids("tsumugi")
    store.path(1203, "btc").write_bytes(b"PK damaged")
    assert store.load(1203, "btc") is None
    assert store.size(3) == sum(store.path(3, n).stat().st_size for n in ("btc", "tsumugi", "lowest")) > store.size(4)
    old = store.folder / "v0" / "0000" / "3-btc.npz"        # another version's
    old.parent.mkdir(parents=True)
    old.write_bytes(b"old")
    store.delete(3)
    assert not old.exists() and store.size(3) == 0
    assert store.ids("btc") == {1203} and store.ids("tsumugi") == {4} and store.written(3, "btc") is None
    assert store.ids("lowest") == {1203}
    assert halved(np.arange(5.0)[:, None] * np.ones(3))[:, 0].tolist() == [0.5, 2.5, 4]


# Many songs

MADE_UP_TSUMUGI = """
import sys, types
import numpy as np
package = types.ModuleType("hz441"); package.__path__ = [{folder!r}]; sys.modules["hz441"] = package
from hz441.chords import tsumugi
from hz441.parts import models, worker

class Network:
    name = "made up"
    def __init__(self, weights, device, threads): assert device == "cpu" and threads > 0
    def chances(self, signal, progress):
        progress(1, 1)
        return [np.log(np.full((signal.shape[1] // tsumugi.EACH, n), 1 / n)) for n in (121, 13)]

tsumugi.Tsumugi, models.checked = Network, lambda file, folder: folder
worker.main()
"""


@pytest.fixture
def songs(tmp_path):
    """Three songs of 4 s, the second not a sound: [(track id, path)]."""
    import soundfile as sf

    out = []
    for k, name in enumerate(("one", "bad", "three"), 1):
        path = tmp_path / f"{name}.wav"
        if name == "bad":
            path.write_text("not audio")
        else:
            sf.write(path, np.random.default_rng(k).normal(0, 0.1, (4 * 22050, 2)), 22050)
        out.append((k, str(path)))
    return out


def test_tsumugi_over_songs(tmp_path, songs):
    import hz441
    from hz441.chords import run
    from hz441.chords.store import ChordStore
    from hz441.parts import engines
    from hz441.parts.run import Runner

    script, seen = tmp_path / "worker.py", []
    script.write_text(MADE_UP_TSUMUGI.format(folder=str(Path(hz441.__file__).parent)))
    out = run.hear_tsumugi(songs, tmp_path / "data", Runner(engines.PROCESSOR, "the processor"), tmp_path,
                           lambda *a: seen.append(a), workers=2, worker=script)
    assert sorted(out.done) == [1, 3] and out.failed[0][0] == 2 and seen[-1] == (run.TSUMUGI_STAGE, 3, 3)
    logp, first, rate = ChordStore(tmp_path / "data").load(3, "tsumugi")
    assert len(logp) == 50 and (first, rate) == (0.0, 12.5) and logp[0, 0] == pytest.approx(-np.log(121), abs=0.07)
    lowest, *when = ChordStore(tmp_path / "data").load(3, "lowest")
    assert lowest.shape == (50, 13) and when == [0.0, 12.5] and lowest[0, 0] == pytest.approx(-np.log(13), abs=0.07)
    assert ChordStore(tmp_path / "data").complete("tsumugi") == {1, 3}
    assert run.hear_tsumugi([], tmp_path, Runner(engines.CARD, "A card"), tmp_path).done == []


def test_btc_on_a_song(tmp_path, songs, network, monkeypatch):
    """From the file to the store, in the tuning of the analysis."""
    from types import SimpleNamespace

    from hz441.chords import run
    from hz441.chords.store import ChordStore
    from hz441.config import FeatureConfig

    seen = []
    monkeypatch.setattr(run, "_network", lambda folder: network)
    monkeypatch.setattr(run.FeatureStore, "load", lambda *a, **k: SimpleNamespace(frame_song={"tuning": 0.3}))
    spectrum = btc.spectrum
    monkeypatch.setattr(btc, "spectrum", lambda x, tuning: (seen.append(tuning), spectrum(x, tuning))[1])
    good, bad = (run.hear_one(t, path, str(tmp_path / "data"), FeatureConfig(), "models") for t, path in songs[:2])
    assert good.ok and seen == [0.3] and not bad.ok and "DecodeError" in bad.error
    logp, first, rate = ChordStore(tmp_path / "data").load(1, "btc")
    assert len(logp) == 4 * btc.SAMPLE_RATE // btc.HOP + 1 and first == pytest.approx(-0.5 / rate)


def _task(track_id, path, data_dir, cfg):
    from hz441.chords.store import ChordStore
    from hz441.features.batch import ExtractOutcome

    if "bad" in path:
        return ExtractOutcome(track_id, False, error="no sound")
    ChordStore(data_dir).save(track_id, "btc", np.zeros((3, CLASSES)), 0.0, 10.0)
    return ExtractOutcome(track_id, True)


def test_share_out_of_tsumugi():
    from hz441.chords.run import share_out

    assert share_out("card", 100) == (2, 1) and share_out("card", 1) == (1, 1)
    assert share_out("processor", 100, cores=20, memory=60) == (3, 4)
    assert share_out("processor", 1, cores=20, memory=60) == (1, 12)
    assert share_out("processor", 100, cores=8, memory=3) == (1, 5)
    assert share_out("processor", 100, cores=2, memory=1) == (1, 1)


@pytest.fixture
def small(tmp_path, songs, monkeypatch):
    """A project of three songs, marked as analysed, and networks that are made up."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441 import Project
    from hz441.chords import run
    from hz441.parts.models import is_present

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    for group in ("chords", "parts"):
        QSettings().remove(group)
    p = Project(tmp_path / "data")
    p.add_source(tmp_path)
    p.scan()
    for t in p.tracks():
        p.library.record_features(t, p.cfg.key, status="ok", duration=4.0)

    def fetch(self, file, progress):
        self.model_dir.mkdir(exist_ok=True)
        with open(self.model_dir / file.name, "wb") as f:
            f.truncate(file.size)
        assert is_present(file, self.model_dir)

    def hear_tsumugi(todo, data_dir, runner, model_dir, progress):
        out = run.Outcome()
        for t, path in todo:
            ok = _task(t, path, data_dir, None).ok
            if ok:
                run.ChordStore(data_dir).save(t, "tsumugi", np.zeros((3, CLASSES)), 0.0, 12.5)
                run.ChordStore(data_dir).save(t, "lowest", np.zeros((3, NOTES)), 0.0, 12.5)
            (out.done.append(t) if ok else out.failed.append((t, "no sound")))
        return out

    monkeypatch.setattr(Project, "_fetch", fetch)
    monkeypatch.setattr("hz441.project.hear_btc", lambda *a: run.hear_btc(*a[:5], 1, _task))
    monkeypatch.setattr("hz441.project.hear_tsumugi", hear_tsumugi)
    yield app, p
    p.close()


def _wait(app, until, seconds=20):
    import time

    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "waited too long"
        app.processEvents()
        time.sleep(0.01)


def test_project_hears_and_forgets(small):
    app, p = small
    ids = p.analysed_ids()
    seen = []
    out = p.hear_btc(ids, lambda *a: seen.append(a))
    assert len(out.done) == 2 and len(out.failed) == 1 and seen[-1][1:] == (3, 3)
    assert p.unheard(ids, "btc") == [out.failed[0][0]] and p.unheard(ids, "tsumugi") == ids
    p.heard.save(out.done[0], "tsumugi", np.zeros((3, CLASSES)), 0.0, 12.5)
    Path(p.tracks()[out.done[0]].path).unlink()
    p.scan()                                                    # a song that is not found keeps its chords …
    assert p.heard.ids("btc") == set(out.done) and p.heard.ids("tsumugi") == {out.done[0]}
    p.forget([out.done[0]])                                     # … and takes them with it when it is forgotten
    assert p.heard.ids("btc") == {out.done[1]} and p.heard.ids("tsumugi") == set()
    assert p.networks().keys() == {"chords"}
    p.delete_networks("chords")
    assert not list(p.model_dir.iterdir()) and p.heard.ids("btc") == {out.done[1]}


def test_dialog(small, monkeypatch):
    from hz441.gui import runners
    from hz441.gui.chords_dialog import ChordsDialog, expected_speed, remember_speed
    from hz441.parts.run import Runner

    app, p = small
    card = Runner("card", "A card", "/there")
    found = [([], "")]
    monkeypatch.setattr(runners, "look_for_runners", lambda python, what: found[0] if what == "chords" else None)
    ids = p.analysed_ids()
    p.heard.save(ids[0], "btc", np.zeros((3, CLASSES)), 0.0, 10.0)
    d = ChordsDialog(p, ids)
    _wait(app, lambda: "PyTorch" in d.message.text())
    assert not d.start.isEnabled() and d.songs.text() == "3 of 3 to hear" and "new" not in d.windowTitle()
    assert "non-commercial" in d.about.text() and "MIT" in d.about.text() and d.about.text().count("downloaded once") == 2

    # Without PyTorch, the quick way.
    d.level.setCurrentIndex(1)
    assert d.start.isEnabled() and d.songs.text() == "2 of 3 to hear"
    assert "Tsumugi" not in d.about.text() and not d.form.isRowVisible(d.runs_on) and "about" in d.estimate.text()
    d.start.click()
    assert d.runner is None and d.track_ids == ids[1:]

    # With a card; the level chosen last is offered first.
    found[0] = ([card], "")
    d = ChordsDialog(p, ids)
    assert d.level.currentData() == "quick"
    d.level.setCurrentIndex(0)
    _wait(app, d.start.isEnabled)
    assert "not known yet" in d.estimate.text()
    remember_speed("tsumugi", card, 6000.0, 30.0)
    assert expected_speed("tsumugi", card, 5) == 200
    d.level.setCurrentIndex(1)
    d.level.setCurrentIndex(0)
    assert "of music: about 1 s" in d.estimate.text()
    d.start.click()
    assert d.runner == card and d.track_ids == ids
    for t in ids:
        for network in ("btc", "tsumugi"):
            p.heard.save(t, network, np.zeros((3, CLASSES)), 0.0, 10.0)
    d = ChordsDialog(p, ids)                                    # heard before the lowest notes were kept
    _wait(app, d.start.isEnabled)
    assert d.songs.text() == "3 of 3 to hear, all again, for the note under each chord"
    p.heard.save(ids[0], "lowest", np.zeros((3, NOTES)), 0.0, 10.0)
    p.heard.path(ids[1], "tsumugi").unlink()
    d = ChordsDialog(p, ids)
    _wait(app, d.start.isEnabled)
    assert d.songs.text() == "2 of 3 to hear, 1 again, for the note under each chord"
    d.level.setCurrentIndex(1)                                  # the quick way does not know them
    assert d.songs.text() == "0 of 3 to hear" and p.unheard(ids, "tsumugi") == ids[1:]
    for t in ids:
        for network in ("tsumugi", "lowest"):
            p.heard.save(t, network, np.zeros((3, 13 if network == "lowest" else CLASSES)), 0.0, 10.0)
    d.level.setCurrentIndex(0)
    d = ChordsDialog(p, ids)
    _wait(app, lambda: not d.runs_on.looking)
    assert not d.start.isEnabled() and "already" in d.estimate.text() and "again" not in d.songs.text()


@pytest.mark.slow("the whole window, and jobs")
def test_hearing_from_the_window(small, monkeypatch):
    """From the Library window's button to the stored chances, the failures said, and new songs offered."""
    import shiboken6

    from hz441.gui import app as gui
    from hz441.gui import song_work
    from hz441.gui.chords_dialog import ChordsDialog
    from hz441.parts.run import Runner
    from hz441.project import Project

    app, p = small
    monkeypatch.setattr("hz441.gui.runners.look_for_runners", lambda python, what: ([Runner("card", "A card")], ""))
    shown, heard, asked_for = [], [], []
    second = Project.hear_tsumugi
    monkeypatch.setattr(Project, "hear_tsumugi", lambda self, ids, *a: (asked_for.append(len(ids)), second(self, ids, *a))[1])

    def ask(dialog):
        shown.append(dialog)
        if not isinstance(dialog, ChordsDialog):
            return 0
        _wait(app, dialog.start.isEnabled)
        dialog.start.click()
        return dialog.result()

    monkeypatch.setattr(song_work, "ask", ask)
    w = gui.MainWindow(p)
    w.state.chordsHeard.connect(lambda: heard.append(1))
    nothing = {k: 0 for k in ("added", "updated", "removed", "analysed", "failed")} | {"fitted": []}
    try:
        _wait(app, lambda: not w.jobs.busy)
        ids = p.analysed_ids()
        w._library_updated(nothing)                             # they have joined, but nobody has asked for chords yet
        assert not shown
        w.show_library()
        hear = w.library_window.work.buttons["hear"]
        _wait(app, hear.isVisible)                              # (the window is there before the songs are)
        hear.click()
        assert w.jobs.busy and not hear.isVisible() and shown[0].parent() is w.library_window
        _wait(app, lambda: not w.jobs.busy and len(shown) == 2)
        assert len(p.heard.ids("btc")) == len(p.heard.ids("tsumugi")) == 2
        assert "Chords heard in 2 songs; 1 could not be" in w.statusBar().currentMessage()
        assert asked_for == [2] and len(heard) == 1              # (the second network is not asked for the one that could not be)
        assert shown[1].windowTitle() == "Files that could not be heard (1)"

        p.heard.delete(min(p.heard.ids("btc")))                 # now most have them, and so will these two, which join again
        lack = p.unheard(ids, "btc")
        p.choose(lack, False), p.choose(lack)
        w._library_updated(nothing)
        assert w.jobs.title == song_work.HEARING                # (without asking: as the last time)
        _wait(app, lambda: not w.jobs.busy and len(shown) == 3)
        assert shown[2].windowTitle() == "Files that could not be heard (1)"
        assert len(p.heard.ids("btc")) == 2 and len(heard) == 2 and p.library.joined("chords") == []
        hear.click()                                            # now for the one that cannot be heard, alone
        _wait(app, lambda: not w.jobs.busy and len(shown) == 5)
        assert "Chords heard in 0 songs; 1 could not be" in w.statusBar().currentMessage() and len(heard) == 2
    finally:
        w.close()
        shiboken6.delete(w)
