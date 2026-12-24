"""The networks that hear chords: their files read as plain numbers, BTC in NumPy, Tsumugi in windows."""

import importlib.util
import json
import pickle
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

from hz441.chords import CLASSES, KINDS, NO_CHORD, btc, models, tsumugi, weights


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
    y = engine.chances(x, lambda done, total: seen.append((done, total)))
    assert y.shape == (33 * tsumugi.RATE, CLASSES) and seen == [(0, 2), (1, 2), (2, 2)]
    assert np.allclose(np.exp(y).sum(1), 1, atol=1e-3)
    assert engine.chances(x[:, :5000]).shape == (4, CLASSES)
