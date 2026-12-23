"""A song in four parts: pieces and joins, the engines' ends, the model files. No network runs here: a made-up engine
stands for it."""

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hz441.audio import _load_soundfile, load_audio
from hz441.parts import PARTS, SAMPLE_RATE, engines, models
from hz441.parts.onnx_engine import OnnxEngine
from hz441.parts.scnet import HOP, N_FFT, istft, padding, separate, separate_blocks, starts, stft
from hz441.progress import Cancelled

SHARES = np.array([0.4, 0.3, 0.2, 0.1], np.float32)[:, None, None]


class Shares:
    """Gives every part a fixed share of the sound."""
    name = "made up"

    def __init__(self):
        self.lengths = []

    def separate(self, piece):
        self.lengths.append(piece.shape[1])
        return SHARES * piece


def noise(n, seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, (2, n)).astype(np.float32)


@pytest.mark.parametrize("n", [1, 99, 100, 101, 179, 181, 260, 1000, 1234])
def test_pieces_cover_the_song(n):
    piece, fade = 100, 20
    at = starts(n, piece, fade)
    assert at[0] == 0 and (n <= piece or at[-1] == n - piece)       # to the song's very end
    gaps = np.diff(at)
    assert (gaps > 0).all() and (gaps <= piece - fade).all()
    assert len(at) == 1 or len(at) == int(np.ceil((n - fade) / (piece - fade)))     # no more than needed


@pytest.mark.parametrize("n", [1, 99, 100, 101, 179, 181, 260, 1000, 1234])
def test_joined_pieces_give_the_song_back(n):
    x, engine = noise(n), Shares()
    blocks = list(separate_blocks(engine, x, piece=100, fade=20))
    assert all(b.shape[:2] == (len(PARTS), 2) for b in blocks)
    assert set(engine.lengths) == {100}                             # one length for all, whatever the song's
    assert np.allclose(np.concatenate(blocks, axis=2), SHARES * x, atol=1e-6)


def test_joins_are_smooth():
    """Pieces that disagree (each gives its own level) go over into each other little by little."""
    class Levels:
        name, k = "made up", 0

        def separate(self, piece):
            self.k += 1
            return np.full((4, 2, piece.shape[1]), self.k, np.float32)

    y = np.concatenate(list(separate_blocks(Levels(), noise(500), piece=100, fade=20)), axis=2)[0, 0]
    assert y[0] == 1 and y[-1] == starts(500, 100, 20).__len__()
    assert (np.diff(y) >= -1e-5).all() and np.diff(y).max() < 0.1


def test_progress_and_stopping():
    seen = []
    n = 60 * SAMPLE_RATE
    separate(Shares(), noise(n), lambda done, total: seen.append((done, total)))
    assert seen == [(k, len(starts(n))) for k in range(len(starts(n)) + 1)]

    def stop(done, total):
        if done == 1:
            raise Cancelled

    engine = Shares()
    with pytest.raises(Cancelled):
        separate(engine, noise(n), stop)
    assert len(engine.lengths) == 1


def test_only_stereo():
    for shape in ((1, 100), (2, 0)):
        with pytest.raises(ValueError):
            separate(Shares(), np.zeros(shape, np.float32))


@pytest.mark.parametrize("n", [N_FFT, 3 * HOP, 10 * HOP + 1, 28 * SAMPLE_RATE])
def test_spectrogram_there_and_back(n):
    x = noise(n)
    padded = np.pad(x, ((0, 0), (0, padding(n))))
    spec = stft(padded)
    assert spec.shape[1] == N_FFT // 2 + 1 and spec.shape[2] % 2 == 0      # frames: even, as the network wants
    assert np.allclose(istft(spec, n), x, atol=1e-6)


def test_onnx_engine_hands_over_the_spectrogram():
    """The channels, and the parts, in the network's order: a session that gives part k the sound times k."""
    class Session:
        def run(self, outputs, inputs):
            x = inputs["spec"]
            assert outputs is None and x.dtype == np.float32 and x.shape[:3] == (1, 4, N_FFT // 2 + 1)
            left, right = (np.stack([x[0, c], x[0, c + 1]], axis=-1) for c in (0, 2))
            return [np.stack([channel * k for k in range(4) for channel in (left, right)])]

    x = noise(20000)
    y = OnnxEngine("", session=Session()).separate(x)
    assert y.shape == (4, 2, 20000)
    for k in range(4):
        assert np.allclose(y[k], k * x, atol=1e-5)

    class Other:
        def run(self, outputs, inputs):
            return [np.zeros((4, 4, *inputs["spec"].shape[2:]), np.float32)]

    with pytest.raises(ValueError, match="unexpected shape"):       # not quietly read in the wrong order
        OnnxEngine("", session=Other()).separate(x)


def made_up_file(tmp_path, content=b"weights" * 1000, **changes):
    source = tmp_path / "there"
    source.write_bytes(content)
    return models.ModelFile(**{"name": "net.onnx", "url": source.as_uri(), "size": len(content),
                               "sha256": hashlib.sha256(content).hexdigest(), "about": ""} | changes)


def test_download_and_check(tmp_path):
    file, folder, seen = made_up_file(tmp_path), tmp_path / "models", []
    assert not models.is_present(file, folder)
    with pytest.raises(models.ModelError, match="not been downloaded"):
        models.checked(file, folder)
    path = models.download(file, folder, lambda *a: seen.append(a))
    assert models.is_present(file, folder) and models.checked(file, folder) == path
    assert seen[-1] == (file.size, file.size)
    seen.clear()
    models.download(file, folder, lambda *a: seen.append(a))
    assert not seen                                                 # there already
    path.write_bytes(b"x" * file.size)
    with pytest.raises(models.ModelError, match="damaged"):
        models.checked(file, folder)
    models.download(file, folder)                                   # damaged: fetched again
    assert models.checked(file, folder) == path


@pytest.mark.parametrize("changes", [{"sha256": "0" * 64}, {"size": 10}, {"size": 10**6}])
def test_unexpected_file_is_thrown_away(tmp_path, changes):
    folder = tmp_path / "models"
    with pytest.raises(models.ModelError, match="not the expected"):
        models.download(made_up_file(tmp_path, **changes), folder)
    assert not list(folder.iterdir())


def test_download_fails_or_stops_cleanly(tmp_path):
    folder = tmp_path / "models"
    with pytest.raises(models.ModelError, match="could not be downloaded"):
        models.download(made_up_file(tmp_path, url=(tmp_path / "nowhere").as_uri()), folder)

    def stop(done, total):
        raise Cancelled

    with pytest.raises(Cancelled):
        models.download(made_up_file(tmp_path), folder, stop)
    assert not list(folder.iterdir())


def test_model_files_are_pinned():
    for file in (models.SCNET_ONNX, models.SCNET_TORCH):
        assert file.url.startswith("https://") and len(file.sha256) == 64 and "/main/" not in file.url


def test_available_engines(monkeypatch, tmp_path):
    here = {"onnxruntime"}
    monkeypatch.setattr(engines, "find_spec", lambda name: name if name in here else None)
    assert [e.kind for e in engines.available()] == [engines.PROCESSOR]
    with pytest.raises(models.ModelError):                          # no file yet
        engines.open_engine(engines.available()[0], tmp_path)
    here.clear()
    assert engines.available() == []
    monkeypatch.setattr(engines, "card_name", lambda: "A card")
    assert [(e.kind, e.label) for e in engines.available()] == [(engines.CARD, "A card")]


def test_parts_need_only_numpy():
    """A Python made for a graphics card, without librosa or Qt, can load the package on its own."""
    folder = Path(importlib.util.find_spec("hz441.parts").origin).parent
    code = ("import sys, importlib.util as u; "
            f"s = u.spec_from_file_location('parts', {str(folder / '__init__.py')!r}, "
            f"submodule_search_locations=[{str(folder)!r}]); "
            "m = u.module_from_spec(s); sys.modules['parts'] = m; s.loader.exec_module(m); "
            "import parts.engines, parts.scnet, parts.models, parts.onnx_engine, parts.torch_engine; "
            "print([n for n in ('scipy', 'librosa', 'soundfile', 'PySide6', 'torch', 'onnxruntime', 'hz441') "
            "if n in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize("load", [load_audio, _load_soundfile])
def test_stereo_decoding(tmp_path, load):
    import soundfile as sf

    left, right = noise(8000)
    sf.write(tmp_path / "two.wav", np.stack([left, right], 1), 8000, subtype="FLOAT")
    sf.write(tmp_path / "one.wav", left, 8000, subtype="FLOAT")
    two = load(tmp_path / "two.wav", 8000, stereo=True)
    assert two.dtype == np.float32 and two.flags["C_CONTIGUOUS"] and np.allclose(two, [left, right], atol=1e-4)
    assert np.allclose(load(tmp_path / "one.wav", 8000, stereo=True), [left, left], atol=1e-4)
    assert load(tmp_path / "two.wav", 8000).shape == (8000,)
