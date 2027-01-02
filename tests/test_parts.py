"""A song in four parts: pieces and joins, the engines' ends, the model files. No network runs here: a made-up engine
stands for it."""

import hashlib
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from hz441 import Project
from hz441.audio import _load_soundfile, load_audio
from hz441.chords import CLASSES
from hz441.chords.store import ChordStore
from hz441.features.part_notes import HITS
from hz441.parts import PARTS, SAMPLE_RATE, engines, models, run
from hz441.parts.instruments import (
    BACK, BASS, DRUMS, EXCERPT, EXCERPTS, INSTRUMENTS, OUTPUTS, VOICE, choose, excerpts, fewest,
)
from hz441.parts.onnx_engine import OnnxEngine
from hz441.parts.pair import PIECE, Pair
from hz441.parts.scnet import HOP, N_FFT, istft, padding, separate, separate_blocks, starts, stft
from hz441.parts.voices import BACKING, LEAD_VOICE, SINGERS
from hz441.parts.store import STEP, Energies, PartsStore
from hz441.progress import Cancelled

from kept import save_parts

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
    for file in (models.SCNET_ONNX, models.SCNET_TORCH, models.MEGA53):
        assert file.url.startswith("https://") and len(file.sha256) == 64 and "/main/" not in file.url


def test_available_engines(monkeypatch, tmp_path):
    here = {"onnxruntime"}
    monkeypatch.setattr(engines, "find_spec", lambda name: name if name in here else None)
    assert [e.kind for e in engines.available()] == [engines.PROCESSOR]
    with pytest.raises(models.ModelError):                          # no file yet
        engines.open_engine(engines.PROCESSOR, tmp_path)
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
            "import parts.engines, parts.scnet, parts.models, parts.onnx_engine, parts.torch_engine, parts.store, "
            "parts.instruments, parts.mega, parts.pair; "
            "print([n for n in ('scipy', 'librosa', 'soundfile', 'PySide6', 'torch', 'onnxruntime', 'hz441') "
            "if n in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


# ----- the instruments of the rest -----


def outputs_of(**sounds):
    """What Mega 53 would give, (53, samples), of a mix of `sounds`, and the mix: each output silent but for those named."""
    out = np.zeros((len(OUTPUTS), len(next(iter(sounds.values())))))
    for name, sound in sounds.items():
        out[OUTPUTS.index(name.replace("_", "-"))] = sound
    return out


def products_of(outputs, mix):
    y = np.vstack([outputs, mix])
    return y @ y.T


def names(instruments):
    return {name: {OUTPUTS[o] for o in outputs} for name, outputs in instruments.items()}


def test_instruments_are_outputs():
    assert len(OUTPUTS) == len(set(OUTPUTS)) == 53 and len(INSTRUMENTS) == 13
    used = [o for outputs in INSTRUMENTS.values() for o in outputs]
    assert len(used) == len(set(used)) and not {VOICE, DRUMS, BASS} & set(used)     # no sound under two names


@pytest.mark.parametrize("samples", [1, EXCERPT - 1, EXCERPT, int(2.5 * EXCERPT), 6 * EXCERPT, 100 * EXCERPT + 7])
def test_excerpts_are_spread(samples):
    at = excerpts(samples)
    assert len(at) == max(1, min(EXCERPTS, samples // EXCERPT))
    assert at[0] >= 0 and (samples < EXCERPT or at[-1] + EXCERPT <= samples)
    assert (np.diff(at) >= EXCERPT - 1).all()                       # none is heard twice
    assert abs(at[0] - (samples - at[-1] - EXCERPT)) <= 1 or samples < EXCERPT      # as far from the start as from the end


def test_a_song_keeps_the_fewest_parts():
    """Sounds given twice, under a family's name or a neighbour's, are kept once; those too soft, or in no candidate, are not."""
    rng = np.random.default_rng(4)
    voice, drums, bass, sax, piano, soft = rng.normal(0, 1, (6, 20000)) * [[1], [1], [1], [0.8], [0.6], [0.05]]
    out = outputs_of(vocal=voice, drums=drums, bass=bass, saxophone=sax, clarinet=0.3 * sax, piano=piano,
                     synth=0.9 * piano, trumpet=soft)
    out[OUTPUTS.index("wind")], out[OUTPUTS.index("keys")] = sax, piano
    mix = voice + drums + bass + sax + piano + soft
    assert names(choose(products_of(out, mix))) == {"saxophone": {"saxophone"}, "piano": {"piano"}}
    assert choose(7.0 * products_of(out, mix)) == choose(products_of(out, mix))     # whatever the song's level
    assert choose(products_of(0 * out, 0 * mix)) == {}


def test_neighbours_are_one_instrument():
    """A trombone and a tuba are *low brass*, though each alone might be too little."""
    rng = np.random.default_rng(5)
    drums, trombone, tuba, flute = rng.normal(0, 1, (4, 20000)) * [[1], [0.13], [0.13], [0.13]]
    out = outputs_of(drums=drums, trombone=trombone, tuba=tuba, flute=flute)
    assert names(choose(products_of(out, drums + trombone + tuba + flute))) == {"low brass": {"trombone", "tuba"}}


def test_the_fewest_are_the_best_of_all_choices():
    """Against every subset of a few outputs that overlap."""
    from itertools import combinations

    rng, equal = np.random.default_rng(6), 0
    for _ in range(30):
        sources = rng.normal(0, 1, (4, 400))
        some = np.vstack([sources, sources[0] + sources[1], sources[2] + 0.5 * sources[3]]) + rng.normal(0, 0.3, (6, 400))
        mix = sources.sum(axis=0)
        g = products_of(some, mix)

        def cost(kept, some=some, mix=mix):
            return np.square(mix - some[list(kept)].sum(axis=0)).sum() / np.square(mix).sum() + 0.05 * len(kept)

        found = fewest(g, np.arange(6), 0.05)
        assert len(found) == len(set(found))
        best = min((cost(c) for k in range(7) for c in combinations(range(6), k)))
        assert cost(found) <= cost([]) and cost(found) < 1.6 * best
        equal += np.isclose(cost(found), best)
    assert equal >= 24                      # one change at a time finds nearly always the best


class Many:
    """Mega 53, made up: the output k is the sound times (k + 1) / 100; `song` is what it says of an excerpt."""
    def __init__(self, song=None):
        self.song, self.lengths = song, []

    def separate(self, piece, parts):
        self.lengths.append(piece.shape[1])
        return np.stack([sum((k + 1) / 100 for k in outputs) * piece for outputs in parts]).astype(np.float32)

    def products(self, piece):
        self.lengths.append(piece.shape[1])
        return self.song


def test_two_networks_add_up_to_the_song():
    """The drums of one, the mean of two basses, the voice of the other; the rest, and what is left of it, by difference."""
    x, many = noise(45 * SAMPLE_RATE), Many()
    asked = {"piano": INSTRUMENTS["piano"], "organ": INSTRUMENTS["organ"]}
    seen = []
    blocks = list(Pair(Shares(), many).separate_blocks(x, asked, lambda *a: seen.append(a)))
    y = np.concatenate(blocks, axis=2)
    assert y.shape == (len(PARTS) + 4, *x.shape) and seen[-1] == (3, 3) and set(many.lengths) == {PIECE}
    share = dict(zip([*PARTS, "piano", "organ", "left", BACKING], (y * x).sum(axis=(1, 2)) / (x * x).sum()))
    assert share["drums"] == pytest.approx(0.4, abs=1e-4)
    assert share["bass"] == pytest.approx((0.3 + (BASS + 1) / 100) / 2, abs=1e-4)
    assert share["voice"] == pytest.approx((VOICE + 1) / 100, abs=1e-4)
    assert share["piano"] == pytest.approx(sum((k + 1) / 100 for k in INSTRUMENTS["piano"]), abs=1e-4)
    assert share[BACKING] == pytest.approx((BACK + 1) / 100, abs=1e-4)
    assert np.allclose(y[:4].sum(axis=0), x, atol=1e-6)             # the four parts, the song
    assert np.allclose(y[4:-1].sum(axis=0), y[2], atol=1e-6)        # the instruments and what is left, the rest
    alone = np.concatenate(list(Pair(Shares(), Many()).separate_blocks(x, {})), axis=2)
    assert alone.shape[0] == 6 and np.array_equal(alone[4], alone[2])       # no instrument: all is left


def test_the_pair_hears_excerpts():
    rng = np.random.default_rng(7)
    drums, piano = rng.normal(0, 1, (2, 5000))
    many = Many(products_of(outputs_of(drums=drums, piano=piano), drums + piano))
    pair = Pair(Shares(), many)
    assert names(pair.instruments(noise(95 * SAMPLE_RATE))) == {"piano": {"piano"}}
    assert many.lengths == [EXCERPT] * EXCERPTS
    many.lengths.clear()
    pair.instruments(noise(1000))
    assert many.lengths == [EXCERPT]                                # a short song, filled up with silence


def test_the_pair_needs_both_files(tmp_path):
    with pytest.raises(models.ModelError, match="mega53.ckpt has not been downloaded"):
        engines.open_pair(tmp_path)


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


@pytest.mark.slow("decodes many excerpts")
def test_excerpts_of_ogg_start_on_time(tmp_path):
    """After a seek the first packet may be lost: about one start in fourteen came up to 23 ms late."""
    import soundfile as sf

    from hz441.audition import SR, decode_excerpt

    x = 0.5 * np.repeat(np.random.default_rng(0).uniform(-1, 1, 12 * SR // 40), 40).astype(np.float32)     # (survives the coding)
    sf.write(tmp_path / "x.ogg", np.stack([x, x], 1), SR, format="OGG", subtype="VORBIS")
    readers = (lambda start, length: load_audio(tmp_path / "x.ogg", SR, offset=start, duration=length),
               lambda start, length: decode_excerpt(tmp_path / "x.ogg", start, length)[:, 0] / 32768)
    for read in readers:
        whole = read(0.0, 12.0)
        for start in np.linspace(0.1, 9, 30):
            a = round(start * SR)
            y = read(a / SR, 1.0)
            assert len(y) == SR and np.abs(y - whole[a:a + SR]).max() < 0.001, start


# --- the store ----------------------------------------------------------------------


def test_energies_over_any_blocks():
    n = 5 * STEP + 1234
    x = noise(n)[None]
    want = [np.square(x[0, :, i:i + STEP]).mean() for i in range(0, n, STEP)]
    for cuts in ([n], [1, STEP - 1, STEP, 10, n], [3 * STEP + 7, n], [STEP, 2 * STEP, n]):
        e, at = Energies(n, 1), 0
        while at < n:
            size = cuts.pop(0) if len(cuts) > 1 else n
            e.add(x[:, :, at:at + size])
            at += size
        assert e.result().shape == (1, 6) and np.allclose(e.result()[0], want, rtol=1e-5)


def test_store(tmp_path):
    import soundfile as sf

    store, x = PartsStore(tmp_path), noise(3 * SAMPLE_RATE + 100)
    assert store.ids() == set() and not store.exists(1234) and store.size(1234) == 0
    store.save(1234, separate_blocks(Shares(), x), x, {"engine": "made up"})
    assert store.exists(1234) and store.ids() == {1234} and store.info(1234)["engine"] == "made up"
    assert store.info(1234)["duration"] == pytest.approx(x.shape[1] / SAMPLE_RATE)
    for k, part in enumerate(PARTS):
        y, rate = sf.read(store.sound(1234, part), always_2d=True)
        assert rate == SAMPLE_RATE and y.shape == (x.shape[1], 2)
        assert np.std(y) == pytest.approx(SHARES[k, 0, 0] * np.std(x), rel=0.1)       # each in its own file
    levels = store.levels(1234)
    assert levels.shape == (5, 31)
    assert np.allclose(np.sqrt(levels[:4] / levels[4]), SHARES[:, 0], atol=1e-4)      # the mix last
    assert 0 < store.size(1234) < 10**6 and store.size(1235) == 0

    # A song that fails half-way keeps what it had, and leaves nothing else.
    def broken():
        yield SHARES * x[:, :1000]
        raise RuntimeError("no more")

    with pytest.raises(RuntimeError, match="no more"):
        store.save(1234, broken(), x, {})
    with pytest.raises(ValueError, match="4 sounds separated instead of 6"):
        store.save(1234, separate_blocks(Shares(), x), x, {}, ["piano", "left"])
    with pytest.raises(ValueError, match="1000 samples"):
        store.save(5, iter([SHARES * x[:, :1000]]), x, {})
    assert store.ids() == {1234} and store.info(1234)["engine"] == "made up"
    assert not list(store.root.rglob("*.part"))

    (store.folder / "notes").mkdir()                    # not ours
    old = store.folder / "v0" / store.path(1234).relative_to(store.root)            # another version's
    old.mkdir(parents=True)
    (old / "bass.ogg").write_bytes(b"12345")
    size = store.size(1234)
    store.delete(99)
    assert old.is_dir() and store.exists(1234)
    store.delete(1234)
    assert not old.exists() and store.ids() == set() and size > 5 and (store.folder / "notes").is_dir()


def test_parts_follow_their_song(tmp_path):
    """Whatever happens to its file, a song keeps its parts until it is forgotten."""
    import soundfile as sf

    music = tmp_path / "music"
    music.mkdir()
    for name in ("a", "b", "c"):
        sf.write(music / f"{name}.wav", noise(4000 + 100 * ord(name)).T, 8000)
    p = Project(tmp_path / "data")
    p.add_source(music)
    p.scan()
    a, b, c = (next(t.id for t in p.tracks().values() if Path(t.path).stem == n) for n in "abc")
    x = noise(1000)
    for t in (a, b, c):
        save_parts(p.parts, t, SHARES * x, x)
    sf.write(music / "d.wav", noise(4900).T, 8000)
    p.scan()
    [d] = p.tracks().keys() - {a, b, c}
    assert p.to_separate([a, b, c, d, 77]) == [d]                # (77 is no song)
    sf.write(music / "b.wav", noise(5000).T, 8000)
    (music / "c.wav").unlink()
    p.scan()
    assert p.parts.ids() == {a, b, c} and p.lost() == [b, c]
    p.forget([c])
    assert p.parts.ids() == {a, b}
    p.remove_source(music)
    assert p.parts.ids() == set()
    p.close()


# --- the notes of the parts ----------------------------------------------------------

def test_notes_of_a_part_as_of_the_mix(project):
    """The whole mix taken for a part gives what the analysis stored: the same estimate over the same beats."""
    from hz441.features.part_notes import beat_notes

    for tid in project.analysed_ids()[:2]:
        song = project.store.load(tid)
        x = load_audio(project.tracks()[tid].path, project.cfg.sample_rate)
        found = beat_notes(x, project.cfg, song.times, song.durations, song.frame_song["tuning"])
        for name in ("notes", "pitch"):
            assert np.allclose(found[name], song[name], atol=1e-3), name
        short = beat_notes(x[:-600], project.cfg, song.times, song.durations, song.frame_song["tuning"])
        assert short["notes"].shape == song["notes"].shape                  # a frame fewer


@pytest.mark.slow("reads notes in processes")
def test_notes_of_the_parts(project, tmp_path):
    """Read in processes, kept in the parts' folder, out of date when the song is analysed again."""
    import os
    import shutil

    from hz441.features.part_notes import PITCHED, part_notes, read_notes, unread
    from hz441.features.store import FeatureStore

    a, b, c = project.analysed_ids()[:3]
    key, tracks = project.cfg.key, project.tracks()
    features, parts = FeatureStore(tmp_path, project.cfg), PartsStore(tmp_path)
    for tid in (a, b):
        features.path(tid).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(project.store.path(tid), features.path(tid))
        x = load_audio(tracks[tid].path, SAMPLE_RATE, stereo=True)
        save_parts(parts, tid, SHARES * x, x)
    x = noise(1000)
    save_parts(parts, c, SHARES * x, x)
    assert unread(parts, features, [a, b, c, 999]) == [a, b]                # c has not been analysed
    parts.sound(b, "voice").write_bytes(b"not music")
    seen = []
    done, failed = read_notes([tracks[a], tracks[b]], tmp_path, project.cfg, workers=1,
                              progress=lambda *at: seen.append(at))
    assert done == [a] and [t for t, _ in failed] == [b] and seen == [(1, 2), (2, 2)]
    assert unread(parts, features, [a, b, c]) == [b]
    song = features.load(a)
    found = part_notes(parts, a, project.cfg, song.n_segments)
    assert set(found) == set(PITCHED) and part_notes(parts, a, project.cfg, song.n_segments - 1) is None
    # Each part is the mix, quieter: the same notes, by as much. (These songs are mono and parts are stereo, which ffmpeg
    # makes mono 3 dB louder, as it does with a stereo song.)
    song.groups["notes"] = song["notes"] * np.sqrt(2)
    strong = song["notes"] > 0.2 * song["notes"].max()
    for part, share in (("bass", 0.3), ("rest", 0.2), ("voice", 0.1)):
        assert found[part]["notes"].dtype == np.float32
        assert np.median(found[part]["notes"][strong] / song["notes"][strong]) == pytest.approx(share, rel=0.05)
    assert not list(parts.path(a).glob("*tmp*"))

    os.utime(features.path(a))                                              # analysed again
    assert unread(parts, features, [a]) == [a]
    parts.save_notes(a, "another", {"bass_notes": np.zeros((3, 84))})       # only one analysis's are kept
    assert parts.notes(a, key) is None and parts.notes(a, "another")["bass_notes"].shape == (3, 84)
    (parts.path(a) / f"notes-{key}.npz").write_bytes(b"cut short")
    assert parts.notes(a, key) is None and part_notes(parts, a, project.cfg, song.n_segments) is None
    parts.delete(a)
    with pytest.raises(OSError):
        parts.save_notes(a, key, {})
    assert not parts.path(a).exists()                                       # a song removed meanwhile stays so


# --- many songs, in other processes -------------------------------------------------

# The real worker, with an engine that shares the sound out; songs named so make it fail, crash or take long.
MADE_UP_WORKER = """
import os, sys, time, types
folder = {folder!r}
package = types.ModuleType("hz441"); package.__path__ = [folder]; sys.modules["hz441"] = package
from hz441 import audio
from hz441.parts import engines, worker
import numpy as np
load = audio.load_audio

def load_audio(path, *args, **kwargs):
    print("a library that chatters")
    name = os.path.basename(path)
    if "crash" in name: print("bad driver", file=sys.stderr, flush=True); os._exit(3)
    if "long" in name: time.sleep(60)
    return load(path, *args, **kwargs)

class Shares:
    name = "made up"
    def separate(self, piece):
        return np.array([.4, .3, .2, .1], np.float32)[:, None, None] * piece

def open_engine(kind, models, threads):
    if os.path.basename(models) == "nothing": raise RuntimeError("no such card")
    return Shares()

class Mega:
    def separate(self, piece, parts):
        from hz441.parts.instruments import BACK
        return np.stack([(0.04 if outputs == (BACK,) else 0.1) * piece for outputs in parts])
    def products(self, piece):
        from hz441.parts.instruments import DRUMS, INSTRUMENTS, OUTPUTS
        y = np.zeros((len(OUTPUTS) + 1, 2)); y[DRUMS, 0] = y[INSTRUMENTS["organ"][0], 1] = 1; y[-1] = 1
        return y @ y.T

def open_pair(models):
    from hz441.parts.pair import Pair
    return Pair(Shares(), Mega())

audio.load_audio, engines.open_engine, engines.open_pair = load_audio, open_engine, open_pair
worker.main()
"""


@pytest.fixture
def songs(tmp_path):
    """A made-up worker and a function that writes songs: name -> (track id, path)."""
    import soundfile as sf

    script = tmp_path / "worker.py"
    script.write_text(MADE_UP_WORKER.format(folder=str(Path(run.__file__).parents[1])))

    def make(*names):
        out = []
        for i, name in enumerate(names, 1):
            path = tmp_path / f"{name}.wav"
            if "bad" in name:
                path.write_text("not audio")
            else:
                sf.write(path, noise(SAMPLE_RATE, i).T, SAMPLE_RATE)
            out.append((i, str(path)))
        return out

    return script, make


CPU = run.Runner(engines.PROCESSOR, "the processor")


def test_many_songs(tmp_path, songs):
    script, make = songs
    seen = []
    out = run.separate_songs(make("one", "two", "bad", "four", "five"), tmp_path / "data", CPU, tmp_path,
                             lambda *a: seen.append(a), workers=2, worker=script)
    assert sorted(out.done) == [1, 2, 4, 5] and [t for t, _ in out.failed] == [3]
    assert "DecodeError" in out.failed[0][1]
    assert PartsStore(tmp_path / "data").ids() == {1, 2, 4, 5}
    assert seen[0] == (run.STAGE, 0, 5) and seen[-1] == (run.STAGE, 5, 5)
    assert PartsStore(tmp_path / "data").info(1)["model"] == models.SCNET_ONNX.sha256


def test_songs_with_their_instruments(tmp_path, songs):
    """Separated again, a song keeps what it had until the new parts are whole."""
    script, make = songs
    both, data = make("one", "two"), tmp_path / "data"
    run.separate_songs(both, data, CPU, tmp_path, worker=script)
    store = PartsStore(data)
    assert store.ids() == {1, 2} and store.with_instruments() == set() and store.instruments(1) == ()
    out = run.separate_songs(both[:1], data, run.Runner(engines.CARD, "A card"), tmp_path, worker=script, instruments=True)
    assert out.done == [1] and store.ids() == {1, 2} and store.with_instruments() == {1}
    assert store.instruments(1) == ("organ", "left") and store.sound(1, "organ").is_file() and store.sound(1, "left").is_file()
    info = store.info(1)
    assert info["outputs"] == {"organ": ["organ"]} and info["engine"] == engines.CARD
    assert (info["model"], info["instruments_model"]) == (models.SCNET_TORCH.sha256, models.MEGA53.sha256)
    levels, own = store.levels(1), store.instrument_levels(1)
    assert levels.shape == (5, 10) and own.shape == (2, 10)
    share = np.sqrt(np.concatenate([levels[:4], own]) / levels[4])          # drums, bass, rest, voice; the organ, what is left
    assert np.allclose(share, np.array([0.4, 0.2, 0.3, 0.1, 0.1, 0.2])[:, None], atol=1e-3)


def test_a_crash_costs_one_song(tmp_path, songs):
    script, make = songs
    out = run.separate_songs(make("one", "crash", "three"), tmp_path / "data", CPU, tmp_path, workers=1, worker=script)
    assert out.done == [1, 3] and out.failed == [(2, "the separation stopped at this song: bad driver")]


def test_gives_up_when_nothing_works(tmp_path, songs):
    script, make = songs
    with pytest.raises(run.SeparationError, match="the processor: RuntimeError: no such card"):
        run.separate_songs(make("one", "two"), tmp_path / "data", CPU, tmp_path / "nothing", workers=1, worker=script)
    with pytest.raises(run.SeparationError, match="first 3 songs all failed"):
        run.separate_songs(make(*(f"bad{i}" for i in range(6))), tmp_path / "data", CPU, tmp_path, workers=1,
                           worker=script)
    few = run.separate_songs(make("bad1", "bad2", "bad3"), tmp_path / "data", CPU, tmp_path, workers=1, worker=script)
    assert len(few.failed) == 3                         # all of them: said one by one


def test_stopping_is_immediate_and_keeps_what_is_done(tmp_path, songs):
    script, make = songs
    stop, since = [], []

    def progress(stage, done, total):
        if stop:
            since.append(time.monotonic())
            raise Cancelled

    with pytest.raises(Cancelled):
        run.separate_songs(make("one", "long", "three"), tmp_path / "data", CPU, tmp_path, progress, workers=1,
                           worker=script, on_done=stop.append)
    assert time.monotonic() - since[0] < 5              # the long song was not waited for
    store = PartsStore(tmp_path / "data")
    assert store.ids() == {1} and not list(store.root.rglob("*.part"))


def test_one_song_reports_its_pieces(tmp_path, songs):
    script, make = songs
    seen = []
    run.separate_songs(make("one"), tmp_path / "data", CPU, tmp_path, lambda *a: seen.append(a), worker=script)
    assert (run.STAGE + " (pieces)", 1, 1) in seen
    assert run.separate_songs([], tmp_path / "data", CPU, tmp_path).done == []


def test_share_out():
    assert run.share_out(engines.CARD, 100) == (run.CARD_WORKERS, 1) and run.share_out(engines.CARD, 1) == (1, 1)
    assert run.share_out(engines.PROCESSOR, 100, cores=20, memory=60) == (12, 1)
    assert run.share_out(engines.PROCESSOR, 1, cores=20, memory=60) == (1, 12)
    assert run.share_out(engines.PROCESSOR, 100, cores=8, memory=9) == (2, 2)
    assert run.share_out(engines.PROCESSOR, 100, cores=2, memory=1) == (1, 1)
    assert run.free_memory() > 0


def test_probe(tmp_path):
    found = run.probe()                                 # the real worker, in this Python
    assert {r.kind for r in found} <= {engines.CARD, engines.PROCESSOR}
    assert all(r.python == sys.executable for r in found)
    assert (engines.PROCESSOR in {r.kind for r in found}) == (importlib.util.find_spec("onnxruntime") is not None)
    for python in (tmp_path / "nowhere", __file__):
        with pytest.raises(run.SeparationError, match="could not be used"):
            run.probe(str(python))


# --- who plays ----------------------------------------------------------------------


def made_up_levels(seconds=20):
    """Drums all along, a voice for the second half, no bass; the rest 20 dB under the drums, too quiet to matter."""
    levels = np.zeros((5, seconds * 10), np.float32)
    levels[0] = 0.01
    levels[2] = 1e-4
    levels[3, seconds * 5:] = 0.04
    levels[4] = levels[:4].sum(axis=0)
    return levels


def test_levels_by_beat():
    from hz441.analysis.parts import FLOOR, over_beats, song_power

    levels = made_up_levels()
    times, durations = np.array([0.0, 0.55, 9.75, 12.0, 25.0]), np.array([0.55, 0.5, 0.5, 0.333, 1.0])
    db = over_beats(levels, times, durations)
    song = 10 * np.log10(song_power(levels))
    assert db.shape == (4, 5) and song_power(levels) == pytest.approx(0.0301, rel=1e-3)
    assert np.allclose(db[0, :4], 10 * np.log10(0.01) - song, atol=1e-3)
    assert (db[1] == FLOOR).all() and (db[3, :2] == FLOOR).all()
    assert db[3, 3] == pytest.approx(10 * np.log10(0.04) - song, abs=1e-3)
    assert db[3, 2] == pytest.approx(db[3, 3] - 10 * np.log10(2), abs=1e-3)     # half the beat: half the power
    assert (db[:, 4] == FLOOR).all()                                            # past the end
    assert (over_beats(np.zeros((5, 10), np.float32), times[:1], durations[:1]) == FLOOR).all()


def test_shares(tmp_path):
    from hz441.analysis.parts import library_shares, plays, shares
    from hz441.analysis.song_stats import KEYS

    levels = made_up_levels()
    assert plays(levels).shape == (4, 40)
    assert shares(levels) == {"voice_share": 0.5, "drums_share": 1.0, "bass_share": 0.0}
    assert plays(levels[:, :13]).shape == (4, 3)                    # a last window that is cut short
    for empty in (np.zeros((5, 20), np.float32), np.zeros((5, 0), np.float32)):
        assert all(np.isnan(v) for v in shares(empty).values())
    store, x = PartsStore(tmp_path), noise(SAMPLE_RATE)
    for t in (3, 4):
        save_parts(store, t, np.array([1, 0, 0, 0], np.float32)[:, None, None] * x, x)
    (store.path(4) / "levels.npy").write_bytes(b"damaged")
    found = library_shares(store, [1, 3, 4])
    assert {key: by for key, by in found.items() if by} == {"voice_share": {3: 0.0}, "drums_share": {3: 1.0}, "bass_share": {3: 0.0}}
    assert set(found) < set(KEYS)


def test_how_many_songs_have_each_instrument(tmp_path):
    from hz441.analysis.parts import players

    store, x = PartsStore(tmp_path), noise(3 * SAMPLE_RATE)
    store.save(3, [SHARES * x], x, {})                              # the four parts alone
    for tid in (4, 5, 6):
        save_with_instruments(store, tid, x)
    names = store.instruments(4)
    (store.path(6) / "info.json").write_text("damaged")
    found = players(store, [3, 4, 5, 6, 7])
    assert names[-1] == "left" and found == dict.fromkeys(names[:-1], 2) and not players(store, [3])


def test_shares_of_the_families(tmp_path):
    """Of instruments, together where a family has several; a family not found is not known when much of the song has no name."""
    from hz441.analysis.parts import FAMILIES, KINDS, family_shares, library_shares
    from hz441.parts.instruments import INSTRUMENTS

    assert set(INSTRUMENTS) == {name for kind, names in KINDS.items() if kind != "voice" for name in names}
    names, steps = ("trumpet", "saxophone", "piano", "percussion", "left"), 200
    levels = np.full((6, steps), 1e-7, np.float32)
    levels[0, :50] = levels[1, 50:100] = levels[2, 100:120] = levels[3] = 0.01
    levels[-1] = 0.03
    known = {"winds_share": 0.5, "guitars_share": 0.0, "keyboards_share": 0.1, "strings_share": 0.0}
    assert family_shares(levels, names) == pytest.approx(known)
    levels[-2] = 0.006                                              # a fifth of the song
    found = family_shares(levels, names)
    assert {key for key, v in found.items() if np.isnan(v)} == {"guitars_share", "strings_share"}
    assert found["winds_share"] == 0.5 and found["keyboards_share"] == pytest.approx(0.1)
    assert all(np.isnan(v) for v in family_shares(np.zeros((6, steps), np.float32), names).values())

    store, x = PartsStore(tmp_path), noise(3 * SAMPLE_RATE)
    store.save(3, [SHARES * x], x, {})                              # the four parts alone
    save_with_instruments(store, 4, x)
    save_with_instruments(store, 5, x)
    (store.path(5) / "instruments.npy").write_bytes(b"damaged")
    found = library_shares(store, [3, 4, 5])
    assert set(found["voice_share"]) == {3, 4, 5}
    assert {key: found[key] for key in FAMILIES} == {"winds_share": {4: 1.0}, "guitars_share": {4: 0.0},
                                                    "keyboards_share": {4: 1.0}, "strings_share": {4: 0.0}}


def test_part_tracks(project, tmp_path):
    from helpers import ids_by_label
    from hz441.analysis.timeline import SongContext, needs_frames, smooth, song_series, track_label

    emb = project.load_embedding("all")
    tid = ids_by_label(project, emb)["mixed"]
    store = PartsStore(tmp_path)
    x = load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True)

    def context():
        return SongContext(tid, emb, lambda n: emb, lambda n: None, project.store, parts=store)

    for key in ("parts", "part:voice"):                             # not separated: nothing, not silence
        s = song_series(key, context())
        assert np.isnan(s.values).all() and np.isnan(smooth(s, 4.0).values).all() and not needs_frames(key)
    store.save(tid, separate_blocks(Shares(), x), x, {})
    n = emb.rows(tid).stop - emb.rows(tid).start
    who = song_series("parts", context())
    assert who.kind == "image" and who.values.shape == (n, 4) and who.rows == ["Drums", "Bass", "The rest", "Voice"]
    for part, share in zip(PARTS, SHARES.ravel()):
        s = song_series(f"part:{part}", context())
        assert s.kind == "curve" and np.array_equal(s.values, who.values[:, ["drums", "bass", "rest", "voice"].index(part)])
        assert np.median(s.values) == pytest.approx(20 * np.log10(share), abs=3)    # beside the song's loudness
    assert [track_label(k) for k in ("parts", "part:voice", "part:rest")] == ["Who plays", "Voice part", "The rest"]


def save_with_instruments(store, tid, x, names=("saxophone", "piano"), backing=None):
    """The song in its four parts, `SHARES` of it, and the rest in halves: these instruments' and what is left. `backing`: the share of
    the backing voices, if they were looked for."""
    each = SHARES[PARTS.index("rest")] / (len(names) + 1)
    more = [each * x] * (len(names) + 1) + ([] if backing is None else [np.float32(backing) * x])
    save_parts(store, tid, np.concatenate([SHARES * x, np.stack(more)]), x, instruments=[*names, "left"], backing=backing is not None)


def test_hits_of_the_drums():
    """Each on its place of the beat and in its band; noise in a pause is none."""
    from hz441.features.hits import PLACES, beat_hits

    rate, beat, n = 22050, 0.5, 24
    rng, t = np.random.default_rng(1), np.arange(1300) / 22050
    kick = np.sin(2 * np.pi * 70 * t) * np.exp(-30 * t)
    hat = np.diff(rng.normal(0, 0.3, len(t) + 1)) * np.exp(-80 * t)
    x = rng.normal(0, 1e-5, int((n + 1) * beat * rate))
    for b in range(4, n):                       # the kick on the beat, the hat on its second half and its last twelfth
        for sound, place in ((kick, 0), (hat, 6), (hat, 11)):
            i = round((b + place / PLACES) * beat * rate)
            x[i:i + len(t)] += sound
    times = np.arange(n) * beat
    hits = beat_hits(x, rate, times, np.full(n, beat))
    assert hits.shape == (n, 3, PLACES) and not hits[:3].any()
    played = hits[5:]
    assert (played[:, 0].argmax(1) == 0).all() and set(np.argsort(played[:, 2], axis=1)[:, -2:].ravel()) == {6, 11}
    assert played[:, 2, 6].min() > 4 * played[:, 2, [3, 4, 8, 9]].max() and played[:, 0, 0].min() > 10
    assert np.allclose(beat_hits(0.01 * x, rate, times, np.full(n, beat)), hits, atol=0.05)              # however loud
    assert not beat_hits(np.zeros(9000), rate, times, np.full(n, beat)).any()                           # and past the end
    assert beat_hits(x, rate, times[:0], times[:0]).shape == (0, 3, PLACES)


@pytest.mark.slow("reads notes in processes")
def test_notes_of_the_instruments(project, tmp_path):
    """Read with those of the parts, and asked for by name; where only some are missing, the others stay."""
    import shutil

    from hz441.features.hits import PLACES
    from hz441.features.part_notes import PITCHED, drum_hits, part_notes, read_song, unread
    from hz441.features.store import FeatureStore

    tid, key = project.analysed_ids()[0], project.cfg.key
    features, parts = FeatureStore(tmp_path, project.cfg), PartsStore(tmp_path)
    features.path(tid).parent.mkdir(parents=True)
    shutil.copy(project.store.path(tid), features.path(tid))
    save_with_instruments(parts, tid, load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True))
    beats = features.load(tid).n_segments
    parts.save_notes(tid, key, {f"{p}_{g}": np.zeros((beats, 84)) for p in PITCHED for g in ("notes", "pitch")})
    assert unread(parts, features, [tid]) == [tid] and part_notes(parts, tid, project.cfg, beats, ("piano",)) is None
    assert read_song(tid, "", str(tmp_path), project.cfg).ok and unread(parts, features, [tid]) == []
    kept = part_notes(parts, tid, project.cfg, beats)
    assert set(kept) == set(PITCHED) and not any(v["notes"].any() for v in kept.values())
    hits = drum_hits(parts, tid, project.cfg, beats)
    assert hits.shape == (beats, 3, PLACES) and hits.any() and drum_hits(parts, tid, project.cfg, beats - 1) is None
    without = {name: v for name, v in parts.notes(tid, key).items() if name != HITS}
    parts.save_notes(tid, key, without)
    assert unread(parts, features, [tid]) == [tid] and drum_hits(parts, tid, project.cfg, beats) is None
    assert read_song(tid, "", str(tmp_path), project.cfg).ok and np.array_equal(drum_hits(parts, tid, project.cfg, beats), hits)
    parts.save_notes(tid, key, {name: v[1:] for name, v in without.items()})                # other beats: all of them again
    assert read_song(tid, "", str(tmp_path), project.cfg).ok and part_notes(parts, tid, project.cfg, beats)["rest"]["notes"].any()
    found = part_notes(parts, tid, project.cfg, beats, ("rest", "saxophone", "piano"))
    assert list(found) == ["rest", "saxophone", "piano"] and not any("left" in n for n in parts.notes_names(tid, key))
    strong = found["rest"]["notes"] > 0.2 * found["rest"]["notes"].max()        # a third of the rest: the same notes, quieter
    assert np.median(found["piano"]["notes"][strong] / found["rest"]["notes"][strong]) == pytest.approx(1 / 3, rel=0.05)


def test_instruments_under_the_rest(project, tmp_path):
    """*Who plays* of a song shown alone has its instruments; of one among others, the four parts."""
    from dataclasses import replace

    from helpers import ids_by_label
    from hz441.analysis.parts import from_top, label
    from hz441.analysis.timeline import SongContext, song_series

    assert from_top(()) == ["voice", "rest", "bass", "drums"]
    assert [label(p) for p in from_top(["low brass", "left"])] == ["Voice", "The rest", "Low brass", "What is left", "Bass", "Drums"]
    assert [label(p) for p in from_top(["piano", LEAD_VOICE, BACKING])] == ["Voice", "Lead voice", "Backing voices", "The rest", "Piano", "Bass",
                                                                            "Drums"]
    emb = project.load_embedding("all")
    tid = ids_by_label(project, emb)["mixed"]
    store = PartsStore(tmp_path)
    x = load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True)
    ctx = SongContext(tid, emb, lambda n: emb, lambda n: None, project.store, parts=store, alone=True)
    assert song_series("parts", ctx).values.shape[1] == 4 and np.isnan(song_series("parts", ctx).values).all()
    save_with_instruments(store, tid, x)
    assert store.has(tid, "piano") and store.has(tid, "voice") and not store.has(tid, "organ") and not store.has(77, "voice")
    who = song_series("parts", replace(ctx, _cache={}))
    assert who.rows == ["Drums", "Bass", "· What is left", "· Piano", "· Saxophone", "The rest", "Voice"]
    assert who.values.shape == (len(ctx.beat_times), 7)
    assert np.allclose(who.values[:, 5] - who.values[:, 3], 20 * np.log10(3), atol=0.1)       # a third of the rest's sound
    others = song_series("parts", replace(ctx, _cache={}, alone=False))
    assert others.rows == ["Drums", "Bass", "The rest", "Voice"] and np.array_equal(others.values, who.values[:, [0, 1, 5, 6]])


def test_levels_of_everybody(project, tmp_path):
    """The four parts and then the instruments, beside the loudness of the whole song; the parts alone where there is no more."""
    from hz441.analysis.parts import PLAYS, over_beats, song_levels

    store, emb = PartsStore(tmp_path), project.load_embedding("all")
    tid = int(emb.track_ids[0])
    beats = emb.times[emb.rows(tid)], emb.durations[emb.rows(tid)]
    x = load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True)
    store.save(tid, separate_blocks(Shares(), x), x, {})
    names, alone = song_levels(store, tid, *beats)
    assert names == PARTS and alone.shape == (4, len(beats[0])) and np.allclose(alone, over_beats(store.levels(tid), *beats))
    save_with_instruments(store, tid, x)
    names, levels = song_levels(store, tid, *beats)
    assert names == (*PARTS, *store.instruments(tid)) and len(levels) == len(names) > 4 and np.allclose(levels[:4], alone, atol=0.01)
    rest = alone[PARTS.index("rest")]
    assert np.allclose(levels[4:, rest > PLAYS / 2], rest[rest > PLAYS / 2] - 20 * np.log10(3), atol=0.1)     # a third of its sound each


def test_river_of_the_band():
    """As wide as each is loud, in one order; round the middle; the shares fill the height, but not in silence."""
    from hz441.analysis.parts import FLOOR
    from hz441.analysis.river import ORDER, banks, between, full_width, softened, streams, widths
    from hz441.gui.part_colours import COLOURS

    assert set(ORDER) == set(COLOURS) - {LEAD_VOICE}
    got = widths(np.array([0, -20, FLOOR, np.nan]))
    assert got[:3] == pytest.approx([1, 0.1, 0]) and np.isnan(got[3])
    n = 200
    level = {"voice": np.full(n, FLOOR), "rest": np.zeros(n), "bass": np.full(n, -6.0206), "drums": np.full(n, -20.0)}
    assert streams(level)[0] == ["drums", "bass", "rest", "voice"]
    level["voice"][100:150] = 0.0
    level |= {"piano": level["rest"] - 6.0206, "left": level["rest"] - 6.0206}      # its instruments take the place of the rest
    names, width = streams(level)
    assert names == ["drums", "bass", "left", "piano", "voice"] and width.shape == (n, 5)
    for v in level.values():
        v[180:] = -28.0                         # nearly silent
    names, width = streams(level)
    soft, full = softened(width, 1.5), full_width(width)
    assert full == pytest.approx(2.6, rel=0.01) and soft[125] == pytest.approx([0.1, 0.5, 0.5, 0.5, 1], abs=0.01)
    assert np.allclose(between(soft, np.array([125, 125.5])), soft[125], atol=1e-3)
    wide, shares = banks(soft, full, False), banks(soft, full, True)
    assert np.allclose(wide[0] + wide[-1], 1) and np.allclose(shares[0] + shares[-1], 1) and (np.diff(wide, axis=0) >= 0).all()
    assert np.diff(wide[:, 50]) == pytest.approx(np.array([0.1, 0.5, 0.5, 0.5, 0]) / full, abs=0.01)
    assert np.ptp(shares[:, 50]) == pytest.approx(1) and np.ptp(wide[:, 50]) < 0.7 and np.ptp(shares[:, -1]) == pytest.approx(1)
    assert np.ptp(banks(soft / 20, full, True)[:, 50]) < 0.6
    assert banks(softened(np.full((9, 2), np.nan), 1.5), 1.0, True) == pytest.approx(0.5)       # not separated: no river


def test_river_drawn():
    """The names stand on their streams where there is room; the mouse tells who, how loud and how much of all."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    from hz441.gui.river import RiverShape, key_text
    from hz441.gui.song_shape import ShapeItem

    app = QApplication.instance() or QApplication([])
    names, width = ["drums", "saxophone", "trumpet"], np.zeros((240, 3))
    width[:, 0], width[:120, 1], width[120:, 2] = 0.1, 1.0, 0.9
    river = ShapeItem(RiverShape(np.arange(240) / 2, width, names, 120.0, shares=True))
    view = pg.PlotWidget()
    try:
        view.resize(1100, 160)
        view.addItem(river)
        view.setYRange(0, 1, padding=0)
        view.show()

        def drawn(start, end):
            view.setXRange(start, end, padding=0)
            app.processEvents()
            view.grab()
            for name, x, y in river.laid.names:              # each on its own stream
                at = view.plotItem.vb.mapSceneToView(pg.Point(x, y))
                assert river.drawn.streams[river.drawn.at(at.x(), at.y(), river.pixel())] == name
            return [name for name, _x, _y in river.laid.names]

        assert set(drawn(0, 120)) == {"saxophone", "trumpet"}                       # the drums' stream is lower than their name
        assert drawn(0, 40) == ["saxophone"] * 3 and set(drawn(80, 120)) == {"trumpet"}
        assert river.describe(20.2, 0.6) == "Saxophone, 0 dB, 91 % of the band"
        assert river.describe(20.2, 0.02) == "Drums, −20 dB, 9 % of the band"
        assert river.describe(60.2, 0.4).startswith("Saxophone, not playing") and river.describe(130, 0.5) == ""
        text = key_text("River", names, width)
        assert text.index("Trumpet") < text.index("Saxophone") < text.index("Drums") and "River" in text
        assert "Trumpet" not in key_text("River", names, width * [1, 1, 0])
    finally:
        view.close()


def made_up_notes(n):
    """Notes of n beats as `PartsStore.save_notes` keeps them: a voice, a bass and triads on C, F and A minor."""
    from helpers import leaky_energy

    chord = np.array([0, 5, 21])[np.arange(n) // 8 % 3]
    root, beats = chord % 12, np.arange(n)
    notes = {part: np.full((n, 84), 1e-4, np.float32) for part in ("bass", "rest", "voice")}
    notes["bass"][beats, 12 + root] = 1                             # C2 …
    for step in (0, np.where(chord >= 12, 3, 4), 7):
        notes["rest"][beats, 36 + (root + step) % 12] = 1
    notes["voice"][beats, 36 + (root + 7) % 12] = 1                 # sings the fifth, over C4
    out = {f"{part}_notes": v for part, v in notes.items()}
    out.update({f"{part}_pitch": leaky_energy(v) for part, v in notes.items()})
    return chord, out


@pytest.mark.slow("reads notes in processes")
def test_lines_and_chords(project, tmp_path):
    """The tune from the voice, the bass note from the bass and the chords of the three, once the song is separated."""
    from helpers import ids_by_label
    from hz441.analysis.harmony import NONE
    from hz441.analysis.timeline import LEADS, SongContext, needs_frames, reads_parts, resample, song_series
    from hz441.features.frames import analyse_file
    from hz441.features.part_notes import add_part_frames

    emb = project.load_embedding("all")
    tid = ids_by_label(project, emb)["mixed"]
    path = project.tracks()[tid].path
    store, x = PartsStore(tmp_path), load_audio(path, SAMPLE_RATE, stereo=True)
    n = emb.rows(tid).stop - emb.rows(tid).start

    def context(frames=None):
        return SongContext(tid, emb, lambda n: emb, lambda n: None, project.store, frames, store)

    assert all(reads_parts(k) for k in ("tune", "bass_note", "chords", "parts", "part:bass")) and not reads_parts("notes")
    assert needs_frames("tune") and needs_frames("bass_note") and not needs_frames("chords")
    mix = {key: song_series(key, context()) for key in ("tune", "bass_note", "chords")}
    assert np.isfinite(mix["tune"].values).any() and np.isfinite(mix["bass_note"].values).any()     # read from the mix
    assert mix["chords"].kind == "chords" and mix["chords"].values.shape == (n, 6) and np.isnan(mix["chords"].values).all()
    store.save(tid, separate_blocks(Shares(), x), x, {})
    chord, notes = made_up_notes(n)
    assert np.array_equal(song_series("tune", context()).values, mix["tune"].values, equal_nan=True)  # its notes not read
    store.save_notes(tid, project.cfg.key, notes)
    root = chord % 12
    assert np.array_equal(song_series("bass_note", context()).values, 36 + root)
    assert np.array_equal(song_series("tune", context()).values, 60 + (root + 7) % 12)
    found = song_series("chords", context())
    assert np.array_equal(found.values[:, 0], chord) and (found.values[:, 1] > 0.5).mean() > 0.9
    at = resample(found, np.arange(3.0), np.array([-1.0, float(found.times[9]) + 1e-3, 1e6]))       # on another time axis
    assert np.isnan(at[[0, 2]]).all() and at[1, 0] == chord[9]
    assert not (found.values[:, 0] == NONE).any()

    # Per frame: the parts' own, once they have been analysed too; until then per beat.
    ff = analyse_file(path, project.cfg)
    assert not song_series("tune", context(ff), True).per_frame
    add_part_frames(ff, store, tid, project.cfg)
    assert ff["voice_notes"].shape == ff["bass_pitch"].shape == (ff.n_frames, 84)
    s = song_series("bass_note", context(ff), True)
    assert s.per_frame and len(s.values) == ff.n_frames
    part = analyse_file(path, project.cfg, span=(4.0, 8.0), song=project.store.frame_song(tid))
    add_part_frames(part, store, tid, project.cfg)                                                  # an excerpt: the same
    i = int(round((5.0 - part.start) * part.frame_rate))
    j = int(round(5.0 * part.frame_rate))
    assert np.allclose(part["voice_notes"][i:i + 80], ff["voice_notes"][j:j + 80], atol=0.02 * ff["voice_notes"].max())

    # A voice that sings now and then: a gap where it does not; one that hardly ever does: the mix's tune.
    levels = store.levels(tid)
    whole = levels.copy()
    levels[3, levels.shape[1] // 2:] = 0
    np.save(store.path(tid) / "levels.npy", levels)
    line = song_series("tune", context()).values
    assert np.isfinite(line[:n // 2 - 3]).all() and np.isnan(line[n // 2 + 3:]).all()
    whole[3, int(LEADS * 0.8 * whole.shape[1]):] = 0
    np.save(store.path(tid) / "levels.npy", whole)
    assert np.array_equal(song_series("tune", context()).values, mix["tune"].values, equal_nan=True)


def solo(n, pitch, at, strength=1.0):
    """The notes and energies of a part that plays, in the beats `at`, one note a beat round this pitch, and is silent else."""
    from helpers import leaky_energy

    notes = np.full((n, 84), 1e-5, np.float32)
    beats = np.arange(n)[at]
    notes[beats, pitch - 24 + np.array([0, 2, 4, 5])[beats % 4]] = strength
    return {"notes": notes, "pitch": leaky_energy(notes)}


def test_who_leads():
    """The loud one, the high one and the trumpet rather than the piano; not a new one for a breath."""
    from hz441.analysis.lead import CLUES, WEIGHTS, Lead, clues, leaders, reader
    from hz441.analysis.tune import BASS, MIX, VOICE

    names, n = ("voice", "trumpet", "piano"), 160
    assert len(WEIGHTS) == len(CLUES)
    levels = np.full((3, n), -60.0)
    levels[2] = -12                             # the piano plays all along
    levels[0, 0:60], levels[1, 60:110] = -3, -3
    levels[0, 30:33] = -60                      # the singer breathes
    lines = np.where(levels > -30, np.array([67.0, 70.0, 60.0])[:, None], np.nan)
    notes = np.zeros((3, n, 84))
    notes[:, :, 40] = 1
    notes[2, :, [44, 47]] = 1                   # and in chords
    x = clues(names, levels, lines, notes)
    assert x.shape == (n, 3, len(CLUES)) and np.isfinite(x).all()
    who = leaders(x)
    assert (who[:52] == 0).all() and (who[68:102] == 1).all() and (who[118:] == 2).all() and (np.diff(who) != 0).sum() == 2
    led = Lead(names, who, lines, levels)
    assert np.isnan(led.tune[30:33]).all() and led.tune[10] == 67 and led.tune[80] == 70 and led.tune[150] == 60
    assert np.isnan(led.line(True)[:52]).all() and led.line(True)[80] == 70 and np.array_equal(led.line(False), lines[0], equal_nan=True)
    times = np.arange(n) * 0.5
    assert led.leading(0, np.inf, times) == list(names) and led.leading(40.1, 40.3, times) == ["trumpet"]
    assert led.leading(1000, 1001, times) == ["piano"]
    alone = clues(names[:1], levels[:1], lines[:1], notes[:1])
    assert (leaders(alone) == 0).all() and len(leaders(x[:0])) == 0
    assert reader("piano") is MIX and reader("voice") is reader("trumpet") is VOICE and reader("bass") is BASS


def test_long_enough_for_a_solo():
    """A shorter pause is part of it, one of `SOLO_PAUSE` beats ends it; and what is shorter than `SOLO_BEATS` is none."""
    from hz441.analysis.lead import SOLO_BEATS, SOLO_PAUSE, _long

    def beats(*stretches):
        return np.concatenate([np.full(n, on) for on, n in stretches])

    rest, long, short = (False, 30), (True, SOLO_BEATS), (True, SOLO_BEATS - 1)
    for given, wanted in [
        ((rest, long, rest), (rest, long, rest)),
        ((rest, short, rest), (rest, (False, SOLO_BEATS - 1), rest)),
        ((rest, long, (False, SOLO_PAUSE - 1), long, rest), (rest, (True, 2 * SOLO_BEATS + SOLO_PAUSE - 1), rest)),
        ((rest, long, (False, SOLO_PAUSE), short, rest), (rest, long, (False, SOLO_PAUSE + SOLO_BEATS - 1), rest)),
        (((False, 3), long, (False, 3)), ((False, 3), long, (False, 3))),               # the ends of the song are no pauses
        ((long,), (long,)), ((rest,), (rest,)),
    ]:
        on = beats(*given)
        before = on.copy()
        assert _long(on).tolist() == beats(*wanted).tolist()
        assert (on == before).all()                                                     # (what was given stays)


def test_solos_of_the_bass_and_the_drums():
    """Where the others are silent, for long enough; and then the bass is followed, and the drums have no tune."""
    from hz441.analysis.lead import SOLO_BEATS, SOLO_PAUSE, SOLOISTS, Lead, solos

    names, n = ("drums", "bass", "rest", "voice", "saxophone", "percussion", "left"), 200
    row = {name: i for i, name in enumerate(names)}
    levels = np.full((len(names), n), -60.0)
    levels[row["drums"]], levels[row["bass"]] = -15, -12
    levels[[row["rest"], row["saxophone"]]] = -4

    def alone(name, at, db=-6.0):
        levels[[row["rest"], row["saxophone"], row["voice"], row["left"]], at] = -60
        levels[row[name], at] = db

    assert not any(at.any() for at in solos(names, levels).values())
    alone("bass", slice(20, 60))
    alone("drums", slice(100, 140), -2.0)
    alone("bass", slice(170, 170 + SOLO_BEATS // 2))                    # too short
    found = solos(names, levels)
    assert set(found) == set(SOLOISTS) and found["bass"][24:56].all() and found["drums"][104:136].all()
    assert not found["bass"][66:].any() and not found["drums"][:94].any() and not found["drums"][146:].any()
    levels[row["drums"], 118:118 + SOLO_PAUSE - 4] = -60                # a pause in it
    assert solos(names, levels)["drums"][104:136].all()

    levels[row["percussion"], 100:140] = levels[row["rest"], 100:140] = 6       # as loud in the rest: still the drums' …
    levels[row["left"], 100:140] = 5                                    # … what is left holding its reverse
    assert solos(names, levels)["drums"][104:136].all()
    levels[row["drums"], 100:140] = -8                                  # a vibraphone, perhaps
    assert not solos(names, levels)["drums"].any()
    levels[[row["rest"], row["left"]], 20:60] = 0                       # somebody without a name
    assert not solos(names, levels)["bass"].any()
    levels[[row["rest"], row["left"]], 20:60] = -4                      # half of the bass itself
    assert solos(names, levels)["bass"][24:56].all()
    four = solos(names[:4], np.full((4, n), -60.0))
    assert not four["bass"].any() and not four["drums"].any()

    lines = np.array([[60.0], [70.0], [40.0], [np.nan]]) * np.ones(4)
    led = Lead(("voice", "saxophone", *SOLOISTS), np.array([0, 1, 2, 3]), lines, np.zeros((4, 4)))
    assert np.array_equal(led.tune, [60, 70, 40, np.nan], equal_nan=True)
    assert np.array_equal(led.line(True), [np.nan, 70, np.nan, np.nan], equal_nan=True) and (led.line(False) == 60).all()


def test_a_singer_without_named_instruments_leads(tmp_path):
    """As a choir, or a voice over what the networks have no name for; but in a song with only the four parts nobody is known to."""
    from hz441 import FeatureConfig
    from hz441.analysis.lead import who_leads
    from hz441.features.part_notes import PITCHED

    cfg, store, beats = FeatureConfig(), PartsStore(tmp_path), 60
    x = np.random.default_rng(0).normal(0, 0.1, (2, beats * SAMPLE_RATE // 2)).astype(np.float32)
    save_with_instruments(store, 1, x, names=())
    save_parts(store, 2, SHARES * x, x)
    notes = np.zeros((beats, 84), np.float32)
    notes[:, 69 - 24] = 1                                               # A4
    times, durations = np.arange(beats) * 0.5, np.full(beats, 0.5)
    for tid in (1, 2):
        store.save_notes(tid, cfg.key, {f"{p}_{g}": notes if p == "voice" else 0 * notes for p in PITCHED for g in ("notes", "pitch")})
    lead = who_leads(store, 1, cfg, times, durations)
    assert store.instruments(1) == ("left",) and lead.names == ("voice", "bass", "drums")
    assert not lead.who.any() and np.allclose(lead.tune, 69) and lead.stretches() == [(0, beats, 0)]
    assert who_leads(store, 2, cfg, times, durations) is None


def test_portrait_of_who_leads():
    """Its stretches, open where nobody leads; the leader's line for its radius, and a spoke a beat in a drum solo."""
    from hz441.analysis.lead import REST, SOLOISTS, STRETCH, Lead, turns
    from hz441.analysis.lead_portrait import RADII, SPOKE, distance, lead_portrait
    from hz441.analysis.portrait import OUTER, angles
    from hz441.features.part_notes import NOBODY

    names, n = ("voice", "saxophone", "percussion", *SOLOISTS), 120
    who, lines, levels = np.zeros(n, int), np.full((5, n), np.nan), np.full((5, n), -10.0)
    who[60:90], who[90:] = 1, 4
    lines[0, :20], lines[0, 20 + REST:60] = 60, 64                      # the singer rests for long enough to lead no more …
    lines[1, 60:70], lines[1, 72:] = 72, 74                             # … and the saxophone for a breath
    lines[2] = 40
    levels[2, 90:], levels[1, 60:90] = 0, 2
    pt = lead_portrait(7, np.arange(n) * 0.5, np.full(n, 0.5), Lead(names, who, lines, levels))
    assert pt.stretches == [(0, 20, 0), (20 + REST, 60, 0), (60, 90, 1), (90, 120, 4)]
    assert (pt.who[20:20 + REST] == -1).all() and not pt.audible[20:20 + REST].any()
    assert (pt.who[70:72] == 1).all() and not pt.audible[70:72].any() and pt.audible[72:].all()
    assert RADII[0] < pt.radius[0] == distance(60) < pt.radius[50] < pt.radius[60] < pt.radius[80]
    assert pt.half[60] > pt.half[0] and (pt.radius + pt.half <= OUTER + 1e-9).all()
    assert (pt.radius[90:] == distance(SPOKE[0])).all() and (pt.half[90:] > 0.8 * SPOKE[1]).all() and (pt.level[90:] == 0).all()
    assert list(pt.shares()) == ["voice", "saxophone", "drums"] and pt.shares()["drums"] == pytest.approx(0.25)
    assert pt.behind() == [0, 1]                                        # percussion, whose line means nothing unless it leads
    assert pt.beat_at(pt.angle(30.1)) == 60 and pt.duration == 60

    leaps = lines.copy()
    leaps[0, 10], leaps[0, 5] = 90, np.nan
    lead = Lead(names, who, leaps, levels)
    hairy, smooth = (lead_portrait(7, pt.times, np.full(n, 0.5), lead, smooth=on) for on in (False, True))
    assert hairy.radius[10] > pt.radius[10] == smooth.radius[10] and not smooth.audible[5] and np.isnan(smooth.heights[0, 5])
    assert smooth.heights[1, 72] == 74 and smooth.heights[1, 69] == 72 and smooth.heights[1, 73] == 74      # (each its own pauses)

    lines[0, 20 + REST:] = np.nan
    lines[0, 40:40 + STRETCH - 1] = 64                                  # a few notes between two rests
    assert Lead(names, who, lines, levels).stretches()[0] == (0, 20, 0) and Lead(names, who, lines, levels).stretches()[1][0] == 60
    lead = Lead(names, who, lines, levels)                              # and from what is kept of it, the same turns
    kept = np.where(lead.sounding, lead.who, NOBODY).astype(np.uint8)
    assert turns(kept) == lead.stretches()
    kept[:6] = NOBODY                                                   # (nobody led before that)
    assert turns(kept)[0] == (6, 20, 0) and turns(np.full(40, NOBODY, np.uint8)) == turns(kept[:0]) == []
    assert angles(np.zeros(0), np.zeros(0))[2] == 0 and lead_portrait(7, [], [], Lead(names, who[:0], lines[:, :0], levels[:, :0])).stretches == []


def test_tune_of_the_leader(project, tmp_path):
    """*Tune* of a song with its instruments: the singer's and then the saxophone's, by beat and by frame."""
    from helpers import ids_by_label
    from hz441.analysis.comes_back import lines_of_songs
    from hz441.analysis.timeline import SongContext, song_series
    from hz441.analysis.tune import tune_pitch
    from hz441.features.frames import analyse_file
    from hz441.features.part_notes import add_part_frames

    emb = project.load_embedding("all")
    tid = ids_by_label(project, emb)["mixed"]
    path = project.tracks()[tid].path
    store, x = PartsStore(tmp_path), load_audio(path, SAMPLE_RATE, stereo=True)
    save_with_instruments(store, tid, x)
    n = emb.rows(tid).stop - emb.rows(tid).start
    times = emb.times[emb.rows(tid)]

    def context(frames=None):
        return SongContext(tid, emb, lambda n: emb, lambda n: None, project.store, frames, store)

    mix = song_series("tune", context()).values
    half, levels, own = n // 2, store.levels(tid), store.instrument_levels(tid)
    cut = int(times[half] * 10)
    levels[3, cut:], own[0, :cut], own[1] = 0, 0, own[1] / 100          # a voice, then a saxophone, over a soft piano
    levels[3, :cut] *= 5
    own[0, cut:] *= 5
    np.save(store.path(tid) / "levels.npy", levels)
    np.save(store.path(tid) / "instruments.npy", own)
    _, made = made_up_notes(n)
    store.save_notes(tid, project.cfg.key, made)
    assert context().leaders() is None                                  # the instruments' notes have not been read
    for name, found in (("voice", solo(n, 65, slice(half))), ("saxophone", solo(n, 72, slice(half, n))), ("piano", solo(n, 55, slice(n)))):
        made |= {f"{name}_{group}": v for group, v in found.items()}
    store.save_notes(tid, project.cfg.key, made)
    leaders = context().leaders()
    assert leaders.names == ("voice", "saxophone", "piano", "bass", "drums") and set(leaders.who[:half - 6]) == {0} and set(leaders.who[half + 6:]) == {1}
    line = song_series("tune", context()).values
    assert np.array_equal(line[:half - 6], made["voice_notes"][:half - 6].argmax(1) + 24)
    assert np.array_equal(line[half + 6:], made["saxophone_notes"][half + 6:].argmax(1) + 24)
    assert lines_of_songs(store, project.cfg, emb, emb.track_ids) == {tid: {"tune_pitch": tune_pitch(line)}}      # (too short for more)

    ff = analyse_file(path, project.cfg)
    assert not song_series("tune", context(ff), True).per_frame         # until they are analysed too
    add_part_frames(ff, store, tid, project.cfg, ("bass", *leaders.leading(0, np.inf, times)))
    assert "piano_notes" not in ff.groups and song_series("tune", context(ff), True).per_frame

    was, solo_levels, solo_own = store.levels(tid), store.levels(tid), store.instrument_levels(tid)     # the bass alone in the second half …
    solo_levels[[0, 2, 3], cut:], solo_own[:, cut:] = 0, 0
    np.save(store.path(tid) / "levels.npy", solo_levels)
    np.save(store.path(tid) / "instruments.npy", solo_own)
    line, low = song_series("tune", context()).values, song_series("bass_note", context()).values
    end = slice(half + 6, n - 1)
    assert np.isfinite(line[end]).all() and np.array_equal(line[end], low[end]) and line[end].max() < 60
    frames = song_series("tune", context(ff), True)
    assert frames.per_frame and np.nanmax(frames.values[frames.times > times[end.start]]) < 61
    solo_levels[0, cut:], solo_levels[1, cut:] = solo_levels[1, cut:], 0                             # … or the drums
    np.save(store.path(tid) / "levels.npy", solo_levels)
    assert np.isnan(song_series("tune", context()).values[end]).all()
    np.save(store.path(tid) / "levels.npy", was)
    made["voice_notes"][:], own[:2] = 1e-5, 0                           # nobody there who leads: the mix's
    np.save(store.path(tid) / "instruments.npy", own)
    levels[[1, 3]] = 0
    np.save(store.path(tid) / "levels.npy", levels)
    assert context().leaders() is None and np.array_equal(song_series("tune", context()).values, mix, equal_nan=True)
    assert lines_of_songs(store, project.cfg, emb, emb.track_ids) == {tid: {}}


def test_every_part_has_a_colour():
    from hz441.analysis.parts import KINDS, label
    from hz441.gui.part_colours import COLOURS, GROUND, named, shade

    assert set(COLOURS) == {*PARTS, *INSTRUMENTS, "left", *SINGERS} == {*PARTS, *(name for kind in KINDS.values() for name in kind), "left", *SINGERS}
    assert len({colour.name() for colour in COLOURS.values()}) == len(COLOURS) - 1 and COLOURS[LEAD_VOICE] == COLOURS["voice"]
    assert all(named(label(name)) == name for name in COLOURS) and named("Kazoo") is None
    assert shade("organ", 1.0) == COLOURS["organ"] and shade("organ", 0.0) == GROUND


def test_plays_at():
    from hz441.analysis.parts import plays_at

    levels = np.ones((5, 40)) * np.array([1e-6, 0.3, 0.3, 0.3, 1.0])[:, None]
    levels[3, 10:20] = 0                                            # 4 s; the voice is silent from the 1st to the 2nd
    assert plays_at(levels, 3, [-1, 0, 0.99, 1.0, 1.9, 2.0, 3.9, 4.0, 9]).tolist() == \
        [False, True, True, False, False, True, True, False, False]
    assert not plays_at(levels, 0, [0, 1, 2]).any() and len(plays_at(levels[:, :0], 1, [0.0])) == 1


def test_chord_band():
    """Its colours by the circle of fifths, its height by how sure a chord is, its names where there is room."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.harmony import NONE
    from hz441.gui import chord_band as C

    app = QApplication.instance() or QApplication([])
    assert C.PALETTE.shape == (25, 3) and (C.PALETTE[:NONE] >= 0).all() and (C.PALETTE <= 1).all()
    luma = C.PALETTE @ [0.2126, 0.7152, 0.0722]
    assert luma[:12].min() > luma[12:24].max() + 0.1                # every major lighter than every minor
    red = [0, 21]                                                   # C major and its relative, A minor
    assert all(C.PALETTE[c].argmax() == 0 for c in red)
    times = np.array([0.0, 1, 2, 3, 4, 5])
    values = np.array([[0, 0.9], [0, 0.9], [21, 0.8], [7, 0.3], [NONE, 1.0], [np.nan, np.nan]], np.float32)
    values = np.column_stack([values, np.tile([-1.0, 0, -1, 0], (6, 1))]).astype(np.float32)
    assert C.describe(times, values, 2.5) == "A minor, 80 % sure" and C.describe(times, values, 4.1) == "no chord, 100 % sure"
    assert C.describe(times, values, 5.5) == "" and C.describe(times, values, -1) == ""
    rgba = C.rows_rgba(values[None], 20)
    assert rgba.shape == (20, 6, 4) and rgba[..., 3].sum(axis=0).tolist() == [16, 16, 14, 5, 0, 0]  # of 18 when sure
    assert rgba[-1, 0, 3] == 1 and rgba[0, 0, 3] == 0               # from the bottom of its row
    view = pg.PlotWidget()
    view.resize(700, 200)
    band = C.ChordBand(times, values, 6.0)
    view.addItem(band)
    view.setYRange(0, 1, padding=0)
    view.setXRange(0, 6, padding=0)
    view.show()
    try:
        app.processEvents()
        picture = view.grab().toImage()
        assert [name for name, _ in band.names] == ["C", "Am"]      # G is too unsure for its name
        found = {picture.pixelColor(x, y).name() for x in range(0, 700, 4) for y in range(0, 200, 4)}
        assert {pg.mkColor(tuple(int(round(255 * v)) for v in C.PALETTE[c])).name() for c in (0, 21, 7)} <= found
        view.setXRange(0, 600, padding=0)                           # no room for any
        app.processEvents()
        view.grab()
        assert band.names == [] and band.marks == []
    finally:
        view.close()


def test_sevenths_in_the_band():
    """A seventh by its name; where only the plain chord's fits, or none, by a mark at the foot as well."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    from hz441.chords import KINDS
    from hz441.gui import chord_band as C

    app = QApplication.instance() or QApplication([])
    seventh, major, diminished = (KINDS.index(k) for k in ("7", "maj7", "dim"))
    times = np.arange(6.0)
    values = np.array([[0, 0.9, seventh, 0.7], [0, 0.9, -1, 0.4], [5, 0.8, major, 0.6], [14, 0.8, diminished, 0.9],
                       [7, 0.3, seventh, 0.9], [9, 0.9, -1, 0.0]], np.float32)
    values = np.column_stack([values, np.tile(np.float32([-1, 0]), (6, 1))])            # (each on its root)
    assert C.describe(times, values, 0.5) == "C7: C major with a minor seventh, 63 % sure (C major, 90 %)"
    assert C.describe(times, values, 3.5) == "Ddim: D minor with its fifth lowered, 72 % sure (D minor, 80 %)"
    assert C.describe(times, values, 1.5) == "C major, 90 % sure"
    rows = C.rows_rgba(values[None], 24)
    light, dark = ([pg.mkColor(c).redF()] for c in C.INK)
    assert np.allclose(rows[22, [0, 2], 0], light) and np.allclose(rows[22, 3, 0], dark)
    assert np.allclose(rows[22, [1, 4, 5], :3], C.PALETTE[[0, 7, 9]])                   # plain, or not sure
    view = pg.PlotWidget()
    view.resize(900, 200)
    band = C.ChordBand(times, values, 6.0)
    view.addItem(band)
    view.setYRange(0, 1, padding=0)
    view.show()

    def drawn(width):
        view.setXRange(0, width, padding=0)
        app.processEvents()
        view.grab()
        return [name for name, _ in band.names], len(band.marks)

    try:
        assert drawn(6) == (["C7", "C", "Fmaj7", "Ddim", "A"], 0)
        names, marks = drawn(36)                                    # some 24 pixels a beat
        assert "F" in names and "Fmaj7" not in names and marks >= 2
        assert drawn(600) == ([], 3)
    finally:
        view.close()


@pytest.mark.slow("the whole window, twice")
def test_parts_in_the_window(project, monkeypatch, tmp_path):
    """The Parts preset and the statistics, before and after a song is separated."""
    import pyqtgraph as pg
    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from helpers import ids_by_label
    from hz441.analysis.song_stats import FROM_PARTS, KEYS
    from hz441.gui.app import MainWindow
    from hz441.gui.part_colours import COLOURS
    from hz441.shadow import Piece

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    monkeypatch.setattr(project, "heard", ChordStore(tmp_path))
    w = MainWindow(project)
    try:
        _wait(app, lambda: not w.jobs.busy)
        emb = w.state.embedding
        tid, other = (ids_by_label(project, emb)[name] for name in ("mixed", "high"))
        w.state.set_focus(tid)
        tl, stats = w.docking.docks["timelines"].widget(), w.stats_panel
        tl.preset.setCurrentIndex(tl.preset.findData("Parts"))
        tl._preset_chosen(0)
        assert tl.keys() == ["parts", "part:voice", "part:rest", "part:bass", "part:drums", "form"]
        voice = 3 + KEYS.index("voice_share")
        stats.columns.set_keys(KEYS)
        stats._show(w.state.song_stats(emb))
        assert {key for i, key in enumerate(KEYS) if stats.table.isColumnHidden(3 + i)} == FROM_PARTS

        def notes():
            return [i.toPlainText() for p in tl.plots for i in p.items if hasattr(i, "toPlainText")]

        assert sum("not separated" in t for t in notes()) == 5
        x = load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True)
        project.parts.save(tid, separate_blocks(Shares(), x), x, {})
        w.state.partsChanged.emit()
        assert not any("not separated" in t for t in notes()) and w.state.cached_song_stats(emb) is None
        assert tl.images[0].rows[-1] == "Voice"
        # With its instruments: a row each, named and told by hovering; their names have room beside every track.
        narrow = tl.plots[0].getAxis("left").fixedWidth
        winds = 3 + KEYS.index("winds_share")
        stats._show(w.state.song_stats(emb))
        assert stats.table.isColumnHidden(winds) and not stats.table.isColumnHidden(voice)
        save_with_instruments(project.parts, tid, x)
        w.state.partsChanged.emit()
        stats._show(w.state.song_stats(emb))
        assert not stats.table.isColumnHidden(winds) and np.nanmax(w.state.song_stats(emb).column("winds_share")) == 1
        assert tl.images[0].rows[2:5] == ["· What is left", "· Piano", "· Saxophone"]
        ticks = [label for _at, label in tl.plots[0].getAxis("left")._tickLevels[0]]
        assert ticks == tl.images[0].rows
        shown = next(i for i in tl.plots[0].items if isinstance(i, pg.ImageItem))               # each row in its own colour
        loudest = shown.image.reshape(-1, 7, 4).max(axis=0)
        assert tuple(shown.levels) == (0, 255) and len({tuple(c) for c in loudest}) == 7
        assert tl.plots[1].listDataItems()[0].opts["pen"].color() == COLOURS["voice"]
        assert len({p.getAxis("left").fixedWidth for p in tl.plots}) == 1 and tl.plots[-1].getAxis("left").fixedWidth > narrow
        assert "Piano, −" in tl._describe_x(2.0, 3.5, "parts") and "Piano" not in tl._describe_x(2.0, 3.5, "form")
        tl.preset.setCurrentIndex(tl.preset.findData("River"))
        tl._preset_chosen(0)
        assert tl.keys() == ["river", "shares", "form"] and tl._shapes["shares"].drawn.shares and not tl._shapes["river"].drawn.shares
        assert tl._shapes["river"].drawn.streams == ["drums", "bass", "left", "piano", "saxophone", "voice"]
        beside = [tl.glw.getItem(i, 0).text for i in range(3)]              # the colours are named once
        assert "Saxophone" in beside[0] and beside[1:] == ["Shares", "Form"]
        assert " dB, " in tl._describe_x(2.0, 0.5, "shares") and "% of the band" not in tl._describe_x(2.0, 0.5, "form")
        w.state.set_focus(other)
        assert not tl._shapes and sum("not separated" in t for t in notes()) == 2
        w.state.set_focus(tid)
        tl.preset.setCurrentIndex(tl.preset.findData("Parts"))
        tl._preset_chosen(0)
        project.parts.save(tid, separate_blocks(Shares(), x), x, {})
        w.state.partsChanged.emit()
        assert tl.images[0].values.shape[1] == 4 and tl.plots[0].getAxis("left").fixedWidth == narrow
        stats._show(w.state.song_stats(emb))
        found = w.state.song_stats(emb)
        assert found.values[found.row(tid), KEYS.index("voice_share")] == 1
        pitch, known = found.column("tune_pitch"), {tid: {"tune_pitch": 71.0}}              # from who leads, where it is known
        w.state.partsChanged.emit()
        w.state._lines |= known
        again = w.state.song_stats(emb)
        assert again.values[again.row(tid), KEYS.index("tune_pitch")] == 71
        assert np.array_equal(np.delete(again.column("tune_pitch"), again.row(tid)), np.delete(pitch, found.row(tid)), equal_nan=True)
        w.state.partsChanged.emit()
        assert not w.state._lines and known == {tid: {"tune_pitch": 71.0}}
        assert np.isnan(found.values[found.row(other), KEYS.index("voice_share")])
        assert not stats.table.isColumnHidden(voice)
        # The chords, once the notes of the parts are read; told by hovering.
        tl.preset.setCurrentIndex(tl.preset.findData("Chords"))
        tl._preset_chosen(0)
        assert tl.keys()[:3] == ["chords", "bass_note", "tune"] and sum("not been read" in t for t in notes()) == 1
        chord, made = made_up_notes(emb.rows(tid).stop - emb.rows(tid).start)
        project.parts.save_notes(tid, project.cfg.key, made)
        w.state.partNotesRead.emit()
        moment = float(emb.times[emb.rows(tid)][10]) + 0.01
        assert not notes() or not any("read" in t for t in notes())
        assert "F major" in tl._describe_x(moment, 0.5) and "read from the parts' notes" in tl.info.text()
        # Heard by a network: it is read from that, also in a song that is not separated.
        for t in (tid, other):
            project.heard.save(t, "btc", np.log(np.where(np.arange(CLASSES) == 24, 0.9, 0.1 / 120))[None], 0.0, 0.001)
        w.state.chordsHeard.emit()
        assert "C7: C major" in tl._describe_x(moment, 0.5) and "read from BTC and the parts' notes" in tl.info.text()
        w.state.set_focus(other)
        assert "C7: C major" in tl._describe_x(moment, 0.5) and tl.info.text().endswith("read from BTC")
        project.delete_work(list(project.tracks()), ["chords"])
        w.state.chordsHeard.emit()
        assert any("no chords yet" in t for t in notes()) and "read from" not in tl.info.text()
        w.state.set_focus(tid)
        # Per frame, the mix comes first and the parts after it.
        ready = []
        w.state.frames.ready.connect(ready.append)
        tl.resolution.setCurrentIndex(tl.resolution.findData("frame"))
        _wait(app, lambda: ready.count(tid) >= 2)
        assert "voice_notes" in w.state.frames.get(tid).groups
        w.state.partsChanged.emit()
        assert w.state.frames.get(tid) is None              # separated again: its parts are analysed again
        tl.resolution.setCurrentIndex(tl.resolution.findData("beat"))
        w.state.set_shown([tid, other])                     # one with parts, one without, on one axis
        tl.mode.setCurrentIndex(tl.mode.findData("songs"))
        for key in ("part:drums", "tune", "bass_note"):
            tl.source.setCurrentIndex(tl.source.findData(key))
            assert len(tl.plots) == 1
        tl.source.setCurrentIndex(tl.source.findData("chords"))
        row = tl._rows.index(tid)
        assert "F major" in tl._describe_x(moment, row + 0.5) and "sure" not in tl._describe_x(moment, 1.5 - row)
        # In a walk: at the place of the song it plays.
        w.state.walk_pieces = [Piece(0.0, 4.0, other, 0.0, 0.0, 0.0), Piece(4.0, 3.0, tid, moment, 0.0, 0.0)]
        tl.mode.setCurrentIndex(tl.mode.findData("walk"))
        tl._set_tracks(["chords", "tune"])
        tl._draw()
        assert "F major" in tl._describe_x(4.6, 0.5) and "sure" not in tl._describe_x(2.0, 0.5)
        w.state.walk_pieces = []
    finally:
        w.close()
        shiboken6.delete(w)
        QSettings().clear()


def test_lanes_of_a_portrait(project, monkeypatch, tmp_path):
    """Outside the rim, who plays: a lane a part, the voice outermost, once the song is separated."""
    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from helpers import ids_by_label
    from hz441.gui import portrait_view as PV
    from hz441.gui.part_colours import COLOURS, of_levels
    from hz441.gui.portraits_panel import PortraitsPanel
    from hz441.gui.state import AppState

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    steps = np.array([-60.0, -30.0, -29.0, -10.0, 0.0, 6.0])
    colours = {part: of_levels(steps, COLOURS[part]) for part in PARTS}
    for rgb in colours.values():
        light = rgb.sum(axis=1)
        assert light[0] == light[1] < light[2] < light[3] < light[4] == light[5]
    assert len({tuple(rgb[4]) for rgb in colours.values()}) == len(PARTS)
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    state = AppState(project)
    state.load_embedding("all")
    panel = PortraitsPanel(state)
    try:
        panel.resize(700, 800)
        panel.show()
        tid = ids_by_label(project, state.embedding)["mixed"]
        state.set_focus(tid)
        app.processEvents()
        view = panel.views["sound"]
        cx, cy, radius = view._frame(view.width(), view.height())
        assert PV.LANES > PV.RIM + PV.RIM_WIDTH / 2 and cx + PV.LANES_END * radius <= view.width()
        assert cy + PV.LANES_END * radius <= view.height()

        def lane(k, b):
            middle = (view.portrait.start[b] + view.portrait.end[b]) / 2
            return PV._point(cx, cy, (PV.LANES + k * PV.LANE_STEP + PV.LANE_WIDTH / 2) * radius, middle)

        b = len(view.portrait.start) // 2
        q = lane(3, b)
        assert view.lanes is None and view.lane_under(q.x(), q.y()) is None
        plain = view.grab().toImage()
        x = load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True)
        project.parts.save(tid, separate_blocks(Shares(), x), x, {})
        state.partsChanged.emit()
        assert view.lanes.shape == (4, len(view.portrait.start))
        lit = view.grab().toImage()
        for k, part in enumerate(("drums", "bass", "rest", "voice")):       # from the rim outwards
            q = lane(k, b)
            assert view.lane_under(q.x(), q.y()) == part and view.piece_under(q.x(), q.y()) is None
            assert view.beat_under(q.x(), q.y()) == b and view._span_under(q.x(), q.y()) == view.beat_span(b)
            assert lit.pixel(q.toPoint()) != plain.pixel(q.toPoint())
            level = view.lanes[PARTS.index(part), b]
            said = PV.describe_lane(view.portrait, view.lanes, b, part)
            assert ("dB beside" in said) == (level > PV.PLAYS) and part.split()[-1] in said.lower()
        project.delete_work(list(project.tracks()), ["parts"])
        state.partsChanged.emit()
        assert view.lanes is None and view.grab().toImage() == plain
    finally:
        panel.close()
        shiboken6.delete(panel)
        state.shutdown()
        QSettings().clear()


def test_who_leads_in_the_portraits(project, monkeypatch, tmp_path):
    """*Portrait of*: *Who leads*. Why there is none, the ring that plays a stretch, the others behind, the image and the herbarium."""
    import shiboken6
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from helpers import ids_by_label
    from hz441.gui import picture_data as PD
    from hz441.gui.lead_view import EDGE, INNER, NAMES, describe_lead_beat
    from hz441.gui.part_colours import COLOURS
    from hz441.gui.portrait_view import _point
    from hz441.gui.portraits_panel import PortraitsPanel
    from hz441.gui.state import AppState

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    state = AppState(project)
    state.load_embedding("all")
    panel = PortraitsPanel(state)
    try:
        panel.resize(700, 800)
        panel.show()
        emb = state.embedding
        tid = ids_by_label(project, emb)["mixed"]
        rows = emb.rows(tid)
        times, n = emb.times[rows], rows.stop - rows.start
        view, chosen = panel.views["lead"], panel.choice.of
        assert panel.stack.currentWidget() is panel.views["sound"] and not panel.options.portrait.others.isVisible()
        state.set_focus(tid)
        chosen.setCurrentIndex(chosen.findData("lead"))
        assert panel.stack.currentWidget() is view and panel.options.portrait.others.isVisible() and not panel.image.chords.isVisible()
        assert view.portrait is None and view.message == PD.NO_INSTRUMENTS and view.beat_under(300, 300) is None
        x = load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True)
        save_with_instruments(project.parts, tid, x)
        state.partsChanged.emit()
        assert view.portrait is None and view.message == PD.NOT_READ
        half, cut = n // 2, int(times[n // 2] * 10)
        levels, own = project.parts.levels(tid), project.parts.instrument_levels(tid)
        levels[3, cut:], own[0, :cut], own[1] = 0, 0, own[1] / 2       # a voice, then a saxophone, over a soft piano
        levels[3, :cut] *= 5
        own[0, cut:] *= 5
        np.save(project.parts.path(tid) / "levels.npy", levels)
        np.save(project.parts.path(tid) / "instruments.npy", own)
        _, made = made_up_notes(n)
        for name, found in (("voice", solo(n, 65, slice(half))), ("saxophone", solo(n, 72, slice(half, n))), ("piano", solo(n, 55, slice(n)))):
            made |= {f"{name}_{group}": v for group, v in found.items()}
        project.parts.save_notes(tid, project.cfg.key, made | {HITS: np.zeros((n, 3, 12), np.float32)})
        state.partNotesRead.emit()
        pt = view.portrait
        assert [pt.lead.names[i] for _, _, i in pt.stretches] == ["voice", "saxophone"]

        # The ring, and the names outside it, play a stretch; the ribbon a beat.
        asked = []
        state.excerptsRequested.connect(lambda found, _key: asked.append(found))
        cx, cy, radius = view._frame(view.width(), view.height())
        a, e, i = pt.stretches[1]
        middle = float(pt.start[a] + pt.end[e - 1]) / 2
        for r in ((INNER + EDGE) / 2, NAMES + 0.02):
            q = _point(cx, cy, r * radius, middle)
            assert view.piece_under(q.x(), q.y()) == (a, e, False)
            QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=q.toPoint())
            assert asked[-1][0][0] == tid and np.allclose(asked[-1][0][1:], (times[a], pt.times[0] + pt.duration))
            assert view.text_under(q.x(), q.y(), a).startswith("Saxophone leads\n") and "Click to play it" in view.text_under(q.x(), q.y(), a)
        b = (a + e) // 2
        beat = _point(cx, cy, pt.radius[b] * radius, float(pt.start[b] + pt.end[b]) / 2)
        assert view.piece_under(beat.x(), beat.y()) is None and view.beat_under(beat.x(), beat.y()) == b
        picture = view.grab().toImage()
        ring = _point(cx, cy, (INNER + EDGE) / 2 * radius, middle).toPoint()
        assert picture.pixelColor(ring) == COLOURS["saxophone"]
        said = view.text_under(beat.x(), beat.y(), b)
        assert "Saxophone: " in said and "dB" in said and "Behind" not in said
        # The others behind: named by the mouse, and drawn.
        panel.options.portrait.others.setChecked(True)
        said = view.text_under(beat.x(), beat.y(), b)
        assert "Behind:" in said and "Piano: " in said and view.grab().toImage() != picture
        panel.options.portrait.others.setChecked(False)
        assert view.grab().toImage() == picture
        pt.who[b] = -1
        assert "Nobody leads" in describe_lead_beat(pt, b)
        pt.who[b] = i
        # Lit under the mouse, and the beat that plays.
        view._set_piece((a, e, False))
        assert view.grab().toImage().pixelColor(ring).lightness() > picture.pixelColor(ring).lightness()
        view._set_piece(None)
        state.set_current_track(tid, float(times[b]) + 0.01)
        assert view.playing_beat() == b and view.grab().toImage() != picture
        view.save(str(tmp_path / "p.png"), size=500)
        view.save(str(tmp_path / "p.svg"), size=500)
        assert QImage(str(tmp_path / "p.png")).width() == 500 and "<svg" in (tmp_path / "p.svg").read_text()
        panel.options.portrait.ribbon.setCurrentIndex(panel.options.portrait.ribbon.findData("smooth"))
        assert view.portrait is not pt and view.portrait.stretches == pt.stretches

        # The herbarium has the same choice; a song without a leader is left out of it.
        panel.choice.view.setCurrentIndex(panel.choice.view.findData("herbarium"))
        assert panel.choice.of.isVisible() and not panel.options.portrait.others.isVisible()
        grid = panel.herbarium.grid
        _wait(app, grid.done)
        assert {t for t, pix in grid.cache.items() if pix is not None} == {tid}
        chosen.setCurrentIndex(chosen.findData("sound"))
        _wait(app, grid.done)
        assert all(pix is not None for pix in grid.cache.values())
        panel.choice.view.setCurrentIndex(panel.choice.view.findData("portrait"))
        assert panel.stack.currentWidget() is panel.views["sound"] and panel.image.chords.isVisible()
    finally:
        panel.close()
        shiboken6.delete(panel)
        state.shutdown()
        QSettings().clear()


@pytest.mark.slow("the whole window, and sound")
def test_one_part_in_place_of_the_song(project, monkeypatch, tmp_path):
    """The bar's choice changes the file under the playhead, playing or paused; it stays from song to song, but one
    that has not been separated plays whole; parts that are removed give way to the song."""
    import shiboken6
    from PySide6.QtCore import SIGNAL, QSettings
    from PySide6.QtWidgets import QApplication

    from helpers import ids_by_label
    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    w = MainWindow(project)
    player, chooser = w.player, w.transport.part

    def choose(part):
        chooser.setCurrentIndex(chooser.findData(part))
        chooser.activated.emit(chooser.currentIndex())

    def file():
        return player.file.media.source().toLocalFile()

    try:
        _wait(app, lambda: not w.jobs.busy)
        tid, other = (ids_by_label(project, w.state.embedding)[name] for name in ("mixed", "high"))
        song = project.tracks()[tid].path
        w.state.set_focus(tid)
        _wait(app, lambda: player.sound.settled)
        assert chooser.isHidden() and file() == song
        x = load_audio(song, SAMPLE_RATE, stereo=True)
        project.parts.save(tid, separate_blocks(Shares(), x), x, {})
        w.state.partsChanged.emit()
        assert not chooser.isHidden() and chooser.isEnabled() and chooser.currentData() == "" and file() == song

        player.seek(3.0)                                    # paused: it waits at the same moment
        choose("voice")
        assert file() == str(project.parts.sound(tid, "voice"))
        _wait(app, lambda: player.sound.settled)
        assert not player.playing and w.state.position == 3.0 and abs(player.file.media.position() - 3000) < 50
        choose("bass")                                      # twice at once: the moment is not lost
        choose("drums")
        _wait(app, lambda: player.sound.settled)
        assert file() == str(project.parts.sound(tid, "drums")) and abs(player.file.media.position() - 3000) < 50

        w.state.request_seek(other, 1.0)                    # not separated: whole, and the bar says so
        assert file() == project.tracks()[other].path and player.part == "drums"
        assert not chooser.isEnabled() and chooser.currentData() == ""
        w.state.request_seek(tid, 2.0)
        assert file() == str(project.parts.sound(tid, "drums"))
        assert chooser.isEnabled() and chooser.currentData() == "drums"

        def sounding():
            return player.sound.settled and player.playing

        _wait(app, sounding)
        before = w.state.position
        choose("voice")                                     # playing: it goes on, from there
        choose("")
        assert file() == song
        _wait(app, sounding)
        assert before - 0.1 <= player.file.media.position() / 1000 <= before + 1.5

        # Its instruments, under the rest; a song without the one chosen is heard whole, and the choice waits.
        save_with_instruments(project.parts, tid, x)
        save_with_instruments(project.parts, other, load_audio(project.tracks()[other].path, SAMPLE_RATE, stereo=True), ["organ"])
        w.state.partsChanged.emit()
        assert [chooser.itemText(i).strip() for i in range(chooser.count())] == [
            "Whole song", "My mix", "Voice", "The rest", "Saxophone", "Piano", "What is left", "Bass", "Drums"]
        choose("piano")
        assert file() == str(project.parts.sound(tid, "piano"))
        w.state.request_seek(other, 1.0)
        assert file() == project.tracks()[other].path and chooser.currentData() == "" and chooser.findData("piano") < 0
        assert chooser.isEnabled() and chooser.findData("organ") > 0
        w.state.request_seek(tid, 2.0)
        assert file() == str(project.parts.sound(tid, "piano")) and chooser.currentData() == "piano"

        choose("voice")
        _wait(app, sounding)
        project.delete_work(list(project.tracks()), ["parts"])
        w.state.partsChanged.emit()
        assert file() == song and player.part == "" and chooser.isHidden()
        _wait(app, sounding)

        # What plays follows the volume, also after another file or a seek; let go before Qt deletes it (`FileSound._let_go`).
        def follows():
            return player.file.audio.receivers(SIGNAL("volumeChanged(float)")) > 0

        _wait(app, follows)
        player.seek(1.0)
        _wait(app, lambda: abs(player.file.media.position() - 1000) < 800)
        assert follows()
        player.shutdown()
        assert not follows() and not player.playing
    finally:
        w.close()
        shiboken6.delete(w)
        QSettings().clear()


# --- the window ---------------------------------------------------------------------


def _wait(app, until, seconds=20):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "waited too long"
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture
def small(tmp_path, songs, monkeypatch):
    """A project of three songs, marked as analysed, whose separation is made up."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().remove("parts")
    script, make = songs
    make("one", "two", "bad")
    p = Project(tmp_path / "data")
    p.add_source(tmp_path)
    p.scan()
    for t in p.tracks():
        p.library.record_features(t, p.cfg.key, status="ok", duration=1.0)
    real = run.separate_songs
    monkeypatch.setattr("hz441.project.separate_songs", lambda *a, **k: real(*a, **k, worker=script))
    monkeypatch.setitem(engines.MODELS, engines.PROCESSOR, made_up_file(tmp_path))
    monkeypatch.setitem(engines.MODELS, engines.CARD, made_up_file(tmp_path, name="net.ckpt"))
    monkeypatch.setattr(engines, "MEGA53", made_up_file(tmp_path, name="many.ckpt", about="Many heads."))
    monkeypatch.setattr("hz441.project.MEGA53", engines.MEGA53)
    yield app, p
    p.close()


def test_dialog(small, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QFileDialog

    from hz441.gui import parts_dialog, runners
    from hz441.gui.parts_dialog import PartsDialog, expected_speed, remember_speed
    from hz441.gui.runners import span_text

    app, p = small
    card = run.Runner(engines.CARD, "A card", "/there/python")
    here = {"": ([CPU], ""), "/there/python": ([card, CPU], ""), "/bad": ([CPU], "/bad could not be used: no")}
    monkeypatch.setattr(runners, "look_for_runners", lambda python, what: here[python])
    ids = p.analysed_ids()
    d = PartsDialog(p, ids)
    assert not d.start.isEnabled() and "Looking" in d.message.text()
    _wait(app, d.start.isEnabled)
    assert d.songs.text() == "3 of 3 to separate"
    assert [d.runs_on.box.itemText(i) for i in range(d.runs_on.box.count())] == ["The processor"]
    assert "of music: about " in d.estimate.text() and "downloaded once" in d.about.text()

    # A Python with PyTorch: its card is offered first, and remembered.
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("/there/python", ""))
    d.runs_on.other.click()
    _wait(app, d.start.isEnabled)
    assert d.runs_on.box.currentText() == "A card" and "not known yet" in d.estimate.text()
    d.start.click()
    assert d.runner == card and d.track_ids == ids
    remember_speed(card, 1000.0, 5.0)                                       # too short to tell
    assert expected_speed(card, 5) is None
    remember_speed(card, 1000.0, 20.0)
    assert expected_speed(card, 5) == 50

    # One that does not work: said, and the rest still offered.
    QSettings().setValue(runners.PYTHON_KEY, "/bad")
    d2 = PartsDialog(p, ids)
    _wait(app, d2.start.isEnabled)
    assert "/bad could not be used" in d2.message.text() and d2.runs_on.box.currentText() == "The processor"

    # Nothing at all: how to install it.
    here["/bad"] = ([], "")
    d3 = PartsDialog(p, ids)
    _wait(app, lambda: "Looking" not in d3.message.text())
    assert "pip install onnxruntime" in d3.message.text() and not d3.start.isEnabled()

    # Not enough room.
    here["/bad"] = ([CPU], "")
    monkeypatch.setattr(parts_dialog, "ROOM", 10**18)
    d4 = PartsDialog(p, ids)
    _wait(app, lambda: "Looking" not in d4.message.text())
    assert "Not enough room" in d4.estimate.text() and not d4.start.isEnabled()
    assert [span_text(s) for s in (0.2, 89, 100, 5300, 13200)] == ["1 s", "89 s", "2 min", "88 min", "3 h 40 min"]


def test_dialog_with_instruments(small, monkeypatch):
    """Offered on a card; the songs that have only the four parts are separated again."""
    from PySide6.QtCore import QSettings

    from hz441.gui import runners
    from hz441.gui.parts_dialog import INSTRUMENTS_KEY, PartsDialog, expected_speed, remember_speed

    app, p = small
    card, found = run.Runner(engines.CARD, "A card"), []
    monkeypatch.setattr(runners, "look_for_runners", lambda python, what: (list(found), ""))
    ids = sorted(p.analysed_ids(), key=lambda t: "bad" in p.tracks()[t].path)       # the one that cannot be read, last
    p.separate(ids[:1], CPU)
    assert p.to_separate(ids) == ids[1:] and p.to_separate(ids, instruments=True) == ids

    def dialog(songs=ids):
        d = PartsDialog(p, songs)
        _wait(app, lambda: not d.runs_on.looking)
        return d

    found[:] = [CPU]
    d = dialog()
    assert not d.what.isEnabled() and d.what.currentText() == "Four parts"
    found[:] = [card, CPU]
    d = dialog()
    assert d.what.isEnabled() and d.what.currentText() == "Four parts"      # as before, until asked otherwise
    assert d.songs.text() == "2 of 3 to separate" and "again" not in d.estimate.text()
    assert "Many heads." not in d.about.text()
    d.what.setCurrentIndex(1)
    d.what.activated.emit(1)
    assert d.songs.text() == "3 of 3 to separate" and "(1 of the 3 songs separated again" in d.estimate.text()
    assert "Many heads. It is downloaded once" in d.about.text() and "6 GB" in d.about.text()
    d.runs_on.box.setCurrentIndex(1)                                        # the processor: not there
    assert not d.what.isEnabled() and d.songs.text() == "2 of 3 to separate"
    d.runs_on.box.setCurrentIndex(0)
    assert d.what.currentIndex() == 1                                       # the card again: as it was asked
    d.start.click()
    d = dialog(ids[:1])
    assert "(all separated again" in d.estimate.text() and d.what.currentIndex() == 1
    d.start.click()
    assert d.instruments and d.track_ids == ids[:1] and QSettings().value(INSTRUMENTS_KEY, False, bool)

    # The speed of each is its own.
    remember_speed(card, 1000.0, 20.0)
    remember_speed(card, 1000.0, 50.0, instruments=True)
    assert (expected_speed(card, 5), expected_speed(card, 5, instruments=True)) == (50, 20)

    # Done: nothing to do in either way; the processor's four parts do not undo it.
    out = p.separate(ids, card, instruments=True)
    assert sorted(out.done) == sorted(ids[:2]) and p.parts.with_instruments() == set(ids[:2])
    assert (p.model_dir / "many.ckpt").exists() and (p.model_dir / "net.ckpt").exists()
    d = dialog(ids[:2])
    assert d.what.currentIndex() == 1 and not d.start.isEnabled() and "already" in d.estimate.text()
    assert p.networks().keys() == {"parts"} and p.networks()["parts"] == sum(f.stat().st_size for f in p.model_dir.iterdir())
    p.delete_networks("chords")
    assert p.networks().keys() == {"parts"}
    p.delete_networks("parts")
    assert not list(p.model_dir.iterdir()) and p.networks() == {} and p.parts.ids() == set(ids[:2])


def test_look_for_runners(monkeypatch):
    from hz441.gui import runners

    card = run.Runner(engines.CARD, "A card", "/there")

    def probe(python, what):
        if python == "/bad":
            raise run.SeparationError("no")
        return {"/there": [card], "/empty": []}.get(python, [CPU])

    monkeypatch.setattr(runners, "probe", probe)
    assert runners.look_for_runners("") == ([CPU], "")
    assert runners.look_for_runners("/there") == ([card, CPU], "")
    assert runners.look_for_runners("/bad") == ([CPU], "no")
    assert runners.look_for_runners("/empty")[1].startswith("/empty has neither")
    assert runners.look_for_runners("/empty", "chords")[1] == "/empty does not have PyTorch."
    assert runners.look_for_runners("/empty", "notes")[1].endswith("and soxr.")


@pytest.mark.slow("the whole window, and jobs")
@pytest.mark.reads_notes
def test_separating_from_the_window(small, monkeypatch):
    """From the Library window's button to the stored parts, and the failures said."""
    import shiboken6

    from hz441.gui import app as gui
    from hz441.gui import song_work
    from hz441.gui.dialogs import FailedFilesDialog

    app, p = small
    monkeypatch.setattr("hz441.gui.runners.look_for_runners", lambda python, what: ([CPU], ""))
    shown = []

    def ask(dialog):
        shown.append(dialog)
        if isinstance(dialog, FailedFilesDialog):
            return 0
        _wait(app, dialog.start.isEnabled)
        dialog.start.click()
        return dialog.result()

    monkeypatch.setattr(song_work, "ask", ask)
    w = gui.MainWindow(p)
    try:
        _wait(app, lambda: not w.jobs.busy)
        changed = []
        w.state.partsChanged.connect(lambda: changed.append(1))
        w.show_library()
        separate = w.library_window.work.buttons["separate"]
        _wait(app, separate.isVisible)                          # (the window is there before the songs are)
        separate.click()
        assert w.jobs.busy and not separate.isVisible() and shown[0].parent() is w.library_window
        _wait(app, lambda: not w.jobs.busy and len(shown) == 2)
        assert len(p.parts.ids()) == 2 and "2 songs separated into parts, 1 could not be" in w.statusBar().currentMessage()
        assert shown[1].windowTitle() == "Files that could not be separated (1)" and len(changed) == 1
        assert (p.model_dir / "net.onnx").exists()

        # Then, and at every start, the notes of the parts that lack them.
        todo = [[1, 2]]
        monkeypatch.setattr(Project, "parts_unread", lambda self: todo[-1])
        monkeypatch.setattr(Project, "read_parts", lambda self, progress: (todo.append([]), ([1], [(2, "no sound")]))[1])
        w.work.separated(CPU, run.Outcome(done=[1, 2]), 1.0, 100.0)
        assert w.jobs.busy
        _wait(app, lambda: not w.jobs.busy)
        assert "parts of 1 song; 1 could not be: no sound" in w.statusBar().currentMessage()
        w.work.read_parts()
        assert not w.jobs.busy
    finally:
        w.close()
        shiboken6.delete(w)


# --- the same chords elsewhere ------------------------------------------------------


def known_chords(chord, sure=0.9):
    """`Chords` that are these, each with that chance, the rest shared by the others; two beats a second."""
    from hz441.analysis.harmony import N_CHORDS, Chords

    chord = np.asarray(chord)
    chances = np.full((len(chord), N_CHORDS), (1 - sure) / (N_CHORDS - 1))
    chances[np.arange(len(chord)), chord] = sure
    return np.arange(len(chord)) / 2, Chords(chord, chances)


def test_same_chords():
    """A sequence is found in another key, by its chances, and not by one of its chords held on."""
    from hz441.analysis.harmony import NONE, Chords
    from hz441.analysis.same_chords import BRIEF, GOOD, ChordIndex, moved, names, sequence

    song = np.repeat([0, 9 + 12, 5, 7], 4)                          # C Am F G
    assert names(song) == "C Am F G" and names(moved(song, 3)) == "E♭ Cm A♭ B♭"
    assert sequence([NONE, 1, 1, NONE, 1, 2]) == [1, 2] and moved([NONE], 3)[0] == NONE
    rng = np.random.default_rng(3)
    other = np.repeat(rng.integers(0, 24, 30), 2)
    songs = {
        1: known_chords(np.concatenate([other[:20], song, other[20:40]])),
        2: known_chords(np.concatenate([other[40:], moved(song, 3), other[:12]])),
        3: known_chords(np.concatenate([other[40:], moved(song, 10), other[:12]]), sure=0.6),    # the same, less sure
        4: known_chords(np.repeat([0, 7], [30, 30])),                                           # stays on C, then on G
        5: known_chords(song[:10]),                                                             # too short
    }
    index = ChordIndex(songs)
    assert 5 not in index and 4 in index and len(index.starts) == sum(len(songs[t][0]) - 15 for t in (1, 2, 3, 4))
    found = index.query(1, 10.1, k=5, max_per_track=1)
    assert found.time == 10 and found.chords == "C Am F G" and found.songs == 1
    assert [m.track_id for m in found.matches[:2]] == [2, 3] and {m.track_id for m in found.matches} == {2, 3, 4}
    first, second, last = found.matches
    assert first.up == 3 and first.time == 10 and first.chords == "C Am F G" and second.up == -2 and second.time == 10
    assert first.agreement == pytest.approx(0.81, abs=0.01) and second.agreement == pytest.approx(0.54, abs=0.01)
    assert last.agreement < 0.45 < GOOD                     # two of the four chords
    # Every chord counts the same, however long: written out for one pair of passages, both ways.
    p, q = songs[1][1].chances[22:38], songs[4][1].chances[20:36]
    best, turn = index.agreements(22)
    at = int(np.flatnonzero((index.track_ids[index.owner] == 4) & (index.starts - index.offsets[3] == 20))[0])

    def weights(chord):
        cuts = np.r_[0, np.flatnonzero(np.diff(chord)) + 1, len(chord)]
        w = 1 / np.maximum(np.repeat(np.diff(cuts), np.diff(cuts)), BRIEF)
        return w / w.sum()

    def turned(x, up):
        return np.concatenate([np.roll(x[:, :12], up, 1), np.roll(x[:, 12:24], up, 1), x[:, 24:]], 1)

    each = [(turned(p, up) * q).sum(1) for up in range(12)]
    value = [min(a @ weights(songs[1][1].chord[22:38]), a @ weights(songs[4][1].chord[20:36])) for a in each]
    assert best[at] == pytest.approx(max(value), abs=1e-5) and turn[at] == int(np.argmax(value))
    # One chord, or no other song: nothing.
    assert index.query(4, 2.0).matches == [] and index.query(4, 2.0).chords == "C"
    alone = ChordIndex({1: songs[1]})
    assert alone.query(1, 10.0).matches == [] and alone.query(1, 10.0, other_tracks_only=False).matches
    assert not len(ChordIndex({}).track_ids)
    # A chord read with the help of the song's other rounds is shown, but passages are compared by themselves.
    times, own = songs[1]
    helped = ChordIndex({1: (times, Chords(own.chord, np.roll(own.chances, 1, 1), alone=own.chances))})
    assert np.allclose(helped.chances, own.chances)


@pytest.mark.slow("the whole window")
def test_search_by_chords(project, tmp_path, monkeypatch):
    """Similar passages by chords: the songs of the space heard by networks or separated, read once; the column of the key; what is missing said."""
    from helpers import ids_by_label
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.across_panel import AT, CHORDS, DISTANCE, KEY
    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    monkeypatch.setattr(project, "heard", ChordStore(tmp_path))
    w = MainWindow(project)
    try:
        _wait(app, lambda: not w.jobs.busy)
        emb, tab = w.state.embedding, w.docking.docks["across"].widget().passages
        a, b = (ids_by_label(project, emb)[name] for name in ("mixed", "high"))
        _wait(app, lambda: tab.index is not None)
        tab.follow.setChecked(False)
        w.state.set_current_track(a)
        tab.by.setCurrentIndex(tab.by.findData("chords"))
        assert tab.list.isColumnHidden(DISTANCE) and not tab.list.isColumnHidden(KEY)
        _wait(app, lambda: "no song of this space" in tab.caption.text())

        def separate(tid, up=0):
            x = load_audio(project.tracks()[tid].path, SAMPLE_RATE, stereo=True)
            project.parts.save(tid, separate_blocks(Shares(), x), x, {})
            _, made = made_up_notes(emb.rows(tid).stop - emb.rows(tid).start)
            project.parts.save_notes(tid, project.cfg.key, {k: np.roll(v, up, 1) for k, v in made.items()})

        separate(b, up=2)
        w.state.partNotesRead.emit()
        _wait(app, lambda: "has no chords yet" in tab.caption.text())           # the playing song
        separate(a)
        w.state.partsChanged.emit()
        _wait(app, lambda: tab.matches)
        m = tab.matches[0]
        assert m.track_id == b and m.up == 2 and m.agreement > 0.6 and m.chords.startswith("C F")
        item = tab.list.topLevelItem(0)
        assert item.text(KEY) == "+2" and item.text(CHORDS) == m.chords and item.text(AT) == "0:00"
        assert "C F" in tab.caption.text() and "1 other song " in tab.caption.text() and tab.source == (a, 0.0)
        assert w.state.markers[1][0] == emb.rows(b).start
        known = project.chords._songs[a]
        w.state.partNotesRead.emit()
        _wait(app, lambda: tab.matches)
        assert project.chords._songs[a] is known                 # not read again
        # Heard by a network: read from that, a song that was not separated as well.
        n = {t: emb.rows(t).stop - emb.rows(t).start for t in (a, b)}
        for t, chords in ((a, [0, 7, 9 + 12, 5]), (b, [3, 10, 0 + 12, 8])):
            project.parts.delete(b)
            said = np.full((n[t], CLASSES), np.log(0.1 / (CLASSES - 1)))
            said[np.arange(n[t]), np.array(chords)[np.arange(n[t]) // 4 % 4]] = np.log(0.9)
            project.heard.save(t, "btc", said, 0.0, n[t] / emb.track_times(t)[-1])
        w.state.chordsHeard.emit()
        _wait(app, lambda: tab.matches and tab.matches[0].up == 3)
        assert "G Am F" in tab.caption.text() and tab.matches[0].track_id == b
        tab.by.setCurrentIndex(tab.by.findData("sound"))
        assert tab.matches and not tab.list.isColumnHidden(DISTANCE) and tab.list.isColumnHidden(CHORDS)
    finally:
        w.close()
        QSettings().clear()
