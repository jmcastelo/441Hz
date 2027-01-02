"""The sound of the lanes beside the first four (M58 step 6): the lead voice, which has no file of its own; that all of them are heard, in a file and
live; and that they leave the others as they are. The songs are those of `test_added_lanes`, the sound of each player a tone of its own."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from hz441.audition import SR
from hz441.lanes import EVERYONE, Added
from hz441.lay import WINDOWS
from hz441.parts import PARTS
from hz441.parts.store import PartsStore
from hz441.parts.voices import BACKING, LEAD_VOICE
from hz441.parts_sound import PartsStream, excerpt, render_parts
from hz441.parts_walk import PartPiece, from_recipe, to_recipe

from helpers import write_sound
from test_added_lanes import songs  # noqa: F401 - fixture
from test_bands import BEATS, walk
from test_list_of_lanes import Space

HZ = {"drums": 1000, "bass": 110, "rest": 440, "voice": 660, BACKING: 590, "trumpet": 780, "saxophone": 520, "piano": 350, "percussion": 800}
LEAD = Added("fifth", (LEAD_VOICE,), "second")
FOUR_OF_THEM = (LEAD, Added("sixth", (BACKING,), "with", "fifth"), Added("seventh", ("trumpet",)), Added("eighth", ("saxophone",), "with", "seventh"))


def tone(hz, seconds, loud=0.05):
    x = loud * np.sin(2 * np.pi * hz * np.arange(int(seconds * SR)) / SR)
    return np.stack([x, x], 1).astype(np.float32)


@pytest.fixture(scope="module")
def sound(songs, tmp_path_factory):  # noqa: F811
    """The files of the songs, made when they are asked for. In one of three somebody sings behind the lead: their tone is in the voice as well."""
    folder = tmp_path_factory.mktemp("sound")

    def file(tid, source):
        path, i = folder / f"{tid}-{source}.wav", int(tid) - 100
        if not path.exists() and (source != BACKING or i % 3 == 0):
            high, seconds = 2 ** (songs.tuning[i] / 12), float(songs.ends[(i + 1) * BEATS - 1])
            write_sound(path, tone(HZ[source] * high, seconds) + (tone(HZ[BACKING] * high, seconds) if source == "voice" and i % 3 == 0 else 0))
        return path
    return file


@pytest.fixture(scope="module")
def eight(songs):  # noqa: F811
    return walk(songs, 60, mix_more=FOUR_OF_THEM)


def heard(x):
    """The loudest tone (Hz) of a sound."""
    x = x[:, 0] * np.hanning(len(x))
    return np.argmax(np.abs(np.fft.rfft(x, 8 * len(x)))) * SR / (8 * len(x))


def loud(x, hz):
    """How loud a tone is in a sound: its amplitude."""
    t, window = np.arange(len(x)) / SR, np.hanning(len(x))
    return 2 * abs(np.sum(x[:, 0] * window * np.exp(-2j * np.pi * hz * t))) / window.sum()


# --- the lead voice ------------------------------------------------------------------------------------


@pytest.mark.parametrize("longer", [0, -300, 300], ids=["as long", "the others are shorter", "the others are longer"])
def test_the_lead_is_the_voice_without_the_others(tmp_path, longer):
    lead, behind = tone(660, 2), tone(590, 2)
    write_sound(tmp_path / "voice.wav", lead + behind)
    write_sound(tmp_path / f"{BACKING}.wav", tone(590, 3)[:len(lead) + longer])
    at, n = int(1.5 * SR), min(len(lead), len(lead) + longer) - int(1.5 * SR)
    got = excerpt(LEAD_VOICE, lambda what: tmp_path / f"{what}.wav", 1.5, 1.0)
    assert len(got) == len(lead) - at and np.abs(got[:n] - lead[at:at + n]).max() < 1e-3
    assert np.abs(got[n:] - (lead + behind)[at + n:]).max(initial=0) < 1e-3


def test_who_sings_alone_is_the_lead(tmp_path):
    voice = tone(660, 1)
    write_sound(tmp_path / "voice.wav", voice)
    for source in (LEAD_VOICE, "voice"):
        assert np.abs(excerpt(source, lambda what: tmp_path / f"{what}.wav", 0.0, 1.0) - voice).max() < 1e-3


def test_the_whole_voice_has_them_all(tmp_path):
    write_sound(tmp_path / "voice.wav", tone(660, 1) + tone(590, 1))
    write_sound(tmp_path / f"{BACKING}.wav", tone(590, 1))
    whole, behind = (excerpt(source, lambda what: tmp_path / f"{what}.wav", 0.0, 1.0) for source in ("voice", BACKING))
    assert loud(whole, 590) == pytest.approx(0.05, abs=2e-3) and heard(behind) == pytest.approx(590, abs=1)


def test_every_separated_song_has_a_lead(tmp_path):
    """A file of its own it never has; backing voices only where there are some."""
    store = PartsStore(tmp_path)
    for tid, files in ((1, ("voice",)), (2, ("voice", BACKING)), (3, ())):
        store.path(tid).mkdir(parents=True)
        for name in files:
            store.sound(tid, name).write_bytes(b"")
    assert [(store.has(tid, LEAD_VOICE), store.has(tid, BACKING)) for tid in (1, 2, 3)] == [(True, False), (True, True), (False, False)]


def test_everybody_has_a_window():
    """That of the voice for those who sing (New ideas §13.23)."""
    assert {*PARTS, *EVERYONE} == set(WINDOWS) and WINDOWS[LEAD_VOICE] == WINDOWS[BACKING] == WINDOWS["voice"]


@pytest.mark.parametrize("source, window", [("bass", 4096), (LEAD_VOICE, 2048)])
def test_it_reads_as_much_as_it_plays(tmp_path, monkeypatch, source, window):
    """And what its windows reach for at both ends, where it is as loud as in its middle; no more, as that would take time."""
    from hz441 import parts_sound
    from hz441.shadow import crossfade_ends

    write_sound(tmp_path / ("voice.wav" if source == LEAD_VOICE else f"{source}.wav"), tone(660, 6))
    asked, read = [], parts_sound.decode_excerpt
    monkeypatch.setattr(parts_sound, "decode_excerpt", lambda path, start, seconds: asked.append((start, start + seconds)) or read(path, start, seconds))
    p = PartPiece(0.0, 1.0, 1, 2.0, 0.0, 0.0, source_length=1.0, lane="voice", beats=2, marks=(2.0, 2.5, 3.0), source=source)
    for crossfade in (0.0, 0.1):
        (lead, tail), more = crossfade_ends(crossfade), 2 * window / SR
        _at, y = parts_sound.part_audio(p, lambda what: tmp_path / f"{what}.wav", crossfade)
        assert asked.pop() == pytest.approx((2.0 - lead - more, 3.0 + tail + more)) and not asked
        fading = int(crossfade * SR)
        inside = y[fading:len(y) - fading or None]
        assert len(y) == pytest.approx((1 + lead + tail) * SR, abs=2)
        assert all(np.abs(part).max() == pytest.approx(0.05, abs=2e-3) for part in (inside[:200], inside[20000:20200], inside[-202:-2]))


# --- all of them ---------------------------------------------------------------------------------------


@pytest.mark.slow("renders a walk, lane by lane")
def test_each_lane_plays_who_it_says(songs, sound, eight):  # noqa: F811
    """In the walk's key, and the lead without those who sing behind it, also where the song has some."""
    behind = set()
    for lane in FOUR_OF_THEM:
        out = render_parts(eight.plan, sound, (0.0, 24.0), parts=[lane.key])
        pieces = [p for p in eight.plan.lanes[lane.key].pieces if p.at + p.length < 24 and p.length > 1]
        assert pieces and {p.source for p in pieces} == set(lane.players)
        for p in pieces:
            here, high = out[int((p.at + 0.2) * SR):int((p.at + p.length - 0.2) * SR)], 2 ** ((p.up + songs.tuning[0]) / 12)
            assert abs(1200 * np.log2(heard(here) / (HZ["voice" if p.source == LEAD_VOICE else p.source] * high))) < 8
            if p.source == LEAD_VOICE:
                assert loud(here, HZ[BACKING] * high) < 0.03 * loud(here, HZ["voice"] * high)
                behind.add((p.track_id - 100) % 3 == 0)
    assert behind == {True, False}


@pytest.mark.slow("renders a walk twice")
def test_a_file_and_live_are_the_same(songs, sound, eight):  # noqa: F811
    whole, without = (render_parts(eight.plan, sound, (20.0, 22.0), parts) for parts in (None, PARTS))
    assert np.abs(whole - without).max() > 0.02
    stream = PartsStream()
    try:
        stream.set_plan(eight.plan, sound, songs.track_ids)
        stream.seek(20.0)
        stream.prefetch(wait=True)
        live = np.concatenate([stream.render(441) for _ in range(200)])
        assert np.abs(live[SR // 100:] - whole[SR // 100:]).max() < 1e-3
        assert set(stream.loudness(21.0)) == {*PARTS, *(lane.key for lane in FOUR_OF_THEM)}
    finally:
        stream.close()


@pytest.mark.slow("renders two walks")
def test_the_others_are_as_loud_as_without_them(songs, sound, eight):  # noqa: F811
    """So one hears what a lane adds: the sum is not turned down for it."""
    alone = render_parts(walk(songs, 60).plan, sound, (10.0, 25.0))
    assert np.array_equal(alone, render_parts(eight.plan, sound, (10.0, 25.0), PARTS)) and np.abs(alone).max() > 0.05
    more = sum(render_parts(eight.plan, sound, (10.0, 25.0), [lane.key]) for lane in FOUR_OF_THEM)
    assert np.abs(render_parts(eight.plan, sound, (10.0, 25.0)) - alone - more).max() < 1e-5


@pytest.mark.slow("renders a walk three times")
def test_a_slider_for_each(songs, sound, eight):  # noqa: F811
    span, gains = (20.0, 24.0), {"fifth": 0.5, "seventh": 0.0}
    whole, softer = (render_parts(eight.plan, sound, span, gains=g) for g in (None, gains))
    fifth, seventh = (render_parts(eight.plan, sound, span, [lane]) for lane in gains)
    assert np.abs(fifth).max() > 0.01 and np.abs(seventh).max() > 0.01
    assert np.abs(whole - fifth / 2 - seventh - softer).max() < 1e-5


def test_opened_again(songs, tmp_path):  # noqa: F811
    """A lead voice is known to be there though it has no file; a choir that is there no more is missed, and the songs are named."""
    w, store = walk(songs, 40, mix_more=FOUR_OF_THEM), PartsStore(tmp_path)
    for p in w.plan.pieces:
        store.path(p.track_id).mkdir(parents=True, exist_ok=True)
        store.sound(p.track_id, "voice" if p.source == LEAD_VOICE else p.source).write_bytes(b"")
    tracks = {int(t): SimpleNamespace(path=f"/music/{t}.flac", label=f"song {t}") for t in songs.track_ids}
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, tracks, "all")))
    plan, missing = from_recipe(data, Space(songs), tracks, store)
    assert not missing and [(p.lane, p.source, p.row) for p in plan.pieces] == [(p.lane, p.source, p.row) for p in w.plan.pieces]
    choir = {p.track_id for p in w.plan.lanes["sixth"].pieces}
    for tid in choir:
        store.sound(tid, BACKING).unlink()
    plan, missing = from_recipe(data, Space(songs), tracks, store)
    assert set(missing) == {f"song {tid}" for tid in choir} and not plan.lanes["sixth"].pieces and len(plan.lanes["fifth"].pieces) == len(w.plan.lanes["fifth"].pieces)
