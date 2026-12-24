"""Sound laid on a steady beat and moved in key (`hz441.lay`), on made-up sounds."""

import numpy as np
import pytest

from hz441.lay import SR, WINDOWS, lay

BEATS = np.array([0.30, 0.83, 1.29, 1.84, 2.30, 2.86, 3.35, 3.80, 4.36])     # a player who wavers round 0.5 s
GRID = 0.30 + 0.47 * np.arange(len(BEATS))


def tone(hz, seconds=5.0):
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3)).astype(np.float32) * 0.2
    return np.stack([x, 0.5 * x], 1)


def clicks(times, seconds=5.0):
    x, rng = np.zeros((int(seconds * SR), 2), np.float32), np.random.default_rng(0)
    d = np.exp(-np.arange(4000) / 800)
    for t in times:
        i = int(round(t * SR))
        x[i:i + 4000] += (rng.standard_normal((4000, 2)) * d[:, None]).astype(np.float32) * 0.3
    return x


def onset(x, t):
    """Where the sound near t rises to a third of its peak."""
    i = int((t - 0.1) * SR)
    e = np.convolve(np.abs(x[i:i + int(0.2 * SR)]).max(1), np.ones(16) / 16, "same")
    return i / SR + np.flatnonzero(e > e.max() / 3)[0] / SR


@pytest.mark.parametrize("part", list(WINDOWS))
def test_untouched_where_nothing_changes(part):
    x = tone(220.0) + clicks(BEATS)
    y = lay(x, BEATS, BEATS, 0.0, part)
    assert y.shape == x.shape
    assert np.abs(y - x).max() < 1e-3


def test_every_beat_on_the_grid():
    x = clicks(BEATS)
    y = lay(x, BEATS, GRID, 0.0, "drums")
    late = [onset(y, g) - g - (onset(x, b) - b) for b, g in zip(BEATS, GRID)]
    assert np.abs(late).max() < 0.003
    assert len(y) == round((GRID[-1] + 5.0 - BEATS[-1]) * SR)


@pytest.mark.parametrize("part, hz, up", [("bass", 55.0, 2), ("rest", 440.0, -3), ("voice", 220.0, 1.37)])
def test_pitch_and_level(part, hz, up):
    x = tone(hz)
    y = lay(x, BEATS, GRID, up, part)
    middle = y[SR:3 * SR]
    f = np.abs(np.fft.rfft(middle[:, 0] * np.hanning(len(middle)), 16 * len(middle)))
    got = np.argmax(f) * SR / (16 * len(middle))
    assert abs(1200 * np.log2(got / (hz * 2 ** (up / 12)))) < 5
    assert abs(20 * np.log10(middle.std() / x[SR:3 * SR].std())) < 0.5
    assert np.abs(middle[:, 1] - 0.5 * middle[:, 0]).max() < 1e-3        # the stereo image


def test_short_sound_and_bad_instants():
    assert not lay(np.zeros((0, 2), np.float32), [0.0, 1.0], [0.0, 1.0]).any()
    y = lay(clicks([0.1], 0.5), [0.0, 0.4], [0.7, 1.2], 1.0, "drums")     # laid later: silence before it
    assert np.isfinite(y).all() and np.abs(y[:int(0.6 * SR)]).max() < 1e-3
    with pytest.raises(ValueError):
        lay(np.zeros((SR, 2), np.float32), [0.0, 0.5, 0.4], [0.0, 0.5, 1.0])
