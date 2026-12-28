"""The pictures of the harmony meter. Each is painted twice, with one thing changed, and the pixels that differ show where that thing is.
Its place must follow from the music: octaves upwards, semitones clockwise. (Margins and sizes are free.)"""

import math

import numpy as np
import pytest

from hz441.analysis.meters import FIFTHS
from hz441.features.pitch import MIDI_LOW, N_NOTES
from hz441.gui import meters_panel
from hz441.gui.meters_panel import HarmonyMeter

SIZE = 360


@pytest.fixture
def meter():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    m = HarmonyMeter()
    m.resize(SIZE, SIZE)
    m.keep = app
    yield m
    m.close()


def set_up(m, mode):
    m.set_mode(mode)
    n = N_NOTES if m.octaves else 12
    m.ball.value, m.ball.peak = np.zeros(n), np.zeros(n)


def picture(m):
    """(high, wide, 3)"""
    from PySide6.QtGui import QImage
    image = m.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1, 4)[:, :image.width(), :3].astype(int)


def differs(m, change):
    """(x, y) of the pixels that a change moves, by far enough to be seen."""
    before = picture(m)
    change()
    y, x = np.nonzero(np.abs(picture(m) - before).max(axis=2) > 24)
    assert len(x), "nothing has changed"
    return x, y


def one(m, k, v=1.0):
    def change():
        m.ball.value[:] = 0
        m.ball.value[k] = v
    return change


def middle(at):
    x, y = at
    return (x.min() + x.max()) / 2, (y.min() + y.max()) / 2


def name_of(m, monkeypatch, pc):
    """(x, y) where the name of a pitch class is written: what goes when it has none."""
    names = list(meters_panel.PITCH_CLASSES)
    try:
        return middle(differs(m, lambda: monkeypatch.setattr(meters_panel, "PITCH_CLASSES", [n if i != pc else "" for i, n in enumerate(names)])))
    finally:
        monkeypatch.setattr(meters_panel, "PITCH_CLASSES", names)


def polar(x, y):
    """(steps of 30° clockwise from the top, distance) from the middle of the picture."""
    x, y = x - (SIZE - 1) / 2, y - (SIZE - 1) / 2
    return (math.degrees(math.atan2(x, -y)) / 30) % 12, math.hypot(x, y)


def near(steps, wanted, by=0.12):
    return abs((steps - wanted + 6) % 12 - 6) < by


def test_nothing_before_the_first_reading(meter):
    """The octave pictures wait for 84 notes."""
    set_up(meter, "bars")
    meter.set_mode("grid")
    assert np.ptp(picture(meter).reshape(-1, 3), axis=0).max() == 0


# --- 84 semitones in a grid ---------------------------------------------------------------------------

class TestGrid:
    @pytest.fixture(autouse=True)
    def grid(self, meter):
        set_up(meter, "grid")

    def cell(self, m, k):
        m.ball.value[:] = 0
        return middle(differs(m, one(m, k)))

    def test_pitch_classes_across_and_octaves_up(self, meter):
        x0, y0 = self.cell(meter, 0)
        wide, tall = self.cell(meter, 1)[0] - x0, y0 - self.cell(meter, 12)[1]
        assert wide > 10 and tall > 10
        for k in (0, 11, 12, 40, 83):
            x, y = self.cell(meter, k)
            assert x == pytest.approx(x0 + wide * (k % 12), abs=6) and y == pytest.approx(y0 - tall * (k // 12), abs=4)
        assert 0 < x0 and x0 + 11 * wide < SIZE and y0 < SIZE and y0 - 6 * tall > 0

    def test_louder_is_stronger(self, meter):
        x, y = (int(v) for v in self.cell(meter, 40))
        seen = []
        for v in (0.0, 0.2, 0.6, 1.0):
            one(meter, 40, v)()
            seen.append(picture(meter)[y, x])
        far = [np.abs(s - seen[0]).sum() for s in seen]
        assert far == sorted(far) and len(set(far)) == 4

    def test_the_bass_has_a_frame(self, meter):
        x, y = self.cell(meter, 40)
        meter.ball.value[:] = 0
        at = differs(meter, lambda: setattr(meter, "bass", MIDI_LOW + 40))
        assert middle(at) == pytest.approx((x, y), abs=1.5)
        assert not np.any((np.abs(at[0] - x) < 3) & (np.abs(at[1] - y) < 3))                # hollow

    @pytest.mark.parametrize("k", [3.0, 40.5])
    def test_the_register_is_a_line_with_its_name(self, meter, k):
        low, high = self.cell(meter, 0)[1], self.cell(meter, 72)[1]
        meter.ball.value[:] = 0
        x, y = differs(meter, lambda: setattr(meter, "register", MIDI_LOW + k))
        line = [v for v in np.unique(y) if np.count_nonzero(y == v) > SIZE / 4]
        tall = (low - high) / 6
        assert np.mean(line) == pytest.approx(low + tall / 2 - (k + 0.5) / 12 * tall, abs=1.5)       # half a semitone is the middle of a note
        assert x.max() > self.cell(meter, 11)[0] + 15                                                # the name, to the right

    def test_no_register_line_outside(self, meter):
        before = picture(meter)
        meter.register = MIDI_LOW + 100.0
        assert np.array_equal(picture(meter), before)


    def test_names_below_and_beside(self, meter, monkeypatch):
        (left, low), wide = self.cell(meter, 0), self.cell(meter, 1)[0] - self.cell(meter, 0)[0]
        for pc in (0, 1, 11):
            x, y = name_of(meter, monkeypatch, pc)
            assert x == pytest.approx(left + pc * wide, abs=4) and low < y < SIZE
        rows = np.ptp(picture(meter)[:, :int(left - wide / 2)].max(axis=2), axis=1) > 60          # where something is written, left of the cells
        for octave in range(7):
            y = self.cell(meter, 12 * octave)[1]
            assert rows[int(y) - 6:int(y) + 6].any()
        assert not rows[int(low) + 14:].any()

    def test_the_colour_of_a_note_in_every_octave(self, meter):
        def colour(k):
            x, y = self.cell(meter, k)
            return picture(meter)[int(y), int(x)]

        c, g, f_sharp = colour(0), colour(7), colour(6)
        assert np.abs(c - colour(48)).max() < 3
        assert np.abs(c - g).sum() < 0.6 * np.abs(c - f_sharp).sum()                        # as on the circle of fifths


# --- on a spiral ------------------------------------------------------------------------------------------

class TestSpiral:
    @pytest.fixture(autouse=True)
    def spiral(self, meter):
        set_up(meter, "spiral")

    def dot(self, m, k):
        m.ball.value[:] = 0
        return middle(differs(m, one(m, k)))

    def test_an_octave_a_turn(self, meter):
        far = {}
        for k in (12, 27, 42, 57, 72, 83):
            steps, far[k] = polar(*self.dot(meter, k))
            assert near(steps, k % 12, 0.2)
        a_note = np.diff(list(far.values())) / np.diff(list(far))
        assert a_note.min() > 0 and np.ptp(a_note) < 0.25 * a_note.mean()                     # outwards, evenly
        assert SIZE * 0.35 < far[83] < SIZE / 2

    def test_louder_is_larger(self, meter):
        size = [len(differs(meter, one(meter, 60, v))[0]) for v in (0.3, 1.0)]
        assert size[1] > 1.5 * size[0]

    def test_the_bass_and_the_register(self, meter):
        for name, k in (("bass", 43), ("register", 59)):
            at = self.dot(meter, k)
            meter.ball.value[:] = 0
            assert middle(differs(meter, lambda name=name, k=k: setattr(meter, name, MIDI_LOW + k))) == pytest.approx(at, abs=1.5)

    def test_a_register_beyond_the_notes_stays_at_the_end(self, meter):
        at = self.dot(meter, N_NOTES - 1)
        meter.ball.value[:] = 0
        assert middle(differs(meter, lambda: setattr(meter, "register", 200.0))) == pytest.approx(at, abs=1.5)

    def test_names_around(self, meter, monkeypatch):
        for pc in (0, 3, 7, 8):
            steps, far = polar(*name_of(meter, monkeypatch, pc))
            assert near(steps, pc, 0.25) and SIZE * 0.4 < far < SIZE / 2

    def test_octaves_are_named(self, meter, monkeypatch):
        """C2, C4 and C6: to the right of the ray of C, within their turn."""
        dots = [self.dot(meter, k) for k in (12, 36, 60)]
        meter.ball.value[:] = 0
        x, y = differs(meter, lambda: monkeypatch.setattr(meters_panel, "_dim", lambda w: meters_panel.QColor(0, 0, 0, 0)))
        for dx, dy in dots:
            mine = np.abs(y - dy) < 14
            assert np.count_nonzero(mine) > 10 and 0 < x[mine].mean() - dx < 30
        assert all(np.abs(y[:, None] - np.array([d[1] for d in dots])).min(axis=1) < 24)


# --- in a circle, or side by side ---------------------------------------------------------------------------

ORDERS = {"wheel": FIFTHS, "chromatic": list(range(12))}


@pytest.fixture(params=ORDERS)
def circle(request, meter, monkeypatch):
    """The meter and the order of the pitch classes round it, without arrow and chord."""
    set_up(meter, request.param)
    monkeypatch.setattr(meters_panel, "chroma_vector", lambda v: (0.0, 0.0))
    monkeypatch.setattr(meters_panel, "CHORD_FLOOR", 2.0)
    return meter, ORDERS[request.param]


def test_wedges_in_their_order(circle):
    meter, order = circle
    for pc in (0, 1, 7, 10):
        meter.ball.value[:] = 0
        x, y = differs(meter, one(meter, pc))
        steps = [(polar(a, b)[0] - order.index(pc) + 6) % 12 - 6 for a, b in zip(x, y) if polar(a, b)[1] > 60]
        assert min(steps) == pytest.approx(-0.45, abs=0.06) and max(steps) == pytest.approx(0.45, abs=0.06)     # a little less than a twelfth


def test_wedges_as_long_as_the_pitch_class_is_strong(circle):
    meter, _ = circle

    def reach(v):
        meter.ball.value[:] = 0
        return max(polar(a, b)[1] for a, b in zip(*differs(meter, one(meter, 0, v))))

    half, full = reach(0.5), reach(1.0)
    inner = 2 * half - full
    assert reach(0.75) == pytest.approx((half + full) / 2, abs=2) and 0 < inner < full / 3 and full < SIZE / 2


def test_the_recent_peak_is_an_arc_beyond_the_wedge(circle):
    meter, order = circle
    ends = max(polar(a, b)[1] for a, b in zip(*differs(meter, one(meter, 4, 0.8))))
    meter.ball.value[:] = 0

    def change():
        meter.ball.peak[4] = 0.8

    at = [polar(a, b) for a, b in zip(*differs(meter, change))]
    far = [r for s, r in at if r > 60]
    assert near(np.mean([s for s, r in at if r > 60]), order.index(4)) and max(far) == pytest.approx(ends, abs=3) and np.ptp(far) < 12


def test_names_outside_the_circle(circle, monkeypatch):
    meter, order = circle
    for pc in (0, 3, 7, 8):
        steps, far = polar(*name_of(meter, monkeypatch, pc))
        assert near(steps, order.index(pc), 0.25) and SIZE * 0.4 < far < SIZE / 2


@pytest.mark.parametrize("steps", [0.0, 2.5, 7.0])
def test_the_arrow_points_at_the_tonal_centre(meter, monkeypatch, steps):
    set_up(meter, "wheel")

    def arrow(strength):
        monkeypatch.setattr(meters_panel, "chroma_vector", lambda v: (steps, 0.0))
        at = [polar(a, b) for a, b in zip(*differs(meter, lambda: monkeypatch.setattr(meters_panel, "chroma_vector", lambda v: (steps, strength))))]
        assert near(np.angle(np.mean([np.exp(1j * s * np.pi / 6) for s, r in at if r > 20])) * 6 / np.pi, steps)
        return max(r for _, r in at)

    assert arrow(0.3) - arrow(0.2) == pytest.approx(arrow(0.2) - arrow(0.1), abs=2)      # longer the clearer it is (its tip is always as large),
    assert arrow(0.2) > arrow(0.1) + 20 and arrow(0.9) == pytest.approx(arrow(0.5), abs=1) and arrow(0.9) < SIZE / 2      # up to the rim


class TestTheChordOnTheCircle:
    @pytest.fixture(autouse=True)
    def chromatic(self, meter):
        set_up(meter, "chromatic")

    def shape(self, m, monkeypatch, notes, v=1.0):
        """(steps, distance) of what the chord's polygon paints."""
        m.ball.value[:] = 0
        m.ball.value[list(notes)] = v
        floor = meters_panel.CHORD_FLOOR
        monkeypatch.setattr(meters_panel, "CHORD_FLOOR", 2.0)
        before = picture(m)
        monkeypatch.setattr(meters_panel, "CHORD_FLOOR", floor)
        y, x = np.nonzero(np.abs(picture(m) - before).max(axis=2) > 24)
        return [polar(a, b) for a, b in zip(x, y)]

    def test_corners_at_its_notes(self, meter, monkeypatch):
        at = self.shape(meter, monkeypatch, [0, 4, 7])
        rim = max(r for _, r in at)
        corners = [s for s, r in at if r > 0.97 * rim]
        assert {round(s) % 12 for s in corners} == {0, 4, 7}

    def test_two_notes_are_a_line_and_one_is_nothing(self, meter, monkeypatch):
        assert self.shape(meter, monkeypatch, [2, 9]) and not self.shape(meter, monkeypatch, [2])

    def test_none_while_all_is_faint(self, meter, monkeypatch):
        floor = meters_panel.CHORD_FLOOR
        assert self.shape(meter, monkeypatch, [0, 4, 7], floor) and not self.shape(meter, monkeypatch, [0, 4, 7], floor - 0.01)

    def test_the_circle_of_fifths_has_no_chord(self, meter, monkeypatch):
        set_up(meter, "wheel")
        assert not self.shape(meter, monkeypatch, [0, 4, 7])


class TestBars:
    @pytest.fixture(autouse=True)
    def bars(self, meter):
        set_up(meter, "bars")

    def bar(self, m, pc, v=1.0):
        m.ball.value[:] = 0
        x, y = differs(m, one(m, pc, v))
        return x.min(), x.max(), y.min(), y.max()

    def test_side_by_side_from_the_ground(self, meter):
        all_ = [self.bar(meter, pc) for pc in range(12)]
        wide = np.diff([(a + b) / 2 for a, b, *_ in all_])
        assert wide.min() > SIZE / 14 and np.ptp(wide) <= 1.5                               # in order, as wide as each other
        assert all(b < a for (_, b, *_), (a, *_) in zip(all_, all_[1:]))                    # and apart
        assert all_[0][0] < 12 and all_[-1][1] > SIZE - 12
        assert len({b[3] for b in all_}) == 1 and all_[0][3] < SIZE - 12                    # with room for the names

    def test_as_tall_as_it_is_strong(self, meter):
        *_, top, ground = self.bar(meter, 5)
        *_, half, _ = self.bar(meter, 5, 0.5)
        assert ground - half == pytest.approx((ground - top) / 2, abs=2) and top < 10

    def test_the_recent_peak(self, meter):
        left, right, half, _ = self.bar(meter, 5, 0.5)
        meter.ball.value[:] = 0

        def change():
            meter.ball.peak[5] = 0.5

        x, y = differs(meter, change)
        mark = y < SIZE - 40
        assert (x[mark].min(), x[mark].max()) == pytest.approx((left, right), abs=1) and y[mark].mean() == pytest.approx(half, abs=2)

    def test_names_below(self, meter, monkeypatch):
        for pc in (0, 1, 11):
            left, right, _, ground = self.bar(meter, pc)
            x, y = name_of(meter, monkeypatch, pc)
            assert x == pytest.approx((left + right) / 2, abs=2) and ground < y < SIZE

    def test_the_colour_of_its_place_among_the_fifths(self, meter):
        """C and G, neighbours there, look more alike than C and F sharp, opposite each other."""
        def colour(pc):
            left, right, top, ground = self.bar(meter, pc)
            return picture(meter)[(top + ground) // 2, (left + right) // 2]

        c, g, f_sharp = colour(0), colour(7), colour(6)
        assert np.abs(c - g).sum() < 0.6 * np.abs(c - f_sharp).sum()


def test_a_change_of_mode_paints_anew(meter, monkeypatch):
    asked = []
    monkeypatch.setattr(meter, "update", lambda: asked.append(meter.mode))
    meter.set_mode("wheel")
    assert asked == ["wheel"] and meter.wheel
    meter.set_wheel(False)
    assert not meter.wheel and asked == ["wheel", "bars"]
    meter.set_wheel(True)
    assert meter.wheel
    meter.set_mode("unknown")
    assert not meter.wheel and meter.minimumHeight() == HarmonyMeter.HEIGHTS["bars"] and meter.toolTip() == HarmonyMeter.TIPS["bars"]
