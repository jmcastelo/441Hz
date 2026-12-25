"""A song as the picture of who leads in it (M49): the portrait's circle, with the tune for its ribbon.

Time runs clockwise from twelve o'clock, one turn the whole song, as in the portrait of its sound (`analysis.portrait`). Each beat
is a wedge again, but it shows the one who leads there (`analysis.lead`), the singer or an instrument, in a colour of its own:

- its distance from the centre is the height of the leader's line, from E1 to E6 for every song, so that songs compare;
- its thickness is how loud the leader is beside the song, from `QUIET` to `LOUD`.

The drums have no line: in their solos each beat is a **spoke**, as long as they are loud. Where the leader rests nothing is drawn.
The **stretches** that each of them leads (`Lead.stretches`) are arcs on the rim, open where nobody leads.

*Hairy*, each beat has its own note; *smooth*, the median of the `SMOOTH` beats around that have one, which draws the course
of a tune rather than its leaps. No Qt.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .lead import Lead
from .portrait import Turn, angles

LOWEST, HIGHEST = 28.0, 88.0    # MIDI: E1 is nearest the centre, E6 farthest out
RADII = (0.16, 0.86)            # shares of the picture's radius
QUIET, LOUD = -24.0, 2.0        # dB beside the song
HALF = (0.008, 0.062)           # half the thickness: the quietest's, and what the loudest has over it; together they end inside the rim
SPOKE = (58.0, 0.17)            # the drums' spokes: where their middle is (MIDI), and half the loudest's length
SMOOTH = 5                      # beats


@dataclass
class LeadPortrait(Turn):
    lead: Lead
    who: np.ndarray             # (n,) who leads (of `lead.names`), −1 where nobody does
    level: np.ndarray           # (n,) how loud the leader is, dB beside the song
    heights: np.ndarray         # (names, n) the lines as drawn, MIDI
    stretches: list[tuple[int, int, int]]   # (first beat, end beat, who)

    def name(self, b: int) -> str | None:
        """Who leads at beat b."""
        return self.lead.names[self.who[b]] if self.who[b] >= 0 else None

    def behind(self) -> list[int]:
        """Those who can be drawn behind the leader: all that play a line. Percussion only if it leads somewhere, as a vibraphone
        does: else its line means nothing."""
        led = {i for _, _, i in self.stretches}
        return [i for i, name in enumerate(self.lead.names)
                if np.isfinite(self.heights[i]).any() and (name != "percussion" or i in led)]

    def shares(self) -> dict[str, float]:
        """{who: the share of the song it leads}, in the order in which they come in."""
        turn = np.append(self.start, 2 * np.pi)
        out: dict[str, float] = {}
        for a, b, i in self.stretches:
            name = self.lead.names[i]
            out[name] = out.get(name, 0.0) + float(turn[b] - turn[a]) / (2 * np.pi)
        return out


def loudness(levels: np.ndarray) -> np.ndarray:
    """0 (`QUIET`) to 1 (`LOUD`)."""
    return np.clip((np.asarray(levels, np.float64) - QUIET) / (LOUD - QUIET), 0.0, 1.0)


def distance(midi: np.ndarray | float) -> np.ndarray:
    """From the centre, of a note."""
    return RADII[0] + (RADII[1] - RADII[0]) * np.clip((np.asarray(midi, np.float64) - LOWEST) / (HIGHEST - LOWEST), 0.0, 1.0)


def half_thickness(levels: np.ndarray) -> np.ndarray:
    return HALF[0] + HALF[1] * loudness(levels) ** 1.3


def _medians(lines: np.ndarray, width: int) -> np.ndarray:
    """(names, n) the median of those of the `width` beats around that are not NaN; NaN where the beat itself is."""
    padded = np.pad(np.asarray(lines, np.float64), ((0, 0), (width // 2, width // 2)), constant_values=np.nan)
    window = np.sort(np.lib.stride_tricks.sliding_window_view(padded, width, axis=1), axis=2)       # (NaN last)
    count = np.maximum(np.isfinite(window).sum(axis=2, keepdims=True), 1)
    low, high = (np.take_along_axis(window, k, axis=2)[..., 0] for k in ((count - 1) // 2, count // 2))
    return np.where(np.isfinite(lines), (low + high) / 2, np.nan)


def lead_portrait(track_id: int, times: Sequence[float], durations: Sequence[float], lead: Lead, smooth: bool = False) -> LeadPortrait:
    times, durations = np.asarray(times, np.float64), np.asarray(durations, np.float64)
    start, end, total = angles(times, durations)
    beats, names = np.arange(len(times)), lead.names
    heights = _medians(lead.lines, SMOOTH) if smooth else np.asarray(lead.lines, np.float64)
    drums = lead.levels[names.index("drums")]
    if "percussion" in names:           # (their solo is often heard as that)
        drums = np.maximum(drums, lead.levels[names.index("percussion")])
    solo = lead.who == names.index("drums")
    level = np.where(solo, drums, lead.levels[lead.who, beats])
    stretches, who = lead.stretches(), np.full(len(times), -1)
    for a, b, i in stretches:
        who[a:b] = i
    return LeadPortrait(
        track_id=int(track_id), times=times, start=start, end=end, duration=total,
        radius=np.where(solo, distance(SPOKE[0]), np.nan_to_num(distance(heights[lead.who, beats]), nan=RADII[0])),
        half=np.where(solo, SPOKE[1] * loudness(level), half_thickness(level)),
        audible=lead.sounding & (who >= 0), lead=lead, who=who, level=level, heights=heights, stretches=stretches)
