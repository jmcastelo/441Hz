"""The colours of a song's parts and instruments, one for each and the same in every picture (M49).

The voice, the bass, the drums and the rest have one lightness (OKLCH 0.84), so that the portrait's lanes compare. The others were
searched for, each within the hues of its family, so that those that play together in many songs differ most, to colour-blind
eyes too (New ideas §13.17.4). Seventeen are still too many to be told apart by colour alone: a song has some six of them, and a
picture names those it shows, in itself, in its legend or under the mouse. What is left, which nobody knows, is grey. The lead voice
wears the voice's colour, as it is the voice that pictures show, and the backing voices a duller one.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QColor

from ..analysis.parts import PLAYS, label
from ..parts.pair import LEFT
from ..parts.voices import BACKING, LEAD_VOICE

GROUND = QColor("#121216")      # the pictures' background
REST = QColor("#1c1c22")        # a part that does not play
SOFT = 0.2                      # one that only just plays: this share of the way from the background to its colour
CURVE = 1.6                     # above 1: more of the shades for the loud end, where most levels lie
COLOURS = {name: QColor(code) for name, code in {
    "voice": "#a4dd98", "rest": "#6edbfc", "bass": "#ffb980", "drums": "#fbaee1",
    "trumpet": "#fcde3d", "low brass": "#aa8200", "saxophone": "#f16453", "woodwinds": "#88bd00",
    "violins": "#c685ff", "cellos": "#9853d0",
    "electric guitar": "#00d5ce", "acoustic guitar": "#00a775", "plucked strings": "#00a9cd",
    "piano": "#60a2ff", "organ": "#a3ceff", "synthesiser": "#486fe9",
    "percussion": "#ef55b0", LEFT: "#85838c", LEAD_VOICE: "#a4dd98", BACKING: "#95b49a"}.items()}
_NAMED = {label(name): name for name in COLOURS}


def named(text: str) -> str | None:
    """The part or instrument that has this `label`."""
    return _NAMED.get(text)


def shade(part: str, share: float) -> QColor:
    """This share of the way from the background to the part's colour."""
    a, b = GROUND.getRgbF(), COLOURS[part].getRgbF()
    return QColor.fromRgbF(*(float(x + (y - x) * share) for x, y in zip(a[:3], b[:3])))


def of_levels(levels: np.ndarray, colour: QColor) -> np.ndarray:
    """(…, 3) RGB in 0–255 of levels in dB beside the song's loudness: the colour itself from there up, darker the softer, and
    `REST` for a part that does not play."""
    rest, ground, loud = (np.array(c.getRgb()[:3], np.float64) for c in (REST, GROUND, colour))
    soft = ground + SOFT * (loud - ground)
    levels = np.asarray(levels)[..., None]
    u = np.clip((levels - PLAYS) / -PLAYS, 0.0, 1.0) ** CURVE
    return np.where(levels > PLAYS, soft + (loud - soft) * u, rest).round().astype(int)
