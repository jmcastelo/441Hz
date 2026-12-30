"""Chords as one writes them (M57): `C G Am F` is four bars with a chord each, `C | Am F | G` three bars of which the second is divided.

A bar has four beats, as everywhere in walks that mix parts, and holds one, two or four chords of equal length. A chord is major or
minor: what else is written of it, `G7` or `Am9/E`, is understood, but such chords count as their plain ones, as the chords of the
songs do that they are compared with (`analysis.harmony`). A dash is a place where anything may sound.

A mark of the wishes (`wishes`) has them as a text, always written alike (`tidy`), and repeats them until the next one. They are written
as if in C major or A minor; in which key they sound, `parts_wishes.Guide` says. No Qt.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from .analysis.harmony import NONE, chord_name

BAR = 4             # beats
MOST = 64           # bars
SHARE = (1, 2, 4)   # chords that a bar can hold
NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
LETTERS = "CDEFGAB"
TONICS = ("C", "D♭", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")      # what the major keys are called
ANYTHING = ("–", "-", "?", "n.c.", "nc")

_CHORD = re.compile(r"([A-Ga-g])([#♯b♭]?)(maj|M|Δ|min|mi|m|-|dim|°|o|ø)?((?:maj|M|Δ|aug|\+|sus|add|dim|[#♯b♭]?\d+|[(),])*)(?:/[A-Ga-g][#♯b♭]?)?")

Bars = tuple[tuple[int, ...], ...]      # of each bar its chords, numbered as in `analysis.harmony`


def chord(word: str) -> int:
    """The number of a chord by its name."""
    if word.lower() in ANYTHING:
        return NONE
    found = _CHORD.fullmatch(word)
    if found is None:
        raise ValueError(f"“{word}” is no chord")
    note, sign, kind, _ = found.groups()
    root = (NOTES[note.upper()] + (0 if not sign else 1 if sign in "#♯" else -1)) % 12
    return root + (12 if kind and kind not in ("maj", "M", "Δ") else 0)


@lru_cache(256)
def read(text: str) -> Bars:
    """The bars of a text; `ValueError` says what cannot be read."""
    bars = [bar.split() for bar in text.split("|") if bar.strip()] if "|" in text else [[word] for word in text.split()]
    out = tuple(tuple(chord(word) for word in bar) for bar in bars)
    if all(c == NONE for bar in out for c in bar):
        raise ValueError("no chord is written there")
    if any(len(bar) not in SHARE for bar in out):
        raise ValueError("a bar holds one, two or four chords")
    if len(out) > MOST:
        raise ValueError(f"these are more than {MOST} bars")
    return out


def written(bars: Sequence[Sequence[int]], key: int = 0) -> str:
    """The text of some bars: with lines between them only if one of them is divided. `key`: as they sound in that one, 0–11 (`name_in`)."""
    words = [" ".join(name_in(c, key) for c in bar) for bar in bars]
    if all(len(bar) == 1 for bar in bars):
        return " ".join(words)
    return " | ".join(words) if len(words) > 1 else words[0] + " |"


def tidy(text: str) -> str:
    """The same chords as they are always written."""
    return written(read(text))


@lru_cache(256)
def by_the_beat(text: str) -> np.ndarray:
    """(beats,) the chords of a text."""
    out = np.array([c for bar in read(text) for c in bar for _ in range(BAR // len(bar))], np.int64)
    out.setflags(write=False)
    return out


def sounding(text: str, key: int) -> str:
    """The names of the chords of a text as they sound in a key."""
    return written(read(text), key)


def name_in(chord: int, key: int) -> str:
    """The name of a chord, numbered as if in C major, that it has in a key: G is A♭ in D♭ major, though the chords of songs, whose key does not
    count, have one name each (`chord_name`: C♯, but A♭). It has that one here too if the other would be an odd one, such as E♯."""
    plain = chord_name(chord, short=True)
    if chord == NONE or key == 0:
        return plain
    steps, note = LETTERS.index(plain[0]) + LETTERS.index(TONICS[key][0]), (chord + key) % 12
    letter = LETTERS[steps % 7]
    sign = (note - NOTES[letter] + 6) % 12 - 6
    name = letter + {-1: "♭", 0: "", 1: "♯"}.get(sign, "?")
    if "?" in name or name in ("E♯", "B♯", "C♭", "F♭"):
        return chord_name(note + chord // 12 * 12, short=True)
    return name + ("m" if chord >= 12 else "")
