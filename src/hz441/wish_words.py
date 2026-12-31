"""What one wishes of a mixed walk (`wishes`), in words: the names of the rows, the keys and the steps between them, what a mark asks for,
and moments as one reads and types them. No Qt.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from .analysis.parts import label
from .sections import Section
from .wishes import Row
from .written_chords import sounding

if TYPE_CHECKING:
    from .who_can import Span

# A major key and its relative minor have the same notes, so they are one wish: C major and A minor, and so on up by semitones.
KEYS = ("C / Am", "D♭ / B♭m", "D / Bm", "E♭ / Cm", "E / C♯m", "F / Dm", "F♯ / D♯m", "G / Em", "A♭ / Fm", "A / F♯m", "B♭ / Gm", "B / G♯m")
STEPS = {           # semitones up -> the name; from near to far: a fifth away six of the seven notes are the same, a tritone away two
    7: "a fifth up", -7: "a fifth down", 2: "a tone up", -2: "a tone down", 3: "a minor third up", -3: "a minor third down",
    4: "a major third up", -4: "a major third down", 1: "a semitone up", -1: "a semitone down", 6: "a tritone away"}
WHAT = {"section": "sections", "key": "key", "chords": "chords", "tempo": "tempo", "loudness": "loudness", "busy": "how busy", "who": "who plays"}
BACK = {            # how a section comes back -> its name, and what it means
    "same": ("The same", "Each part plays the pieces it had the first time"),
    "variation": ("A variation", "Each part plays what is nearest to its pieces of the first time, from the songs that played there: another verse, another "
                                 "chorus. If nothing is near enough, the same again"),
    "relative": ("A relative", "Each part plays what is nearest to its pieces of the first time, from other songs. If nothing is near enough, the same again"),
    "new": ("Something new", "Whatever fits: only what is asked for in the rows below comes back")}
CAME = {"same": "the same as at", "variation": "a variation of what is at", "relative": "a relative of what is at", "new": "something new; only what is asked for is as at"}
HEARD_OFTEN = {     # rounds that many know by ear, whatever the walk's songs play
    "C G Am F": "many pop songs", "C Am F G": "songs of the fifties", "Am F C G": "the pop round, begun in the minor", "C F C G": "three chords, folk and rock",
    "Dm G C C": "how jazz goes home", "Am G F E": "flamenco", "C G Am Em F C F G": "Pachelbel's canon", "C C C C F F C C G F C G": "the blues of twelve bars"}
CALM, BUSY = 0.35, 0.65         # below the one and above the other it is called so
FREE = "free"


def clock(seconds: float) -> str:
    m, s = divmod(int(max(0.0, seconds)), 60)
    return f"{m}:{s:02d}"


def moment(text: str) -> float | None:
    """The seconds of "1:12", "72" or "1:12.5"; none if it is no moment."""
    found = re.fullmatch(r"\s*(?:(\d+):)?(\d+(?:[.,]\d*)?)\s*", text)
    return None if found is None else 60 * int(found[1] or 0) + float(found[2].replace(",", "."))


def listed(names: Iterable[str]) -> str:
    """a, b and c."""
    *most, last = names
    return f"{', '.join(most)} and {last}" if most else last


def at(t: float, length: float | None) -> str:
    """"1:12 (48 %)", or without the share in a walk without an end."""
    return f"{clock(t + 0.5)} ({t / length:.0%})".replace("%", " %") if length else clock(t + 0.5)


def row_name(what: str, lane: str, lanes: Mapping[str, str], short: bool = False) -> str:
    """"Tempo", "Bass: how busy", "Tune: who plays", or `short` "Tune: who". `lanes`: what the lanes are called."""
    name = "who" if short and what == "who" else WHAT[what]
    return f"{lanes[lane]}: {name}" if lane else name.capitalize()


def step_name(semitones: float) -> str:
    """How a key lies to another so many semitones below it. (Nine semitones up is the same key as three down.)"""
    return next((name for step, name in STEPS.items() if (step - semitones) % 12 == 0), "the same key")


def value_name(what: str, value: float | str | None) -> str:
    """What is asked for, but for a key."""
    if value is None:
        return FREE if what != "section" else "no section"
    if what == "chords":
        return str(value)
    if isinstance(value, str):
        return " or ".join(label(name) for name in value.split(",")) if value else "nobody"
    if what == "tempo":
        return f"{value:.0f}"
    if what == "loudness":
        return f"{value:+.0f} dB".replace("-", "−") if round(value) else "as usual"
    return "calm" if value < CALM else "busy" if value > BUSY else "medium"


def mark_name(row: Row, k: int, key: int | None = None) -> str:
    """What mark k asks for, as it stands in the strip. `key`: the key that a step leads to, or in which chords sound, if it is known."""
    mark = row.marks[k]
    if row.what == "chords" and mark.value is not None and key:
        return f"{mark.value} (in {KEYS[key]})"
    if row.what != "key" or mark.value is None:
        return value_name(row.what, mark.value) + (" + its harmony" if mark.along and mark.value else "")
    if not mark.step:
        return KEYS[int(float(mark.value))]
    name = step_name(float(mark.value))
    return name if key is None else f"{KEYS[key]} ({name})"


def told(row: Row, k: int, lanes: Mapping[str, str], length: float | None, key: int | None = None) -> str:
    """A mark in full: "Tempo: 108 beats a minute from 1:12 (48 %), gliding to 115 at 2:20 (93 %)"."""
    mark, text = row.marks[k], mark_name(row, k, key)
    if row.what == "section":
        return f"{text[:1].upper()}{text[1:]} from {at(mark.at, length)}"
    if row.what == "chords" and mark.value is not None:
        text = f"{mark.value}, again and again,"
        if key is not None:
            text += f" in {KEYS[key]}" + (f": {sounding(str(mark.value), key)}" if key else "") + ","
    if row.what == "tempo" and mark.value is not None:
        text += " beats a minute"
    elif row.what == "busy" and mark.value is not None:
        text += f" ({100 * float(mark.value):.0f} %)"
    text = f"{row_name(row.what, row.lane, lanes)}: {text} from {at(mark.at, length)}"
    if row.glides(k):
        text += f", gliding to {value_name(row.what, row.marks[k + 1].value)} at {at(row.marks[k + 1].at, length)}"
    return text


MORE = "The more there are, the better what plays will fit. Where there is none, the walk takes what comes nearest"


def songs_named(songs: int) -> str:
    return f"{songs} song{'s' * (songs != 1)}" if songs else "no song"


def songs_can(span: Span | None, lanes: Mapping[str, str]) -> str:
    """How many songs there are to choose from for what a mark asks (`who_can`), and if they are few, what to change; nothing where it asks nothing,
    or for nobody."""
    if span is None or span.songs is None or span.alone is None:
        return ""
    text = f"{songs_named(span.alone)} can do this".capitalize()
    if span.songs == span.alone:
        return text
    text += f", {span.songs or 'none'} of them together with all else that is asked for here"
    return text + (f"; {span.without[1]} without the row {row_name(*span.without[0], lanes)}" if span.without else "")


def comes_back(one: Section, back: str) -> str:
    """How a section comes back: "A again: a variation of what is at 0:16"; nothing of one that is there for the first time."""
    return "" if one.first is None else f"{one.letter} again: {CAME[back]} {clock(one.first.start + 0.5)}"
