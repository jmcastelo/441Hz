"""Song statistics: a space's songs in numbers, for the Statistics panel (M27).

Each song gets `STATS` (39 numbers in nine groups, plus its home key), from what a space stores per
beat, from the song summaries and from its separated parts; nothing is stored. Silent beats are left out throughout.

- **Key**, from the key track (`analysis.keys`: each beat's place on the circle of fifths, a major
  key with its relative minor, and its clarity) and the same track at a section's scale
  (`keys.SECTION_BEATS`): the share of clear beats; the **home** (the most common place of the
  clear beats) and its share; the places used (at least `PLACE_SHARE` of the clear beats); key
  changes a minute on the section-scale track; the median hold (`keys.holds`); and the **major
  lean**, the correlation of the song's mean pitch-class profile (clear beats) with its home's
  major-key profile minus that with its relative minor's (positive: major). Missing for a song with
  fewer than `MIN_CLEAR` clear beats, or a space without pitch classes.
- **Sections**, from the space's parts (`Embedding.parts`; a section is a run of one letter): their
  number and median length (beats), and the three form measures (`analysis.form`).
- **Recurrence**, from the song's recurrence plot in the space (`analysis.recurrence`): *Repeats*
  (REP, the share of its recurrences on diagonal lines outside blocks: loops and riffs), *Stays*
  (LAM, the share on vertical lines: held sounds) and *Repeat length* (the mean diagonal line, in
  beats). Missing for a song with fewer than `recurrence.MIN_BEATS` or more than
  `recurrence.MAX_BEATS` audible beats. They take most of the time (about 20 ms a song).
  And, the same in every space, how much of its **tune** and of its **bass** comes back (`analysis.comes_back`,
  if given): missing for a song whose instruments, or parts, were not separated.
- **Tempo**: BPM from the median beat; unsteadiness, the interquartile range of the beat lengths
  over their median; drift, the slope of the beat length over the song as % a minute (positive:
  faster), from a straight-line fit of log beat length against time; and the **jitter** of the
  beats, in ms (`analysis.timing`, from the song summaries, if given).
- **Sound**: loudness (median, dB) and its dynamic range (90th minus 10th percentile), brightness
  and onsets (medians), state changes a minute, and the **smoothness** of loudness and of brightness
  (their short-scale DFA exponents, `features.fluctuation`, from the song summaries, if given).
- **Harmony**: harmonic change (median) and the bass amount (from the song summaries, if given).
- **Tune** (`analysis.tune`, from the song summaries, if given): the median pitch of the line its voice or
  lead draws; of whoever leads at each moment in the songs whose instruments were separated (`analysis.lead`).
- **Parts** (`analysis.parts`, if given): the shares of the song in which its voice, its drums and its bass play.
  Missing for a song that has not been separated into parts. And those of four families of instruments, winds,
  guitars, keyboards and strings: missing for a song whose instruments were not separated, and for a family that was
  not found where much of the sound was given to no instrument. And the *Turns* (`analysis.turns`): the share in which two sides
  of its band alternate.

`sections` lists one song's sections with their places; `pooled_sections` gathers the offsets from
home and the lengths of many songs' sections; `profile` sets a selection's medians against a
reference. No Qt.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from ..features.pitch import note_name
from ..progress import Progress, report
from . import keys as K
from . import recurrence as RQ
from .comes_back import BEATS as PASSAGE
from .form import FORM_MEASURES

MIN_CLEAR = 16          # clear beats a song needs for its key statistics
PLACE_SHARE = 0.1       # a place is used when it has this share of the song's clear beats
MIN_BEATS = 16          # audible beats a song needs for any statistic
MIN_SECTION_CLEAR = 8   # clear beats a section needs for a place


def _num(v: float) -> str:
    return f"{v:.3g}" if np.isfinite(v) else "–"


def _share(v: float) -> str:
    return f"{100 * v:.0f} %" if np.isfinite(v) else "–"


def _int(v: float) -> str:
    return f"{v:.0f}" if np.isfinite(v) else "–"


def _signed(v: float) -> str:
    return f"{v:+.2f}" if np.isfinite(v) else "–"


def _one(v: float) -> str:
    return f"{v:.1f}" if np.isfinite(v) else "–"


def _two(v: float) -> str:
    return f"{v:.2f}" if np.isfinite(v) else "–"


def _note(v: float) -> str:
    return note_name(v) if np.isfinite(v) else "–"


@dataclass(frozen=True)
class SongStat:
    key: str
    group: str
    label: str
    unit: str
    tip: str
    fmt: Callable[[float], str] = _num

    def text(self, v: float) -> str:
        t = self.fmt(float(v))
        return f"{t} {self.unit}" if self.unit and t != "–" else t


# What the tips of the four families of instruments end with.
_FAMILY = (" (songs separated into their instruments; – also where none was found, but much of the sound has no name, as "
           "in an orchestra)")
GROUPS = ("Key", "Sections", "Recurrence", "Tempo", "Sound", "Harmony", "Tune", "Parts", "Song")

STATS: tuple[SongStat, ...] = (
    SongStat("clear", "Key", "Clear beats", "", "The share of the song's beats whose key is clear (no notes, "
             "drums, noise and chromatic passages are not)", _share),
    SongStat("home_share", "Key", "Home share", "", "The share of the clear beats in the home key (the most "
             "common place on the circle of fifths, a major key with its relative minor)", _share),
    SongStat("places", "Key", "Places used", "", f"Places on the circle of fifths with at least "
             f"{PLACE_SHARE:.0%} of the clear beats", _int),
    SongStat("key_changes", "Key", "Key changes", "/ min", "Changes of key a minute, followed at a section's "
             f"scale ({K.SECTION_BEATS} beats), so that chords do not count", _one),
    SongStat("hold", "Key", "Hold", "beats", "How long the key holds from a beat (median): beats before one more "
             f"than a step round the circle away (at most {K.HOLD_CAP})", _int),
    SongStat("major", "Key", "Major lean", "", "How much more the song's notes match its home's major key than "
             "its relative minor (correlation difference; above 0 major, below minor)", _signed),
    SongStat("sections", "Sections", "Sections", "", "Sections in the current space (runs of one part)", _int),
    SongStat("section_beats", "Sections", "Section length", "beats", "The median length of its sections", _int),
    SongStat("parts_per_minute", "Sections", "Parts a minute", "", "How often it changes section", _one),
    SongStat("repetition", "Sections", "Repetition", "", "The share of its 16-beat stretches that come back "
             "elsewhere in it: it counts both repeats and stays (a sound that stays counts too), which "
             "Repeats and Stays tell apart", _num),
    SongStat("sounds", "Sections", "Sounds used", "", "How many sound states it uses (2 to the entropy of "
             "their shares)", _one),
    SongStat("repeats", "Recurrence", "Repeats", "", "Passages that come back as passages, such as loops and "
             "riffs, not counting held sounds: the share of its recurrences on diagonal lines outside blocks "
             "(REP), in the current space", _two),
    SongStat("stays", "Recurrence", "Stays", "", "Staying in one sound, such as held chords and drones, "
             "relative to the song's own range of sounds: the share of its recurrences on vertical lines (LAM), "
             "in the current space", _two),
    SongStat("repeat_length", "Recurrence", "Repeat length", "beats", "How long a repeat runs before it "
             "parts: the mean length of the diagonal lines, in the current space (a rough figure, an average "
             "over few lines)", _one),
    SongStat("tune_returns", "Recurrence", "Tune comes back", "", "How much of its tune is played again: the share of "
             f"its passages of {PASSAGE} beats, of whoever leads at each moment, that come back somewhere else in the song, in "
             "any octave. High where verses and choruses return, low where the tune is improvised or goes on changing (songs "
             "separated into their instruments; the same in every space)", _share),
    SongStat("bass_returns", "Recurrence", "Bass comes back", "", "How much of what its bass plays is played again: the "
             f"share of its passages of {PASSAGE} beats that come back somewhere else in the song, in any octave. Near 100 % for "
             "a riff (songs separated into parts; the same in every space)", _share),
    SongStat("bpm", "Tempo", "Tempo", "BPM", "Beats a minute, from the median beat (the beat tracker may find "
             "double or half the felt tempo)", _int),
    SongStat("unsteadiness", "Tempo", "Unsteadiness", "", "How much its beats vary in length: their "
             "interquartile range over their median (0: a steady beat)", _num),
    SongStat("drift", "Tempo", "Drift", "% / min", "How its tempo changes over the song (a straight-line fit): "
             "above 0 it speeds up", _signed),
    SongStat("jitter", "Tempo", "Jitter", "ms", "How far its beats typically fall from where the beats round "
             "them say they were due, a slow change of tempo left out: about 1 for a machine, more for looser "
             "playing (missing when fewer than half its beats start at a clear hit)", _one),
    SongStat("loudness", "Sound", "Loudness", "dB", "Median loudness", _one),
    SongStat("dynamic_range", "Sound", "Dynamic range", "dB", "90th minus 10th percentile of the loudness", _one),
    SongStat("loudness_smoothness", "Sound", "Loudness smoothness", "", "How the loudness moves within a bar or "
             "two (its scaling exponent over 0.37–2 s): 0.5 at random from moment to moment, 1 for 1/f, 1.5 in "
             "smooth swells", _two),
    SongStat("brightness", "Sound", "Brightness", "", "Median brightness (spectral centroid, log scale)", _num),
    SongStat("brightness_smoothness", "Sound", "Brightness smoothness", "", "How the brightness moves within a "
             "bar or two (its scaling exponent over 0.37–2 s): 0.5 at random from moment to moment, 1 for 1/f, "
             "1.5 in smooth swells", _two),
    SongStat("onsets", "Sound", "Onsets", "", "Median rhythmic activity (onset strength)", _num),
    SongStat("state_changes", "Sound", "State changes", "/ min", "Changes of sound state a minute", _int),
    SongStat("harmonic_change", "Harmony", "Harmonic change", "", "Median harmonic change (how far the "
             "Tonnetz moves from beat to beat)", _num),
    SongStat("bass", "Harmony", "Bass amount", "", "The share of its notes below C3", _share),
    SongStat("tune_pitch", "Tune", "Tune pitch", "", "The median pitch of its tune, the line its voice or lead "
             "draws; from whoever leads at each moment, in the songs separated into their instruments, else what is "
             "most like a lead in the whole mix, between D3 and D6", _note),
    SongStat("voice_share", "Parts", "Voice", "", "The share of the song in which a voice sounds, or an instrument "
             "that leads like one, such as a trumpet or a violin (songs separated into parts)", _share),
    SongStat("drums_share", "Parts", "Drums", "", "The share of the song in which its drums play (songs separated "
             "into parts)", _share),
    SongStat("bass_share", "Parts", "Bass", "", "The share of the song in which its bass plays (songs separated "
             "into parts)", _share),
    SongStat("winds_share", "Parts", "Winds", "", "The share of the song in which trumpets, trombones, saxophones, "
             "flutes or other winds play" + _FAMILY, _share),
    SongStat("guitars_share", "Parts", "Guitars", "", "The share of the song in which guitars play, or a harp, a sitar "
             "or another plucked instrument" + _FAMILY, _share),
    SongStat("keyboards_share", "Parts", "Keyboards", "", "The share of the song in which a piano, an organ or a "
             "synthesiser plays" + _FAMILY, _share),
    SongStat("strings_share", "Parts", "Strings", "", "The share of the song in which violins, violas or cellos play, "
             "with a bow" + _FAMILY, _share),
    SongStat("turns", "Parts", "Turns", "", "The share of the song in which two sides of the band take turns, as a singer and "
             "the trumpet that answers it (songs separated into parts)", _share),
    SongStat("duration", "Song", "Duration", "min", "Length without silence", _one),
)
KEYS = tuple(s.key for s in STATS)
BY_KEY = {s.key: s for s in STATS}
# Those that only separated songs have.
FROM_PARTS = frozenset({"tune_returns", "bass_returns", *(s.key for s in STATS if s.group == "Parts")})


@dataclass
class SongStats:
    """Statistics of a space's songs: `values[i, j]` is `STATS[j]` of `track_ids[i]` (NaN: missing);
    `homes[i]` its home place (-1: none). The key tracks of every beat are kept for `sections`."""
    track_ids: np.ndarray
    values: np.ndarray
    homes: np.ndarray
    places: np.ndarray | None = None
    clarity: np.ndarray | None = None
    slow: np.ndarray | None = None
    slow_clarity: np.ndarray | None = None

    def __post_init__(self):
        self._row = {int(t): i for i, t in enumerate(self.track_ids)}

    def __len__(self) -> int:
        return len(self.track_ids)

    def row(self, track_id: int) -> int:
        return self._row.get(int(track_id), -1)

    def column(self, key: str) -> np.ndarray:
        return self.values[:, KEYS.index(key)]

    def rows_of(self, track_ids: Iterable[int]) -> np.ndarray:
        return np.array([self._row[int(t)] for t in track_ids if int(t) in self._row], dtype=int)


# The statistics read from the song summaries (`analysis.profiles`): statistic → summary column.
FROM_SUMMARIES = {"bass": "bass.amount", "jitter": "jitter", "loudness_smoothness": "scaling.loudness",
                  "brightness_smoothness": "scaling.brightness",
                  "tune_pitch": "tune.pitch"}


def summary_values(profiles) -> dict[str, dict[int, float]]:
    """The statistics `FROM_SUMMARIES` of every song, from the song summaries
    (`analysis.profiles.Profiles`), for `song_stats`: {statistic: {track id: value}}."""
    ids = [int(t) for t in profiles.track_ids]
    out = {}
    for key, column in FROM_SUMMARIES.items():
        try:
            out[key] = dict(zip(ids, profiles.column(column).astype(float)))
        except KeyError:                     # summaries without the column: missing
            pass
    return out


def song_stats(emb, summaries: dict[str, dict[int, float]] | None = None,
               progress: Progress | None = None) -> SongStats:
    """Every song's statistics in a space; `summaries`: the statistics read from the song summaries
    (`summary_values`), else missing. `progress` may raise `Cancelled`."""
    from ..embedding.measures import SCALARS

    T = len(emb.track_ids)
    values = np.full((T, len(STATS)), np.nan)
    homes = np.full(T, -1, int)
    col = {k: j for j, k in enumerate(KEYS)}
    silent = np.asarray(emb.silent, bool)
    keyed = getattr(emb, "pitch_classes", None) is not None
    places = clarity = slow = slow_c = hold = None
    if keyed:
        places, clarity = K.key_track(emb.pitch_classes, emb.offsets, silent)
        slow, slow_c = K.key_track(emb.pitch_classes, emb.offsets, silent, K.SECTION_BEATS, K.SECTION_BEATS)
        hold = K.holds(places, clarity, emb.offsets, silent)
        major, minor = K.profiles()
    scal = emb.scalars
    s_idx = {n: i for i, n in enumerate(SCALARS)}

    def scalar(name, a, b, aud):
        if scal is None or name not in s_idx or s_idx[name] >= scal.shape[1]:
            return None
        return scal[a:b, s_idx[name]][aud].astype(np.float64)

    summaries = summaries or {}
    for i, tid in enumerate(emb.track_ids):
        report(progress, "Song statistics", i, T)
        a, b = int(emb.offsets[i]), int(emb.offsets[i + 1])
        aud = ~silent[a:b]
        if aud.sum() < MIN_BEATS:
            continue
        dur = emb.durations[a:b][aud].astype(np.float64)
        times = emb.times[a:b][aud].astype(np.float64)
        minutes = dur.sum() / 60
        values[i, col["duration"]] = minutes
        # Key.
        if keyed:
            clear = (clarity[a:b] >= K.CLEAR) & aud
            values[i, col["clear"]] = clear.mean()
            if clear.sum() >= MIN_CLEAR:
                counts = np.bincount(places[a:b][clear], minlength=K.PLACES)
                home = int(counts.argmax())
                homes[i] = home
                values[i, col["home_share"]] = counts[home] / clear.sum()
                values[i, col["places"]] = np.sum(counts / clear.sum() >= PLACE_SHARE)
                values[i, col["key_changes"]] = np.count_nonzero(np.diff(slow[a:b])) / minutes
                values[i, col["hold"]] = np.median(hold[a:b][aud])
                p = emb.pitch_classes[a:b][clear].astype(np.float64).mean(axis=0)
                p = p - p.mean()
                n = np.linalg.norm(p)
                if n > 1e-12:
                    p /= n
                    values[i, col["major"]] = p @ major[home] - p @ minor[home]
        # Sections.
        if emb.parts is not None:
            lens = _runs(emb.parts[a:b])
            values[i, col["sections"]] = len(lens)
            values[i, col["section_beats"]] = np.median(lens)
        if emb.form is not None:
            for k in ("parts_per_minute", "repetition", "sounds"):
                values[i, col[k]] = emb.form[i, FORM_MEASURES.index(k)]
        # Tempo, from the beats on clear onsets: in the lead-in, a fade or a held ending the tracker carries
        # the tempo on, and there its beats would tilt the line.
        inner = emb.on_pulse(slice(a, b))[aud]
        beat = dur[inner] if inner.any() else dur
        med = float(np.median(beat))
        if med > 0:
            values[i, col["bpm"]] = 60.0 / med
            q75, q25 = np.percentile(beat, [75, 25])
            values[i, col["unsteadiness"]] = (q75 - q25) / med
            if inner.sum() >= 2 * MIN_BEATS and np.ptp(times[inner]) > 0:
                slope = np.polyfit(times[inner] / 60, np.log(np.maximum(dur[inner], 1e-6)), 1)[0]
                values[i, col["drift"]] = -100 * (np.exp(slope) - 1)
        # Sound and harmony.
        loud = scalar("loudness", a, b, aud)
        if loud is not None:
            values[i, col["loudness"]] = np.median(loud)
            values[i, col["dynamic_range"]] = np.subtract(*np.percentile(loud, [90, 10]))
        for k, name in (("brightness", "brightness"), ("onsets", "onset"), ("harmonic_change", "harmonic_change")):
            v = scalar(name, a, b, aud)
            if v is not None:
                values[i, col[k]] = np.median(v)
        if emb.states is not None and len(emb.states):
            s = emb.states[a:b][aud]
            s = s[s >= 0]
            if len(s) > 1:
                values[i, col["state_changes"]] = np.count_nonzero(np.diff(s)) / minutes
        for key, by_track in summaries.items():
            if int(tid) in by_track:
                values[i, col[key]] = by_track[int(tid)]
        # Recurrence.
        rec = RQ.measure(emb.coords[a:b][aud])
        if rec is not None:
            values[i, col["repeats"]] = rec.measures.rep
            values[i, col["stays"]] = rec.measures.lam
            values[i, col["repeat_length"]] = rec.measures.length
    report(progress, "Song statistics", T, T)
    return SongStats(np.asarray(emb.track_ids, dtype=np.int64), values, homes, places, clarity, slow, slow_c)


def _runs(labels: np.ndarray) -> np.ndarray:
    """Lengths of the runs of equal values."""
    if not len(labels):
        return np.zeros(0, int)
    cut = np.flatnonzero(np.diff(labels)) + 1
    return np.diff(np.concatenate([[0], cut, [len(labels)]]))


@dataclass(frozen=True)
class Section:
    letter: int          # its part (0 = A)
    start: float         # s
    beats: int
    seconds: float
    place: int           # its place on the section-scale track (-1: not clear enough)
    offset: int | None   # steps from the song's home (-6…5; + towards the dominant), None if unknown


def signed_steps(place, home) -> np.ndarray:
    """Steps from home round the circle of fifths, signed: -6…5 (+ towards the dominant)."""
    return ((np.asarray(place) - np.asarray(home) + 6) % K.PLACES) - 6


def sections(emb, stats: SongStats, track_id: int) -> list[Section]:
    """A song's sections in the space, with their places and offsets from its home."""
    if emb.parts is None or stats.row(track_id) < 0:
        return []
    i = stats.row(track_id)
    sl = emb.rows(track_id)
    labels = emb.parts[sl]
    home = int(stats.homes[i])
    out, x = [], 0
    for n in _runs(labels):
        rows = np.arange(sl.start + x, sl.start + x + n)
        place, offset = -1, None
        if stats.slow is not None:
            clear = rows[(stats.slow_clarity[rows] >= K.CLEAR) & ~np.asarray(emb.silent)[rows]]
            if len(clear) >= MIN_SECTION_CLEAR:
                place = int(np.bincount(stats.slow[clear], minlength=K.PLACES).argmax())
                if home >= 0:
                    offset = int(signed_steps(place, home))
        out.append(Section(int(labels[x]), float(emb.times[rows[0]]), int(n),
                           float(emb.durations[rows].sum()), place, offset))
        x += n
    return out


def pooled_sections(emb, stats: SongStats, track_ids: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    """Over the songs: every section's offset from its home (those with one) and every section's
    length in beats."""
    offsets, lengths = [], []
    for t in track_ids:
        for s in sections(emb, stats, int(t)):
            lengths.append(s.beats)
            if s.offset is not None:
                offsets.append(s.offset)
    return np.array(offsets, int), np.array(lengths, int)


@dataclass(frozen=True)
class ProfileRow:
    key: str
    median: float          # the selection's
    low: float             # its 10th percentile
    high: float            # its 90th
    ref_median: float
    ref_low: float
    ref_high: float
    percentile: float      # the selection's median within the reference (0–100)


def profile(selection: np.ndarray, reference: np.ndarray) -> list[ProfileRow]:
    """Each statistic of a selection (rows of `values`) against a reference: its median and 10th–90th
    percentiles, the reference's, and where the selection's median lies within the reference (the
    share of the reference's songs below it, ties counting half); sorted by how far that lies from
    the 50th percentile."""
    out = []
    for j, s in enumerate(STATS):
        x = selection[:, j][np.isfinite(selection[:, j])]
        r = reference[:, j][np.isfinite(reference[:, j])]
        if not len(x) or not len(r):
            continue
        m = float(np.median(x))
        pct = 100.0 * (np.sum(r < m) + 0.5 * np.sum(r == m)) / len(r)
        out.append(ProfileRow(s.key, m, float(np.percentile(x, 10)), float(np.percentile(x, 90)),
                              float(np.median(r)), float(np.percentile(r, 10)), float(np.percentile(r, 90)), pct))
    out.sort(key=lambda p: -abs(p.percentile - 50))
    return out


def percentile_among(value: float, column: np.ndarray) -> float | None:
    """The mid-rank percentile of `value` among a column's finite values (ties count half); None
    without any."""
    finite = np.asarray(column, np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite) or not np.isfinite(value):
        return None
    return float(100 * ((finite < value).sum() + 0.5 * (finite == value).sum()) / len(finite))


# A walk read as a song (M28): statistic, its recurrence measure, wording, (more, less).
LIKENESS = (("repeats", "rep", "repeats {:.2f}", ("more", "less")),
            ("stays", "lam", "stays {:.2f}", ("more", "less")),
            ("repeat_length", "length", "repeats last {:.1f} beats", ("longer", "shorter")))


def song_likeness(measures, stats: SongStats | None = None) -> str:
    """A walk's *Repeats*, *Stays* and *Repeat length* (`recurrence.Measures` of its beats in play
    order) as a sentence, each with where it falls among the space's songs when their statistics
    (`stats`) are given: "repeats 0.41, more than in 98 % of the songs; …" (the mid-rank percentile;
    "no repeats yet" in place of a length when there is no diagonal line)."""
    parts, said = [], False
    for key, attr, fmt, (more, less) in LIKENESS:
        value = float(getattr(measures, attr))
        if key == "repeat_length" and value <= 0:          # no diagonal lines: no length to tell
            parts.append("no repeats yet")
            continue
        text = fmt.format(value)
        p = percentile_among(value, stats.column(key)) if stats is not None else None
        if p is not None:
            text += f", {more} than in {p:.0f} %" if p >= 50 else f", {less} than in {100 - p:.0f} %"
            text += "" if said else " of the songs"
            said = True
        parts.append(text)
    return "; ".join(parts)
