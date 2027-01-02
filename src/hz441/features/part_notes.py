"""The notes of a song's separated parts (M44), where they start (M51), and the hits of its drums (M49), beat by beat.

The bass, the rest and the voice (`PITCHED`; drums have no notes worth the name) go each through the same note
estimate as the mix (`features.pitch`), in the mix's tuning, and are averaged over the song's own beats: for every
part, the `notes` and the `pitch` (energy per semitone, dB) of each beat, 84 semitones from C1, as the mix has them. So do
the song's instruments, if they were separated too (M48), for the tune of one that leads (`analysis.lead`), and the lead voice and the
backing voices of a song that has both (M58). These two are there for who asks for them by name: they are in the voice, so they are none
of the song's `pitched` parts. The drums have their hits instead (`features.hits`). Of a song with instruments it is kept too who leads
in each beat (`analysis.lead`), which takes longer to work out than to read.

For the pictures of the band every one of these parts has besides the **starts** of its notes, at 12 places a beat
(`hits.note_starts`), in steps of `START` dB, and its **finer notes**, at every quarter of a beat (`features.fine_notes`).

They are kept beside the parts' sound, marked with the analysis whose beats they follow (`PartsStore.save_notes`):
when a song is analysed again they are out of date (`unread`), and are read again from the stored sound, without
separating anything; where only some are missing, the others stay as they are. About 0.4 % of the music's length for each part, on
one core. No Qt.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from ..analysis.note_fit import classes
from ..audio import load_audio
from ..config import FeatureConfig
from ..library import Track
from ..parts.pair import LEFT
from ..parts.store import PartsStore
from .batch import ExtractOutcome, Task, run_songs
from .extract import _segment_mean
from .fine_notes import FineNotes, fine_notes, packed, unpacked
from .frames import FrameFeatures
from .hits import beat_hits, note_starts
from .pitch import pitch_groups
from .store import FeatureStore

PITCHED = ("bass", "rest", "voice")
GROUPS = ("notes", "pitch")
FINE = ("fine", "line")
READING = 2                             # of the starts and the hits, which have it in their names: another one reads them again
STARTS, HITS = f"starts{READING}", f"drums_hits{READING}"
KEPT = (*GROUPS, STARTS, *FINE)         # of every part whose notes are read
LEADER = "song_leader1"                 # with the way it is found in its name, as the starts
NOBODY = 255                            # leads
START = 0.1                             # dB


def pitched(store: PartsStore, track_id: int) -> tuple[str, ...]:
    """The parts of a song that have notes: the `PITCHED`, and its instruments."""
    return *PITCHED, *(name for name in store.instruments(track_id) if name != LEFT)


def _names(store: PartsStore, track_id: int, kinds: Iterable[str]) -> set[str]:
    """What is kept of a song that has been read: the hits, and of every part these `kinds`. If they are all, also those of its two
    voices, and who leads: no picture waits for them."""
    parts, kinds = pitched(store, track_id), tuple(kinds)
    others = store.voices(track_id) if kinds == KEPT else ()
    return {HITS, *(f"{part}_{kind}" for part in (*parts, *others) for kind in kinds),
            *([LEADER] if kinds == KEPT and len(parts) > len(PITCHED) else [])}


def _note_frames(signal: np.ndarray, cfg: FeatureConfig, times: np.ndarray, durations: np.ndarray, tuning: float | None
                 ) -> dict[str, np.ndarray]:
    """{"notes", "pitch" (dB)}: (84, frames) of a part's mono `signal`, as many as the song's beats have."""
    n_frames = round(float(times[-1] + durations[-1]) * cfg.sample_rate / cfg.hop_length)
    frames = pitch_groups(signal, cfg.sample_rate, cfg.hop_length, tuning=tuning)
    short = max(n_frames - frames["notes"].shape[1], 0)     # a frame or so fewer than the mix: the last one goes on
    return {name: np.pad(frames[name], ((0, 0), (0, short)), mode="edge")[:, :n_frames] for name in GROUPS}


def _by_beat(frames: dict[str, np.ndarray], cfg: FeatureConfig, times: np.ndarray) -> dict[str, np.ndarray]:
    cuts = np.round(np.asarray(times, np.float64) * (cfg.sample_rate / cfg.hop_length)).astype(int)     # as `extract_features` does
    return {name: _segment_mean(v, cuts) for name, v in frames.items()}


def beat_notes(signal: np.ndarray, cfg: FeatureConfig, times: np.ndarray, durations: np.ndarray,
               tuning: float | None) -> dict[str, np.ndarray]:
    """{"notes": (n, 84), "pitch": (n, 84) dB} of a part's mono `signal` over the song's n beats."""
    return _by_beat(_note_frames(signal, cfg, times, durations, tuning), cfg, times)


def read_part(part: str, signal: np.ndarray, cfg: FeatureConfig, times: np.ndarray, durations: np.ndarray,
              tuning: float | None, kinds: Iterable[str] = KEPT) -> dict[str, np.ndarray]:
    """What is `KEPT` of a part, or these `kinds` of it, from its mono `signal`: a row for each of the song's n beats."""
    kinds, found = set(kinds), {}
    if kinds - {STARTS}:                # (the notes take most of the time)
        frames = _note_frames(signal, cfg, times, durations, tuning)
        found = _by_beat(frames, cfg, times)
        found |= zip(FINE, packed(fine_notes(frames, cfg.sample_rate / cfg.hop_length, times, durations, part)))
    if STARTS in kinds:
        rise = note_starts(signal, cfg.sample_rate, times, durations)
        found[STARTS] = np.round(np.minimum(rise / START, 255)).astype(np.uint8)
    return {kind: v for kind, v in found.items() if kind in kinds}


def add_part_frames(frames: FrameFeatures, store: PartsStore, track_id: int, cfg: FeatureConfig,
                    parts: Iterable[str] = ("voice", "bass")) -> None:
    """The notes of a separated song's voice and bass per frame, added to its per-frame analysis (a whole song's or an
    excerpt's) as the groups "voice_notes", "voice_pitch", … A quarter of the analysis's time each."""
    found, n = {}, frames.n_frames
    where = {} if frames.span is None else {"offset": frames.start, "duration": frames.duration}
    for part in parts:
        signal = load_audio(store.sound(track_id, part), cfg.sample_rate, **where)
        groups = pitch_groups(signal, cfg.sample_rate, cfg.hop_length, tuning=frames.song.get("tuning"))
        for name in GROUPS:
            v = groups[name].T[:n].astype(np.float32)
            found[f"{part}_{name}"] = np.pad(v, ((0, n - len(v)), (0, 0)), mode="edge")
    frames.groups.update(found)             # (at once: another thread may be reading them)


def read_song(track_id: int, _path: str, data_dir: str, cfg: FeatureConfig) -> ExtractOutcome:
    """The notes of one song's parts and the hits of its drums, those that are missing, from their stored sound to the store (a
    `batch.Task`)."""
    try:
        store, features = PartsStore(data_dir), FeatureStore(data_dir, cfg)
        song = features.load(track_id, groups=())
        found = {}
        if (store.notes_written(track_id, cfg.key) or 0) >= features.newest([track_id]):
            wanted = _names(store, track_id, KEPT)              # (not what was read in another way)
            found = store.notes(track_id, cfg.key, store.notes_names(track_id, cfg.key) & wanted) or {}
            if any(len(v) != song.n_segments for v in found.values()):
                found = {}
        if HITS not in found:
            signal = load_audio(store.sound(track_id, "drums"), cfg.sample_rate)
            found[HITS] = beat_hits(signal, cfg.sample_rate, song.times, song.durations)
        parts = pitched(store, track_id)
        for part in (*parts, *store.voices(track_id)):
            missing = [kind for kind in KEPT if f"{part}_{kind}" not in found]
            if not missing:
                continue
            if part in parts and set(missing) & set(GROUPS):
                found.pop(LEADER, None)                         # (it was found from other notes)
            signal = store.signal(track_id, part, cfg.sample_rate)
            read = read_part(part, signal, cfg, song.times, song.durations, song.frame_song.get("tuning"), missing)
            found |= {f"{part}_{kind}": v for kind, v in read.items()}
        if len(parts) > len(PITCHED) and LEADER not in found:
            found[LEADER] = _leader(store, track_id, parts, found, song.times, song.durations)
        store.save_notes(track_id, cfg.key, found)
        return ExtractOutcome(track_id, True, n_segments=song.n_segments)
    except Exception as exc:
        return ExtractOutcome(track_id, False, error=f"{type(exc).__name__}: {exc}")


def _leader(store: PartsStore, track_id: int, parts: Sequence[str], found: Mapping[str, np.ndarray], times: np.ndarray,
            durations: np.ndarray) -> np.ndarray:
    """(beats,) who leads, as `part_leader` numbers them, `NOBODY` where who does rests or if they hardly play."""
    from ..analysis.lead import lead_of             # (it reads notes itself)
    from ..analysis.parts import song_levels

    names = leaders(store, track_id)[:-2]
    lead = lead_of(names, {p: {g: found[f"{p}_{g}"] for g in GROUPS} for p in (*names, "bass")}, *song_levels(store, track_id, times, durations))
    return np.full(len(times), NOBODY, np.uint8) if lead is None else np.where(lead.sounding, lead.who, NOBODY).astype(np.uint8)


def leaders(store: PartsStore, track_id: int) -> tuple[str, ...]:
    """Those who can lead in a song with instruments: the voice, these, and in a solo the bass and the drums."""
    return "voice", *pitched(store, track_id)[len(PITCHED):], "bass", "drums"


def _kept(store: PartsStore, track_id: int, cfg: FeatureConfig, beats: int, names: Iterable[str]) -> dict[str, np.ndarray] | None:
    found = store.notes(track_id, cfg.key, names)
    return None if found is None or any(len(v) != beats for v in found.values()) else found


# What is kept of a song with that many `beats`; None if it has not been read, or follows other beats.

def part_notes(store: PartsStore, track_id: int, cfg: FeatureConfig, beats: int, parts: Iterable[str] = PITCHED
               ) -> dict[str, dict[str, np.ndarray]] | None:
    """{part: {"notes", "pitch"}} of these `parts`, a row a beat."""
    parts = tuple(parts)
    found = _kept(store, track_id, cfg, beats, [f"{p}_{g}" for p in parts for g in GROUPS])
    return None if found is None else {p: {g: found[f"{p}_{g}"] for g in GROUPS} for p in parts}


def part_classes(store: PartsStore, track_id: int, cfg: FeatureConfig, beats: int, parts: Iterable[str] = PITCHED
                 ) -> dict[str, np.ndarray] | None:
    """{part: (beats, 12) how strongly it plays each pitch class (`note_fit.classes`)} of these `parts`."""
    parts = tuple(parts)
    found = _kept(store, track_id, cfg, beats, [f"{p}_notes" for p in parts])
    return None if found is None else {p: classes(found[f"{p}_notes"]) for p in parts}


def part_leader(store: PartsStore, track_id: int, cfg: FeatureConfig, beats: int) -> np.ndarray | None:
    """(beats,) which of its `leaders` leads and plays in each beat; `NOBODY` where none does."""
    found = _kept(store, track_id, cfg, beats, [LEADER])
    return None if found is None else found[LEADER]


def part_starts(store: PartsStore, track_id: int, cfg: FeatureConfig, beats: int, parts: Iterable[str]
                ) -> dict[str, np.ndarray] | None:
    """{part: (beats, `hits.PLACES`) how much it rises where its notes start, in dB} of these `parts`."""
    parts = tuple(parts)
    found = _kept(store, track_id, cfg, beats, [f"{p}_{STARTS}" for p in parts])
    return None if found is None else {p: START * found[f"{p}_{STARTS}"].astype(np.float32) for p in parts}


def part_fine_notes(store: PartsStore, track_id: int, cfg: FeatureConfig, beats: int, parts: Iterable[str]
                    ) -> dict[str, FineNotes] | None:
    """{part: its notes at every quarter of a beat} of these `parts`."""
    parts = tuple(parts)
    found = _kept(store, track_id, cfg, beats, [f"{p}_{kind}" for p in parts for kind in FINE])
    return None if found is None else {p: unpacked(*(found[f"{p}_{kind}"] for kind in FINE)) for p in parts}


def drum_hits(store: PartsStore, track_id: int, cfg: FeatureConfig, beats: int) -> np.ndarray | None:
    """(beats, 3, `hits.PLACES`) the hits of a song's drums."""
    found = _kept(store, track_id, cfg, beats, [HITS])
    return None if found is None else found[HITS]


def unread(parts: PartsStore, features: FeatureStore, track_ids: Iterable[int], kinds: Sequence[str] = KEPT) -> list[int]:
    """Those of these songs, analysed and separated, whose notes were not read yet, or before the last analysis, or without some of
    what is `KEPT` of them now; or of these `kinds`, for who needs no others."""
    out, key, separated = [], features.cfg.key, parts.ids()
    for tid in track_ids:
        analysed = features.newest([tid])
        if not analysed or tid not in separated:
            continue
        if (parts.notes_written(tid, key) or 0) < analysed or not _names(parts, tid, kinds) <= parts.notes_names(tid, key):
            out.append(int(tid))
    return out


def read_notes(tracks: list[Track], data_dir: str | Path, cfg: FeatureConfig, workers: int | None = None,
               progress: Callable[[int, int], None] | None = None, task: Task = read_song
               ) -> tuple[list[int], list[tuple[int, str]]]:
    """Read the notes of these songs' parts, in processes that give way to everything else. Returns the songs read, and
    those that failed with the reason. `progress` may raise `Cancelled`: what is finished is kept."""
    done: list[int] = []
    failed: list[tuple[int, str]] = []

    def record(out: ExtractOutcome) -> None:
        if out.ok:
            done.append(out.track_id)
        else:
            failed.append((out.track_id, out.error or "unknown error"))
        if progress is not None:
            progress(len(done) + len(failed), len(tracks))

    run_songs(tracks, str(data_dir), cfg, task, record, workers, nice=10)
    return done, failed
