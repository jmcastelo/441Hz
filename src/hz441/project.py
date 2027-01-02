"""One entry point tying together the catalog, feature cache and spaces (used by the GUI).

    p = Project()                       # ~/.local/share/441hz by default
    p.add_source("~/Music")
    p.scan(); p.extract(); p.update_spaces()
    emb = p.load_embedding("all")              # a space of the built-in selection 'All music'

Spaces belong to a *selection* of songs (`sel`, an id; default: All music) and are stored under
`embeddings/<config>/s<id>/`.

Every long operation takes a `progress(stage, done, total)` callback that may raise
`progress.Cancelled` to stop it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from collections.abc import Container, Mapping, Sequence
from pathlib import Path

import numpy as np

from . import old_analyses
from .chords.models import BTC, TSUMUGI
from .chords.run import hear_btc, hear_tsumugi
from .chords.store import ChordStore
from .collection import ANALYSED, INSTRUMENTS, NOTES, PARTS, Collection
from .collection import CHORDS as HEARD
from .blocks import CHORDS, Blocks, chord_coordinates, read_blocks, space_blocks
from .config import FeatureConfig, default_data_dir
from .due import Due, space_due
from .embedding.context import WINDOW as CONTEXT_WINDOW
from .embedding.context import fit_context, is_context, states_signature
from .embedding.layout_quality import measure_layouts
from .embedding.layouts import fit_layouts, ordered
from .embedding.measures import (MEASURES, PERCUSSIVE_GROUPS, SCALARS, STANDARD_SPACES, check, measure_values,
                                 percussive_block)
from .embedding.model import (DEFAULT_SILENCE_DB, MODEL_SUFFIX, Embedding, convert_pickled_model, embed_tracks,
                              embedding_dir, fit_model, load_model, save_model, write_info)
from .embedding.placing import context_places, place_songs, song_places
from .embedding.states import can_assign, carry_states, fit_states
from .analysis.form import form_measures
from .analysis.profiles import Profiles, ProfileStore
from .analysis.bars import space_bars
from .analysis.same_chords import ChordBook
from .analysis.singers import Singers, read_singers
from .analysis.structure import label_songs
from .analysis.structure import remember as remember_forms
from .features.batch import extract_library
from .features.part_notes import read_notes, unread
from .features.pitch import pitch_classes as pitch_class_shares
from .features.pitch import tonnetz as pitch_tonnetz
from .features.store import FeatureStore
from .notes.models import DETTATO
from .notes.run import hear_notes
from .parts.engines import MODELS, files
from .parts.models import MEGA53, ModelFile, download
from .parts.run import Outcome, Runner, separate_songs
from .parts.store import PartsStore
from .parts_walk import Material, read_material
from .library import ALL_MUSIC, Library, ScanResult, Selection, Track
from .music_files import under
from .old_analyses import Analysis
from .progress import Progress, report
from .versions import WATCHED, installed


FORMS_VERSION = 3      # how song forms are made (`analysis.structure`, `analysis.form`); a space whose
                       # description records another (or none) gets them again (`add_forms`)


def space_measures(name: str, info: dict) -> tuple[str, ...]:
    """The measures a space is (re)fitted with: a standard space fitted as the standard (`info`'s
    "standard") follows the standard definition as it is now; any other its own saved measures."""
    if name in STANDARD_SPACES and (not info or info.get("standard")):
        return STANDARD_SPACES[name]
    return tuple(info.get("measures") or STANDARD_SPACES.get(name, ()))


def _signature(track_ids) -> str:
    """Fingerprint of a set of tracks, to tell whether a space is out of date."""
    return hashlib.sha1(",".join(map(str, sorted(int(t) for t in track_ids))).encode()).hexdigest()[:16]


MIN_STATES = 8
SEGMENTS_PER_STATE = 50     # automatic fits: at most one state per this many non-silent segments
FIT_SETTINGS = ("n_components", "n_states", "state_model", "layouts", "tsne_exaggeration", "tsne_dof", "silence_db",
                "per_track", "p_stay", "cap_states")
CONTEXT_SETTINGS = ("source", "window", "n_components", "n_states", "state_model", "layouts", "tsne_exaggeration",
                    "tsne_dof", "p_stay", "cap_states")


def _source(info: dict) -> str | None:
    """The source space of a context space's description, else None."""
    return info["context"].get("source") if is_context(info) else None


def _correlations(coords: np.ndarray, values: np.ndarray, silent: np.ndarray) -> np.ndarray:
    """(k, m) Pearson correlation of each component with each column of `values`, audible rows."""
    a = coords[~silent].astype(np.float64)
    y = values[~silent].astype(np.float64)
    a, y = a - a.mean(0), y - y.mean(0)
    sd = np.outer(np.sqrt((a ** 2).sum(0)), np.sqrt((y ** 2).sum(0)))
    return np.clip((a.T @ y) / np.maximum(sd, 1e-12), -1, 1).astype(np.float32)


def _add_forms(emb: Embedding, progress: Progress | None) -> None:
    """Every song's labelled parts, phrases and form measures in a space (after its states), in place."""
    emb.parts, emb.phrases = label_songs(emb, progress)
    emb.form = form_measures(emb, progress)


def _prefixed(progress: Progress | None, prefix: str) -> Progress | None:
    if progress is None:
        return None
    return lambda stage, done, total: progress(f"{prefix}{stage}", done, total)


class Project:
    def __init__(self, data_dir: str | Path | None = None, cfg: FeatureConfig | None = None):
        self.data_dir = Path(data_dir).expanduser() if data_dir else default_data_dir()
        self.cfg = cfg or FeatureConfig()
        self.library = Library(self.data_dir)
        self.store = FeatureStore(self.data_dir, self.cfg)
        self.parts = PartsStore(self.data_dir)
        self.heard = ChordStore(self.data_dir)
        self._tracks: dict[int, Track] | None = None
        self._profiles: ProfileStore | None = None
        self._blocks: tuple[tuple, Blocks] | None = None      # the last space's beats' blocks (walks)
        self._chords: ChordBook | None = None
        for f in embedding_dir(self.data_dir, self.cfg.key).glob("s*/*.model.pkl"):
            convert_pickled_model(f)

    def close(self) -> None:
        self.library.close()

    # --- tracks -----------------------------------------------------------------------

    def tracks(self) -> dict[int, Track]:
        if self._tracks is None:
            self._tracks = {t.id: t for t in self.library.tracks()}
        return self._tracks

    def label(self, track_id: int) -> str:
        t = self.tracks().get(int(track_id))
        return t.label if t else f"#{track_id}"

    def find(self, text: str) -> list[Track]:
        return self.library.search(text)

    # --- music folders ----------------------------------------------------------------

    def sources(self) -> list[str]:
        return self.library.sources()

    def add_source(self, path: str | Path, chosen: bool = True) -> str:
        """Add a music folder: all of it to the library, or only to the collection, to choose from."""
        self._tracks = None
        return self.library.add_source(path, chosen)

    def remove_source(self, path: str | Path) -> int:
        """Forget a folder, its tracks and all their work. Returns tracks removed."""
        removed = self.library.remove_source(path)
        self._drop_work(removed)
        return len(removed)

    # --- songs ------------------------------------------------------------------------

    def choose(self, track_ids: Sequence[int], chosen: bool = True) -> None:
        """Put songs of the collection in the library, or set them aside: they leave the lists, the spaces and the walks, and keep
        their work for when they come back."""
        self.library.choose(track_ids, chosen)
        self._tracks = None

    def choose_folder(self, folder: str | Path, chosen: bool = True) -> None:
        """The same with a folder, also for the files that will come to it."""
        self.library.choose_folder(folder, chosen)
        self._tracks = None

    def collection(self) -> Collection:
        """Everything in the music folders, with its ticks and its work, as it is now."""
        work = {ANALYSED: set(self.library.analysis_times(self.cfg.key)), HEARD: self.heard.ids("btc"), PARTS: self.parts.ids()}
        better = self.heard.ids("tsumugi")
        return Collection({t.id: t for t in self.library.collection()}, self.library.places(), self.sources(),
                          self.library.choices(), work, self.with_work(), self.library.new(), better=better,
                          no_lowest=better - self.heard.complete("tsumugi"),
                          instruments=self.parts.with_instruments(), voices=self.parts.with_voices(), notes=self.parts.wholly_played(),
                          failed=self.library.failures(self.cfg.key),
                          older=set(self._analysed_with_others()))

    def joined(self, work: str) -> list[int]:
        """The analysed songs that have joined the library and wait to be seen to for `work` (`Library.joined`), if they are there."""
        analysed = set(self.analysed_ids())
        return [t for t in self._there(self.library.joined(work)) if t in analysed]

    def usual_work(self) -> set[str]:
        """The kinds of work, with the instruments and the notes of the parts, that at least half of the library's songs have. Those that
        have just joined and wait for it do not count."""
        def usual(have: set[int], waiting: set[int]) -> bool:
            ours = set(self.analysed_ids()) - waiting
            return bool(ours) and 2 * len(ours & have) >= len(ours)

        parts = set(self.library.joined(PARTS))
        return {kind for kind, have, waiting in ((HEARD, self.heard.ids("btc"), set(self.library.joined(HEARD))),
                                                 (PARTS, self.parts.ids(), parts), (INSTRUMENTS, self.parts.with_instruments(), parts),
                                                 (NOTES, self.parts.with_played(), set(self.library.joined(NOTES))))
                if usual(have, waiting)}

    def wait_for_update(self, track_ids: Sequence[int]) -> bool:
        """Whether some of these songs, which have just joined the library, wait for their analysis, or for a place in the spaces
        of a selection. (Songs that were only set aside have both.)"""
        new = set(track_ids)
        if any(t.id in new for t in self.library.pending(self.cfg.key)):
            return True
        for s in self.selections():
            spaces = self.embeddings(s.id)
            if (ours := new.intersection(self.selection_ids(s.id))) and (spaces or s.builtin):
                if not spaces or ours - Embedding.songs_in(self.space_dir(s.id) / f"{spaces[0]}.npz").keys():
                    return True
        return False

    def _there(self, track_ids: Sequence[int]) -> list[int]:
        """Those of these songs that are in the library and whose file is there."""
        tracks = self.tracks()
        return [int(t) for t in track_ids if int(t) in tracks and tracks[int(t)].found]

    def lost(self) -> list[int]:
        """The songs of the library that are not found: none of their files is there."""
        return [t.id for t in self.tracks().values() if not t.found]

    def has_work(self, track_id: int) -> bool:
        """Whether anything has been worked out about a song: an analysis, also of another version, its parts or its chords."""
        return (self.library.was_analysed(track_id) or self.parts.exists(track_id)
                or any(self.heard.written(track_id, network) is not None for network in ("btc", "tsumugi")))

    def with_work(self) -> set[int]:
        """The songs for which `has_work` is true, those set aside too."""
        return self.library.ever_analysed() | self.parts.ids() | self.heard.ids("btc") | self.heard.ids("tsumugi")

    def at_stake(self, track_ids: Sequence[int]) -> list[int]:
        """Those of these songs that something would be lost with: the ones in the library, and the ones that have work."""
        ours = self.with_work() | self.tracks().keys()
        return [t for t in track_ids if t in ours]

    def forget(self, track_ids: Sequence[int]) -> None:
        """Take songs out of the library, with all their work: only when the user asks for it."""
        self.library.forget(track_ids)
        self._drop_work(track_ids)

    def _drop_work(self, track_ids: Sequence[int]) -> None:
        for tid in track_ids:
            self.store.delete(tid)
            self.parts.delete(tid)
            self.heard.delete(tid)
        self._drop_profiles(track_ids)
        self._tracks = None

    def _drop_profiles(self, track_ids: Sequence[int]) -> None:
        if len(track_ids) and (self.store.root / "profiles.npz").exists():
            self.profile_store.forget(track_ids)

    def work_on_disk(self, track_ids: Sequence[int]) -> dict[str, tuple[list[int], int]]:
        """{kind of work: (those of these songs that have it, its bytes)} of what can be deleted apart. The analysis only of
        songs that are set aside: those of the library need it."""
        ours, analysed = self.tracks(), self.library.analysis_times(self.cfg.key)
        chords, parts = self.heard.ids("btc") | self.heard.ids("tsumugi"), self.parts.ids()
        have = {PARTS: [t for t in track_ids if t in parts], HEARD: [t for t in track_ids if t in chords],
                ANALYSED: [t for t in track_ids if t in analysed and t not in ours]}
        size = {PARTS: self.parts.size, HEARD: self.heard.size, ANALYSED: self.store.size}
        return {kind: (songs, sum(size[kind](t) for t in songs)) for kind, songs in have.items() if songs}

    def delete_work(self, track_ids: Sequence[int], kinds: Container[str]) -> None:
        """Delete these kinds of work of these songs, as `work_on_disk` lists them. The songs stay."""
        for kind, (songs, _size) in self.work_on_disk(track_ids).items():
            if kind not in kinds:
                continue
            for t in songs:
                {PARTS: self.parts, HEARD: self.heard, ANALYSED: self.store}[kind].delete(t)
            if kind == ANALYSED:
                self.library.forget_analysis(self.cfg.key, songs)
                self._drop_profiles(songs)

    # --- selections -------------------------------------------------------------------

    def selections(self) -> list[Selection]:
        return self.library.selections()

    def selection(self, sel: int) -> Selection | None:
        return self.library.selection(sel)

    def selection_ids(self, sel: int = ALL_MUSIC) -> list[int]:
        """Analysed songs of a selection (what its spaces are fitted on), sorted."""
        members = self.members(sel)
        return [t for t in self.analysed_ids() if t in members]

    def members(self, sel: int = ALL_MUSIC) -> set[int]:
        """All its songs."""
        return set(self.library.selection_track_ids(sel, list(self.tracks().values())))

    @property
    def profile_store(self) -> ProfileStore:
        if self._profiles is None:
            self._profiles = ProfileStore(self.store)
        return self._profiles

    def song_profiles(self, sel: int = ALL_MUSIC, progress: Progress | None = None) -> Profiles:
        """Summaries of a selection's analysed songs (one vector each), computing missing ones."""
        return self.profile_store.get(self.selection_ids(sel), progress)

    def delete_selection(self, sel: int) -> None:
        import shutil

        self.library.delete_selection(sel)
        shutil.rmtree(self.space_dir(sel), ignore_errors=True)

    def space_dir(self, sel: int = ALL_MUSIC) -> Path:
        return embedding_dir(self.data_dir, self.cfg.key) / f"s{int(sel)}"

    # --- old analyses -----------------------------------------------------------------

    def old_analyses(self) -> list[Analysis]:
        """What other feature versions or parameters left in the data folder (`old_analyses.py`)."""
        return old_analyses.find(self.data_dir, self.library, self.cfg.key)

    def delete_old_analysis(self, key: str) -> None:
        old_analyses.remove(self.data_dir, self.library, key, self.cfg.key)

    # --- pipeline ---------------------------------------------------------------------

    def scan(self, progress: Progress | None = None) -> ScanResult:
        """Look at all music folders. Songs that are not found stay, with their work; those that have nothing to lose go."""
        result = self.library.scan_sources(progress=progress, has_work=self.has_work)
        idle = self._idle(result.away)
        self.library.forget(idle)
        result.lost = [t for t in result.lost if t not in idle]
        result.new = [t for t in result.new if t not in idle]
        self._tracks = None
        return result

    def _idle(self, away: Sequence[str]) -> set[int]:
        """The songs that are not found and have nothing to lose: no work, and no tick of their own, only their folder's. Not
        those of a music folder that is away as a whole, for it is most likely to come back."""
        gone = [t for t in self.library.lost() if not any(under(t.path, folder) for folder in away)]
        if not gone:
            return set()
        work, choices = self.with_work(), self.library.choices()
        return {t.id for t in gone if t.id not in work and t.chosen == self.library.chosen_in(t.path, choices)}

    def extract(self, workers: int | None = None, retry_errors: bool = False,
                progress: Progress | None = None, again: bool | Sequence[int] = False) -> tuple[int, int]:
        """Features for every track lacking them, on all cores. Returns (n_ok, n_errors).

        `again`: instead, for the songs analysed with other library versions (`other_versions`) whose file
        is there, or for the songs given. Each keeps its old features until the new ones are ready, so a
        cancelled run leaves the rest as they were and the next one goes on with them."""
        tracks = None
        if again is not False:
            other = self._analysed_with_others() if again is True else set(again)
            tracks = [t for t in self.library.tracks() if t.id in other and Path(t.path).exists()]

        def on_track(done, total, _track, _outcome):
            if progress:
                progress("Extracting features", done, total)

        return extract_library(self.library, self.cfg, workers=workers, retry_errors=retry_errors,
                               tracks=tracks, progress=on_track)

    # --- songs in parts ---------------------------------------------------------------

    @property
    def model_dir(self) -> Path:
        """Where the networks' files are kept once downloaded."""
        return self.data_dir / "models"

    def _fetch(self, file: ModelFile, progress: Progress | None) -> None:
        download(file, self.model_dir, lambda done, total: report(progress, "Downloading the network (KB)", done // 1000,
                                                                  total // 1000))

    def to_separate(self, track_ids: Sequence[int], instruments: bool = False) -> list[int]:
        """Those of these songs without parts, or without their `instruments` and backing voices, whose file is there."""
        have = self.parts.with_voices() if instruments else self.parts.ids()
        return [t for t in self._there(track_ids) if t not in have]

    def separate(self, track_ids: Sequence[int], runner: Runner, progress: Progress | None = None,
                 instruments: bool = False) -> Outcome:
        """Separate the songs that have not been into drums, bass, voice and the rest, downloading the network the first
        time; and, on a card, the rest into its `instruments`, for which songs that have only the four parts are separated
        again, and the voice into the lead and the backing voices, which alone are looked for in songs that lack nothing else. Those
        finished before a cancel are kept."""
        report(progress, "Separating into parts", 0)
        for file in files(runner.kind, instruments):
            self._fetch(file, progress)
        tracks = self.tracks()
        songs = [(t, tracks[t].path) for t in self.to_separate(track_ids, instruments) if t in tracks]
        return separate_songs(songs, self.data_dir, runner, self.model_dir, progress, instruments=instruments)

    def notes_unheard(self, track_ids: Sequence[int]) -> list[int]:
        """Those of these songs whose parts have been separated, but in which Dettato has not heard the notes (`notes`), or not those of
        their voices, separated since."""
        parts, have = self.parts.ids(), self.parts.wholly_played()
        tracks = self.tracks()
        return [int(t) for t in track_ids if int(t) in tracks and t in parts and t not in have]

    def hear_notes(self, track_ids: Sequence[int], runner: Runner, progress: Progress | None = None) -> Outcome:
        """The notes of the parts of these songs by Dettato, downloading it the first time. Those finished before a cancel are kept."""
        self._fetch(DETTATO, progress)
        tracks, todo = self.tracks(), self.notes_unheard(track_ids)
        return hear_notes([(t, tracks[t].path) for t in todo], self.data_dir, runner, self.model_dir, self._cents_off(todo), progress)

    def _cents_off(self, track_ids: Sequence[int]) -> dict[int, float]:
        """How far from A 440 the songs are tuned, of those that have been analysed."""
        analysed = set(self.library.analysis_times(self.cfg.key))
        found = {t: self.store.load(t, groups=()).frame_song.get("tuning") for t in track_ids
                 if t in analysed and self.store.exists(t)}
        return {t: 100.0 * float(tuning) for t, tuning in found.items() if tuning is not None}

    def parts_unread(self) -> list[int]:
        """The analysed songs whose parts have no notes for this analysis yet (`features.part_notes`)."""
        return unread(self.parts, self.store, self.analysed_ids())

    def read_parts(self, progress: Progress | None = None, workers: int | None = None
                   ) -> tuple[list[int], list[tuple[int, str]]]:
        """Read the notes of every song's bass, rest and voice that lack them. Returns the songs read, and those that
        failed with the reason. What is finished before a cancel is kept."""
        tracks = self.tracks()
        return read_notes([tracks[t] for t in self.parts_unread() if t in tracks], self.data_dir, self.cfg, workers,
                          lambda done, total: report(progress, "Reading the notes of the parts", done, total))

    def networks(self) -> dict[str, int]:
        """{kind of work: bytes} of the networks that have been downloaded for it."""
        size = {kind: sum(f.stat().st_size for f in files if f.is_file()) for kind, files in self._networks().items()}
        return {kind: n for kind, n in size.items() if n}

    def delete_networks(self, kind: str) -> None:
        """They are downloaded again when they are needed."""
        for f in self._networks()[kind]:
            f.unlink(missing_ok=True)

    def _networks(self) -> dict[str, list[Path]]:
        return {kind: [self.model_dir / file.name for file in files]
                for kind, files in ((PARTS, (*MODELS.values(), MEGA53, DETTATO)), (HEARD, (BTC, TSUMUGI)))}

    # --- chords -----------------------------------------------------------------------

    def unheard(self, track_ids: Sequence[int], network: str) -> list[int]:
        """Those of these songs whose chords a network, "btc" or "tsumugi", has not heard, or not all that it says now, and whose
        file is there."""
        have = self.heard.complete(network)
        return [t for t in self._there(track_ids) if t not in have]

    def hear_btc(self, track_ids: Sequence[int], progress: Progress | None = None, workers: int | None = None) -> Outcome:
        """The chances of the chords of the songs, analysed, that BTC has not heard, downloading it the first time. Those
        finished before a cancel are kept."""
        self._fetch(BTC, progress)
        tracks = self.tracks()
        todo = [tracks[t] for t in self.unheard(track_ids, "btc") if t in tracks]
        return hear_btc(todo, self.data_dir, self.cfg, self.model_dir, progress, workers)

    def hear_tsumugi(self, track_ids: Sequence[int], runner: Runner, progress: Progress | None = None) -> Outcome:
        """The same with Tsumugi."""
        self._fetch(TSUMUGI, progress)
        tracks = self.tracks()
        todo = [(t, tracks[t].path) for t in self.unheard(track_ids, "tsumugi") if t in tracks]
        return hear_tsumugi(todo, self.data_dir, runner, self.model_dir, progress)

    def _analysed_with_others(self) -> dict[int, str]:
        """{track id: librosa's version, "" if unknown} of the songs not analysed with the one installed.
        Unknown ones count once some are known (until then nothing says that they differ)."""
        used = self.library.analysis_versions(self.cfg.key, WATCHED)
        if not any(used.values()):
            return {}
        now, there = installed().get(WATCHED), set(self._there(list(used)))
        return {tid: v for tid, v in used.items() if v != now and tid in there}

    def other_versions(self) -> dict[str, int]:
        """{librosa's version ("" if unknown): songs analysed with it}, for the versions other than the
        one installed: empty when the whole library was analysed alike."""
        return dict(Counter(self._analysed_with_others().values()))

    def _newest_analysis(self, track_ids) -> float:
        """When the last of these songs was analysed (0 if none)."""
        times = self.library.analysis_times(self.cfg.key)
        return max((times.get(int(t), 0.0) for t in track_ids), default=0.0)

    def analysed_ids(self) -> list[int]:
        return [t.id for t in self.library.analysed(self.cfg.key)]

    def fit(self, name: str, measures: Sequence[str], n_components: int = 16, n_states: int = 64,
            state_model: str = "kmeans", layouts: Sequence[str] = (), tsne_exaggeration: float = 1.0,
            tsne_dof: float = 1.0, silence_db: float = DEFAULT_SILENCE_DB, per_track: int = 300,
            p_stay: float = 0.9, cap_states: bool = False, sel: int = ALL_MUSIC, go_on: bool = False,
            progress: Progress | None = None) -> Embedding:
        """Fit a space on the analysed songs of a selection, embed them, find states (and 3D layouts),
        save. With `go_on`, its states go on from those that the saved space of this name has, if it is of the same kind
        (`carry_states`).

        With `cap_states`, small selections get fewer states: at most one per 50 non-silent segments
        (at least 8), so three songs do not get 64 states. `layouts`: 3D layouts to fit ('umap',
        'densmap', 'pacmap', 'tsne'; `embedding.layouts`). The description records how faithful the
        PCA view and each layout are (`layouts`).
        """
        measures = check(measures)
        progress = _prefixed(progress, f"[{name}] ")
        old = self._to_go_on_from(name, sel, measures) if go_on else None
        model, emb = self.preview_space(measures, n_components=n_components, silence_db=silence_db,
                                        per_track=per_track, sel=sel, name=name, progress=progress)
        layouts = ordered(layouts)
        measured = self._states_and_layouts(emb, n_states, state_model, p_stay, cap_states, layouts,
                                            tsne_exaggeration, tsne_dof, old, progress)
        out = self.space_dir(sel)
        emb.save(out / f"{name}.npz")
        save_model(model, out / f"{name}{MODEL_SUFFIX}")
        write_info(out / f"{name}.json", {
            "name": name,
            "selection": int(sel),
            "measures": list(measures),
            "standard": STANDARD_SPACES.get(name) == measures,
            **self._holds(emb),
            "placeable": can_assign(emb),
            "n_components": int(emb.coords.shape[1]),
            "n_states_used": int(emb.n_states),
            "states_signature": states_signature(emb),
            "forms": FORMS_VERSION,
            "explained_variance_ratio": [round(float(v), 4) for v in emb.explained_variance_ratio],
            "components": [emb.component_label(k) for k in range(emb.coords.shape[1])],
            "layouts": measured,
            "settings": {"n_components": n_components, "n_states": n_states, "state_model": state_model,
                         "layouts": layouts, "tsne_exaggeration": tsne_exaggeration, "tsne_dof": tsne_dof,
                         "silence_db": silence_db, "per_track": per_track, "p_stay": p_stay,
                         "cap_states": cap_states},
        })
        return emb

    def _to_go_on_from(self, name: str, sel: int, measures: Sequence[str]) -> Embedding | None:
        """The saved space of this name, if it is of the same measures. What it knows of its songs' forms is not worked out again."""
        info = self.space_info(name, sel)
        if tuple(info.get("measures") or ()) != tuple(measures) or not (self.space_dir(sel) / f"{name}.npz").exists():
            return None
        old = self.load_embedding(name, sel, whole=True)
        if info.get("forms") == FORMS_VERSION:
            remember_forms(old)
        return old

    @staticmethod
    def _states_and_layouts(emb: Embedding, n_states: int, state_model: str, p_stay: float, cap_states: bool,
                            layouts: Sequence[str], tsne_exaggeration: float, tsne_dof: float, old: Embedding | None,
                            progress: Progress | None) -> dict:
        """States (capped for small selections if asked; going on from those of `old`, if they are as many and of the same model)
        and layouts of a new space; their measures."""
        used_states = n_states
        if cap_states and n_states > 0:
            audible = int((~emb.silent).sum())
            used_states = int(min(n_states, max(MIN_STATES, audible // SEGMENTS_PER_STATE)))
        if old is not None and old.n_states == used_states > 0 and old.settings.get("state_model") == state_model:
            carry_states(emb, old, progress=progress)
        elif used_states > 0:
            fit_states(emb, n_states=used_states, method=state_model, p_stay=p_stay, progress=progress)
        _add_forms(emb, progress)
        fit_layouts(emb, layouts, tsne_exaggeration=tsne_exaggeration, tsne_dof=tsne_dof, progress=progress)
        report(progress, "Measuring the layouts", 0, 0)
        return measure_layouts(emb)

    def fit_context_space(self, name: str, source: str, window: int = CONTEXT_WINDOW, n_components: int = 16,
                          n_states: int = 64, state_model: str = "kmeans", layouts: Sequence[str] = (),
                          tsne_exaggeration: float = 1.0, tsne_dof: float = 1.0, p_stay: float = 0.9,
                          cap_states: bool = False, sel: int = ALL_MUSIC, go_on: bool = False,
                          progress: Progress | None = None) -> Embedding:
        """Fit a context space of a saved space with states (`embedding.context`): its own states (kinds
        of passage) and layouts, saved like any space. `go_on`: as in `fit`."""
        if not name.strip():
            raise ValueError("a context space needs a name")
        if name == source:
            raise ValueError("a context space cannot replace its source")
        src = self.load_embedding(source, sel, whole=True)
        if src.states is None:
            raise ValueError(f"space '{source}' has no states")
        src_info = self.space_info(source, sel)
        if src_info and "states_signature" not in src_info:     # fitted before context spaces existed
            src_info["states_signature"] = states_signature(src)
            write_info(self.space_dir(sel) / f"{source}.json", src_info)
        progress = _prefixed(progress, f"[{name}] ")
        report(progress, "Context of each segment", 0, 0)
        old = self._to_go_on_from(name, sel, ("context",)) if go_on else None
        model, emb = fit_context(src, window=window, n_components=n_components, name=name)
        layouts = ordered(layouts)
        measured = self._states_and_layouts(emb, n_states, state_model, p_stay, cap_states, layouts,
                                            tsne_exaggeration, tsne_dof, old, progress)
        out = self.space_dir(sel)
        emb.save(out / f"{name}.npz")
        save_model(model, out / f"{name}{MODEL_SUFFIX}")
        context = emb.settings["context"]
        write_info(out / f"{name}.json", {
            "name": name,
            "selection": int(sel),
            "measures": ["context"],
            "standard": False,
            "context": {k: context[k] for k in ("source", "window", "states", "states_signature")},
            **self._holds(emb),
            "placeable": can_assign(emb),
            "n_components": int(emb.coords.shape[1]),
            "n_states_used": int(emb.n_states),
            "forms": FORMS_VERSION,
            "explained_variance_ratio": [round(float(v), 4) for v in emb.explained_variance_ratio],
            "components": [emb.component_label(k) for k in range(emb.coords.shape[1])],
            "layouts": measured,
            "settings": {"source": source, "window": int(context["window"]), "n_components": n_components,
                         "n_states": n_states, "state_model": state_model, "layouts": layouts,
                         "tsne_exaggeration": tsne_exaggeration, "tsne_dof": tsne_dof, "p_stay": p_stay,
                         "cap_states": cap_states},
        })
        return emb

    def compute_layouts(self, name: str, names: Sequence[str], sel: int = ALL_MUSIC,
                        tsne_exaggeration: float | None = None, tsne_dof: float | None = None,
                        progress: Progress | None = None) -> Embedding:
        """Fit (or fit again) 3D layouts of a saved space, leaving its components, states and other
        layouts as they are, and measure them. t-SNE settings: None keeps the space's own."""
        info = self.space_info(name, sel)
        settings = info.get("settings", {})
        exaggeration = settings.get("tsne_exaggeration", 1.0) if tsne_exaggeration is None else tsne_exaggeration
        dof = settings.get("tsne_dof", 1.0) if tsne_dof is None else tsne_dof
        emb = self.load_embedding(name, sel, whole=True)
        progress = _prefixed(progress, f"[{name}] ")
        names = fit_layouts(emb, names, tsne_exaggeration=exaggeration, tsne_dof=dof, progress=progress)
        report(progress, "Measuring the layouts", 0, 0)
        out = self.space_dir(sel)
        emb.save(out / f"{name}.npz")
        if info:
            info["layouts"] = {**info.get("layouts", {}), **measure_layouts(emb, ["pca", *names])}
            info["settings"] = {**settings, "layouts": ordered([*settings.get("layouts", []), *emb.layouts]),
                                "tsne_exaggeration": float(exaggeration), "tsne_dof": float(dof)}
            write_info(out / f"{name}.json", info)
        return emb

    def preview_space(self, measures: Sequence[str], n_components: int = 16,
                      silence_db: float = DEFAULT_SILENCE_DB, per_track: int = 300, sel: int = ALL_MUSIC,
                      name: str = "preview", progress: Progress | None = None) -> tuple:
        """A space as `fit` would make it, without states, layouts or saving: (model, embedding). For
        looking at a space before fitting it (e.g. how many states suit it)."""
        ids = self.selection_ids(sel)
        if not ids:
            raise ValueError("this selection has no analysed songs")
        model = fit_model(self.store, ids, check(measures), n_components=n_components, per_track=per_track,
                          silence_db=silence_db, progress=progress)
        return model, embed_tracks(model, self.store, ids, name, silence_db=silence_db, progress=progress)

    def standard_spaces(self, sel: int = ALL_MUSIC) -> list[str]:
        """The standard spaces a selection gets automatically ('all' only, or all of them)."""
        s = self.selection(sel)
        return ["all"] if s is not None and s.standard == "all" else list(STANDARD_SPACES)

    def spaces_to_fit(self, sel: int = ALL_MUSIC, force: bool = False, refit: bool = True) -> list[str]:
        """The spaces of a selection to fit: the standard ones that are missing, and those that are out of date (or all, with
        `force`). Without `refit`, only those that its songs cannot be placed in as they are (`spaces_to_place`).

        'all' comes first, and context spaces after every sound space (their sources are refitted first). A context space whose
        source is gone, or has no states, is left as it is."""
        if not self.selection_ids(sel):
            return []
        existing = set(self.embeddings(sel))
        infos = {n: self.space_info(n, sel) for n in existing}
        todo = [n for n in self.standard_spaces(sel) if n not in existing]
        stale = self.embeddings(sel) if force else self.stale_spaces(sel) if refit else [n for n, due in self.dues(sel).items() if due.fit]
        todo += [n for n in self.embeddings(sel) if n in stale]
        # A context space whose source is due is due too.
        due = set(todo)
        todo += [n for n in self.embeddings(sel) if _source(infos[n]) in due]
        todo = [n for n in dict.fromkeys(todo) if not is_context(infos.get(n, {})) or _source(infos[n]) in existing]
        return sorted(todo, key=lambda n: (is_context(infos.get(n, {})), n != "all"))

    def dues(self, sel: int = ALL_MUSIC) -> dict[str, Due]:
        """What each saved space needs, if none is to be fitted again without need."""
        ids, analysed = self.selection_ids(sel), self.library.analysis_times(self.cfg.key)
        names, out = self.embeddings(sel), {}
        for name in names:
            info = self.space_info(name, sel)
            if (source := _source(info)) is not None and source not in names:
                out[name] = Due()
            elif self._only_a_fit_helps(name, sel, info):
                out[name] = Due(fit=True)
            else:
                held = Embedding.songs_in(self.space_dir(sel) / f"{name}.npz")
                out[name] = space_due(ids, analysed, held, self._fitted_until(name, sel, info))
        return out

    def _only_a_fit_helps(self, name: str, sel: int, info: dict) -> bool:
        """Its definition or its source's states have changed, or it was saved without what places other songs in it."""
        kmeans = info.get("settings", {}).get("state_model", "kmeans") == "kmeans"
        source = self.space_info(s, sel) if (s := _source(info)) is not None else None
        return (not (self.space_dir(sel) / f"{name}{MODEL_SUFFIX}").exists() or not info.get("placeable", kmeans)
                or (source is None and bool(info.get("measures")) and tuple(info["measures"]) != space_measures(name, info))
                or (bool(source) and info["context"].get("states_signature") != source.get("states_signature")))

    def _fitted_until(self, name: str, sel: int, info: dict) -> float:
        """The newest analysis that a space holds (before that was recorded: its description's date)."""
        path = self.space_dir(sel) / f"{name}.json"
        return info.get("analysed") or (path.stat().st_mtime if path.exists() else 0.0)

    def update_spaces(self, progress: Progress | None = None, force: bool = False, sel: int | None = None,
                      only: Sequence[str] | None = None, refit: bool = True) -> list[str]:
        """Fit missing standard spaces and refit out-of-date ones with their own saved settings, in one
        selection or (sel=None) in every selection (`spaces_to_fit`). `only` limits it to the given space names. Their states go on
        from those they had, unless they are refitted by `force`.

        Returns "selection/space" labels of the spaces (re)fitted.
        """
        done = []
        for selection in self.selections() if sel is None else [self.selection(sel)]:
            if selection is None:
                continue
            for name in self.spaces_to_fit(selection.id, force, refit):
                if only is not None and name not in only:
                    continue
                self._refit(name, selection, not force, progress)
                done.append(f"{selection.name}/{name}")
            for name in self.spaces_without_forms(selection.id):
                if only is None or name in only:
                    self.add_forms(name, selection.id, _prefixed(progress, f"{selection.name}: "))
        return done

    def _refit(self, name: str, selection: Selection, go_on: bool, progress: Progress | None) -> None:
        """Fit a space with its saved settings, or a standard one for the first time."""
        info = self.space_info(name, selection.id)
        context = is_context(info)
        settings = {k: v for k, v in info.get("settings", {}).items() if k in (CONTEXT_SETTINGS if context else FIT_SETTINGS)}
        settings.update(sel=selection.id, go_on=go_on, progress=_prefixed(progress, f"{selection.name}: "))
        if context:
            self.fit_context_space(name, **settings)
            return
        if not info:              # a new standard space: states scaled to the selection's size
            settings["cap_states"] = True
        self.fit(name, space_measures(name, info), **settings)

    def spaces_to_place(self, sel: int = ALL_MUSIC) -> list[str]:
        """The spaces of a selection that lack some of its songs, and can take them as they are; context spaces after their
        sources."""
        fit = self.spaces_to_fit(sel, refit=False)
        todo = [n for n, due in self.dues(sel).items() if n not in fit and due.place]
        return sorted(todo, key=lambda n: is_context(self.space_info(n, sel)))

    def place_songs(self, progress: Progress | None = None, sel: int | None = None) -> list[int]:
        """Place the songs that the spaces lack in them, without fitting them again, in one selection or in all. Returns the songs."""
        done: set[int] = set()
        for s in self.selections() if sel is None else [self.selection(sel)]:
            for name in self.spaces_to_place(s.id) if s is not None else []:
                songs = self.dues(s.id)[name].place
                self._place(name, s.id, songs, _prefixed(progress, f"{s.name}: [{name}] "))
                done.update(songs)
        return sorted(done)

    def _place(self, name: str, sel: int, songs: Sequence[int], progress: Progress | None) -> None:
        info, out = self.space_info(name, sel), self.space_dir(sel)
        space, model = self.load_embedding(name, sel, whole=True), load_model(out / f"{name}{MODEL_SUFFIX}")
        if (source := _source(info)) is not None:
            new = context_places(space, model, self.load_embedding(source, sel, whole=True), songs)
        else:
            new = song_places(space, model, self.store, songs, progress)
        emb = place_songs(space, new, progress)
        emb.save(out / f"{name}.npz")
        write_info(out / f"{name}.json", {**info, "placed": int(emb.placed.sum()), **self._holds(emb)})

    def _holds(self, emb: Embedding) -> dict:
        """What a space's description says of its songs."""
        return {"tracks": len(emb.track_ids), "tracks_signature": _signature(emb.track_ids),
                "analysed": self._newest_analysis(emb.track_ids), "segments": emb.n_segments, "silent_segments": int(emb.silent.sum())}

    def worth_refitting(self) -> dict[int, list[str]]:
        """The spaces of each selection that hold so many songs they were not fitted on, or have lost so many of those they were,
        that a new fit is worth it."""
        found = {s.id: [n for n, due in self.dues(s.id).items() if due.worth_fitting] for s in self.selections()}
        return {sel: names for sel, names in found.items() if names}

    def spaces_without_forms(self, sel: int = ALL_MUSIC) -> list[str]:
        """Spaces of a selection fitted before song forms (or with forms made another way)."""
        infos = {n: self.space_info(n, sel) for n in self.embeddings(sel)}
        return [n for n, info in infos.items() if info and info.get("forms") != FORMS_VERSION]

    def add_forms(self, name: str, sel: int = ALL_MUSIC, progress: Progress | None = None) -> Embedding:
        """Every song's labelled parts and form measures in a saved space, leaving the rest of it as it
        is (a space fitted before them; `update_spaces` does it)."""
        emb = self.load_embedding(name, sel, whole=True)
        _add_forms(emb, _prefixed(progress, f"[{name}] "))
        out = self.space_dir(sel)
        emb.save(out / f"{name}.npz")
        info = self.space_info(name, sel)
        if info:
            info["forms"] = FORMS_VERSION
            write_info(out / f"{name}.json", info)
        return emb

    def refresh(self) -> None:
        """Forget cached catalog data (after another connection changed it)."""
        self._tracks = None

    def fit_standard(self, progress: Progress | None = None, sel: int = ALL_MUSIC, **settings) -> list[str]:
        """(Re)fit the standard spaces of a selection: all measures, one per vector measure, and dynamics."""
        for name, measures in STANDARD_SPACES.items():
            self.fit(name, measures, sel=sel, progress=progress, **settings)
        return list(STANDARD_SPACES)

    # --- results ----------------------------------------------------------------------

    def embeddings(self, sel: int = ALL_MUSIC) -> list[str]:
        """Saved spaces of a selection, standard ones first."""
        d = self.space_dir(sel)
        names = sorted(p.stem for p in d.glob("*.npz") if not p.name.endswith(".tmp.npz")) if d.exists() else []
        return [n for n in STANDARD_SPACES if n in names] + [n for n in names if n not in STANDARD_SPACES]

    def space_info(self, name: str, sel: int = ALL_MUSIC) -> dict:
        path = self.space_dir(sel) / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def stale_spaces(self, sel: int = ALL_MUSIC) -> list[str]:
        """Spaces fitted on a different set of songs than the selection's analysed songs now (also if the others have been placed
        since), or before one of them was analysed again, standard spaces whose definition has changed since they were fitted
        (`space_measures`), sound spaces without their model, and context spaces whose source's states have
        changed since (its source refitted)."""
        ids = self.selection_ids(sel)
        sig, newest = _signature(ids), self._newest_analysis(ids)
        d = self.space_dir(sel)
        names = self.embeddings(sel)
        infos = {n: self.space_info(n, sel) for n in names}
        stale = [n for n in names if infos[n].get("tracks_signature") != sig or infos[n].get("placed")
                 or newest > self._fitted_until(n, sel, infos[n])
                 or (not is_context(infos[n]) and not (d / f"{n}{MODEL_SUFFIX}").exists())
                 or (not is_context(infos[n]) and infos[n].get("measures")
                     and tuple(infos[n]["measures"]) != space_measures(n, infos[n]))]
        for n in names:
            src = _source(infos[n])
            if n in stale or src is None or src not in infos:
                continue
            if infos[n]["context"].get("states_signature") != infos[src].get("states_signature"):
                stale.append(n)
        return stale

    def delete_space(self, name: str, sel: int = ALL_MUSIC) -> None:
        d = self.space_dir(sel)
        for suffix in (".npz", MODEL_SUFFIX, ".model.pkl", ".json"):
            (d / f"{name}{suffix}").unlink(missing_ok=True)

    def load_embedding(self, name: str = "all", sel: int = ALL_MUSIC, whole: bool = False) -> Embedding:
        """A saved space, without the songs that have left the selection since it was fitted, unless it is asked for `whole`. Values
        it was fitted without (scalar measures added since, as harmonic change
        in M20, the Tonnetz, the percussive block, the pitch classes) are read from the feature cache and saved with the
        space, once."""
        emb = Embedding.load(self.space_dir(sel) / f"{name}.npz")
        have = 0 if emb.scalars is None else emb.scalars.shape[1]
        if have < len(SCALARS) or emb.tonnetz is None or emb.percussive is None or emb.pitch_classes is None:
            missing = SCALARS[have:]
            groups = tuple({MEASURES[s].source for s in missing} | {"notes"} | set(PERCUSSIVE_GROUPS))
            new, tonnetz, percussive, classes = [], [], [], []
            for t in emb.track_ids:
                feats = self.store.load(int(t), groups)
                if missing:
                    new.append(np.column_stack([measure_values(feats, s)[:, 0] for s in missing]))
                tonnetz.append(pitch_tonnetz(feats["notes"]))
                classes.append(pitch_class_shares(feats["notes"]).astype(np.float16))
                if emb.percussive is None:
                    percussive.append(np.nan_to_num(percussive_block(feats)))
            if missing:
                new = np.vstack(new).astype(np.float32)
                emb.scalars = new if emb.scalars is None else np.hstack([emb.scalars, new])
                emb.scalar_corr = np.hstack([emb.scalar_corr[:, :have], _correlations(emb.coords, new, emb.silent)])
            if emb.tonnetz is None:
                emb.tonnetz = np.vstack(tonnetz).astype(np.float32)
            if emb.percussive is None:
                emb.percussive = np.vstack(percussive).astype(np.float32)
            if emb.pitch_classes is None:
                emb.pitch_classes = np.vstack(classes)
            emb.save(self.space_dir(sel) / f"{name}.npz")   # once: the next load reads them from the space
        return emb if whole else emb.only(self.members(sel))

    def walk_blocks(self, emb: Embedding, sel: int = ALL_MUSIC) -> Blocks:
        """The blocks walks judge jumps on (`blocks.py`) for a space's beats, read from the feature
        files (about 2 s for 90 000 beats) and kept for the spaces of the same songs (read again when one
        is analysed again); with the blocks the space chooses: its measures', or a context space's source's.
        Called from the walks' thread, so it does not touch the catalog (SQLite)."""
        key = (sel, _signature(emb.track_ids), int(emb.offsets[-1]), self.store.newest(emb.track_ids))
        if self._blocks is None or self._blocks[0] != key:
            groups = tuple(sorted({m.source for m in MEASURES.values()}))
            self._blocks = None
            self._blocks = (key, read_blocks(lambda t: self.store.load(t, groups), emb))
            self._blocks[1].read_chords = lambda: chord_coordinates(
                emb, {t: c.chances for t, (_, c) in self.chords.songs(emb.track_ids).items()})
        return dataclasses.replace(self._blocks[1], space=self.walk_space(emb, sel))

    def singers(self, emb: Embedding) -> Singers | None:
        """The voice at the edges of a space's beats, for walks that let singers finish (`analysis.singers`). Read anew each time,
        from the walks' thread."""
        return read_singers(self.parts, emb)

    @property
    def chords(self) -> ChordBook:
        """The chords of the songs that networks have heard or that are separated, for the walks and the search by chords."""
        if self._chords is None or self._chords.parts is not self.parts or self._chords.heard is not self.heard:
            self._chords = ChordBook(self.parts, self.store, self.heard)
        return self._chords

    def forget_chords(self) -> None:
        """Songs were separated, the notes of their parts read or their chords heard: walks read the chords again."""
        if self._blocks is not None:
            key, blocks = self._blocks
            self._blocks = (key, dataclasses.replace(blocks, parts={b: x for b, x in blocks.parts.items() if b != CHORDS}))

    def parts_material(self, emb: Embedding, tracks: Mapping[int, object], sel: int = ALL_MUSIC) -> Material:
        """What walks that mix parts choose from (`parts_walk`), for a space's beats: read anew each time (some two
        seconds for 540 songs). Called from the walks' thread, so `tracks` are given."""
        return read_material(emb, tracks, self.chords.songs(emb.track_ids), self.parts, space_bars(emb), self.walk_blocks(emb, sel),
                             self.chords.tuning, self.cfg)

    def walk_space(self, emb: Embedding, sel: int = ALL_MUSIC) -> tuple[str, ...]:
        """The blocks a space chooses for walks (`blocks.space_blocks`): its measures', or a context
        space's source's. Nothing is read but the source's description."""
        measures = emb.measures
        source = (emb.settings.get("context") or {}).get("source") if is_context(emb) else None
        if source:
            measures = space_measures(source, self.space_info(source, sel))
        return space_blocks(measures)

    def load_model(self, name: str = "all", sel: int = ALL_MUSIC):
        """A space's fitted model, to place the frames of a song in it; None for a context space, whose model wants the states
        around a beat."""
        if is_context(self.space_info(name, sel)):
            return None
        return load_model(self.space_dir(sel) / f"{name}{MODEL_SUFFIX}")

    def status(self) -> dict:
        s = self.library.stats(self.cfg.key)
        s["sources"] = len(self.sources())
        s["spaces"] = len(self.embeddings())
        s["selections"] = len(self.selections())
        s["other_versions"] = self.other_versions()
        return s
