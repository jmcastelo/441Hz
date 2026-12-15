"""The labelled structure of a song: sections that come back, as in A B A B C B.

From the song's beats in a space (their coordinates): a recurrence matrix (each beat's nearest
beats elsewhere in the song, as affinities), sharpened along diagonals so repeated passages stand
out (`librosa.segment.path_enhance`), joined with the links between consecutive beats; the first
eigenvectors of its normalised Laplacian, smoothed in time, are clustered into `LABELS` labels
(McFee & Ellis 2014, "Analyzing song structure with spectral clustering", as in librosa's example).
Runs shorter than `MIN_PART` beats join the part before them. Parts are lettered by first
appearance: the first is always A.

On the user's library (the "all" space, 3 labels) the forms are believable (*Cut My Hair* ABABABCB,
*Fight* ABCABCAC); on 40 songs of the refitted "all" (with the percussion), 8 parts a song of 10–102
beats (median 30). With 4–5 labels forms fragment. No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LABELS = 3            # sections told apart
MIN_PART = 8          # beats: shorter runs join the part before them
REC_WIDTH = 3         # beats: neighbours closer in time than this are not recurrences
PATH_WIDTH = 15       # beats: the diagonal filter that sharpens repeated passages
SMOOTH = 9            # beats: median filter of the eigenvectors (a label holds for a while)
MIN_BEATS = 3 * MIN_PART   # a shorter song is one part


@dataclass(frozen=True)
class Part:
    label: str        # "A", "B", …: the same letter for the same section
    start: int        # its first beat (counted in the song, from 0)
    beats: int

    @property
    def end(self) -> int:
        """The beat after its last."""
        return self.start + self.beats


@dataclass(frozen=True)
class Structure:
    parts: tuple[Part, ...]

    @property
    def form(self) -> str:
        """The letters in order, e.g. "ABABCB"."""
        return "".join(p.label for p in self.parts)

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(p.label for p in self.parts))

    def of(self, label: str) -> list[Part]:
        """The parts with that letter, in order."""
        return [p for p in self.parts if p.label == label]


def _labels(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """A label (0..k-1) per beat, from the Laplacian segmentation of the beats' coordinates x (n, d)."""
    import librosa
    import scipy.linalg
    import scipy.ndimage
    import scipy.sparse.csgraph
    from sklearn.cluster import KMeans

    x = np.asarray(x, np.float64)
    rec = librosa.segment.recurrence_matrix(x.T, width=REC_WIDTH, mode="affinity", sym=True)
    rec = librosa.segment.path_enhance(rec, PATH_WIDTH)
    step = np.sum(np.diff(x, axis=0) ** 2, axis=1)
    path = np.exp(-step / max(float(np.median(step)), 1e-12))
    near = np.diag(path, 1) + np.diag(path, -1)
    deg_path, deg_rec = near.sum(axis=1), rec.sum(axis=1)
    mu = deg_path.dot(deg_path + deg_rec) / max(float(np.sum((deg_path + deg_rec) ** 2)), 1e-12)
    affinity = mu * rec + (1 - mu) * near
    lap = scipy.sparse.csgraph.laplacian(affinity, normed=True)
    _, vecs = scipy.linalg.eigh(lap, subset_by_index=[0, k - 1])      # only the first k are used
    vecs = scipy.ndimage.median_filter(vecs, size=(SMOOTH, 1))
    norm = np.sqrt(np.sum(vecs ** 2, axis=1, keepdims=True)) + 1e-9
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(vecs / norm)


def _runs(labels: np.ndarray, min_part: int) -> list[list[int]]:
    """[label, start, length] of each run, runs shorter than `min_part` joined to the one before
    (or, at the start, to the one after), and neighbours with the same label merged."""
    runs: list[list[int]] = []
    for i, lab in enumerate(labels):
        if runs and runs[-1][0] == lab:
            runs[-1][2] += 1
        else:
            runs.append([int(lab), i, 1])
    merged: list[list[int]] = []
    for r in runs:
        if merged and (r[2] < min_part or merged[-1][0] == r[0]):
            merged[-1][2] += r[2]
        else:
            merged.append(r)
    if len(merged) > 1 and merged[0][2] < min_part:          # a short first run: into the next
        merged[1] = [merged[1][0], 0, merged[0][2] + merged[1][2]]
        merged.pop(0)
    out: list[list[int]] = []
    for r in merged:
        if out and out[-1][0] == r[0]:
            out[-1][2] += r[2]
        else:
            out.append(r)
    return out


def song_structure(x: np.ndarray, labels: int = LABELS, min_part: int = MIN_PART, seed: int = 0) -> Structure:
    """The labelled parts of a song from its beats' coordinates x (n, d), in order, covering every
    beat. A song shorter than `MIN_BEATS` (or with too little variety to tell sections apart) is
    one part."""
    n = len(x)
    if n < max(MIN_BEATS, 2 * min_part) or labels < 2:
        return Structure((Part("A", 0, n),)) if n else Structure(())
    try:
        lab = _labels(x, labels, seed)
    except (ValueError, np.linalg.LinAlgError):             # degenerate (e.g. every beat alike)
        return Structure((Part("A", 0, n),))
    letters: dict[int, str] = {}
    parts = []
    for lab_, start, length in _runs(lab, min_part):
        letter = letters.setdefault(lab_, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[len(letters)])
        parts.append(Part(letter, start, length))
    return Structure(tuple(parts))


def track_structure(emb, track_id: int, **kw) -> Structure:
    """A song's structure in a space (from its beats' coordinates)."""
    return song_structure(emb.coords[emb.rows(track_id)], **kw)
