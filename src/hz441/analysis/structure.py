"""The labelled structure of a song: sections that come back, as in A B A B C B.

From the song's beats in a space (their coordinates): a recurrence matrix (each beat's nearest
beats elsewhere in the song, as affinities, as `librosa.segment.recurrence_matrix` makes it),
smoothed along its diagonals so repeated passages stand out, joined with the links between
consecutive beats; the first eigenvectors of its normalised Laplacian, smoothed in time, are
clustered into `LABELS` labels (McFee & Ellis 2014, "Analyzing song structure with spectral
clustering", as in librosa's example). Runs shorter than `MIN_PART` beats join the part before
them. Parts are lettered by first appearance: the first is always A.

The rows are beats, so a repeated passage is a diagonal of slope 1 whatever the tempo: one diagonal
filter (librosa's for that slope) replaces `librosa.segment.path_enhance`'s seven, whose other
slopes allow for tempo changes between repeats in frame-based matrices, and the recurrence matrix
is built dense. On the user's library (161 songs, M23's spike) that takes 0.027 s a song instead of
0.31 s (with one BLAS thread: `label_songs`), and the forms agree with the seven-filter ones (adjusted Rand index median 0.96, 73 % of
songs at 0.9 or above). Fast enough to label every song when a space is fitted: the labels are
stored with the space (`Embedding.parts`, `label_songs`) and `track_structure` reads them.

On the user's library (the "all" space, 3 labels) the forms are believable (*Cut My Hair* ABABABCB,
*Fight* ABCABCAC); 9 parts a song (90th percentile 16) of a median 31 beats. With 4–5 labels forms
fragment. No Qt.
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


def _recurrence(x: np.ndarray, width: int = REC_WIDTH) -> np.ndarray:
    """Dense recurrence affinities (n, n), as `librosa.segment.recurrence_matrix(mode="affinity",
    sym=True)` gives them: each beat linked to its k = 2·⌈√(n − 2·width + 1)⌉ nearest beats at least
    `width` beats away, links kept only when mutual, weighted exp(−distance / bandwidth) with the
    bandwidth the median over beats (with a link) of their farthest link ("med_k_scalar")."""
    n = len(x)
    sq = np.sum(x ** 2, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0.0)
    lag = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    d2[lag < width] = np.inf
    k = min(int(2 * np.ceil(np.sqrt(n - 2 * width + 1))), n - 1)
    near = np.argpartition(d2, k - 1, axis=1)[:, :k]
    linked = np.zeros((n, n), dtype=bool)
    linked[np.repeat(np.arange(n), k), near.ravel()] = True
    linked &= np.isfinite(d2)
    linked &= linked.T
    dist = np.sqrt(d2)
    farthest = np.where(linked, dist, -np.inf).max(axis=1)        # each beat's farthest mutual link
    bandwidth = float(np.median(farthest[np.isfinite(farthest)])) if np.isfinite(farthest).any() else 1.0
    return np.where(linked, np.exp(-dist / max(bandwidth, 1e-12)), 0.0)


def _diagonal_smooth(rec: np.ndarray, width: int = PATH_WIDTH) -> np.ndarray:
    """The matrix convolved with a Hann window of `width` beats along its diagonal, as
    `librosa.segment.path_enhance` does with its filter of slope 1 (reflected at the edges, as
    `scipy.ndimage.convolve`): out[i, j] = Σ_o w_o · rec[i + o, j + o], as shifted sums, not a
    full 2-D convolution."""
    import scipy.signal

    w = scipy.signal.get_window("hann", width, fftbins=False)
    w = w / w.sum()
    n, h = len(rec), width // 2
    padded = np.pad(rec, h, mode="symmetric")
    out = np.zeros_like(rec)
    for o, c in zip(range(-h, width - h), w):
        if c:
            out += c * padded[h + o:h + o + n, h + o:h + o + n]
    return out


def _labels(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """A label (0..k-1) per beat, from the Laplacian segmentation of the beats' coordinates x (n, d)."""
    import scipy.linalg
    import scipy.ndimage
    import scipy.sparse.csgraph
    from sklearn.cluster import KMeans

    x = np.asarray(x, np.float64)
    rec = _diagonal_smooth(_recurrence(x))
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


def structure_of(labels: np.ndarray) -> Structure:
    """The parts read back from a label per beat (0 = A, …), as `beat_labels` stores them."""
    parts, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            parts.append(Part("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[int(labels[start])], start, i - start))
            start = i
    return Structure(tuple(parts))


def beat_labels(st: Structure, n: int) -> np.ndarray:
    """(n,) int8: each beat's part letter as a number (A = 0)."""
    out = np.zeros(n, dtype=np.int8)
    for p in st.parts:
        out[p.start:p.end] = ord(p.label) - ord("A")
    return out


def label_songs(emb, progress=None) -> np.ndarray:
    """(N,) int8: every song's parts in a space, a letter per beat (A = 0), to store as
    `Embedding.parts`. One BLAS thread: on matrices of a song's size, several threads cost more than
    they save (0.16 s a song with 8 threads, 0.024 s with one)."""
    from threadpoolctl import threadpool_limits

    from ..progress import report

    out = np.zeros(emb.n_segments, dtype=np.int8)
    with threadpool_limits(1):
        for i in range(len(emb.track_ids)):
            a, b = int(emb.offsets[i]), int(emb.offsets[i + 1])
            out[a:b] = beat_labels(song_structure(emb.coords[a:b]), b - a)
            if i % 10 == 0 or i + 1 == len(emb.track_ids):
                report(progress, "Song forms", i + 1, len(emb.track_ids))
    return out


def track_structure(emb, track_id: int, **kw) -> Structure:
    """A song's structure in a space: stored with the space (`Embedding.parts`), else from its
    beats' coordinates (or with other settings than the stored ones)."""
    from threadpoolctl import threadpool_limits

    if emb.parts is not None and not kw:
        return structure_of(emb.parts[emb.rows(track_id)])
    with threadpool_limits(1):                     # a song's matrices: one thread is faster
        return song_structure(emb.coords[emb.rows(track_id)], **kw)
