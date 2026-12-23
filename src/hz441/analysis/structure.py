"""The form of a song: the sections it is made of, and which of them come back, as in A B A B C B (M40).

A section begins on the first beat of a bar, so only those beats (`analysis.bars`) are asked whether one
begins there. The **clues** (`CLUES`), read from what every space stores (pitch classes, drums, scalar
measures), are how much the harmony, the drums and the sound change there, comparing the 4, 8, 16 and 32
beats after with as many before; the steps in loudness; and the **returns**: where what comes back, and
from where, changes. The song's beats are linked to their likes elsewhere in it (`_recurrence`); a section
that returns is a stripe at one lag, which starts and ends where the section does (Serrà et al. 2014). Each
clue is standardised over the song, and counts as it is and less the mean of the two neighbouring bars': a
section begins where a bar stands out. A logistic regression (`WEIGHTS`), fitted once to 20 Beatles songs with
published annotations, turns them into a probability. The likeliest starts are taken first, none within
`SPACING` bars of one taken and none under `LEAST`.

**Letters**: two sections are as far apart as their mean sounds, their mean drums and their harmony laid
side by side are, each over its typical distance (`TYPICAL`). Sections nearer than a limit get the same letter
(average linkage); the limit is half fixed, half the song's own median distance, so that a song of one
sound still shows its verse and its chorus. A start the clues are sure of sets its two sides apart a
little (`LIFT`). Neighbours with the same letter are one part. The first part is always A.

Nothing here is a space's own, so a song has one form, the same in every space. No Qt.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np

from ..embedding.measures import SCALARS
from .bars import own_bars

SPANS = (4, 8, 16, 32)      # beats compared on each side of a beat
LOUD_SPANS = (1, 4, 8, 16)  # … for the loudness
RETURNS = (2, 4, 8)         # beats: how finely the returns are compared
REC_WIDTH = 3               # beats: neighbours closer in time than this are not recurrences
PATH_WIDTH = 15             # beats: the diagonal filter that sharpens repeated passages
LIMIT = 4.0                 # a clue's standardised value is clipped to ±this
SPACING = 4                 # bars between two starts, at least (bars of more than 7 beats: half as many)
LEAST = 0.2                 # no start less probable than this
MIN_BEATS = 24              # a shorter song is one part
TYPICAL = (0.148, 0.605, 0.934)     # median distance of two sections: sound, drums, harmony
LETTER = 0.9                # sections nearer than this (in typical distances) share a letter
OWN = 0.5                   # the share of the limit that follows the song's own median distance
LIFT = 0.25                 # added to the distance of two neighbours, times the probability of the start between
WORKERS = min(6, os.cpu_count() or 1)   # songs labelled at once
SIDE = 64                   # beats of harmony laid side by side, at most
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

CLUES = tuple(f"{what}, {k} beats" for what in ("harmony", "drums", "measures") for k in SPANS) \
    + tuple(f"loudness, {k}" for k in LOUD_SPANS) + tuple(f"returns, {k}" for k in RETURNS) + ("returns, passages",)
BIAS = -2.691
WEIGHTS = np.array([        # rows: the clue; the clue less its neighbouring bars'. Columns: `CLUES`
    [-0.065, -0.200, 0.293, -0.139, -0.122, 0.172, 0.221, -0.009, 0.047, 0.226,
     0.127, -0.211, 0.074, -0.244, 0.054, -0.193, -0.138, 0.118, 0.069, -0.022],
    [-0.058, 0.063, 0.168, -0.496, 0.233, 0.044, 0.036, -0.708, 0.453, -0.131,
     -0.043, -0.741, 0.004, 0.453, -0.066, -0.257, 0.371, 0.299, 0.739, 0.223],
])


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


def _standard(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-6)


def _values(emb, sl: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What every space stores of a song's beats: pitch classes, percussive measures, scalar measures."""
    def of(name: str, width: int) -> np.ndarray:
        v = getattr(emb, name, None)
        return np.zeros((sl.stop - sl.start, width)) if v is None else np.nan_to_num(np.asarray(v[sl], np.float64))
    return of("pitch_classes", 12), of("percussive", 23), of("scalars", len(SCALARS))


def _step(x: np.ndarray, k: int) -> np.ndarray:
    """(n,) how far the mean of the k beats from each beat on is from that of the k before it."""
    n = len(x)
    total = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    i = np.arange(n)
    after, before = np.minimum(i + k, n), np.maximum(i - k, 0)
    d = np.linalg.norm((total[after] - total[i]) / (after - i)[:, None]
                       - (total[i] - total[before]) / np.maximum(i - before, 1)[:, None], axis=1)
    d[:2] = d[-2:] = 0.0
    return d


def _return_change(rec: np.ndarray, k: int) -> np.ndarray:
    """(n,) how much the lags at which a song comes back change around each beat: the recurrences by
    beat and lag, smoothed over about k beats, k beats after against k before (Serrà et al. 2014)."""
    from scipy.ndimage import gaussian_filter

    n = len(rec)
    i, j = np.indices((n, n), sparse=True)
    lags = np.zeros((n, n), np.float32)
    lags[i, (j - i) % n] = rec
    smooth = gaussian_filter(lags, (k, 1.5), mode=("nearest", "wrap"))
    d = np.zeros(n)
    if n > 2 * k:
        d[k:-k] = np.linalg.norm(smooth[2 * k:] - smooth[:-2 * k], axis=1)
    return d


def clues(classes: np.ndarray, drums: np.ndarray, scalars: np.ndarray) -> np.ndarray:
    """(n, `CLUES`) of a song's beats, from its standardised values, themselves standardised over the song."""
    loud = scalars[:, [SCALARS.index("loudness")]]
    rec = _recurrence(_sound(classes, drums, scalars))
    x = np.column_stack([*(_step(v, k) for v in (classes, drums, scalars) for k in SPANS),
                         *(_step(loud, k) for k in LOUD_SPANS), *(_return_change(rec, k) for k in RETURNS),
                         _return_change(_diagonal_smooth(rec), RETURNS[0])])
    x = (x - np.median(x, axis=0)) / (x.std(axis=0) + 1e-6)
    return np.clip(np.nan_to_num(x), -LIMIT, LIMIT)


def _sound(classes: np.ndarray, drums: np.ndarray, scalars: np.ndarray) -> np.ndarray:
    """All of a beat's standardised values side by side, the three kinds weighing the same."""
    return np.hstack([v / np.sqrt(v.shape[1]) for v in (classes, drums, scalars)])


def at_bars(x: np.ndarray, first: np.ndarray) -> np.ndarray:
    """(bars, 2, clues) at the bars' first beats: the clues, and the clues less the neighbouring bars' mean."""
    x = x[first]
    p = np.pad(x, ((1, 1), (0, 0)), mode="edge")
    return np.stack([x, x - (p[:-2] + p[2:]) / 2], axis=1)


def probabilities(x: np.ndarray) -> np.ndarray:
    """(bars,) the chance that a section begins at each bar, from `at_bars`."""
    return 1 / (1 + np.exp(-np.clip(BIAS + np.tensordot(x, WEIGHTS, axes=2), -30, 30)))


def spaced(p: np.ndarray, bars: int) -> np.ndarray:
    """The bars where sections begin, in order: the likeliest first, none within `bars` of one taken, nor
    within half that of the song's ends."""
    edge = max(1, bars // 2)
    out: list[int] = []
    for i in np.argsort(-p, kind="stable"):
        if p[i] < LEAST:
            break
        if edge <= i <= len(p) - edge and all(abs(i - j) >= bars for j in out):
            out.append(int(i))
    return np.array(sorted(out), dtype=int)


def section_distances(classes: np.ndarray, drums: np.ndarray, scalars: np.ndarray,
                      cuts: np.ndarray) -> np.ndarray:
    """(3, s, s) how far apart the sections between the `cuts` are: their mean sounds, their mean drums, and
    their harmony (1 − the mean cosine of the pitch classes, less the song's mean, of up to `SIDE` beats laid
    side by side, at the best shift by 4 beats). From raw pitch classes and standardised drums and scalars."""
    ends = np.r_[0, cuts, len(classes)]
    spans = list(zip(ends[:-1], ends[1:]))
    out = np.zeros((3, len(spans), len(spans)))
    sound = _sound(_standard(classes), drums, scalars)
    for q, x in enumerate((sound, drums)):
        m = np.array([x[a:b].mean(axis=0) for a, b in spans])
        out[q] = np.linalg.norm(m[:, None] - m[None], axis=2) / np.sqrt(x.shape[1])
    c = classes - classes.mean(axis=0)
    c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-6
    for i, (a, b) in enumerate(spans):
        for j, (a2, b2) in enumerate(spans[:i]):
            n = min(b - a, b2 - a2, SIDE)
            best = max((c[a + o:a + o + n] * c[a2:a2 + n]).sum(axis=1).mean() for o in range(0, b - a - n + 1, 4))
            out[2, i, j] = out[2, j, i] = 1 - best
    return out


def letters(distances: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """(s,) a number for each section, the same for sections alike, from `section_distances` and the
    probability of each start between two of them; numbered by first appearance."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    d = np.mean([m / t for m, t in zip(distances, TYPICAL)], axis=0)
    i = np.arange(len(sure))
    d[i, i + 1] += LIFT * sure
    d[i + 1, i] += LIFT * sure
    flat = squareform(d, checks=False)
    limit = LETTER * ((1 - OWN) + OWN * float(np.median(flat)))
    tree = linkage(flat, "average")
    found = fcluster(tree, limit, "distance")
    if found.max() > len(LETTERS):
        found = fcluster(tree, len(LETTERS), "maxclust")
    number: dict[int, int] = {}
    return np.array([number.setdefault(int(v), len(number)) for v in found])


def starts(emb, track_id: int) -> tuple[np.ndarray, np.ndarray]:
    """The song's beats where a section may begin (after its first), and how probable each is."""
    none = np.zeros(0, dtype=int), np.zeros(0)
    sl = emb.rows(track_id)
    if sl.stop - sl.start < MIN_BEATS:
        return none
    bars = own_bars(emb, track_id)
    first = np.flatnonzero((bars.place == 0) & (bars.sure > 0))
    if len(first) < 2:
        return none
    p = probabilities(at_bars(clues(*(_standard(v) for v in _values(emb, sl))), first))
    at = spaced(p, SPACING if bars.group <= 7 else SPACING // 2)
    return first[at], p[at]


def song_structure(emb, track_id: int) -> Structure:
    """The labelled parts of a song, in order, covering every beat."""
    sl = emb.rows(track_id)
    n = sl.stop - sl.start
    cuts, sure = starts(emb, track_id)
    if not len(cuts):
        return Structure((Part("A", 0, n),)) if n else Structure(())
    classes, drums, scalars = _values(emb, sl)
    found = letters(section_distances(classes, _standard(drums), _standard(scalars), cuts), sure)
    return structure_of(np.repeat(found, np.diff(np.r_[0, cuts, n])))


def structure_of(labels: np.ndarray) -> Structure:
    """The parts read back from a label per beat (0 = A, …), as `beat_labels` stores them."""
    parts, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            parts.append(Part(LETTERS[int(labels[start])], start, i - start))
            start = i
    return Structure(tuple(parts))


def beat_labels(st: Structure, n: int) -> np.ndarray:
    """(n,) int8: each beat's part letter as a number (A = 0)."""
    out = np.zeros(n, dtype=np.int8)
    for p in st.parts:
        out[p.start:p.end] = ord(p.label) - ord("A")
    return out


_known: dict[bytes, np.ndarray] = {}     # the labels already found, by the values they come from (`label_songs`)


def _fingerprint(emb, sl: slice) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for v in (*_values(emb, sl), np.asarray(emb.silent[sl]), np.asarray(emb.on_pulse(sl))):
        h.update(np.ascontiguousarray(v).tobytes())
    return h.digest()


def label_songs(emb, progress=None) -> np.ndarray:
    """(N,) int8: every song's parts, a letter per beat (A = 0), to store as `Embedding.parts`. Found once for
    all the spaces fitted in a session, since a song's form is the same in each. Several songs at once, each
    on one BLAS thread: on matrices of a song's size, several threads cost more than they save."""
    from concurrent.futures import ThreadPoolExecutor

    from threadpoolctl import threadpool_limits

    from ..progress import report

    def labels(tid: int) -> np.ndarray:
        sl = emb.rows(tid)
        key = _fingerprint(emb, sl)
        if key not in _known:
            _known[key] = beat_labels(song_structure(emb, tid), sl.stop - sl.start)
        return _known[key]

    ids = [int(t) for t in emb.track_ids]
    out = np.zeros(emb.n_segments, dtype=np.int8)
    with threadpool_limits(1), ThreadPoolExecutor(WORKERS) as pool:
        found = [pool.submit(labels, t) for t in ids]
        try:
            for i, (tid, f) in enumerate(zip(ids, found)):
                out[emb.rows(tid)] = f.result()
                if i % 10 == 0 or i + 1 == len(ids):
                    report(progress, "Song forms", i + 1, len(ids))
        except BaseException:                      # cancelled: the songs not begun are dropped
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return out


def track_structure(emb, track_id: int) -> Structure:
    """A song's structure: stored with the space (`Embedding.parts`), else found now."""
    from threadpoolctl import threadpool_limits

    if emb.parts is not None:
        return structure_of(emb.parts[emb.rows(track_id)])
    with threadpool_limits(1):                     # a song's matrices: one thread is faster
        return song_structure(emb, track_id)
