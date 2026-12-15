"""Words for sound states, from the measures of their own space.

A state is a region of a space, and a space is a projection (PCA) of some measures. So a state's
centre maps back exactly to the measures the space was built from: `EmbeddingModel` undoes the
projection, the weighting and the standardisation. Each kind of measure is then put into words:

- spectral shape (mel bands): energy per frequency region, e.g. "deep bass", "airy", "hollow";
- timbre (MFCCs, a cosine transform of the log-mel spectrum): the same regions, from the spectral
  envelope the coefficients describe;
- harmony (chroma): the key whose profile it resembles (a state is an average over many beats, so
  its pitch profile looks like a key rather than a chord), and how clear or blurred the harmony is;
- pitch over octaves (note shares): the register and range of the notes ("low register", "wide
  range");
- bass (pitch classes of the notes below C3): "bass on E" when one pitch class leads the bass
  line, and how much bass there is ("light bass", "heavy bass");
- the scalar measures: "loud", "noisy", "percussive", "pulsing", "low register"…

Every description is scored against the other states (weighted by how much time each takes), so
the words say what sets a state apart in this space: "loud" means louder than the space's other
states, not loud in absolute terms.
"""

from __future__ import annotations

import numpy as np

# (low Hz, high Hz, word when there is less energy there than in the other states, word when more)
REGIONS = [(0, 150, "little bass", "deep bass"), (150, 500, "lean", "warm"), (500, 2000, "hollow", "mid-heavy"),
           (2000, 5000, "mellow", "forward"), (5000, 1e9, "muffled", "airy")]

SCALAR_WORDS = {"loudness": ("quiet", "loud"), "brightness": ("dark", "bright"), "noisiness": ("tonal", "noisy"),
                "onset": ("smooth", "percussive"), "loudness_var": ("steady", "pulsing"),
                "brightness_var": ("even tone", "shifting tone"), "noisiness_var": ("even texture", "shifting texture"),
                "onset_var": ("even rhythm", "uneven rhythm"),
                "register": ("low register", "high register"), "pitch_spread": ("narrow range", "wide range"),
                "mod_depth": ("steady sound", "flickering"), "mod_rate": ("slow flicker", "fast flicker")}

PITCHES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]

# Krumhansl–Kessler key profiles (C major, C minor): how strongly each pitch class belongs to the key.
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

STRONG = 0.8     # a word is used when the state is this many standard deviations from the others
WEAK = 0.5       # … or, failing any, "rather <word>" for its most distinctive one above this
KEY = 0.6        # correlation with a key profile needed to name the key
BASS_NOTE = 0.4  # share of the bass needed by one pitch class to name it ("bass on E")
MAX_WORDS = 3


def mel_centres(n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Centre frequencies (Hz) of librosa's mel bands."""
    import librosa

    return librosa.mel_frequencies(n_mels=n_mels + 2, fmin=fmin, fmax=fmax)[1:-1]


def keys() -> tuple[list[str], np.ndarray]:
    """Names and 12-bin profiles of the 24 major and minor keys."""
    names, profiles = [], []
    for root in range(12):
        for quality, profile in (("major", MAJOR), ("minor", MINOR)):
            names.append(f"{PITCHES[root]} {quality}")
            profiles.append(np.roll(profile, root))
    return names, np.array(profiles)


def nearest_key(chroma: np.ndarray) -> tuple[str, float]:
    """The key whose profile correlates best with a chroma profile, and that correlation."""
    names, templates = keys()
    c = chroma - chroma.mean()
    t = templates - templates.mean(axis=1, keepdims=True)
    corr = t @ c / np.maximum(np.linalg.norm(t, axis=1) * np.linalg.norm(c), 1e-12)
    best = int(np.argmax(corr))
    return names[best], float(corr[best])


def _regions(profile: np.ndarray, freqs: np.ndarray) -> list[tuple[str, str, np.ndarray]]:
    """(low word, high word, value per state) for each frequency region, from (K, bands) values."""
    out = []
    for lo, hi, low, high in REGIONS:
        band = (freqs >= lo) & (freqs < hi)
        if band.any():
            out.append((low, high, profile[:, band].mean(axis=1)))
    return out


def measure_profiles(model, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The states' centres mapped back to the space's input columns: (standardised, raw) values."""
    pca = model.pca
    k = pca.components_.shape[0]
    c = np.zeros((len(centers), k))
    c[:, :min(k, centers.shape[1])] = centers[:, :k]
    z = pca.inverse_transform(c) / model.weights
    raw = z * model.scaler.scale_ + model.scaler.mean_
    return z, raw


def state_words(model, centers: np.ndarray, shares: np.ndarray, n_mels: int = 64, fmin: float = 30.0,
                fmax: float = 11000.0) -> list[str]:
    """A short description of each state ("around A minor, warm, loud"; "rather airy"; "middling") from the
    measures its space was built from. `shares`: each state's share of the time (weights the
    comparison between states)."""
    n = len(centers)
    if n == 0:
        return []
    z, raw = measure_profiles(model, centers)
    descriptors: list[tuple[str, str, np.ndarray]] = []
    key_names: list[str | None] = [None] * n
    bass_names: list[str | None] = [None] * n
    for i, name in enumerate(model.measures):
        cols = np.flatnonzero(model.columns == i)
        if name == "spectrum":
            descriptors += _regions(z[:, cols], mel_centres(len(cols), fmin, fmax))
        elif name == "timbre":
            # MFCC c1… (c0, the level, is not part of the measure) → the log-mel envelope they describe,
            # relative to the space's average.
            from scipy.fft import idct

            coef = np.zeros((n, len(cols) + 1))
            coef[:, 1:] = raw[:, cols] - model.scaler.mean_[cols]
            envelope = idct(coef, type=2, n=n_mels, norm="ortho", axis=1)
            descriptors += _regions(envelope, mel_centres(n_mels, fmin, fmax))
        elif name == "harmony":
            chroma = np.maximum(raw[:, cols], 0)
            clarity = chroma.max(axis=1) / np.maximum(chroma.mean(axis=1), 1e-9)
            descriptors.append(("blurred harmony", "clear harmony", clarity))
            for s in range(n):
                key, corr = nearest_key(chroma[s])
                if corr >= KEY:
                    key_names[s] = f"around {key}"
        elif name == "pitch":
            from ..features.pitch import MIDI_LOW

            notes = np.maximum(raw[:, cols], 0) ** 2              # the measure is the root of the shares
            notes /= np.maximum(notes.sum(axis=1, keepdims=True), 1e-12)
            midi = MIDI_LOW + np.arange(len(cols))
            reg = notes @ midi
            descriptors.append((*SCALAR_WORDS["register"], reg))
            descriptors.append((*SCALAR_WORDS["pitch_spread"],
                                np.sqrt(np.maximum(notes @ midi ** 2 - reg ** 2, 0))))
        elif name == "modulation":
            from ..embedding.measures import modulation_depth, modulation_rate

            descriptors.append((*SCALAR_WORDS["mod_depth"], modulation_depth(raw[:, cols])[:, 0]))
            descriptors.append((*SCALAR_WORDS["mod_rate"], modulation_rate(raw[:, cols])[:, 0]))
        elif name == "bass":
            bass = np.maximum(raw[:, cols], 0)
            amount = bass.sum(axis=1)
            descriptors.append(("light bass", "heavy bass", amount))
            typical = float(np.average(amount, weights=np.maximum(shares, 1e-12)))
            for s in range(n):
                top = int(np.argmax(bass[s]))
                if amount[s] >= typical and bass[s, top] >= BASS_NOTE * max(amount[s], 1e-12):
                    bass_names[s] = f"bass on {PITCHES[top]}"
        elif name in SCALAR_WORDS:
            low, high = SCALAR_WORDS[name]
            descriptors.append((low, high, z[:, cols[0]]))

    w = np.asarray(shares, float)
    w = w / w.sum() if w.sum() > 0 else np.full(n, 1 / n)
    merged: dict[tuple[str, str], list[np.ndarray]] = {}   # spectrum and timbre both speak of regions
    for low, high, v in descriptors:
        mean = float(w @ v)
        std = float(np.sqrt(w @ (v - mean) ** 2))
        if std > 1e-9:
            merged.setdefault((low, high), []).append((v - mean) / std)
    scored = [(low, high, np.mean(scores, axis=0)) for (low, high), scores in merged.items()]

    out = []
    for s in range(n):
        ranked = sorted(((abs(sc[s]), high if sc[s] > 0 else low) for low, high, sc in scored), reverse=True)
        words = [w for w in (key_names[s], bass_names[s]) if w]
        words += [word for strength, word in ranked if strength >= STRONG][:MAX_WORDS - len(words)]
        if not words and ranked and ranked[0][0] >= WEAK:
            words = [f"rather {ranked[0][1]}"]
        out.append(", ".join(words) or "middling")
    return out
