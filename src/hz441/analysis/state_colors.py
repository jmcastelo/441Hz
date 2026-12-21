"""The colours of a space's sound states, and an order that keeps alike states together.

Two palettes:

- **By sound** (the default): the state centres' first three principal components, each divided by
  its 95th percentile in absolute value, as CIELAB: a* and b* from the first two (`SOUND_AB` times
  them), L* from the third (`SOUND_L`), converted to sRGB. States that sound alike get similar
  colours, and colour families show regions of the space.
- **Distinct**: golden-angle hues at alternating lightness, unrelated to the sound, so that every
  state differs from those numbered next to it.

With 32–96 states neither keeps every pair apart: each state's nearest colour is a median ΔE of
about 6 away in the distinct palette and about 11 in the palette by sound (development library), which
loses overall contrast instead (median ΔE between two states 62 against 96).

`sound_order` lines the states up along a short path through their colours by sound, so that a
list of states changes colour gradually. No Qt.
"""

from __future__ import annotations

import colorsys

import numpy as np

SOUND_L = (58.0, 26.0)       # the palette by sound: L* = a + b · u3 (u3 clipped to ±1) …
SOUND_AB = 80.0              # … a* = this · u1, b* = this · u2
PALETTES = {"sound": "By sound", "distinct": "Distinct"}


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB (D65) to sRGB in 0–1, clipped."""
    lab = np.asarray(lab, np.float64)
    fy = (lab[:, 0] + 16) / 116
    fx, fz = fy + lab[:, 1] / 500, fy - lab[:, 2] / 200
    d = 6 / 29

    def finv(t):
        return np.where(t > d, t ** 3, 3 * d * d * (t - 4 / 29))
    xyz = np.stack([0.95047 * finv(fx), finv(fy), 1.08883 * finv(fz)], axis=1)
    m = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    lin = xyz @ m.T
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0.0, 1.0)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in 0–1 to CIELAB (D65)."""
    rgb = np.asarray(rgb, np.float64)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    return np.column_stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])])


def distinct(k: int) -> np.ndarray:
    """(k, 3) sRGB: golden-angle hues, saturation 0.75, lightness 0.62 and 0.48 in turn."""
    return np.array([colorsys.hls_to_rgb((i * 0.618034) % 1.0, 0.62 if i % 2 == 0 else 0.48, 0.75)
                     for i in range(max(int(k), 0))]).reshape(-1, 3)


def by_sound(centers: np.ndarray) -> np.ndarray:
    """(k, 3) sRGB, similar for states whose centres are near (see the module's docstring)."""
    c = np.asarray(centers, np.float64)
    k = len(c)
    if k == 0:
        return np.zeros((0, 3))
    c = c - c.mean(axis=0)
    u = np.zeros((k, 3))
    if k > 1:
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        m = min(3, vt.shape[0])
        u[:, :m] = c @ vt[:m].T
        u /= np.maximum(np.percentile(np.abs(u), 95, axis=0), 1e-12)
    lab = np.column_stack([SOUND_L[0] + SOUND_L[1] * np.clip(u[:, 2], -1, 1),
                           SOUND_AB * u[:, 0], SOUND_AB * u[:, 1]])
    return lab_to_rgb(lab)


def palette(name: str, centers: np.ndarray | None, k: int) -> np.ndarray:
    """(k, 3) sRGB of `name` ("sound" or "distinct"); distinct without centres."""
    if name == "sound" and centers is not None and len(centers) == k:
        return by_sound(centers)
    return distinct(k)


def sound_order(centers: np.ndarray) -> np.ndarray:
    """The states along a short path through their colours by sound (CIELAB): from the darkest, each
    to the nearest left, then shortened by 2-opt (reversing a stretch where that shortens the path)."""
    rgb = by_sound(centers)
    k = len(rgb)
    if k < 3:
        return np.arange(k)
    lab = rgb_to_lab(rgb)
    d = np.linalg.norm(lab[:, None] - lab[None], axis=2)
    path = [int(np.argmin(lab[:, 0]))]
    left = np.ones(k, bool)
    left[path[0]] = False
    while left.any():
        row = np.where(left, d[path[-1]], np.inf)
        path.append(int(np.argmin(row)))
        left[path[-1]] = False
    p = np.array(path)
    for _ in range(20):                       # 2-opt passes (a handful suffice)
        improved = False
        for i in range(1, k - 2):
            a, b = p[i - 1], p[i]
            c, e = p[i + 1:k - 1], p[i + 2:k]  # every j > i: reverse p[i..j]
            gain = d[a, b] + d[c, e] - d[a, c] - d[b, e]
            j = int(np.argmax(gain))
            if gain[j] > 1e-9:
                p[i:i + j + 2] = p[i:i + j + 2][::-1].copy()
                improved = True
        if not improved:
            break
    return p
