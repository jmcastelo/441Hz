"""Which instruments a song has, from what Mega 53 makes of a few excerpts of it.

The network always gives its 53 parts, and many of them are the same sound twice: *keys* and *piano*, *wind* and *saxophone*.
A song keeps the fewest that add up to it, and those the network confuses are put together under one name.
"""

from __future__ import annotations

import numpy as np

from . import SAMPLE_RATE

OUTPUTS = (     # of Mega 53, in its order
    "accordion", "acoustic-guitar", "back-vocal", "banjo", "bass", "bassoon", "bells", "bowed_strings", "brass", "cello",
    "clarinet", "congas", "digital-piano", "dobro", "double-bass", "drums", "electric-guitar", "flute", "french-horn",
    "glockenspiel", "guitar", "harmonica", "harp", "harpsichord", "hh", "keys", "kick", "lead-vocal", "mandolin", "marimba",
    "oboe", "organ", "percussion", "piano", "saxophone", "sitar", "snare", "strings", "synth", "tambourine", "timpani",
    "toms", "triangle", "trombone", "trumpet", "tuba", "ukulele", "viola", "violin", "vocal", "wind", "wind-chimes",
    "woodwind")
VOICE, DRUMS, BASS, BACK = (OUTPUTS.index(name) for name in ("vocal", "drums", "bass", "back-vocal"))
INSTRUMENTS = {name: tuple(OUTPUTS.index(o) for o in outputs.split()) for name, outputs in {
    "trumpet": "trumpet",
    "low brass": "trombone french-horn tuba",
    "saxophone": "saxophone",
    "woodwinds": "flute oboe clarinet bassoon harmonica accordion",
    "violins": "violin viola",
    "cellos": "cello",
    "piano": "piano harpsichord",
    "organ": "organ",
    "synthesiser": "synth",
    "electric guitar": "electric-guitar",
    "acoustic guitar": "acoustic-guitar",
    "plucked strings": "banjo mandolin ukulele dobro sitar harp",
    "percussion": "percussion timpani marimba bells glockenspiel",
}.items()}
EXCERPTS, EXCERPT = 6, 10 * SAMPLE_RATE         # how many are heard, and the samples of each
COST = 0.01         # of the song's sound that an output has to explain to be kept
LEAST = 0.02        # of it that an instrument needs


def excerpts(samples: int) -> list[int]:
    """Where the excerpts of a song begin, evenly spread over it: fewer in a song they would cover, one in a shorter one."""
    count = min(EXCERPTS, max(1, samples // EXCERPT))
    return [max(0, round((k + 0.5) * samples / count - EXCERPT / 2)) for k in range(count)]


def fewest(products: np.ndarray, candidates: np.ndarray, cost: float = COST) -> list[int]:
    """The outputs whose sum leaves the least of the mix, each paying `cost` of it. `products`: of every two sounds, each
    multiplied by the other and added up, the mix last. One is added, dropped or exchanged at a time, as gains most."""
    g = products / products[-1, -1]
    size = np.diag(g)
    kept: list[int] = []
    while True:
        # What the sum of those kept leaves of the mix, multiplied by each sound.
        left = g[-1] - g[kept].sum(axis=0)
        others = np.setdiff1d(candidates, kept)
        # How much each change would add to the energy left, and to the cost.
        added = size[others] - 2 * left[others] + cost
        dropped = size[kept] + 2 * left[kept] - cost
        changes = [(float(v), [], [int(a)]) for a, v in zip(others, added)]
        changes += [(float(v), [b], []) for b, v in zip(kept, dropped)]
        changes += [(float(v), [b], [int(a)]) for b, row in zip(kept, dropped[:, None] + added - 2 * g[np.ix_(kept, others)])
                    for a, v in zip(others, row)]
        change, out, new = min(changes)
        if change > -1e-9:
            return kept
        kept = [k for k in kept if k not in out] + new


def choose(products: np.ndarray) -> dict[str, tuple[int, ...]]:
    """A song's instruments, and the outputs that make each, from the `products` of the 53 and the mix (54, 54) over its
    excerpts. Voice, drums and bass compete with them, and are not among them."""
    if not products[-1, -1] > 0:            # silence
        return {}
    candidates = np.array(sorted({VOICE, DRUMS, BASS}.union(*INSTRUMENTS.values())))
    kept = set(fewest(products, candidates))
    found = {name: tuple(o for o in outputs if o in kept) for name, outputs in INSTRUMENTS.items()}
    return {name: outputs for name, outputs in found.items()
            if products[np.ix_(outputs, outputs)].sum() >= LEAST * products[-1, -1] and outputs}
