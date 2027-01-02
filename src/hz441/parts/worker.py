"""The process that runs a network over songs: started by `run`, with this Python or another one that has PyTorch.

    python worker.py probe                                    says what that Python can run, and on what
    python worker.py separate KIND MODELS DATA THREADS        separates the songs it is told, until its input ends
    python worker.py instruments KIND MODELS DATA THREADS     the same, with their instruments and backing voices (on a card);
                                                              only the latter, of those that lack nothing else
    python worker.py chords KIND MODELS DATA THREADS          the same, hearing their chords with Tsumugi
    python worker.py notes KIND MODELS DATA THREADS           the same, hearing the notes of their parts with Dettato (on a card)

Messages are lines of JSON. In: {"id": 12, "path": "…"}, and what else the work has to know of the song. Out: {"engines": […],
"chords": […], "notes": […]}; {"ready": name}; and for each song {"piece": [done, total]} as it goes, then {"done": 12} or
{"failed": 12, "error": "…"}.
"""

import json
import os
import sys
import types


def main() -> None:
    # Only messages on the standard output: whatever a library prints goes to the error output.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def say(**message) -> None:
        out.write(json.dumps(message) + "\n")
        out.flush()

    # 441Hz's own package without its __init__, which loads all the program: this Python may lack what that needs.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]
    package = types.ModuleType("hz441")
    package.__path__ = [os.path.dirname(here)]
    sys.modules["hz441"] = package
    if sys.argv[1] == "probe":
        from hz441.chords import tsumugi
        from hz441.notes import dettato
        from hz441.parts import engines

        say(**{what: [[e.kind, e.label] for e in there.available()]
               for what, there in (("engines", engines), ("chords", tsumugi), ("notes", dettato))})
        return
    kind, models, data, threads = sys.argv[2:6]
    if kind == "card":          # (`engines.CARD`) the processor only hands over the sound: with a thread a core, two processes
        os.environ["OMP_NUM_THREADS"] = "1"     # that open their networks at once stand in each other's way for 20 s
    if hasattr(os, "nice"):
        os.nice(10)             # the window and the player come first
    name, work = WORK[sys.argv[1]](kind, models, data, int(threads))
    say(ready=name)
    for line in sys.stdin:
        song = json.loads(line)
        try:
            more = {name: x for name, x in song.items() if name not in ("id", "path")}
            work(song["id"], song["path"], lambda done, total: say(piece=[done, total]), **more)
        except Exception as exc:
            say(failed=song["id"], error=f"{type(exc).__name__}: {exc}")
        else:
            say(done=song["id"])


def separator(kind: str, models: str, data: str, threads: int):
    """What the network runs on, and work(id, path, progress) that separates a song into the store."""
    from hz441.audio import load_audio
    from hz441.parts import SAMPLE_RATE, engines
    from hz441.parts.scnet import separate_blocks
    from hz441.parts.store import PartsStore

    engine, store = engines.open_engine(kind, models, threads), PartsStore(data)

    def work(song: int, path: str, progress) -> None:
        mix = load_audio(path, SAMPLE_RATE, stereo=True)
        store.save(song, separate_blocks(engine, mix, progress), mix,
                   {"engine": kind, "ran_on": engine.name, "model": engines.MODELS[kind].sha256})

    return engine.name, work


def pair(kind: str, models: str, data: str, threads: int):
    """The same for the four parts, the song's instruments and its backing voices, by two networks."""
    from hz441.audio import load_audio
    from hz441.parts import PARTS, SAMPLE_RATE, engines
    from hz441.parts.instruments import OUTPUTS
    from hz441.parts.pair import LEFT
    from hz441.parts.store import PartsStore
    from hz441.parts.voices import sings

    networks, store = engines.open_pair(models), PartsStore(data)
    four, many = engines.files(kind, instruments=True)

    def work(song: int, path: str, progress) -> None:
        mix = load_audio(path, SAMPLE_RATE, stereo=True)
        if store.lacks_voices(song, mix.shape[1]):          # separated before they were looked for: only they, by one network
            levels = store.levels(song)
            store.add_voices(song, networks.voice_blocks(mix, sings(levels[PARTS.index("voice")], levels[-1]), progress), mix.shape[1])
            return
        found = networks.instruments(mix)
        store.save(song, networks.separate_blocks(mix, found, progress), mix,
                   {"engine": kind, "ran_on": networks.name, "model": four.sha256, "instruments_model": many.sha256,
                    "outputs": {name: [OUTPUTS[o] for o in outputs] for name, outputs in found.items()}}, [*found, LEFT], backing=True)

    return networks.name, work


def listener(kind: str, models: str, data: str, threads: int):
    """The same for the chances of a song's chords."""
    from hz441.audio import load_audio
    from hz441.chords import tsumugi
    from hz441.chords.models import TSUMUGI
    from hz441.chords.store import LOWEST, ChordStore, halved
    from hz441.parts.engines import CARD
    from hz441.parts.models import checked

    network = tsumugi.Tsumugi(checked(TSUMUGI, models), "cuda" if kind == CARD else "cpu", threads)
    store = ChordStore(data)

    def work(song: int, path: str, progress) -> None:
        heard = network.chances(load_audio(path, tsumugi.SAMPLE_RATE, stereo=True), progress)
        for name, logp in zip(("tsumugi", LOWEST), heard):
            store.save(song, name, halved(logp), tsumugi.FIRST, tsumugi.RATE / 2)

    return network.name, work


def reader(kind: str, models: str, data: str, threads: int):
    """The same for the notes of a separated song's parts."""
    from hz441.notes.models import DETTATO
    from hz441.notes.song import SongReader
    from hz441.parts.models import checked
    from hz441.parts.store import PartsStore

    songs = SongReader(checked(DETTATO, models), PartsStore(data))

    def work(song: int, path: str, progress, tuning: float | None = None) -> None:
        songs.read(song, tuning, progress)

    return songs.network.name, work


WORK = {"separate": separator, "instruments": pair, "chords": listener, "notes": reader}

if __name__ == "__main__":
    main()
