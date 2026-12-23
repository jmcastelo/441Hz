"""The process that separates songs: started by `run`, with this Python or another one that has PyTorch.

    python worker.py probe                                    says which engines that Python can run
    python worker.py separate KIND MODELS DATA THREADS        separates the songs it is told, until its input ends

Messages are lines of JSON. In: {"id": 12, "path": "…"}. Out: {"engines": […]}; {"ready": name}; and for each song
{"piece": [done, total]} as it goes, then {"done": 12} or {"failed": 12, "error": "…"}.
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
    from hz441.parts import engines

    if sys.argv[1] == "probe":
        say(engines=[[e.kind, e.label] for e in engines.available()])
        return
    from hz441.audio import load_audio
    from hz441.parts import SAMPLE_RATE
    from hz441.parts.scnet import separate_blocks
    from hz441.parts.store import PartsStore

    kind, models, data, threads = sys.argv[2:6]
    if hasattr(os, "nice"):
        os.nice(10)             # the window and the player come first
    engine = engines.open_engine(kind, models, int(threads))
    store = PartsStore(data)
    say(ready=engine.name)
    for line in sys.stdin:
        song = json.loads(line)
        try:
            mix = load_audio(song["path"], SAMPLE_RATE, stereo=True)
            blocks = separate_blocks(engine, mix, lambda done, total: say(piece=[done, total]))
            store.save(song["id"], blocks, mix, {"engine": kind, "ran_on": engine.name,
                                                 "model": engines.MODELS[kind].sha256})
        except Exception as exc:
            say(failed=song["id"], error=f"{type(exc).__name__}: {exc}")
        else:
            say(done=song["id"])


if __name__ == "__main__":
    main()
