"""Command line: `pex scan ~/Music`, `pex extract`, `pex fit`, `pex plot ...`, `pex gui`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import FeatureConfig


def _project(args):
    from .project import Project

    return Project(args.data, FeatureConfig(segmentation=args.segmentation))


def _resolve_tracks(project, queries: list[str], emb=None) -> list[int]:
    """Track ids from numeric ids or text searches (first match of each, restricted to `emb`)."""
    ids = []
    for q in queries:
        if q.isdigit():
            ids.append(int(q))
            continue
        hits = [t for t in project.find(q) if emb is None or t.id in emb]
        if not hits:
            print(f"no analysed track matches {q!r}", file=sys.stderr)
            continue
        if len(hits) > 1:
            print(f"{q!r}: {len(hits)} matches, using {hits[0].label!r}", file=sys.stderr)
        ids.append(hits[0].id)
    return ids


def cmd_scan(args):
    p = _project(args)
    r = p.scan(args.paths, prune=args.prune)
    print(f"added {r.added}, updated {r.updated}, unchanged {r.unchanged}, removed {r.removed}")


def cmd_extract(args):
    p = _project(args)
    start = time.time()

    def progress(done, total, track, out):
        rate = done / max(time.time() - start, 1e-9)
        eta = (total - done) / max(rate, 1e-9)
        status = "ok " if out.ok else "ERR"
        line = f"[{done}/{total} {rate:.1f}/s eta {eta / 60:.1f}min] {status} {track.label}"
        print(line[:150] + (f"  -> {out.error}" if not out.ok else ""), flush=True)

    try:
        ok, err = p.extract(workers=args.workers, limit=args.limit, retry_errors=args.retry,
                            progress=progress)
    except KeyboardInterrupt:
        print("\ninterrupted; finished tracks are saved, re-run to resume")
        return
    print(f"done: {ok} ok, {err} errors in {time.time() - start:.0f}s")


def cmd_fit(args):
    p = _project(args)

    def progress(stage, done, total):
        print(f"  {stage} {done}" + (f"/{total}" if total else ""), end="\r", flush=True)

    t = time.time()
    emb = p.fit(view=args.view, name=args.name, n_components=args.components, n_states=args.states,
                per_track=args.per_track, progress=progress)
    evr = emb.explained_variance_ratio
    print(f"\nembedding '{args.name or args.view}': {len(emb.track_ids)} tracks, {emb.n_segments} segments, "
          f"{time.time() - t:.0f}s")
    print("explained variance: " + " ".join(f"{v:.1%}" for v in evr[:8]) +
          f" ... (first 3: {evr[:3].sum():.1%}, all {len(evr)}: {evr.sum():.1%})")


def cmd_status(args):
    p = _project(args)
    s = p.library.stats(p.cfg.key)
    print(f"data dir:   {p.data_dir}")
    print(f"config:     {p.cfg.key} (segmentation={p.cfg.segmentation})")
    print(f"tracks:     {s['tracks']}  analysed {s['ok']}, errors {s['error']}, pending {s['pending']}")
    print(f"embeddings: {', '.join(p.embeddings()) or '-'}")


def cmd_errors(args):
    p = _project(args)
    for path, err in p.library.errors(p.cfg.key):
        print(f"{path}\n    {err}")


def cmd_plot(args):
    from .viz import trajectories_3d

    p = _project(args)
    emb = p.load_embedding(args.embedding)
    ids = _resolve_tracks(p, args.tracks, emb)
    if not ids:
        sys.exit("no tracks to plot")
    labels = {tid: p.label(tid) for tid in ids}
    fig = trajectories_3d(emb, ids, labels, dims=tuple(args.dims), smooth=args.smooth,
                          color_by=args.color)
    out = Path(args.out)
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out.resolve()}")


def cmd_similar(args):
    from .analysis import PassageIndex

    p = _project(args)
    emb = p.load_embedding(args.embedding)
    ids = _resolve_tracks(p, [args.track], emb)
    if not ids:
        sys.exit("track not found")
    tid = ids[0]
    index = PassageIndex(emb)
    print(f"passages like {p.label(tid)} @ {args.time:.1f}s:")
    for m in index.query(tid, args.time, k=args.k, other_tracks_only=not args.same):
        print(f"  {m.distance:7.2f}  {int(m.time // 60)}:{m.time % 60:04.1f}  {p.label(m.track_id)}")


def cmd_gui(args):
    try:
        from .gui.app import run
    except ImportError as exc:
        sys.exit(f"GUI dependencies missing ({exc}); install with: pip install -e '.[gui]'")
    run(data_dir=args.data, segmentation=args.segmentation)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pex", description=__doc__)
    ap.add_argument("--data", help="data directory (default: $PITCHEXPLORER_DATA or ~/.local/share/pitchexplorer)")
    ap.add_argument("--segmentation", choices=["beats", "fixed"], default="beats",
                    help="segment grid; each choice has its own feature cache")
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("scan", help="add audio files/folders to the library")
    s.add_argument("paths", nargs="+")
    s.add_argument("--prune", action="store_true", help="forget tracks whose file disappeared")
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("extract", help="extract features for tracks that lack them")
    s.add_argument("-j", "--workers", type=int)
    s.add_argument("-n", "--limit", type=int, help="process at most N tracks")
    s.add_argument("--retry", action="store_true", help="retry tracks that failed before")
    s.set_defaults(func=cmd_extract)

    from .embedding.views import VIEWS

    s = sub.add_parser("fit", help="fit a shared space over all analysed tracks")
    s.add_argument("--view", choices=sorted(VIEWS), default="all")
    s.add_argument("--name", help="embedding name (default: the view name)")
    s.add_argument("--components", type=int, default=16)
    s.add_argument("--states", type=int, default=64, help="number of sound states (0 to skip)")
    s.add_argument("--per-track", type=int, default=300, help="segments sampled per track for fitting")
    s.set_defaults(func=cmd_fit)

    s = sub.add_parser("status", help="library and cache summary")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("errors", help="list tracks that failed extraction")
    s.set_defaults(func=cmd_errors)

    s = sub.add_parser("plot", help="write an interactive 3D trajectory plot (HTML)")
    s.add_argument("tracks", nargs="+", help="track ids or search text")
    s.add_argument("-e", "--embedding", default="all")
    s.add_argument("--dims", type=int, nargs=3, default=[0, 1, 2], metavar=("X", "Y", "Z"))
    s.add_argument("--smooth", type=int, default=8)
    s.add_argument("--color", choices=["track", "time", "state"], default="track")
    s.add_argument("-o", "--out", default="trajectories.html")
    s.set_defaults(func=cmd_plot)

    s = sub.add_parser("similar", help="find passages similar to a moment of a song")
    s.add_argument("track", help="track id or search text")
    s.add_argument("time", type=float, help="seconds into the track")
    s.add_argument("-e", "--embedding", default="all")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--same", action="store_true", help="also return passages from the same song")
    s.set_defaults(func=cmd_similar)

    s = sub.add_parser("gui", help="open the desktop explorer")
    s.set_defaults(func=cmd_gui)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
