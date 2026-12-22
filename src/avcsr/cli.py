from __future__ import annotations

import argparse
import sys


def _make_splits() -> int:
    from avcsr.data.splits import write_folds

    data = write_folds()
    print(f"wrote folds: {[len(f) for f in data['folds']]} clips of {data['n_clips']}")
    return 0


def _stats() -> int:
    from avcsr.data.cascade_corpus import load_corpus
    from avcsr.data.queries import group_families, load_queries

    print(f"clips: {len(load_corpus())}")
    for split in ("train", "val"):
        items = load_queries(split)
        families = group_families(items)
        print(
            f"{split}: {len(items)} queries, {len(families)} families, first id {items[0].query_id}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="avcsr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-videos", help="stream front-camera mp4s from PAI-AV", add_help=False)
    sub.add_parser("make-splits", help="freeze the 3x500-clip holdout folds")
    sub.add_parser("stats", help="corpus / query statistics")
    args, rest = ap.parse_known_args(argv)

    if args.cmd == "fetch-videos":
        from avcsr.data.pai_av_fetch import main as fetch_main

        return fetch_main(rest)
    return _make_splits() if args.cmd == "make-splits" else _stats()


if __name__ == "__main__":
    raise SystemExit(main())
