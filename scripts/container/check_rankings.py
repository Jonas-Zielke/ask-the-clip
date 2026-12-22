from __future__ import annotations

import sys
from pathlib import Path

from avcsr.jsonl import read_jsonl


def main() -> int:
    rows = read_jsonl(Path(sys.argv[1]))
    empty = sum(not r["video_ids"] for r in rows)
    print(f"{len(rows)} queries, {empty} with empty ranking")
    return 1 if empty else 0


if __name__ == "__main__":
    raise SystemExit(main())
