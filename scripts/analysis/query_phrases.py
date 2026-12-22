from __future__ import annotations

import json
import re
from collections import Counter

from avcsr.data.queries import group_families, load_queries
from avcsr.paths import OUTPUTS

CONNECTIVES = (
    "at the same time as",
    "at the same time",
    "while",
    "because of that",
    "because",
    "and later",
    "afterward",
    "afterwards",
    "later",
    "after",
    "before",
    "then",
    "during",
    "when",
    "in this scene",
    "at some point",
    "and",
)
SPLIT_PATTERN = re.compile(r"\b(" + "|".join(CONNECTIVES) + r")\b|[;,]", re.IGNORECASE)


def fragments(query: str) -> list[str]:
    parts = (p.strip(" .,;").lower() for p in SPLIT_PATTERN.split(query) if p)
    return [p for p in parts if p and p not in CONNECTIVES]


def inventory(split: str) -> tuple[dict, Counter]:
    items = load_queries(split)
    per_query = [fragments(it.text) for it in items]
    counts = Counter(f for parts in per_query for f in parts)
    connectives = Counter(
        m.group(1).lower() for it in items for m in SPLIT_PATTERN.finditer(it.text) if m.group(1)
    )
    report = {
        "queries": len(items),
        "families": len(group_families(items)),
        "distinct_fragments": len(counts),
        "fragments_per_query": dict(sorted(Counter(map(len, per_query)).items())),
        "connectives": connectives.most_common(),
        "top_fragments": counts.most_common(60),
    }
    return report, counts


def main() -> None:
    out = OUTPUTS / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    report, counts = {}, {}
    for split in ("train", "val"):
        report[split], counts[split] = inventory(split)
        lines = (f"{n:5d}  {fragment}" for fragment, n in counts[split].most_common())
        (out / f"fragments.{split}.txt").write_text("\n".join(lines), encoding="utf-8")
        print(
            f"{split}: {report[split]['queries']} queries, "
            f"{report[split]['distinct_fragments']} distinct fragments"
        )
    unseen = [(f, n) for f, n in counts["val"].most_common() if f not in counts["train"]]
    print(f"val fragments unseen in train: {len(unseen)} of {len(counts['val'])} distinct")
    report["val_fragments_unseen_in_train"] = unseen
    (out / "fragments.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
