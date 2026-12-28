"""List within-context rank reversals on the same outputs for qualitative review."""

import argparse
import json
from itertools import combinations
from pathlib import Path

from analysis.evaluate import read_run


def reversals(items, ratings, runs):
    seen = set()
    for item in items:
        key = item["conv_id"], item["variant"]
        row = runs[key]
        if key in seen or key not in ratings:
            raise ValueError(f"Missing rating or duplicate score for {key}")
        seen.add(key)
        row["scores"] = {"bert_f": item["bert_f"], **ratings[key]}
    grouped = {}
    for key in sorted(seen):
        grouped.setdefault(key[0], []).append(key)
    for uid, keys in grouped.items():
        for a, b in combinations(keys, 2):
            left, right = runs[a], runs[b]
            for field in ("context", "gold_response"):
                if left[field] != right[field]:
                    raise ValueError("Mismatched context or reference")
            delta = {k: v - right["scores"][k] for k, v in left["scores"].items()}
            if min(delta.values()) < 0 < max(delta.values()):
                yield {
                    "conv_id": uid,
                    "context": left["context"],
                    "reference": left["gold_response"],
                    "candidates": {
                        k[1]: {
                            "text": runs[k]["generated_response"],
                            "scores": runs[k]["scores"],
                        }
                        for k in (a, b)
                    },
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items", type=Path)
    p.add_argument(
        "ratings",
        type=Path,
        help="JSON rows with conv_id, variant and judge or human empathy",
    )
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    scores = {}
    runs = {(r["conv_id"], path.stem): r for path in args.runs for r in read_run(path)}
    for row in json.loads(args.ratings.read_text()):
        key = row["conv_id"], row["variant"]
        if (
            row["generated_response"] != runs[key]["generated_response"]
            or key in scores
        ):
            raise ValueError(f"Unmatched or duplicate rating: {key}")
        scores[key] = {k: float(row[k]) for k in ("judge", "human") if k in row}
        if not scores[key]:
            raise ValueError("Missing empathy score")
    for record in reversals(json.loads(args.items.read_text()), scores, runs):
        print(json.dumps(record, ensure_ascii=False))
