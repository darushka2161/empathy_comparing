"""Private qualitative review of the two ESConv pilot sheets."""

import argparse
import json
from pathlib import Path

from analysis.disagreements import reversals
from analysis.ratings.io import load_pair
from analysis.ratings.report import compare
from src.esconv import load_esconv
from src.metrics import bert_values


def review(first, second, output):
    a, b = load_pair(first, second)
    report = compare(a, b)
    dataset = {r["conv_id"]: r for r in load_esconv()}
    runs, ratings = {}, {}
    for key, ((context, text, reference), values) in a.items():
        row = dataset[key[0]]
        if (
            row["context"].strip() != context.strip()
            or row["gold_response"].strip() != reference.strip()
        ):
            raise ValueError(f"Different ESConv context for {key}")
        runs[key] = dict(row, generated_response=text)
        ratings[key] = {"pilot": (values[0] + b[key][1][0]) / 2}
    f = bert_values(
        [r["generated_response"] for r in runs.values()],
        [r["gold_response"] for r in runs.values()],
    )[2].tolist()
    items = [
        {"conv_id": i, "variant": v, "bert_f": score} for (i, v), score in zip(runs, f)
    ]
    cases = list(reversals(items, ratings, runs))
    report["rank_reversals"] = len(cases)
    report["contexts_with_reversals"] = len({c["conv_id"] for c in cases})
    output.mkdir(parents=True, exist_ok=True)
    (output / "reversals.json").write_text(json.dumps(cases, indent=2))
    (output / "agreement.json").write_text(json.dumps(report, indent=2))
    print(
        report["rank_reversals"],
        "reversals in",
        report["contexts_with_reversals"],
        "contexts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", nargs="?", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    review(args.first, args.second, args.out)
