"""Evaluate complete suites or existing runner JSONs. One invocation = one BH family."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from analysis.paired import bh, paired
from src.metrics import bert_values, compute_all_metrics

CONTRASTS = {
    "abcd": [("A", "B"), ("A", "C"), ("A", "D")],
    "components": [("A", x) for x in ("D", "no_planner", "no_selector")],
    "retrieval": [
        ("A", "B"),
        ("A", "C"),
        ("A", "D"),
        ("B", "C"),
        ("C", "D"),
        ("A", "retrieval_generator"),
    ],
    "length": [("empathy_mas_c", x) for x in ("empathy_zero_shot_short", "few_short")],
}


def read_run(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()]
    run = json.loads(path.read_text())
    if run.get("partial"):
        raise ValueError(f"Incomplete run {path}")
    return run["results"]


def aligned(rows, ids):
    indexed = {r["conv_id"]: r for r in rows}
    if not ids or len(rows) != len(indexed) or set(indexed) != set(ids):
        raise ValueError(
            "Missing or duplicate IDs; comparisons require identical samples"
        )
    result = [indexed[i] for i in ids]
    if any(r.get("error") or not r["generated_response"].strip() for r in result):
        raise ValueError("Failed or empty generation")
    return result


def summarize(rows, refs):
    texts = [r["generated_response"] for r in rows]
    metrics = compute_all_metrics(texts, refs, results=rows, skip_bertscore=True)
    lengths = [len(t.split()) for t in texts]
    metrics.update(n=len(rows), mean_words=mean(lengths), median_words=median(lengths))
    usages = [c.get("usage") for r in rows for c in r.get("calls", [])]
    if usages and all(usages):
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            metrics[k] = sum(v[k] for v in usages) / len(rows)
    return metrics


def evaluate(paths, destination, repeats, seed):
    if len(paths) == 1 and paths[0].is_dir():
        folder = paths[0]
        meta = json.loads((folder / "manifest.json").read_text())
        paths = [folder / (v + ".jsonl") for v in meta["variants"]]
    else:
        meta = {"suite": "custom", "ids": [r["conv_id"] for r in read_run(paths[0])]}
    ids = meta["ids"]
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Use unique file stems")
    runs = {p.stem: aligned(read_run(p), ids) for p in paths}
    first = next(iter(runs.values()))
    refs = [r["gold_response"] for r in first]
    groups = [r.get("dialogue_id", r["conv_id"]) for r in first]
    for rows in runs.values():
        if refs != [r["gold_response"] for r in rows] or groups != [
            r.get("dialogue_id", r["conv_id"]) for r in rows
        ]:
            raise ValueError("Mismatched references or dialogue groups")
    hypotheses = [r["generated_response"] for rows in runs.values() for r in rows]
    scores = bert_values(hypotheses, refs * len(runs))[2].tolist()
    summary, values, items = {}, {}, []
    for j, (name, rows) in enumerate(runs.items()):
        f = scores[j * len(ids) : (j + 1) * len(ids)]
        values[name] = [1000 * x for x in f]
        summary[name] = dict(summarize(rows, refs), BS_F_x1000=mean(values[name]))
        for r, score in zip(rows, f):
            items.append(
                {
                    "variant": name,
                    "conv_id": r["conv_id"],
                    "bert_f": score,
                    "words": len(r["generated_response"].split()),
                    "demo_lengths": r.get("demo_lengths", []),
                }
            )
    tests = []
    for a, b in CONTRASTS.get(meta["suite"], combinations(runs, 2)):
        delta = [x - y for x, y in zip(values[a], values[b])]
        tests.append(dict(left=a, right=b, **paired(delta, groups, repeats, seed)))
    for test, q in zip(tests, bh([t["p"] for t in tests])):
        test["p_bh"] = q
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "items.json").write_text(json.dumps(items))
    report = {
        "suite": meta["suite"],
        "model": meta.get("model"),
        "seed": seed,
        "repeats": repeats,
        "metrics": summary,
        "contrasts": tests,
    }
    (destination / "summary.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    evaluate(args.inputs, args.out, args.repeats, args.seed)
