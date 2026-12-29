"""Paired comparisons for the four Table 4 dimensions, grouped by backbone."""
import argparse
import csv
from collections import Counter
from itertools import combinations
from pathlib import Path

from analysis.judge.report import BACKBONES, SYSTEMS, summarize, write
from analysis.judge.scoring import FIELDS
from analysis.paired import bh, paired


def exact_p(deltas):
    """Count sign assignments for integer differences, omitting zero pairs."""
    counts = Counter({0: 1})
    for d in deltas:
        if d:
            counts = Counter({s + d: n for s, n in counts.items()}) + Counter(
                {s - d: n for s, n in counts.items()}
            )
    threshold = abs(sum(deltas))
    return sum(n for s, n in counts.items() if abs(s) >= threshold) / sum(counts.values())


def analyze(folder):
    summarize(folder)
    with (folder / "details.csv").open(encoding="utf-8-sig") as stream:
        rows = {(r["Model"], r["Architecture"], r["ID"]): r for r in csv.DictReader(stream)}
    ids = sorted({key[2] for key in rows})
    results = []
    for model in BACKBONES.values():
        family = []
        for field in FIELDS:
            for a, b in combinations(SYSTEMS.values(), 2):
                if b == "EmpathyMAS":
                    a, b = b, a
                diffs = [int(rows[model, a, uid][field]) - int(rows[model, b, uid][field]) for uid in ids]
                stats = paired(diffs, ids, repeats=10000, seed=42)
                lo, hi = stats["ci95"]
                family.append(dict(model=model, criterion=field, left=a, right=b,
                                   n=len(ids), delta=stats["delta"], low=lo, high=hi,
                                   p=exact_p(diffs)))
        for row, adj in zip(family, bh([r["p"] for r in family]), strict=True):
            row.update(p_BH=adj, significant=adj < 0.05)
        results.extend(family)
    write(folder / "table4_tests.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
