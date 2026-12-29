"""Agreement between two rating files. Independence cannot be inferred."""

import argparse
import json
from pathlib import Path
from statistics import mean, pvariance

from analysis.ratings.io import CRITERIA, load_pair


def quadratic_kappa(a, b):
    # Squared distance normalization cancels in observed / expected disagreement.
    expected = pvariance(a) + pvariance(b) + (mean(a) - mean(b)) ** 2
    if not expected:
        return None
    return 1 - mean((x - y) ** 2 for x, y in zip(a, b)) / expected


def compare(a, b):
    if a.keys() != b.keys() or any(a[k][0] != b[k][0] for k in a):
        raise ValueError(
            "The two files must describe identical item IDs, contexts and replies"
        )
    items = {}
    for key in a:
        items[key] = [(x + y) / 2 for x, y in zip(a[key][1], b[key][1])]
    metrics, kappas = {}, {}
    for j, criterion in enumerate(CRITERIA):
        values = [[file[k][1][j] for k in a] for file in (a, b)]
        kappas[criterion] = quadratic_kappa(*values)
    for name in sorted({k[1] for k in items}):
        rows = [v for k, v in items.items() if k[1] == name]
        metrics[name] = dict(zip(CRITERIA, map(mean, zip(*rows))), n=len(rows))
    return {
        "pairs": len(items),
        "contexts": len({k[0] for k in items}),
        "means": metrics,
        "quadratic_kappa": kappas,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", nargs="?", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(*load_pair(args.first, args.second)), indent=2))
