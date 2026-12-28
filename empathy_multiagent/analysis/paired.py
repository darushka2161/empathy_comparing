"""Paired inference on item-weighted differences, optionally clustered by dialogue."""

from collections import defaultdict

import numpy as np


def bh(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = p[order] * len(p) / np.arange(1, len(p) + 1)
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return result.tolist()


def paired(deltas, clusters, repeats=10000, seed=42):
    groups = defaultdict(list)
    for value, key in zip(deltas, clusters, strict=True):
        groups[key].append(value)
    n = len(groups)
    if n < 2 or repeats < 1:
        raise ValueError(
            "Need at least two independent clusters and a positive repeat count"
        )
    totals = np.array([sum(v) for v in groups.values()], dtype=float)
    sizes = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    boots, extreme = [], 0
    for start in range(0, repeats, 128):
        shape = (min(128, repeats - start), n)
        ids = rng.integers(n, size=shape)
        boots.extend(totals[ids].sum(axis=1) / sizes[ids].sum(axis=1))
        signs = 2 * rng.integers(2, size=shape) - 1
        extreme += int(
            (abs((signs * totals).sum(axis=1)) >= abs(totals.sum()) - 1e-12).sum()
        )
    return {
        "n": len(deltas),
        "clusters": n,
        "delta": float(np.mean(deltas)),
        "ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
        "p": (extreme + 1) / (repeats + 1),
    }
