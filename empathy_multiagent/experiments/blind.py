"""Prepare independent absolute ratings. Only share the CSV, never the key."""

import argparse
import csv
import json
import random
from pathlib import Path

from analysis.evaluate import aligned, read_run
from analysis.ratings.io import CRITERIA


def blind(paths, folder, seed):
    rng = random.Random(seed)
    ids = [r["conv_id"] for r in read_run(paths[0])]
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Use distinct file stems")
    entries = []
    for path in paths:
        for r in aligned(read_run(path), ids):
            entries.append((path.stem, r))
    rng.shuffle(entries)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "private.json").exists():
        raise FileExistsError("Use a separate folder per rater")
    key = {}
    with (folder / "ratings.csv").open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["item", "context", "response", *CRITERIA])
        for number, (name, row) in enumerate(entries, 1):
            writer.writerow(
                [number, row["context"], row["generated_response"], *[""] * 4]
            )
            key[number] = [row["conv_id"], name]
    (folder / "private.json").write_text(json.dumps(key))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    blind(args.inputs, args.out, args.seed)
