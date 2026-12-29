"""Build randomized blind requests and retain their private mapping locally."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from analysis.judge.scoring import request
from src.config import JUDGE_MODEL

MODEL = JUDGE_MODEL["model"]


def prepare(rows, seed=42, *, model=MODEL, options=None):
    mapping, tasks = [], {}
    seen = set()
    for row in rows:
        identity = {field: row[field] for field in ("model", "variant", "conv_id")}
        key = tuple(identity.values())
        if key in seen:
            raise ValueError(f"Duplicate candidate ID {key}")
        seen.add(key)
        payload = request(row["context"], row["gold_response"], row["generated_response"])
        payload.update(model=model, **(options or {}))
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        mapping.append(dict(key=key, **identity))
        tasks[key] = payload
    order = list(tasks)
    random.Random(seed).shuffle(order)
    return mapping, {key: tasks[key] for key in order}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if (folder / "protocol.json").exists() or (folder / "ratings.jsonl").exists():
        parser.error("Use a fresh folder to prepare a new run")
    with (folder / "candidates.jsonl").open(encoding="utf-8") as stream:
        mapping, tasks = prepare(map(json.loads, stream))
    (folder / "mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
    with (folder / "requests.jsonl").open("w", encoding="utf-8") as out:
        for key, payload in tasks.items():
            print(json.dumps({"key": key, "body": payload}, ensure_ascii=False), file=out)
