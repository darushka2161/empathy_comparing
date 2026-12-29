"""Validate the paired sample and aggregate blind evaluations for Table 4."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from analysis.judge.prepare import MODEL, prepare
from analysis.judge.scoring import FIELDS, parse

SYSTEMS = {
    "empathy_chain": "EmpathyChain",
    "empathy_few_shot": "Few-shot",
    "empathy_mas_c": "EmpathyMAS",
    "empathy_rag": "EmpathyRAG",
    "empathy_zero_shot": "Zero-shot",
}
BACKBONES = {"llama": "LLaMA-3.1-8B", "mistral": "Mistral-24B", "qwen": "Qwen3-32B"}
METRICS = (*FIELDS, "Overall")


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder):
    candidates = read(folder / "candidates.jsonl")
    mapping = json.loads((folder / "mapping.json").read_text())
    # Archived runs retain the exact model and options used to hash their inputs.
    protocol = folder / "protocol.json"
    settings = json.loads(protocol.read_text(encoding="utf-8")) if protocol.exists() else {}
    expected, tasks = prepare(candidates, **settings)
    if mapping != expected:
        raise ValueError("Candidate text or evaluation protocol changed")
    scores = {}
    judges = set()
    for item in read(folder / "ratings.jsonl"):
        if item["key"] in scores or item["finish"] != "stop":
            raise ValueError("Duplicate or incomplete judge output")
        judges.add(item["model"])
        scores[item["key"]] = parse(item["text"])
    if judges != {settings.get("model", MODEL)} or scores.keys() != tasks.keys():
        raise ValueError("Unexpected model or missing or extra ratings")
    contexts, groups, details = {}, defaultdict(set), []
    for row, link in zip(candidates, mapping, strict=True):
        if any(row[k] != link[k] for k in ("conv_id", "variant", "model")):
            raise ValueError("Mismatched assignment")
        uid = row["conv_id"]
        source = row["context"], row["gold_response"]
        if contexts.setdefault(uid, source) != source:
            raise ValueError("Mismatched context or reference")
        model, system = BACKBONES[row["model"]], SYSTEMS[row["variant"]]
        group = groups[model, system]
        if uid in group:
            raise ValueError("Duplicate dialogue within a system")
        group.add(uid)
        details.append(dict(Model=model, Architecture=system, ID=uid,
                            **scores[link["key"]], Context=source[0], Reference=source[1],
                            Response=row["generated_response"], Key=link["key"]))
    if len(groups) != 15 or len(contexts) != 100 or any(g != set(contexts) for g in groups.values()):
        raise ValueError("Expected all 15 systems on the same 100 dialogues")
    summary = []
    for model in BACKBONES.values():
        for system in SYSTEMS.values():
            rows = [r for r in details if (r["Model"], r["Architecture"]) == (model, system)]
            values = {k: mean(r[k] for r in rows) for k in METRICS}
            summary.append(dict(Model=model, Architecture=system, N=len(rows), **values))
    write(folder / "table4.csv", summary)
    write(folder / "details.csv", details)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    for result in summarize(parser.parse_args().folder):
        print(result)
