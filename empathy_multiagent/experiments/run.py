"""Run one paper suite, checkpointing each completed response locally."""

import argparse
import asyncio
import json
import random
from pathlib import Path

from experiments.suites import SUITES, Conditions
from src.config import MODEL_REGISTRY


def select_items(items, ids, limit, seed):
    by_id = {x["conv_id"]: x for x in items}
    if ids:
        selected = json.loads(ids.read_text())
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Expected a nonempty JSON list of unique IDs")
        return [by_id[i] for i in selected]
    return random.Random(seed).sample(items, limit) if limit else items


async def run(args, *, client_factory=None, backend=None, stop_after=None, workers=1):
    from run_experiment import (
        ARCHITECTURES,
        SELECTOR_VERSION,
        VALIDATION_TOP_K,
        LLMFactory,
        get_retriever,
        prepare_examples,
        run_single,
    )
    from src.esconv import load_esconv

    names = SUITES[args.suite]
    transfer = args.suite == "transfer"
    items = load_esconv() if transfer else prepare_examples("test")
    limit = args.limit
    if limit is None and args.suite in ("components", "retrieval", "abcd"):
        limit = 100
    items = select_items(items, args.ids, limit, args.seed)
    k = VALIDATION_TOP_K[args.model]
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": "esconv" if transfer else "ed",
        "model": args.model,
        "checkpoint": MODEL_REGISTRY[args.model]["model"],
        "suite": args.suite,
        "variants": names,
        "seed": args.seed,
        "top_k": k,
        "selector": SELECTOR_VERSION,
        "ids": [x["conv_id"] for x in items],
    }
    if backend:
        metadata.update(backend)
    manifest = folder / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(
        json.dumps(metadata)
    ):
        raise ValueError("Different run in output directory. Choose a new --out.")
    manifest.write_text(json.dumps(metadata, indent=2))
    print(folder, len(items), names)
    if args.prepare_only:
        return

    llm = (client_factory or LLMFactory)(args.model)
    llm.trace = []
    conditions = Conditions(
        names,
        get_retriever(),
        k,
        args.seed,
        prepare_examples("train") if "few_short" in names else None,
    )
    paths = {name: folder / (name + ".jsonl") for name in names}
    done, anchors = set(), {}
    for name, path in paths.items():
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                done.add((row["conv_id"], name))
                if name == "A":
                    anchors[row["conv_id"]] = row["demo_lengths"]
    if "empathy_few_shot" in names:
        # Resume at the same point in the seeded sampler as an uninterrupted run.
        from architectures.empathy_few_shot import get_sampler

        sampler = get_sampler()
        sampler.rng.seed(42)
    async def process(item, llm):
        uid = item["conv_id"]
        for name, fn in conditions.functions(item, ARCHITECTURES, anchors):
            if (uid, name) in done:
                if name == "empathy_few_shot":
                    sampler.sample()
                continue
            if hasattr(llm, "begin_response"):
                llm.begin_response(uid, name)
            llm.trace.clear()
            row = await run_single(item, fn, llm)
            if not row["generated_response"].strip():
                raise ValueError(f"Empty generation for {uid}/{name}")
            demos = row["intermediate"].get("retrieved_examples", [])
            lengths = [len(d["gold_response"].split()) for d in demos]
            if name in ("A", "B", "C") and len(lengths) != k:
                raise ValueError(f"Expected {k} demonstrations for {uid}/{name}")
            if name == "C" and lengths != anchors[uid]:
                raise ValueError(f"Unmatched demonstrations for {uid}")
            if name == "A":
                anchors[uid] = lengths
            row.update(
                context=item["context"],
                dialogue_id=item.get("dialogue_id", uid),
                demo_lengths=lengths,
                variant=name,
                calls=llm.trace,
            )
            with paths[name].open("a") as out:
                print(json.dumps(row, ensure_ascii=False), file=out)
            done.add((uid, name))
            print(f"{len(done)}/{len(items)*len(names)} {uid} {name}", flush=True)

    pending = iter(items[:stop_after])

    async def worker(client):
        client.trace = []
        try:
            for item in pending:
                await process(item, client)
        finally:
            if hasattr(client, "aclose"):
                await client.aclose()

    if workers > 1 and (args.suite not in ("abcd","retrieval") or not client_factory):
        raise ValueError("Parallel execution requires a retrieval suite and separate clients")
    clients = [llm] + [client_factory(args.model) for _ in range(workers - 1)]
    await asyncio.gather(*(worker(c) for c in clients))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--model", required=True, choices=MODEL_REGISTRY)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--limit", type=int)
    sample.add_argument("--ids", type=Path, help="JSON array of test example IDs")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    asyncio.run(run(args))
