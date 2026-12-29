"""Score blinded ED responses with the local vLLM judge."""
import argparse
import json
from pathlib import Path

from openai import OpenAI

from analysis.judge.prepare import MODEL, prepare
from analysis.judge.report import read
from analysis.judge.scoring import parse
from src.config import JUDGE_MODEL


def run(folder, client):
    if (folder / "protocol.json").exists():
        raise ValueError("Use a fresh output folder for local inference")
    mapping, tasks = prepare(read(folder / "candidates.jsonl"))
    index = folder / "mapping.json"
    if index.exists() and json.loads(index.read_text()) != mapping:
        raise ValueError("Inputs or settings changed. Use a fresh folder.")
    index.write_text(json.dumps(mapping), encoding="utf-8")
    output = folder / "ratings.jsonl"
    done = set()
    for row in read(output) if output.exists() else []:
        key = row["key"]
        if key not in tasks or key in done or row["model"] != MODEL or row["finish"] != "stop":
            raise ValueError("Incompatible checkpoint")
        parse(row["text"])
        done.add(key)
    with output.open("a", encoding="utf-8") as out:
        for key, body in tasks.items():
            if key in done:
                continue
            result = client.chat.completions.create(
                **body, extra_body={"chat_template_kwargs": {"thinking": False}}
            )
            choice = result.choices[0]
            text = choice.message.content
            if result.model != MODEL or choice.finish_reason != "stop":
                raise ValueError("Unexpected checkpoint or incomplete response")
            parse(text)
            print(json.dumps(dict(key=key, model=result.model, finish="stop", text=text)),
                  file=out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    with OpenAI(base_url=JUDGE_MODEL["base_url"], api_key="EMPTY", max_retries=0) as client:
        run(folder, client)
