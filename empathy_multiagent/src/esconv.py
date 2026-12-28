"""One instance per supporter reply with at least one preceding turn."""

import json


def instances(dialogues):
    roles = {"usr": "Speaker", "sys": "Listener"}
    for index, row in enumerate(dialogues):
        turns = json.loads(row["text"])["dialog"]
        history = []
        target = 0
        for turn in turns:
            role, text = roles[turn["speaker"]], turn["text"]
            if role == "Listener" and history:
                target += 1
                yield {
                    "conv_id": f"esconv_test_{index}_{target}",
                    "dialogue_id": f"esconv_test_{index}",
                    "emotion": None,
                    "context": "\n".join(history),
                    "gold_response": text,
                }
            history.append(f"{role}: {text}")


def load_esconv():
    from datasets import load_dataset

    return list(instances(load_dataset("thu-coai/esconv", split="test")))
