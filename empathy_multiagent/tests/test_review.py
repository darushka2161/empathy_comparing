import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from analysis.evaluate import evaluate
from analysis.paired import bh, paired
from analysis.ratings.report import compare
from experiments.blind import blind
from experiments.suites import SUITES, Conditions
from src.esconv import instances


class MockLLM:
    def __init__(self):
        self.prompts = []

    async def generate_json(self, system, user, **kwargs):
        self.prompts.append(system)
        return {"emotion": "sad", "selected": "B", "response": "edited"}

    async def generate(self, system, user, **kwargs):
        self.prompts.append(system)
        return "comfort" if "HEARD" in system else "question"


class MockIndex:
    def __init__(self):
        self.emotion_indices = {}
        for emotion, scores in [("sad", [0.9, 0.8]), ("happy", [0.5, 0.2])]:
            self.emotion_indices[emotion] = (
                None,
                [
                    {
                        "context": "text",
                        "emotion": emotion,
                        "gold_response": "demo " * (i + 1),
                        "similarity": s,
                    }
                    for i, s in enumerate(scores)
                ],
            )

    def encode_query(self, context):
        return context

    def search_shard(self, context, emotion, top_k):
        return self.emotion_indices[emotion][1][:top_k]

    retrieve = search_shard


class Tests(unittest.IsolatedAsyncioTestCase):
    async def test_conditions(self):
        item = {"context": "test", "conv_id": "id"}
        names = tuple(dict.fromkeys(SUITES["retrieval"] + SUITES["components"]))
        conditions = Conditions(names, MockIndex(), 2, 42)
        anchors = {}
        for name, fn in conditions.functions(item, {}, anchors):
            llm = MockLLM()
            result = await fn("test", llm)
            self.assertEqual(len(llm.prompts), result["llm_calls"])
            self.assertEqual(
                result["llm_calls"],
                {"no_selector": 4, "no_planner": 4, "retrieval_generator": 1}.get(
                    name, 5
                ),
            )
            demos = result["retrieved_examples"]
            lengths = [len(d["gold_response"].split()) for d in demos]
            if name == "A":
                anchors["id"] = lengths
            if name == "B":
                self.assertEqual([x["emotion"] for x in demos], ["sad", "sad"])
            if name == "C":
                self.assertEqual(lengths, anchors["id"])
            if name == "D":
                self.assertEqual(demos, [])
                self.assertNotIn("example", " ".join(llm.prompts).lower())
            if name == "no_selector":
                self.assertEqual(result["response"], "comfort")
                self.assertEqual(result["response_explore"], "question")
            elif name == "no_planner":
                self.assertNotIn("PLAN:", llm.prompts[1])
                self.assertIn("demo", llm.prompts[1])
            elif name == "A":
                self.assertEqual(result["response"], "edited")

    def test_esconv(self):
        turns = [
            {"speaker": s, "text": str(i)}
            for i, s in enumerate(["sys", "usr", "sys", "sys"])
        ]
        rows = list(instances([{"text": json.dumps({"dialog": turns})}]))
        self.assertEqual(
            [r["conv_id"] for r in rows], ["esconv_test_0_1", "esconv_test_0_2"]
        )
        self.assertEqual(rows[0]["context"], "Listener: 0\nSpeaker: 1")
        self.assertEqual(rows[1]["gold_response"], "3")

    def test_paired(self):
        np.testing.assert_allclose(bh([0.04, 0.001, 0.02]), [0.04, 0.003, 0.03])
        result = paired([1.0, 1.0, 1.0], ["a", "a", "b"], 50)
        self.assertEqual(result["ci95"], [1.0, 1.0])
        self.assertEqual(result["clusters"], 2)
        self.assertEqual(paired([0, 0], [1, 2], 100)["p"], 1)

    def test_ratings(self):
        a = {("1", "A"): (("c", "r"), [3] * 4)}
        b = {("1", "A"): (("c", "r"), [4] * 4)}
        self.assertEqual(compare(a, b)["means"]["A"]["empathy"], 3.5)
        with self.assertRaises(ValueError):
            compare(a, {})

    def test_pipeline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "a.jsonl", root / "b.jsonl"]
            rows = [
                {
                    "conv_id": str(i),
                    "gold_response": "gold",
                    "context": "context",
                    "generated_response": "reply",
                    "llm_calls": 1,
                }
                for i in range(3)
            ]
            for path in paths:
                path.write_text("\n".join(map(json.dumps, rows)))
                rows.reverse()
            blind(paths, root / "blind", 42)
            self.assertEqual(
                len(json.loads((root / "blind/private.json").read_text())), 6
            )
            with patch(
                "analysis.evaluate.bert_values",
                return_value=(0, 0, np.array([0.9] * 3 + [0.8] * 3)),
            ):
                result = evaluate(paths, root, 100, 42)
            self.assertAlmostEqual(result["contrasts"][0]["delta"], 100)
            paths[1].write_text(json.dumps(rows[0]))
            with self.assertRaises(ValueError):
                evaluate(paths, root, 100, 42)
