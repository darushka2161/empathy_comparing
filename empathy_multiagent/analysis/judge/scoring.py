"""Blind, reference-based evaluation with four ratings in one completion."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
SYSTEM = (ROOT / "rubric.md").read_text(encoding="utf-8").strip()
TEMPLATE = (ROOT / "candidate.md").read_text(encoding="utf-8").strip()
FIELDS = ("Empathy", "Relevance", "Naturalness", "Helpfulness")
SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "integer", "enum": [1, 2, 3, 4, 5]} for k in FIELDS},
    "required": list(FIELDS),
    "additionalProperties": False,
}


def request(context, reference, response):
    """Exclude system identity, IDs and previous scores from the judge input."""
    if not all(x.strip() for x in (context, reference, response)):
        raise ValueError("Missing evaluation input")
    content = TEMPLATE.format(context=context, reference_response=reference, response=response)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 128,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "ratings", "strict": True, "schema": SCHEMA},
        },
    }


def parse(text):
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("Duplicate rating")
        return dict(pairs)

    scores = json.loads(text, object_pairs_hook=unique)
    if not isinstance(scores, dict) or set(scores) != set(FIELDS):
        raise ValueError("Expected exactly four ratings")
    if any(type(x) is not int or not 1 <= x <= 5 for x in scores.values()):
        raise ValueError("Expected integer ratings from 1 to 5")
    return {**scores, "Overall": sum(scores.values()) / len(FIELDS)}
