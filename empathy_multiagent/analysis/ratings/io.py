"""Private Excel workbooks or blinded CSV exports. Never write response text."""

import csv
import json

CRITERIA = ("empathy", "relevance", "naturalness", "helpfulness")


def read(path):
    if path.suffix == ".xlsx":
        import openpyxl

        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for row in book["esconv_review"].iter_rows(min_row=2, values_only=True):
                if any(row):
                    yield (row[0], row[3]), (row[1], row[4], row[2]), row[5:9]
        finally:
            book.close()
    else:
        key = json.loads(path.with_name("private.json").read_text())
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                yield (
                    tuple(key[r["item"]]),
                    (r["context"], r["response"]),
                    [r[k] for k in CRITERIA],
                )


def load(path):
    rows = {}
    for key, texts, raw in read(path):
        values = tuple(map(float, raw))
        if key in rows or len(values) != 4 or any(x not in range(1, 6) for x in values):
            raise ValueError(f"Duplicate item or invalid rating: {key}")
        rows[key] = (texts, values)
    if not rows:
        raise ValueError("No ratings")
    return rows
