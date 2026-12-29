"""Private Excel workbooks or blinded CSV exports. Never write response text."""

import csv
import json

CRITERIA = ("empathy", "relevance", "naturalness", "helpfulness")


def read(path, sheet="esconv_review"):
    if path.suffix == ".xlsx":
        import openpyxl

        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for row in book[sheet].iter_rows(min_row=2, max_col=9, values_only=True):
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


def load(path, sheet="esconv_review"):
    rows = {}
    for key, texts, raw in read(path, sheet):
        values = tuple(map(float, raw))
        if key in rows or len(values) != 4 or any(x not in range(1, 6) for x in values):
            raise ValueError(f"Duplicate item or invalid rating: {key}")
        rows[key] = (texts, values)
    if not rows:
        raise ValueError("No ratings")
    return rows

def load_pair(first, second=None):
    """Read two separate exports or the combined ESConv pilot workbook."""
    if second is not None:
        return load(first), load(second)
    if first.suffix != ".xlsx":
        raise ValueError("Provide two files or the combined XLSX workbook")
    labels = dict(zip("ABCDEFG", (
        "TRACE", "InsideOut", "EmpathyMAS", "Zero-shot",
        "EmpathyRAG", "Few-shot", "EmpathyChain",
    )))
    pair = []
    for sheet in ("Annotator 1", "Annotator 2"):
        rows = load(first, sheet)
        pair.append({(uid, labels[code]): row for (uid, code), row in rows.items()})
    return tuple(pair)
