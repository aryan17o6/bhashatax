"""Read text from the places people keep it: a string, stdin, .txt, .jsonl, .csv."""

from __future__ import annotations

import csv
import io
import json
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path


@dataclass
class Batch:
    texts: list[str]
    english: list[str | None] | None = None
    labels: list[str | None] | None = None
    source: str = "text"


def load_samples() -> Batch:
    """The bundled parallel corpus: 5 everyday sentences in 11 Indian languages + English."""
    raw = resources.files("bhashatax").joinpath("data/samples.jsonl").read_text("utf-8")
    return _from_jsonl(raw, "text", "en", "language", source="built-in sample corpus")


def read(
    arg: str | None,
    field: str = "text",
    english_field: str | None = "en",
    label_field: str | None = None,
    english_file: str | None = None,
) -> Batch:
    """Turn a CLI argument into texts.

    * ``None`` or ``-``: read stdin (one text per line).
    * An existing path: ``.jsonl``/``.ndjson`` (``field``), ``.csv``/``.tsv`` (column
      ``field``), anything else is read as plain text, one text per non-empty line.
    * Anything else: the argument itself is the text.
    """
    if arg is None or arg == "-":
        batch = _from_lines(sys.stdin.read(), source="stdin")
    else:
        p = Path(arg)
        if p.is_file():
            raw = p.read_text("utf-8-sig")
            suffix = p.suffix.lower()
            if suffix in {".jsonl", ".ndjson"}:
                batch = _from_jsonl(raw, field, english_field, label_field, source=p.name)
            elif suffix in {".csv", ".tsv"}:
                batch = _from_csv(raw, field, english_field, label_field, "\t" if suffix == ".tsv" else ",", p.name)
            else:
                batch = _from_lines(raw, source=p.name)
        else:
            batch = Batch([arg], source="text")
    if english_file:
        eng = [ln for ln in Path(english_file).read_text("utf-8-sig").splitlines() if ln.strip()]
        if len(eng) != len(batch.texts):
            raise ValueError(
                f"{english_file} has {len(eng)} non-empty lines but the input has {len(batch.texts)}; "
                "the English file must be a line-by-line translation."
            )
        batch.english = list(eng)
    return batch


def _from_lines(raw: str, source: str) -> Batch:
    return Batch([ln for ln in (s.strip() for s in raw.splitlines()) if ln], source=source)


def _from_jsonl(raw: str, field: str, english_field: str | None, label_field: str | None, source: str) -> Batch:
    texts: list[str] = []
    eng: list[str | None] = []
    labels: list[str | None] = []
    for n, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{source}: line {n} is not valid JSON ({e.msg}).") from e
        if field not in obj:
            raise ValueError(f"{source}: line {n} has no '{field}' field (use --field to pick another).")
        texts.append(str(obj[field]))
        eng.append(str(obj[english_field]) if english_field and obj.get(english_field) else None)
        labels.append(str(obj[label_field]) if label_field and obj.get(label_field) else None)
    return Batch(texts, eng if any(eng) else None, labels if any(labels) else None, source)


def _from_csv(raw: str, field: str, english_field: str | None, label_field: str | None,
              delimiter: str, source: str) -> Batch:
    reader = csv.DictReader(io.StringIO(raw), delimiter=delimiter)
    if reader.fieldnames is None or field not in reader.fieldnames:
        raise ValueError(f"{source}: no '{field}' column (columns: {reader.fieldnames}). Use --field.")
    texts, eng, labels = [], [], []
    for row in reader:
        if not (row.get(field) or "").strip():
            continue
        texts.append(row[field])
        eng.append(row.get(english_field) or None if english_field else None)
        labels.append(row.get(label_field) or None if label_field else None)
    return Batch(texts, eng if any(eng) else None, labels if any(labels) else None, source)
