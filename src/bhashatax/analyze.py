"""Measure the token tax of a text, line by line and per script.

Two kinds of tax are reported, because they answer different questions:

* **Script tax** = tokens(text) / tokens(romanize(text)).
  How much extra you pay *because of the writing system*. This part is
  removable: you can send the romanized text instead. Needs no translation.
* **English tax** = tokens(text) / tokens(english_translation).
  How much more the same meaning costs than in English. Only available when you
  give a parallel English version (``--english`` or an ``en`` field).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .romanize import can_romanize, romanize
from .scripts import detect
from .tokenizers import Tokenizer, get_tokenizers


@dataclass
class Segment:
    """One line / record of input and its token counts per tokenizer."""

    text: str
    script: str
    english: str | None = None
    romanized: str | None = None
    tokens: dict[str, int] = field(default_factory=dict)
    roman_tokens: dict[str, int] = field(default_factory=dict)
    english_tokens: dict[str, int] = field(default_factory=dict)
    label: str | None = None  # e.g. a language name from the input file


@dataclass
class Row:
    """Totals for one group (a script, a language, or everything) under one tokenizer."""

    group: str
    tokenizer: str
    segments: int = 0
    chars: int = 0
    tokens: int = 0
    roman_tokens: int = 0  # only from segments that could be romanized
    native_tokens_romanizable: int = 0
    english_tokens: int = 0  # only from segments that have an English version
    native_tokens_with_english: int = 0

    @property
    def chars_per_token(self) -> float:
        return self.chars / self.tokens if self.tokens else 0.0

    @property
    def script_tax(self) -> float | None:
        if not self.roman_tokens:
            return None
        return self.native_tokens_romanizable / self.roman_tokens

    @property
    def english_tax(self) -> float | None:
        if not self.english_tokens:
            return None
        return self.native_tokens_with_english / self.english_tokens

    @property
    def romanize_saving(self) -> float | None:
        """Fraction of tokens saved by sending romanized text (0.3 = 30% fewer)."""
        if not self.roman_tokens or not self.native_tokens_romanizable:
            return None
        return 1 - self.roman_tokens / self.native_tokens_romanizable

    def to_dict(self) -> dict:
        return {
            "group": self.group, "tokenizer": self.tokenizer, "segments": self.segments,
            "chars": self.chars, "tokens": self.tokens,
            "chars_per_token": round(self.chars_per_token, 3),
            "romanized_tokens": self.roman_tokens or None,
            "script_tax": _r(self.script_tax), "romanize_saving": _r(self.romanize_saving),
            "english_tokens": self.english_tokens or None, "english_tax": _r(self.english_tax),
        }


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


@dataclass
class Report:
    segments: list[Segment]
    tokenizers: list[Tokenizer]
    group_by: str = "script"

    @property
    def tokenizer_labels(self) -> list[str]:
        return [t.label for t in self.tokenizers]

    def rows(self, group_by: str | None = None) -> list[Row]:
        """Totals per group and tokenizer, plus an ``ALL`` row per tokenizer.

        ``group_by`` is ``"script"`` (default) or ``"label"`` (e.g. language)."""
        group_by = group_by or self.group_by
        acc: dict[tuple[str, str], Row] = {}
        order: list[str] = []
        for seg in self.segments:
            g = (seg.label or seg.script) if group_by == "label" else seg.script
            if g not in order:
                order.append(g)
            for t in self.tokenizers:
                for key in (g, "ALL"):
                    row = acc.setdefault((key, t.label), Row(key, t.label))
                    row.segments += 1
                    row.chars += len(seg.text)
                    n = seg.tokens[t.label]
                    row.tokens += n
                    if t.label in seg.roman_tokens:
                        row.roman_tokens += seg.roman_tokens[t.label]
                        row.native_tokens_romanizable += n
                    if t.label in seg.english_tokens:
                        row.english_tokens += seg.english_tokens[t.label]
                        row.native_tokens_with_english += n
        out = []
        for t in self.tokenizers:
            for g in order + ["ALL"]:
                if (g, t.label) in acc:
                    out.append(acc[(g, t.label)])
        return out

    def total(self, tokenizer_label: str) -> Row:
        for r in self.rows():
            if r.group == "ALL" and r.tokenizer == tokenizer_label:
                return r
        raise KeyError(tokenizer_label)

    def cheapest(self, group_by: str | None = None) -> dict[str, str]:
        """For each group, the tokenizer that needs the fewest tokens."""
        best: dict[str, Row] = {}
        for r in self.rows(group_by):
            if r.group not in best or r.tokens < best[r.group].tokens:
                best[r.group] = r
        return {g: r.tokenizer for g, r in best.items()}

    def to_dict(self) -> dict:
        return {
            "tokenizers": self.tokenizer_labels,
            "rows": [r.to_dict() for r in self.rows()],
            "segments": [
                {"text": s.text, "script": s.script, "label": s.label, "tokens": s.tokens,
                 "romanized": s.romanized, "romanized_tokens": s.roman_tokens or None,
                 "english": s.english, "english_tokens": s.english_tokens or None}
                for s in self.segments
            ],
        }


def measure(
    texts: str | Iterable[str],
    tokenizers: str | Sequence[str] | Sequence[Tokenizer] | None = None,
    english: Iterable[str | None] | None = None,
    labels: Iterable[str | None] | None = None,
    romanize_text: bool = True,
) -> Report:
    """Count tokens for every text under every tokenizer.

    >>> r = measure("नमस्ते दुनिया", tokenizers=["gpt-5"])   # doctest: +SKIP
    >>> r.total(r.tokenizer_labels[0]).script_tax              # doctest: +SKIP
    1.67
    """
    if isinstance(texts, str):
        texts = [texts]
    texts = list(texts)
    toks = _resolve(tokenizers)
    eng = list(english) if english is not None else [None] * len(texts)
    labs = list(labels) if labels is not None else [None] * len(texts)
    if len(eng) != len(texts):
        raise ValueError(f"Got {len(texts)} texts but {len(eng)} English lines; they must match one-to-one.")
    if len(labs) != len(texts):
        raise ValueError("labels must match texts one-to-one.")

    segs: list[Segment] = []
    for text, en, lab in zip(texts, eng, labs, strict=True):
        mix = detect(text)
        seg = Segment(text=text, script=mix.dominant if mix.total else "None", english=en or None, label=lab)
        if romanize_text and can_romanize(text):
            seg.romanized = romanize(text)
        for t in toks:
            seg.tokens[t.label] = t.count(text)
            if seg.romanized is not None:
                seg.roman_tokens[t.label] = t.count(seg.romanized)
            if seg.english:
                seg.english_tokens[t.label] = t.count(seg.english)
        segs.append(seg)
    return Report(segs, toks, group_by="label" if any(labs) else "script")


def _resolve(tokenizers: str | Sequence[str] | Sequence[Tokenizer] | None) -> list[Tokenizer]:
    if tokenizers is None or isinstance(tokenizers, str):
        return get_tokenizers(tokenizers)
    out: list[Tokenizer] = []
    names: list[str] = []
    for t in tokenizers:
        if isinstance(t, str):
            names.append(t)
        else:
            out.append(t)
    return out + (get_tokenizers(names) if names else [])


def by_group(report: Report, group_by: str | None = None) -> dict[str, dict[str, Row]]:
    """``{group: {tokenizer_label: Row}}`` - convenient for tables."""
    table: dict[str, dict[str, Row]] = defaultdict(dict)
    for r in report.rows(group_by):
        table[r.group][r.tokenizer] = r
    return dict(table)
