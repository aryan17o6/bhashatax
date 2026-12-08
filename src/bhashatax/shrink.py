"""Make Indic text cheaper to send to an LLM, and measure exactly how much cheaper.

Steps, from safest to most aggressive:

1. ``clean``      - Unicode NFC, drop invisible junk (zero-width space, BOM, soft
                    hyphen), collapse runs of spaces and blank lines. Meaning is
                    unchanged. Zero-width joiner / non-joiner are *kept*, because
                    they change how some Indic words are written.
2. ``punct``      - Indic danda (। ॥) and curly quotes become ASCII . and ".
3. ``romanize``   - Write Brahmic-script text in Latin letters ("Hinglish style").
                    By default this is done *per line, only where it actually
                    saves tokens* on your main tokenizer: on GPT-5's o200k
                    vocabulary, romanized Hindi is usually MORE expensive than
                    Devanagari, while Odia or Punjabi get much cheaper. Pass
                    ``romanize="always"`` to force it. Models understand romanized
                    text a little less well, so test answer quality before shipping.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

from .romanize import romanize
from .tokenizers import Tokenizer, get_tokenizers

STEPS = ("clean", "punct", "romanize")
SAFE_STEPS = ("clean", "punct")

_INVISIBLE = dict.fromkeys(map(ord, "​﻿­⁠᠎"), None)
_PUNCT = str.maketrans({
    "।": ".", "॥": ".", "“": '"', "”": '"', "‘": "'", "’": "'",
    "–": "-", "—": "-", "…": "...", " ": " ",
})
_SPACES = re.compile(r"[ \t  -   　]+")
_BLANKS = re.compile(r"\n{3,}")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANKS.sub("\n\n", text).strip()


def punct(text: str) -> str:
    # danda directly after a word gets no extra space; ". " stays tidy
    return re.sub(r"\s+\.", ".", text.translate(_PUNCT))


_FUNCS = {"clean": clean, "punct": punct, "romanize": romanize}


@dataclass
class ShrinkResult:
    original: str
    text: str
    steps: tuple[str, ...]
    before: dict[str, int] = field(default_factory=dict)
    after: dict[str, int] = field(default_factory=dict)

    def saving(self, tokenizer_label: str) -> float:
        b = self.before.get(tokenizer_label, 0)
        return 1 - self.after.get(tokenizer_label, 0) / b if b else 0.0

    def to_dict(self) -> dict:
        return {
            "steps": list(self.steps), "text": self.text,
            "tokens_before": self.before, "tokens_after": self.after,
            "saving": {k: round(self.saving(k), 4) for k in self.before},
        }


def shrink(
    text: str,
    steps: Sequence[str] = SAFE_STEPS,
    tokenizers: str | Sequence[str] | Sequence[Tokenizer] | None = None,
    romanize_mode: str = "auto",
) -> ShrinkResult:
    """Apply ``steps`` in order and count tokens before and after.

    ``romanize_mode`` is ``"auto"`` (romanize a line only if that saves tokens on
    the first tokenizer) or ``"always"``."""
    if romanize_mode not in {"auto", "always"}:
        raise ValueError("romanize_mode must be 'auto' or 'always'.")
    unknown = [s for s in steps if s not in _FUNCS]
    if unknown:
        raise ValueError(f"Unknown shrink step(s): {', '.join(unknown)}. Choose from {', '.join(STEPS)}.")
    if tokenizers is None or isinstance(tokenizers, str):
        toks = get_tokenizers(tokenizers)
    else:
        toks = [t if not isinstance(t, str) else get_tokenizers([t])[0] for t in tokenizers]
    out = text
    for s in STEPS:  # fixed order regardless of how the caller listed them
        if s not in steps:
            continue
        if s == "romanize" and romanize_mode == "auto":
            out = _romanize_where_cheaper(out, toks[0])
        else:
            out = _FUNCS[s](out)
    res = ShrinkResult(original=text, text=out, steps=tuple(s for s in STEPS if s in steps))
    for t in toks:
        res.before[t.label] = t.count(text)
        res.after[t.label] = t.count(out)
    return res


def _romanize_where_cheaper(text: str, tok: Tokenizer) -> str:
    lines = []
    for line in text.split("\n"):
        rom = romanize(line)
        lines.append(rom if rom != line and tok.count(rom) < tok.count(line) else line)
    return "\n".join(lines)
