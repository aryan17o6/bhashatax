"""Detect which writing system (script) a piece of text is written in.

Pure standard library. We look at Unicode code-point ranges, so this works
offline and in microseconds. We report *scripts*, not languages: Devanagari is
used by Hindi, Marathi, Nepali, Sanskrit, Konkani, Maithili, Bodo and Dogri, and
there is no reliable way to tell them apart from a short string without a model.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

# (name, first code point, last code point, languages that commonly use it)
SCRIPT_RANGES: list[tuple[str, int, int, str]] = [
    ("Devanagari", 0x0900, 0x097F, "Hindi, Marathi, Nepali, Sanskrit, Konkani, Maithili, Bodo, Dogri"),
    ("Devanagari", 0xA8E0, 0xA8FF, "Hindi, Marathi, Nepali, Sanskrit, Konkani, Maithili, Bodo, Dogri"),
    ("Bengali", 0x0980, 0x09FF, "Bengali, Assamese, Manipuri (Bengali script)"),
    ("Gurmukhi", 0x0A00, 0x0A7F, "Punjabi"),
    ("Gujarati", 0x0A80, 0x0AFF, "Gujarati"),
    ("Odia", 0x0B00, 0x0B7F, "Odia"),
    ("Tamil", 0x0B80, 0x0BFF, "Tamil"),
    ("Telugu", 0x0C00, 0x0C7F, "Telugu"),
    ("Kannada", 0x0C80, 0x0CFF, "Kannada"),
    ("Malayalam", 0x0D00, 0x0D7F, "Malayalam"),
    ("Ol Chiki", 0x1C50, 0x1C7F, "Santali"),
    ("Meetei Mayek", 0xABC0, 0xABFF, "Manipuri (Meitei)"),
    ("Meetei Mayek", 0xAAE0, 0xAAFF, "Manipuri (Meitei)"),
    ("Arabic", 0x0600, 0x06FF, "Urdu, Kashmiri, Sindhi"),
    ("Arabic", 0x0750, 0x077F, "Urdu, Kashmiri, Sindhi"),
    ("Arabic", 0xFB50, 0xFDFF, "Urdu, Kashmiri, Sindhi"),
    ("Arabic", 0xFE70, 0xFEFF, "Urdu, Kashmiri, Sindhi"),
]

#: Brahmic scripts whose Unicode blocks share the same internal layout.
#: Each is exactly 128 code points and letter k sits at the same offset in all of them.
BRAHMIC_BLOCKS: dict[str, int] = {
    "Devanagari": 0x0900,
    "Bengali": 0x0980,
    "Gurmukhi": 0x0A00,
    "Gujarati": 0x0A80,
    "Odia": 0x0B00,
    "Tamil": 0x0B80,
    "Telugu": 0x0C00,
    "Kannada": 0x0C80,
    "Malayalam": 0x0D00,
}

INDIC_SCRIPTS = frozenset(name for name, *_ in SCRIPT_RANGES)


def script_of(ch: str) -> str | None:
    """Return the script name of one character, ``"Latin"`` for ASCII/Latin letters,
    or ``None`` for digits, spaces, punctuation and anything we do not track."""
    cp = ord(ch)
    if ch.isascii():
        return "Latin" if ch.isalpha() else None
    for name, lo, hi, _ in SCRIPT_RANGES:
        if lo <= cp <= hi:
            # Indic digits and danda punctuation are shared; still count them for the block.
            return name
    if 0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF:
        return "Latin"
    if ch.isalpha():
        return "Other"
    return None


@dataclass(frozen=True)
class ScriptMix:
    """How much of a text is written in each script (by letter count)."""

    counts: dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def dominant(self) -> str:
        """The script with the most letters; ``"None"`` for text with no letters."""
        if not self.counts:
            return "None"
        return max(self.counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    def share(self, script: str) -> float:
        return self.counts.get(script, 0) / self.total if self.total else 0.0

    @property
    def is_indic(self) -> bool:
        return self.dominant in INDIC_SCRIPTS

    @property
    def is_mixed(self) -> bool:
        """True when a second script makes up at least 20% of the letters
        (for example Hindi sentences with English product names)."""
        if len(self.counts) < 2:
            return False
        second = sorted(self.counts.values(), reverse=True)[1]
        return second / self.total >= 0.2


def detect(text: str) -> ScriptMix:
    """Count letters per script in ``text``."""
    c: Counter[str] = Counter()
    for ch in text:
        s = script_of(ch)
        if s is not None:
            c[s] += 1
    return ScriptMix(dict(c))


def languages_for(script: str) -> str:
    for name, _, _, langs in SCRIPT_RANGES:
        if name == script:
            return langs
    return "English and other Latin-script languages" if script == "Latin" else ""
