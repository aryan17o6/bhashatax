"""Romanize Indic text into plain ASCII "Hinglish-style" Latin letters.

Why this exists: most tokenizers were trained mostly on Latin-script text, so
the same sentence written in Latin letters often costs far fewer tokens than
in Devanagari, Tamil or Bengali. Romanizing is the simplest *removable* part of
the Indic token tax, and this module lets you measure (and optionally apply) it.

Design notes
------------
* Pure standard library, no data files.
* The nine major Brahmic scripts in Unicode (Devanagari, Bengali, Gurmukhi,
  Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam) share one internal layout:
  the letter for "ka" sits at offset 0x15 in every block, the vowel sign "i"
  at 0x3F, and so on. One offset table therefore romanizes all nine.
* The output is meant to look like how people actually type Indian languages
  on WhatsApp ("namaste", "dhanyavaad", "vanakkam"), not like a scholarly
  scheme. It is lossy on purpose: no diacritics, because diacritics cost tokens.
* Scripts we do not romanize (Ol Chiki, Meetei Mayek, Urdu's Arabic script)
  pass through unchanged.
"""

from __future__ import annotations

import unicodedata

from .scripts import BRAHMIC_BLOCKS

# Offsets inside a Brahmic block -------------------------------------------------

_VOWELS = {  # independent vowel letters
    0x04: "a", 0x05: "a", 0x06: "aa", 0x07: "i", 0x08: "ee", 0x09: "u", 0x0A: "oo",
    0x0B: "ri", 0x0C: "lri", 0x0D: "e", 0x0E: "e", 0x0F: "e", 0x10: "ai",
    0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au", 0x60: "ri", 0x61: "lri",
    0x72: "", 0x73: "",  # Gurmukhi vowel carriers (iri, ura) take their sign
}

_MATRAS = {  # dependent vowel signs that replace the inherent "a"
    0x3E: "aa", 0x3F: "i", 0x40: "ee", 0x41: "u", 0x42: "oo", 0x43: "ri", 0x44: "ri",
    0x45: "e", 0x46: "e", 0x47: "e", 0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o",
    0x4C: "au", 0x4E: "e", 0x4F: "aw", 0x55: "", 0x56: "", 0x57: "", 0x62: "lri", 0x63: "lri",
}

_CONSONANTS = {
    0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "ng",
    0x1A: "ch", 0x1B: "chh", 0x1C: "j", 0x1D: "jh", 0x1E: "ny",
    0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n",
    0x24: "t", 0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n",
    0x2A: "p", 0x2B: "ph", 0x2C: "b", 0x2D: "bh", 0x2E: "m",
    0x2F: "y", 0x30: "r", 0x31: "r", 0x32: "l", 0x33: "l", 0x34: "zh", 0x35: "v",
    0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h",
    # precomposed nukta letters (Devanagari/Bengali/Gurmukhi/Odia)
    0x58: "q", 0x59: "kh", 0x5A: "gh", 0x5B: "z", 0x5C: "r", 0x5D: "rh", 0x5E: "f", 0x5F: "y",
    0x70: "r", 0x71: "w",  # Assamese ra / wa live here in the Bengali block
}

# What a consonant turns into when followed by a nukta (U+093C and friends).
_NUKTA = {"k": "q", "kh": "kh", "g": "gh", "j": "z", "d": "r", "dh": "rh", "ph": "f",
          "y": "y", "s": "sh", "l": "l", "r": "r", "n": "n"}

_LABIALS = {0x2A, 0x2B, 0x2C, 0x2D, 0x2E}

# Per-script fixes where a block deviates from the shared layout.
_OVERRIDES: dict[str, dict[int, str | None]] = {
    "Telugu": {0x58: "ts", 0x59: "dz", 0x5A: "r"},
    "Malayalam": {**{o: None for o in range(0x58, 0x5F)}, 0x7A: "n", 0x7B: "n", 0x7C: "r",
                  0x7D: "l", 0x7E: "l", 0x7F: "k", 0x54: "m", 0x55: "y", 0x56: "zh"},
    "Gurmukhi": {0x70: "n", 0x71: "", 0x74: "ik onkar"},
    "Bengali": {0x70: "r", 0x71: "w"},
}
_OVERRIDE_KIND = {  # override values that are signs, not consonants
    ("Gurmukhi", 0x70): "nasal",
    ("Gurmukhi", 0x71): "addak",
    ("Gurmukhi", 0x74): "word",
    ("Malayalam", 0x7A): "final", ("Malayalam", 0x7B): "final", ("Malayalam", 0x7C): "final",
    ("Malayalam", 0x7D): "final", ("Malayalam", 0x7E): "final", ("Malayalam", 0x7F): "final",
    ("Malayalam", 0x54): "final", ("Malayalam", 0x55): "final", ("Malayalam", 0x56): "final",
}

# Scripts whose languages usually drop the inherent vowel at the end of a word
# (Hindi "kamal", not "kamala"). Dravidian scripts and Odia keep it.
_FINAL_SCHWA_DELETION = {"Devanagari", "Gurmukhi", "Gujarati", "Bengali"}

_SCHWA = "\x00"  # placeholder for the inherent vowel until the word is complete
_ANUSVARA_SOUND = {"Bengali": "ng", "Malayalam": "m"}

_VIRAMA = 0x4D
_NUKTA_SIGN = 0x3C
_ANUSVARA = 0x02
_CANDRABINDU = 0x01
_VISARGA = 0x03
_AVAGRAHA = 0x3D
_OM = 0x50
_DANDA = (0x64, 0x65)
_ZERO_WIDTH = {"‌", "‍"}


def _block_of(ch: str) -> tuple[str, int] | None:
    cp = ord(ch)
    for name, base in BRAHMIC_BLOCKS.items():
        if base <= cp < base + 0x80:
            return name, cp - base
    return None


def can_romanize(text: str) -> bool:
    """True if ``text`` contains at least one letter we know how to romanize."""
    return any(_block_of(ch) for ch in text)


def romanize(text: str) -> str:
    """Romanize every Brahmic-script run in ``text``; leave everything else as is.

    >>> romanize("नमस्ते दुनिया")
    'namaste duniya'
    >>> romanize("வணக்கம்")
    'vanakkam'
    """
    text = unicodedata.normalize("NFC", text)
    out: list[str] = []
    word_start = 0
    word_script: str | None = None
    inherent_at: int | None = None  # index in ``out`` of a pending inherent vowel marker
    geminate = False  # Gurmukhi addak: double the next consonant

    def end_word() -> None:
        nonlocal word_script, inherent_at
        if word_script is not None:
            seg = [t for t in out[word_start:] if t != ""]
            if word_script in _FINAL_SCHWA_DELETION:
                seg = _delete_schwas(seg)
            word = "".join(seg).replace(_SCHWA, "a")
            out[word_start:] = [_polish(word)]
        word_script, inherent_at = None, None

    for i, ch in enumerate(text):
        if ch in _ZERO_WIDTH:
            continue
        hit = _block_of(ch)
        if hit is None:
            end_word()
            out.append(ch)
            continue
        script, off = hit
        if word_script is None:
            word_script, word_start = script, len(out)
        override = _OVERRIDES.get(script, {})
        kind = _OVERRIDE_KIND.get((script, off))

        if off in override and kind is None:
            val = override[off]
            if val is None:
                continue
            out.append(val[0] + val if geminate else val)
            geminate = False
            out.append(_SCHWA)
            inherent_at = len(out) - 1
            continue

        if kind == "nasal":
            out.append("n")
        elif kind == "addak":
            geminate = True
        elif kind == "word":
            end_word()
            out.append(override[off] or "")
        elif kind == "final":  # Malayalam chillu: a consonant with no vowel
            out.append(override[off] or "")
            inherent_at = None
        elif off in _CONSONANTS:
            cons = _CONSONANTS[off]
            if geminate:
                cons = cons[0] + cons
                geminate = False
            out.append(cons)
            out.append(_SCHWA)
            inherent_at = len(out) - 1
        elif off == _NUKTA_SIGN:
            if inherent_at is not None and inherent_at >= 1:
                base = out[inherent_at - 1]
                out[inherent_at - 1] = _NUKTA.get(base, base)
        elif off in _MATRAS:
            if inherent_at is not None:
                out[inherent_at] = _MATRAS[off]
                inherent_at = None
            else:
                out.append(_MATRAS[off])
        elif off == _VIRAMA:
            if inherent_at is not None:
                out[inherent_at] = ""
                inherent_at = None
        elif off in _VOWELS:
            out.append(_VOWELS[off])
            inherent_at = None
        elif off == _ANUSVARA:
            nxt = _block_of(text[i + 1]) if i + 1 < len(text) else None
            if script in _ANUSVARA_SOUND:
                out.append(_ANUSVARA_SOUND[script])
            else:
                out.append("m" if nxt and nxt[1] in _LABIALS else "n")
            inherent_at = None
        elif off == _CANDRABINDU:
            out.append("n")
            inherent_at = None
        elif off == _VISARGA:
            out.append("h")
            inherent_at = None
        elif off == _OM:
            out.append("om")
            inherent_at = None
        elif off in _DANDA:
            end_word()
            out.append(".")
        elif 0x66 <= off <= 0x6F:
            end_word()
            out.append(str(off - 0x66))
        elif off == _AVAGRAHA:
            continue
        # anything else (stress marks, rare signs) is dropped
    end_word()
    return "".join(out)


def _is_vowel(tok: str) -> bool:
    return tok == _SCHWA or tok[:1] in "aeiou"


def _delete_schwas(seg: list[str]) -> list[str]:
    """Approximate Hindi schwa deletion (Ohala's rule).

    * Drop the word-final inherent vowel when the word has more than one syllable
      (kamala -> kamal).
    * Drop a medial inherent vowel sitting between vowel-consonant and
      consonant-vowel, scanning right to left (sakataa -> saktaa).
    """
    if seg and seg[-1] == _SCHWA and sum(_is_vowel(t) for t in seg) > 1:
        seg = seg[:-1]
    i = len(seg) - 1
    while i >= 2:
        if (seg[i] == _SCHWA and i + 2 < len(seg)
                and not _is_vowel(seg[i - 1]) and _is_vowel(seg[i - 2])
                and not _is_vowel(seg[i + 1]) and _is_vowel(seg[i + 2])):
            seg.pop(i)
        i -= 1
    return seg


def _polish(word: str) -> str:
    """Spell word endings the way people type them: duniyaa -> duniya, hindee -> hindi."""
    if len(word) > 3 and word.endswith("aa"):
        word = word[:-1]
    elif len(word) > 2 and word.endswith("ee"):
        word = word[:-2] + "i"
    return word
