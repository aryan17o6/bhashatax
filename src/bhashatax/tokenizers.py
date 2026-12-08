"""Token counters for the models people actually pay for.

Every backend exposes the same tiny interface: ``.name``, ``.label`` and
``.count(text) -> int``. Backends load lazily, so importing bhashatax costs
nothing until you count something.

Backends
--------
* **tiktoken** (installed by default): exact counts for OpenAI models.
  ``gpt-5``, ``gpt-4.1``, ``gpt-4o`` and ``o3`` use ``o200k_base``; ``gpt-4`` and
  ``gpt-3.5`` use ``cl100k_base``. The vocabulary file is downloaded once and
  then cached by tiktoken, so later runs work offline.
* **Hugging Face tokenizers** (``pip install "bhashatax[hf]"``): exact counts for
  open models (Llama, Gemma, Qwen, Sarvam, or any ``hf:<repo>``).
* **Claude / Gemini APIs** (``claude``, ``gemini``): exact counts from the
  providers' official token-counting endpoints. These need an API key, send
  your text to the provider, and are only used when you ask for them.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Protocol

__all__ = ["Tokenizer", "get_tokenizer", "get_tokenizers", "PRESETS", "DEFAULT_TOKENIZERS"]


class Tokenizer(Protocol):
    name: str
    label: str

    def count(self, text: str) -> int: ...


@dataclass
class _Lazy:
    """A tokenizer whose real encoder is built on first use."""

    name: str
    label: str
    loader: Callable[[], Callable[[str], int]]
    _fn: Callable[[str], int] | None = field(default=None, repr=False)

    def count(self, text: str) -> int:
        if self._fn is None:
            self._fn = self.loader()
        return self._fn(text) if text else 0


# ---------------------------------------------------------------- tiktoken

def _tiktoken_loader(encoding: str) -> Callable[[], Callable[[str], int]]:
    def load() -> Callable[[str], int]:
        try:
            import tiktoken
        except ImportError as e:  # pragma: no cover - tiktoken is a hard dependency
            raise RuntimeError("tiktoken is not installed: pip install tiktoken") from e
        enc = tiktoken.get_encoding(encoding)
        return lambda t: len(enc.encode(t, disallowed_special=()))
    return load


# ---------------------------------------------------------------- Hugging Face

def _hf_loader(repo: str) -> Callable[[], Callable[[str], int]]:
    def load() -> Callable[[str], int]:
        try:
            from tokenizers import Tokenizer as HFTokenizer
        except ImportError as e:
            raise RuntimeError(
                f"'{repo}' needs the Hugging Face tokenizers library. "
                'Install it with: pip install "bhashatax[hf]"'
            ) from e
        try:
            tok = HFTokenizer.from_pretrained(repo)
        except Exception as e:  # network, gated repo, missing tokenizer.json
            raise RuntimeError(
                f"Could not load tokenizer.json from Hugging Face repo '{repo}': {e}. "
                "If the repo is gated, run `huggingface-cli login` first, or point at "
                "another repo with hf:<org>/<name>."
            ) from e
        return lambda t: len(tok.encode(t, add_special_tokens=False).ids)
    return load


# ---------------------------------------------------------------- provider APIs

def _post_json(url: str, payload: dict, headers: dict[str, str]) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"content-type": "application/json", **headers},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 (fixed https URLs)
        return json.loads(resp.read())


def _claude_loader(model: str) -> Callable[[], Callable[[str], int]]:
    def load() -> Callable[[str], int]:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("The 'claude' tokenizer needs ANTHROPIC_API_KEY to be set.")
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}

        def raw(text: str) -> int:
            body = {"model": model, "messages": [{"role": "user", "content": text}]}
            data = _post_json("https://api.anthropic.com/v1/messages/count_tokens", body, headers)
            return int(data["input_tokens"])

        # The endpoint counts a whole message, including a few tokens of message
        # framing. Measure that overhead once and subtract it.
        overhead = raw("x") - 1
        return lambda t: max(0, raw(t) - overhead)
    return load


def _gemini_loader(model: str) -> Callable[[], Callable[[str], int]]:
    def load() -> Callable[[str], int]:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("The 'gemini' tokenizer needs GEMINI_API_KEY to be set.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:countTokens"

        def count(text: str) -> int:
            body = {"contents": [{"parts": [{"text": text}]}]}
            return int(_post_json(url, body, {"x-goog-api-key": key})["totalTokens"])
        return count
    return load


# ---------------------------------------------------------------- registry

#: Friendly names -> (label, kind, target).
PRESETS: dict[str, tuple[str, str, str]] = {
    "gpt-5": ("GPT-5 / 4.1 / 4o / o3 (o200k)", "tiktoken", "o200k_base"),
    "gpt-4o": ("GPT-5 / 4.1 / 4o / o3 (o200k)", "tiktoken", "o200k_base"),
    "o200k": ("GPT-5 / 4.1 / 4o / o3 (o200k)", "tiktoken", "o200k_base"),
    "gpt-4": ("GPT-4 / 3.5 (cl100k)", "tiktoken", "cl100k_base"),
    "cl100k": ("GPT-4 / 3.5 (cl100k)", "tiktoken", "cl100k_base"),
    "llama3": ("Llama 3.x", "hf", "unsloth/Llama-3.2-1B-Instruct"),
    "gemma3": ("Gemma 3", "hf", "unsloth/gemma-3-1b-it"),
    "qwen3": ("Qwen 3", "hf", "Qwen/Qwen3-0.6B"),
    "sarvam-m": ("Sarvam-M", "hf", "sarvamai/sarvam-m"),
    "claude": ("Claude (API count)", "claude", "claude-sonnet-5-5"),
    "gemini": ("Gemini (API count)", "gemini", "gemini-2.5-flash"),
}

DEFAULT_TOKENIZERS = ("gpt-5", "gpt-4")


@cache
def get_tokenizer(spec: str) -> Tokenizer:
    """Build a tokenizer from a name.

    Accepted forms: a preset (``gpt-5``, ``llama3``, ``sarvam-m`` ...),
    ``tiktoken:<encoding>``, ``hf:<org>/<repo>``, ``claude:<model>``,
    ``gemini:<model>``.
    """
    spec = spec.strip()
    key = spec.lower()
    if key in PRESETS:
        label, kind, target = PRESETS[key]
        name = key
    elif ":" in spec:
        kind, target = spec.split(":", 1)
        kind = kind.lower()
        name, label = spec, spec
    else:
        known = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown tokenizer '{spec}'. Try one of: {known}, or hf:<org>/<repo>.")

    loaders = {"tiktoken": _tiktoken_loader, "hf": _hf_loader,
               "claude": _claude_loader, "gemini": _gemini_loader}
    if kind not in loaders:
        raise ValueError(f"Unknown tokenizer kind '{kind}' in '{spec}'. Use one of: {', '.join(loaders)}.")
    return _Lazy(name=name, label=label, loader=loaders[kind](target))


def get_tokenizers(specs: str | list[str] | tuple[str, ...] | None) -> list[Tokenizer]:
    """Parse ``"gpt-5,llama3"`` (or a list) into tokenizer objects, de-duplicated."""
    if specs is None:
        specs = list(DEFAULT_TOKENIZERS)
    if isinstance(specs, str):
        specs = [s for s in specs.split(",") if s.strip()]
    seen: dict[str, Tokenizer] = {}
    for s in specs:
        t = get_tokenizer(s)
        seen.setdefault(t.label, t)
    return list(seen.values())


def from_function(name: str, fn: Callable[[str], int], label: str | None = None) -> Tokenizer:
    """Wrap any ``text -> token count`` function (handy for tests and custom models)."""
    return _Lazy(name=name, label=label or name, loader=lambda: fn)
