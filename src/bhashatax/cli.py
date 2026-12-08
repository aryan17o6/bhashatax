"""Command line interface: ``bhashatax <command> ...``"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .analyze import measure
from .io import Batch, load_samples, read
from .render import markdown, shrink_terminal, terminal
from .romanize import romanize
from .shrink import SAFE_STEPS, shrink
from .tokenizers import DEFAULT_TOKENIZERS, PRESETS

EPILOG = """examples:
  bhashatax demo                                  # built-in sample in 11 languages
  bhashatax measure "आपका ऑर्डर कल तक पहुँच जाएगा"
  bhashatax measure prompts.jsonl -t gpt-5,gpt-4 --price 2.5 --times 100000
  bhashatax shrink prompt.txt --romanize -o prompt.small.txt
  bhashatax check prompts.jsonl --max-english-tax 2.5      # fails CI when exceeded
  bhashatax report -o REPORT.md                   # shareable Markdown report
"""


def _add_input(p: argparse.ArgumentParser, optional: bool = False) -> None:
    p.add_argument("input", nargs="?" if optional else None, default=None,
                   help="text, a file (.txt one text per line, .jsonl, .csv), or - for stdin")
    p.add_argument("-t", "--tokenizers", default=",".join(DEFAULT_TOKENIZERS),
                   help=f"comma-separated: presets ({', '.join(PRESETS)}), hf:<org>/<repo>, "
                        f"tiktoken:<encoding> (default: {','.join(DEFAULT_TOKENIZERS)})")
    p.add_argument("--field", default="text", help="JSONL/CSV field holding the text (default: text)")
    p.add_argument("--english-field", default="en", help="JSONL/CSV field with an English translation (default: en)")
    p.add_argument("--label-field", default=None, help="JSONL/CSV field to group by, e.g. language")
    p.add_argument("--english", metavar="FILE", default=None,
                   help="plain-text file with a line-by-line English translation of the input")


def _batch(a: argparse.Namespace) -> Batch:
    if getattr(a, "input", None) is None and sys.stdin.isatty():
        raise SystemExit("bhashatax: give some text, a file, or pipe text in. Try: bhashatax demo")
    return read(a.input, a.field, a.english_field, a.label_field, a.english)


def _measure(batch: Batch, a: argparse.Namespace):
    return measure(batch.texts, a.tokenizers, english=batch.english, labels=batch.labels)


def cmd_measure(a: argparse.Namespace) -> int:
    batch = _batch(a)
    rep = _measure(batch, a)
    if a.json:
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(terminal(rep, a.by, price=a.price, times=a.times), end="")
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    batch = load_samples()
    rep = measure(batch.texts, a.tokenizers, english=batch.english, labels=batch.labels)
    print(f"Built-in sample: 5 everyday sentences (orders, OTP, doctor, FD interest, thanks) "
          f"in {len(set(batch.labels or []))} Indian languages, each with its English original.\n")
    print(terminal(rep, "label", price=a.price, times=a.times), end="")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    if a.input is None:
        batch = load_samples()
    else:
        if a.label_field is None:
            a.label_field = "language"
        batch = _batch(a)
    rep = measure(batch.texts, a.tokenizers, english=batch.english, labels=batch.labels)
    text = json.dumps(rep.to_dict(), ensure_ascii=False, indent=2) if a.format == "json" \
        else markdown(rep, a.title, batch.source)
    if a.output:
        Path(a.output).write_text(text + ("\n" if not text.endswith("\n") else ""), "utf-8")
        print(f"wrote {a.output}")
    else:
        print(text)
    return 0


def _raw_text(arg: str | None) -> str:
    if arg is None or arg == "-":
        if sys.stdin.isatty():
            raise SystemExit("bhashatax: give some text, a file, or pipe text in.")
        return sys.stdin.read()
    p = Path(arg)
    return p.read_text("utf-8-sig") if p.is_file() else arg


def cmd_shrink(a: argparse.Namespace) -> int:
    text = _raw_text(a.input)
    steps = list(SAFE_STEPS) + (["romanize"] if a.romanize else [])
    res = shrink(text, steps, a.tokenizers, romanize_mode=a.romanize or "auto")
    if a.output:
        Path(a.output).write_text(res.text, "utf-8")
    if a.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return 0
    print(shrink_terminal(res), end="")
    if a.output:
        print(f"\nwrote {a.output}")
    elif not a.quiet:
        print("\n" + res.text)
    if a.romanize:
        print("\nnote: romanized text is cheaper but models may answer it a little worse. "
              "Compare answers before shipping.", file=sys.stderr)
    return 0


def cmd_romanize(a: argparse.Namespace) -> int:
    data = _raw_text(a.input)
    sys.stdout.write(romanize(data) + ("" if data.endswith("\n") else "\n"))
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    batch = _batch(a)
    rep = _measure(batch, a)
    failures = []
    for label in rep.tokenizer_labels:
        r = rep.total(label)
        if a.max_english_tax and r.english_tax and r.english_tax > a.max_english_tax:
            failures.append(f"{label}: English tax {r.english_tax:.2f}× > {a.max_english_tax}×")
        if a.max_script_tax and r.script_tax and r.script_tax > a.max_script_tax:
            failures.append(f"{label}: script tax {r.script_tax:.2f}× > {a.max_script_tax}×")
        if a.max_tokens and r.tokens > a.max_tokens:
            failures.append(f"{label}: {r.tokens:,} tokens > {a.max_tokens:,}")
    if a.max_english_tax and not any(rep.total(t).english_tax for t in rep.tokenizer_labels):
        print("bhashatax check: --max-english-tax needs English translations (--english or an 'en' field).",
              file=sys.stderr)
        return 2
    if failures:
        print("bhashatax check: FAILED\n  " + "\n  ".join(failures))
        return 1
    print(f"bhashatax check: OK ({len(rep.segments)} texts, {', '.join(rep.tokenizer_labels)})")
    return 0


def cmd_tokenizers(a: argparse.Namespace) -> int:
    print("Presets (use with -t, comma-separated):\n")
    width = max(map(len, PRESETS))
    for name, (label, kind, target) in PRESETS.items():
        extra = {"hf": '  needs: pip install "bhashatax[hf]"', "claude": "  needs: ANTHROPIC_API_KEY",
                 "gemini": "  needs: GEMINI_API_KEY"}.get(kind, "")
        print(f"  {name.ljust(width)}  {label}  [{kind}: {target}]{extra}")
    print("\nAlso: hf:<org>/<repo> for any Hugging Face tokenizer, tiktoken:<encoding>, "
          "claude:<model>, gemini:<model>.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="bhashatax",
        description="Measure and cut the Indic token tax: how many more tokens (and rupees) "
                    "Indian-language text costs on LLMs, and how to send it cheaper.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"bhashatax {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="command")

    def money(p: argparse.ArgumentParser) -> None:
        p.add_argument("--price", type=float, default=None, metavar="USD",
                       help="input price in USD per 1M tokens, to show cost")
        p.add_argument("--times", type=float, default=1, metavar="N",
                       help="how many times this text is sent (e.g. per month), for cost")

    p = sub.add_parser("measure", help="count tokens and the tax for text or a file")
    _add_input(p, optional=True)
    p.add_argument("--by", choices=["script", "label"], default=None, help="group rows by script or label")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    money(p)
    p.set_defaults(func=cmd_measure)

    p = sub.add_parser("demo", help="run on the built-in 11-language sample")
    p.add_argument("-t", "--tokenizers", default=",".join(DEFAULT_TOKENIZERS))
    money(p)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("report", help="write a shareable Markdown (or JSON) report")
    _add_input(p, optional=True)
    p.add_argument("--format", choices=["md", "json"], default="md")
    p.add_argument("--title", default=None)
    p.add_argument("-o", "--output", default=None, help="write to this file instead of stdout")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("shrink", help="make text cheaper and show tokens before/after")
    _add_input(p, optional=True)
    p.add_argument("--romanize", nargs="?", const="auto", choices=["auto", "always"], default=None,
                   help="also write Indic text in Latin letters: 'auto' (default) only on lines where that "
                        "saves tokens on the first tokenizer, 'always' everywhere")
    p.add_argument("-o", "--output", default=None, help="write the shrunk text here")
    p.add_argument("-q", "--quiet", action="store_true", help="do not print the shrunk text")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_shrink)

    p = sub.add_parser("romanize", help="print Indic text in Latin letters")
    p.add_argument("input", nargs="?", default=None, help="text, a file, or - for stdin")
    p.set_defaults(func=cmd_romanize)

    p = sub.add_parser("check", help="exit 1 if the tax or token count is over a limit (for CI)")
    _add_input(p, optional=True)
    p.add_argument("--max-english-tax", type=float, default=None, metavar="X")
    p.add_argument("--max-script-tax", type=float, default=None, metavar="X")
    p.add_argument("--max-tokens", type=int, default=None, metavar="N")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("tokenizers", help="list tokenizer presets")
    p.set_defaults(func=cmd_tokenizers)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles
    ap = build_parser()
    a = ap.parse_args(argv)
    if not getattr(a, "func", None):
        ap.print_help()
        return 0
    try:
        return a.func(a)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"bhashatax: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
