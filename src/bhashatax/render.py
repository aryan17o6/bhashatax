"""Turn reports into terminal tables and shareable Markdown."""

from __future__ import annotations

from datetime import date

from .analyze import Report, Row
from .shrink import ShrinkResult

_BLOCKS = " ▏▎▍▌▋▊▉█"


def bar(value: float, scale: float = 1.0, width: int = 12) -> str:
    """A small horizontal bar; ``value`` 0..scale fills 0..width cells."""
    cells = max(0.0, min(value / scale, 1.0)) * width if scale else 0
    full = int(cells)
    rest = int((cells - full) * 8)
    return ("█" * full + (_BLOCKS[rest] if rest and full < width else "")).ljust(width)


def _x(v: float | None) -> str:
    return "—" if v is None else f"{v:.2f}×"


def _pct(v: float | None) -> str:
    if v is None:
        return "—"
    return f"saves {v * 100:.0f}%" if v >= 0 else f"costs +{-v * 100:.0f}%"


def _table(headers: list[str], rows: list[list[str]], align: str) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    def fmt(cells: list[str]) -> str:
        return "  ".join(c.ljust(w) if a == "l" else c.rjust(w) for c, w, a in zip(cells, widths, align, strict=True))
    line = "  ".join("─" * w for w in widths)
    body = [fmt(r) for r in rows]
    if rows and rows[-1][0] == "ALL":
        body.insert(len(body) - 1, line)
    return "\n".join([fmt(headers), line, *body])


def terminal(report: Report, group_by: str | None = None, price: float | None = None, times: float = 1) -> str:
    rows = report.rows(group_by)
    groups = {r.group for r in rows} - {"ALL"}
    has_roman = any(r.script_tax for r in rows)
    has_en = any(r.english_tax for r in rows)
    worst = max([r.english_tax or r.script_tax or 0 for r in rows] + [1.0])
    out = [f"bhashatax · {len(report.segments)} text(s) · {len(groups)} group(s)", ""]

    for label in report.tokenizer_labels:
        mine = [r for r in rows if r.tokenizer == label]
        if len(groups) == 1:
            mine = [r for r in mine if r.group != "ALL"]
        headers = ["group", "texts", "chars", "tokens", "chars/tok"]
        align = "lrrrr"
        if has_en:
            headers += ["vs English", ""]
            align += "rl"
        if has_roman:
            headers += ["vs romanized", "romanizing"]
            align += "rr"
        table = []
        for r in mine:
            cells = [r.group, str(r.segments), f"{r.chars:,}", f"{r.tokens:,}", f"{r.chars_per_token:.1f}"]
            if has_en:
                cells += [_x(r.english_tax), bar(r.english_tax or 0, worst)]
            if has_roman:
                cells += [_x(r.script_tax), _pct(r.romanize_saving)]
            table.append(cells)
        out += [label, _table(headers, table, align), ""]

        if price:
            total = next(r for r in rows if r.tokenizer == label and r.group == "ALL")
            cost = total.tokens * times * price / 1e6
            line = f"  cost: {total.tokens:,} tokens × {times:,.0f} × ${price}/1M = ${cost:,.2f}"
            if total.english_tokens:
                eng_cost = total.english_tokens * times * price / 1e6
                line += f"   (same meaning in English: ${eng_cost:,.2f})"
            if total.romanize_saving:
                line += f"   (romanized: ${cost * (1 - total.romanize_saving):,.2f})"
            out += [line, ""]

    if len(report.tokenizers) > 1 and groups:
        best = report.cheapest(group_by)
        winners: dict[str, list[str]] = {}
        for g, t in best.items():
            if g != "ALL":
                winners.setdefault(t, []).append(g)
        out.append("Fewest tokens:")
        for t, gs in winners.items():
            out.append(f"  {t}: " + ("all groups" if len(gs) == len(groups) else ", ".join(gs)))
    notes = []
    if has_roman:
        notes.append("vs romanized = tokens in native script ÷ tokens for the same text in Latin letters.")
    if has_en:
        notes.append("vs English = tokens ÷ tokens of the English translation (same meaning).")
    if notes:
        out += ["", *notes]
    return "\n".join(out).rstrip() + "\n"


def shrink_terminal(res: ShrinkResult) -> str:
    rows = []
    for label, before in res.before.items():
        after = res.after[label]
        rows.append([label, f"{before:,}", f"{after:,}", f"{res.saving(label) * 100:.1f}%"])
    head = f"bhashatax shrink · steps: {', '.join(res.steps)}"
    return head + "\n\n" + _table(["tokenizer", "before", "after", "saved"], rows, "lrrr") + "\n"


def markdown(report: Report, title: str | None = None, source: str = "") -> str:
    """A shareable Markdown report: one table per tokenizer, plus a cross-model summary."""
    if not report.segments:
        raise ValueError("Nothing to report: the input had no text.")
    rows = report.rows("label")
    groups = [r.group for r in rows if r.tokenizer == report.tokenizer_labels[0] and r.group != "ALL"]
    has_en = any(r.english_tax for r in rows)
    title = title or "The Indic token tax"
    lines = [f"# {title}", ""]
    lines.append(
        f"_Generated with [bhashatax](https://github.com/aryan17o6/bhashatax) on {date.today():%d %B %Y}"
        + (f" from {source}" if source else "") + f": {len(report.segments)} texts, "
        f"{len(groups)} groups, {len(report.tokenizers)} tokenizer(s)._"
    )
    lines.append("")

    # cross-model summary: English tax per language x tokenizer
    metric = "english_tax" if has_en else "script_tax"
    metric_name = "× English" if has_en else "× romanized"
    lines += [f"## Summary: tokens needed, {metric_name}", ""]
    lines.append("| Language | " + " | ".join(report.tokenizer_labels) + " |")
    lines.append("|---|" + "---:|" * len(report.tokenizer_labels))
    table: dict[str, dict[str, Row]] = {}
    for r in rows:
        table.setdefault(r.group, {})[r.tokenizer] = r
    for g in groups + ["ALL"]:
        cells = [_x(getattr(table[g][t], metric)) for t in report.tokenizer_labels]
        name = "**All languages**" if g == "ALL" else g
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    if has_en:
        lines.append("Read a cell as: *the same message costs this many times the tokens of its English "
                     "version on that model.* 1.00× would be no tax.")
        lines.append("")

    for label in report.tokenizer_labels:
        lines += [f"## {label}", ""]
        hdr = "| Language | Tokens | Chars/token |"
        sep = "|---|---:|---:|"
        if has_en:
            hdr += " English tokens | × English |"
            sep += "---:|---:|"
        hdr += " Romanized tokens | × romanized | Romanizing |"
        sep += "---:|---:|---:|"
        lines += [hdr, sep]
        for g in groups + ["ALL"]:
            r = table[g][label]
            name = "**All**" if g == "ALL" else g
            cells = [name, f"{r.tokens:,}", f"{r.chars_per_token:.1f}"]
            if has_en:
                cells += [f"{r.english_tokens:,}" if r.english_tokens else "—", _x(r.english_tax)]
            cells += [f"{r.roman_tokens:,}" if r.roman_tokens else "—", _x(r.script_tax), _pct(r.romanize_saving)]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines += [
        "## How to read this",
        "",
        "* **× English**: tokens for the Indian-language text divided by tokens for its English translation. "
        "Since APIs bill per token, this is roughly how much more the same message costs.",
        "* **× romanized**: tokens for the native script divided by tokens for the same words written in "
        "Latin letters by bhashatax's romanizer. This part of the tax is removable, but models may "
        "understand romanized text less well, so check answer quality before switching.",
        "* Urdu is written in Arabic script, which bhashatax does not romanize, so it has no romanized column.",
        "* Small samples are illustrative. Run `bhashatax report your_data.jsonl` on your own traffic "
        "for numbers that match your bill.",
        "",
    ]
    return "\n".join(lines)
