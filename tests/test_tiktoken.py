"""Tests against real OpenAI tokenizers. tiktoken downloads its vocabulary once;
these are skipped when that is impossible (for example, fully offline)."""

import json

import pytest

import bhashatax as bt
from bhashatax.cli import main


def _available() -> bool:
    try:
        bt.get_tokenizer("gpt-5").count("x")
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _available(), reason="tiktoken vocabulary not available")


def test_o200k_is_cheaper_than_cl100k_for_hindi():
    rep = bt.measure("आपका ऑर्डर भेज दिया गया है", "gpt-5,gpt-4")
    o200k, cl100k = (rep.total(label).tokens for label in rep.tokenizer_labels)
    assert o200k < cl100k


def test_sample_corpus_pays_a_tax_on_every_model():
    from bhashatax.io import load_samples

    batch = load_samples()
    rep = bt.measure(batch.texts, "gpt-5,gpt-4", english=batch.english, labels=batch.labels)
    for label in rep.tokenizer_labels:
        assert rep.total(label).english_tax > 1.0


def test_cli_demo_and_report(capsys, tmp_path):
    assert main(["demo"]) == 0
    assert "Odia" in capsys.readouterr().out
    out = tmp_path / "r.md"
    assert main(["report", "-o", str(out)]) == 0
    md = out.read_text("utf-8")
    assert "| Hindi |" in md and "All languages" in md


def test_cli_measure_json(capsys):
    assert main(["measure", "नमस्ते दुनिया", "--json", "-t", "gpt-5"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["rows"][0]["tokens"] > 0


def test_cli_check_exit_codes(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text('{"text": "ଆପଣଙ୍କ ଅର୍ଡର ପଠାଯାଇଛି", "en": "Your order has been sent"}\n', "utf-8")
    assert main(["check", str(f), "--max-english-tax", "1.01", "-t", "gpt-4"]) == 1
    assert main(["check", str(f), "--max-english-tax", "100", "-t", "gpt-4"]) == 0


def test_shrink_auto_helps_odia_on_gpt5():
    res = bt.shrink("ଆପଣଙ୍କ ଅର୍ଡର ପଠାଯାଇଛି ଏବଂ କାଲି ସନ୍ଧ୍ୟା ସୁଦ୍ଧା ପହଞ୍ଚିଯିବ।", ["clean", "punct", "romanize"], "gpt-5")
    label = next(iter(res.before))
    assert res.after[label] < res.before[label]
