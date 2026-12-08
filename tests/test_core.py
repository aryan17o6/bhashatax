import json

import pytest

import bhashatax as bt
from bhashatax.cli import main
from bhashatax.io import load_samples, read
from bhashatax.scripts import detect

# A fake tokenizer: one token per character. Deterministic and offline.
CHARS = bt.from_function("chars", len)
# One token per whitespace-separated word.
WORDS = bt.from_function("words", lambda t: len(t.split()))


# ---------------------------------------------------------------- scripts

def test_detect_scripts():
    assert detect("नमस्ते").dominant == "Devanagari"
    assert detect("வணக்கம்").dominant == "Tamil"
    assert detect("hello").dominant == "Latin"
    assert detect("سلام").dominant == "Arabic"
    assert detect("123 !!").dominant == "None"
    mix = detect("मेरा iPhone नया है")
    assert mix.dominant == "Devanagari" and mix.is_mixed and mix.is_indic


# ---------------------------------------------------------------- measure

def test_measure_script_and_english_tax():
    rep = bt.measure(["नमस्ते"], [CHARS], english=["hello"])
    row = rep.total("chars")
    assert row.tokens == len("नमस्ते")
    assert row.english_tax == pytest.approx(len("नमस्ते") / len("hello"))
    assert row.script_tax == pytest.approx(len("नमस्ते") / len("namaste"))


def test_measure_groups_by_label():
    rep = bt.measure(["नमस्ते", "வணக்கம்"], [WORDS], labels=["Hindi", "Tamil"])
    groups = [r.group for r in rep.rows()]
    assert groups == ["Hindi", "Tamil", "ALL"]


def test_measure_rejects_mismatched_english():
    with pytest.raises(ValueError):
        bt.measure(["a", "b"], [CHARS], english=["x"])


def test_latin_text_has_no_script_tax():
    rep = bt.measure("plain english", [CHARS])
    assert rep.total("chars").script_tax is None


def test_report_to_dict_is_json():
    rep = bt.measure(["नमस्ते"], [CHARS], english=["hello"])
    json.dumps(rep.to_dict(), ensure_ascii=False)


# ---------------------------------------------------------------- shrink

def test_clean_removes_invisible_junk_but_keeps_joiners():
    dirty = "नमस्ते​   दुनिया﻿\n\n\n\nबाय"
    assert bt.clean(dirty) == "नमस्ते दुनिया\n\nबाय"
    assert "‍" in bt.clean("क्‍ष")  # ZWJ changes rendering: keep it


def test_shrink_auto_only_romanizes_when_cheaper():
    # With a char-count tokenizer romanizing Hindi is longer, so auto keeps Devanagari.
    long_roman = bt.from_function("roman-is-expensive", lambda t: 1 if not t.isascii() else 99)
    res = bt.shrink("नमस्ते", ["romanize"], [long_roman])
    assert res.text == "नमस्ते"
    res = bt.shrink("नमस्ते", ["romanize"], [long_roman], romanize_mode="always")
    assert res.text == "namaste"


def test_shrink_reports_savings():
    res = bt.shrink("नमस्ते।", ["clean", "punct"], [CHARS])
    assert res.text == "नमस्ते."
    assert res.before["chars"] == len("नमस्ते।")
    assert res.saving("chars") == pytest.approx(0.0)


def test_shrink_rejects_unknown_step():
    with pytest.raises(ValueError):
        bt.shrink("x", ["teleport"], [CHARS])


# ---------------------------------------------------------------- io

def test_samples_are_parallel():
    batch = load_samples()
    assert len(batch.texts) == 55
    assert batch.english and all(batch.english)
    assert len(set(batch.labels)) == 11


def test_read_jsonl_and_csv(tmp_path):
    j = tmp_path / "a.jsonl"
    j.write_text('{"text": "नमस्ते", "en": "hello", "lang": "hi"}\n\n{"text": "வணக்கம்"}\n', "utf-8")
    b = read(str(j), label_field="lang")
    assert b.texts == ["नमस्ते", "வணக்கம்"] and b.english == ["hello", None] and b.labels == ["hi", None]

    c = tmp_path / "a.csv"
    c.write_text("text,en\nनमस्ते,hello\n", "utf-8")
    assert read(str(c)).english == ["hello"]


def test_read_english_file_must_match(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("एक\nदो\n", "utf-8")
    en = tmp_path / "en.txt"
    en.write_text("one\n", "utf-8")
    with pytest.raises(ValueError):
        read(str(src), english_file=str(en))


def test_read_literal_text():
    assert read("सीधा टेक्स्ट").texts == ["सीधा टेक्स्ट"]


# ---------------------------------------------------------------- tokenizers

def test_unknown_tokenizer_message():
    with pytest.raises(ValueError, match="Unknown tokenizer"):
        bt.get_tokenizer("gpt-99")


def test_presets_share_labels_and_dedupe():
    toks = bt.get_tokenizers("gpt-5,gpt-4o,o200k")
    assert len(toks) == 1


# ---------------------------------------------------------------- CLI (offline parts)

def test_cli_romanize(capsys):
    assert main(["romanize", "धन्यवाद"]) == 0
    assert capsys.readouterr().out.strip() == "dhanyavaad"


def test_cli_tokenizers(capsys):
    assert main(["tokenizers"]) == 0
    assert "sarvam-m" in capsys.readouterr().out


def test_cli_bad_tokenizer_exits_2(capsys):
    assert main(["measure", "नमस्ते", "-t", "nope"]) == 2
