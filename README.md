# bhashatax 🇮🇳

**The same message costs up to 4× more tokens in Odia than in English on GPT-5, and up to 10× more on GPT-4.**
`bhashatax` measures that *Indic token tax* on your own prompts, shows it in rupees and dollars, and cuts it where it can.

[![CI](https://github.com/aryan17o6/bhashatax/actions/workflows/ci.yml/badge.svg)](https://github.com/aryan17o6/bhashatax/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

LLM APIs bill per token, and tokenizers were trained mostly on English. So an Indian startup sending
Hindi, Tamil or Odia text pays more for the *same meaning*, gets less of it into the context
window, and waits longer for answers. Everyone building for Bharat pays this tax; almost nobody
measures it.

```console
$ pip install git+https://github.com/aryan17o6/bhashatax
$ bhashatax demo -t gpt-5
```

```text
GPT-5 / 4.1 / 4o / o3 (o200k)
group      texts  chars  tokens  chars/tok  vs English                vs romanized  romanizing
─────────  ─────  ─────  ──────  ─────────  ──────────  ────────────  ────────────  ──────────
Hindi          5    220      65        3.4       1.10×  ███▎                 0.71×  costs +40%
Bengali        5    251      82        3.1       1.39×  ████▏                0.74×  costs +35%
Marathi        5    243      97        2.5       1.64×  ████▉                0.95×   costs +5%
Telugu         5    250     106        2.4       1.80×  █████▍               1.02×    saves 2%
Tamil          5    305     107        2.9       1.81×  █████▍               0.99×   costs +1%
Urdu           5    224      78        2.9       1.32×  ███▉                     —           —
Gujarati       5    244      82        3.0       1.39×  ████▏                0.83×  costs +21%
Kannada        5    279     100        2.8       1.69×  █████                0.91×  costs +10%
Malayalam      5    276      85        3.2       1.44×  ████▎                0.81×  costs +24%
Punjabi        5    238     125        1.9       2.12×  ██████▎              1.25×   saves 20%
Odia           5    243     236        1.0       4.00×  ████████████         2.25×   saves 56%
─────────  ─────  ─────  ──────  ─────────  ──────────  ────────────  ────────────  ──────────
ALL           55  2,773   1,163        2.4       1.79×  █████▍               1.05×    saves 5%
```

## What the built-in sample shows

Five everyday sentences (order shipped, don't share your OTP, doctor's appointment, FD interest,
thank you) in 11 Indian languages, each next to its English original:

| Language | GPT-5 / 4.1 / 4o / o3 (o200k) | GPT-4 / 3.5 (cl100k) |
|---|---:|---:|
| Hindi | 1.10× | 3.78× |
| Bengali | 1.39× | 5.19× |
| Marathi | 1.64× | 4.32× |
| Telugu | 1.80× | 7.32× |
| Tamil | 1.81× | 7.03× |
| Urdu | 1.32× | 3.63× |
| Gujarati | 1.39× | 6.73× |
| Kannada | 1.69× | 8.29× |
| Malayalam | 1.44× | 7.53× |
| Punjabi | 2.12× | 6.51× |
| Odia | 4.00× | 10.20× |
| **All languages** | **1.79×** | **6.41×** |

*× = tokens for the Indian-language sentence ÷ tokens for the English sentence.*

Three things stand out:

1. **Newer tokenizers cut the tax a lot, but not to zero.** Moving from GPT-4's `cl100k` to GPT-5's `o200k`
   takes the average from 6.4× to 1.8×. Hindi is now almost at parity (1.1×).
2. **Odia is left behind.** At 4× English on GPT-5, an Odia chatbot pays four times what an English one does.
3. **"Just write it in Hinglish" is a myth on modern models.** On GPT-5, romanized Hindi needs *40% more*
   tokens than Devanagari. Romanizing only pays off for scripts the tokenizer handles badly (Odia: −56%,
   Punjabi: −20%). On older GPT-4 it saves 55–80% everywhere. `bhashatax shrink` checks this per line
   for you instead of guessing.

The sample is small and illustrative. Run it on your own traffic for numbers that match your bill.

## Install

```console
pip install git+https://github.com/aryan17o6/bhashatax          # core: OpenAI tokenizers via tiktoken
pip install "bhashatax[hf] @ git+https://github.com/aryan17o6/bhashatax"   # + Llama, Gemma, Qwen, Sarvam
```

Python 3.10+. The only required dependency is `tiktoken`. It downloads each vocabulary once and
caches it; after that everything runs offline.

## Use it

```console
# One message
bhashatax measure "आपका ऑर्डर कल शाम तक पहुँच जाएगा"

# A file of prompts (.txt one per line, .jsonl or .csv), with cost
bhashatax measure prompts.jsonl -t gpt-5,gpt-4 --price 2.50 --times 100000

# Compare against English: either an "en" field in your JSONL/CSV, or a parallel file
bhashatax measure hindi.txt --english english.txt

# Compare models, including open ones
bhashatax measure prompts.jsonl -t gpt-5,llama3,gemma3,qwen3,sarvam-m

# Make it cheaper: cleans invisible junk, and romanizes only lines where that saves tokens
bhashatax shrink system_prompt.txt --romanize -o system_prompt.small.txt

# Fail CI if a prompt change makes the tax worse
bhashatax check prompts.jsonl --max-english-tax 2.0 -t gpt-5

# A shareable Markdown report (built-in sample, or your own data)
bhashatax report -t gpt-5,gpt-4 -o REPORT.md

# Hinglish-style romanizer, on its own
bhashatax romanize "धन्यवाद, आपका दिन शुभ हो"   # -> dhanyavaad, aapka din shubh ho
```

Run `bhashatax --help` or `bhashatax <command> --help` for every option.

### From Python

```python
import bhashatax as bt

report = bt.measure(
    ["आपका ऑर्डर भेज दिया गया है", "ଆପଣଙ୍କ ଅର୍ଡର ପଠାଯାଇଛି"],
    tokenizers="gpt-5,gpt-4",
    english=["Your order has been shipped", "Your order has been shipped"],
)
for row in report.rows():
    print(row.group, row.tokenizer, row.tokens, row.english_tax, row.script_tax)

small = bt.shrink("ଆପଣଙ୍କ ଅର୍ଡର ପଠାଯାଇଛି।", ["clean", "punct", "romanize"], "gpt-5")
label = next(iter(small.before))
print(f"saved {small.saving(label):.0%}:", small.text)

bt.romanize("வணக்கம் தமிழ்")   # 'vanakkam tamizh'
```

### In CI

```yaml
# .github/workflows/token-tax.yml
- run: pip install git+https://github.com/aryan17o6/bhashatax
- run: bhashatax check prompts/hi.jsonl --max-english-tax 1.5 -t gpt-5
```

## Tokenizers

| `-t` name | Model family | How it counts |
|---|---|---|
| `gpt-5` (= `gpt-4o`, `o200k`) | GPT-5, GPT-4.1, GPT-4o, o3 | tiktoken `o200k_base`, exact |
| `gpt-4` (= `cl100k`) | GPT-4, GPT-3.5 | tiktoken `cl100k_base`, exact |
| `llama3`, `gemma3`, `qwen3`, `sarvam-m` | open models | Hugging Face `tokenizer.json`, exact, needs `[hf]` |
| `hf:<org>/<repo>` | any model on Hugging Face | same |
| `claude`, `claude:<model>` | Claude | Anthropic's token-counting API, needs `ANTHROPIC_API_KEY` |
| `gemini`, `gemini:<model>` | Gemini | Google's `countTokens` API, needs `GEMINI_API_KEY` |

The Claude and Gemini counters send your text to those providers and are only used when you ask for them.

## How it works

`bhashatax` reports two different taxes, because they answer different questions:

* **English tax** = tokens(your text) ÷ tokens(its English translation). How much more the same meaning
  costs. Needs a translation, from an `en` field or `--english`.
* **Script tax** = tokens(your text) ÷ tokens(the same words in Latin letters). How much of the cost comes
  from the writing system alone. Needs no translation, and it is the part you can sometimes remove.

The romanizer is a small, dependency-free transliterator for the nine Brahmic scripts in Unicode
(Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam). They share one
internal layout, so one table covers all nine. It writes the way people type on WhatsApp ("namaste",
"vanakkam", "dhanyavaad"), with Hindi-style schwa deletion ("kamal", not "kamala"), because that is
the romanized text an LLM is most likely to have seen. Urdu (Arabic script), Santali (Ol Chiki) and
Meitei (Meetei Mayek) are measured but not romanized.

## Limitations

* The built-in corpus is 55 sentences translated for this project. It shows the pattern; it is not a
  benchmark. Native-speaker corrections are very welcome.
* Script detection reports the script, not the language: Hindi and Marathi are both Devanagari.
* Romanized text is cheaper on some models, but models may understand it less well. Measure answer
  quality before you switch production traffic.
* Token counts are input tokens. Output tokens show the same pattern, and usually cost more.

## Contributing

Issues and PRs welcome, especially:

* corrections to the sample translations, and new languages (Assamese, Santali, Konkani, Maithili, …)
* more tokenizer presets (Krutrim, BharatGen, new Sarvam releases)
* real-world datasets you are allowed to share

```console
git clone https://github.com/aryan17o6/bhashatax && cd bhashatax
pip install -e ".[dev]" && pytest
```

## Related reading

* *The Indic Token Tax in 2026: Measuring Tokenizer Disparity and Its Cost for the Languages of India*
  ([arXiv:2611.13058](https://arxiv.org/abs/2611.13058)), a much larger study of the same problem.

## License

MIT © 2026 [Aryan Ojha](https://www.linkedin.com/in/aryan-ojha-a683b841a/)
