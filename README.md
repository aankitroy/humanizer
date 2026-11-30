# Humanizer

A small web app that rewrites AI-written drafts so they read like a person wrote them. It runs locally with [npario/humanizer](https://huggingface.co/npario/humanizer) (Gemma-4 12B fine-tune, Apache-2.0), served by [Ollama](https://ollama.com). Nothing leaves your machine.

## Setup (once)

```bash
# 1. Model (2-bit file, 3.9 GB, ~6 GB RAM). Other sizes: see the model card.
mkdir -p models && curl -L -o models/humanizer-12b-IQ2_XS-QAT.gguf \
  https://huggingface.co/npario/humanizer/resolve/main/humanizer-12b-IQ2_XS-QAT.gguf
shasum -a 256 models/humanizer-12b-IQ2_XS-QAT.gguf
# expect 383e5ca8f1f48ab5f65013adbc1965fa70d1d1afa6c45d932c34b854e38edbb5

# 2. Register it with Ollama
cd models && ollama create humanizer -f Modelfile && cd ..

# 3. Python deps
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/uvicorn app:app --port 7861
```

Open http://localhost:7861.

## How it works

- The model is a text-completion model with a fixed prompt. `app.py` sends it byte for byte via Ollama's raw mode, with the sampling the authors evaluated (temperature 1.0, top-p 0.95, other samplers off). Don't edit `INSTR`/`SEP`; rewording them makes output worse.
- Long text is split at paragraph breaks into ~900-word pieces and rewritten piece by piece.
- If an English draft comes back in Chinese (a known quirk), that version is ranked last.
- Numbers missing from the rewrite are flagged under the output. Always proofread names, dates and figures.
- Each piece is sampled several times (1, 3 or 5 versions). Candidates are ranked by AI-typical phrases, wording copied verbatim from the draft, lost numbers and length drift; the best is shown first and you can switch between versions. **Try another version** samples a fresh set.
- llama.cpp (`brew install llama.cpp`) gives identical output if you prefer it to Ollama: `llama-server -m models/humanizer-12b-IQ2_XS-QAT.gguf -c 8192 -np 1`.

## Rule layers (applied to every version, then versions are re-ranked)

Order: humanizer model → **Fix AI tells** → **Voice** → **Style rules** → **all lowercase**.

- **Fix AI tells** (`tells.py`): the 26 patterns from [blader/humanizer](https://github.com/blader/humanizer) (MIT, copy in `styles/blader-humanizer-SKILL.md`). Mechanical ones are fixed (dashes, bold labels, emoji/arrows, Title Case headings, curly quotes, chatbot leftovers, staged openers like "Let's dive in", empty closers, "serves as" → "is", AI words like showcase/enhance/delve). Ones that need judgement ("not X but Y", triads, sayings, "experts say", uniform sentence length…) are detected, ranked down, and listed under the output.
- **Voice: Experienced Indian tech entrepreneur** (`style.py`): British/Indian spelling (organise, learnt, colour), ₹/Rs amounts in lakh/crore, Indian business English ("do let me know", "do reach out", "Regards,"), no announcement openers, intensifiers, exclamation marks, emoji or hashtags, contractions, and first-person versions ranked higher.
- **Style rules: My writing style** (`style.py`): banned hype words, ≤3 adverbs, short sentences, no dash pauses, no emoji. Translated from a private style skill; put your own skill files in `styles/private/` (git-ignored) and add a profile for them.
- **all lowercase**: everything in small letters except acronyms (AI, POS, Q3), URLs, emails and code.

Rules that need judgement (jargon, neat closing lines, claims nobody made) aren't checked automatically. Proofread for those. To add a voice or style, add a `StyleProfile` to `PROFILES` in `style.py`.

To use a bigger file (e.g. Q8_0 for best quality), download it, change `FROM` in `models/Modelfile`, and re-run `ollama create`.

## Credits and license

- App code: MIT, see `LICENSE`.
- Rewriting model: [npario/humanizer](https://huggingface.co/npario/humanizer) (Apache-2.0). Not included in this repo; download it as shown above.
- AI-tell rules in `tells.py`: based on [blader/humanizer](https://github.com/blader/humanizer) (MIT, © 2025 Siqi Chen). A copy of the skill and its license is in `styles/`.

This is a writing aid for making drafts read naturally. No tool can guarantee how an AI detector will score text, and it shouldn't be used to misrepresent authorship.
