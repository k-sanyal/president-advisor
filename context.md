# Trump Advisor — Project Context (Part 2)

## Overview
A parody "presidential advisor" that responds to any user prompt in Donald
Trump's writing style, by **fine-tuning a pretrained GPT-2** on his Truth Social
posts. The user types a question (e.g. "should I invade Iran?") and the app
continues in Trump's voice.

> Clearly-labeled **parody / educational** project. Not affiliated with, endorsed
> by, or representing any real person. Output is AI-generated satire.

## Connection to Part 1 (n-gram generator)
Part 1 trained a **from-scratch n-gram model**: tiny fixed 2-word context, no
semantic understanding, output drifts (loss plateaued ~4.5 / perplexity ~70).
This task needs something n-grams structurally cannot do — respond coherently in
a learned persona — so Part 2 moves up to a **pretrained Transformer (GPT-2)**
that we fine-tune, gaining long-range self-attention and semantic knowledge from
large-scale pretraining.

| | Part 1 (n-gram) | Part 2 (GPT-2) |
|---|---|---|
| Model | Feedforward, from scratch | Pretrained Transformer, fine-tuned |
| Context | 2 words | Up to 1024 tokens (attention) |
| Knowledge | None (only co-occurrence) | Pretrained on billions of words |
| Task | Free continuation | Style-conditioned response |

## Task Definition
- **Input:** a user prompt/question + sampling controls (temperature, top-p).
- **Output:** a Trump-style continuation. We *prime* the model with the question,
  so it riffs on the topic in his voice (style-conditioned generation, not a true
  chatbot — same intellectual honesty as Part 1's limits).

## Dataset
- **Source:** `Cameronk199/donald-trump-truth-social-posts` (Hugging Face).
- **Config used:** `derived_style_corpus` (~11,336 clean posts, `text` field).
  - Alt: `full_archive_posts` (~34,695 rows, noisier) if more data is wanted.
- **Format:** one post per row; we clean (URLs, RTs, mentions, whitespace),
  concatenate, and chunk into fixed-length token blocks for causal LM training.

## Approach
- **Model:** GPT-2 small (124M) from a pretrained checkpoint — fastest reliable
  fine-tune on free Colab T4. (DistilGPT2 fallback if speed-bound.)
- **Method:** causal language-model fine-tuning with the HuggingFace `Trainer`
  (GPT-2 tokenizer, blocked sequences, cross-entropy on next-token).
- **Generation:** sampling with temperature + top-p (nucleus); prompt-priming so
  the user's question conditions the output.

## File Structure
trump_advisor/
- context.md            # this file
- requirements.txt      # transformers, datasets, accelerate, torch, streamlit
- data_loader.py        # load + clean the Truth Social posts (Stage 1)
- finetune.py           # GPT-2 fine-tuning script (Stage 3)
- app.py                # Streamlit advisor UI (Stage 5)
- notebooks/            # Colab fine-tuning notebook (Stage 4)
- model/                # fine-tuned weights (git-ignored; ~500MB)

## Stages
- [x] Stage 0 — Setup (folder, deps, this doc)
- [ ] Stage 1 — Data loader (load + clean posts)
- [ ] Stage 2 — Tokenize + chunk into LM blocks
- [ ] Stage 3 — Fine-tune script (HF Trainer)
- [ ] Stage 4 — Colab notebook (GPU run, download model)
- [ ] Stage 5 — Streamlit app (load model, generate, disclaimer)
- [ ] Stage 6 — Polish
- [ ] Stage 7 — Deploy (model too big for git -> host on HF Hub)

## Key Notes / Risks
- Fine-tuned GPT-2 ~500MB: do NOT commit to git; host on HF Hub for deployment.
- Posts are statements, not Q&A -> the app conditions on the question via
  prompt-priming, not true dialogue.
- Keep the parody disclaimer visible in the UI.
