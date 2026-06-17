# The President Advisor 🇺🇸

A **parody** AI advisor that answers any question in Donald Trump's writing
style, powered by a GPT-2 model fine-tuned on public Truth Social posts.

> ⚠️ **Parody / educational project.** AI-generated satire only — not real, and
> not affiliated with or endorsed by any person.

## Live app
Deployed on Streamlit Cloud. The fine-tuned model is hosted on the
Hugging Face Hub (`ksan1/president-advisor-gpt2`) and downloaded at runtime.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The app loads the model from `model/` if present, otherwise downloads it from
the Hugging Face Hub.

## How it was built
- **Data:** `Cameronk199/donald-trump-truth-social-posts` (cleaned style corpus).
- **Model:** GPT-2 small, fine-tuned with the HuggingFace `Trainer` (see
  `finetune.py` / `notebooks/finetune_notebook.ipynb`, run on Colab GPU).
- **App:** Streamlit UI with temperature/top-p sampling and prompt-priming.

See `context.md` and `presentation_notes_part2.md` for full details.
