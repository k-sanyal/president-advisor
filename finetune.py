"""
GPT-2 fine-tuning for the Trump Advisor (Part 2) - run in Google Colab (GPU).

Flow:
1. Build cleaned corpus (data_loader)
2. Tokenize with the GPT-2 tokenizer
3. Chunk into fixed-length LM blocks
4. Fine-tune GPT-2 (causal LM)
5. Save model + tokenizer

Stage 2 implements steps 1-3; Stage 3 adds the training loop.
"""

import os

MODEL_NAME = "gpt2"          # GPT-2 small (124M) - fast, reliable on Colab T4
BLOCK_SIZE = 128             # tokens per training example
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")


# ─── TOKENIZER ───
def get_tokenizer():
    """Load the GPT-2 tokenizer (pad token set to EOS for causal LM)."""
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# ─── CHUNKING (pure logic, unit-testable) ───
def group_into_blocks(token_lists, eos_id, block_size=BLOCK_SIZE):
    """Concatenate per-post token id lists (EOS-separated) into fixed blocks.

    Each post is followed by an EOS token so the model learns post boundaries.
    The flat stream is split into equal `block_size` chunks; the trailing
    remainder is dropped (standard for causal-LM block training).

    Returns a list of token-id lists, each of length `block_size`.
    """
    flat = []
    for ids in token_lists:
        flat.extend(ids)
        flat.append(eos_id)

    n_blocks = len(flat) // block_size
    return [flat[i * block_size:(i + 1) * block_size] for i in range(n_blocks)]


# ─── DATASET BUILD ───
def build_lm_dataset(posts, tokenizer, block_size=BLOCK_SIZE):
    """Tokenize cleaned posts and return a HF Dataset of LM blocks.

    Each example has input_ids, attention_mask, and labels (== input_ids;
    the Trainer shifts internally for next-token prediction).
    """
    from datasets import Dataset

    token_lists = [tokenizer(p)["input_ids"] for p in posts]
    blocks = group_into_blocks(token_lists, tokenizer.eos_token_id, block_size)

    return Dataset.from_dict({
        "input_ids": blocks,
        "attention_mask": [[1] * block_size for _ in blocks],
        "labels": [list(b) for b in blocks],
    })


# ─── TRAINING LOOP ───
def finetune(epochs=3, batch_size=8, lr=5e-5, block_size=BLOCK_SIZE,
             save_dir=MODEL_DIR):
    """Fine-tune GPT-2 on the cleaned Trump corpus and save the result.

    Saves the model + tokenizer to `save_dir` (loadable with
    AutoModelForCausalLM.from_pretrained / AutoTokenizer.from_pretrained).
    """
    import torch
    from transformers import (
        GPT2LMHeadModel, default_data_collator,
        Trainer, TrainingArguments,
    )
    from data_loader import build_corpus

    # 1. Data
    posts = build_corpus()
    print(f"Loaded {len(posts):,} posts")
    tokenizer = get_tokenizer()
    dataset = build_lm_dataset(posts, tokenizer, block_size)
    print(f"Built {len(dataset):,} training blocks of {block_size} tokens")

    # 2. Model
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.resize_token_embeddings(len(tokenizer))

    # Blocks are uniform length with labels already built (==input_ids), so the
    # default collator just stacks them into tensors. Trainer shifts internally.

    # 3. Trainer
    # Checkpoints live outside save_dir so the final model/ stays clean
    # (only the artifacts needed to load + serve the model).
    args = TrainingArguments(
        output_dir=os.path.join(os.path.dirname(__file__), "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        warmup_steps=100,
        weight_decay=0.01,
        logging_steps=50,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),   # speed up on GPU
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=default_data_collator,
    )

    # 4. Train + save
    trainer.train()
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved fine-tuned model + tokenizer -> {save_dir}")
    return save_dir


if __name__ == "__main__":
    finetune()
