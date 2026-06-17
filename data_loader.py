"""
Data loading for the Trump Advisor (Part 2).

Loads Donald Trump Truth Social posts from Hugging Face, cleans them, and caches
a plain-text corpus (one post per line) for GPT-2 fine-tuning.

Run directly to build the cache:
    python data_loader.py
"""

import html
import os
import re

DATASET = "Cameronk199/donald-trump-truth-social-posts"
# 'derived_style_corpus' (~11k clean posts) is purpose-built for style modeling.
# Swap to 'full_archive_posts' (~34k, noisier) for more data.
CONFIG = "derived_style_corpus"

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CORPUS_PATH = os.path.join(DATA_DIR, "trump_corpus.txt")

# Minimum characters for a post to be kept (drop empty / one-word fragments).
MIN_CHARS = 20

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_RT_RE = re.compile(r"^\s*RT\b[:\s]*", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
# Collapse comma/space runs left behind after removing consecutive @mentions.
_COMMA_RUN_RE = re.compile(r"(?:,\s*){2,}")
_LEAD_PUNCT_RE = re.compile(r"^[\s:,;\-]+")


def clean_post(text):
    """Normalize a single post; return '' if it should be dropped."""
    if not text:
        return ""
    text = html.unescape(text)          # &amp; -> &, etc.
    text = _RT_RE.sub("", text)          # strip leading 'RT'
    text = _URL_RE.sub("", text)         # drop links
    text = _MENTION_RE.sub("", text)     # drop @handles
    text = _COMMA_RUN_RE.sub(", ", text)  # ", , ," -> ", "
    text = _WS_RE.sub(" ", text).strip()  # collapse whitespace/newlines
    text = _LEAD_PUNCT_RE.sub("", text)   # strip leftover leading punctuation
    if len(text) < MIN_CHARS:
        return ""
    return text


def load_posts():
    """Load raw posts from Hugging Face and return cleaned text strings."""
    from datasets import load_dataset

    ds = load_dataset(DATASET, CONFIG, split="train")
    cleaned = []
    seen = set()
    for row in ds:
        post = clean_post(row.get("text", ""))
        if post and post not in seen:   # de-duplicate
            seen.add(post)
            cleaned.append(post)
    return cleaned


def build_corpus(force=False):
    """Build (or load) the cleaned corpus, one post per line.

    Returns the list of cleaned posts. Re-downloads only if the cache is
    missing or force=True.
    """
    if os.path.exists(CORPUS_PATH) and not force:
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"Loading {DATASET} [{CONFIG}]...")
    posts = load_posts()

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(posts))

    word_count = sum(len(p.split()) for p in posts)
    print(f"  {len(posts):,} posts, {word_count:,} words -> {CORPUS_PATH}")
    return posts


if __name__ == "__main__":
    posts = build_corpus()
    print(f"\nLoaded {len(posts):,} cleaned posts.")
    for p in posts[:3]:
        print("  -", p[:120])
