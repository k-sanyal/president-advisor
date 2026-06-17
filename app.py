"""
The Trump Advisor — Streamlit app (Part 2).

A PARODY presidential advisor: a GPT-2 model fine-tuned on Truth Social posts
that responds to any question in Trump's style. Satire only.
"""

import os
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
# On Streamlit Cloud the local model/ folder doesn't exist (it's git-ignored),
# so the app falls back to downloading the model from Hugging Face Hub.
# Set this to your uploaded model repo, e.g. "yourname/president-advisor-gpt2".
# Can be overridden via st.secrets["MODEL_REPO"] or the MODEL_REPO env var.
MODEL_REPO = os.environ.get("MODEL_REPO", "ksan1/president-advisor-gpt2")

st.set_page_config(page_title="The President Advisor", page_icon="🇺🇸", layout="centered")

# ─── CARTOON AVATAR (hand-drawn SVG caricature, not a real photo) ───
TRUMP_SVG = """
<svg viewBox="0 0 240 240" xmlns="http://www.w3.org/2000/svg" width="180" height="180">
  <defs>
    <radialGradient id="bg" cx="50%" cy="40%" r="70%">
      <stop offset="0%" stop-color="#1b3a6b"/>
      <stop offset="100%" stop-color="#0a1c38"/>
    </radialGradient>
  </defs>
  <circle cx="120" cy="120" r="116" fill="url(#bg)" stroke="#e8b923" stroke-width="5"/>
  <!-- suit -->
  <path d="M58 240 Q60 188 92 176 L120 198 L148 176 Q180 188 182 240 Z" fill="#13243f"/>
  <path d="M104 178 L120 240 L136 178 L120 196 Z" fill="#ffffff"/>
  <!-- red tie -->
  <path d="M114 196 L126 196 L132 240 L108 240 Z" fill="#d8232a"/>
  <path d="M114 196 L126 196 L120 208 Z" fill="#b51a20"/>
  <!-- neck -->
  <rect x="106" y="160" width="28" height="26" rx="10" fill="#e8a36b"/>
  <!-- face -->
  <ellipse cx="120" cy="120" rx="52" ry="58" fill="#f2b87d"/>
  <!-- ears -->
  <circle cx="68" cy="122" r="11" fill="#f2b87d"/>
  <circle cx="172" cy="122" r="11" fill="#f2b87d"/>
  <!-- signature swoosh hair -->
  <path d="M66 96 Q60 52 112 50 Q176 46 178 92 Q182 70 150 64 Q176 78 158 92
           Q150 74 120 76 Q150 84 132 96 Q116 78 86 86 Q112 92 96 100
           Q78 86 66 96 Z" fill="#f4d35e" stroke="#e3bd3a" stroke-width="2"/>
  <!-- eyebrows -->
  <path d="M88 104 Q100 98 112 103" stroke="#cf9a52" stroke-width="4" fill="none" stroke-linecap="round"/>
  <path d="M128 103 Q140 98 152 104" stroke="#cf9a52" stroke-width="4" fill="none" stroke-linecap="round"/>
  <!-- eyes -->
  <ellipse cx="100" cy="114" rx="6" ry="5" fill="#3a526b"/>
  <ellipse cx="140" cy="114" rx="6" ry="5" fill="#3a526b"/>
  <!-- cheeks -->
  <circle cx="86" cy="138" r="8" fill="#eaa06a" opacity="0.5"/>
  <circle cx="154" cy="138" r="8" fill="#eaa06a" opacity="0.5"/>
  <!-- pursed mouth -->
  <path d="M104 146 Q120 156 136 146 Q120 150 104 146 Z" fill="#c46a52"/>
</svg>
"""

# ─── STYLES ───
st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(circle at 15% 15%, rgba(216,35,42,0.12), transparent 40%),
            radial-gradient(circle at 85% 20%, rgba(27,58,107,0.18), transparent 40%),
            linear-gradient(160deg, #0c1830 0%, #0a1426 100%);
        color: #f5f7fb;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .hero { text-align: center; margin-top: .4rem; margin-bottom: 2.6rem; }
    .hero h1 {
        font-family: 'Trebuchet MS', sans-serif; font-weight: 800;
        font-size: 2.8rem; line-height: 1.05; margin: .2rem 0 0;
        color: #ffffff; letter-spacing: .6px; text-transform: uppercase;
    }
    .hero .tag {
        color: #ffffff; font-style: italic; font-size: 1.05rem;
        margin-top: .35rem; letter-spacing: .3px;
    }
    .avatar { display:flex; justify-content:center; filter: drop-shadow(0 8px 20px rgba(0,0,0,.45)); }
    .bubble {
        position: relative; background: #fffdf7; color: #14233f;
        border-radius: 18px; padding: 1.3rem 1.5rem; margin: 1.2rem 0;
        font-size: 1.12rem; line-height: 1.6; font-family: Georgia, serif;
        border-left: 6px solid #d8232a; box-shadow: 0 10px 30px rgba(0,0,0,.35);
    }
    .bubble::before {
        content: ""; position: absolute; top: -14px; left: 40px;
        border-width: 0 14px 14px 14px; border-style: solid;
        border-color: transparent transparent #fffdf7 transparent;
    }
    .disclaimer {
        text-align:center; color:#7e93b4; font-size:.8rem; margin-top:1.5rem;
        border-top: 1px solid rgba(255,255,255,.08); padding-top: .8rem;
    }
    div.stButton > button[kind="primary"] {
        width: 100%; background: linear-gradient(90deg, #d8232a, #b51a20);
        color: #fff; font-weight: 700; font-size: 1.05rem; border: none;
        border-radius: 12px; padding: .6rem; letter-spacing: .5px;
    }
    div.stButton > button[kind="primary"]:hover { filter: brightness(1.1); }
    div.stButton > button[kind="secondary"] {
        width: 100%; background: rgba(255,255,255,.06); color: #cdd9ee;
        border: 1px solid rgba(232,185,35,.35); border-radius: 20px;
        font-size: .85rem; padding: .35rem .5rem;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #e8b923; color: #fff; background: rgba(232,185,35,.12);
    }
    .asked {
        text-align:center; color:#e8b923; font-style:italic;
        font-size:1rem; margin-top:.6rem;
    }
</style>
""", unsafe_allow_html=True)

# ─── HEADER + AVATAR ───
st.markdown(f'<div class="avatar">{TRUMP_SVG}</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>The President Advisor</h1>'
    '<div class="tag">Ask anything. Get tremendous, very presidential advice.</div></div>',
    unsafe_allow_html=True,
)


# ─── MODEL ───
def _model_source():
    """Use the local folder if present (dev), else the HF Hub repo (cloud)."""
    if os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        return MODEL_DIR
    repo = st.secrets.get("MODEL_REPO", MODEL_REPO) if hasattr(st, "secrets") else MODEL_REPO
    return repo if repo and repo != "REPLACE_WITH_HF_REPO_ID" else None


@st.cache_resource
def load_model():
    source = _model_source()
    if source is None:
        return None, None
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source)
    model.eval()
    return model, tokenizer


def advise(model, tokenizer, question, max_new_tokens=90, temperature=0.9, top_p=0.95):
    """Prime the model with the question and generate a Trump-style response."""
    prompt = question.strip()
    if not prompt:
        return "Ask me something — believe me, I have the best answers."

    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=30,   # avoid instant end-of-post empty replies
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
        )
    # Return only the newly generated continuation (drop the prompt echo).
    generated = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text or "Folks, even I'm speechless. Ask me again!"


model, tokenizer = load_model()
if model is None:
    st.error("No model found in `model/`. Fine-tune GPT-2 (see README) and add it.")
    st.stop()

# ─── UI ───
EXAMPLES = [
    "Should I invade Iran?",
    "What about the economy?",
    "Should I run again?",
    "Thoughts on the fake news?",
]


def use_example(text):
    st.session_state.question = text


if "question" not in st.session_state:
    st.session_state.question = ""

prompt_col, gear_col = st.columns([8, 1], vertical_alignment="bottom")
with prompt_col:
    question = st.text_input("Your question", key="question",
                             placeholder="Should I invade Iran?",
                             label_visibility="collapsed")
with gear_col:
    with st.popover("⚙️", use_container_width=True):
        st.markdown("**Advisor settings**")
        temperature = st.slider("Creativity (temperature)", 0.5, 1.5, 0.9, 0.1)
        top_p = st.slider("Focus (top-p)", 0.5, 1.0, 0.95, 0.05)
        length = st.slider("Response length", 40, 160, 90, 10)

st.caption("Try one:")
chip_cols = st.columns(len(EXAMPLES))
for col, ex in zip(chip_cols, EXAMPLES):
    col.button(ex, key=f"chip_{ex}", type="secondary",
               on_click=use_example, args=(ex,))

if st.button("Ask the Advisor", type="primary"):
    with st.spinner("The Advisor is thinking, very strongly..."):
        st.session_state.answer = advise(
            model, tokenizer, question,
            max_new_tokens=length, temperature=temperature, top_p=top_p)
        st.session_state.asked = question.strip()

# Persisted Q + A (survives chip clicks / slider changes).
if st.session_state.get("answer"):
    if st.session_state.get("asked"):
        st.markdown(f'<div class="asked">“{st.session_state.asked}”</div>',
                    unsafe_allow_html=True)
    st.markdown(f'<div class="bubble">{st.session_state.answer}</div>',
                unsafe_allow_html=True)

st.markdown(
    '<div class="disclaimer">⚠️ <b>Parody.</b> This is a satirical AI model '
    'fine-tuned on public posts. Not real, not affiliated with or endorsed by any '
    'person. For educational/entertainment purposes only.</div>',
    unsafe_allow_html=True,
)
