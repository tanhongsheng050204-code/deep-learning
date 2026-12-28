"""Malay-English comment sentiment workbench (Hallmark Bloom UI). Run with: streamlit run app.py"""
import html
import math
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from display import COLORS, highlighted_words, to_csv
from inputs import MAX_CHARACTERS, MAX_ROWS, InputError, check_comment, guess_comment_column, read_csv
from onnx_predictor import LABELS, OnnxEnsembleModel, OnnxModelError, download_onnx_ensemble, resolve_model_tags

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
ENSEMBLE_DIR = Path(os.environ.get("ENSEMBLE_DIR", Path(__file__).resolve().parent.parent / "model_ensemble"))
DEFAULT_ENSEMBLE_REPO = "ttanhs/malay-english-sentiment-ensemble"
CACHE_VERSION = "r4-onnx-v3"  # bump to invalidate @st.cache_resource on Streamlit Cloud hot-reload
UNSURE_BELOW = 0.6  # below this, tell the user the model is not confident
EXAMPLES = {
    "Sarcasm": "Wah bagus sangat, jalan baru siap dah berlubang",
    "Gratitude": "Terima kasih abang bomba, cepat sampai tolong kami",
    "Complaint": "Banjir lagi, longkang tersumbat tapi tak ada orang peduli",
    "Code-mixed": "Servis kat kaunter ok lah, but waiting time gila lama",
    "Question": "What time does the road open tomorrow?",
}
EXAMPLE_CONTEXTS = {
    "Sarcasm": "Jalan raya baru diturap di Selangor",
    "Gratitude": "Operasi menyelamat mangsa banjir di Johor",
    "Complaint": "Hujan lebat melanda Shah Alam petang tadi",
    "Code-mixed": "Pembaharuan pasport di pejabat imigresen",
    "Question": "Penutupan jalan sementara sempena kerja pembaikan",
}

STYLE = """
<style>
/* Hallmark · bloom · redesign: full · scope: app */
:root {
  --bm-paper: #f8f5ef;
  --bm-sheet: #fdfbf7;
  --bm-paper-2: #f2ece2;
  --bm-paper-3: #eae2d5;
  --bm-ink: #2b1f18;
  --bm-ink-2: #4a3b31;
  --bm-muted: #756558;
  --bm-rule: #e2d8cc;
  --bm-rule-2: #cfc2b2;
  --bm-accent: #b9562e;
  --bm-accent-hi: #cf673c;
  --bm-accent-lo: #9b4320;
  --bm-accent-ink: #fdfbf7;
  --bm-accent-soft: rgba(185, 86, 46, 0.10);
  --bm-amber: #b77722;
  --bm-amber-soft: rgba(183, 119, 34, 0.12);
  --bm-neg: #b8472a;
  --bm-neu: #756a60;
  --bm-pos: #2c7a5b;
  --bm-font: "Plus Jakarta Sans", ui-sans-serif, system-ui, sans-serif;
  --bm-mono: "JetBrains Mono", ui-monospace, monospace;
  --bm-radius-card: 18px;
  --bm-radius-inner: 11px;
  --bm-radius-chip: 8px;
  --bm-radius-pill: 999px;
  --bm-shadow-card: 0 1px 2px rgba(43, 31, 24, 0.05), 0 18px 36px -22px rgba(43, 31, 24, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.85);
  --bm-shadow-btn: inset 0 1px 0.5px rgba(255, 255, 255, 0.42), 0 8px 18px -6px rgba(155, 67, 32, 0.48);
}

html, body { overflow-x: clip; }

.stApp {
  background-color: var(--bm-paper);
  background-image:
    radial-gradient(ellipse 46% 36% at 92% 3%, rgba(185, 86, 46, 0.09), transparent 68%),
    radial-gradient(ellipse 40% 34% at 6% 92%, rgba(204, 146, 68, 0.08), transparent 68%),
    linear-gradient(to right, rgba(43, 31, 24, 0.032) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(43, 31, 24, 0.032) 1px, transparent 1px);
  background-size: auto, auto, 36px 36px, 36px 36px;
  color: var(--bm-ink);
  font-family: var(--bm-font);
}

.block-container {
  max-width: 1140px;
  padding-top: 2rem !important;
  padding-bottom: 3rem !important;
}

/* Header shell */
.bm-header {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 1rem;
  padding-bottom: 1.1rem;
  border-bottom: 1px solid var(--bm-rule);
  margin-bottom: 0.75rem;
}
.bm-title {
  margin: 0;
  font-family: var(--bm-font);
  font-size: clamp(1.75rem, 3vw, 2.35rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.08;
  color: var(--bm-ink);
  overflow-wrap: break-word;
}
.bm-subtitle {
  margin: 0.4rem 0 0 0;
  font-size: 0.96rem;
  line-height: 1.5;
  color: var(--bm-muted);
  max-width: 44rem;
}
.bm-badge-col {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 0.25rem;
}
.bm-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.35rem 0.75rem;
  background: var(--bm-sheet);
  border: 1px solid var(--bm-rule-2);
  border-radius: var(--bm-radius-chip);
  box-shadow: 0 1px 2px rgba(43, 31, 24, 0.05), inset 0 1px 0 rgba(255, 255, 255, 0.9);
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--bm-ink);
}
.bm-badge code {
  font-family: var(--bm-mono);
  font-size: 0.72rem;
  color: var(--bm-accent);
  background: var(--bm-accent-soft);
  padding: 0.1rem 0.4rem;
  border-radius: 5px;
}
.bm-badge-sub {
  font-size: 0.74rem;
  color: var(--bm-muted);
}

/* Raised Bloom cards */
.bm-card {
  background: var(--bm-sheet);
  border: 1px solid var(--bm-rule);
  border-radius: var(--bm-radius-card);
  box-shadow: var(--bm-shadow-card);
  padding: 1.4rem 1.5rem;
}
.bm-card + .bm-card { margin-top: 1rem; }

/* Streamlit bordered containers styled as Bloom surfaces */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--bm-sheet);
  border: 1px solid var(--bm-rule) !important;
  border-radius: var(--bm-radius-card) !important;
  box-shadow: var(--bm-shadow-card);
  padding: 0.35rem 0.5rem;
}

/* Tactile Bloom controls */
.stButton button, .stFormSubmitButton button, .stDownloadButton button {
  border-radius: var(--bm-radius-pill) !important;
  font-family: var(--bm-font) !important;
  font-weight: 500 !important;
  border-color: var(--bm-rule-2) !important;
  background: var(--bm-sheet) !important;
  color: var(--bm-ink) !important;
  box-shadow: 0 1px 2px rgba(43, 31, 24, 0.05), inset 0 1px 0 rgba(255, 255, 255, 0.9);
  transition: transform 130ms ease-out, border-color 140ms ease-out, background-color 140ms ease-out !important;
}
.stButton button:hover, .stDownloadButton button:hover {
  border-color: var(--bm-accent) !important;
  color: var(--bm-accent) !important;
  transform: translateY(-1px);
}
.stButton button:focus-visible, .stFormSubmitButton button:focus-visible, .stDownloadButton button:focus-visible {
  outline: 2px solid var(--bm-accent) !important;
  outline-offset: 2px !important;
}
button[kind^="primary"] {
  background: linear-gradient(180deg, var(--bm-accent-hi) 0%, var(--bm-accent) 100%) !important;
  border-color: var(--bm-accent-lo) !important;
  color: var(--bm-accent-ink) !important;
  font-weight: 600 !important;
  box-shadow: var(--bm-shadow-btn) !important;
}
button[kind^="primary"]:hover {
  background: linear-gradient(180deg, #d87044 0%, var(--bm-accent-hi) 100%) !important;
  color: var(--bm-accent-ink) !important;
  transform: translateY(-1px);
}
button[kind^="primary"]:active { transform: translateY(1px); }

/* Inputs */
textarea, input[type="text"] {
  background: var(--bm-paper-2) !important;
  border-radius: var(--bm-radius-inner) !important;
  color: var(--bm-ink) !important;
  font-family: var(--bm-font) !important;
}

/* Tabs */
button[data-baseweb="tab"] {
  font-family: var(--bm-font) !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
  color: var(--bm-muted) !important;
  padding: 0.6rem 0.25rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--bm-ink) !important;
}

/* Diagnostic stage internals */
.bm-label {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--bm-muted);
}
.bm-mono {
  font-family: var(--bm-mono);
  font-variant-numeric: tabular-nums;
}
.bm-verdict-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding-bottom: 1.15rem;
  border-bottom: 1px solid var(--bm-rule);
}
.bm-verdict {
  font-family: var(--bm-font);
  font-size: clamp(2.1rem, 4vw, 2.75rem);
  font-weight: 700;
  letter-spacing: -0.035em;
  line-height: 1.05;
  margin-top: 0.2rem;
}
.bm-verdict-note {
  font-size: 0.82rem;
  color: var(--bm-muted);
  margin-top: 0.3rem;
}
.bm-ring-wrap {
  position: relative;
  width: 82px;
  height: 82px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.bm-ring-center {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
}
.bm-ring-pct {
  font-family: var(--bm-mono);
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--bm-ink);
  line-height: 1;
}
.bm-ring-sub {
  font-size: 0.66rem;
  color: var(--bm-muted);
  margin-top: 2px;
}

/* Segmented probability bar */
.bm-spectrum-wrap { margin-top: 1.1rem; }
.bm-spectrum {
  display: flex;
  height: 11px;
  width: 100%;
  border-radius: var(--bm-radius-chip);
  overflow: hidden;
  background: var(--bm-paper-3);
  gap: 2px;
}
.bm-prob-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.5rem;
  margin-top: 0.65rem;
}
.bm-prob-pill {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.42rem 0.65rem;
  background: var(--bm-paper-2);
  border-radius: var(--bm-radius-chip);
  font-size: 0.8rem;
}

/* Sarcasm thermometer */
.bm-sarc {
  margin-top: 1.05rem;
  padding: 0.85rem 1rem;
  border-radius: var(--bm-radius-inner);
  border: 1px solid var(--bm-rule);
  background: var(--bm-paper-2);
}
.bm-sarc--hot {
  background: var(--bm-amber-soft);
  border-color: rgba(183, 119, 34, 0.36);
}
.bm-sarc-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.4rem;
  font-size: 0.86rem;
  color: var(--bm-ink);
}
.bm-sarc-track {
  position: relative;
  height: 8px;
  width: 100%;
  border-radius: var(--bm-radius-pill);
  background: var(--bm-paper-3);
  margin: 0.55rem 0 0.35rem;
}
.bm-sarc-fill {
  height: 100%;
  border-radius: var(--bm-radius-pill);
}
.bm-sarc-tick {
  position: absolute;
  top: -3px;
  bottom: -3px;
  width: 2px;
  background: var(--bm-ink);
}
.bm-sarc-scale {
  display: flex;
  justify-content: space-between;
  font-size: 0.72rem;
  color: var(--bm-muted);
}

/* Guardrail notice */
.bm-notice {
  margin-top: 0.75rem;
  padding: 0.65rem 0.85rem;
  border-radius: var(--bm-radius-inner);
  border: 1px solid var(--bm-rule-2);
  background: var(--bm-paper-2);
  font-size: 0.82rem;
  color: var(--bm-ink-2);
}

/* Inline word-delta attribution tokens */
.bm-xai-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.4rem;
  margin-bottom: 0.75rem;
}
.bm-xai-title {
  font-size: 0.98rem;
  font-weight: 600;
  color: var(--bm-ink);
}
.words {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  line-height: 1.25;
  overflow-wrap: anywhere;
}
.words .tok, .words .against {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  padding: 0.3rem 0.55rem 0.35rem;
  border-radius: var(--bm-radius-chip);
  border: 1px solid transparent;
  background: var(--bm-paper-2);
}
.words .tok-flat {
  background: transparent;
}
.words .tok-w {
  font-size: 0.92rem;
  font-weight: 500;
  color: var(--bm-ink);
}
.words .tok-d {
  font-family: var(--bm-mono);
  font-size: 0.68rem;
  color: var(--bm-muted);
  margin-top: 1px;
}
.words .against {
  background: var(--bm-paper-2);
  border-bottom: 2px dashed var(--bm-ink-2);
  border-radius: var(--bm-radius-chip) var(--bm-radius-chip) 0 0;
}
.words .against .tok-w { color: var(--bm-muted); }

/* Empty state & KPI cards */
.bm-empty {
  text-align: left;
  padding: 2rem 1.6rem;
}
.bm-empty h3 {
  margin: 0 0 0.45rem;
  font-size: 1.15rem;
  font-weight: 600;
  color: var(--bm-ink);
}
.bm-empty p {
  margin: 0;
  font-size: 0.9rem;
  line-height: 1.6;
  color: var(--bm-muted);
}
.bm-kpi-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.9rem;
  margin-bottom: 1rem;
}
.bm-kpi {
  background: var(--bm-sheet);
  border: 1px solid var(--bm-rule);
  border-radius: var(--bm-radius-card);
  box-shadow: var(--bm-shadow-card);
  padding: 1.15rem 1.25rem;
}
.bm-kpi-val {
  font-family: var(--bm-mono);
  font-size: 2rem;
  font-weight: 600;
  letter-spacing: -0.03em;
  line-height: 1.15;
  margin-top: 0.3rem;
}
.bm-kpi-sub {
  font-size: 0.78rem;
  color: var(--bm-muted);
  margin-top: 0.25rem;
}

@media (max-width: 700px) {
  .bm-badge-col { align-items: flex-start; }
  .bm-kpi-grid { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition-duration: 0.01ms !important; }
}
</style>
"""


@st.cache_resource(show_spinner="Loading 5-State ONNX INT8 model. This happens once.")
def load_onnx_ensemble(folder, modified, model_tags, version=CACHE_VERSION):
    return OnnxEnsembleModel(folder, model_tags=model_tags)


@st.cache_resource(show_spinner="Downloading 5-State ONNX INT8 model (569 MB). This takes ~20–40 seconds.")
def fetch_onnx_ensemble(repo, folder, model_tags, version=CACHE_VERSION):
    download_onnx_ensemble(repo, folder, setting("HF_TOKEN"), model_tags=model_tags)


@st.cache_resource(show_spinner="Loading the model. This happens once.")
def load_model(folder, modified, version=CACHE_VERSION):  # `modified` & `version` reload when files/code change
    from predictor import SentimentModel
    return SentimentModel(folder)


def setting(name):
    """Reads a value from the hosting site's secrets, or from an environment variable."""
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except FileNotFoundError:  # no secrets file, which is normal on your own computer
        return os.environ.get(name)


@st.cache_resource(show_spinner="Downloading the model (1.1 GB). This can take a few minutes.")
def fetch_model(repo, folder, version=CACHE_VERSION):
    from download import download_model
    download_model(repo, folder, setting("HF_TOKEN"))


def get_model():
    # On hosted Streamlit Cloud (MODEL_REPO set & no explicit local MODEL_DIR override),
    # default to our zero-Torch 5-state ONNX INT8 backend unless DISABLE_ONNX_ENSEMBLE is set.
    explicit_local = bool(os.environ.get("MODEL_DIR"))
    repo = setting("MODEL_REPO")
    ensemble_repo = setting("ENSEMBLE_REPO") or (
        DEFAULT_ENSEMBLE_REPO if (repo and not explicit_local and not setting("DISABLE_ONNX_ENSEMBLE")) else None
    )
    if ensemble_repo:
        try:
            model_tags = resolve_model_tags(setting("ONNX_MODELS"))
            fetch_onnx_ensemble(ensemble_repo, str(ENSEMBLE_DIR), model_tags, CACHE_VERSION)
            mfile = ENSEMBLE_DIR / "ensemble_results.json"
            return load_onnx_ensemble(
                str(ENSEMBLE_DIR),
                mfile.stat().st_mtime if mfile.exists() else 0,
                model_tags,
                CACHE_VERSION,
            )
        except OnnxModelError as error:
            st.warning(f"Falling back to single XLM-T model ({error})")

    from predictor import ModelError
    weights = MODEL_DIR / "model.safetensors"
    sarc_head = MODEL_DIR / "sarcasm_head.safetensors"
    res_file = MODEL_DIR / "results.json"
    try:
        if repo:
            fetch_model(repo, str(MODEL_DIR), CACHE_VERSION)
        stamp = (
            weights.stat().st_mtime if weights.exists() else 0,
            sarc_head.stat().st_mtime if sarc_head.exists() else 0,
            res_file.stat().st_mtime if res_file.exists() else 0,
        )
        return load_model(str(MODEL_DIR), stamp, CACHE_VERSION)
    except ModelError as error:
        st.error(f"**The app has no usable model yet.** {error}")
        if not repo:
            st.markdown(f"""
1. Download the trained model from the link in `README.md`.
2. Put the model files directly inside `{MODEL_DIR}`.
3. Refresh this page.
""")
        st.stop()


def render_diagnostic_stage(result, model):
    probabilities = result["probabilities"]
    best = max(range(len(LABELS)), key=lambda i: probabilities[i])
    label, confidence = LABELS[best], probabilities[best]
    color = COLORS[label]
    temp = getattr(model, "temperature", 1.0)
    used_ctx = result.get("used_context", False)

    radius = 33
    circ = 2 * math.pi * radius
    offset = circ * (1.0 - max(0.0, min(1.0, confidence)))
    sub_note = (
        "Uncertain (&lt;60%) — read the comment carefully before relying on it."
        if confidence < UNSURE_BELOW
        else ("Context-aware calibrated prediction" if used_ctx else f"Calibrated prediction (T = {temp:.2f})")
    )

    p_neg, p_neu, p_pos = [max(0.0, min(1.0, p)) * 100 for p in probabilities]

    sarc_html = ""
    sarc_prob = result.get("sarcasm_probability")
    sarc_threshold = result.get("sarcasm_threshold", 0.5)
    if sarc_prob is not None:
        sarc_pct = max(0.0, min(1.0, sarc_prob)) * 100
        thresh_pct = max(5.0, min(95.0, sarc_threshold * 100))
        is_hot = sarc_prob >= sarc_threshold
        hot_cls = " bm-sarc--hot" if is_hot else ""
        fill_color = "var(--bm-amber)" if is_hot else "var(--bm-neu)"
        if is_hot:
            head_txt = f"<strong>Sarcasm likely ({sarc_prob:.0%}).</strong> Positive-sounding words in sarcastic comments are often meant as complaints."
        else:
            head_txt = f"<strong>Low sarcasm signal ({sarc_prob:.0%}).</strong> No strong irony cue detected."
        sarc_html = f"""
        <div class="bm-sarc{hot_cls}">
          <div class="bm-sarc-head">
            <span>{head_txt}</span>
            <span class="bm-mono" style="font-weight: 600; color: {fill_color};">{sarc_prob:.0%}</span>
          </div>
          <div class="bm-sarc-track">
            <div class="bm-sarc-fill" style="width: {sarc_pct:.1f}%; background: {fill_color};"></div>
            <div class="bm-sarc-tick" style="left: {thresh_pct:.0f}%;" title="Trigger threshold ({sarc_threshold:.0%})"></div>
          </div>
          <div class="bm-sarc-scale">
            <span>Literal (0%)</span>
            <span>Trigger ({sarc_threshold:.0%})</span>
            <span>Sarcastic (100%)</span>
          </div>
        </div>
        """

    cutoff_html = ""
    if result["cut_off"]:
        cutoff_html = '<div class="bm-notice">This comment is longer than the model can read, so the end was ignored.</div>'

    st.html(f"""
    <div class="bm-card">
      <div class="bm-verdict-row">
        <div>
          <div class="bm-label">The model reads this as</div>
          <div class="bm-verdict" style="color: {color};">{label.title()}</div>
          <div class="bm-verdict-note">{sub_note}</div>
        </div>
        <div class="bm-ring-wrap" aria-label="{confidence:.0%} model confidence">
          <svg width="82" height="82" viewBox="0 0 82 82" style="transform: rotate(-90deg);">
            <circle cx="41" cy="41" r="{radius}" fill="none" stroke="var(--bm-rule)" stroke-width="6.5" />
            <circle cx="41" cy="41" r="{radius}" fill="none" stroke="{color}" stroke-width="6.5"
                    stroke-linecap="round" stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}" />
          </svg>
          <div class="bm-ring-center">
            <span class="bm-ring-pct">{confidence:.0%}</span>
            <span class="bm-ring-sub">conf</span>
          </div>
        </div>
      </div>

      <div class="bm-spectrum-wrap">
        <div class="bm-spectrum">
          <div style="width: {p_neg:.1f}%; background: {COLORS['negative']};"></div>
          <div style="width: {p_neu:.1f}%; background: {COLORS['neutral']};"></div>
          <div style="width: {p_pos:.1f}%; background: {COLORS['positive']};"></div>
        </div>
        <div class="bm-prob-grid">
          <div class="bm-prob-pill">
            <span style="color: {COLORS['negative']}; font-weight: 600;">Negative</span>
            <span class="bm-mono">{p_neg:.0f}%</span>
          </div>
          <div class="bm-prob-pill">
            <span style="color: {COLORS['neutral']}; font-weight: 600;">Neutral</span>
            <span class="bm-mono">{p_neu:.0f}%</span>
          </div>
          <div class="bm-prob-pill">
            <span style="color: {COLORS['positive']}; font-weight: 600;">Positive</span>
            <span class="bm-mono">{p_pos:.0f}%</span>
          </div>
        </div>
      </div>
      {sarc_html}
      {cutoff_html}
    </div>
    """)

    influence = result["influence"]
    if not influence:
        body_xai = '<p style="margin:0; font-size:0.88rem; color: var(--bm-muted);">Word attribution needs at least two words.</p>'
    else:
        marked = highlighted_words(influence, label)
        if marked:
            body_xai = (
                marked
                + f'<p style="margin:0.75rem 0 0; font-size:0.78rem; color: var(--bm-muted); line-height:1.5;">'
                f'Shaded words pushed the model toward {html.escape(label)}; dashed words pushed against it. '
                f'Numbers show the leave-one-out probability shift when each word is removed.</p>'
            )
        else:
            body_xai = '<p style="margin:0; font-size:0.88rem; color: var(--bm-muted);">No single word made a real difference to this result.</p>'

    st.html(f"""
    <div class="bm-card">
      <div class="bm-xai-head">
        <span class="bm-xai-title">Which words mattered</span>
        <span class="bm-label">Leave-one-out influence</span>
      </div>
      {body_xai}
    </div>
    """)

    if influence:
        with st.expander("See exact word influence table"):
            st.dataframe(
                pd.DataFrame(influence, columns=["Word", "Influence"]),
                hide_index=True,
                width="stretch",
                column_config={
                    "Influence": st.column_config.NumberColumn(
                        format="percent",
                        help=f"Change in the {label} probability due to this word",
                    )
                },
            )


def single_comment(model):
    left, right = st.columns([5, 7], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("**Sample comments**")
            with st.container(horizontal=True):
                for name, text in EXAMPLES.items():
                    st.button(
                        f"Try: {name}",
                        key=f"example_{name}",
                        on_click=lambda text=text, name=name: st.session_state.update(
                            comment=text,
                            context="",
                            sample_name=name,
                            result=None,
                        ),
                    )

            with st.form("single", border=False):
                comment = st.text_area(
                    "Public comment",
                    key="comment",
                    height=135,
                    placeholder="Contoh: jalan ni dah lama rosak, bila nak baiki?",
                    help=f"Malay, English, or code-mixed text (up to {MAX_CHARACTERS:,} characters).",
                )
                context = ""
                if getattr(model, "supports_context", False):
                    context = st.text_input(
                        "Post or topic context (optional)",
                        key="context",
                        placeholder="e.g. Jalan raya baru diturap di Selangor — helps on short replies & sarcasm",
                        help="Leave blank to classify the comment on its own.",
                    )
                submitted = st.form_submit_button("Check sentiment", type="primary", use_container_width=True)

            if getattr(model, "supports_context", False):
                sample_key = st.session_state.get("sample_name")
                if sample_key and sample_key in EXAMPLE_CONTEXTS:
                    ctx_hint = EXAMPLE_CONTEXTS[sample_key]
                    st.button(
                        f"Fill sample context: {ctx_hint[:38]}",
                        key="fill_sample_ctx",
                        on_click=lambda c=ctx_hint: st.session_state.update(context=c),
                    )

            temp = getattr(model, "temperature", 1.0)
            st.caption(f"Calibrated 5-state inference (T = {temp:.2f}). Up to {MAX_CHARACTERS:,} characters.")

    if submitted:
        st.session_state.result = None
        try:
            text = check_comment(comment)
        except InputError as error:
            with right:
                st.error(str(error))
            return
        model_input = model.format_with_context(text, context=context) if hasattr(model, "format_with_context") else text
        with right:
            with st.spinner("Reading the comment and measuring word influence..."):
                probabilities_batch, sarc_batch = model.predict_with_sarcasm([model_input])
                probabilities = probabilities_batch[0]
                st.session_state.result = {
                    "probabilities": probabilities,
                    "sarcasm_probability": sarc_batch[0] if sarc_batch is not None else None,
                    "sarcasm_threshold": getattr(model, "sarcasm_threshold", 0.5),
                    "cut_off": model.is_cut_off(model_input),
                    "used_context": bool(getattr(model, "supports_context", False) and context.strip()),
                    "influence": (
                        model.explain(text, probabilities, context=context)
                        if getattr(model, "supports_context", False)
                        else model.explain(text, probabilities)
                    ),
                }

    with right:
        if st.session_state.get("result"):
            render_diagnostic_stage(st.session_state.result, model)
        else:
            st.html("""
            <div class="bm-card bm-empty">
              <div class="bm-label" style="margin-bottom: 0.45rem;">Diagnostic stage</div>
              <h3>Ready to inspect a comment</h3>
              <p>
                Pick a sample on the left or paste any Malay, English, or code-mixed comment, then press
                <strong>Check sentiment</strong>. You will see calibrated class probabilities, a live sarcasm
                thermometer, and word-by-word attribution scores right here.
              </p>
            </div>
            """)


def classify_table(model, comments, contexts=None):
    """One row per comment. Unusable comments are kept, with the reason."""
    rows, usable = [], []
    ctx_iter = contexts if contexts is not None else [None] * len(comments)
    for comment, ctx in zip(comments, ctx_iter):
        row = {"comment": comment, "sentiment": "skipped", "confidence": None,
               **{label: None for label in LABELS}, "note": ""}
        try:
            cleaned = check_comment(comment)
            formatted = model.format_with_context(cleaned, context=ctx) if hasattr(model, "format_with_context") else cleaned
            usable.append((row, formatted))
        except InputError as error:
            row["note"] = str(error)
        rows.append(row)
    if usable:
        bar = st.progress(0.0, "Reading the comments")
        predictions, sarc_predictions = model.predict_with_sarcasm(
            [text for _, text in usable],
            on_progress=lambda done: bar.progress(done, "Reading the comments"),
        )
        bar.empty()
        for idx, ((row, _), probabilities) in enumerate(zip(usable, predictions)):
            row.update(zip(LABELS, probabilities), confidence=max(probabilities),
                       sentiment=LABELS[probabilities.index(max(probabilities))])
            notes = []
            if row["confidence"] < UNSURE_BELOW:
                notes.append("Unsure, check by hand")
            if sarc_predictions is not None:
                sarc_prob = sarc_predictions[idx]
                row["sarcasm"] = sarc_prob
                if sarc_prob >= getattr(model, "sarcasm_threshold", 0.5):
                    notes.append("Sarcasm likely")
            row["note"] = "; ".join(notes)
    return pd.DataFrame(rows)


def many_comments(model):
    with st.container(border=True):
        st.markdown("**Batch CSV classification**")
        st.caption(f"Upload a CSV file with one comment per row (up to {MAX_ROWS:,} rows). Exported CSVs are protected against Excel formula injection.")
        upload = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
    if upload is None:
        st.session_state.pop("table", None)
        return
    try:
        table = read_csv(upload.getvalue())
    except InputError as error:
        st.error(str(error))
        return

    c1, c2 = st.columns(2)
    with c1:
        column = st.selectbox("Which column holds the comments?", table.columns,
                              index=guess_comment_column(table.columns))
    context_column = None
    with c2:
        if getattr(model, "supports_context", False):
            ctx_options = ["(None — comment only)", *table.columns]
            picked_ctx = st.selectbox("Optional post / topic context column", ctx_options, index=0)
            if picked_ctx != ctx_options[0]:
                context_column = picked_ctx
    # st.text, not st.caption: an uploaded comment must not be shown as Markdown links or images.
    st.text(f"First comment: {str(table[column].iloc[0])[:150] or '(empty)'}")
    source = (upload.file_id, column, context_column)
    if st.button(f"Check {len(table):,} comments", type="primary"):
        ctx_series = table[context_column] if context_column else None
        st.session_state.table = (source, classify_table(model, table[column], contexts=ctx_series))
    saved_source, results = st.session_state.get("table", (None, None))
    if saved_source != source:  # nothing yet, or results from another file or column
        return

    done = results[results["sentiment"] != "skipped"]
    skipped = len(results) - len(done)
    if done.empty:
        st.error("None of these rows has a usable comment. Is it the right column?")
    else:
        kpi_cards = []
        for label in LABELS:
            count = int((done["sentiment"] == label).sum())
            pct = f"{count / len(done):.0%}"
            kpi_cards.append(
                f'<div class="bm-kpi">'
                f'<div class="bm-label">{label.title()}</div>'
                f'<div class="bm-kpi-val" style="color: {COLORS[label]};">{pct}</div>'
                f'<div class="bm-kpi-sub">{count:,} comments</div>'
                f'</div>'
            )
        st.html(f'<div class="bm-kpi-grid">{"".join(kpi_cards)}</div>')
    unsure = int((done["confidence"] < UNSURE_BELOW).sum())
    st.caption(f"{len(done):,} checked, {unsure:,} unsure, {skipped:,} skipped.")

    shown = st.pills("Filter by verdict", [*LABELS, "skipped"], selection_mode="multi",
                     format_func=str.title, help="Choose none to see everything")
    view = results[results["sentiment"].isin(shown)] if shown else results
    percent = st.column_config.NumberColumn(format="percent")
    col_cfg = {"comment": st.column_config.TextColumn(width="large"),
               "confidence": percent, **{label: percent for label in LABELS}}
    if "sarcasm" in view.columns:
        col_cfg["sarcasm"] = percent
    st.dataframe(view, hide_index=True, width="stretch", column_config=col_cfg)
    st.download_button("Download results (CSV)", to_csv(results),
                       "sentiment_results.csv", "text/csv")


def about(model):
    config, history = model.results["config"], model.results["history"]
    best = next(row for row in history if row["epoch"] == model.results["best_epoch"])
    test = model.test_results
    macro_f1 = test["macro_f1"] if test else best["val_macro_f1"]
    accuracy = test["accuracy"] if test else best["val_accuracy"]
    val_post_acc = model.results.get("val_post_accuracy", best["val_accuracy"])
    val_post_f1 = model.results.get("val_post_macro_f1", best["val_macro_f1"])
    val_cmt_acc = model.results.get("val_comment_accuracy")

    val_sub = f"{val_post_f1:.3f} macro-F1" + (f" ({val_cmt_acc:.1%} bare)" if val_cmt_acc else "")
    st.html(f"""
    <div class="bm-kpi-grid">
      <div class="bm-kpi">
        <div class="bm-label">Live model validation (n = 828)</div>
        <div class="bm-kpi-val" style="color: var(--bm-accent);">{val_post_acc:.1%}</div>
        <div class="bm-kpi-sub">{val_sub}</div>
      </div>
      <div class="bm-kpi">
        <div class="bm-label">Locked held-out test (46 unseen posts)</div>
        <div class="bm-kpi-val" style="color: var(--bm-ink);">{accuracy:.1%}</div>
        <div class="bm-kpi-sub">{macro_f1:.3f} macro-F1 (70.3% with 2-model ensemble)</div>
      </div>
      <div class="bm-kpi">
        <div class="bm-label">Round 4 A100 4-family ceiling</div>
        <div class="bm-kpi-val" style="color: var(--bm-pos);">78.5%</div>
        <div class="bm-kpi-sub">0.768 macro-F1 (84.2% clean subset)</div>
      </div>
    </div>
    """)

    extras = []
    if getattr(model, "has_sarcasm_head", False):
        extras.append("sarcasm warning active")
    if getattr(model, "supports_context", False):
        extras.append("optional post context supported")
    temp = getattr(model, "temperature", 1.0)
    if abs(temp - 1.0) > 1e-3:
        extras.append(f"temperature calibrated (T={temp:.2f})")
    extra_text = f" ({', '.join(extras)})" if extras else ""
    st.caption(f"Active model: {config['name']}, fine-tuned from {config['model']}{extra_text}.")

    with st.container(border=True):
        st.markdown("**Research & deployment progression (Rounds 1–4, exact NB02 split)**")
        st.dataframe(
            pd.DataFrame([
                {"Tier": "Round 1 Baseline (mDistilBERT)", "Val Acc": "66.4%", "Val Macro-F1": "0.632", "Size": "0.54 GB"},
                {"Tier": "Round 1 Deployed (XLM-T)", "Val Acc": "71.7%", "Val Macro-F1": "0.698", "Size": "1.10 GB"},
                {"Tier": "Round 3 A100 Ensemble (XLM-T + XLM-R-Large)", "Val Acc": "76.0%", "Val Macro-F1": "0.740", "Size": "3.35 GB"},
                {"Tier": "Round 4 Distilled XLM-T Student (Multi-view)", "Val Acc": "74.5%", "Val Macro-F1": "0.730", "Size": "1.10 GB"},
                {"Tier": "Live App: 568M 5-State BGE-M3 (ONNX INT8)", "Val Acc": "75.5%", "Val Macro-F1": "0.736", "Size": "0.57 GB"},
                {"Tier": "2-Model 5-State ONNX INT8 Ensemble (4+ GB RAM)", "Val Acc": "77.1%", "Val Macro-F1": "0.754", "Size": "1.13 GB"},
                {"Tier": "Round 4 4-Family Teacher Ensemble (Comment-only)", "Val Acc": "77.2%", "Val Macro-F1": "0.749", "Size": "~23.4B"},
                {"Tier": "Round 4 4-Family Teacher Ensemble (Context-aware)", "Val Acc": "78.5%", "Val Macro-F1": "0.768", "Size": "~23.4B"},
                {"Tier": "Round 4 Clean-Subset Bayes Ceiling (excl. 6.6% label noise)", "Val Acc": "84.2%", "Val Macro-F1": "—", "Size": "~23.4B"},
            ]),
            hide_index=True,
            width="stretch",
        )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**What it can get wrong**")
            st.markdown("""
- **Sarcasm:** praise meant as a complaint can still be hard without thread context; always check the sarcasm gauge.
- **Emojis:** carry little meaning here because emojis were damaged into `??` in the published Zenodo dataset.
- **Domain scope:** trained on Latin-script Malay and English comments about Malaysian public security (floods, roads, scams, economy).
- **Confidence is not proof:** a model can be confident and wrong.
""")
    with c2:
        with st.container(border=True):
            st.markdown("**Use it responsibly**")
            st.markdown("""
- Use it to observe aggregate public sentiment patterns, not to judge, report, or penalise individuals.
- Have a human review the underlying comments before making operational or policy decisions.
- Do not paste private or identifying personal data. Comments sent to this web link are processed in memory and not stored.
""")
    st.caption("Training data: Md Suhaimin and Ahmad Hijazi, 2024, Zenodo, doi:10.5281/zenodo.11642494 (CC BY 4.0).")


st.set_page_config("Malay-English Sentiment Workbench", page_icon=":material/forum:", layout="wide")
st.html(STYLE)
sentiment_model = get_model()

if getattr(sentiment_model, "supports_context", False):
    active_tags = getattr(sentiment_model, "active_tags", ())
    chip_name = "1.13B Ensemble" if len(active_tags) > 1 else "568M BGE-M3"
    chip_tag = "ONNX INT8"
    chip_sub = "Post context & sarcasm active"
else:
    chip_name = "278M XLM-T"
    chip_tag = "PyTorch"
    chip_sub = "Calibrated baseline model"

st.html(f"""
<header class="bm-header">
  <div>
    <h1 class="bm-title">Malay–English sentiment</h1>
    <p class="bm-subtitle">Sort public comments in Malay, English, or code-mixed text with sarcasm detection and word-level attribution.</p>
  </div>
  <div class="bm-badge-col">
    <div class="bm-badge"><span>{chip_name}</span><code>{chip_tag}</code></div>
    <span class="bm-badge-sub">{chip_sub}</span>
  </div>
</header>
""")

one, many, info = st.tabs(["One comment", "Many comments", "About the model"])
with one:
    single_comment(sentiment_model)
with many:
    many_comments(sentiment_model)
with info:
    about(sentiment_model)
