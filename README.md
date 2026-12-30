# Malay-English Social Media Sentiment Classifier (G04, SAIA 2153)

Classifies Malaysian Malay, English, and code-mixed ("Manglish") public security comments into **negative**, **neutral**, or **positive**, with **temperature-calibrated confidence scores**, **live sarcasm warnings**, and **word-level explainability (XAI)** — running 100% locally in plain PyTorch (`http://localhost:8501`).

---

## System Architecture

```mermaid
flowchart TD
    U["User Input: Single Comment or Batch CSV"] --> V["1. Validation & Shared Cleaning (inputs.py + preprocessing.py)
    Rejects empty, >2,000 chars, emoji/link-only, or non-Latin text
    Normalises URLs -> http, @mentions -> @user, emojis -> ??"]

    V --> A["2A. Model A: XLM-T (tweet_model, 278M)
    12-layer Transformer pretrained on 198M tweets
    3-class Sentiment + 6.3 KB Frozen Sarcasm Head
    Temperature Scaling T = 1.24"]
    V --> B["2B. Model B: XLM-R-Large Multi-Task (560M)
    24-layer Transformer fine-tuned with LLRD
    Joint 3-class Sentiment + 8.3 KB Sarcasm Head
    Temperature Scaling T = 1.20"]

    A --> E["3. Plain-PyTorch 50/50 Probability Averaging (EnsembleSentimentModel)
    Sentiment = 0.5 x P_A + 0.5 x P_B (71.5% Locked Test Acc / 0.714 Macro-F1)
    Sarcasm = 0.5 x S_A + 0.5 x S_B (0.540 Test Sarcasm F1 / 0.037 ECE)"]
    B --> E

    E --> O1["4A. Single-Comment View (localhost:8501)
    Verdict + Confidence Ring (<60% low-conf alert)
    Live Sarcasm Gauge (triggers at >=50%)
    Leave-One-Out Word Highlights (XSS-safe XAI)"]
    E --> O2["4B. Batch CSV & Offline Reliability
    Up to 1,000 rows + sarcasm column + filter pills
    Excel formula-injection neutralised on export
    100% local CPU inference (auto-fallback to single XLM-T)"]
```

*(A high-resolution export for slides and the Word report is also saved at `results/figures/system_architecture.png`, alongside the end-to-end training pipeline at `results/figures/pipeline_architecture.png`.)*

### How Each Stage Works (Plain-English Walkthrough)

1. **Input Validation & Train/Serve Parity (`app/inputs.py` + `app/preprocessing.py`):**
   - Every comment is checked before touching the neural network: empty strings, emoji/link-only inputs, comments over `2,000` characters, or non-Latin scripts (e.g., Chinese) raise a clean `InputError` instead of producing a silent wrong guess.
   - Valid comments pass through `clean_text()` (URLs → `http`, `@mentions` → `@user`, Unicode emojis → `??` to match Zenodo's published CSV encoding, while keeping slang and casing intact). On startup, `SentimentModel` verifies that `model/preprocessing.py` matches `app/preprocessing.py` word-for-word so training and inference can never drift.
2. **Two Complementary Plain-PyTorch Transformers (`app/predictor.py`):**
   - **Model A (`tweet_model`, 278M parameters, 12 layers):** Fine-tuned from `cardiffnlp/twitter-xlm-roberta-base`, which was pretrained on **198 million real tweets** — giving it a strong grasp of informal Malaysian social-media slang and abbreviations (*tak*, *xckp*, *sgt*, *diorg*). A tiny **6.3 KB linear sarcasm head** (`nn.Linear(768, 2)`) sits on top of its `[CLS]` embedding (`0.511` Locked Test Sarcasm F1).
   - **Model B (`xlmr_large_multitask`, 560M parameters, 24 layers):** Fine-tuned from `FacebookAI/xlm-roberta-large` using Layer-wise Learning Rate Decay (LLRD) and a **multi-task loss** (`sentiment_loss + 0.35 × sarcasm_loss`) that trains its 3-class sentiment head and **8.3 KB sarcasm head** (`nn.Linear(1024, 2)`) jointly. Its 2× deeper encoder lifts validation performance to **`75.7%` / `0.739` F1** and improves English test accuracy by `+6.1%`.
3. **Post-Hoc Temperature Scaling (`T = 1.24` & `T = 1.20`):**
   - Deep neural networks are often overconfident on ambiguous or sarcastic comments. Dividing each model's raw logits by a single scalar `T` fitted strictly on the validation set (`n = 828`) softens overconfident errors without changing argmax predictions, reducing Expected Calibration Error (ECE) on the locked test set to **`0.0367`**.
4. **50/50 Probability Averaging (`EnsembleSentimentModel`):**
   - Both calibrated probability distributions and both sarcasm scores are averaged equally (`0.5 × Model A + 0.5 × Model B`). Because the two models come from different pretraining scales and domains (tweets vs. 2.5 TB multilingual web), averaging reduces variance and beats **both** single models on the unseen locked test set (`n = 816`, 46 unseen posts) for **both Sentiment (`71.45%` Acc / `0.7139` F1) and Sarcasm (`0.5395` F1)**.
5. **Local Offline Workbench & Explainability (`app/app.py`, `app/display.py`):**
   - Runs 100% locally on `http://localhost:8501` in plain PyTorch (no cloud server, no external API, no data stored).
   - Displays the predicted class, confidence ring (flagging `<60%` as low confidence), live **`Sarcasm likely`** gauge (`≥50%`), and **leave-one-out word highlights** (removing each word in turn to measure how much it pushed the prediction, with HTML escaping against XSS and apostrophe neutralisation against Excel CSV formula injection).
   - If only `model/` is present on disk, `app.py` automatically falls back to single-model `tweet_model` mode without errors.

---

## Verified Benchmark Results (Exact Notebook 02 Split)

| Stage / Model (Plain PyTorch) | Val Acc (`n=828`) | Val Macro-F1 | Val Sarcasm F1 | Locked Test Acc (`n=816`) | Locked Test Macro-F1 | Test Sarcasm F1 | Disk Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority dummy (always negative) | 50.5% | 0.224 | — | 38.7% | 0.186 | — | — |
| Round 1 Baseline (`mDistilBERT`, 135M) | 66.4% | 0.632 | — | — | — | — | 0.54 GB |
| Round 1 Exp A (`mDistilBERT` + class weights) | 63.6% | 0.620 | — | — | — | — | 0.54 GB |
| Round 1–2 `tweet_model` (`XLM-T`, 278M + sarcasm head, `T=1.24`) | 71.74% | 0.6978 | 0.5940 | 69.85% | 0.6981 | 0.5107 | 1.10 GB |
| Round 3 `mdeberta_v3_llrd` (`fp32` patched, 278M) | 72.83% | 0.6863 | 0.3967 | — | — | — | 1.10 GB |
| Round 3 `xlmr_large_multitask` (560M, LLRD, `T=1.20`) | **75.72%** | **0.7387** | 0.6015 | 70.10% | 0.7007 | 0.5056 | 2.24 GB |
| **Active Local App: 50/50 Ensemble (`XLM-T` + `XLM-R-Large`)** | **74.28%** | **0.7242** | **0.6047** | **71.45%** | **0.7139** | **0.5395** | **3.35 GB** |

- **Locked Test 95% Post-Clustered Bootstrap CI (50/50 Ensemble):** `0.6790 – 0.7410` Macro-F1 | **Test ECE:** `0.0367`
- **Per-Class Locked Test F1 (50/50 Ensemble):** Negative `0.727` | Neutral `0.680` | Positive `0.735`
- **Subgroup Locked Test Accuracy (50/50 Ensemble):** Malay `72.0%` (`n=515`) | Code-mixed `71.1%` (`n=235`) | English `68.2%` (`n=66`, `+6.1%` vs. `tweet_model`) | Non-sarcastic `72.0%` | Sarcastic `69.1%`
- *(Full JSON logs: `results/final_test_results.json`, `results/round3_a100_fp32_results.json`, and `results/round3_xlmr_large_ensemble_results.json`.)*

---

## Repository Structure

| Path | Contents |
|---|---|
| `app/` | Plain-PyTorch Streamlit application and `pytest` suite (**start with `app/README.md`**) |
| `notebooks/02_malay_english_baseline.ipynb` | Data prep, EDA, `mDistilBERT` baseline, and Round 1 controlled experiments |
| `notebooks/03_final_test.ipynb` | One-time locked test evaluation of `tweet_model` |
| `notebooks/04_improve_model.ipynb` | Round 2 5-fold cross-validation & 3-seed weight averaging |
| `notebooks/05_advanced_improvement.ipynb` | Round 3 LLRD + Multi-Task + `mDeBERTa-v3` (`fp32` patched) + `XLM-R-Large` notebook |
| `notebooks/05_multitask_sarcasm_calibration.ipynb` | Standalone Colab `fp32` Multi-Task Sentiment + Sarcasm + Temperature Scaling notebook |
| `train_multitask_colab.py` | Reproducible CLI training script for Multi-Task Sentiment + Sarcasm + Calibration |
| `results/` | JSON metrics (`final_test_results.json`, `round3_a100_fp32_results.json`, `round3_xlmr_large_ensemble_results.json`) and report figures |
| `report/` | UTM SAIA 2153 Project Report (`G04_SAIA2153_Report.md` and `G04_SAIA2153_Report.docx`) |
| `download_data.py` | Downloads and MD5-verifies the Zenodo CSV into `data/` |
| `make_submission.py` | Packs `G04_source_code.zip` for e-Learning submission (use `--with-model` to bundle weights) |

---

## Quick Start (Local Host — Plain PyTorch)

```powershell
# 1. Create virtual environment & install plain-PyTorch dependencies
python -m venv .venv
.\.venv\Scripts\python -m pip install -r app\requirements.txt

# 2. Download both trained models from Hugging Face (public, no login needed)
.\.venv\Scripts\hf download ttanhs/malay-english-sentiment --local-dir model
.\.venv\Scripts\hf download csl1234/malay-english-sentiment-xlmr-large --local-dir model_xlmr_large

# When both model/ and model_xlmr_large/ exist, app.py automatically runs the 50/50 ensemble!
# (If only model/ is downloaded, app.py falls back cleanly to the single 278M XLM-T model.)

# 3. Launch locally on http://localhost:8501
.\.venv\Scripts\streamlit run app\app.py --server.address localhost
```

## Published Model Checkpoints (Hugging Face — Public)
- **Model A (`tweet_model`, 278M XLM-T + 6.3 KB sarcasm head + `T = 1.24`):** https://huggingface.co/ttanhs/malay-english-sentiment
- **Model B (`xlmr_large_multitask`, 560M XLM-R-Large + 8.3 KB sarcasm head + `T = 1.20`):** https://huggingface.co/csl1234/malay-english-sentiment-xlmr-large

## Dataset & Known Ceiling
- **Dataset:** M. S. Md Suhaimin and M. H. Ahmad Hijazi, Zenodo, 2024, `doi:10.5281/zenodo.11642494` (CC BY 4.0).
- **Annotation Ceiling:** Human inter-annotator agreement on Zenodo `11642494` is moderate ($\kappa = 0.46$ sentiment, $\kappa = 0.42$ sarcasm), 27.2% (`631 / 2,322`) of sarcastic comments are labelled `positive` whenever surface words are positive, and emojis were corrupted into `??` in the published CSV. That is why we pair calibrated sentiment predictions with an explicit live **`Sarcasm likely`** warning gauge.
