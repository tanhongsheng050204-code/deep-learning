# Malay-English Social Media Sentiment Classifier (G04, SAIA 2153)

Classifies Malaysian Malay, English, and code-mixed ("Manglish") public security comments into **negative**, **neutral**, or **positive**, with **temperature-calibrated confidence scores**, **live sarcasm warnings**, and **word-level explainability (XAI)** — running 100% locally in plain PyTorch (`http://localhost:8501`).

---

## System Architecture (Plain English)

```text
  User Comment (Malay / English / Manglish)
                     │
                     ▼
        [1] Validation & Cleaning (inputs.py + preprocessing.py)
            • Rejects empty, >2,000 chars, emoji/link-only, or non-Latin text
            • Normalises URLs → "http", @mentions → "@user", emojis → "??"
              (guaranteed identical to Notebook 02 training)
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
  [2a] Model A: XLM-T     [2b] Model B: XLM-R-Large Multi-Task
  (tweet_model, 278M)     (xlmr_large_multitask, 560M)
  • 12-layer Transformer  • 24-layer Transformer (LLRD fine-tuned)
  • Pretrained on 198M    • Pretrained on 2.5 TB multilingual web
    real tweets (slang)     (deeper syntax & English/code-mix)
  • Sentiment head (3)    • Sentiment head (3) + Sarcasm head (2)
  • Frozen Sarcasm (2)      trained jointly (multi-task loss)
  • Temp Scaling T=1.24   • Temp Scaling T=1.20
         │                       │
         └───────────┬───────────┘
                     ▼
        [3] 50/50 Probability Averaging (EnsembleSentimentModel)
            • Sentiment = 0.5 × P_A(sentiment) + 0.5 × P_B(sentiment)
            • Sarcasm   = 0.5 × P_A(sarcasm)   + 0.5 × P_B(sarcasm)
                     │
                     ▼
        [4] Local Streamlit Workbench (http://localhost:8501)
            • Predicted class + calibrated confidence ring
            • Live "Sarcasm likely" warning gauge (threshold 50%)
            • Leave-one-out XAI ("Which words mattered")
            • Batch CSV upload (up to 1,000 rows, Excel-formula safe)
```

### Why this architecture? (4 simple ideas, zero exotic tricks)
1. **Leak-free Post-Grouped Split:** All 9,819 cleaned comments across 493 posts are grouped by `post` (`StratifiedGroupKFold`, `8,175` train / `828` val / `816` locked test, pinned `scikit-learn==1.6.1`) so replies under the same post never leak across splits.
2. **Multi-Task Sarcasm Head:** Instead of only predicting sentiment, each model has a tiny linear head (`nn.Linear(hidden, 2)`, 6–8 KB) on top of its `[CLS]` sentence vector that outputs `P(sarcastic)` — warning users when positive surface words (*"Wah bagus sangat, jalan baru siap dah berlubang"*) hide a complaint.
3. **Temperature Scaling (`T`):** Dividing logits by a single scalar `T` fitted on validation (`T = 1.24` for XLM-T, `T = 1.20` for XLM-R-Large) softens overconfident errors without changing predictions (cutting Locked Test ECE to **`0.0367`**).
4. **Plain-PyTorch 50/50 Ensembling:** Combining our Twitter-pretrained 278M model (`tweet_model`) with our deeper 560M multilingual model (`xlmr_large_multitask`) reduces variance and outperforms **both** single models on unseen held-out test posts for **both Sentiment (`71.45%` / `0.7139` F1) and Sarcasm (`0.5395` F1)** — running locally in plain PyTorch with zero quantization or cloud RAM limits.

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
