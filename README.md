# Malay–English Social Media Sentiment Classifier

Classifies Malaysian Malay, English, and code-mixed ("Manglish") public security comments into **negative**, **neutral**, or **positive**, with calibrated confidence scores, sarcasm warnings, and word-level explainability — running locally in PyTorch (`http://localhost:8501`).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Input["1. Input"]
        I1["Single Comment"]
        I2["Batch CSV"]
    end

    subgraph Prep["2. Preprocessing"]
        P1["Input Validation"] --> P2["Text Cleaning"]
    end

    subgraph Models["3. Local PyTorch Models"]
        direction TB
        M1["XLM-T 278M (Tweets) + Sarcasm Head"]
        M2["XLM-R-Large 560M (Multi-Task) + Sarcasm Head"]
    end

    subgraph Fusion["4. Ensemble"]
        F1["50/50 Probability Average"]
    end

    subgraph Output["5. Local UI (localhost:8501)"]
        O1["Sentiment & Confidence"]
        O2["Sarcasm Warning"]
        O3["Word Highlights (XAI)"]
    end

    I1 --> P1
    I2 --> P1
    P2 --> M1
    P2 --> M2
    M1 --> F1
    M2 --> F1
    F1 --> O1
    F1 --> O2
    F1 --> O3
```

*(High-resolution diagrams for documentation and slides: `results/figures/system_architecture.png` and `results/figures/pipeline_architecture.png`.)*

---

## Design Choices & Why

### 1. Input Validation & Preprocessing (`app/inputs.py`, `app/preprocessing.py`)
- Rejects empty, emoji/link-only, oversized (`> 2,000` chars), and non-Latin inputs with a clear error message instead of returning low-quality guesses.
- Normalises URLs (`http`), `@mentions` (`@user`), and Unicode emojis (`??`) while preserving casing, punctuation, and Malaysian slang (*tak*, *xckp*, *sgt*, *diorg*).
- **Why:** In the published Zenodo CSV, emojis were already converted into `??`. Matching that exact cleaning step—and enforcing byte-for-token parity between `model/preprocessing.py` and `app/preprocessing.py`—prevents train/serve mismatch while keeping Manglish sentiment cues intact.

### 2. Leak-Free Post-Grouped Splitting (`notebooks/02_malay_english_baseline.ipynb`)
- All 9,819 unique cleaned comments across 493 posts are split by parent `post` using 10-fold `StratifiedGroupKFold` (`8,175` train / `828` validation / `816` held-out test, pinned `scikit-learn==1.6.1`).
- **Why:** Replies under the same social media post share topics, names, and phrasing. Grouping by post ensures zero post or text overlap across splits so test accuracy reflects performance on **46 completely unseen posts**.

### 3. Two Complementary PyTorch Models (`app/predictor.py`)
- **Model A — `tweet_model` (`cardiffnlp/twitter-xlm-roberta-base`, 278M, 12 layers):** Pretrained on **198 million tweets**, outperforming the Wikipedia-pretrained `mDistilBERT` baseline by `+0.066` Macro-F1 (`0.632 → 0.698`) on informal Malaysian social media text.
- **Model B — `xlmr_large_multitask` (`FacebookAI/xlm-roberta-large`, 560M, 24 layers, LLRD):** Deeper 24-layer multilingual encoder trained jointly on sentiment and sarcasm, reaching **`75.7%` validation accuracy (`0.739` Macro-F1)** and improving English held-out test accuracy by `+6.1%` (`62.1% → 68.2%`).

### 4. Sarcasm Warnings & Confidence Calibration (`sarcasm_head.safetensors`, `T`)
- Each model includes a lightweight linear sarcasm head (`6.3 KB` on XLM-T, `8.3 KB` on XLM-R-Large) on top of its `[CLS]` representation, plus post-hoc **Temperature Scaling** (`T = 1.24` and `T = 1.20`) fitted strictly on the validation set.
- **Why:** In the Zenodo dataset, **27.2% (`631 / 2,322`)** of sarcastic comments are annotated `positive` whenever surface wording is positive (e.g., *"Wah bagus sangat, jalan baru siap dah berlubang"*). Pairing sentiment with a dedicated **`Sarcasm likely`** warning flags potential irony transparently, while temperature scaling reduces overconfidence (cutting held-out test ECE to **`0.0367`**) without altering predictions.

### 5. Why We Combined Both Models (50/50 Probability Averaging)
- `EnsembleSentimentModel` averages both calibrated sentiment probabilities (`0.5 × P_A + 0.5 × P_B`) and both sarcasm scores (`0.5 × S_A + 0.5 × S_B`).
- **Why combining both beats using either model alone:**
  1. **Complementary strengths:** `tweet_model` handles informal social-media slang and abbreviations better; `xlmr_large_multitask` handles longer phrasing, code-switching, and English better.
  2. **Stronger generalisation on unseen posts:** Single large models can overfit slightly to the validation split (`xlmr_large_multitask` scored `75.7%` val vs. `70.1%` test). Averaging probabilities reduces variance and reaches **`71.45%` accuracy (`0.7139` Macro-F1)** on the held-out test set—outperforming both `tweet_model` (`69.85%`) and `xlmr_large_multitask` (`70.10%`).
  3. **Better sarcasm detection:** Averaging both sarcasm heads lifts held-out test **Sarcasm F1 to `0.5395`**, outperforming both `tweet_model` (`0.5107`) and `xlmr_large_multitask` (`0.5056`) individually.
- If only `model/` is present locally, the app falls back automatically to single-model `tweet_model` mode.

### 6. Local Interactive App & Explainability (`app/app.py`, `app/display.py`)
- Runs offline on `http://localhost:8501` so comments stay in local memory and are never sent to external servers.
- Shows predicted sentiment, calibrated confidence (flagging `<60%` as low confidence), sarcasm likelihood, and **leave-one-out word highlights** showing which words pushed the prediction toward or against the verdict.
- Supports batch CSV classification (up to 1,000 rows) with HTML escaping for safe rendering and formula-prefix neutralisation (`=`, `+`, `-`, `@`) on CSV export.

---

## Benchmark Results (Exact Post-Grouped Split)

| Stage / Model (PyTorch) | Val Acc (`n=828`) | Val Macro-F1 | Val Sarcasm F1 | Held-Out Test Acc (`n=816`) | Held-Out Test Macro-F1 | Test Sarcasm F1 | Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority baseline (always negative) | 50.5% | 0.224 | — | 38.7% | 0.186 | — | — |
| Round 1 Baseline (`mDistilBERT`, 135M) | 66.4% | 0.632 | — | — | — | — | 0.54 GB |
| Round 1 Exp A (`mDistilBERT` + class weights) | 63.6% | 0.620 | — | — | — | — | 0.54 GB |
| Round 1–2 `tweet_model` (`XLM-T`, 278M, `T=1.24`) | 71.74% | 0.6978 | 0.5940 | 69.85% | 0.6981 | 0.5107 | 1.10 GB |
| Round 3 `mdeberta_v3_llrd` (`fp32` patched, 278M) | 72.83% | 0.6863 | 0.3967 | — | — | — | 1.10 GB |
| Round 3 `xlmr_large_multitask` (560M, `T=1.20`) | **75.72%** | **0.7387** | 0.6015 | 70.10% | 0.7007 | 0.5056 | 2.24 GB |
| **Final Local App: 50/50 Ensemble (`XLM-T` + `XLM-R-Large`)** | **74.28%** | **0.7242** | **0.6047** | **71.45%** | **0.7139** | **0.5395** | **3.35 GB** |

- **Held-Out Test 95% Post-Clustered Bootstrap CI (50/50 Ensemble):** `0.6790 – 0.7410` Macro-F1 | **Test ECE:** `0.0367`
- **Per-Class Test F1 (50/50 Ensemble):** Negative `0.727` | Neutral `0.680` | Positive `0.735`
- **Subgroup Test Accuracy (50/50 Ensemble):** Malay `72.0%` (`n=515`) | Code-mixed `71.1%` (`n=235`) | English `68.2%` (`n=66`) | Non-sarcastic `72.0%` | Sarcastic `69.1%`
- *(Raw metric logs: `results/final_test_results.json`, `results/round3_a100_fp32_results.json`, `results/round3_xlmr_large_ensemble_results.json`.)*

---

## Quick Start

```powershell
# 1. Create a virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python -m pip install -r app\requirements.txt

# 2. Download the trained model weights from Hugging Face (public, no login needed)
.\.venv\Scripts\hf download ttanhs/malay-english-sentiment --local-dir model
.\.venv\Scripts\hf download csl1234/malay-english-sentiment-xlmr-large --local-dir model_xlmr_large

# 3. Run the local app at http://localhost:8501
.\.venv\Scripts\streamlit run app\app.py --server.address localhost
```

*(If only `model/` is downloaded, the app automatically runs in single-model `tweet_model` mode. Run tests with `cd app && ..\.venv\Scripts\python -m pytest -v`.)*

## Published Model Weights (Hugging Face)
- **Model A (`tweet_model`, 278M XLM-T + sarcasm head + `T = 1.24`):** https://huggingface.co/ttanhs/malay-english-sentiment
- **Model B (`xlmr_large_multitask`, 560M XLM-R-Large + sarcasm head + `T = 1.20`):** https://huggingface.co/csl1234/malay-english-sentiment-xlmr-large

---

## Repository Structure

| Path | Contents |
|---|---|
| `app/` | Local PyTorch Streamlit app and `pytest` unit test suite (`app/README.md`) |
| `notebooks/02_malay_english_baseline.ipynb` | Data preparation, EDA, `mDistilBERT` baseline, and Round 1 controlled experiments |
| `notebooks/03_final_test.ipynb` | Held-out test evaluation of `tweet_model` |
| `notebooks/04_improve_model.ipynb` | Round 2 5-fold cross-validation and 3-seed weight averaging |
| `notebooks/05_advanced_improvement.ipynb` | Round 3 LLRD, multi-task sarcasm, `fp32`-patched `mDeBERTa-v3`, and `XLM-R-Large` |
| `notebooks/05_multitask_sarcasm_calibration.ipynb` | Standalone Colab `fp32` multi-task sentiment + sarcasm + temperature scaling notebook |
| `train_multitask_colab.py` | CLI training script for multi-task sentiment + sarcasm + calibration |
| `results/` | Saved JSON evaluation logs and figures |
| `report/` | Project report (`G04_SAIA2153_Report.md` and `G04_SAIA2153_Report.docx`) |
| `download_data.py` | Downloads and MD5-verifies the Zenodo dataset into `data/` |
| `make_submission.py` | Packs `G04_source_code.zip` (pass `--with-model` to include local weights) |

## Dataset & Limitations
- **Dataset:** M. S. Md Suhaimin and M. H. Ahmad Hijazi, *Annotated Dataset for Bilingual Code-Mixed English–Malay Sentiment Analysis and Sarcasm Detection in Public Security Domain*, Zenodo, 2024, `doi:10.5281/zenodo.11642494` (CC BY 4.0).
- **Known ceiling:** Human inter-annotator agreement on this corpus is moderate ($\kappa = 0.46$ sentiment, $\kappa = 0.42$ sarcasm), 27.2% of sarcastic rows carry a `positive` label, and emojis were corrupted into `??` in the published CSV—capping achievable accuracy around the ~71–76% range.
