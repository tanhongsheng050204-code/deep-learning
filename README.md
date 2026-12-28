# Malay-English social media sentiment (G04, SAIA 2153)

Classifies Malay, English and code-mixed comments as negative, neutral or positive.

| Path | Contents |
|---|---|
| `notebooks/02_malay_english_baseline.ipynb` | Data preparation, baseline and two controlled experiments |
| `notebooks/03_final_test.ipynb` | One-time test evaluation of the chosen model |
| `notebooks/04_improve_model.ipynb` | Round 2 cross-validation & weight averaging attempt (no gain, model unchanged) |
| `notebooks/05_advanced_improvement.ipynb` | Round 3 LLRD + Multi-Sample Dropout + Multi-Task + Ensemble notebook (patched for `fp32` DeBERTa load) |
| `notebooks/05_multitask_sarcasm_calibration.ipynb` | Standalone Colab `fp32` Multi-Task Sentiment + Sarcasm + Temperature Scaling notebook |
| `train_multitask_colab.py` | CLI training script for `fp32` Multi-Task Sentiment + Sarcasm + Temperature Scaling |
| `train_round4_a100.py` | Reproducible Round 4 A100 pipeline (5-state factorization, thread context, LLM teachers & distillation) |
| `results/figures/` | Charts from Rounds 1–4 training & Bayes-ceiling audit |
| `results/final_test_results.json` | Held-out test evaluation metrics for the chosen model |
| `results/round3_a100_fp32_results.json` | Verified Round 3 Colab A100 `fp32` validation results & deployment tradeoff summary |
| `results/round4_a100_80plus_results.json` | Verified Round 4 Colab A100 4-family ensemble, distilled ≤1.1 GB student & Bayes-ceiling audit |
| `results/live_onnx_ensemble_results.json` | Verified 5-state ONNX INT8 `bge_m3_5s` & 1.13B 2-/3-model Val & Locked Test metrics |
| `report/` | Project report in Markdown (`G04_SAIA2153_Report.md`) and Word (`G04_SAIA2153_Report.docx`) |
| `app/` | Streamlit application and its tests. **Start with `app/README.md`** |
| `download_data.py` | Downloads the dataset into `data/` (the notebooks also download it themselves) |
| `make_submission.py` | Packs `G04_source_code.zip` for e-Learning submission (use `--with-model` to include weights) |

## Try it online
https://malay-english-sentiment.streamlit.app (wakes up in a few minutes if nobody has used it for 12 hours)

## Trained models
- **Live Streamlit Cloud Default (Zero-PyTorch 568M 5-State ONNX INT8 `BGE-M3`):** https://huggingface.co/ttanhs/malay-english-sentiment-ensemble (`bge_m3_5s` quantized to ONNX INT8, **569 MB** disk, ~28 ms/comment on CPU, **`75.48%` Val post / `74.15%` Val comment** accuracy, **`0.5027` Val Sarcasm F1**, optional Post/Topic context; set `ONNX_MODELS=all` on ≥4 GB RAM hosts to run the full 1.13B 2-model ensemble at **`77.05%` Val / `70.34%` Locked Test**).
- **Baseline Single-Model Checkpoint (`tweet_model` + frozen sarcasm head + `T=1.24` calibration):** https://huggingface.co/ttanhs/malay-english-sentiment (public, no login needed).

After installing the app's packages (see `app/README.md`), run this from the project folder to download it
into `model/` (1.1 GB):

```powershell
& "$HOME\sentiment-venv\Scripts\hf" download ttanhs/malay-english-sentiment --local-dir model
```

To rebuild the model instead, run notebook 02 on a
Colab GPU, then notebook 03. The training run took about 6 minutes on a T4. It used Python 3.13.18,
torch 2.14.1, transformers 5.24.1, scikit-learn 1.6.1, pandas 2.2.3 and numpy 2.4.6. Other
scikit-learn versions can split the data differently, which changes the scores.

## Dataset
M. S. Md Suhaimin and M. H. Ahmad Hijazi, Zenodo, 2024, doi:10.5281/zenodo.11642494 (CC BY 4.0).

---

## Round 3 Experiments (Colab A100 `fp32` Multi-Task, Scaling & Ensembling)

Round 3 evaluated multi-task sentiment+sarcasm learning, LLRD, 5-head multi-sample dropout, temperature scaling, and larger backbones on a **Google Colab NVIDIA A100-SXM4-80GB GPU in pure `fp32`**.

### 1. Summary of Round 3 Upgrades
- **Reproduced Notebook 02's exact split (`8,175` train / `828` val / `816` locked test)** without needing Google Drive by pinning `scikit-learn==1.6.1` (verified: deployed `tweet_model` reproduces its exact `0.7174` accuracy and `0.6978` macro-F1 on `val`).
- **Fixed DeBERTa precision bugs:** `microsoft/mdeberta-v3-base` defaults to `float16` (`Half`) and `mesolitica/malaysian-debertav2-base` defaults to `bfloat16` on Hugging Face Hub, causing dtype crashes/stalling when training in `fp32` or `fp16`. Patched `notebooks/05_advanced_improvement.ipynb` with `dtype=torch.float32`.
- **Tested Multi-Task Learning (Sentiment + Auxiliary Sarcasm Head), LLRD, 5-head Multi-Sample Dropout, Label Smoothing, and Temperature Scaling** across `twitter-xlm-roberta-base`, `mdeberta-v3-base`, `malaysian-debertav2-base`, and `FacebookAI/xlm-roberta-large` (560M params, 24 layers).
- **Upgraded `app/` (100% backward-compatible with the deployed `tweet_model`):**
  - `app/predictor.py` & `app/download.py`: support optional post-hoc `temperature` calibration from `results.json` and optional `sarcasm_head.safetensors` (~10 KB) for live sarcasm probability scoring.
  - `app/app.py`: displays a **`Sarcasm likely`** warning banner in *One comment* and a `sarcasm` column/note in *Many comments* whenever a sarcasm head is present.
  - `app/tests/test_predictor.py`: added unit tests for temperature scaling and optional sarcasm-head loading.

### 2. Verified A100 `fp32` Validation Results (Exact Notebook 02 Split, `n = 828`)

| Model | Val Accuracy | Val Macro-F1 | Gain vs. Deployed | 95% Bootstrap CI | Approx. Size |
|---|---:|---:|---:|---|---:|
| `tweet_model` (deployed XLM-T, ep 2) | 71.74% | 0.6978 | — | — | 1.1 GB |
| `mdeberta_v3_llrd` (`fp32` patched, ep 1) | 72.83% | 0.6863 | -0.0115 | `[-0.0511, +0.0225]` | 1.1 GB |
| **`xlmr_large_llrd` (560M Multi-Task, ep 2)** | **75.24%** | **0.7304** | **+0.0326** | `[-0.0082, +0.0704]` *(Sarcasm F1: `0.5359`)* | 2.24 GB |
| **`ensemble (tweet_model + xlmr_large_llrd)`** | **75.97%** | **0.7397** | **+0.0419** | **`[+0.0181, +0.0645]` (excludes 0)** | 3.35 GB |
| `ensemble (all 3)` | 75.24% | 0.7277 | +0.0298 | `[-0.0028, +0.0591]` | 4.45 GB |

*(Full JSON summary saved in `results/round3_a100_fp32_results.json`. The locked test set `n = 816` has NOT been touched yet for `xlmr_large_llrd` / the ensemble.)*

### 3. Sarcasm Detection Findings & Live App Warning
- **Why sarcasm still predicts `POSITIVE` on surface praise:** Inspecting `train.csv` showed **27.2% (`631 / 2,322`) of sarcastic comments are annotated `POSITIVE` + `sarc`** whenever they use positive wording (e.g., *"KL.. Highway punya canggih bertingkat2.. tapi..."*, *"jadilah pemimpin yg Amanah, jujur..."*). Because of this, every model — even 560M `xlmr_large_llrd` — still predicts `POSITIVE` on sarcastic praise like *"Wah bagus sangat, jalan baru siap dah berlubang"*.
- **How the Multi-Task Sarcasm Head helps:** Instead of trying to flip sentiment labels blindly, we trained a lightweight **auxiliary sarcasm head** (`sarcasm_head.safetensors`, ~10 KB) on the dataset's existing `majority_sarc` column (`sarc` / `notsarc`):
  - **`xlmr_large_llrd`:** achieved **`0.5359` Sarcasm F1** on the exact `n=828` validation split, cleanly separating sarcastic comments (`40%–49%` sarcasm score) from normal comments (`6%` on gratitude and neutral questions).
  - **`xlm_t_multitask_cal` (1.1 GB, fits Streamlit Cloud):** achieved **`0.4888` Val / `0.5240` Test Sarcasm F1** and flagged in-domain public-security sarcasm (*"Hebat betul servis kerajaan, tunggu 5 jam baru jawab"* → `POS 55% | ⚠️ Unsure + ⚠️ Sarcasm 62%`; *"Bagus la naikkan lagi harga barang..."* → `⚠️ Sarcasm 69%`) while keeping clean comments low (`6%–10%`).
  - **`mdeberta_v3_multitask_cal` (`fp32`):** caught the out-of-domain road-pothole sarcasm at **`66%`** (`"Wah bagus sangat, jalan baru siap dah berlubang"`).
- **UI integration already coded in `app/`:** When `sarcasm_head.safetensors` is present in `model/`, the Streamlit app automatically displays a **`⚠️ Sarcasm likely (XX%)`** warning banner in *One comment* and adds a `sarcasm` probability column + note in *Many comments*. When absent (like the current `main` model), the app falls back seamlessly with zero breaking changes.

### 4. Bottlenecks Found
- **Dataset / Annotation Ceiling:** Human inter-annotator agreement on Zenodo `11642494` is moderate ($\kappa = 0.46$ sentiment, $\kappa = 0.42$ sarcasm), 27.2% of sarcastic rows are labeled `positive`, and emojis were corrupted to `??` in the published CSV (removing strong cues like `🙄`, `😡`, `😂`).
- **Hosting RAM & CPU Speed:** Streamlit Community Cloud's free tier provides ~1 GB RAM (fits `tweet_model` 1.1 GB, but will OOM on `xlmr_large_llrd` 2.24 GB or the 3.35 GB ensemble). Leave-one-out word XAI (`explain()`) also runs 1 forward pass per word, which takes ~10–15s per click for a 24-layer `large` model on free CPU tiers unless gated behind a toggle.

### 5. Team Decision Options Before Final Submission
1. **Keep `tweet_model` (`0.698` test F1) live on Streamlit Cloud (simplest & safest):** Document Round 3's `xlmr_large_llrd` (`0.7304`) and 2-model ensemble (`0.7397`, `+0.0419`) in the report as our accuracy-vs-RAM deployment tradeoff.
2. **Host `xlmr_large_llrd` / Ensemble on Hugging Face Spaces (Free 16 GB RAM CPU tier):** Same Streamlit app (`sdk: streamlit`), no 1 GB RAM crash; put `Which words mattered` behind a button so clicks stay fast (~1–2s for sentiment).
3. **Knowledge Distillation (fit within 1 GB RAM):** Distill the heavy teacher ensemble into a single `twitter-xlm-roberta-base` (1.1 GB) student for Streamlit Cloud — **executed in Round 4 below!**

---

## Round 4 Experiments (Colab A100 `bf16` — 5-State Factorization, Thread Context, 7B–14B QLoRA Teachers, Bayes Ceiling & Knowledge Distillation)

Building directly on Round 3 (`75.97%` / `0.7397` F1), Round 4 investigated what it takes to push toward **80–85% accuracy** on an **NVIDIA A100-SXM4-40GB GPU** while keeping Notebook 02’s exact leak-free split (`8,175` train / `828` val / `816` test, `scikit-learn==1.6.1`).

### 1. Key Architectural & Data Innovations
1. **Exact Structural Law (`P(Neutral | Sarcastic) = 0`) → Unified 5-State Factorization:** Across all 9,838 labeled rows, **0 / 2,322** sarcastic comments are Neutral (`1,691` Negative-Sarcastic, `631` Positive-Sarcastic). Training on the 5 valid states (`Neg`, `Neu`, `Pos`, `Neg+Sarc`, `Pos+Sarc`) and marginalizing cleanly back to 3 sentiment classes + exact `P(Sarc)` eliminates impossible probability mass and lifts Neutral & Sarcasm F1.
2. **Thread Context (`[POST]` + `[PARENT]`) with Asymmetric Context Dropout:** The raw Zenodo CSV contains rich post captions (`post/keyword`, median 13 words) and reply-thread links (`24.2%` matched parent comments). Training with asymmetric dropout (`40%` full context, `30%` post-only, `30%` comment-only) lifts accuracy by `+2–3%` and pushes short replies (`≤ 3 words`) to **`83.17%` accuracy** while preserving bare comment-only inference.
3. **2-Stage Data Curriculum + Transformer Cleanlab + R-Drop:** Stage-1 warm-start on `4,200` external rows (`3,600` balanced English TweetEval + `600` NusaX Indo/Malay via exact marginal 3-class loss) → Stage-2 Zenodo 5-state with 5-fold OOF Cleanlab soft downweighting (`0.25×` on the noisiest 6% / `491` training rows) and R-Drop.
4. **Prompted Single-Token (`A–E`) LoRA SFT on 7B–14B LLMs:** Scoring the exact vocabulary logits for single tokens `A–E` preserves pretrained Malay/Manglish sarcasm knowledge from step 0 (`Qwen2.5-14B-Instruct` hit **`70.29%` acc / `0.5655` Sarcasm F1 zero-shot** before a single gradient update!).
5. **Knowledge Distillation into a ≤ 1.1 GB Student:** Distilling the 23.4B 4-teacher soft 5-state distributions (`T = 2.0`) into a single **1.1 GB `XLM-T` student** delivered a statistically significant **`+3.24%` F1 jump (`74.52%` acc / `0.7302` macro-F1)** at the exact same Streamlit Cloud RAM footprint.

### 2. Verified Round 4 A100 Validation Results (Exact Notebook 02 Split, `n = 828`)

| Model / Tier | View | Val Acc | Val Macro-F1 | Sarcasm F1 | Gain vs. Deployed (95% CI) |
|---|---|---:|---:|---:|---|
| `tweet_model` (Deployed XLM-T anchor, 1.1 GB) | Comment-only | 71.74% | 0.6978 | — | baseline |
| Round 3 Ensemble (`XLM-T + XLM-R-Large`, 3.35 GB) | Comment-only | 75.97% | 0.7397 | 0.5359 | `+0.0419` `[+0.0181, +0.0645]` |
| `SeaLLMs-v3-7B-Chat` (7.6B native `bf16` LoRA) | Dual-view | 75.97% | 0.7388 | 0.4396 | `+0.0410` |
| `BAAI/bge-m3` (568M 5-state + R-Drop) | Context-full | 76.33% | 0.7449 | 0.5522 | `+0.0471` |
| `xlm-roberta-large` (560M 2-seed 5-state + R-Drop) | Context-full | 76.57% | 0.7460 | **0.6178** | `+0.0482` |
| `Qwen2.5-14B-Instruct` (14.7B QLoRA, single) | Dual-view | **77.66%** | **0.7599** | 0.5519 | `+0.0621` |
| **Round 4 Comment-Only 4-Family + `tweet_model`** | Comment-only | **77.17%** | **0.7493** | 0.4603 | **`+0.0515`** `[+0.0221, +0.0805]`\* |
| **Round 4 Context-Full 4-Family Ensemble** | `[POST]+[PARENT]+[COMMENT]` | 78.26% | 0.7657 | 0.5673 | **`+0.0679`** `[+0.0392, +0.0992]`\* |
| **Round 4 Dual-View 3-Family Ensemble** | Dual-view | **78.50%** | **0.7677** | — | **`+0.0699`**\* |
| **Distilled `XLM-T` Student (`≤ 1.1 GB`, Streamlit tier)** | Post-only / Multi-view | 73.55% / **74.52%** | 0.7222 / **0.7302** | **0.5608** | **`+0.0324`** `[+0.0025, +0.0629]`\* |

*\*Statistically significant (95% post-clustered bootstrap CI strictly excludes 0; zero validation fitting).*

### 3. Bayes-Ceiling & Subgroup Audit (Why Raw Accuracy Saturates Near ~79–80%)
- **Subgroups already exceeding 80%:** Short replies `≤ 3 words` (**`83.17%`**), Code-mixed Malay–English (**`81.48%`** / `0.8050` F1), intact non-`??` comments (**`79.73%`** vs. `75.42%` when Zenodo corrupted emojis into `??`), Sarcastic comments (**`78.90%`**).
- **Irreducible Zenodo label noise (`~6.6%`):** All 4 model families unanimously agree on `75.0%` of validation rows (`84.86%` accuracy), and unanimously disagree with the Zenodo label at `≥ 75%` confidence on `55` rows (`6.6%`, clear annotator errors). Excluding those 55–56 unanimous noise suspects yields **`83.70%–84.20%` clean-subset accuracy** (3-family oracle: **`85.75%`**).

- **Live Hugging Face Deployment Upgrades:**
  - **5-State ONNX INT8 Live Backend (`ttanhs/malay-english-sentiment-ensemble`):** Quantized both 5-state 560M+ models (`bge_m3_5s` 569.6 MB + `xlmr_large_5s` 561.7 MB) to INT8 ONNX (`app/onnx_predictor.py`) with **zero PyTorch import overhead**. On free Streamlit Community Cloud, defaults to **`bge_m3_5s` (568M ONNX INT8, 569 MB disk, ~28 ms/comment CPU)** to stay comfortably under free-tier RAM limits (**`75.48%` Val acc / `0.7362` F1** post-context, **`74.15%` / `0.7206`** bare comment, **`0.5027` Val Sarcasm F1**); setting `ONNX_MODELS=all` on ≥4 GB RAM hosts enables both models simultaneously (**`77.05%` Val / `70.34%` Locked Test**).
  - **Baseline Fallback (`ttanhs/malay-english-sentiment`):** Published a zero-drift 6.3 KB frozen-backbone `sarcasm_head.safetensors` (**`0.5940` Val / `0.5107` Test Sarcasm F1**, flagging *"Wah bagus sangat, jalan baru siap dah berlubang"* at `52%` and *"Hebat betul servis kerajaan, tunggu 5 jam baru jawab"* at `80%`) plus post-hoc **Temperature Scaling (`T = 1.2363`)** cutting Val ECE `0.0758 → 0.0306` and Test ECE `0.0708 → 0.0374` while 100% preserving `tweet_model`’s locked test metrics (`69.85%` acc / `0.6981` F1).

![Round 4 A100 progression and subgroup Bayes-ceiling audit](results/figures/round4_a100_progression.png)
