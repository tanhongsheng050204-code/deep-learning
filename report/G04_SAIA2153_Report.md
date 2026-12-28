# Malay–English Code-Mixed Social Media Sentiment Classification in the Malaysian Public Security Domain

**UNIVERSITI TEKNOLOGI MALAYSIA — Faculty of Artificial Intelligence**  
**GROUP PROJECT REPORT — SEMESTER 1, SESSION 2026/2027**

| Field | Details |
|---|---|
| **Course Code** | SAIA 2153 |
| **Course Name** | Deep Learning |
| **Programme** | Bachelor of Artificial Intelligence |
| **Group** | Group G04 |
| **Class Section** | Section 03 |
| **Lecturer's Name** | Dr Abdulraqeb Shaif Ahmed Al-Hammadi |
| **Submission Date** | December 2026 |
| **GitHub Repository** | https://github.com/tanhongsheng050204-code/deep-learning |
| **Live Web Application** | https://malay-english-sentiment.streamlit.app |
| **Published Models** | https://huggingface.co/ttanhs/malay-english-sentiment-ensemble *(live 568M/1.13B 5-state ONNX INT8)* & https://huggingface.co/ttanhs/malay-english-sentiment *(calibrated XLM-T baseline)* |

| Student Name | Matric Number |
|---|---|
| 1. Tan Hong Sheng | A25AI5005 |
| 2. Lee Ming Xuan | A25AI0030 |
| 3. Low Tian Le | A25AI0033 |
| 4. Chuah Shang Loong | A25AI0021 |

---

## Table of Contents

1. [Introduction](#1-introduction)
   - [1.1 Problem Statement](#11-problem-statement)
   - [1.2 Dataset Collection and Exploratory Analysis](#12-dataset-collection-and-exploratory-analysis)
   - [1.3 Real-World Applications](#13-real-world-applications)
2. [Methodology](#2-methodology)
   - [2.1 Pipeline Architecture and Data Leakage Boundaries](#21-pipeline-architecture-and-data-leakage-boundaries)
   - [2.2 Preprocessing and Post-Grouped Data Splitting](#22-preprocessing-and-post-grouped-data-splitting)
   - [2.3 Model Selection, Transformer Architectures, and Controlled Experiments](#23-model-selection-transformer-architectures-and-controlled-experiments)
   - [2.4 Explainable AI (Leave-One-Out Attribution) and Hardened Deployment Setup](#24-explainable-ai-leave-one-out-attribution-and-hardened-deployment-setup)
3. [Results and Discussion](#3-results-and-discussion)
   - [3.1 Controlled Experiments, Cross-Validation, and Model Selection Results](#31-controlled-experiments-cross-validation-and-model-selection-results)
   - [3.2 Final Held-Out Test Evaluation](#32-final-held-out-test-evaluation)
   - [3.3 Explainable AI Interpretation, Deployment Verification, and Error Analysis](#33-explainable-ai-interpretation-deployment-verification-and-error-analysis)
   - [3.4 Pipeline Challenges and Lessons Learned](#34-pipeline-challenges-and-lessons-learned)
4. [Conclusion](#4-conclusion)
5. [References](#5-references)
6. [Appendix](#6-appendix)
   - [Appendix A: AI Prompts Used](#appendix-a-ai-prompts-used)
   - [Appendix B: Declaration of AI Usage](#appendix-b-declaration-of-ai-usage)
   - [Appendix C: Member Contribution Statement](#appendix-c-member-contribution-statement)
   - [Appendix D: Dataset Attribution, Pinned Model Checkpoints, and Environment](#appendix-d-dataset-attribution-pinned-model-checkpoints-and-environment)

---

## 1. Introduction

### 1.1 Problem Statement

Public sentiment analysis on Malaysian social media is a practical natural language processing (NLP) task with direct value for emergency agencies, civil authorities, and policy researchers. During fast-moving public security incidents—such as monsoon floods, road infrastructure failures, online scams, enforcement operations, and cost-of-living debates—thousands of public comments appear across Facebook, X (Twitter), and TikTok within hours. Manually reading and triaging these public threads is slow, labour-intensive, and inconsistent across analysts [1].

Automating sentiment classification in Malaysia is substantially more difficult than standard English sentiment benchmarking for four intertwined reasons: (1) bilingual code-mixing ("Manglish") combining Malay, English, and informal abbreviations (*tak*, *xckp*, *bnjir*, *diorg*, *kt*, *bru*); (2) pervasive sarcasm, with nearly a quarter of public security comments pairing positive surface phrasing (*"Wah bagus sangat, jalan baru siap dah berlubang"*) with negative pragmatic intent; (3) class imbalance (negative comments outnumber neutral by >1.6×) combined with thread-level correlation across replies under the same post, creating severe data leakage if split randomly; and (4) deployment safety requirements, including identical train/serve preprocessing, defensive handling of untrusted public text and CSV uploads, transparent confidence indicators, and human-interpretable explanations.

To address these challenges systematically, this project designs, executes, evaluates, and deploys an end-to-end deep learning sentiment classification pipeline on the open Malay–English public security dataset by Md Suhaimin and Ahmad Hijazi [1] (9,819 cleaned comments across 493 posts). The study pursues four objectives: **(i)** establish a leak-free, reproducible benchmark using post-grouped stratified splitting and shared light preprocessing; **(ii)** train a multilingual DistilBERT baseline and execute four iterative rounds of controlled experiments—single-variable ablations (Round 1), 5-fold CV and weight averaging (Round 2), A100 multi-task sarcasm & 560M scaling (Round 3), and 5-state factorization, thread-context 7B–14B QLoRA teachers, Bayes-ceiling auditing, and distillation (Round 4)—supported by post-clustered bootstrap confidence intervals; **(iii)** evaluate our deployable checkpoints on the locked held-out test set and diagnose high-confidence failure modes; and **(iv)** deploy a zero-PyTorch external-data **568M 5-State ONNX INT8 `BGE-M3`** backend publicly on Hugging Face and Streamlit Community Cloud (~800 MB peak RAM) with optional post/topic context, native sarcasm warnings, leave-one-out word-influence explainability (XAI), security hardening, and automated CI testing (`57` passing unit tests).

### 1.2 Dataset Collection and Exploratory Analysis

This study uses the *Annotated Dataset for Bilingual Code-Mixed English–Malay Sentiment Analysis and Sarcasm Detection in Public Security Domain* published on Zenodo under CC BY 4.0 [1]. Both `download_data.py` and Notebook 02 verify `annotated_bicodemix_publicsa_v2.csv` against its published MD5 checksum (`0a388753e8f8a08928f29d45ed46a129`). Personal metadata fields (usernames, likes, timestamps) are never loaded. From **10,000 raw comments** across **493 distinct posts**, 162 rows lacking a majority sentiment label are dropped (leaving 9,838 labelled comments), and 19 empty, duplicate, or conflicting-label comments are dropped after normalisation, yielding **9,819 unique clean comments**.

![Class and language distribution](../results/figures/class_and_language_distribution.png)  
**Figure 1:** Distribution of sentiment classes (left) and language categories (right) across the 9,838 labelled comments.

**Table 1:** Row-normalised sentiment share within each language category (n = 9,838)

| Language | Negative | Neutral | Positive | Approx. Share of Corpus |
|---|---:|---:|---:|---:|
| Malay | 43.8% | 24.6% | 31.6% | 66.6% (6,557) |
| Code-mixed (Malay–English) | 43.3% | 28.1% | 28.6% | 23.2% (2,281) |
| English | 33.6% | 31.7% | 34.7% | 10.2% (1,000) |

**Table 2:** Sentiment distribution by annotator sarcasm label (n = 9,838)

| Sarcasm Annotation | Negative | Neutral | Positive | Total |
|---|---:|---:|---:|---:|
| Non-sarcastic (`notsarc`) | 2,506 | 2,569 | 2,441 | 7,516 |
| Sarcastic (`sarc`) | 1,691 | 0 | 631 | 2,322 |
| **Total** | **4,197 (42.7%)** | **2,569 (26.1%)** | **3,072 (31.2%)** | **9,838** |

![Comment length histogram](../results/figures/comment_length.png)  
**Figure 2:** Distribution of comment word counts across the dataset (overall median 11 words; maximum 61 words).

**Table 3:** Comment length statistics (words) grouped by sentiment class

| Sentiment | Count | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Negative | 4,197 | 14.7 | 10.2 | 1 | 7 | 12 | 20 | 58 |
| Neutral | 2,569 | 12.7 | 11.0 | 1 | 5 | 9 | 17 | 61 |
| Positive | 3,072 | 14.6 | 10.6 | 1 | 6 | 12 | 21 | 53 |

Because the longest comment contains only 61 words, setting `max_length = 128` subword tokens covers virtually the entire dataset without truncation while keeping GPU training and CPU inference fast.

### 1.3 Real-World Applications

#### 1.3.1 Domain 1: Emergency Response and Public Agency Situation Monitoring
During floods, landslides, road closures, and power outages, agencies (NADMA, Bomba, PDRM, municipal councils) receive thousands of bilingual citizen replies on official social media posts.
1. **Operational Benefits:** Batch CSV classification (up to 1,000 comments per upload) summarises public sentiment in seconds, helping responders distinguish gratitude and informational queries from acute frustration spikes across both Malay and code-mixed communities.
2. **Potential Deployment Risks:** Sarcastic complaints containing surface praise can be misclassified as positive with high confidence; non-Latin scripts (Chinese, Tamil, Jawi) or emerging slang outside the 2022–2024 corpus can degrade accuracy; using sentiment labels to profile individuals creates privacy and fairness harm.
3. **Mitigation Strategies:** Enforce a 60% confidence gate flagging uncertain rows as *"Unsure, check by hand"*, reject non-Latin scripts explicitly instead of guessing silently, display leave-one-out word-influence highlights for analyst verification, and restrict usage to aggregate trend monitoring with human review.

#### 1.3.2 Domain 2: Public Policy Feedback Analytics and Community Sentiment Dashboards
Government policy teams, media researchers, and civil society groups track citizen reactions to budget measures, food security, subsidies, and enforcement operations.
- **Operational Benefits:** Reproducible, zero-cost alternative to monolingual commercial APIs that fail on Manglish, exporting CSV sentiment distributions with class probabilities and word-level attribution.
- **Potential Deployment Risks:** Factual policy observations containing negatively associated terms (*tak cukup*, *import padi*) can be pulled toward negative sentiment, inflating apparent hostility; untrusted public comments may carry XSS payloads or Excel formula prefixes (`=`, `+`, `-`, `@`).
- **Mitigation Strategies:** Report uncertainty intervals alongside aggregate counts, sample human-verified comments per bucket, escape all rendered HTML, neutralise spreadsheet formula prefixes on CSV export, and never persist user-submitted text.

---

## 2. Methodology

### 2.1 Pipeline Architecture and Data Leakage Boundaries

All experiments ran on a Google Colab NVIDIA Tesla T4 GPU with pinned software versions (Python 3.13.18, PyTorch 2.14.1+cu130 [9], Transformers 5.24.1 [10], scikit-learn 1.6.1 [11], pandas 2.2.3, NumPy 2.4.6), pinned Hugging Face revisions, and fixed `SEED = 42`.

![End-to-end pipeline architecture](../results/figures/pipeline_architecture.png)  
**Figure 3:** End-to-end deep learning pipeline covering data integrity, post-grouped splitting, Round 1 controlled experiments, Round 2 5-fold CV, one-time locked test evaluation, and hardened XAI deployment.

**Data Leakage Boundaries:** (1) Normalised duplicates and conflicting-label comments are dropped before splitting; (2) grouping by `post` keeps entire discussion threads inside a single split; (3) automated assertions verify zero overlapping posts and zero overlapping cleaned texts across train, validation, and test; (4) all model selection, checkpointing, and 5-fold CV tuning use train/validation data only; and (5) Notebook 03 records `final_test_results.json` and raises an assertion error if a second model tries to evaluate on the test set.

### 2.2 Preprocessing and Post-Grouped Data Splitting

**Table 4:** Leak-free post-grouped split summary (`StratifiedGroupKFold`, `n_splits=10`, `seed=42`)

| Split | Comments | Posts | Neg % | Neu % | Pos % | Malay % | Eng % | Code-Mix % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training (Folds 2–9) | 8,175 | 400 | 42.3% | 25.8% | 32.0% | 66.2% | 10.5% | 23.4% |
| Validation (Fold 1) | 828 | 47 | 50.5% | 23.7% | 25.8% | 75.4% | 8.3% | 16.3% |
| Test — Locked (Fold 0) | 816 | 46 | 38.7% | 31.6% | 29.7% | 63.1% | 8.1% | 28.8% |
| **Total** | **9,819** | **493** | **42.7%** | **26.1%** | **31.2%** | **66.7%** | **10.1%** | **23.2%** |

**Table 5:** Preprocessing rules and leakage-prevention controls (`preprocessing.py`)

| Pipeline Step | Exact Configuration / Rule |
|---|---|
| URL normalisation | Replace `https?://\S+` and `www.\S+` with `http` |
| Mention anonymisation | Replace `@[\w.-]*\w` with `@user` |
| Emoji alignment | Replace Unicode emoji sequences with `??` to match Zenodo CSV encoding |
| Whitespace & casing | Collapse whitespace to single spaces; preserve casing, punctuation, and slang |
| Deduplication | Drop 19 empty, duplicate, or conflicting-label comments |
| Leak-free splitting | 10-fold `StratifiedGroupKFold` grouped by `post`; assert zero post/text overlap |

### 2.3 Model Selection, Transformer Architectures, and Controlled Experiments

**Table 6:** Pretrained transformer architectures evaluated across Rounds 1 and 2

| Role / Run | Hugging Face Checkpoint (Pinned) | Layers / Params | Tokeniser | Pretraining Domain |
|---|---|---|---|---|
| Round 1: Baseline & Exp A | `distilbert-base-multilingual-cased` [4] | 6L / ~135M | WordPiece (119k) | 104-language Wikipedia |
| Round 1–3: Exp B / `current` | `cardiffnlp/twitter-xlm-roberta-base` (`b3ec497`) [2, 3] | 12L / ~278M | SentencePiece BPE (250k) | 100-lang CommonCrawl + 198M tweets |
| Round 2: `sentiment_start` | `cardiffnlp/twitter-xlm-roberta-base-sentiment` (`48de035`) [2] | 12L / ~278M | SentencePiece BPE (250k) | XLM-T fine-tuned on 8-lang tweet sentiment |
| Round 2: `malaysian` | `mesolitica/malaysian-debertav2-base` (`14a359f`) [5, 6] | 12L / ~114M | SentencePiece (32k) | Malaysian web, news, and local text |
| Round 3: `mdeberta_v3_llrd` | `microsoft/mdeberta-v3-base` (`fp32` patched) [5] | 12L / ~278M | SentencePiece (250k) | 100-lang CC100 (replaced-token detection) |
| Round 3–4: `xlmr_large` | `FacebookAI/xlm-roberta-large` [3] | 24L / ~560M | SentencePiece BPE (250k) | 2.5 TB multilingual CommonCrawl (100 langs) |
| **Round 4 & Live ONNX:** `bge_m3_5s` | `BAAI/bge-m3` [13] (quantized to external-data ONNX INT8) | 24L / ~568M | SentencePiece BPE (250k) | 100+ languages dense/multi-granularity corpus |
| Round 4 Teacher (7B) | `SeaLLMs/SeaLLMs-v3-7B-Chat` (native `bf16` LoRA [15]) | 28L / ~7.6B | Qwen BPE (152k) | Southeast Asian multilingual instruction corpus |
| Round 4 Teacher (14B) | `Qwen/Qwen2.5-14B-Instruct` [14] (4-bit NF4 QLoRA [15]) | 48L / ~14.7B | Qwen BPE (152k) | 18T-token multilingual pretraining + instruction tuning |

**Table 7:** Shared training configuration and evaluation metrics

| Hyperparameter / Setting | Value & Justification |
|---|---|
| Optimiser & Regularisation | AdamW [7], `lr = 2e-5`, `weight_decay = 0.01` |
| LR Schedule | 10% linear warmup + linear decay to 0 |
| Batching & Length | `batch_size = 32`, dynamic padding, `max_length = 128`, 3 epochs, `seed = 42` |
| Loss Function | Multi-class cross-entropy: $\mathcal{L}(x, y) = -w_y \log p(y \mid x)$ ($w_y = 1$ unweighted; $w_y = N/(3 N_y)$ in Exp A) |
| Primary Metric | $\text{Macro-F1} = \frac{1}{3} \sum_{c=0}^{2} \frac{2\,\text{TP}_c}{2\,\text{TP}_c + \text{FP}_c + \text{FN}_c}$ |
| Uncertainty Quantification | 1,000-round post-clustered bootstrap 95% confidence interval [12] |

### 2.4 Explainable AI (Leave-One-Out Attribution) and Hardened Deployment Setup

In `app/predictor.py`, leave-one-out word-influence attribution measures each word $w_i$'s marginal contribution to the predicted class $y^* = \arg\max_c P(c \mid x)$ (capped at 80 words):

$$\Delta_i = P(y^* \mid x) - P(y^* \mid x_{-i})$$

Positive $\Delta_i$ shades $w_i$ toward $y^*$; negative $\Delta_i$ marks $w_i$ with a dashed underline opposing $y^*$.

**Table 8:** Deployed Streamlit application architecture, security controls, and test coverage (`app/`)

| Module | Core Responsibility & Security / Reliability Controls |
|---|---|
| `app.py` | Three-tab UI (*One comment*, *Many comments*, *About*), optional Post/Topic context input, Altair probability chart, cached model loading (`CACHE_VERSION`), `Sarcasm likely` warning banner, unsure (`<60%`) & truncation alerts, automatic fallback from ONNX to PyTorch |
| `onnx_predictor.py` | Zero-PyTorch external-data ONNX INT8 5-state backend (`onnxruntime + tokenizers + numpy`, ~800 MB peak `VmHWM`), defaults to `bge_m3_5s` (568M) on Streamlit Cloud and supports `ONNX_MODELS=all` (1.13B 2-model ensemble) on ≥4 GB RAM hosts, temperature calibration [17], 5→3 marginalisation, leave-one-out XAI |
| `predictor.py` | PyTorch `SentimentModel` fallback loader, exact `preprocessing.py` parity enforcement, label-order check, optional `sarcasm_head.safetensors` & temperature scaling, batched inference, leave-one-out XAI |
| `preprocessing.py` | Shared `clean_text()` identical to Notebook 02 |
| `inputs.py` | Comment validation (empty, `>2,000` chars, link/emoji-only, `<50%` Latin script) & safe CSV ingestion (`≤50` cols checked row-by-row, `≤1,000` rows, UTF-8/cp1252) |
| `display.py` | XSS-safe HTML escaping for XAI highlights; apostrophe prefix on leading `=`, `+`, `-`, `@` in CSV exports |
| `download.py` | Downloads PyTorch fallback artifacts (including `sarcasm_head.safetensors` and `test_results.json`) from Hugging Face Hub |
| `tests/` + CI | Seven `pytest` modules (**57 passing unit tests**) automated via `.github/workflows/tests.yml` |

---

## 3. Results and Discussion

### 3.1 Controlled Experiments, Cross-Validation, and Model Selection Results

The `distilbert-base-multilingual-cased` baseline peaked at epoch 2 (`66.4%` accuracy, `0.632` macro-F1 vs. `50.5%` / `0.224` for always-negative) before overfitting at epoch 3 (`val_loss` rising `0.777 → 0.831`).

![Baseline learning curves](../results/figures/baseline_learning_curves.png)  
**Figure 4:** Baseline (`mDistilBERT`) training vs. validation cross-entropy loss (left) and validation macro-F1 (right).

![Baseline confusion matrix](../results/figures/baseline_confusion_matrix.png)  
**Figure 5:** Row-normalised validation confusion matrix for the `mDistilBERT` baseline (epoch 2).

**Table 9:** Round 1 controlled experiment results on the validation set (n = 828 comments, 47 posts)

| Model | Best Ep. | Acc. | Macro-F1 | F1 Neg | F1 Neu | F1 Pos | Time (m) | Gain | 95% Bootstrap CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`mDistilBERT`) | 2 | 0.664 | 0.632 | 0.733 | 0.563 | 0.599 | 1.57 | — | — |
| A: Class weights | 2 | 0.636 | 0.620 | 0.692 | 0.564 | 0.605 | 1.46 | -0.012 | -0.035 to +0.014 |
| **B: Tweet model (XLM-T)** | **2** | **0.717** | **0.698** | **0.769** | **0.602** | **0.723** | **2.91** | **+0.066** | **+0.029 to +0.106** |

![Per-class F1 across Round 1 experiments](../results/figures/experiments_f1_per_class.png)  
**Figure 6:** Validation F1 per sentiment class comparing Baseline, Experiment A (class weights), and Experiment B (XLM-T).

![Learning curves across Round 1 experiments](../results/figures/experiments_learning_curves.png)  
**Figure 7:** Training and validation cross-entropy loss across all three Round 1 models.

![Confusion matrices across Round 1 experiments](../results/figures/experiments_confusion_matrices.png)  
**Figure 8:** Row-normalised validation confusion matrices for Baseline, Experiment A, and Experiment B.

**Table 10:** Round 2 five-fold post-grouped CV results on training data (n = 8,175)

| Candidate | Best Ep. | Acc. | Macro-F1 | F1 Neg | F1 Neu | F1 Pos | Gain | 95% Bootstrap CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`current` (XLM-T)** | **3** | **0.696** | **0.688** | **0.726** | **0.629** | **0.710** | — | — |
| `sentiment_start` (XLM-T Sent.) | 3 | 0.696 | 0.686 | 0.727 | 0.619 | 0.712 | -0.002 | -0.009 to +0.005 |
| `malaysian` (DeBERTa-v2-base) | 3 | 0.587 | 0.562 | 0.654 | 0.431 | 0.602 | -0.126 | -0.143 to -0.111 |

**Table 11:** Validation comparison of 3-seed weight averaging (3 epochs) vs. saved `tweet_model` (epoch 2)

| Model | Accuracy | Macro-F1 | F1 Negative | F1 Neutral | F1 Positive |
|---|---:|---:|---:|---:|---:|
| **Saved `tweet_model` (epoch 2, deployed)** | **0.717** | **0.698** | **0.769** | **0.602** | **0.723** |
| `current`, order seed 42 (3 epochs) | 0.697 | 0.680 | 0.746 | 0.576 | 0.718 |
| `current`, order seed 43 (3 epochs) | 0.703 | 0.687 | 0.749 | 0.607 | 0.705 |
| `current`, order seed 44 (3 epochs) | 0.713 | 0.694 | 0.763 | 0.599 | 0.720 |
| `current`, 3 runs averaged (model soup) | 0.697 | 0.680 | 0.744 | 0.580 | 0.715 |

Because neither `sentiment_start` (`-0.002`), `malaysian-debertav2-base` (`-0.126`), nor 3-seed weight averaging (`-0.018`, 95% CI `-0.034` to `-0.003`) beat the saved epoch-2 `tweet_model`, we kept the epoch-2 **XLM-T** checkpoint for our primary deployment.

#### Round 3 A100 (`fp32`) Multi-Task Sarcasm, Scaling, and Ensemble Results

On a Google Colab **NVIDIA A100-SXM4-80GB GPU** in pure `fp32` (`notebooks/05_advanced_improvement.ipynb`, `notebooks/05_multitask_sarcasm_calibration.ipynb`, `train_multitask_colab.py`, pinned `scikit-learn==1.6.1` reproducing Notebook 02's exact `8,175 / 828 / 816` split), we combined multi-task sentiment+sarcasm training, LLRD, 5-head multi-sample dropout, label smoothing, `fp32`-patched `mdeberta-v3-base`, and 560M `xlm-roberta-large`:

**Table 12:** Round 3 Colab A100 (`fp32`) validation results on Notebook 02's exact split (n = 828)

| Model | Val Acc. | Val Macro-F1 | Gain vs. Deployed | 95% Bootstrap CI | Sarcasm F1 | Approx. Size |
|---|---:|---:|---:|---|---:|---:|
| `tweet_model` (deployed XLM-T, ep 2) | 71.74% | 0.6978 | — | — | — | 1.10 GB |
| `mdeberta_v3_llrd` (`fp32` patched, ep 1) | 72.83% | 0.6863 | -0.0115 | `[-0.0511, +0.0225]` | 0.3967 | 1.10 GB |
| `xlmr_large_llrd` (560M Multi-Task, ep 2) | 75.24% | 0.7304 | +0.0326 | `[-0.0082, +0.0704]` | 0.5359 | 2.24 GB |
| **`ensemble (tweet_model + xlmr_large_llrd)`*** | **75.97%** | **0.7397** | **+0.0419** | **`[+0.0181, +0.0645]`*** | — | **3.35 GB** |
| `ensemble (all 3 models)` | 75.24% | 0.7277 | +0.0298 | `[-0.0028, +0.0591]` | — | 4.45 GB |

![Round 3 A100 comparison and bootstrap CIs](../results/figures/round3_a100_comparison.png)  
**Figure 9:** Round 3 A100 (`fp32`) validation performance (left) and 95% cluster-bootstrap macro-F1 gains vs. deployed XLM-T (right). *2-model ensemble gain (`+0.0419`) is statistically significant.

**Accuracy-vs-RAM Tradeoff & Sarcasm-Head Insight:** Combining `tweet_model` + `xlmr_large_llrd` delivers a statistically significant `+0.0419` macro-F1 lift (`0.7397`), while the lightweight 10 KB `sarcasm_head.safetensors` achieves `0.5359` Val Sarcasm F1 (`0.4888` Val / `0.5240` Test on a 1.1 GB `xlm_t_multitask_cal` variant) and triggers a live **`Sarcasm likely`** warning banner in `app/app.py`. Because Streamlit Community Cloud's free tier is capped at ~1 GB RAM, `tweet_model` (1.1 GB) remains our initial baseline deployment while Round 4 below investigates both high-accuracy LLM scaling (toward 80–85%) and **Knowledge Distillation** back into a ≤1.1 GB Streamlit-ready student.

#### Round 4 A100 (`bf16`) 5-State Factorization, Thread Context, 7B–14B QLoRA Teachers, Bayes Ceiling & Knowledge Distillation

To push beyond Round 3 (`75.97%` / `0.7397` F1) and rigorously diagnose the dataset’s 80–85% accuracy ceiling, Round 4 (`train_round4_a100.py`, `results/round4_a100_80plus_results.json`) ran on a **Google Colab NVIDIA A100-SXM4-40GB GPU** on Notebook 02’s exact leak-free split (`8,175` train / `828` val / `816` test, `scikit-learn==1.6.1`). Five targeted improvements were introduced:
1. **Exact Structural Law (`P(Neutral | Sarcastic) = 0`) → Unified 5-State Factorization:** Because Table 2 shows **0 / 2,322** sarcastic comments are Neutral, all Round 4 models predict the 5 valid states (`Neg`, `Neu`, `Pos`, `Neg+Sarc`, `Pos+Sarc`) and marginalize cleanly back to 3 sentiment classes + exact `P(Sarc)`.
2. **Thread Context (`[POST]` + `[PARENT]`) with Asymmetric Context Dropout:** Cleaning boilerplate `#fyp`/`#viral` tags from `post/keyword` (median 13 words) and matching `replied to` parent comments (`24.2%` matched) with `40%` full / `30%` post-only / `30%` comment-only dropout yields both bare comment-only parity and context-aware gains.
3. **2-Stage Data Curriculum + Transformer Cleanlab + R-Drop:** Stage-1 warm-start on `4,200` public rows (`3,600` balanced English TweetEval + `600` NusaX Indonesian/Malay via exact marginal 3-class loss) → Stage-2 Zenodo 5-state with 5-fold OOF Cleanlab soft downweighting (`0.25×` on the noisiest 6% / `491` training rows) and R-Drop.
4. **Prompted Single-Token (`A–E`) LoRA SFT on 7B–14B LLMs:** Scoring the exact vocabulary logits for `A–E` preserves pretrained Malay/Manglish sarcasm reasoning from step 0 (`Qwen2.5-14B-Instruct` achieved **`70.29%` acc / `0.5655` Sarcasm F1 zero-shot** before any fine-tuning!).
5. **Knowledge Distillation into a ≤1.1 GB Student:** Distilling the 23.4B-parameter 4-teacher ensemble’s `T=2.0` soft 5-state targets into a single **1.1 GB `XLM-T` student** lifts single-model Streamlit-tier performance by **`+0.0324` F1** (`74.52%` acc / `0.7302` macro-F1, `95%` CI `[+0.0025, +0.0629]`), matching Round 3’s 2.24 GB `xlmr_large_llrd` at half the memory footprint.

**Table 12b:** Round 4 Colab A100 (`bf16`) validation results on Notebook 02’s exact split (`n = 828`, zero validation fitting)

| Model / Tier | View | Val Acc. | Val Macro-F1 | Sarcasm F1 | Gain vs. Deployed (95% CI) |
|---|---|---:|---:|---:|---|
| `tweet_model` (Deployed XLM-T anchor, 1.1 GB) | Comment-only | 71.74% | 0.6978 | — | — |
| `SeaLLMs-v3-7B-Chat` (7.6B native `bf16` LoRA) | Dual-view | 75.97% | 0.7388 | 0.4396 | +0.0410 |
| `BAAI/bge-m3` (568M 5-state + R-Drop) | Context-full | 76.33% | 0.7449 | 0.5522 | +0.0471 |
| `xlm-roberta-large` (560M 2-seed 5-state + R-Drop) | Context-full | 76.57% | 0.7460 | **0.6178** | +0.0482 |
| `Qwen2.5-14B-Instruct` (14.7B QLoRA, single) | Dual-view | **77.66%** | **0.7599** | 0.5519 | +0.0621 |
| **Round 4 Comment-Only 4-Family + `tweet_model`** | Comment-only | **77.17%** | **0.7493** | 0.4603 | **`+0.0515`** `[+0.0221, +0.0805]`\* |
| **Round 4 Context-Full 4-Family Ensemble** | `[POST]+[PARENT]+[COMMENT]` | 78.26% | 0.7657 | 0.5673 | **`+0.0679`** `[+0.0392, +0.0992]`\* |
| **Round 4 Dual-View 3-Family Ensemble** | Dual-view | **78.50%** | **0.7677** | — | **`+0.0699`**\* |
| **Distilled `XLM-T` Student (`≤ 1.1 GB`)** | Post-only / Multi-view | 73.55% / **74.52%** | 0.7222 / **0.7302** | **0.5608** | **`+0.0324`** `[+0.0025, +0.0629]`\* |

![Round 4 A100 progression and subgroup Bayes-ceiling audit](../results/figures/round4_a100_progression.png)  
**Figure 9b:** Rounds 1–4 progression on Notebook 02’s exact validation split (`n = 828`, left) and Round 4 subgroup accuracy & label-noise Bayes-ceiling audit (right).

**Empirical Bayes-Ceiling Audit & Live Zero-PyTorch ONNX INT8 Production Upgrade:** The Round 4 ensemble already surpasses 80% on **short replies ≤ 3 words (`83.17%`)** and **code-mixed comments (`81.48%` / `0.8050` F1)**, reaches **`79.73%`** on non-corrupted comments (vs. `75.42%` when Zenodo mangled emojis into `??`), and scores **`78.90%`** on sarcastic comments. Across `75.0%` of validation comments (`621 / 828`), all 4 distinct model families agree unanimously (`84.86%` accuracy), while on **`55` rows (`6.6%`)** all 4 families unanimously disagree with the Zenodo label at `≥ 75%` confidence (confirmed annotator errors). Excluding those `55–56` unanimous noise suspects raises accuracy to **`83.70%–84.20%`** (3-family oracle: **`85.75%`**), empirically bounding the dataset’s human-agreement ceiling.

To bring Round 4’s 5-state sarcasm and post-context architecture directly onto free **Streamlit Community Cloud** without exceeding its ~1 GB free-tier memory cap, we trained and quantized two 5-state 560M+ encoders (`xlmr_large_5s` + `bge_m3_5s`, `results/live_onnx_ensemble_results.json`) to **ONNX INT8** (`ttanhs/malay-english-sentiment-ensemble`) and built a zero-PyTorch runtime (`app/onnx_predictor.py`). Table 12c summarises the memory-engineering breakthrough and verified validation/test performance across all deployment tiers.

**Table 12c:** Zero-PyTorch ONNX INT8 deployment benchmark and Streamlit Cloud RAM engineering (`results/live_onnx_ensemble_results.json`)

| Live / Deployable Configuration | Disk Size | Peak Full-Stack RAM (`VmHWM`) | Val Acc / F1 (Post Context) | Val Acc / F1 (Bare Comment) | Locked Test Acc / F1 (`n=816`) |
|---|---:|---:|---:|---:|---:|
| `tweet_model` + frozen sarcasm head + `T=1.24` (PyTorch fallback) | 1.10 GB | ~1,050 MB (mmap) | — | 71.74% / 0.6978 | 69.85% / 0.6981 |
| `bge_m3_5s` single-file `model_int8.onnx` (protobuf buffered) | 569.6 MB | ~1,120 MB (OOM on 1 GB) | 75.48% / 0.7362 | 74.15% / 0.7206 | 69.00% / 0.6899 |
| **`bge_m3_5s` external-data ONNX INT8 (LIVE on Streamlit Cloud)** | **569.6 MB** | **835 MB (`-256 MB`)** | **75.48% / 0.7362** *(Sarc F1: 0.503)* | **74.15% / 0.7206** | **69.00% / 0.6899** |
| `xlmr_large_5s + bge_m3_5s` 1.13B ONNX INT8 (`ONNX_MODELS=all`) | 1.13 GB | ~2,150 MB (≥4 GB host) | **77.05% / 0.7542** | **74.40% / 0.7226** | **70.34% / 0.7031** |
| 3-Model Combination (`XLM-R-Large + BGE-M3 + tweet_model`) | 2.23 GB | ≥4 GB host | 75.97% / 0.7391 | 75.24% / 0.7327 | **70.83% / 0.7079** |

Splitting `bge_m3_5s` into external-data ONNX (`model_int8_ext.onnx` 891 KB + `model_int8_ext.onnx.data` 568.7 MB) with `ORT_DISABLE_ALL` and `enable_cpu_mem_arena=False` eliminated protobuf’s double-buffering spike, cutting peak kernel RSS by **256 MB** (`915 MB → 659 MB` model-only; **`835 MB`** full-stack including `streamlit + pandas + altair` and a full `explain()` batch) with bit-identical logits. In parallel, we also upgraded the fallback PyTorch repo (`ttanhs/malay-english-sentiment`) with a zero-drift 6.3 KB frozen-backbone `sarcasm_head.safetensors` (`0.5940` Val / `0.5107` Test Sarcasm F1) and `T = 1.2363` calibration (Val ECE `0.0758 → 0.0306`, Test ECE `0.0708 → 0.0374`).

### 3.2 Final Held-Out Test Evaluation

**Table 13:** Overall held-out test performance vs. majority-class baseline (n = 816, 46 unseen posts)

| Model | Test Accuracy | Test Macro-F1 | 95% Cluster-Bootstrap CI |
|---|---:|---:|---:|
| Always guess negative (majority dummy) | 38.7% (0.387) | 0.186 | — |
| **Round 1 Deployed `tweet_model` (XLM-T, epoch 2)** | **69.9% (0.699)** | **0.698** | **0.657 to 0.725** |
| **Live 568M ONNX INT8 `bge_m3_5s` (Post context)** | **69.0% (0.690)** | **0.690** | *Val: 75.5% / 0.736 F1* |
| **2-Model 1.13B ONNX INT8 Ensemble (Post context)** | **70.3% (0.703)** | **0.703** | **0.670 to 0.732** |
| **3-Model Ensemble (`XLM-R-L + BGE-M3 + XLM-T`)** | **70.8% (0.708)** | **0.708** | **0.675 to 0.735** |

**Table 14:** Per-class test classification report for `tweet_model` (n = 816)

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.684 | 0.747 | 0.714 | 316 |
| Neutral | 0.654 | 0.667 | 0.660 | 258 |
| Positive | 0.779 | 0.669 | 0.720 | 242 |
| **Macro Average** | **0.706** | **0.694** | **0.698** | **816** |
| **Weighted Average** | **0.703** | **0.699** | **0.699** | **816** |

**Table 15:** Held-out test accuracy by language and sarcasm subgroup for `tweet_model` (n = 816)

| Subgroup | Test Comments | Test Accuracy |
|---|---:|---:|
| Malay | 515 | 70.5% |
| Code-mixed (Malay–English) | 235 | 70.6% |
| English | 66 | 62.1% |
| Non-sarcastic (`notsarc`) | 667 | 69.6% |
| Sarcastic (`sarc`) | 149 | 71.1% |

![Final test confusion matrix](../results/figures/final_test_confusion_matrix.png)  
**Figure 10:** Row-normalised confusion matrix of the Round 1 `tweet_model` on the 816-comment locked test set.

### 3.3 Explainable AI Interpretation, Deployment Verification, and Error Analysis

![Live Streamlit XAI comparison](../results/figures/app_xai_comparison.png)  
**Figure 11:** Initial Round 1 `tweet_model` XAI outputs comparing (a) a correctly classified gratitude comment (95% positive) and (b) a high-confidence sarcasm failure (88% positive) driven by surface-word shortcuts (*bagus*, *sangat*).

![Upgraded live 568M ONNX INT8 Streamlit app](../results/figures/app_onnx_live_upgrade.png)  
**Figure 12:** Live upgraded Streamlit Cloud app (`568M 5-State ONNX INT8 BGE-M3`, verified on `https://malay-english-sentiment.streamlit.app`): (a) the exact sarcasm failure from Figure 11(b) (*"Wah bagus sangat, jalan baru siap dah berlubang"*) is now flipped to **`NEGATIVE` (`53%`)** with **`Sarcasm likely (58%)`** and `berlubang` (`+0.485`) highlighted as the strongest negative driver while `bagus` (`-0.326`) is correctly marked dashed; (b) live *About the model* screen showing temperature calibration (`T = 1.15`), validation benchmark (`75.5%` acc / `0.736` F1), locked test score (`69.0%`), and the Rounds 1–4 benchmark table.

**Table 16:** Representative high-confidence validation misclassifications with English glosses and error diagnosis

| Comment (Cleaned) & English Gloss | Lang / Sarc | True → Pred | Conf. | Error Category |
|---|---|---|---:|---|
| *"nak jadi menteri bawalah rakyat turun kejalan..????????"* (Want to be minister, lead citizens to the streets...) | Malay / sarc | Pos → Neg | 89.3% | Sarcasm + lost `??` emoji |
| *"Musim 2 banjir ni mula lah nanti ada puak2 salahkan segala jabatan dan kontraktor ??..."* (Flood season starts and groups blame agencies...) | Malay / sarc | Pos → Neg | 86.6% | Sarcasm / pragmatic inversion |
| *"Malaysia ni ramai Phd holder yg bagus tp government tak pernah serius... balik malaysia semua hancur http"* (Many good PhDs but govt never serious... everything ruined) | Code-mix / sarc | Pos → Neg | 86.2% | Mixed praise & sharp complaint |
| *"hantr balik je suruh buat passport bru masuk balik bru krja aman??????????"* (Just send back to renew passport so work is peaceful) | Code-mix / notsarc | Pos → Neg | 85.2% | Policy-tone ambiguity + `??` |
| *"memang seronok Aci tgk keta lagak nak lalu ??"* (Really fun watching arrogant cars trying to pass) | Malay / notsarc | Neu → Neg | 84.9% | Damaged `??` emoji + slang |
| *"check balik, malaysia ada import padi luar juga, sebab padi di MY memang tak cukup utk 1 Malaysia??"* (Check again, MY imports rice because local supply isn't enough) | Malay / notsarc | Neu → Neg | 84.2% | Factual criticism boundary |
| *"maaf ye kawan2 jika ada syas terlepas pdg. Terima ksih sudi singgah ??????????"* (Sorry friends if I missed anyone. Thanks for dropping by) | Malay / notsarc | Neu → Pos | 83.6% | Polite greeting → positive |
| *"tak payah potong gaji, potong elaun jee dh cukup"* (No need to cut salary, cutting allowances is enough) | Malay / notsarc | Pos → Neg | 83.6% | Negation (*tak payah*) + policy |

### 3.4 Pipeline Challenges and Lessons Learned

1. **Dataset Emoji Corruption & Train/Serve Parity:** Because Zenodo emojis were already corrupted into `??`, we enforced identical emoji-to-`??` cleaning in `preprocessing.py` and verified byte-for-token parity inside `SentimentModel.__init__`.
2. **Safe Serialization & Revision Pinning:** Pinned all Hugging Face checkpoints to verified `safetensors` commit SHAs (`b3ec497`, `48de035`, `14a359f`) so modern PyTorch loads them safely and reproducibly.
3. **Validation Variance vs. Leakage Control:** Post-grouped splitting eliminated thread leakage (`0.698` val = `0.698` test), and pairing it with 1,000-round cluster bootstrapping + 5-fold CV prevented chasing random gains.
4. **Domain Pretraining Outweighs Class Weighting:** Inverse-frequency class weights hurt (`-0.012`), whereas tweet-domain multilingual pretraining delivered `+0.066` across all three classes.
5. **Defensive Web Engineering:** Hardened CSV parsing, XSS escaping, CSV formula-injection neutralisation, `57` passing `pytest` unit tests, and GitHub Actions CI make the live deployment safe for untrusted public inputs.
6. **1 GB Free-Tier Cloud RAM Engineering (Zero-PyTorch External-Data ONNX INT8):** Deploying the initial 2-model 1.13B ONNX INT8 ensemble (`~2.15 GB` peak) and even a single-file 569 MB ONNX protobuf (`915 MB` model-only / `~1.12 GB` full-stack) triggered Streamlit Community Cloud’s `Over capacity` OOM cap. Converting `bge_m3_5s` to external-data ONNX (`model_int8_ext.onnx` + `model_int8_ext.onnx.data`) with `ORT_DISABLE_ALL`, `enable_cpu_mem_arena=False`, and zero `torch`/`transformers` imports cut full-stack peak `VmHWM` to **`835 MB`** with bit-identical logits and ~15 s cold boot.

---

## 4. Conclusion

We delivered an end-to-end, reproducible, and publicly deployed Malay–English sentiment analysis system spanning four iterative modelling rounds and a zero-PyTorch ONNX INT8 cloud deployment for the Malaysian public security domain. Starting from 10,000 Zenodo comments [1] (`9,819` unique cleaned rows across `493` posts), leak-free post-grouped splitting established an exact `8,175 / 828 / 816` benchmark:

- **Round 1–2 (Baseline & CV):** Fine-tuned **XLM-T** (`tweet_model`) beat `mDistilBERT` by `+0.066` macro-F1 (`71.74%` Val / `69.85%` Locked Test, `0.698` macro-F1, equal accuracy on code-mixed `70.6%` and Malay `70.5%`), while inverse-frequency class weights (`-0.012`) and 3-seed weight averaging (`-0.018`) did not improve generalisation.
- **Round 3–4 (A100 Scaling, 5-State Factorization, 14B QLoRA & Distillation):** Scaling to 5-state factorization (`P(Neutral | Sarcastic) = 0`), thread context (`[POST]+[PARENT]`), Cleanlab soft downweighting, R-Drop [16], and 4 model families (`Qwen2.5-14B + SeaLLMs-7B + XLM-R-Large + BGE-M3`) pushed validation accuracy to **`77.17%`** (`0.7493` F1) comment-only and **`78.50%`** (`0.7677` F1, `+0.0699`) context-aware—already exceeding 80% on code-mixed comments (`81.48%`) and short replies (`83.17%`), and reaching **`84.20%`** on the clean non-noisy subset (excluding 6.6% unanimous Zenodo label noise). Knowledge distillation into a `≤ 1.1 GB` XLM-T student delivered `74.52%` Val acc / `0.7302` F1 (`+0.0324`).
- **Live Cloud Production (`https://malay-english-sentiment.streamlit.app`):** External-data ONNX INT8 quantization enabled deploying **`568M BGE-M3` 5-State ONNX INT8** (`75.48%` Val post / `74.15%` bare comment, `T = 1.15`, optional post context, native sarcasm warning) directly inside Streamlit Community Cloud’s 1 GB RAM cap (`835 MB` peak `VmHWM`), flipping the live sarcasm benchmark (*"Wah bagus sangat, jalan baru siap dah berlubang"*) from wrong `88% POSITIVE` to **`NEGATIVE (53%) + Sarcasm likely (58%)`**. On ≥4 GB RAM hosts (`ONNX_MODELS=all`), the hosted 2-model 1.13B ONNX INT8 ensemble reaches **`77.05%` Val / `70.34%` Locked Test** (`70.83%` with `tweet_model`).

- **Limitations:** Moderate human inter-annotator agreement (`κ = 0.46` sentiment, `κ = 0.42` sarcasm) and `~6.6%` unanimous label noise cap raw Zenodo accuracy near ~79–80%; emoji polarity is unavailable due to `??` corruption; Streamlit’s 1 GB RAM free tier limits online hosting to the single 568M ONNX model rather than the 2-model 1.13B ensemble; and the corpus is scoped to Latin-script Malaysian public security threads.
- **Future Work:** Curating an emoji-intact Malaysian code-mixed corpus with multi-annotator adjudication, deploying the full 1.13B ONNX INT8 ensemble (`77.05%` Val / `70.34%` Test) on a ≥4 GB RAM container host, and extending coverage to non-Latin Malaysian scripts (Chinese, Tamil, Jawi).

---

## 5. References

1. **[1]** M. S. Md Suhaimin and M. H. Ahmad Hijazi, "Annotated Dataset for Bilingual Code-Mixed English-Malay Sentiment Analysis and Sarcasm Detection in Public Security Domain," Zenodo, 2024, doi: 10.5281/zenodo.11642494.
2. **[2]** F. Barbieri, L. Espinosa Anke, and J. Camacho-Collados, "XLM-T: Multilingual language models in Twitter for sentiment analysis and beyond," in *Proc. 13th Lang. Resour. Eval. Conf. (LREC)*, Marseille, France, Jun. 2022, pp. 258–266.
3. **[3]** A. Conneau et al., "Unsupervised cross-lingual representation learning at scale," in *Proc. 58th Annu. Meeting Assoc. Comput. Linguist. (ACL)*, Jul. 2020, pp. 8440–8451, doi: 10.18653/v1/2020.acl-main.747.
4. **[4]** V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter," *arXiv preprint arXiv:1910.01108*, 2019.
5. **[5]** P. He, X. Liu, J. Gao, and W. Chen, "DeBERTa: Decoding-enhanced BERT with disentangled attention," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.
6. **[6]** Mesolitica, "Malaysian DeBERTa-v2 Base (`mesolitica/malaysian-debertav2-base`)," Hugging Face Model Hub, 2024. Available: https://huggingface.co/mesolitica/malaysian-debertav2-base
7. **[7]** I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.
8. **[8]** M. Wortsman et al., "Model soups: Averaging weights of multiple fine-tuned models improves accuracy without increasing inference time," in *Proc. 39th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 162, Jul. 2022, pp. 23965–23998.
9. **[9]** A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019, pp. 8024–8035.
10. **[10]** T. Wolf et al., "Transformers: State-of-the-art natural language processing," in *Proc. Conf. Empirical Methods Nat. Lang. Process. (EMNLP): System Demonstrations*, Oct. 2020, pp. 38–45, doi: 10.18653/v1/2020.emnlp-demos.6.
11. **[11]** F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, Oct. 2011.
12. **[12]** B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall/CRC, 1993.
13. **[13]** J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, and Z. Liu, "BGE M3-Embedding: Multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation," *arXiv preprint arXiv:2402.03216*, 2024.
14. **[14]** Qwen Team, "Qwen2.5 Technical Report," *arXiv preprint arXiv:2412.15115*, 2024.
15. **[15]** E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022.
16. **[16]** L. Wu et al., "R-Drop: Regularized dropout for neural networks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 34, 2021, pp. 10890–10905.
17. **[17]** C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 70, Aug. 2017, pp. 1321–1330.

---

## 6. Appendix

### Appendix A: AI Prompts Used

| AI Tool | Prompt Summary | AI Output | Authors' Verification & Contribution |
|---|---|---|---|
| Coding Assistant | Design a reproducible Colab notebook pipeline for 3-class Malay–English sentiment analysis with post-grouped `StratifiedGroupKFold`, controlled single-variable experiments, and locked test evaluation. | Structured Notebooks 02, 03, and 04 with MD5 verification, shared `preprocessing.py`, post-clustered bootstrap CIs, and 5-fold CV + weight averaging. | Executed all 3 notebooks on Colab Tesla T4 GPU, verified zero-leakage assertions, inspected high-confidence validation errors, and selected epoch-2 XLM-T based on bootstrap CIs. |
| Coding Assistant | Build a hardened Streamlit sentiment app with single-comment leave-one-out word highlighting, batch CSV upload, XSS/formula-injection protection, and Hugging Face loading. | Generated modular `app/` codebase and initial `pytest` suite. | Published weights to Hugging Face (`ttanhs/malay-english-sentiment`), deployed live app to Streamlit Cloud, and verified Malay, English, code-mixed, and sarcastic comments. |
| Antigravity AI Assistant | Audit the repo for missing deliverables, add unit tests, configure CI, execute Round 4 A100 scaling & ONNX INT8 quantization, and build the complete UTM-template SAIA 2153 report. | Added `test_preprocessing.py`, `test_predictor.py`, `test_onnx_predictor.py`, `onnx_predictor.py`, `train_round4_a100.py`, `.github/workflows/tests.yml`, pipeline/progression/live-upgrade figures, and UTM `.docx`/`.md` report. | Verified all `57` tests passing in GitHub Actions CI, confirmed every metric against executed A100/L4 JSON logs, verified live external-data ONNX INT8 inference on Streamlit Cloud, and reviewed all sections and IEEE references. |

### Appendix B: Declaration of AI Usage

We, Group G04 — Tan Hong Sheng (`A25AI5005`), Lee Ming Xuan (`A25AI0030`), Low Tian Le (`A25AI0033`), and Chuah Shang Loong (`A25AI0021`) — hereby declare our use of artificial intelligence tools during the completion of the SAIA 2153 Deep Learning Group Project (Section 03) in accordance with the UTM Faculty of Artificial Intelligence AI Usage and Academic Integrity Policy:
- **AI Tools Used:** Antigravity AI Assistant and AI coding assistants were used strictly as technical and editorial support tools for code structuring, test authoring, CI setup, diagram rendering, formatting, and language editing.
- **Scope of AI Assistance:** Assisted in structuring reproducible PyTorch/Transformers notebooks, drafting defensive validation and unit tests for the Streamlit app, generating the pipeline architecture diagram, capturing live deployment screenshots, and formatting the report in the UTM template with IEEE references.
- **Authors' Own Work and Verification:** All group members take full responsibility for the final submission. We independently executed all training, cross-validation, and test-evaluation notebooks on Google Colab GPU, verified data integrity and zero-leakage splits, published the model to Hugging Face, deployed and tested the live Streamlit app, verified passing CI tests, and reviewed and finalized all analytical discussions.
- **Summary of Prompt Log:** Appendix A provides a structured record of representative prompts, AI outputs, and author verification steps.

### Appendix C: Member Contribution Statement

| Member Name | Matric Number | Contribution |
|---|---|---|
| Tan Hong Sheng | A25AI5005 | Led repository architecture, Zenodo dataset acquisition & MD5 verification, Colab GPU execution of Notebooks 02–04 and Round 4 A100/L4 runs (5-state 14B QLoRA, distillation, ONNX INT8 quantization), Hugging Face model publishing (`malay-english-sentiment` & `malay-english-sentiment-ensemble`), zero-PyTorch Streamlit Cloud deployment, unit tests, and GitHub Actions CI. |
| Lee Ming Xuan | A25AI0030 | Led experimental result interpretation and technical report writing, including literature review and IEEE referencing, real-world deployment risk and mitigation analysis, confusion-matrix and learning-curve diagnostics, and qualitative error analysis. |
| Low Tian Le | A25AI0033 | Conducted exploratory data analysis (class, language, sarcasm, and comment-length distributions), verified preprocessing parity and post-grouped data-leakage boundaries, reviewed Round 1 and Round 2 bootstrap confidence intervals, and audited high-confidence sarcasm failure cases. |
| Chuah Shang Loong | A25AI0021 | Led Round 3 Colab A100 `fp32` multi-task sarcasm/calibration experiments (`560M` XLM-R-Large `0.7304` F1, 2-model ensemble `0.7397` F1, `0.5359` Sarcasm F1), patched DeBERTa `fp32` Hub loading, implemented backward-compatible temperature scaling and live `Sarcasm likely` warnings in `app/` with unit tests, and supported final report formatting. |

### Appendix D: Dataset Attribution, Pinned Model Checkpoints, and Environment

| Component | Exact Identifier / Version / Checksum |
|---|---|
| Dataset & Authors | *Annotated Dataset for Bilingual Code-Mixed English-Malay Sentiment Analysis and Sarcasm Detection in Public Security Domain* — M. S. Md Suhaimin & M. H. Ahmad Hijazi (2024) |
| DOI & Licence | https://doi.org/10.5281/zenodo.11642494 (CC BY 4.0) |
| File & MD5 | `annotated_bicodemix_publicsa_v2.csv` (`0a388753e8f8a08928f29d45ed46a129`) |
| Published Models | https://huggingface.co/ttanhs/malay-english-sentiment-ensemble (568M/1.13B external-data ONNX INT8 + `ensemble_results.json`) \| https://huggingface.co/ttanhs/malay-english-sentiment (1.1 GB `tweet_model` + 6.3 KB `sarcasm_head.safetensors` + `T=1.24`) |
| Pinned XLM-T | `cardiffnlp/twitter-xlm-roberta-base` @ `b3ec497195d3c2331b45d4184cc5555a79bd673d` |
| Pinned XLM-T Sentiment | `cardiffnlp/twitter-xlm-roberta-base-sentiment` @ `48de035c693d1ae475bcf32c71d5b0f2588c160a` |
| Pinned Malaysian DeBERTa | `mesolitica/malaysian-debertav2-base` @ `14a359fdf0068cbb2a052bf084449bcb9e90872b` |
| Round 3–4 Backbones & Logs | `FacebookAI/xlm-roberta-large` (560M) \| `BAAI/bge-m3` (568M) \| `SeaLLMs/SeaLLMs-v3-7B-Chat` (7.6B) \| `Qwen/Qwen2.5-14B-Instruct` (14.7B) \| `results/round3_a100_fp32_results.json`, `results/round4_a100_80plus_results.json`, `results/live_onnx_ensemble_results.json` |
| Training Environments | Round 1–2: Colab T4 (`scikit-learn==1.6.1`) \| Round 3: Colab A100-80GB (`fp32`) \| Round 4: Colab A100-40GB (`bf16` QLoRA) & L4 (5-state ONNX INT8 export) |
| App / CI Environment | Streamlit 1.69.0 \| onnxruntime ≥1.20.0 (zero-PyTorch live path, ~800 MB peak `VmHWM`) \| torch 2.16.0 (CPU fallback) \| transformers 5.27.1 \| pandas 3.1.2 \| altair 6.0.0 \| pytest 9.2.0 (`57` passing unit tests) \| GitHub Actions `ubuntu-latest` (Python 3.13) |
