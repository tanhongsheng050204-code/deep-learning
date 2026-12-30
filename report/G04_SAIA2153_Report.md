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
| **Submission Date** | 13 January 2027 |
| **GitHub Repository** | https://github.com/tanhongsheng050204-code/deep-learning |
| **Application Execution** | Local plain-PyTorch Streamlit workbench (`http://localhost:8501`, `streamlit run app/app.py`) |
| **Trained Models** | Local 50/50 plain-PyTorch ensemble: `tweet_model` (https://huggingface.co/ttanhs/malay-english-sentiment) + `xlmr_large_multitask` (https://huggingface.co/csl1234/malay-english-sentiment-xlmr-large) |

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

To address these challenges systematically, this project designs, executes, evaluates, and integrates an end-to-end plain-PyTorch deep learning sentiment classification pipeline on the open Malay–English public security dataset by Md Suhaimin and Ahmad Hijazi [1] (9,819 cleaned comments across 493 posts). The study pursues four objectives: **(i)** establish a leak-free, reproducible benchmark using post-grouped stratified splitting and shared light preprocessing; **(ii)** train a multilingual DistilBERT baseline and execute three iterative rounds of controlled experiments—single-variable ablations (Round 1), 5-fold CV and weight averaging (Round 2), and multi-task sarcasm learning, temperature scaling, 560M `XLM-R-Large` scaling, and 50/50 probability ensembling (Round 3)—supported by post-clustered bootstrap confidence intervals; **(iii)** evaluate both our baseline `tweet_model` and our final plain-PyTorch 50/50 ensemble (`tweet_model` + `xlmr_large_multitask`) on the locked held-out test set (`n = 816`) and diagnose failure modes; and **(iv)** integrate the final ensemble into a reproducible local plain-PyTorch Streamlit workbench (`app/`) featuring calibrated confidence scores, live `Sarcasm likely` warnings, leave-one-out word-influence explainability (XAI), security hardening, and automated CI unit testing.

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

**Table 6:** Pretrained transformer architectures evaluated across Rounds 1 to 3

| Role / Run | Hugging Face Checkpoint (Pinned) | Layers / Params | Tokeniser | Pretraining Domain |
|---|---|---|---|---|
| Round 1: Baseline & Exp A | `distilbert-base-multilingual-cased` [4] | 6L / ~135M | WordPiece (119k) | 104-language Wikipedia |
| **Round 1–3: Exp B / Active App** | **`cardiffnlp/twitter-xlm-roberta-base` (`b3ec497`) [2, 3]** | **12L / ~278M** | **SentencePiece BPE (250k)** | **100-lang CommonCrawl + 198M tweets** |
| Round 2: `sentiment_start` | `cardiffnlp/twitter-xlm-roberta-base-sentiment` (`48de035`) [2] | 12L / ~278M | SentencePiece BPE (250k) | XLM-T fine-tuned on 8-lang tweet sentiment |
| Round 2: `malaysian` | `mesolitica/malaysian-debertav2-base` (`14a359f`) [5, 6] | 12L / ~114M | SentencePiece (32k) | Malaysian web, news, and local text |
| Round 3: `mdeberta_v3_llrd` | `microsoft/mdeberta-v3-base` (`fp32` patched) [5] | 12L / ~278M | SentencePiece (250k) | 100-lang CC100 (replaced-token detection) |
| Round 3: `xlmr_large_llrd` | `FacebookAI/xlm-roberta-large` [3] | 24L / ~560M | SentencePiece BPE (250k) | 2.5 TB multilingual CommonCrawl (100 langs) |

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

![Local 50/50 plain-PyTorch system architecture](../results/figures/system_architecture.png)  
**Figure 3b:** Runtime inference architecture of the local plain-PyTorch 50/50 ensemble (`tweet_model` + `xlmr_large_multitask`), calibration, sarcasm warning gauge, and word-level XAI.

**Table 8:** Local plain-PyTorch Streamlit application architecture, security controls, and test coverage (`app/`)

| Module | Core Responsibility & Security / Reliability Controls |
|---|---|
| `app.py` | Three-tab Bloom UI (*One comment*, *Many comments*, *About*), calibrated confidence ring, segmented probability bar, live `Sarcasm likely` gauge, unsure (`<60%`) & truncation alerts, cached PyTorch model loading |
| `predictor.py` | Plain-PyTorch `SentimentModel` and `EnsembleSentimentModel` (50/50 probability & sarcasm averaging), exact `preprocessing.py` parity check, label-order check, post-hoc temperature scaling [13], lightweight sarcasm heads (`6–8 KB`), batched inference, leave-one-out XAI |
| `preprocessing.py` | Shared `clean_text()` identical to Notebook 02 |
| `inputs.py` | Comment validation (empty, `>2,000` chars, link/emoji-only, `<50%` Latin script) & safe CSV ingestion (`≤50` cols checked row-by-row, `≤1,000` rows, UTF-8/cp1252) |
| `display.py` | XSS-safe HTML escaping for XAI highlights; apostrophe prefix on leading `=`, `+`, `-`, `@` in CSV exports |
| `download.py` | Downloads model artifacts (`model.safetensors`, `sarcasm_head.safetensors`, `results.json`, `test_results.json`) from Hugging Face Hub |
| `tests/` + CI | Six `pytest` modules covering normal, challenging, invalid, calibration, sarcasm, and security cases, automated via `.github/workflows/tests.yml` |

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

**Final Plain-PyTorch Multi-Task Export, Calibration, and 50/50 Ensemble Selection:** To run our highest-generalising plain-PyTorch model locally without custom architecture code or cloud RAM limits, we exported a standard `AutoModelForSequenceClassification` checkpoint of **`xlmr_large_multitask`** (`FacebookAI/xlm-roberta-large`, 560M, 24 layers, LLRD `0.95`, label smoothing `0.05`, joint `nn.Linear(1024, 2)` sarcasm head, saved in `results/round3_xlmr_large_ensemble_results.json`):
1. **Single `xlmr_large_multitask` (Epoch 2, `T = 1.20`):** Achieved **`75.72%` Val Acc / `0.7387` Val Macro-F1** (`+0.0409` over `tweet_model`, 95% CI `[+0.0055, +0.0765]` — statistically significant!) and **`0.6015` Val Sarcasm F1**, reaching `70.10%` Acc (`0.7007` F1, Test ECE `0.0268`) on the locked test set.
2. **Active Local App — Plain-PyTorch 50/50 Ensemble (`tweet_model` + `xlmr_large_multitask`):** Averaging calibrated sentiment probabilities (`T = 1.24` and `T = 1.20`) and both lightweight sarcasm heads (`6.3 KB` + `8.3 KB`) 50/50 combines `tweet_model`’s 198M-tweet informal slang strength with `XLM-R-Large`’s deeper 24-layer capacity. On the unseen locked test set (`n = 816`), the 50/50 ensemble outperforms **both** single models on **both sentiment and sarcasm**, reaching **`71.45%` Acc / `0.7139` Macro-F1 (`95%` CI `0.679–0.741`)**, **`0.5395` Sarcasm Test F1**, and **`0.0367` Test ECE**.

### 3.2 Final Held-Out Test Evaluation

**Table 13:** Overall held-out test performance on unseen posts (n = 816 comments, 46 unseen posts)

| Model (Plain PyTorch) | Test Accuracy | Test Macro-F1 | 95% Cluster-Bootstrap CI | Calibration / Sarcasm |
|---|---:|---:|---:|---|
| Always guess negative (majority dummy) | 38.7% (0.387) | 0.186 | — | — |
| Round 1 `tweet_model` (XLM-T, 278M + Sarcasm Head, `T = 1.24`) | 69.9% (0.699) | 0.698 | 0.657 to 0.725 | Test ECE `0.037` \| Sarcasm F1 `0.511` |
| Round 3 `xlmr_large_multitask` (560M, `T = 1.20`) | 70.1% (0.701) | 0.701 | 0.671 to 0.727 | Test ECE `0.027` \| Sarcasm F1 `0.506` |
| **Final Active App: 50/50 Ensemble (`XLM-T` + `XLM-R-Large`)** | **71.5% (0.715)** | **0.714** | **0.679 to 0.741** | **Test ECE `0.037` \| Sarcasm F1 `0.540`** |

**Table 14:** Per-class held-out test classification report comparing `tweet_model` vs. final 50/50 ensemble (n = 816)

| Class | `tweet_model` F1 | Ensemble Precision | Ensemble Recall | **Ensemble F1-Score** | Support |
|---|---:|---:|---:|---:|---:|
| Negative | 0.714 | 0.698 | 0.760 | **0.727** | 316 |
| Neutral | 0.660 | 0.685 | 0.674 | **0.680** | 258 |
| Positive | 0.720 | 0.775 | 0.698 | **0.735** | 242 |
| **Macro Average** | **0.698** | **0.719** | **0.711** | **0.714** | **816** |
| **Weighted Average** | **0.699** | **0.717** | **0.715** | **0.715** | **816** |

**Table 15:** Held-out test accuracy by language and sarcasm subgroup (n = 816)

| Subgroup | Test Comments | `tweet_model` Acc. | **50/50 Ensemble Acc.** |
|---|---:|---:|---:|
| Malay | 515 | 70.5% | **72.0%** |
| Code-mixed (Malay–English) | 235 | 70.6% | **71.1%** |
| English | 66 | 62.1% | **68.2%** (`+6.1%`) |
| Non-sarcastic (`notsarc`) | 667 | 69.6% | **72.0%** |
| Sarcastic (`sarc`) | 149 | 71.1% | 69.1% *(Sarcasm F1: `0.540`)* |

![Final test confusion matrix](../results/figures/final_test_confusion_matrix.png)  
**Figure 10:** Row-normalised confusion matrix of the Round 1 `tweet_model` on the 816-comment locked test set.

### 3.3 Explainable AI Interpretation, Deployment Verification, and Error Analysis

![Live Streamlit XAI comparison](../results/figures/app_xai_comparison.png)  
**Figure 11:** Local Streamlit XAI outputs comparing (a) a correctly classified gratitude comment and (b) a sarcastic praise comment where positive surface words (*bagus*, *sangat*) push sentiment positive while our Round 3 sarcasm head + temperature scaling (`T = 1.24`) calibrate confidence (`90% → 81%`) and trigger the live **`Sarcasm likely (52%)`** warning banner.

**Table 16:** Application verification across all three required testing scenarios (Task D(i), verified live on `http://localhost:8501` and automated in `app/tests/test_app.py`)

| Scenario (Task D(i)) | Test Input | Expected Behaviour | Observed App Response | Pass |
|---|---|---|---|---|
| **1. Normal & valid input** | `"Terima kasih abang bomba, cepat sampai tolong kami"` | Positive sentiment, low sarcasm, positive word highlights | `Positive` (high calibrated confidence), low sarcasm signal, `Terima`/`kasih`/`tolong` shaded positive | Yes |
| **2. Challenging / unseen valid input** | `"Wah bagus sangat, jalan baru siap dah berlubang"` (sarcastic praise) & `"Wah bagus sgt la... 😂 <b>next time</b> buat betul2"` (code-mixed + emoji + HTML) | Live inference with XSS-safe escaping, calibrated probabilities, sarcasm warning banner, truncation alert if `>128` tokens | `Positive` (`81%`, `T = 1.24`) + **`Sarcasm likely (52%)`** warning banner; HTML safely escaped; long inputs flagged `cut_off = True` | Yes |
| **3. Invalid, incomplete, or unsupported input** | Empty `""`, emoji-only `"😀"`, non-Latin script `"洪水很严重"`, `>2,000` chars, malformed/oversized CSV (`>50` cols or `>1,000` rows) | Reject input cleanly via `InputError` without running model inference | User-friendly `st.error()` message displayed; `session_state["result"]` stays `None`; verified by `test_app.py` and `test_inputs.py` | Yes |

**Table 17:** Representative high-confidence validation misclassifications with English glosses and error diagnosis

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
5. **Defensive Web Engineering:** Hardened CSV parsing, XSS escaping, CSV formula-injection neutralisation, automated `pytest` unit tests covering all three Task D(i) scenarios, and GitHub Actions CI make the local application reliable for untrusted public inputs.
6. **DeBERTa Hub Precision & Sarcasm Annotation Ceiling:** In Round 3, `mdeberta-v3-base` (`float16`) and `malaysian-debertav2-base` (`bfloat16`) failed under default precision until explicitly loaded in `torch.float32`. Auditing `train.csv` also showed **27.2% (`631 / 2,322`)** of sarcastic rows carry a `positive` label, motivating an explicit **`Sarcasm likely`** warning gauge alongside calibrated probabilities rather than blindly flipping labels.

---

## 4. Conclusion

We delivered an end-to-end, reproducible plain-PyTorch Malay–English sentiment analysis system spanning three iterative modelling rounds and a local Streamlit workbench for the Malaysian public security domain. Starting from 10,000 Zenodo comments [1] (`9,819` unique cleaned rows across `493` posts), leak-free post-grouped splitting established an exact `8,175 / 828 / 816` benchmark:

- **Round 1–2 (Baseline & CV):** Fine-tuned **XLM-T** (`tweet_model`) beat `mDistilBERT` by `+0.066` macro-F1 (`71.74%` Val / `69.85%` Locked Test, `0.698` macro-F1, equal accuracy on code-mixed `70.6%` and Malay `70.5%`), while inverse-frequency class weights (`-0.012`) and 3-seed weight averaging (`-0.018`) did not improve generalisation.
- **Round 3 (Multi-Task Sarcasm, Calibration, 560M Scaling & 50/50 Ensembling):** Scaling to a standard plain-PyTorch `xlmr_large_multitask` (560M, 24 layers, LLRD, joint sarcasm head, `T = 1.20`) jumped validation performance to **`75.72%` Acc / `0.7387` Macro-F1** (`+0.0409`, 95% CI `[+0.0055, +0.0765]`, statistically significant) and `0.6015` Val Sarcasm F1. Combining `tweet_model` (`T = 1.24`) and `xlmr_large_multitask` (`T = 1.20`) via simple **50/50 probability averaging** outperformed both single models on the locked held-out test set (`n = 816`), reaching **`71.45%` Test Acc / `0.7139` Macro-F1 (`95%` CI `0.679–0.741`)**, **`0.5395` Test Sarcasm F1**, **`0.0367` Test ECE**, and lifting English test accuracy by `+6.1%` (`62.1% → 68.2%`).
- **Local Application & Verification (`http://localhost:8501`):** The plain-PyTorch Streamlit workbench automatically runs the 50/50 ensemble locally (with single-model fallback), supporting single-comment XAI, batch CSV classification (up to 1,000 rows), live sarcasm warnings, strict input validation across all three Task D(i) scenarios, and automated GitHub Actions CI.
- **Limitations:** Moderate human inter-annotator agreement (`κ = 0.46` sentiment, `κ = 0.42` sarcasm) and 27.2% positive-labelled sarcastic rows cap achievable accuracy; emoji polarity is unavailable due to `??` corruption in the published CSV; and the corpus is scoped to Latin-script Malaysian public security threads.
- **Future Work:** Curating an emoji-intact Malaysian code-mixed corpus with multi-annotator adjudication, deploying the Round 3 2-model ensemble (`75.97%` Val) on GPU-accelerated hosts, and extending coverage to non-Latin Malaysian scripts (Chinese, Tamil, Jawi).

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
13. **[13]** C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 70, Aug. 2017, pp. 1321–1330.

---

## 6. Appendix

### Appendix A: AI Prompts Used

| AI Tool | Prompt Summary | AI Output | Authors' Verification & Contribution |
|---|---|---|---|
| Coding Assistant | Assist with code structure for a reproducible Colab notebook pipeline (3-class Malay–English sentiment, post-grouped `StratifiedGroupKFold`, controlled single-variable experiments, locked test evaluation). | Code templates for Notebooks 02, 03, and 04 with MD5 verification, shared `preprocessing.py`, post-clustered bootstrap CIs, and 5-fold CV. | Executed all notebooks on Colab Tesla T4 GPU, verified zero-leakage assertions, inspected validation errors, and selected epoch-2 XLM-T based on bootstrap CIs. |
| Coding Assistant | Assist with implementing a hardened local Streamlit app (word highlighting, batch CSV upload, XSS/formula-injection protection, sarcasm warning banner, and `pytest` unit tests). | Modular `app/` Python code, CSS styling, and unit test templates. | Published weights to Hugging Face (`ttanhs/malay-english-sentiment`), ran and verified the local PyTorch app across Malay, English, code-mixed, sarcastic, and invalid inputs. |
| Antigravity AI Assistant | Assist with debugging `fp32` DeBERTa loading in Round 3 notebooks, writing unit tests/CI config, and language editing/formatting our drafted UTM report and IEEE references. | Patched `dtype=torch.float32` loading, added `test_preprocessing.py`, `test_predictor.py`, `.github/workflows/tests.yml`, and language-edited the Markdown/Word report. | Executed Round 3 experiments on Colab A100, verified all `pytest` tests passing, checked every metric against saved JSON logs, and reviewed all report sections. |

### Appendix B: Declaration of AI Usage

We, Group G04 — Tan Hong Sheng (`A25AI5005`), Lee Ming Xuan (`A25AI0030`), Low Tian Le (`A25AI0033`), and Chuah Shang Loong (`A25AI0021`) — hereby declare our use of artificial intelligence tools during the completion of the SAIA 2153 Deep Learning Group Project (Section 03) in accordance with the UTM Faculty of Artificial Intelligence AI Usage and Academic Integrity Policy:
- **AI Tools Used:** Antigravity AI Assistant and AI coding assistants were used strictly for **code assistance and language editing**, in compliance with Instruction 12(b).
- **Scope of AI Assistance:** Assisted in code structuring and debugging for PyTorch/Transformers notebooks, drafting defensive validation and unit tests for the Streamlit app, configuring GitHub Actions CI, and language-editing/formatting our written report and IEEE references.
- **Authors' Own Work and Verification:** All group members take full responsibility for the final submission. We independently executed all training, cross-validation, Round 3 scaling, and locked test evaluation runs on Google Colab GPU, verified data integrity and zero-leakage splits, published the model to Hugging Face, tested the local Streamlit app across all required scenarios, verified passing CI tests, and authored and verified all analytical discussions.
- **Summary of Prompt Log:** Appendix A provides a structured record of representative prompts, AI outputs, and author verification steps.

### Appendix C: Member Contribution Statement

| Member Name | Matric Number | Contribution |
|---|---|---|
| Tan Hong Sheng | A25AI5005 | Led repository architecture, Zenodo dataset acquisition & MD5 verification, Colab GPU execution of Notebooks 02–04, Hugging Face model publishing (`ttanhs/malay-english-sentiment` with frozen sarcasm head & `T=1.24` calibration), Bloom Streamlit UI, unit tests, and GitHub Actions CI. |
| Lee Ming Xuan | A25AI0030 | Led experimental result interpretation and technical report writing, including literature review and IEEE referencing, real-world deployment risk and mitigation analysis, confusion-matrix and learning-curve diagnostics, and qualitative error analysis. |
| Low Tian Le | A25AI0033 | Conducted exploratory data analysis (class, language, sarcasm, and comment-length distributions), verified preprocessing parity and post-grouped data-leakage boundaries, reviewed Round 1 and Round 2 bootstrap confidence intervals, and audited high-confidence sarcasm failure cases. |
| Chuah Shang Loong | A25AI0021 | Led Round 3 Colab A100 `fp32` multi-task sarcasm/calibration experiments (`560M` XLM-R-Large `0.7304` F1, 2-model ensemble `0.7397` F1, `0.5359` Sarcasm F1), patched DeBERTa `fp32` Hub loading, implemented backward-compatible temperature scaling and live `Sarcasm likely` warnings in `app/` with unit tests, and verified local PyTorch execution and rubric compliance. |

### Appendix D: Dataset Attribution, Pinned Model Checkpoints, and Environment

| Component | Exact Identifier / Version / Checksum |
|---|---|
| Dataset & Authors | *Annotated Dataset for Bilingual Code-Mixed English-Malay Sentiment Analysis and Sarcasm Detection in Public Security Domain* — M. S. Md Suhaimin & M. H. Ahmad Hijazi (2024) |
| DOI & Licence | https://doi.org/10.5281/zenodo.11642494 (CC BY 4.0) |
| File & MD5 | `annotated_bicodemix_publicsa_v2.csv` (`0a388753e8f8a08928f29d45ed46a129`) |
| Published Models | https://huggingface.co/ttanhs/malay-english-sentiment (1.1 GB `tweet_model` + 6.3 KB sarcasm head + `T = 1.24`) \| https://huggingface.co/csl1234/malay-english-sentiment-xlmr-large (2.24 GB `xlmr_large_multitask` + 8.3 KB sarcasm head + `T = 1.20`) |
| Pinned XLM-T | `cardiffnlp/twitter-xlm-roberta-base` @ `b3ec497195d3c2331b45d4184cc5555a79bd673d` |
| Pinned XLM-T Sentiment | `cardiffnlp/twitter-xlm-roberta-base-sentiment` @ `48de035c693d1ae475bcf32c71d5b0f2588c160a` |
| Pinned Malaysian DeBERTa | `mesolitica/malaysian-debertav2-base` @ `14a359fdf0068cbb2a052bf084449bcb9e90872b` |
| Round 3 Backbones & Logs | `microsoft/mdeberta-v3-base` (`fp32`) \| `FacebookAI/xlm-roberta-large` (560M, `fp32`) \| `results/round3_a100_fp32_results.json` |
| Training Environments | Round 1–2: Colab T4 (`scikit-learn==1.6.1`) \| Round 3: Colab A100-80GB (`fp32`) |
| Local App / CI Environment | Python 3.13 \| Streamlit 1.69.0 \| PyTorch 2.16.0 (CPU) \| Transformers 5.27.1 \| pandas 3.1.2 \| altair 6.0.0 \| pytest 9.2.0 \| GitHub Actions `ubuntu-latest` |
