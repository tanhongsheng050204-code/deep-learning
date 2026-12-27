# Malay–English Code-Mixed Social Media Sentiment Classification in the Malaysian Public Security Domain

**Course:** SAIA 2153 — Deep Learning  
**Group:** G04  
**Repository:** https://github.com/tanhongsheng050204-code/deep-learning  
**Live Application:** https://malay-english-sentiment.streamlit.app  
**Trained Model:** https://huggingface.co/ttanhs/malay-english-sentiment  
**Date:** December 2026  

| Member Name | Matric Number | Role / Contribution |
|---|---|---|
| *(Member 1 — fill in)* | *(Matric No.)* | Data preparation, baseline & controlled experiments |
| *(Member 2 — fill in)* | *(Matric No.)* | Final evaluation, model improvement (5-fold CV) |
| *(Member 3 — fill in)* | *(Matric No.)* | Streamlit deployment, testing & explainability |
| *(Member 4 — fill in)* | *(Matric No.)* | Error analysis, documentation & report |

---

## Abstract

Malaysian social media discourse frequently blends Malay, English, colloquial slang, and sarcasm within a single comment—especially during public security events such as floods, scams, protests, and economic policy debates. Standard monolingual sentiment classifiers struggle with this code-mixed, informal text. In this project, we develop, rigorously evaluate, and deploy an end-to-end deep learning system for three-class sentiment classification (`negative`, `neutral`, `positive`) on the Zenodo Malay–English public security dataset (Md Suhaimin & Ahmad Hijazi, 2024; 9,819 cleaned comments across 493 posts). To prevent thread-level data leakage, we partition the data using 10-fold `StratifiedGroupKFold` grouped by source post (8,175 train / 828 validation / 816 held-out test) and lock the test set until final model selection. Starting from a `distilbert-base-multilingual-cased` baseline (validation macro-F1 `0.632`), we conduct controlled single-variable experiments testing inverse-frequency class weights (`0.620`, Δ `-0.012`) and a tweet-pretrained multilingual transformer, `cardiffnlp/twitter-xlm-roberta-base` (XLM-T, `0.698`, Δ `+0.066`, 95% cluster-bootstrap CI `+0.029` to `+0.106`). A second round of 5-fold cross-validation comparing XLM-T against a sentiment-pretrained XLM-T (`0.686`) and `mesolitica/malaysian-debertav2-base` (`0.562`), plus 3-seed weight averaging (`0.680`), confirmed that the original fine-tuned XLM-T remains strongest. On the unseen held-out test set, our chosen model achieves **69.9% accuracy** and **0.698 macro-F1** (95% CI `0.657`–`0.725`), outperforming the majority-class baseline (`0.186` macro-F1) by `+0.512` macro-F1 with balanced performance across Malay (`70.5%`) and code-mixed (`70.6%`) comments. We deploy the final model publicly on Hugging Face and Streamlit Community Cloud with leave-one-out word-influence explanations, batch CSV processing, defensive input validation, and automated unit tests.

---

## 1. Introduction & Problem Statement

Public agencies, disaster responders, and community researchers in Malaysia rely on social media comments to gauge public sentiment during time-sensitive events such as flash floods, infrastructure disruptions, scams, and public policy announcements. However, analysing Malaysian social media at scale presents four intertwined natural language processing (NLP) challenges:

1. **Bilingual code-mixing ("Manglish"):** Users routinely switch between Malay and English within a single sentence and mix informal abbreviations (*tak*, *xckp*, *bnjir*, *diorg*, *kt*).
2. **Sarcasm and irony:** Nearly a quarter of comments in public security threads are sarcastic, often using positive surface words (*"Wah bagus sangat, jalan baru siap dah berlubang"*) to express negative sentiment.
3. **Class imbalance and thread correlation:** Negative comments outnumber neutral comments by more than 1.6×, and comments replying to the same post share event context and vocabulary—creating a severe risk of inflated evaluation scores if comments from the same post are split across train and test sets.
4. **Deployment reliability:** A research notebook alone is not usable by non-technical stakeholders; real-world deployment requires identical train/serve preprocessing, safe handling of untrusted public text and CSV uploads, transparent confidence indicators, and explainable outputs.

### Project Objectives
- Prepare a clean, leak-free train/validation/test benchmark from a public Malaysian bilingual sentiment dataset.
- Train a multilingual transformer baseline and run controlled, single-variable experiments with statistical uncertainty quantification (post-clustered bootstrapping).
- Evaluate the single chosen model once on the locked held-out test set and perform qualitative error analysis.
- Package and deploy the model in an accessible, well-tested web application with responsible-use guardrails.

---

## 2. Dataset & Exploratory Data Analysis

### 2.1 Dataset Source & Integrity
We use the *Annotated Dataset for Bilingual Code-Mixed English–Malay Sentiment Analysis and Sarcasm Detection in Public Security Domain* (Md Suhaimin & Ahmad Hijazi, 2024; Zenodo `doi:10.5281/zenodo.11642494`, CC BY 4.0). Both `download_data.py` and Notebook 02 verify the downloaded file (`annotated_bicodemix_publicsa_v2.csv`) against the Zenodo-published MD5 checksum (`0a388753e8f8a08928f29d45ed46a129`). Usernames, likes, and timestamps are excluded at load time.

- **Raw rows:** 10,000 comments across **493** distinct posts / search batches
- **Missing majority sentiment label:** 162 comments dropped (9,838 remaining)
- **Empty, duplicate, or conflicting-label comments:** 19 comments dropped after normalisation
- **Final clean dataset:** **9,819 comments** across 3 classes (`negative`, `neutral`, `positive`)

### 2.2 Class, Language, and Sarcasm Distributions

![Comments per sentiment class and per language](../results/figures/class_and_language_distribution.png)  
*Figure 1: Distribution of sentiment classes and languages across the labelled dataset.*

Before deduplication (n = 9,838), the class distribution is moderately imbalanced: **negative** accounts for 4,197 comments (42.7%), **positive** for 3,072 (31.2%), and **neutral** for 2,569 (26.1%). Malay is the dominant language (~66%), followed by code-mixed Malay–English (~23%) and English (~10%).

**Table 1: Sentiment share within each language (row-normalised)**

| Language | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Code-mixed | 43.3% | 28.1% | 28.6% |
| English | 33.6% | 31.7% | 34.7% |
| Malay | 43.8% | 24.6% | 31.6% |

**Table 2: Sentiment distribution by sarcasm label**

| Sarcasm Label | Negative | Neutral | Positive | Total |
|---|---:|---:|---:|---:|
| Non-sarcastic (`notsarc`) | 2,506 | 2,569 | 2,441 | 7,516 |
| Sarcastic (`sarc`) | 1,691 | 0 | 631 | 2,322 |

Two patterns stand out: (i) Malay and code-mixed comments lean heavily negative (~43–44%), whereas English comments are nearly balanced across all three classes; and (ii) **no sarcastic comment is labelled neutral**—72.8% of sarcastic comments are negative and 27.2% are positive.

### 2.3 Comment Length Analysis

![Comment length histogram](../results/figures/comment_length.png)  
*Figure 2: Distribution of comment lengths in words across the dataset.*

**Table 3: Comment word-count statistics by sentiment class**

| Sentiment | Count | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Negative | 4,197 | 14.7 | 10.2 | 1 | 7 | 12 | 20 | 58 |
| Neutral | 2,569 | 12.7 | 11.0 | 1 | 5 | 9 | 17 | 61 |
| Positive | 3,072 | 14.6 | 10.6 | 1 | 6 | 12 | 21 | 53 |

Because the longest comment in the dataset is 61 words (median 9–12 words), setting `max_length = 128` subword tokens covers virtually the entire dataset without truncation while keeping GPU training and CPU inference fast.

---

## 3. Data Preprocessing & Leak-Free Splitting

### 3.1 Shared Light Preprocessing (`preprocessing.py`)
Aggressive text cleaning (lowercasing, stopword removal, stemming) strips away capitalisation, colloquial Malay particles (*lah*, *pun*, *tak*), and punctuation cues that carry sentiment. We therefore apply minimal, deterministic cleaning implemented in a single module (`preprocessing.py`) shared identically between training and the Streamlit app:

1. **URLs** (`https?://...`, `www....`) → `http` (prevents memorising domains).
2. **User mentions** (`@username`) → `@user` (prevents memorising accounts).
3. **Emojis** → `??`. Inspection of the Zenodo CSV revealed that most emojis were already corrupted into `??` during original dataset publication; mapping live emojis to `??` ensures train/serve consistency, at the known cost that the model cannot distinguish positive from negative emojis.
4. **Whitespace** collapsed to single spaces.

Deduplication removes 19 comments whose lowercased, punctuation-stripped text is empty, duplicated, or appears with conflicting sentiment labels.

### 3.2 Group-Stratified Splitting
Comments posted under the same thread/post discuss the same incident and often reply directly to one another. Randomly splitting comments would leak thread-specific vocabulary from training into evaluation. We therefore use `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` grouped by `post`:
- **Fold 0 → Test** (locked until final model selection)
- **Fold 1 → Validation** (used to compare all experiments)
- **Folds 2–9 → Training**

An automated assertion verifies **zero overlapping posts and zero overlapping cleaned texts** across all three splits.

**Table 4: Dataset split summary**

| Split | Comments | Posts | Negative | Neutral | Positive | Malay | English | Code-mixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 8,175 | 400 | 42.3% | 25.8% | 32.0% | 66.2% | 10.5% | 23.4% |
| Validation | 828 | 47 | 50.5% | 23.7% | 25.8% | 75.4% | 8.3% | 16.3% |
| Test | 816 | 46 | 38.7% | 31.6% | 29.7% | 63.1% | 8.1% | 28.8% |

---

## 4. Methodology & Experimental Design

### 4.1 Environment & Training Protocol
All models were trained on a Google Colab **NVIDIA Tesla T4 GPU** using Python 3.13.18, PyTorch 2.14.1+cu130, Hugging Face Transformers 5.24.1, scikit-learn 1.6.1, pandas 2.2.3, and NumPy 2.4.6. Every experiment shares fixed hyperparameters unless explicitly varied:

- **Optimiser & schedule:** AdamW (`lr = 2e-5`, `weight_decay = 0.01`) with linear warmup over the first 10% of steps followed by linear decay to zero.
- **Batching & epochs:** `batch_size = 32`, `epochs = 3`, `max_length = 128`, `seed = 42`, dynamic padding via `DataCollatorWithPadding`.
- **Primary metric & checkpointing:** **Macro-F1** (equal weight across negative, neutral, and positive classes so a model cannot score well by ignoring minority classes). The checkpoint from the epoch with highest validation macro-F1 is saved.
- **Statistical testing:** Because comments are clustered within posts, we compute **95% cluster-bootstrap confidence intervals** (1,000 resamples of whole posts) for macro-F1 differences against the baseline.

### 4.2 Round 1 — Controlled Single-Variable Experiments (Notebook 02)
Each experiment copies the baseline configuration and changes **exactly one** variable (enforced programmatically via assertion):

| Run | Pretrained Backbone | Class Weights | Research Question |
|---|---|---|---|
| **Baseline** | `distilbert-base-multilingual-cased` | No | How well does a compact 104-language transformer perform? |
| **Experiment A** | `distilbert-base-multilingual-cased` | **Yes** (inverse frequency) | Does up-weighting rarer classes improve neutral/positive F1? |
| **Experiment B** | **`cardiffnlp/twitter-xlm-roberta-base`** (XLM-T) | No | Does a larger multilingual model pretrained on ~198M tweets handle slang and code-mixing better? |

*Note:* Experiment B changes both pretraining domain (tweets vs. Wikipedia) and capacity (XLM-RoBERTa-base ~278M parameters vs. mDistilBERT ~135M); this single-setting change cannot separate model size from tweet pretraining. All Hugging Face checkpoints are pinned to exact commit SHAs for reproducibility.

### 4.3 Round 2 — Cross-Validation & Weight Averaging (Notebook 04)
Because the validation split contains only 47 posts, we ran a second round of experiments strictly on the 8,175-comment training set using **5-fold post-grouped cross-validation** (never opening the test set), comparing:
1. `current`: `cardiffnlp/twitter-xlm-roberta-base` (our Round 1 winner)
2. `sentiment_start`: `cardiffnlp/twitter-xlm-roberta-base-sentiment` (XLM-T further pretrained on tweet sentiment in 8 other languages)
3. `malaysian`: `mesolitica/malaysian-debertav2-base` (~114M-parameter DeBERTa-v2 pretrained on Malaysian text)

We then trained the CV winner three times with different data-order seeds (`42`, `43`, `44`) and averaged their floating-point weights ("model soup") into a single model with identical inference cost, checking it against the saved `tweet_model` on the validation set.

---

## 5. Experimental Results & Model Selection

### 5.1 Baseline Performance
On the 828-comment validation set, the `distilbert-base-multilingual-cased` baseline peaks at **epoch 2** (`val_loss = 0.7772`, `val_accuracy = 0.664`, `val_macro_f1 = 0.632`), substantially beating the majority-class dummy (`always guess negative`: accuracy `0.505`, macro-F1 `0.224`). By epoch 3, training loss drops from `0.7928` to `0.6648` while validation loss rises to `0.8312`, indicating classic overfitting.

![Baseline learning curves](../results/figures/baseline_learning_curves.png)  
*Figure 3: Baseline training/validation cross-entropy loss and validation macro-F1 across 3 epochs.*

![Baseline confusion matrix](../results/figures/baseline_confusion_matrix.png)  
*Figure 4: Baseline row-normalised confusion matrix on the validation set.*

Per-class validation breakdown for the baseline shows strong negative recall (`0.801`, F1 `0.733`), weaker neutral performance (F1 `0.563`), and conservative positive recall (`0.481`, precision `0.792`, F1 `0.599`). By subgroup, validation accuracy is highest on Malay (`68.6%`, n=624), lower on code-mixed (`62.2%`, n=135), and lowest on English (`55.1%`, n=69).

### 5.2 Round 1 Controlled Comparison

**Table 5: Validation results for Round 1 controlled experiments (n = 828, 47 posts)**

| Model | Best Epoch | Accuracy | Macro-F1 | F1 Negative | F1 Neutral | F1 Positive | Train Time (min) | Macro-F1 Gain | 95% Bootstrap CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`mDistilBERT`) | 2 | 0.664 | 0.632 | 0.733 | 0.563 | 0.599 | 1.57 | — | — |
| A: Class weights | 2 | 0.636 | 0.620 | 0.692 | 0.564 | 0.605 | 1.46 | -0.012 | -0.035 to +0.014 |
| **B: Tweet model (XLM-T)** | **2** | **0.717** | **0.698** | **0.769** | **0.602** | **0.723** | **2.91** | **+0.066** | **+0.029 to +0.106** |

![Validation F1 per class across experiments](../results/figures/experiments_f1_per_class.png)  
*Figure 5: Validation per-class F1 scores comparing Baseline, Experiment A (class weights), and Experiment B (XLM-T).*

![Learning curves across experiments](../results/figures/experiments_learning_curves.png)  
*Figure 6: Training and validation cross-entropy loss curves across all three Round 1 models.*

![Confusion matrices across experiments](../results/figures/experiments_confusion_matrices.png)  
*Figure 7: Row-normalised validation confusion matrices for Baseline, Experiment A, and Experiment B.*

**Key findings from Round 1:**
- **Experiment A (class weights) did not help:** Macro-F1 fell by `-0.012` (CI includes 0). While positive F1 nudged up `+0.006`, negative F1 dropped `-0.041`, lowering overall accuracy from `66.4%` to `63.6%`.
- **Experiment B (XLM-T) delivered a clear, statistically significant improvement:** Macro-F1 rose by **`+0.066`** (95% CI `+0.029` to `+0.106`, strictly excluding 0), accuracy rose `+5.3` percentage points to `71.7%`, and **every single class improved**—especially positive F1 (`+0.124`, from `0.599` to `0.723`) and neutral F1 (`+0.039`, from `0.563` to `0.602`). All three models peaked at epoch 2 before overfitting in epoch 3.

### 5.3 Round 2 Improvement Attempt (5-Fold CV & Weight Averaging)

**Table 6: 5-fold post-grouped cross-validation results on training set (n = 8,175)**

| Candidate | Best Epoch | Accuracy | Macro-F1 | F1 Negative | F1 Neutral | F1 Positive | Gain vs. Current | 95% Bootstrap CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`current` (XLM-T)** | 3 | **0.696** | **0.688** | 0.726 | **0.629** | 0.710 | — | — |
| `sentiment_start` (XLM-T Sentiment) | 3 | 0.696 | 0.686 | **0.727** | 0.619 | **0.712** | -0.002 | -0.009 to +0.005 |
| `malaysian` (DeBERTa-v2-base) | 3 | 0.587 | 0.562 | 0.654 | 0.431 | 0.602 | -0.126 | -0.143 to -0.111 |

Prior sentiment pretraining in 8 non-Malay languages (`sentiment_start`) was statistically indistinguishable from `current` (`-0.002`, CI includes 0), while `mesolitica/malaysian-debertav2-base` trailed substantially (`-0.126`, particularly weak on neutral F1 `0.431`)—likely because its smaller capacity and formal/general Malaysian pretraining corpus transfer less effectively to noisy social media tweets than XLM-T's 198M-tweet pretraining.

**Table 7: Validation check of 3-seed weight averaging (3 epochs) vs. saved `tweet_model` (2 epochs)**

| Model | Accuracy | Macro-F1 | F1 Negative | F1 Neutral | F1 Positive |
|---|---:|---:|---:|---:|---:|
| **Saved `tweet_model` (epoch 2, in app)** | **0.717** | **0.698** | **0.769** | **0.602** | **0.723** |
| `current`, order seed 42 (3 epochs) | 0.697 | 0.680 | 0.746 | 0.576 | 0.718 |
| `current`, order seed 43 (3 epochs) | 0.703 | 0.687 | 0.749 | 0.607 | 0.705 |
| `current`, order seed 44 (3 epochs) | 0.713 | 0.694 | 0.763 | 0.599 | 0.720 |
| `current`, 3 runs averaged (3 epochs) | 0.697 | 0.680 | 0.744 | 0.580 | 0.715 |

Because the 3-epoch averaged model scored `-0.018` lower on validation macro-F1 (95% CI `-0.034` to `-0.003`), we retained the original epoch-2 **`tweet_model` (XLM-T)** as our final deployed model.

---

## 6. Final Test Evaluation & Error Analysis

### 6.1 Held-Out Test Set Results
The locked test set (816 comments across 46 unseen posts) was evaluated **once** in `notebooks/03_final_test.ipynb` using the chosen `tweet_model`.

- **Test Accuracy:** **69.9%** (`0.6985`) — vs. `38.7%` for always guessing negative
- **Test Macro-F1:** **0.698** (`0.6981`; 95% cluster-bootstrap CI: **`0.657` to `0.725`**) — vs. `0.186` for always guessing negative

**Table 8: Final test classification report (`tweet_model`, n = 816)**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.684 | 0.747 | 0.714 | 316 |
| Neutral | 0.654 | 0.667 | 0.660 | 258 |
| Positive | 0.779 | 0.669 | 0.720 | 242 |
| **Macro Avg** | **0.706** | **0.694** | **0.698** | **816** |
| **Weighted Avg** | **0.703** | **0.699** | **0.699** | **816** |

**Table 9: Final test accuracy by language and sarcasm subgroup**

| Subgroup | Comments | Accuracy |
|---|---:|---:|
| Malay | 515 | 70.5% |
| Code-mixed | 235 | 70.6% |
| English | 66 | 62.1% |
| Non-sarcastic (`notsarc`) | 667 | 69.6% |
| Sarcastic (`sarc`) | 149 | 71.1% |

![Final test confusion matrix](../results/figures/final_test_confusion_matrix.png)  
*Figure 8: Row-normalised confusion matrix of the final chosen `tweet_model` on the 816-comment held-out test set.*

Notably, validation macro-F1 (`0.698`) and held-out test macro-F1 (`0.698`) match closely, confirming that our post-grouped splitting prevented optimistic leakage. Moreover, XLM-T performs equally well on **code-mixed (`70.6%`)** and **Malay (`70.5%`)** comments, and maintains `71.1%` accuracy on sarcastic comments. English accuracy (`62.1%`) is lower, though the sample size is small (n = 66).

### 6.2 Qualitative Error Analysis
Inspecting the highest-confidence misclassifications on the validation set (`278 / 828` baseline errors) reveals four recurring error modes:

1. **Sarcasm and pragmatic inversion:** Comments such as *"nak jadi menteri bawalah rakyat turun kejalan..????????"* (true: positive, predicted: negative, confidence `89.3%`) or *"Malaysia ni ramai Phd holder yg bagus tp government tak pernah serius... balik malaysia semua hancur"* (true: positive, predicted: negative, confidence `86.2%`) contain strong negative complaint wording alongside sarcastic or mixed praise, causing high-confidence flips.
2. **Damaged emoji loss (`??`):** Many misclassified comments end with sequences of `??` where laughing, crying, or angry emojis originally disambiguated tone (e.g., *"memang seronok Aci tgk keta lagak nak lalu ??"*). Without emoji polarity, the model must guess from text alone.
3. **Neutral vs. negative boundary on factual criticism:** Informational comments about sensitive topics—such as *"check balik, malaysia ada import padi luar juga, sebab padi di MY memang tak cukup utk 1 Malaysia??"* (true: neutral, predicted: negative, `84.2%`)—contain negatively associated words (*tak cukup*) despite stating a factual observation.
4. **Annotator subjectivity:** Several high-confidence "errors" involve genuinely ambiguous political or social commentary where human annotators themselves can reasonably disagree (consistent with the 162 rows in the raw dataset that lacked a majority label).

---

## 7. Deployment & Application Architecture

To make the model practical for real-world use, we published the weights on Hugging Face (`ttanhs/malay-english-sentiment`, 1.1 GB) and deployed a Streamlit web application (`https://malay-english-sentiment.streamlit.app`).

### 7.1 Modular Architecture (`app/`)
| Module | Responsibility |
|---|---|
| `app.py` | Three-tab UI (*One comment*, *Many comments*, *About the model*), Altair probability chart, cached model loading, low-confidence (`< 60%`) and truncation (`> 128` tokens) warnings |
| `predictor.py` | Loads `SentimentModel`, enforces exact `preprocessing.py` parity between training and serving, verifies label ordering (`negative`, `neutral`, `positive`), runs batched CPU/GPU inference, and computes leave-one-out word-influence explainability (capped at 80 words) |
| `preprocessing.py` | Shared text-cleaning function (`clean_text`) identical to Notebook 02 |
| `inputs.py` | Validates single comments (empty, `> 2,000` chars, non-Latin script, emoji/link-only) and CSV uploads (`≤ 1,000` rows, `≤ 50` columns checked row-by-row before DataFrame construction, UTF-8 / Windows-1252 fallback, auto-detects comment column) |
| `display.py` | Escapes public comment HTML (XSS protection), shades words supporting/opposing the predicted class, and prefixes leading `=`, `+`, `-`, `@` with `'` in exported CSVs to neutralise Excel formula injection |
| `download.py` | Downloads required model artifacts from Hugging Face Hub on hosted startup |

### 7.2 Quality Assurance & CI
The `app/tests/` suite covers input validation (`test_inputs.py`), text cleaning (`test_preprocessing.py`), HTML/CSV security (`test_display.py`), Hugging Face download error handling (`test_download.py`), model validation/prediction/explainability (`test_predictor.py`), and end-to-end integration tests with the real model (`test_app.py`). A GitHub Actions workflow (`.github/workflows/tests.yml`) runs `pytest` automatically on pushes and pull requests to `main`.

---

## 8. Limitations, Ethical Considerations & Future Work

### 8.1 Limitations
- **Emoji corruption in training data:** Because emojis were damaged into `??` in the published Zenodo file, the model cannot interpret emoji sentiment.
- **Domain and script scope:** Trained specifically on Malaysian public-security comments in Latin-script Malay and English; performance may degrade on product reviews, formal news, or non-Latin scripts (Chinese, Tamil, Jawi).
- **Sarcasm and uncalibrated confidence:** Although XLM-T reaches `71.1%` accuracy on sarcastic test comments, subtle irony can still trigger high-confidence errors. Softmax confidence is not a guarantee of correctness.

### 8.2 Responsible Use
- Intended for **aggregate trend monitoring** (e.g., tracking sentiment shifts during a flood response), **never** for profiling, reporting, or penalising individuals.
- Any consequential decision should involve human review of the underlying comments—especially those flagged as unsure (`< 60%` confidence).
- Users are advised not to paste personal or sensitive information into the hosted web app; the app does not persist submitted comments.

### 8.3 Future Work
1. **Emoji-preserved data collection:** Re-collect or augment Malaysian social media data with intact Unicode emojis so emoji polarity can be learned directly.
2. **Joint sarcasm–sentiment multi-task learning:** Leverage the dataset's `sarcasm` annotations as an auxiliary training head to explicitly model pragmatic inversion.
3. **Probability calibration:** Apply temperature scaling on the validation set so reported confidence scores better reflect empirical accuracy.
4. **Parameter-efficient fine-tuning of newer multilingual/SEA models:** Evaluate LoRA fine-tuning of larger Southeast Asian language models if latency/memory budgets allow.

---

## 9. Conclusion

We designed and delivered a complete, reproducible Malay–English sentiment analysis pipeline for the Malaysian public security domain. By enforcing leak-free post-grouped splits, running controlled single-variable experiments with cluster-bootstrapped confidence intervals, validating against a second round of 5-fold cross-validation and weight averaging, and evaluating once on a locked test set, we established that **`cardiffnlp/twitter-xlm-roberta-base` (XLM-T)** achieves **69.9% accuracy** and **0.698 macro-F1** (95% CI `0.657`–`0.725`) with balanced performance across Malay (`70.5%`) and code-mixed (`70.6%`) comments. The final model is publicly hosted and served through a hardened, explainable Streamlit application backed by automated tests.

---

## 10. References

1. Md Suhaimin, M. S., & Ahmad Hijazi, M. H. (2024). *Annotated Dataset for Bilingual Code-Mixed English–Malay Sentiment Analysis and Sarcasm Detection in Public Security Domain* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.11642494 (CC BY 4.0).
2. Barbieri, F., Espinosa Anke, L., & Camacho-Collados, J. (2022). XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond. *Proceedings of the Thirteenth Language Resources and Evaluation Conference (LREC 2022)*, 258–266.
3. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *arXiv preprint arXiv:1910.01108*.
4. Mesolitica. (2024). *Malaysian DeBERTa-v2 Base* (`mesolitica/malaysian-debertav2-base`). Hugging Face Model Hub.
5. Wortsman, M., Ilharco, G., Gadre, S. Y., et al. (2022). Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. *Proceedings of ICML 2022*.
