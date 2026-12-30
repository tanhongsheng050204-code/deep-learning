# Malay-English Comment Sentiment App (Local Plain PyTorch)

Classifies Malaysian Malay, English, and code-mixed comments as **negative**, **neutral**, or
**positive**, with temperature-calibrated probabilities, live sarcasm warnings, and leave-one-out
word-influence highlights — running locally on `http://localhost:8501` in plain PyTorch.

## How Local Model Auto-Detection Works
- **50/50 Ensemble Mode (default when both folders exist):** If both `model/` (`tweet_model`, 278M)
  and `model_xlmr_large/` (`xlmr_large_multitask`, 560M) contain `model.safetensors`, `app.py`
  automatically loads `EnsembleSentimentModel` (**`71.45%` Locked Test Acc / `0.7139` F1 / `0.5395`
  Sarcasm F1**).
- **Single-Model Mode (fallback):** If only `model/` exists (or `SINGLE_MODEL_ONLY=1` is set),
  `app.py` automatically loads `SentimentModel(model/)` (**`69.85%` Locked Test Acc / `0.6981` F1 /
  `0.5107` Sarcasm F1**).

## Install
Needs Python 3.12+ and internet for the first install. No GPU is required (~5 GB free RAM for
ensemble mode; ~2 GB for single-model mode). From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r app\requirements.txt
```

## Download Model Weights (Public — No Login Needed)
Run both commands from the project root to download the 50/50 plain-PyTorch ensemble (`1.10 GB` + `2.24 GB`):

```powershell
.\.venv\Scripts\hf download ttanhs/malay-english-sentiment --local-dir model
.\.venv\Scripts\hf download csl1234/malay-english-sentiment-xlmr-large --local-dir model_xlmr_large
```

*(If you only download `model/`, the app automatically runs in fast single-model mode.)*

## Run Locally
```powershell
.\.venv\Scripts\streamlit run app\app.py --server.address localhost
```
Open http://localhost:8501 in your browser. Press `Ctrl+C` to stop. `--server.address localhost`
restricts access to your computer only.

## Test
From the `app/` folder:
```powershell
..\.venv\Scripts\python -m pytest -v
```
All 6 unit test modules run automatically in GitHub Actions CI (`.github/workflows/tests.yml`).
End-to-end tests in `test_app.py` run automatically whenever `model/` is present and skip cleanly
otherwise.

## Files
| File | Purpose |
|---|---|
| `app.py` | Three-tab Bloom Streamlit UI, calibrated confidence ring, sarcasm gauge & XAI |
| `predictor.py` | Plain-PyTorch `SentimentModel` and `EnsembleSentimentModel` (50/50 averaging), calibration & XAI |
| `download.py` | Optional Hugging Face Hub download helper |
| `inputs.py` | Validates comments and CSV uploads (Latin-script, length, row/column limits) |
| `display.py` | XSS-safe word highlighting and Excel-formula-safe CSV export |
| `preprocessing.py` | Text cleaning, enforced identical to Notebook 02 training |
| `tests/` | 6 `pytest` modules covering normal, challenging, invalid, calibration, sarcasm, ensemble & security cases |
