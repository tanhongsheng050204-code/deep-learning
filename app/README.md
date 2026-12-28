# Malay-English comment sentiment app

Classifies public comments in Malay, English or a mix as negative, neutral or positive, with
optional post/topic context, calibrated probabilities, sarcasm warnings, and leave-one-out
word-influence highlights.

On Streamlit Community Cloud, the app defaults to the zero-PyTorch **568M 5-State ONNX INT8
`BGE-M3`** backend (`ttanhs/malay-english-sentiment-ensemble`, 569 MB external-data ONNX,
~800 MB full-stack peak RAM, **75.5% Val acc / 0.736 F1** with post context), with automatic
fallback to `ttanhs/malay-english-sentiment` (`tweet_model` + frozen sarcasm head + `T=1.24`).

## Install
Needs Python 3.12 or newer and an internet connection for the first install. No GPU is needed.
In PowerShell, from the project folder:

```powershell
python -m venv "$HOME\sentiment-venv"
& "$HOME\sentiment-venv\Scripts\python" -m pip install -r app\requirements.txt
```

## Add the trained model (local run)
For local PyTorch runs, run the download command in the main `README.md` so files go into `model/`
next to `app` (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`,
`results.json`, `preprocessing.py`, plus optional `sarcasm_head.safetensors` and `test_results.json`).

To run the hosted 5-state ONNX INT8 backend locally instead, set `ENSEMBLE_REPO`:
```powershell
$env:ENSEMBLE_REPO = "ttanhs/malay-english-sentiment-ensemble"
# Optional on machines with >= 4 GB free RAM to run the full 1.13B 2-model ensemble:
# $env:ONNX_MODELS = "all"
```

## Run
```powershell
cd app
& "$HOME\sentiment-venv\Scripts\python" -m streamlit run app.py --server.address localhost
```
The app opens at http://localhost:8501. Press Ctrl+C to stop it. `--server.address localhost` means
only your computer can open it.

## Host it on Streamlit Community Cloud
1. On https://share.streamlit.io, choose **Create app** and select this GitHub repository, its branch and
   the file `app/app.py`.
2. Open **Advanced settings**, choose Python 3.13/3.14, and enter this under **Secrets**:
   ```toml
   MODEL_REPO = "ttanhs/malay-english-sentiment"
   ```
   When `MODEL_REPO` is set on Streamlit Cloud, the app automatically loads the low-RAM external-data
   5-state ONNX INT8 backend (`ttanhs/malay-english-sentiment-ensemble`, ~800 MB peak RAM) and falls
   back to `MODEL_REPO` if unavailable (or if `DISABLE_ONNX_ENSEMBLE = "1"` is set).
3. Deploy. First boot downloads the 569 MB ONNX INT8 weights in ~20–40 seconds.

To use a private Hugging Face repository, also add `HF_TOKEN` with a read-only token under **Secrets**
(never commit it into the repository).

## Test
```powershell
& "$HOME\sentiment-venv\Scripts\python" -m pytest
```
57 unit tests run automatically in GitHub Actions CI (`.github/workflows/tests.yml`). Tests that
require a local `model/` folder are skipped until weights are downloaded.

## Files
| File | Purpose |
|---|---|
| `app.py` | Three-tab Streamlit UI, Altair charts, optional post context & sarcasm warnings |
| `onnx_predictor.py` | Zero-PyTorch external-data ONNX INT8 5-state backend (`BGE-M3` / 2-model ensemble) |
| `predictor.py` | PyTorch `SentimentModel` loader, temperature scaling, optional sarcasm head & XAI |
| `download.py` | Downloads PyTorch model artifacts from Hugging Face Hub |
| `inputs.py` | Checks comments and CSV files (Latin-script, length, row/column limits) |
| `display.py` | XSS-safe word highlighting and formula-safe CSV export |
| `preprocessing.py` | Text cleaning, identical to training |
| `tests/` | 7 `pytest` modules covering normal, challenging, invalid, ONNX, and security inputs |
