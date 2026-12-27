# Malay-English comment sentiment app

Classifies public comments in Malay, English or a mix as negative, neutral or positive, using
the model fine-tuned in `notebooks/02_malay_english_baseline.ipynb`.

## Install
Needs Python 3.12 or newer and an internet connection for the first install. No GPU is needed.
In PowerShell, from the project folder:

```powershell
python -m venv "$HOME\sentiment-venv"
& "$HOME\sentiment-venv\Scripts\python" -m pip install -r app\requirements.txt
```

## Add the trained model
Run the download command in the main `README.md`. The files go into `model/`, next to `app`, so that
`model/config.json` exists.

It must contain `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`,
`results.json`, `preprocessing.py`, and (optionally, for final test scores in the About tab)
`test_results.json`.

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
2. Open **Advanced settings**, choose Python 3.14, and enter this under **Secrets**:
   ```toml
   MODEL_REPO = "ttanhs/malay-english-sentiment"
   ```
3. Deploy. The first start downloads the 1.1 GB model.

To use another model, upload the files from inside `model/` to the top level of a Hugging Face model
repository and change `MODEL_REPO`. If it is private, also add `HF_TOKEN` with a read-only Hugging Face token. Never put it in a file in
this repository.

## Test
```powershell
& "$HOME\sentiment-venv\Scripts\python" -m pytest
```
Tests that need the model are skipped until it is in place.

## Files
| File | Purpose |
|---|---|
| `app.py` | Screens and charts |
| `download.py` | Downloads the model when the app is hosted online |
| `predictor.py` | Loads the model, predicts, and measures each word's influence |
| `inputs.py` | Checks comments and CSV files |
| `display.py` | Word highlighting and the results download |
| `preprocessing.py` | Text cleaning, identical to training |
| `tests/` | Normal, challenging and invalid inputs |
