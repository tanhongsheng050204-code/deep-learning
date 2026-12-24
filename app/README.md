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
1. Download `final_model.zip` from the link in the main `README.md`.
2. Unzip it in the project folder, next to `app`, so that `model/config.json` exists.

It must contain `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`,
`results.json` and `preprocessing.py`.

## Run
```powershell
cd app
& "$HOME\sentiment-venv\Scripts\python" -m streamlit run app.py --server.address localhost
```
The app opens at http://localhost:8501. Press Ctrl+C to stop it. `--server.address localhost` means
only your computer can open it.

## Host it on Streamlit Community Cloud
1. On Hugging Face, create a public **model** repository and upload the files from inside the `model`
   folder. They must sit at the top level, not in a subfolder or a ZIP.
2. On https://share.streamlit.io, choose **Create app** and select this GitHub repository, its branch and
   the file `app/app.py`.
3. Open **Advanced settings**, choose Python 3.14, and enter this under **Secrets**:
   ```toml
   MODEL_REPO = "your-hugging-face-name/your-model-name"
   ```
4. Deploy. The first start downloads the 1.1 GB model.

For a private model, also add `HF_TOKEN` with a read-only Hugging Face token. Never put it in a file in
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
