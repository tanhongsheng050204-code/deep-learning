# Malay-English social media sentiment (G04, SAIA 2153)

Classifies Malay, English and code-mixed comments as negative, neutral or positive.

| Path | Contents |
|---|---|
| `notebooks/02_malay_english_baseline.ipynb` | Data preparation, baseline and two controlled experiments |
| `notebooks/03_final_test.ipynb` | One-time test evaluation of the chosen model |
| `notebooks/04_improve_model.ipynb` | Later attempt to improve the model by cross-validation. No gain, so the model did not change |
| `results/figures/` | Charts from the training run |
| `results/final_test_results.json` | Held-out test evaluation metrics for the chosen model |
| `report/` | Project report in Markdown (`G04_SAIA2153_Report.md`) and Word (`G04_SAIA2153_Report.docx`) |
| `app/` | Streamlit application and its tests. **Start with `app/README.md`** |
| `download_data.py` | Downloads the dataset into `data/` (the notebooks also download it themselves) |
| `make_submission.py` | Packs `G04_source_code.zip` for e-Learning submission (use `--with-model` to include weights) |

## Try it online
https://malay-english-sentiment.streamlit.app (wakes up in a few minutes if nobody has used it for 12 hours)

## Trained model
https://huggingface.co/ttanhs/malay-english-sentiment (public, no login needed)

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
