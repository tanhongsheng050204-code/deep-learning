# Malay-English social media sentiment (G04, SAIA 2153)

Classifies Malay, English and code-mixed comments as negative, neutral or positive.

| Path | Contents |
|---|---|
| `notebooks/02_malay_english_baseline.ipynb` | Data preparation, baseline and two controlled experiments |
| `notebooks/03_final_test.ipynb` | One-time test evaluation of the chosen model |
| `results/figures/` | Charts from the training run |
| `app/` | Streamlit application and its tests. **Start with `app/README.md`** |
| `download_data.py` | Downloads the dataset into `data/` (the notebooks also download it themselves) |

## Trained model
Download link: TO BE ADDED BY THE GROUP (must open without a login)

Unzip it here so that `model/config.json` exists. To rebuild the model instead, run notebook 02 on a
Colab GPU, then notebook 03. The training run took about 6 minutes on a T4. It used Python 3.13.18,
torch 2.14.1, transformers 5.24.1, scikit-learn 1.6.1, pandas 2.2.3 and numpy 2.4.6. Other
scikit-learn versions can split the data differently, which changes the scores.

## Dataset
M. S. Md Suhaimin and M. H. Ahmad Hijazi, Zenodo, 2024, doi:10.5281/zenodo.11642494 (CC BY 4.0).
