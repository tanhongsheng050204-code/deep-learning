"""Packs the source code ZIP for e-Learning. Add --with-model to include the model weights."""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = [
    "README.md",
    "download_data.py",
    "train_multitask_colab.py",
    "train_round4_a100.py",
    "notebooks/02_malay_english_baseline.ipynb",
    "notebooks/03_final_test.ipynb",
    "notebooks/04_improve_model.ipynb",
    "notebooks/05_advanced_improvement.ipynb",
    "notebooks/05_multitask_sarcasm_calibration.ipynb",
]
with_model = "--with-model" in sys.argv

paths = [ROOT / name for name in FILES]
paths += [p for p in (ROOT / "app").rglob("*") if p.is_file() and "__pycache__" not in p.parts
          and p.name != "secrets.toml"
          and ".pytest_cache" not in p.parts]
paths += sorted((ROOT / "results").rglob("*.*"))
if with_model:
    if not (ROOT / "model" / "model.safetensors").exists():
        raise SystemExit("There is no trained model in the model folder yet.")
    paths += [p for p in (ROOT / "model").iterdir() if p.is_file()]

target = ROOT / "G04_source_code.zip"
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in paths:
        archive.write(path, path.relative_to(ROOT))
print(f"{target.name}: {len(paths)} files, {target.stat().st_size / 1e6:.1f} MB")
final_nb = (ROOT / "notebooks/03_final_test.ipynb").read_text(encoding="utf-8")
if '"outputs": []' in final_nb and '"execution_count": 1' not in final_nb:
    print("NOTE: 03_final_test.ipynb has not been run. Replace it with your finished copy from Colab.")
if not with_model:
    print("NOTE: the model is not included. README.md links to it, or use --with-model.")
