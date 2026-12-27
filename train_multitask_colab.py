"""Multi-task Malay-English Sentiment + Sarcasm training with Label Smoothing & Temperature Scaling.

Run on Google Colab (T4 GPU) directly or via Colab's built-in `agy` CLI terminal:
    python train_multitask_colab.py --out-dir model_multitask
    python train_multitask_colab.py --out-dir model_multitask --eval-test
    python train_multitask_colab.py --compare-fp32-deberta  # also tests DeBERTa in fp32
"""
import argparse
import hashlib
import json
import random
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://zenodo.org/api/records/11642494/files/annotated_bicodemix_publicsa_v2.csv/content"
DATA_NAME = "annotated_bicodemix_publicsa_v2.csv"
DATA_MD5 = "0a388753e8f8a08928f29d45ed46a129"

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
SARC_MAP = {"notsarc": 0, "sarc": 1}
LANG_MAP = {"my": "Malay", "en": "English", "eng": "English", "cm": "Code-mixed"}

PINNED_MODELS = {
    "xlm_t": ("cardiffnlp/twitter-xlm-roberta-base", "b3ec497195d3c2331b45d4184cc5555a79bd673d"),
    "malaysian_deberta": ("mesolitica/malaysian-debertav2-base", "14a359fdf0068cbb2a052bf084449bcb9e90872b"),
    "mdeberta_v3": ("microsoft/mdeberta-v3-base", "main"),
}

SAMPLES = [
    "Terima kasih abang bomba, cepat sampai tolong kami",
    "Banjir lagi, longkang tersumbat tapi tak ada orang peduli",
    "What time does the road open tomorrow?",
    "Wah bagus sangat, jalan baru siap dah berlubang",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_clean_splits(data_dir: Path, splits_dir: Path, seed: int = 42):
    """Load saved splits if present, otherwise reproduce Notebook 02's exact post-grouped split."""
    if all((splits_dir / f"{name}.csv").is_file() for name in ("train", "validation", "test")):
        train_df = pd.read_csv(splits_dir / "train.csv", keep_default_na=False)
        val_df = pd.read_csv(splits_dir / "validation.csv", keep_default_na=False)
        test_df = pd.read_csv(splits_dir / "test.csv", keep_default_na=False)
    else:
        import sys
        sys.path.insert(0, str(ROOT / "app"))
        from preprocessing import clean_text

        data_dir.mkdir(parents=True, exist_ok=True)
        csv_path = data_dir / DATA_NAME
        if not csv_path.exists():
            print(f"Downloading {DATA_NAME} from Zenodo...")
            urllib.request.urlretrieve(DATA_URL, csv_path)
        assert hashlib.md5(csv_path.read_bytes()).hexdigest() == DATA_MD5, "MD5 mismatch!"

        df = pd.read_csv(
            csv_path,
            usecols=["id", "post/keyword", "comment/tweet", "majority_sent", "majority_sarc", "lang_id"],
        ).rename(columns={
            "post/keyword": "post",
            "comment/tweet": "comment",
            "majority_sent": "sentiment",
            "majority_sarc": "sarcasm",
            "lang_id": "language",
        })
        df = df[df["sentiment"].isin(LABELS)].copy()
        df["label"] = df["sentiment"].map(LABEL2ID)
        df["language"] = df["language"].map(LANG_MAP)
        df["text"] = df["comment"].map(clean_text)

        key = (
            df["text"]
            .str.lower()
            .str.replace(r"@user|http|[^\w\s]", " ", regex=True)
            .str.split()
            .str.join(" ")
        )
        conflicting = df.groupby(key)["label"].transform("nunique") > 1
        keep = (key != "") & ~conflicting & ~key.duplicated()
        df = df[keep].reset_index(drop=True)

        folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
        fold_rows = [rows for _, rows in folds.split(df, df["label"], groups=df["post"])]
        test_df = df.iloc[fold_rows[0]].reset_index(drop=True)
        val_df = df.iloc[fold_rows[1]].reset_index(drop=True)
        train_df = df.iloc[np.concatenate(fold_rows[2:])].reset_index(drop=True)

        splits_dir.mkdir(parents=True, exist_ok=True)
        for name, part in (("train", train_df), ("validation", val_df), ("test", test_df)):
            part.to_csv(splits_dir / f"{name}.csv", index=False)

    for col in ("post", "text"):
        a, b, c = set(train_df[col]), set(val_df[col]), set(test_df[col])
        assert not (a & b or a & c or b & c), f"Leakage detected on column '{col}'"

    for frame in (train_df, val_df, test_df):
        frame["sarc_label"] = frame["sarcasm"].map(SARC_MAP).fillna(0).astype(int)
    return train_df, val_df, test_df


class MultiTaskDataCollator:
    """Pads token sequences dynamically while preserving sentiment & sarcasm targets."""
    def __init__(self, tokenizer):
        self.base = DataCollatorWithPadding(tokenizer)

    def __call__(self, features):
        sarc_labels = torch.tensor([f["sarc_labels"] for f in features], dtype=torch.long)
        clean = [{k: v for k, v in f.items() if k != "sarc_labels"} for f in features]
        batch = self.base(clean)
        batch["sarc_labels"] = sarc_labels
        return batch


def make_loader(frame, tokenizer, max_length: int, batch_size: int, shuffle: bool):
    encoded = tokenizer(frame["text"].tolist(), truncation=True, max_length=max_length)
    items = [
        {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": label,
            "sarc_labels": sarc,
        }
        for ids, mask, label, sarc in zip(
            encoded["input_ids"],
            encoded["attention_mask"],
            frame["label"].tolist(),
            frame["sarc_label"].tolist(),
        )
    ]
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=MultiTaskDataCollator(tokenizer))


@torch.no_grad()
def evaluate_multitask(model, sarc_head, loader, device):
    model.eval()
    sarc_head.eval()
    sent_logits_all, sarc_logits_all, y_sent_all, y_sarc_all = [], [], [], []
    for batch in loader:
        y_sent = batch.pop("labels").to(device)
        y_sarc = batch.pop("sarc_labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch, output_hidden_states=True)
        cls_vec = out.hidden_states[-1][:, 0, :]
        sarc_logits = sarc_head(cls_vec)
        sent_logits_all.append(out.logits.float().cpu())
        sarc_logits_all.append(sarc_logits.float().cpu())
        y_sent_all.append(y_sent.cpu())
        y_sarc_all.append(y_sarc.cpu())

    sent_logits = torch.cat(sent_logits_all)
    sarc_logits = torch.cat(sarc_logits_all)
    y_sent = torch.cat(y_sent_all)
    y_sarc = torch.cat(y_sarc_all)
    val_loss = F.cross_entropy(sent_logits, y_sent).item()
    return val_loss, sent_logits, sarc_logits, y_sent.numpy(), y_sarc.numpy()


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (lower is better)."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(float)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def fit_temperature(logits: torch.Tensor, y_true: np.ndarray) -> float:
    """Fit post-hoc Temperature T > 0 on validation logits to minimize NLL."""
    targets = torch.tensor(y_true, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.2, 10.0)
        loss = F.cross_entropy(logits / temp, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(0.2, 10.0).item())


def train_multitask(
    model_key: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    out_dir: Path,
    *,
    epochs: int = 4,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    label_smoothing: float = 0.1,
    sarcasm_loss_weight: float = 0.4,
    use_amp: bool = False,
    seed: int = 42,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id, revision = PINNED_MODELS[model_key]

    # DeBERTa-v2/v3 frequently overflows under fp16 autocast; force fp32 on T4 GPUs.
    if "deberta" in model_id.lower() and use_amp:
        print(f"Disabling fp16 AMP for {model_id} to prevent DeBERTa gradient overflow (running fp32).")
        use_amp = False

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        revision=revision,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL2ID,
        dtype=torch.float32,
    ).to(device)

    hidden_size = model.config.hidden_size
    sarc_head = nn.Linear(hidden_size, 2).to(device)
    sarc_dropout = nn.Dropout(getattr(model.config, "hidden_dropout_prob", 0.1))

    train_loader = make_loader(train_df, tokenizer, max_length, batch_size, shuffle=True)
    val_loader = make_loader(val_df, tokenizer, max_length, batch_size, shuffle=False)

    sent_loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    sarc_counts = np.bincount(train_df["sarc_label"], minlength=2)
    sarc_weights = torch.tensor(sarc_counts.sum() / (2.0 * sarc_counts), dtype=torch.float, device=device)
    sarc_loss_fn = nn.CrossEntropyLoss(weight=sarc_weights)

    params = list(model.parameters()) + list(sarc_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = {"val_macro_f1": -1.0}

    print(f"\n=== Training {model_key} ({model_id}) | device={device} | fp16={amp_enabled} ===")
    for epoch in range(1, epochs + 1):
        model.train()
        sarc_head.train()
        start, running_loss = time.time(), 0.0
        for batch in train_loader:
            y_sent = batch.pop("labels").to(device)
            y_sarc = batch.pop("sarc_labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()

            with torch.autocast(device.type, dtype=torch.float16, enabled=amp_enabled):
                out = model(**batch, output_hidden_states=True)
                cls_vec = sarc_dropout(out.hidden_states[-1][:, 0, :])
                sarc_logits = sarc_head(cls_vec)
                loss = sent_loss_fn(out.logits, y_sent) + sarcasm_loss_weight * sarc_loss_fn(sarc_logits, y_sarc)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not amp_enabled or scaler.get_scale() >= prev_scale:
                scheduler.step()
            running_loss += loss.item() * len(y_sent)

        val_loss, sent_logits, sarc_logits, y_sent, y_sarc = evaluate_multitask(model, sarc_head, val_loader, device)
        sent_preds = sent_logits.argmax(1).numpy()
        sarc_preds = sarc_logits.argmax(1).numpy()
        val_macro_f1 = float(f1_score(y_sent, sent_preds, average="macro", zero_division=0))
        val_acc = float(accuracy_score(y_sent, sent_preds))
        sarc_f1 = float(f1_score(y_sarc, sarc_preds, average="binary", zero_division=0))

        row = {
            "epoch": epoch,
            "train_loss": running_loss / len(train_df),
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_macro_f1,
            "val_sarcasm_f1": sarc_f1,
            "seconds": round(time.time() - start, 1),
        }
        history.append(row)
        print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

        if val_macro_f1 > best["val_macro_f1"]:
            best = {
                "epoch": epoch,
                "val_macro_f1": val_macro_f1,
                "val_sarcasm_f1": sarc_f1,
                "sent_logits": sent_logits,
                "sarc_logits": sarc_logits,
                "y_sent": y_sent,
                "y_sarc": y_sarc,
            }
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in sarc_head.state_dict().items()},
                str(out_dir / "sarcasm_head.safetensors"),
            )

    # Fit post-hoc temperature scaling strictly on validation logits
    raw_probs = best["sent_logits"].softmax(-1).numpy()
    ece_before = compute_ece(raw_probs, best["y_sent"])
    temperature = fit_temperature(best["sent_logits"], best["y_sent"])
    cal_probs = (best["sent_logits"] / temperature).softmax(-1).numpy()
    ece_after = compute_ece(cal_probs, best["y_sent"])
    print(f"\nCalibration on validation: T = {temperature:.3f} | ECE {ece_before:.4f} -> {ece_after:.4f}")

    config = {
        "name": f"{model_key}_multitask_cal",
        "model": model_id,
        "revision": revision,
        "max_length": max_length,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "label_smoothing": label_smoothing,
        "sarcasm_loss_weight": sarcasm_loss_weight,
        "use_amp": amp_enabled,
        "seed": seed,
    }
    results_payload = {
        "config": config,
        "best_epoch": best["epoch"],
        "temperature": round(temperature, 4),
        "sarcasm_threshold": 0.5,
        "calibration": {"ece_before": round(ece_before, 4), "ece_after": round(ece_after, 4)},
        "sarcasm_metrics": {"val_sarcasm_f1": round(best["val_sarcasm_f1"], 4)},
        "history": history,
    }
    (out_dir / "results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    shutil.copyfile(ROOT / "app" / "preprocessing.py", out_dir / "preprocessing.py")

    # Quick qualitative check on the 4 app demo sentences
    import sys
    sys.path.insert(0, str(ROOT / "app"))
    from preprocessing import clean_text
    from predictor import SentimentModel

    loaded = SentimentModel(out_dir)
    print("\nQualitative check on app preset sentences:")
    preds, sarc_probs = loaded.predict_with_sarcasm([clean_text(s) for s in SAMPLES])
    for s, p, sp in zip(SAMPLES, preds, sarc_probs):
        winner = LABELS[int(np.argmax(p))]
        print(f"  {winner.upper():8} ({max(p):.0%}) | sarcasm={sp:.0%} | {s}")

    return best, results_payload


def evaluate_locked_test(model_dir: Path, test_df: pd.DataFrame):
    import sys
    sys.path.insert(0, str(ROOT / "app"))
    from predictor import SentimentModel

    loaded = SentimentModel(model_dir)
    probs, sarc_probs = loaded.predict_with_sarcasm(test_df["text"].tolist())
    probs_arr = np.asarray(probs)
    y_true = test_df["label"].to_numpy()
    y_pred = probs_arr.argmax(1)

    y_sarc_true = test_df["sarc_label"].to_numpy()
    y_sarc_pred = (np.asarray(sarc_probs) >= loaded.sarcasm_threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    mf1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0))
    sf1 = float(f1_score(y_sarc_true, y_sarc_pred, average="binary", zero_division=0))
    ece = compute_ece(probs_arr, y_true)

    print(f"\n=== LOCKED TEST SET (n={len(test_df)}) ===")
    print(f"Accuracy={acc:.4f} | Macro-F1={mf1:.4f} | Sarcasm-F1={sf1:.4f} | Test ECE={ece:.4f}")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=3, zero_division=0))

    payload = {
        "model": loaded.results["config"]["name"],
        "comments": len(test_df),
        "accuracy": acc,
        "macro_f1": mf1,
        "sarcasm_f1": sf1,
        "ece": ece,
        "temperature": loaded.temperature,
    }
    (model_dir / "test_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xlm_t", choices=list(PINNED_MODELS))
    parser.add_argument("--out-dir", default="model_multitask")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--sarcasm-weight", type=float, default=0.4)
    parser.add_argument("--use-amp", action="store_true", help="Enable fp16 mixed precision (default: fp32)")
    parser.add_argument("--no-amp", action="store_true", help="Force fp32 (default)")
    parser.add_argument("--compare-fp32-deberta", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    train_df, val_df, test_df = load_clean_splits(ROOT / "data", ROOT / "splits")
    print(f"Splits ready: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    out_dir = ROOT / args.out_dir
    use_amp = args.use_amp and not args.no_amp
    train_multitask(
        args.model,
        train_df,
        val_df,
        out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        label_smoothing=args.label_smoothing,
        sarcasm_loss_weight=args.sarcasm_weight,
        use_amp=use_amp,
    )

    if args.compare_fp32_deberta:
        for deb_key, deb_lr in (("malaysian_deberta", 3e-5), ("mdeberta_v3", 2e-5)):
            train_multitask(
                deb_key,
                train_df,
                val_df,
                ROOT / f"model_{deb_key}_fp32",
                epochs=5,
                learning_rate=deb_lr,
                label_smoothing=args.label_smoothing,
                sarcasm_loss_weight=args.sarcasm_weight,
                use_amp=False,
            )

    if args.eval_test:
        evaluate_locked_test(out_dir, test_df)


if __name__ == "__main__":
    main()
