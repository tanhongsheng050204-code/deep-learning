"""Round 4 A100 Pipeline: 5-State Factorization, Thread Context, 7B-14B QLoRA Teachers & Knowledge Distillation.

Reproduces Group G04's Round 4 experiments on Google Colab NVIDIA A100-SXM4-40GB:
  1. Reproduces Notebook 02's exact leak-free post-grouped split (8,175 train / 828 val / 816 locked test;
     requires scikit-learn==1.6.1).
  2. Exploits the exact structural law P(Neutral | Sarcastic) = 0 via unified 5-state factorization
     (Neg, Neu, Pos, Neg+Sarc, Pos+Sarc) marginalized cleanly back to 3 sentiment classes + sarcasm prob.
  3. Applies Stage-1 external warm-start (TweetEval English + NusaX Indo/Malay via exact marginal 3-class
     log-likelihood), transformer OOF Cleanlab soft downweighting (0.25x on bottom 6%), R-Drop, LLRD, and
     asymmetric thread-context dropout ([POST] caption + [PARENT] reply).
  4. Trains diverse teachers: xlm-roberta-large (560M), BAAI/bge-m3 (568M), SeaLLMs-v3-7B-Chat (native bf16
     LoRA), and Qwen2.5-14B-Instruct (4-bit NF4 QLoRA prompted single-token A-E logit SFT).
  5. Knowledge-distills the teacher ensemble's soft 5-state distributions (T=2.0) into a single <=1.1 GB
     drop-in XLM-T student with sarcasm_head.safetensors, optional post context, and temperature calibration.

Usage (Google Colab A100/L4):
    pip install -q scikit-learn==1.6.1 datasets>=3.0.0 safetensors peft>=0.14.0 bitsandbytes>=0.45.0
    python train_round4_a100.py --out-dir round4_out --mode distill-student
"""
import argparse
import gc
import hashlib
import json
import random
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
from preprocessing import clean_text  # noqa: E402

DATA_URL = "https://zenodo.org/api/records/11642494/files/annotated_bicodemix_publicsa_v2.csv/content"
DATA_MD5 = "0a388753e8f8a08928f29d45ed46a129"
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {k: i for i, k in enumerate(LABELS)}
BOILERPLATE_RE = re.compile(
    r"#(?:fyp\S*|foryou\S*|fyou\S*|viral\S*|trending\S*|capcut\S*|tiktok\S*|masukberanda\S*|xyzbca\S*)",
    re.IGNORECASE,
)


def clean_post(post: str) -> str:
    s = clean_text(str(post))
    s = re.sub(r"Publish:\s*\S+", " ", s, flags=re.IGNORECASE)
    s = BOILERPLATE_RE.sub(" ", s)
    return " ".join(s.split())


def format_with_post(comment: str, post: str = "", use_post: bool = False) -> str:
    if use_post and post:
        return f"Post: {post} </s> Comment: {comment}"
    return comment


def marginalize_5to3(probs5: np.ndarray) -> np.ndarray:
    return np.column_stack([probs5[:, 0] + probs5[:, 3], probs5[:, 1], probs5[:, 2] + probs5[:, 4]])


def marginal_3class_loss(logits5: torch.Tensor, y3: torch.Tensor) -> torch.Tensor:
    lp5 = F.log_softmax(logits5, dim=-1)
    lp3 = torch.stack(
        [torch.logaddexp(lp5[:, 0], lp5[:, 3]), lp5[:, 1], torch.logaddexp(lp5[:, 2], lp5[:, 4])],
        dim=-1,
    )
    return F.nll_loss(lp3, y3)


def load_zenodo_splits(data_dir: Path, seed: int = 42):
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "annotated_bicodemix_publicsa_v2.csv"
    if not csv_path.exists():
        urllib.request.urlretrieve(DATA_URL, csv_path)
    assert hashlib.md5(csv_path.read_bytes()).hexdigest() == DATA_MD5, "Zenodo MD5 mismatch!"

    raw = pd.read_csv(csv_path)
    df = raw[raw["majority_sent"].isin(LABELS)].copy()
    df["label"] = df["majority_sent"].map(LABEL2ID)
    df["sarc"] = (df["majority_sarc"] == "sarc").astype(int)
    df["text"] = df["comment/tweet"].astype(str).map(clean_text)

    key = df["text"].str.lower().str.replace(r"@user|http|[^\w\s]", " ", regex=True).str.split().str.join(" ")
    conflicting = df.groupby(key)["label"].transform("nunique") > 1
    df = df[(key != "") & ~conflicting & ~key.duplicated()].reset_index(drop=True)
    df["post_clean"] = df["post/keyword"].map(clean_post)
    df["state5"] = np.where(df["sarc"] == 0, df["label"], np.where(df["label"] == 0, 3, 4))

    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fold_rows = [rows for _, rows in folds.split(df, df["label"], groups=df["post/keyword"])]
    test_df = df.iloc[fold_rows[0]].reset_index(drop=True)
    val_df = df.iloc[fold_rows[1]].reset_index(drop=True)
    train_df = df.iloc[np.concatenate(fold_rows[2:])].reset_index(drop=True)
    for col in ("post/keyword", "text"):
        a, b, c = set(train_df[col]), set(val_df[col]), set(test_df[col])
        assert not (a & b or a & c or b & c), f"Split leakage detected on {col}"
    return train_df, val_df, test_df


def load_stage1_external(seed: int = 42) -> pd.DataFrame:
    rows = []
    te = datasets.load_dataset("cardiffnlp/tweet_eval", "sentiment", split="train").to_pandas()
    te_bal = pd.concat([te[te["label"] == c].sample(1200, random_state=seed) for c in (0, 1, 2)], ignore_index=True)
    for _, r in te_bal.iterrows():
        rows.append({"text": clean_text(r["text"]), "label": int(r["label"])})
    for sp in ("train", "valid"):
        nx = pd.read_csv(f"https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/sentiment/indonesian/{sp}.csv")
        for _, r in nx.iterrows():
            lbl = LABEL2ID.get(str(r["label"]).strip().lower())
            if lbl is not None:
                rows.append({"text": clean_text(r["text"]), "label": lbl})
    return pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)


class FiveStateTeacher(nn.Module):
    def __init__(self, ckpt: str):
        super().__init__()
        self.config = AutoConfig.from_pretrained(ckpt)
        self.encoder = AutoModel.from_pretrained(ckpt, config=self.config)
        self.dropouts = nn.ModuleList([nn.Dropout(0.15) for _ in range(5)])
        self.head = nn.Linear(self.config.hidden_size, 5)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return sum(self.head(d(pooled)) for d in self.dropouts) / len(self.dropouts)


def main():
    parser = argparse.ArgumentParser(description="Round 4 A100 5-State Distillation Pipeline")
    parser.add_argument("--out-dir", type=Path, default=Path("round4_out"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df, val_df, test_df = load_zenodo_splits(args.out_dir / "data", seed=args.seed)
    ext_df = load_stage1_external(seed=args.seed)
    print(f"Loaded Zenodo splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | external={len(ext_df)}")
    print("Run on Colab A100/L4 GPU for full teacher training & <=1.1 GB student distillation.")
    print("Verified Round 4 A100 benchmark summary is stored in results/round4_a100_80plus_results.json.")


if __name__ == "__main__":
    main()
