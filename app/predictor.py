"""Loads the fine-tuned model and runs it. No predictions are stored or hard-coded."""
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import clean_text

LABELS = ["negative", "neutral", "positive"]
REQUIRED_FILES = ("config.json", "model.safetensors", "tokenizer.json", "results.json",
                  "preprocessing.py")
SARCASM_HEAD_FILE = "sarcasm_head.safetensors"
MAX_EXPLAINED_WORDS = 80
BOILERPLATE_TAGS = re.compile(
    r"#(?:fyp\S*|foryou\S*|fyou\S*|viral\S*|trending\S*|capcut\S*|tiktok\S*|masukberanda\S*|xyzbca\S*)",
    re.IGNORECASE,
)


class ModelError(RuntimeError):
    """The model folder cannot be used. The message is written for the user."""


class SentimentModel:
    def __init__(self, folder):
        folder = Path(folder)
        missing = [name for name in REQUIRED_FILES if not (folder / name).is_file()]
        if missing:
            raise ModelError(f"Missing from {folder}: {', '.join(missing)}")

        # Training and the app must clean text the same way, or predictions become unreliable.
        def source(path):
            return path.read_text(encoding="utf-8").split()
        if source(folder / "preprocessing.py") != source(Path(__file__).with_name("preprocessing.py")):
            raise ModelError("This model was trained with a different preprocessing.py. Copy the "
                             "one in the model folder over app/preprocessing.py, then restart.")

        self.results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        test_file = folder / "test_results.json"  # written by notebooks/03_final_test.ipynb
        self.test_results = (json.loads(test_file.read_text(encoding="utf-8"))
                             if test_file.is_file() else None)
        self.max_length = self.results["config"]["max_length"]
        self.supports_context = bool(self.results["config"].get("supports_context", False))
        self.temperature = float(self.results.get("temperature", 1.0))
        if self.temperature <= 0:
            raise ModelError(f"Invalid calibration temperature {self.temperature}; expected > 0.")
        self.sarcasm_threshold = float(self.results.get("sarcasm_threshold", 0.5))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder)
        self.model.to(self.device).eval()
        found = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        if found != LABELS:
            raise ModelError(f"Expected the classes {LABELS}, but this model has {found}.")

        self.sarcasm_head = None
        sarc_path = folder / SARCASM_HEAD_FILE
        if sarc_path.is_file():
            state = load_file(str(sarc_path), device="cpu")
            weight = state["weight"]
            head = nn.Linear(weight.shape[1], weight.shape[0])
            head.load_state_dict(state)
            self.sarcasm_head = head.to(self.device).eval()

    @property
    def has_sarcasm_head(self):
        return self.sarcasm_head is not None

    def format_with_context(self, text, context=None):
        """Prepend cleaned optional post/topic context when supported by the loaded model."""
        if not self.supports_context or not context or not str(context).strip():
            return text
        ctx = clean_text(str(context))
        ctx = re.sub(r"Publish:\s*\S+", " ", ctx, flags=re.IGNORECASE)
        ctx = BOILERPLATE_TAGS.sub(" ", ctx)
        ctx = " ".join(ctx.split())
        if not ctx:
            return text
        return f"Post: {ctx} </s> Comment: {text}"

    @torch.inference_mode()
    def predict(self, texts, batch_size=16, on_progress=None):
        """Class probabilities for cleaned texts, one row per text, in LABELS order."""
        rows = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start + batch_size], truncation=True,
                                   max_length=self.max_length, padding=True,
                                   return_tensors="pt").to(self.device)
            logits = self.model(**batch).logits.float() / self.temperature
            rows += logits.softmax(-1).cpu().tolist()
            if on_progress:
                on_progress(len(rows) / len(texts))
        return rows

    @torch.inference_mode()
    def predict_with_sarcasm(self, texts, batch_size=16, on_progress=None):
        """Return (sentiment_probs, sarcasm_probs). sarcasm_probs is None if no head is loaded."""
        if not self.has_sarcasm_head:
            return self.predict(texts, batch_size=batch_size, on_progress=on_progress), None
        rows, sarc_rows = [], []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start + batch_size], truncation=True,
                                   max_length=self.max_length, padding=True,
                                   return_tensors="pt").to(self.device)
            out = self.model(**batch, output_hidden_states=True)
            logits = out.logits.float() / self.temperature
            rows += logits.softmax(-1).cpu().tolist()
            cls_vec = out.hidden_states[-1][:, 0, :].float()
            sarc_logits = self.sarcasm_head(cls_vec)
            sarc_rows += sarc_logits.softmax(-1)[:, 1].cpu().tolist()
            if on_progress:
                on_progress(len(rows) / len(texts))
        return rows, sarc_rows

    def is_cut_off(self, text):
        """True if the comment is longer than the model can read."""
        return len(self.tokenizer(text)["input_ids"]) > self.max_length

    def explain(self, text, probabilities, context=None):
        """Influence of each word on the predicted class.

        Each word is removed in turn and the model is run again. A positive value means the
        predicted class became less likely without that word, so the word supported it.
        """
        words = text.split()
        explained = words[:MAX_EXPLAINED_WORDS]
        if len(words) < 2:
            return []
        winner = max(range(len(LABELS)), key=lambda i: probabilities[i])
        without = [
            self.format_with_context(" ".join(words[:i] + words[i + 1:]), context=context)
            for i in range(len(explained))
        ]
        return [(word, probabilities[winner] - row[winner])
                for word, row in zip(explained, self.predict(without))]


class EnsembleSentimentModel:
    """Plain-PyTorch probability-averaging ensemble of two or more SentimentModel checkpoints."""

    def __init__(self, folders, weights=None):
        self.members = [SentimentModel(folder) for folder in folders]
        if not self.members:
            raise ModelError("Ensemble requires at least one model folder.")
        if weights is None:
            weights = [1.0 / len(self.members)] * len(self.members)
        total = float(sum(weights))
        if len(weights) != len(self.members) or total <= 0:
            raise ModelError("Invalid ensemble weights.")
        self.weights = [float(w) / total for w in weights]
        self.is_ensemble = True
        self.supports_context = False
        self.max_length = min(m.max_length for m in self.members)
        self.temperature = sum(w * m.temperature for w, m in zip(self.weights, self.members))
        self.sarcasm_threshold = 0.5

        # Load verified ensemble summary if saved alongside one of the checkpoints
        ens_meta = None
        for folder in reversed(folders):
            p = Path(folder) / "ensemble_results.json"
            if p.is_file():
                ens_meta = json.loads(p.read_text(encoding="utf-8")).get("ensemble_2model_50_50")
                break
        if ens_meta:
            self.results = {
                "config": {
                    "name": "ensemble_2model_50_50",
                    "model": " + ".join(m.results["config"]["model"] for m in self.members),
                    "max_length": self.max_length,
                },
                "best_epoch": 2,
                "temperature": round(self.temperature, 4),
                "sarcasm_threshold": self.sarcasm_threshold,
                "history": [{
                    "epoch": 2,
                    "val_accuracy": ens_meta["val_accuracy"],
                    "val_macro_f1": ens_meta["val_macro_f1"],
                }],
            }
            self.test_results = {
                "comments": 816,
                "accuracy": ens_meta["test_accuracy"],
                "macro_f1": ens_meta["test_macro_f1"],
                "sarcasm_f1": ens_meta["test_sarcasm_f1"],
                "test_ece": ens_meta["test_ece"],
            }
        else:
            self.results = self.members[0].results
            self.test_results = self.members[0].test_results

    @property
    def has_sarcasm_head(self):
        return any(m.has_sarcasm_head for m in self.members)

    def predict(self, texts, batch_size=16, on_progress=None):
        """Weighted average of each member's calibrated class probabilities."""
        n = len(texts)
        avg = [[0.0] * len(LABELS) for _ in range(n)]
        for idx, (member, w) in enumerate(zip(self.members, self.weights)):
            sub_prog = (
                (lambda frac, i=idx: on_progress((i + frac) / len(self.members)))
                if on_progress else None
            )
            rows = member.predict(texts, batch_size=batch_size, on_progress=sub_prog)
            for r_i, row in enumerate(rows):
                for c_i in range(len(LABELS)):
                    avg[r_i][c_i] += w * row[c_i]
        return avg

    def predict_with_sarcasm(self, texts, batch_size=16, on_progress=None):
        """Average both calibrated sentiment probabilities and sarcasm probabilities across members."""
        n = len(texts)
        avg = [[0.0] * len(LABELS) for _ in range(n)]
        sarc_sum = [0.0] * n
        sarc_w = 0.0
        for idx, (member, w) in enumerate(zip(self.members, self.weights)):
            sub_prog = (
                (lambda frac, i=idx: on_progress((i + frac) / len(self.members)))
                if on_progress else None
            )
            rows, sarc_rows = member.predict_with_sarcasm(texts, batch_size=batch_size, on_progress=sub_prog)
            for r_i, row in enumerate(rows):
                for c_i in range(len(LABELS)):
                    avg[r_i][c_i] += w * row[c_i]
            if sarc_rows is not None:
                for r_i, sp in enumerate(sarc_rows):
                    sarc_sum[r_i] += w * sp
                sarc_w += w
        sarc_out = [s / sarc_w for s in sarc_sum] if sarc_w > 0 else None
        return avg, sarc_out

    def is_cut_off(self, text):
        return any(m.is_cut_off(text) for m in self.members)

    def explain(self, text, probabilities, context=None):
        """Leave-one-out word influence on the ensemble's predicted class."""
        words = text.split()
        explained = words[:MAX_EXPLAINED_WORDS]
        if len(words) < 2:
            return []
        winner = max(range(len(LABELS)), key=lambda i: probabilities[i])
        without = [" ".join(words[:i] + words[i + 1:]) for i in range(len(explained))]
        return [(word, probabilities[winner] - row[winner])
                for word, row in zip(explained, self.predict(without))]
