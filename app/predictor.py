"""Loads the fine-tuned model and runs it. No predictions are stored or hard-coded."""
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["negative", "neutral", "positive"]
REQUIRED_FILES = ("config.json", "model.safetensors", "tokenizer.json", "results.json",
                  "preprocessing.py")
MAX_EXPLAINED_WORDS = 80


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
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder)
        self.model.to(self.device).eval()
        found = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        if found != LABELS:
            raise ModelError(f"Expected the classes {LABELS}, but this model has {found}.")

    @torch.inference_mode()
    def predict(self, texts, batch_size=16, on_progress=None):
        """Class probabilities for cleaned texts, one row per text, in LABELS order."""
        rows = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start + batch_size], truncation=True,
                                   max_length=self.max_length, padding=True,
                                   return_tensors="pt").to(self.device)
            rows += self.model(**batch).logits.float().softmax(-1).cpu().tolist()
            if on_progress:
                on_progress(len(rows) / len(texts))
        return rows

    def is_cut_off(self, text):
        """True if the comment is longer than the model can read."""
        return len(self.tokenizer(text)["input_ids"]) > self.max_length

    def explain(self, text, probabilities):
        """Influence of each word on the predicted class.

        Each word is removed in turn and the model is run again. A positive value means the
        predicted class became less likely without that word, so the word supported it.
        """
        words = text.split()
        explained = words[:MAX_EXPLAINED_WORDS]
        if len(words) < 2:
            return []
        winner = max(range(len(LABELS)), key=lambda i: probabilities[i])
        without = [" ".join(words[:i] + words[i + 1:]) for i in range(len(explained))]
        return [(word, probabilities[winner] - row[winner])
                for word, row in zip(explained, self.predict(without))]
