"""Zero-PyTorch ONNX INT8 5-state ensemble predictor (XLM-R-Large 560M + BGE-M3 568M).

Runs entirely on onnxruntime + tokenizers + numpy without importing torch/transformers,
saving ~600 MB RAM and running ~10x faster on CPU so a 1.13B-parameter 2-model ensemble
fits comfortably inside Streamlit Community Cloud.
"""
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from preprocessing import clean_text

LABELS = ["negative", "neutral", "positive"]
MAX_EXPLAINED_WORDS = 45
ONNX_PATTERNS = [
    "ensemble_results.json",
    "preprocessing.py",
    "xlmr_large_5s/model_int8.onnx",
    "xlmr_large_5s/tokenizer.json",
    "bge_m3_5s/model_int8.onnx",
    "bge_m3_5s/tokenizer.json",
]
BOILERPLATE_TAGS = re.compile(
    r"#(?:fyp\S*|foryou\S*|fyou\S*|viral\S*|trending\S*|capcut\S*|tiktok\S*|masukberanda\S*|xyzbca\S*)",
    re.IGNORECASE,
)


class OnnxModelError(RuntimeError):
    """Raised when the ONNX INT8 ensemble cannot be downloaded or loaded."""


def marginalize_5to3(p5: np.ndarray) -> np.ndarray:
    """Marginalize 5-state probabilities (Neg, Neu, Pos, Neg+Sarc, Pos+Sarc) into 3 sentiment classes."""
    return np.column_stack([p5[:, 0] + p5[:, 3], p5[:, 1], p5[:, 2] + p5[:, 4]])


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float32) / float(temperature)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def download_onnx_ensemble(repo: str, folder: str, token=None):
    try:
        snapshot_download(repo, local_dir=folder, allow_patterns=ONNX_PATTERNS, token=token or None)
    except (OSError, ValueError, RuntimeError) as error:
        raise OnnxModelError(
            f"Could not download the ONNX INT8 ensemble from Hugging Face ({repo}). [{type(error).__name__}]"
        ) from error


class OnnxEnsembleModel:
    """Drop-in compatible interface with SentimentModel for the 1.13B 5-state ONNX INT8 ensemble."""

    def __init__(self, folder):
        folder = Path(folder)
        manifest_path = folder / "ensemble_results.json"
        if not manifest_path.is_file():
            raise OnnxModelError(f"Missing ensemble_results.json in {folder}")

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.max_length = int(self.manifest.get("max_length", 192))
        self.supports_context = bool(self.manifest.get("supports_context", True))
        self.sarcasm_threshold = 0.30  # calibrated threshold for 5-state P(Neg+Sarc) + P(Pos+Sarc)
        self.has_sarcasm_head = True

        va = self.manifest["ensemble_2model_val"]
        te = self.manifest["ensemble_2model_test"]
        temps = [float(m.get("temperature", 1.0)) for m in self.manifest["models"].values()]
        self.temperature = round(float(np.mean(temps)), 4)

        # Compatibility fields expected by app.py's About tab
        self.results = {
            "config": {
                "name": "5-state 1.13B ONNX INT8 Ensemble (XLM-R-Large + BGE-M3)",
                "model": "FacebookAI/xlm-roberta-large + BAAI/bge-m3 (ONNX INT8)",
                "max_length": self.max_length,
                "supports_context": True,
            },
            "best_epoch": 1,
            "history": [{
                "epoch": 1,
                "val_accuracy": va["post_accuracy"],
                "val_macro_f1": va["post_macro_f1"],
            }],
            "val_comment_accuracy": va["comment_accuracy"],
            "val_comment_macro_f1": va["comment_macro_f1"],
            "val_post_accuracy": va["post_accuracy"],
            "val_post_macro_f1": va["post_macro_f1"],
            "temperature": self.temperature,
            "sarcasm_threshold": self.sarcasm_threshold,
        }
        self.test_results = {
            "accuracy": te["post_context_accuracy"],
            "macro_f1": te["post_context_macro_f1"],
            "comment_accuracy": te["accuracy"],
            "comment_macro_f1": te["macro_f1"],
            "post_context_accuracy": te["post_context_accuracy"],
            "post_context_macro_f1": te["post_context_macro_f1"],
            "sarcasm_f1": te["post_context_sarcasm_f1"],
        }

        self.members = []
        for tag, meta in self.manifest["models"].items():
            mdir = folder / tag
            onnx_file = mdir / "model_int8.onnx"
            tok_file = mdir / "tokenizer.json"
            if not onnx_file.is_file() or not tok_file.is_file():
                raise OnnxModelError(f"Missing ONNX INT8 files for {tag} in {mdir}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.enable_mem_pattern = False
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            sess = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
            tok = Tokenizer.from_file(str(tok_file))
            tok.enable_truncation(max_length=self.max_length)
            tok.enable_padding(pad_id=1, pad_token="<pad>")
            self.members.append({
                "tag": tag,
                "temperature": float(meta.get("temperature", 1.0)),
                "session": sess,
                "tokenizer": tok,
            })

    def format_with_context(self, text, context=None):
        if not self.supports_context or not context or not str(context).strip():
            return text
        ctx = clean_text(str(context))
        ctx = re.sub(r"Publish:\s*\S+", " ", ctx, flags=re.IGNORECASE)
        ctx = BOILERPLATE_TAGS.sub(" ", ctx)
        ctx = " ".join(ctx.split())
        if not ctx:
            return text
        return f"Post: {ctx} </s> Comment: {text}"

    def _run_member(self, member, texts, batch_size=16):
        probs = []
        sess, tok, temp = member["session"], member["tokenizer"], member["temperature"]
        for start in range(0, len(texts), batch_size):
            encs = tok.encode_batch(texts[start:start + batch_size])
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            probs.append(_softmax(logits, temperature=temp))
        return np.vstack(probs)

    def predict_with_sarcasm(self, texts, batch_size=16, on_progress=None):
        """Return (sentiment_probs_3, sarcasm_probs) averaged across both 560M+ INT8 models."""
        n = len(texts)
        total = max(1, n * len(self.members))
        done = 0
        member_p5s = []
        for member in self.members:
            probs = []
            sess, tok, temp = member["session"], member["tokenizer"], member["temperature"]
            for start in range(0, n, batch_size):
                chunk = texts[start:start + batch_size]
                encs = tok.encode_batch(chunk)
                ids = np.array([e.ids for e in encs], dtype=np.int64)
                mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
                logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
                probs.append(_softmax(logits, temperature=temp))
                done += len(chunk)
                if on_progress:
                    on_progress(min(1.0, done / total))
            member_p5s.append(np.vstack(probs))
        p5 = np.mean(member_p5s, axis=0)
        p3 = marginalize_5to3(p5)
        sarc = p5[:, 3] + p5[:, 4]
        return p3.tolist(), sarc.tolist()

    def predict(self, texts, batch_size=16, on_progress=None):
        p3, _ = self.predict_with_sarcasm(texts, batch_size=batch_size, on_progress=on_progress)
        return p3

    def is_cut_off(self, text):
        tok = self.members[0]["tokenizer"]
        tok.no_truncation()
        n_tok = len(tok.encode(text).ids)
        tok.enable_truncation(max_length=self.max_length)
        return n_tok > self.max_length

    def explain(self, text, probabilities, context=None):
        """Fast leave-one-out word influence using the primary 560M INT8 member (~0.5-1s on CPU)."""
        words = text.split()
        explained = words[:MAX_EXPLAINED_WORDS]
        if len(words) < 2:
            return []
        winner = max(range(len(LABELS)), key=lambda i: probabilities[i])
        base_input = self.format_with_context(text, context=context)
        without = [
            self.format_with_context(" ".join(words[:i] + words[i + 1:]), context=context)
            for i in range(len(explained))
        ]
        p5_all = self._run_member(self.members[0], [base_input, *without], batch_size=16)
        p3_all = marginalize_5to3(p5_all)
        base_score = float(p3_all[0, winner])
        return [(word, base_score - float(p3_all[i + 1, winner])) for i, word in enumerate(explained)]
