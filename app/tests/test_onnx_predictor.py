"""Unit tests for the zero-Torch ONNX INT8 5-state ensemble backend."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import onnx_predictor
from onnx_predictor import LABELS, OnnxEnsembleModel, OnnxModelError, marginalize_5to3


class FakeEncoding:
    def __init__(self, text):
        self.ids = list(range(len(text.split()) + 2))
        self.attention_mask = [1] * len(self.ids)


class FakeTokenizer:
    def enable_truncation(self, max_length=192):
        self.max_length = max_length

    def no_truncation(self):
        pass

    def enable_padding(self, pad_id=1, pad_token="<pad>"):
        pass

    def encode(self, text):
        return FakeEncoding(text)

    def encode_batch(self, texts):
        max_len = max(len(t.split()) + 2 for t in texts)
        out = []
        for t in texts:
            e = FakeEncoding(t)
            pad = max_len - len(e.ids)
            e.ids = e.ids + [1] * pad
            e.attention_mask = e.attention_mask + [0] * pad
            e._text = t
            out.append(e)
        self._last_texts = texts
        return out


class FakeSession:
    def __init__(self, tok_ref):
        self.tok_ref = tok_ref

    def run(self, _outputs, inputs):
        rows = []
        for text in self.tok_ref._last_texts:
            w = text.lower().split()
            if "wah" in w and "bagus" in w:
                rows.append([-1.0, -2.0, 0.5, 2.5, 0.5])  # Neg+Sarc high
            elif "bagus" in w:
                rows.append([-1.0, -0.5, 2.5, -2.0, -1.0])
            elif "teruk" in w:
                rows.append([2.5, -0.5, -1.0, -1.0, -2.0])
            else:
                rows.append([-0.5, 2.0, -0.5, -2.0, -2.0])
        return [np.array(rows, dtype=np.float32)]


def make_onnx_dir(tmp_path):
    manifest = {
        "max_length": 192,
        "supports_context": True,
        "models": {
            "xlmr_large_5s": {
                "backbone": "FacebookAI/xlm-roberta-large",
                "best_epoch": 3,
                "temperature": 1.2,
                "val_comment": [0.7126, 0.6971, 0.3754],
                "val_post": [0.744, 0.7278, 0.453],
                "test_comment": [0.6863, 0.6863, 0.4375],
                "test_post": [0.6998, 0.7002, 0.4305],
            },
            "bge_m3_5s": {
                "backbone": "BAAI/bge-m3",
                "best_epoch": 3,
                "temperature": 1.1,
                "val_comment": [0.7415, 0.7206, 0.4775],
                "val_post": [0.7548, 0.7362, 0.5027],
                "test_comment": [0.6679, 0.6668, 0.39],
                "test_post": [0.69, 0.6899, 0.4609],
            },
        },
        "ensemble_2model_val": {
            "comment_accuracy": 0.744, "comment_macro_f1": 0.7226,
            "post_accuracy": 0.7705, "post_macro_f1": 0.7542,
        },
        "ensemble_2model_test": {
            "accuracy": 0.6801, "macro_f1": 0.6784,
            "post_context_accuracy": 0.7034, "post_context_macro_f1": 0.7031,
            "post_context_sarcasm_f1": 0.4128,
        },
    }
    (tmp_path / "ensemble_results.json").write_text(json.dumps(manifest), encoding="utf-8")
    for tag in ("xlmr_large_5s", "bge_m3_5s"):
        d = tmp_path / tag
        d.mkdir()
        (d / "model_int8.onnx").write_bytes(b"fake")
        (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    return tmp_path


def test_marginalize_5to3_sums_sarcastic_states():
    p5 = np.array([[0.2, 0.1, 0.3, 0.25, 0.15]])
    p3 = marginalize_5to3(p5)
    assert p3[0, 0] == pytest.approx(0.45)
    assert p3[0, 1] == pytest.approx(0.10)
    assert p3[0, 2] == pytest.approx(0.45)


def test_missing_manifest_raises(tmp_path):
    with pytest.raises(OnnxModelError, match="Missing ensemble_results.json"):
        OnnxEnsembleModel(tmp_path)


def test_onnx_ensemble_predict_context_sarcasm_and_explain(tmp_path, monkeypatch):
    make_onnx_dir(tmp_path)
    toks = []

    def fake_from_file(_path):
        t = FakeTokenizer()
        toks.append(t)
        return t

    monkeypatch.setattr(onnx_predictor.Tokenizer, "from_file", staticmethod(fake_from_file))
    monkeypatch.setattr(onnx_predictor.ort, "SessionOptions", lambda: SimpleNamespace())
    idx = {"i": 0}

    def fake_session(_path, **_kw):
        t = toks[idx["i"]] if idx["i"] < len(toks) else FakeTokenizer()
        idx["i"] += 1
        return FakeSession(t)

    # Tokenizer is loaded after Session in __init__, so wrap via a shared holder
    holder = []

    def fake_sess_deferred(_path, **_kw):
        s = SimpleNamespace()
        holder.append(s)
        return s

    def fake_tok_attach(_path):
        t = FakeTokenizer()
        s = holder[len(toks)]
        s.run = FakeSession(t).run
        toks.append(t)
        return t

    monkeypatch.setattr(onnx_predictor.ort, "InferenceSession", fake_sess_deferred)
    monkeypatch.setattr(onnx_predictor.Tokenizer, "from_file", staticmethod(fake_tok_attach))

    model = OnnxEnsembleModel(tmp_path)
    assert model.supports_context and model.has_sarcasm_head
    assert model.format_with_context("bagus", context="Banjir #fyp Publish: 10/09") == "Post: Banjir </s> Comment: bagus"

    probs, sarc = model.predict_with_sarcasm(["teruk sekali", "biasa", "bagus betul", "wah bagus"])
    assert len(probs) == 4 and len(sarc) == 4
    assert probs[0][0] > probs[0][2]  # negative
    assert probs[1][1] > probs[1][0]  # neutral
    assert probs[2][2] > probs[2][0]  # positive
    assert sarc[3] > 0.5 and sarc[2] < 0.3  # sarcasm detected on "wah bagus"

    influence = dict(model.explain("sangat bagus", probs[2], context="Banjir"))
    assert set(influence) == {"sangat", "bagus"}
    assert influence["bagus"] > influence["sangat"]

    # Also verify single-member Streamlit Cloud low-RAM mode (bge_m3_5s only)
    holder.clear()
    toks.clear()
    single = OnnxEnsembleModel(tmp_path, model_tags=("bge_m3_5s",))
    assert single.active_tags == ("bge_m3_5s",)
    assert len(single.members) == 1
    assert single.results["val_post_accuracy"] == pytest.approx(0.7548)
    assert single.test_results["post_context_accuracy"] == pytest.approx(0.69)
