"""Unit tests for SentimentModel validation, prediction, and explanation logic."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import predictor
from predictor import LABELS, MAX_EXPLAINED_WORDS, ModelError, SentimentModel

APP_PREPROCESSING = Path(predictor.__file__).with_name("preprocessing.py")


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, texts, truncation=True, max_length=128, padding=True, return_tensors=None):
        if isinstance(texts, str):
            return {"input_ids": list(range(len(texts.split())))}
        return FakeBatch({"texts": texts})


class FakeModel:
    def __init__(self, id2label=None):
        labels = id2label or {i: label for i, label in enumerate(LABELS)}
        self.config = SimpleNamespace(id2label=labels, num_labels=len(labels))
        self.device = "cpu"

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def __call__(self, texts, output_hidden_states=False):
        # Assign higher positive logit when "bagus" is present, negative when "teruk" is present.
        rows, hidden = [], []
        for text in texts:
            words = text.lower().split()
            if "bagus" in words:
                rows.append([-1.0, 0.0, 2.0])
            elif "teruk" in words:
                rows.append([2.0, 0.0, -1.0])
            else:
                rows.append([0.0, 1.0, 0.0])
            sarc_signal = 1.0 if "wah" in words else -1.0
            hidden.append([[sarc_signal, 0.0, 0.0, 0.0]])
        out = SimpleNamespace(logits=torch.tensor(rows, dtype=torch.float32, device=self.device))
        if output_hidden_states:
            out.hidden_states = (torch.tensor(hidden, dtype=torch.float32, device=self.device),)
        return out


def make_model_dir(tmp_path, *, max_length=128, preprocessing_text=None, with_test_results=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "results.json").write_text(
        json.dumps({"config": {"name": "tweet_model", "model": "fake", "max_length": max_length},
                    "best_epoch": 2, "history": []}),
        encoding="utf-8",
    )
    text = (APP_PREPROCESSING.read_text(encoding="utf-8")
            if preprocessing_text is None else preprocessing_text)
    (tmp_path / "preprocessing.py").write_text(text, encoding="utf-8")
    if with_test_results:
        (tmp_path / "test_results.json").write_text(
            json.dumps({"accuracy": 0.70, "macro_f1": 0.70}), encoding="utf-8"
        )
    return tmp_path


def patch_transformers(monkeypatch, id2label=None):
    monkeypatch.setattr(predictor.AutoTokenizer, "from_pretrained",
                        lambda folder: FakeTokenizer())
    monkeypatch.setattr(predictor.AutoModelForSequenceClassification, "from_pretrained",
                        lambda folder: FakeModel(id2label=id2label))


def test_missing_required_files_raises_model_error(tmp_path):
    with pytest.raises(ModelError, match="Missing from"):
        SentimentModel(tmp_path)


def test_mismatched_preprocessing_raises_model_error(tmp_path):
    make_model_dir(tmp_path, preprocessing_text="def clean_text(x): return x\n")
    with pytest.raises(ModelError, match="different preprocessing.py"):
        SentimentModel(tmp_path)


def test_unexpected_label_order_raises_model_error(tmp_path, monkeypatch):
    make_model_dir(tmp_path)
    patch_transformers(monkeypatch, id2label={0: "pos", 1: "neu", 2: "neg"})
    with pytest.raises(ModelError, match="Expected the classes"):
        SentimentModel(tmp_path)


def test_loads_optional_test_results(tmp_path, monkeypatch):
    patch_transformers(monkeypatch)
    no_test = make_model_dir(tmp_path / "no_test")
    (tmp_path / "with_test").mkdir()
    with_test = make_model_dir(tmp_path / "with_test", with_test_results=True)

    assert SentimentModel(no_test).test_results is None
    assert SentimentModel(with_test).test_results == {"accuracy": 0.70, "macro_f1": 0.70}


def test_predict_batches_and_reports_progress(tmp_path, monkeypatch):
    make_model_dir(tmp_path)
    patch_transformers(monkeypatch)
    model = SentimentModel(tmp_path)

    progress = []
    probs = model.predict(["teruk sekali", "biasa sahaja", "bagus betul"],
                          batch_size=2, on_progress=progress.append)
    assert len(probs) == 3
    assert all(pytest.approx(sum(row), abs=1e-5) == 1.0 for row in probs)
    assert probs[0][0] > probs[0][2]  # negative
    assert probs[1][1] > probs[1][0]  # neutral
    assert probs[2][2] > probs[2][0]  # positive
    assert progress == [pytest.approx(2 / 3), pytest.approx(1.0)]


def test_is_cut_off_checks_max_length(tmp_path, monkeypatch):
    make_model_dir(tmp_path, max_length=4)
    patch_transformers(monkeypatch)
    model = SentimentModel(tmp_path)

    assert not model.is_cut_off("one two three four")
    assert model.is_cut_off("one two three four five")


def test_explain_handles_single_word_multi_word_and_word_cap(tmp_path, monkeypatch):
    make_model_dir(tmp_path)
    patch_transformers(monkeypatch)
    model = SentimentModel(tmp_path)

    probs = model.predict(["bagus"])[0]
    assert model.explain("bagus", probs) == []

    probs = model.predict(["sangat bagus"])[0]
    influence = dict(model.explain("sangat bagus", probs))
    assert influence["bagus"] > influence["sangat"]

    long_text = " ".join(["kata"] * (MAX_EXPLAINED_WORDS + 15))
    long_probs = model.predict([long_text])[0]
    assert len(model.explain(long_text, long_probs)) == MAX_EXPLAINED_WORDS


def test_temperature_scaling_softens_probabilities_and_rejects_invalid(tmp_path, monkeypatch):
    patch_transformers(monkeypatch)
    base_dir = make_model_dir(tmp_path / "base")
    cal_dir = make_model_dir(tmp_path / "cal")
    res = json.loads((cal_dir / "results.json").read_text(encoding="utf-8"))
    res["temperature"] = 2.0
    (cal_dir / "results.json").write_text(json.dumps(res), encoding="utf-8")

    raw_prob = SentimentModel(base_dir).predict(["bagus"])[0][2]
    cal_prob = SentimentModel(cal_dir).predict(["bagus"])[0][2]
    assert cal_prob < raw_prob  # higher temperature reduces overconfidence

    bad_dir = make_model_dir(tmp_path / "bad")
    res["temperature"] = 0.0
    (bad_dir / "results.json").write_text(json.dumps(res), encoding="utf-8")
    with pytest.raises(ModelError, match="Invalid calibration temperature"):
        SentimentModel(bad_dir)


def test_predict_with_sarcasm_optional_head(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    patch_transformers(monkeypatch)
    no_head = make_model_dir(tmp_path / "no_head")
    m_plain = SentimentModel(no_head)
    assert not m_plain.has_sarcasm_head
    probs, sarc = m_plain.predict_with_sarcasm(["wah bagus"])
    assert len(probs) == 1 and sarc is None

    with_head = make_model_dir(tmp_path / "with_head")
    save_file(
        {
            "weight": torch.tensor([[-2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),
            "bias": torch.tensor([0.0, 0.0]),
        },
        str(with_head / "sarcasm_head.safetensors"),
    )
    m_sarc = SentimentModel(with_head)
    assert m_sarc.has_sarcasm_head
    probs, sarc = m_sarc.predict_with_sarcasm(["wah bagus", "terima kasih"])
    assert len(probs) == 2 and len(sarc) == 2
    assert sarc[0] > 0.8  # "wah" triggers sarcastic feature
    assert sarc[1] < 0.2  # non-sarcastic


def test_optional_post_context_formatting_and_explain(tmp_path, monkeypatch):
    patch_transformers(monkeypatch)
    no_ctx = make_model_dir(tmp_path / "no_ctx")
    m_plain = SentimentModel(no_ctx)
    assert not m_plain.supports_context
    assert m_plain.format_with_context("bagus betul", context="Banjir Taiping") == "bagus betul"

    ctx_dir = make_model_dir(tmp_path / "with_ctx")
    res = json.loads((ctx_dir / "results.json").read_text(encoding="utf-8"))
    res["config"]["supports_context"] = True
    (ctx_dir / "results.json").write_text(json.dumps(res), encoding="utf-8")
    m_ctx = SentimentModel(ctx_dir)
    assert m_ctx.supports_context
    assert m_ctx.format_with_context("bagus betul", context="") == "bagus betul"
    formatted = m_ctx.format_with_context(
        "bagus betul", context="Banjir Taiping #fyp #viral Publish: 10/09/22"
    )
    assert formatted == "Post: Banjir Taiping </s> Comment: bagus betul"
    probs = m_ctx.predict([formatted])[0]
    influence = dict(m_ctx.explain("sangat bagus", probs, context="Banjir Taiping"))
    assert set(influence) == {"sangat", "bagus"}


def test_ensemble_sentiment_model_averages_probs_sarcasm_and_explains(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from predictor import EnsembleSentimentModel

    patch_transformers(monkeypatch)
    m1 = make_model_dir(tmp_path / "m1")
    m2 = make_model_dir(tmp_path / "m2")
    res2 = json.loads((m2 / "results.json").read_text(encoding="utf-8"))
    res2["temperature"] = 2.0
    (m2 / "results.json").write_text(json.dumps(res2), encoding="utf-8")
    for d in (m1, m2):
        save_file(
            {
                "weight": torch.tensor([[-2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),
                "bias": torch.tensor([0.0, 0.0]),
            },
            str(d / "sarcasm_head.safetensors"),
        )

    p1 = SentimentModel(m1).predict(["wah bagus"])[0]
    p2 = SentimentModel(m2).predict(["wah bagus"])[0]
    ens = EnsembleSentimentModel([m1, m2])
    assert ens.is_ensemble and ens.has_sarcasm_head
    probs, sarc = ens.predict_with_sarcasm(["wah bagus"])
    assert probs[0] == pytest.approx([(a + b) / 2 for a, b in zip(p1, p2)], abs=1e-5)
    assert sarc[0] > 0.8
    influence = dict(ens.explain("wah bagus", probs[0]))
    assert set(influence) == {"wah", "bagus"}
