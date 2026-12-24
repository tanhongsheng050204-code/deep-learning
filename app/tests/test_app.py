"""Runs the real app with the real model. Skipped until a model is in place."""
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", APP.parent.parent / "model"))
needs_model = pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").exists(),
                                 reason="no trained model yet")


def check(comment):
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    app.text_area(key="comment").set_value(comment)
    submit = next(b for b in app.button if b.label == "Check sentiment")
    app = submit.click().run()
    assert not app.exception
    return app


@needs_model
@pytest.mark.parametrize("comment", [
    "Terima kasih abang bomba, cepat sampai tolong kami",                       # normal
    "Wah bagus sgt la, br je siap dh berlubang \U0001F602 <b>next time</b> buat betul2",  # challenging
])
def test_valid_comment_gets_probabilities(comment):
    result = check(comment).session_state["result"]
    assert sum(result["probabilities"]) == pytest.approx(1, abs=1e-4)
    assert len(result["influence"]) > 1


@needs_model
def test_long_comment_is_flagged():
    assert check("banjir teruk sangat " * 90).session_state["result"]["cut_off"]


@needs_model
@pytest.mark.parametrize("comment", ["", "\U0001F600", "\u6d2a\u6c34\u5f88\u4e25\u91cd"])  # invalid
def test_invalid_comment_gets_a_message_not_a_prediction(comment):
    app = check(comment)
    assert app.error and app.session_state["result"] is None


def test_missing_model_is_explained(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception and "no usable model" in app.error[0].value
