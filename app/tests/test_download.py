"""The hosted app downloads its model. These tests do not use the internet."""
import pytest

import download
from predictor import REQUIRED_FILES, ModelError


def test_asks_for_every_file_the_app_needs(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(download, "snapshot_download", lambda repo, **options: calls.append((repo, options)))
    download.download_model("someone/model", tmp_path, token="")
    repo, options = calls[0]
    assert repo == "someone/model" and options["local_dir"] == tmp_path and options["token"] is None
    assert set(REQUIRED_FILES) <= set(options["allow_patterns"])


def test_failed_download_is_explained(monkeypatch, tmp_path):
    def fail(repo, **options):
        raise OSError("no connection")
    monkeypatch.setattr(download, "snapshot_download", fail)
    with pytest.raises(ModelError, match="MODEL_REPO"):
        download.download_model("someone/model", tmp_path)


def test_invalid_name_is_explained(tmp_path):  # rejected before any request is made
    with pytest.raises(ModelError, match="MODEL_REPO"):
        download.download_model("not a valid/name/here", tmp_path)
