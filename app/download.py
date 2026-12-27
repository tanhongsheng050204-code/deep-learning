"""Fetches the trained model from Hugging Face when the app is hosted online."""
from huggingface_hub import snapshot_download

from predictor import REQUIRED_FILES, SARCASM_HEAD_FILE, ModelError

FILES = [*REQUIRED_FILES, "tokenizer_config.json", "test_results.json", SARCASM_HEAD_FILE]


def download_model(repo, folder, token=None):
    try:
        snapshot_download(repo, local_dir=folder, allow_patterns=FILES, token=token or None)
    except (OSError, ValueError, RuntimeError) as error:  # not found, no access, no connection, bad name
        raise ModelError(f"The model could not be downloaded from Hugging Face ({repo}). Check that "
                         "MODEL_REPO is correct and that the model is public, then restart the app. "
                         f"[{type(error).__name__}]") from error
