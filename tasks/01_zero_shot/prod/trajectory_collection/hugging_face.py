"""Hugging Face Inference Providers routing and local credentials."""

from .token_registry import DEFAULT_TOKEN_ID, token_path, validate_token_file

BASE_URL = "https://router.huggingface.co/v1"
MODEL_NAME = "deepseek-v4-flash-0731"
API_MODEL_NAME = "deepseek-ai/DeepSeek-V4-Flash-0731:deepinfra"
DEFAULT_TOKEN_PATH = token_path(DEFAULT_TOKEN_ID, provider="hugging_face")


def load_token(path=None):
    path = validate_token_file(DEFAULT_TOKEN_PATH if path is None else path)
    return path.read_text(encoding="utf-8").strip()
