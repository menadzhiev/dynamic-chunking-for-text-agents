"""Resolve public token identifiers to private local files; never expose key contents."""

import re
from pathlib import Path

TOKEN_DIR = Path(__file__).resolve().parents[2] / "tokens"
DEFAULT_TOKEN_ID = "11"
PROVIDERS = ("immers_cloud", "hugging_face")


def validate_provider(provider):
    if provider not in PROVIDERS:
        raise ValueError(f"Provider must be one of: {', '.join(PROVIDERS)}.")
    return provider


def normalize_token_id(value):
    if type(value) is int:
        value = str(value)
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]+", value):
        raise ValueError("Token ij must be a numeric identifier such as '11', '12' or '21'.")
    return value


def token_path(token_id, *, directory=TOKEN_DIR, provider="immers_cloud"):
    return Path(directory) / f"{validate_provider(provider)}_{normalize_token_id(token_id)}.txt"


def resolve_selection(*, token_id=None, token_file=None, provider="immers_cloud"):
    validate_provider(provider)
    if token_id is not None:
        token_id = normalize_token_id(token_id)
        expected = token_path(token_id, provider=provider)
        if token_file is None:
            return token_id, expected
        path = Path(token_file).expanduser()
        if path.name != expected.name:
            raise ValueError("The token file name does not match the selected ij identifier.")
        return token_id, path
    if token_file is None:
        return DEFAULT_TOKEN_ID, token_path(DEFAULT_TOKEN_ID, provider=provider)
    path = Path(token_file).expanduser()
    match = re.fullmatch(rf"{provider}_([1-9][0-9]+)\.txt", path.name)
    return (match.group(1) if match else None), path


def validate_token_file(path):
    """Fail before collection starts if a local key file is missing, empty or whitespace-only."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Create the token file and insert its API key: {path}")
    if not path.read_text(encoding="utf-8").strip():
        raise ValueError(f"Insert the API key into the empty token file: {path}")
    return path
