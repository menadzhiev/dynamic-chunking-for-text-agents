"""Shared connection settings and token loading for immers.cloud model adapters."""

import math
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

BASE_URL = "https://chat.immers.cloud/v1/endpoints/generate/"
TOKEN_DIR = Path(__file__).resolve().parents[2] / "tokens"
DEFAULT_TOKEN_PATH = TOKEN_DIR / "immers_cloud_11.txt"


def load_token(token_path=None):
    path = DEFAULT_TOKEN_PATH if token_path is None else Path(token_path).expanduser()
    try:
        token = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Create the immers.cloud API token file: {path}") from exc
    if not token:
        raise ValueError(f"Enter the immers.cloud API token in: {path}")
    return token


def server_retry_delay(error):
    """Return an explicit server delay, or None when no valid Retry-After is present."""
    value = error.response.headers.get("retry-after")
    if value is not None:
        try:
            delay = float(value)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return None
        if math.isfinite(delay):
            return max(0.0, delay)
    return None


def retry_delay(error):
    """Use a minute as the fallback only when the server provided no valid delay."""
    delay = server_retry_delay(error)
    return 60.0 if delay is None else delay
