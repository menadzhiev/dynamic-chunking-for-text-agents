"""Hugging Face adapter; preserve the frozen immers.cloud adapter unchanged."""

import math
import time
from datetime import datetime, timedelta, timezone
from importlib import import_module

from openai import APIStatusError, OpenAI, RateLimitError

connection = import_module("tasks.01_zero_shot.prod.trajectory_collection.hugging_face")
retry_policy = import_module("tasks.01_zero_shot.prod.trajectory_collection.immers_cloud")
BASE_URL = connection.BASE_URL
TOKEN_PATH = connection.DEFAULT_TOKEN_PATH
MODEL_NAME = connection.MODEL_NAME
API_MODEL_NAME = connection.API_MODEL_NAME
RESPONSE_MODEL_NAMES = {MODEL_NAME, "deepseek-ai/deepseek-v4-flash-0731", API_MODEL_NAME.lower()}


class HuggingFaceDeepSeek:
    def __init__(self, *, token_path=None, client=None, min_request_interval=3.0,
                 rate_limit_retries=2, timeout=180.0, error_retry_delay=300.0):
        if not math.isfinite(min_request_interval) or min_request_interval < 0:
            raise ValueError("min_request_interval must be finite and nonnegative.")
        if type(rate_limit_retries) is not int or rate_limit_retries < 0:
            raise ValueError("rate_limit_retries must be a nonnegative integer.")
        if not math.isfinite(error_retry_delay) or error_retry_delay <= 0:
            raise ValueError("error_retry_delay must be finite and positive.")
        self.name = MODEL_NAME
        self.metadata = {"provider": "hugging_face", "inference_provider": "deepinfra",
                         "api_model": API_MODEL_NAME, "segmentation_unit": "token", "training": None}
        self._closed = False
        self._owns_client = client is None
        self._interval = min_request_interval
        self._retries = rate_limit_retries
        self._error_retry_delay = error_retry_delay
        self._next_request_at = 0.0
        self._cooldown = False
        if client is None:
            token = connection.load_token(TOKEN_PATH if token_path is None else token_path)
            client = OpenAI(api_key=token, base_url=BASE_URL, timeout=timeout, max_retries=0)
        self._client = client

    def generate(self, messages, *, max_tokens=8192, reasoning_effort="low", temperature=0.6,
                 top_p=0.95, seed=0, enable_thinking=True):
        if self._closed:
            raise RuntimeError("The model is closed. Create a new HuggingFaceDeepSeek instance.")
        if not enable_thinking:
            raise ValueError("This connection requires enable_thinking=True.")
        if reasoning_effort not in {"low", "high", "max"}:
            raise ValueError("DeepSeek reasoning_effort must be low, high, or max.")
        fallback_retries = 0
        while True:
            while (delay := self._next_request_at - time.monotonic()) > 0:
                if self._cooldown:
                    print(f"Server cooldown: {math.ceil(delay)} seconds remaining.", flush=True)
                time.sleep(min(delay, 30.0))
            self._cooldown = False
            self._next_request_at = time.monotonic() + self._interval
            try:
                answer = self._client.chat.completions.create(
                    model=API_MODEL_NAME, messages=messages, max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort, temperature=temperature, top_p=top_p, seed=seed,
                )
                return self._parse_answer(answer)
            except Exception as exc:
                # Keep the world unchanged until a complete response is available.
                # KeyboardInterrupt and SystemExit deliberately bypass recovery.
                server_delay = retry_policy.server_retry_delay(exc) if isinstance(exc, APIStatusError) else None
                delay = server_delay
                if delay is None:
                    delay = self._error_retry_delay
                if (isinstance(exc, RateLimitError)
                        and server_delay is None
                        and fallback_retries < self._retries):
                    fallback_retries += 1
                    delay = retry_policy.retry_delay(exc)
                self._next_request_at = max(self._next_request_at, time.monotonic() + delay)
                self._cooldown = True
                retry_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
                status = f" HTTP {exc.status_code}" if isinstance(exc, APIStatusError) else ""
                print(f"Hugging Face (DeepInfra) {type(exc).__name__}{status}: {exc}. "
                      f"Waiting at least {delay:.1f} seconds "
                      f"until {retry_at.isoformat()}; then retrying the same decision.", flush=True)

    @staticmethod
    def _parse_answer(answer):
        if answer.model.lower() not in RESPONSE_MODEL_NAMES:
            raise ValueError(f"The server returned an unexpected model: {answer.model}")
        message = answer.choices[0].message
        content = message.content or ""
        thinking = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
        if not isinstance(content, str) or (thinking is not None and not isinstance(thinking, str)):
            raise ValueError("The model returned a non-text response.")
        return {
            "response": content, "thinking": thinking,
            "usage": answer.usage.model_dump() if answer.usage is not None else None,
            "finish_reason": answer.choices[0].finish_reason,
        }

    def close(self):
        if not self._closed and self._owns_client:
            self._client.close()
        self._closed = True
