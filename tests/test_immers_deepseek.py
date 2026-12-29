"""DeepSeek transport tests use injected clients and synthetic responses only."""

import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx2 as httpx
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from shared.responses import parse_generated_response

adapter = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.immers_deepseek.model")


def response(content="<reasoning>Gather wood.</reasoning><action>DO</action>",
             model="deepseek-ai/DeepSeek-V4-Flash-0731", finish="stop"):
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, reasoning_content="Native thinking"),
                                 finish_reason=finish)],
        usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 20,
                                                  "total_tokens": 120}),
    )


class DeepSeekTests(unittest.TestCase):
    def test_request_and_response_keep_native_thinking_separate(self):
        client = Mock()
        client.chat.completions.create.return_value = response()
        model = adapter.ImmersDeepSeek(client=client, min_request_interval=0)
        result = model.generate([{"role": "user", "content": "Test"}], seed=1)
        self.assertEqual(client.chat.completions.create.call_args.kwargs["model"], adapter.MODEL_NAME)
        self.assertEqual(client.chat.completions.create.call_args.kwargs["reasoning_effort"], "low")
        self.assertEqual(client.chat.completions.create.call_args.kwargs["seed"], 1)
        self.assertEqual(result["thinking"], "Native thinking")
        self.assertEqual(parse_generated_response(result, enable_thinking=True)["predicted_action"], "DO")
        client.chat.completions.create.return_value = response(content=None, finish="length")
        result = model.generate([])
        parsed = parse_generated_response(result, enable_thinking=True)
        self.assertFalse(parsed["valid"])
        self.assertIsNone(parsed["predicted_action"])

    def test_owned_client_uses_token_file_and_closes_once(self):
        with tempfile.TemporaryDirectory() as directory:
            token = Path(directory) / "token.txt"
            token.write_text("fixture-token")
            with patch.object(adapter, "OpenAI") as factory:
                model = adapter.ImmersDeepSeek(token_path=token)
                self.assertEqual(factory.call_args.kwargs["base_url"], adapter.BASE_URL)
                self.assertEqual(factory.call_args.kwargs["max_retries"], 0)
                model.close()
                model.close()
                factory.return_value.close.assert_called_once()
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    model.generate([])

    def test_wrong_model_is_rejected_and_retried_without_returning_its_action(self):
        client = Mock()
        model = adapter.ImmersDeepSeek(client=client, min_request_interval=0)
        client.chat.completions.create.side_effect = [response(model="other-teacher-model"), response()]
        now = [0.0]
        with (patch.object(adapter.time, "monotonic", side_effect=lambda: now[0]),
              patch.object(adapter.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds))):
            result = model.generate([])
        self.assertEqual(now[0], 300)
        self.assertEqual(result["thinking"], "Native thinking")
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_long_quota_wait_retries_the_identical_request_after_the_full_delay(self):
        client = Mock()
        model = adapter.ImmersDeepSeek(client=client, min_request_interval=0)
        rejection = httpx.Response(429, headers={"retry-after": "977"},
                                   request=httpx.Request("POST", adapter.BASE_URL))
        client.chat.completions.create.side_effect = [
            RateLimitError("Rate limit exceeded", response=rejection, body={}), response(),
        ]
        now, sleeps = [0.0], []
        def sleep(seconds):
            sleeps.append(seconds)
            now[0] += seconds
        with (patch.object(adapter.time, "monotonic", side_effect=lambda: now[0]),
              patch.object(adapter.time, "sleep", side_effect=sleep)):
            result = model.generate([{"role": "user", "content": "Same state"}], seed=123)
        self.assertEqual(sum(sleeps), 977)
        self.assertLessEqual(max(sleeps), 30)
        self.assertEqual(client.chat.completions.create.call_count, 2)
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(calls[0].kwargs, calls[1].kwargs)
        self.assertEqual(result["finish_reason"], "stop")

    def test_repeated_explicit_waits_and_503_are_honored_beyond_fallback_retry_limit(self):
        client = Mock()
        model = adapter.ImmersDeepSeek(client=client, min_request_interval=0, rate_limit_retries=0)
        rejection = httpx.Response(503, headers={"retry-after": "2"},
                                   request=httpx.Request("POST", adapter.BASE_URL))
        error = InternalServerError("Wait", response=rejection, body={})
        client.chat.completions.create.side_effect = [error, error, error, response()]
        now = [0.0]
        with (patch.object(adapter.time, "monotonic", side_effect=lambda: now[0]),
              patch.object(adapter.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds))):
            model.generate([])
        self.assertEqual(now[0], 6)
        self.assertEqual(client.chat.completions.create.call_count, 4)

    def test_cooldown_can_be_interrupted_without_sending_another_request(self):
        client = Mock()
        model = adapter.ImmersDeepSeek(client=client, min_request_interval=0)
        rejection = httpx.Response(429, headers={"retry-after": "187"},
                                   request=httpx.Request("POST", adapter.BASE_URL))
        client.chat.completions.create.side_effect = RateLimitError("Wait", response=rejection, body={})
        with patch.object(adapter.time, "sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                model.generate([])
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_rate_limit_without_retry_after_continues_with_five_minute_retries(self):
        client = Mock()
        model = adapter.ImmersDeepSeek(client=client, min_request_interval=0, rate_limit_retries=2)
        rejection = httpx.Response(429, request=httpx.Request("POST", adapter.BASE_URL))
        error = RateLimitError("Wait", response=rejection, body={})
        client.chat.completions.create.side_effect = [error] * 4 + [response()]
        now = [0.0]
        with (patch.object(adapter.time, "monotonic", side_effect=lambda: now[0]),
              patch.object(adapter.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds))):
            model.generate([])
        self.assertEqual(client.chat.completions.create.call_count, 5)
        self.assertEqual(now[0], 720)

    def test_timeouts_connection_failures_and_unknown_errors_retry_the_same_payload(self):
        request = httpx.Request("POST", adapter.BASE_URL)
        for error in (APITimeoutError(request=request), APIConnectionError(request=request),
                      RuntimeError("Unexpected transport failure"), ValueError("Invalid JSON")):
            with self.subTest(error=type(error).__name__):
                client = Mock()
                client.chat.completions.create.side_effect = [error, error, response()]
                model = adapter.ImmersDeepSeek(client=client, min_request_interval=0)
                now, sleeps = [0.0], []
                def sleep(seconds):
                    sleeps.append(seconds)
                    now[0] += seconds
                with (patch.object(adapter.time, "monotonic", side_effect=lambda: now[0]),
                      patch.object(adapter.time, "sleep", side_effect=sleep)):
                    result = model.generate([{"role": "user", "content": "Unchanged state"}], seed=57)
                self.assertEqual(sum(sleeps), 600)
                self.assertLessEqual(max(sleeps), 30)
                calls = client.chat.completions.create.call_args_list
                self.assertEqual(len(calls), 3)
                self.assertTrue(all(c.kwargs == calls[0].kwargs for c in calls))
                self.assertEqual(result["finish_reason"], "stop")

    def test_unknown_error_cooldown_is_interruptible(self):
        client = Mock()
        client.chat.completions.create.side_effect = RuntimeError("Unexpected failure")
        model = adapter.ImmersDeepSeek(client=client, min_request_interval=0)
        with patch.object(adapter.time, "sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                model.generate([])
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_server_delay_takes_priority_for_other_http_errors(self):
        client = Mock()
        rejection = httpx.Response(500, headers={"retry-after": "17"},
                                   request=httpx.Request("POST", adapter.BASE_URL))
        client.chat.completions.create.side_effect = [
            InternalServerError("Wait", response=rejection, body={}), response(),
        ]
        model = adapter.ImmersDeepSeek(client=client, min_request_interval=0)
        now = [0.0]
        with (patch.object(adapter.time, "monotonic", side_effect=lambda: now[0]),
              patch.object(adapter.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds))):
            model.generate([])
        self.assertEqual(now[0], 17)

    def test_malformed_api_envelope_is_retried(self):
        client = Mock()
        malformed = response()
        malformed.choices = []
        client.chat.completions.create.side_effect = [malformed, response()]
        model = adapter.ImmersDeepSeek(client=client, min_request_interval=0)
        now = [0.0]
        with (patch.object(adapter.time, "monotonic", side_effect=lambda: now[0]),
              patch.object(adapter.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds))):
            model.generate([])
        self.assertEqual(now[0], 300)



if __name__ == "__main__":
    unittest.main()
