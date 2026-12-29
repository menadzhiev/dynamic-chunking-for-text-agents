"""Test-only model replies and an in-memory API endpoint; no network or weights."""

import json
from importlib import import_module

import httpx2
from openai import DefaultHttpx2Client, OpenAI

model_module = import_module("tasks.01_zero_shot.prod.trajectory_collection.immers_deepseek.model")
DEFAULT_BASE_URL = model_module.BASE_URL
DEFAULT_MODEL = model_module.MODEL_NAME


class ScriptedModel:
    name = "scripted-test"

    def __init__(self, actions=None):
        self.actions = iter(actions or ["NOOP"])
        self.messages = []

    def generate(self, messages, **kwargs):
        self.messages.append(messages)
        action = next(self.actions, "NOOP")
        return {
            "response": f"<reasoning>Test decision.</reasoning><action>{action}</action>",
            "thinking": None,
        }

    def close(self):
        pass


class ApiFixture:
    def __init__(self, actions=None, *, mode="normal"):
        self.actions = iter(actions or ["LEFT"])
        self.mode = mode
        self.requests = []
        self.chat_bodies = []

    def __call__(self, request):
        self.requests.append(request)
        if request.headers.get("authorization") != "Bearer fixture-secret-not-for-real-use":
            return httpx2.Response(401, request=request, json={"error": "unauthorized"})
        if request.url.path == "/v1/endpoints/generate/chat/completions":
            body = json.loads(request.content)
            self.chat_bodies.append(body)
            if self.mode == "unavailable":
                return httpx2.Response(502, request=request, json={"error": "model stopped"})
            action = next(self.actions, "LEFT")
            content = f"<reasoning>Test decision.</reasoning><action>{action}</action>"
            thinking = "Consider <action>DO</action>, then decide."
            if self.mode == "incomplete":
                content, thinking = None, "<reasoning>Not final.</reasoning><action>DO</action>"
            elif self.mode == "repair":
                content = content.removesuffix("</action>") + ">"
            elif self.mode == "reasoning_typo":
                content = content.replace("</reasoning>", "</reason>")
            elif self.mode == "action_mismatch":
                content = "<reasoning>Face the stone on the right.\nNext action: RIGHT</reasoning><action>UP</action>"
            result = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "wrong-model" if self.mode == "wrong_model" else DEFAULT_MODEL,
                "usage": {
                    "prompt_tokens": 123,
                    "completion_tokens": 17,
                    "total_tokens": 140,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens_details": {"reasoning_tokens": 4},
                },
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content, "reasoning": thinking},
                        "finish_reason": "length" if self.mode == "incomplete" else "stop",
                    }
                ],
            }
        else:
            raise AssertionError(f"Unexpected endpoint: {request.url.path}")
        return httpx2.Response(200, request=request, json=result)

    def client(self):
        return OpenAI(
            base_url=DEFAULT_BASE_URL,
            api_key="unused",
            max_retries=0,
            default_headers={"Authorization": "Bearer fixture-secret-not-for-real-use"},
            http_client=DefaultHttpx2Client(
                transport=httpx2.MockTransport(self), follow_redirects=False
            ),
        )
