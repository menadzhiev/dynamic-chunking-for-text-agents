"""Collection request deadlines use fake API replies and millisecond test limits."""

import importlib
import signal
import time
import unittest
from unittest.mock import Mock, patch

import httpx2 as httpx
from openai import RateLimitError

from test_immers_deepseek import adapter, response

collection = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.collection")


class RequestDeadlineTests(unittest.TestCase):
    def model(self, client, **kwargs):
        return adapter.ImmersDeepSeek(client=client, min_request_interval=0, **kwargs)

    def test_fast_reply_preserves_request_payload_and_model_attributes(self):
        client = Mock()
        client.chat.completions.create.return_value = response()
        original = client.chat.completions.create
        model = self.model(client)
        guarded = collection.CollectionModel(model)
        messages = [{"role": "user", "content": "Same state"}]
        before = signal.getsignal(signal.SIGALRM)
        expected = model.generate(messages, seed=23)
        result = guarded.generate(messages, seed=23)
        self.assertEqual(result, expected)
        self.assertEqual(client.chat.completions.create.call_args_list[0].kwargs,
                         client.chat.completions.create.call_args_list[1].kwargs)
        self.assertIs(client.chat.completions.create, original)
        self.assertEqual(guarded.name, model.name)
        self.assertEqual(guarded.metadata, model.metadata)
        self.assertIs(signal.getsignal(signal.SIGALRM), before)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)

    def test_hf_namespace_alias_for_pinned_snapshot_is_accepted_without_retry(self):
        hf = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.hugging_face_deepseek")
        client = Mock()
        reply = response(model="deepseek/deepseek-v4-flash-0731")
        client.chat.completions.create.return_value = reply
        model = hf.HuggingFaceDeepSeek(client=client, min_request_interval=0)
        with self.assertRaisesRegex(ValueError, "unexpected model"):
            model._parse_answer(reply)  # Reproduce the unmodified frozen adapter's rejection.
        original = client.chat.completions.create
        result = collection.CollectionModel(model).generate([], seed=23)
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["thinking"], "Native thinking")
        original.assert_called_once()
        self.assertEqual(original.call_args.kwargs["model"], hf.API_MODEL_NAME)
        self.assertEqual(original.call_args.kwargs["seed"], 23)
        self.assertIs(client.chat.completions.create, original)

    def test_alias_normalization_does_not_accept_other_models_or_change_immers(self):
        from types import SimpleNamespace

        hf = SimpleNamespace(name=collection.MODEL_NAME, metadata={"provider": "hugging_face"})
        for name in ("deepseek/deepseek-v4-flash", "deepseek/deepseek-v4.1-flash",
                     "deepseek/deepseek-v4-flash-0731-other"):
            answer = response(model=name)
            self.assertEqual(collection.normalize_response_model(answer, hf).model, name)
        immers = SimpleNamespace(name=collection.MODEL_NAME, metadata={"provider": "immers.cloud"})
        alias = "deepseek/deepseek-v4-flash-0731"
        self.assertEqual(collection.normalize_response_model(response(model=alias), immers).model, alias)

    def test_slow_request_is_interrupted_without_retry_or_late_response(self):
        client, returned = Mock(), []
        def slow_request(**kwargs):
            time.sleep(1)
            returned.append(True)
            return response()
        client.chat.completions.create.side_effect = slow_request
        original = client.chat.completions.create
        guarded = collection.CollectionModel(self.model(client), request_timeout=0.03)
        started = time.monotonic()
        with self.assertRaises(collection.GenerationTimeout):
            guarded.generate([])
        self.assertLess(time.monotonic() - started, 0.8)
        self.assertEqual(returned, [])
        self.assertEqual(original.call_count, 1)
        self.assertIs(client.chat.completions.create, original)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
        client.chat.completions.create.side_effect = None
        client.chat.completions.create.return_value = response()
        self.assertEqual(guarded.generate([])["finish_reason"], "stop")

    def test_explicit_quota_cooldown_is_not_a_slow_generation(self):
        client = Mock()
        rejection = httpx.Response(429, headers={"retry-after": "0.08"},
                                   request=httpx.Request("POST", adapter.BASE_URL))
        client.chat.completions.create.side_effect = [
            RateLimitError("Wait", response=rejection, body={}), response(),
        ]
        guarded = collection.CollectionModel(self.model(client), request_timeout=0.03)
        self.assertEqual(guarded.generate([], seed=44)["finish_reason"], "stop")
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].kwargs, calls[1].kwargs)

    def test_unknown_error_recovery_wait_is_outside_request_deadline(self):
        client = Mock()
        client.chat.completions.create.side_effect = [RuntimeError("Temporary failure"), response()]
        guarded = collection.CollectionModel(self.model(client, error_retry_delay=0.08), request_timeout=0.03)
        self.assertEqual(guarded.generate([])["finish_reason"], "stop")
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_keyboard_interrupt_restores_timer_and_propagates(self):
        client = Mock()
        client.chat.completions.create.side_effect = KeyboardInterrupt
        original = client.chat.completions.create
        guarded = collection.CollectionModel(self.model(client), request_timeout=0.03)
        before = signal.getsignal(signal.SIGALRM)
        with self.assertRaises(KeyboardInterrupt):
            guarded.generate([])
        self.assertIs(client.chat.completions.create, original)
        self.assertIs(signal.getsignal(signal.SIGALRM), before)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)

    def test_late_reply_is_rejected_even_if_alarm_delivery_is_delayed(self):
        client = Mock()
        def slow_request(**kwargs):
            time.sleep(0.03)
            return response()
        client.chat.completions.create.side_effect = slow_request
        guarded = collection.CollectionModel(self.model(client), request_timeout=0.01)
        with patch.object(collection.signal, "setitimer"):
            with self.assertRaises(collection.GenerationTimeout):
                guarded.generate([])

    def test_slow_reply_cannot_reach_environment_action_execution(self):
        from shared.config import get_task, load_experiment_config
        from shared.environment import create_environment, reset_episode
        from shared.trajectories import agent_step

        env = create_environment()
        config = load_experiment_config()
        key, state = reset_episode(config, env=env)
        client = Mock()
        def slow_request(**kwargs):
            time.sleep(1)
            return response()
        client.chat.completions.create.side_effect = slow_request
        guarded = collection.CollectionModel(self.model(client), request_timeout=0.03)
        with patch.object(env, "step", side_effect=AssertionError("No action may execute")) as step:
            with self.assertRaises(collection.GenerationTimeout):
                agent_step(state, key, get_task(config), [], config, guarded,
                           env=env, params=env.default_params)
            step.assert_not_called()

    def test_actual_sdk_transport_can_be_cancelled_and_reused(self):
        from api_fixture import ApiFixture

        class DelayedFixture(ApiFixture):
            slow = True

            def __call__(self, request):
                if self.slow:
                    time.sleep(1)
                return super().__call__(request)

        fixture = DelayedFixture()
        with fixture.client() as client:
            model = adapter.ImmersDeepSeek(client=client, min_request_interval=0)
            guarded = collection.CollectionModel(model, request_timeout=0.03)
            with self.assertRaises(collection.GenerationTimeout):
                guarded.generate([])
            self.assertEqual(fixture.chat_bodies, [])
            fixture.slow = False
            self.assertEqual(guarded.generate([])["finish_reason"], "stop")
            self.assertEqual(len(fixture.chat_bodies), 1)


if __name__ == "__main__":
    unittest.main()
