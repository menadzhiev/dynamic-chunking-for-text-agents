"""HF routing, collection isolation and notebook selection without paid requests."""

import ast
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import httpx2 as httpx
from openai import RateLimitError

from shared.config import load_experiment_config

PACKAGE = "tasks.01_zero_shot.prod.trajectory_collection"
adapter = importlib.import_module(f"{PACKAGE}.hugging_face_deepseek.model")
collection = importlib.import_module(f"{PACKAGE}.collection")
collector = importlib.import_module(f"{PACKAGE}.collect_trajectories")
registry = importlib.import_module(f"{PACKAGE}.token_registry")


def response(model="deepseek-ai/DeepSeek-V4-Flash-0731"):
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(
            message=SimpleNamespace(content="<reasoning>Wait.</reasoning><action>NOOP</action>",
                                    reasoning_content="Native reasoning"), finish_reason="stop")],
        usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 12}),
    )


class HuggingFaceTests(unittest.TestCase):
    def test_request_routes_exact_snapshot_to_deepinfra_and_retains_generation_settings(self):
        client = Mock()
        client.chat.completions.create.return_value = response()
        model = adapter.HuggingFaceDeepSeek(client=client, min_request_interval=0)
        messages = [{"role": "user", "content": "Same observation"}]
        result = model.generate(messages, seed=19)
        self.assertEqual(client.chat.completions.create.call_args.kwargs, {
            "model": "deepseek-ai/DeepSeek-V4-Flash-0731:deepinfra", "messages": messages,
            "max_tokens": 8192, "reasoning_effort": "low", "temperature": 0.6,
            "top_p": 0.95, "seed": 19,
        })
        self.assertEqual(model.name, collection.MODEL_NAME)
        self.assertEqual(model.metadata["inference_provider"], "deepinfra")
        self.assertEqual(result["thinking"], "Native reasoning")
        self.assertEqual(result["usage"], {"total_tokens": 12})
        for wrong in ("deepseek-ai/DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V4.1-Flash"):
            with self.assertRaisesRegex(ValueError, "unexpected model"):
                model._parse_answer(response(wrong))

    def test_uses_local_hf_key_and_closes_owned_client(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "key.txt"
            key.write_text("fixture-token")
            with patch.object(adapter, "OpenAI") as factory:
                model = adapter.HuggingFaceDeepSeek(token_path=key)
                self.assertEqual(factory.call_args.kwargs["api_key"], "fixture-token")
                self.assertEqual(factory.call_args.kwargs["base_url"], "https://router.huggingface.co/v1")
                self.assertEqual(factory.call_args.kwargs["max_retries"], 0)
                model.close()
                model.close()
                factory.return_value.close.assert_called_once()
            key.write_text("  ")
            with self.assertRaisesRegex(ValueError, "empty"):
                adapter.HuggingFaceDeepSeek(token_path=key)

    def test_429_retries_identical_request_and_deadline_bypasses_recovery(self):
        client = Mock()
        rejection = httpx.Response(429, headers={"retry-after": "31"},
                                   request=httpx.Request("POST", adapter.BASE_URL))
        client.chat.completions.create.side_effect = [
            RateLimitError("Wait", response=rejection, body={}), response(),
        ]
        now = [0.0]
        model = adapter.HuggingFaceDeepSeek(client=client, min_request_interval=0)
        with (patch.object(adapter.time, "monotonic", side_effect=lambda: now[0]),
              patch.object(adapter.time, "sleep", side_effect=lambda n: now.__setitem__(0, now[0] + n))):
            model.generate([], seed=17)
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(now[0], 31)
        self.assertEqual(calls[0].kwargs, calls[1].kwargs)
        client.chat.completions.create.side_effect = collection.GenerationTimeout(60, 61)
        with self.assertRaises(collection.GenerationTimeout):
            model.generate([])
        self.assertEqual(client.chat.completions.create.call_count, 3)

    def test_provider_selects_its_own_key_and_rejects_mismatched_numbered_file(self):
        label, path = registry.resolve_selection(provider="hugging_face")
        self.assertEqual((label, path.name), ("11", "hugging_face_11.txt"))
        self.assertEqual(registry.token_path(12, provider="hugging_face").name, "hugging_face_12.txt")
        with self.assertRaisesRegex(ValueError, "does not match"):
            registry.resolve_selection(provider="hugging_face", token_id="11",
                                       token_file=registry.token_path("11"))
        with self.assertRaisesRegex(ValueError, "Provider"):
            registry.resolve_selection(provider="unknown")

    def test_cli_selects_provider_and_preview_needs_no_key_or_network(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "preview"
            with (patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")),
                  patch.object(collection, "collect") as collect):
                self.assertEqual(collector.main([
                    "--provider", "hugging_face", "--worlds", "100", "--tasks", "place_table",
                    "--results-dir", str(results), "--dry-run",
                ]), 0)
                collect.assert_not_called()
            self.assertFalse(results.exists())
        with patch.object(collection, "collect", return_value=0) as collect:
            self.assertEqual(collector.main([
                "--provider", "hugging_face", "--worlds", "100", "--tasks", "place_table",
            ]), 0)
        kwargs = collect.call_args.kwargs
        self.assertEqual(kwargs["provider"], "hugging_face")
        self.assertEqual(kwargs["token_file"].name, "hugging_face_11.txt")
        self.assertEqual(kwargs["results_dir"], collection.default_results_dir("hugging_face"))

    def test_protocol_is_provider_specific_and_cannot_mix_collections(self):
        config = load_experiment_config()
        immers = collection.protocol_payload(config)
        hf = collection.protocol_payload(config, provider="hugging_face")
        self.assertNotIn("provider", immers)  # Legacy manifest format stays compatible.
        self.assertEqual(hf["provider"], "hugging_face")
        self.assertEqual(hf["api_model"], adapter.API_MODEL_NAME)
        self.assertNotEqual(immers, hf)
        self.assertNotEqual(collection.default_results_dir(), collection.default_results_dir("hugging_face"))
        self.assertTrue(any(name.endswith("hugging_face_deepseek/model.py") for name in hf["inputs"]))
        with tempfile.TemporaryDirectory() as directory:
            collection.prepare_protocol(config, directory, provider="hugging_face")
            with self.assertRaisesRegex(ValueError, "provider"):
                collection.prepare_protocol(config, directory, provider="immers_cloud")

    def test_collector_initializes_selected_adapter_and_preserves_interrupt(self):
        config = load_experiment_config()
        runtime = json.loads(collection.WORLD_SEEDS_PATH.with_suffix(".metadata.json").read_text())["runtime"]
        hf_module = importlib.import_module(f"{PACKAGE}.hugging_face_deepseek")
        immers_module = importlib.import_module(f"{PACKAGE}.immers_deepseek")
        for provider in registry.PROVIDERS:
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as directory:
                key = Path(directory) / f"{provider}_11.txt"
                key.write_text("fixture-token")
                model = SimpleNamespace(name=collection.MODEL_NAME, close=Mock())
                with (patch.object(hf_module, "HuggingFaceDeepSeek", return_value=model) as hf,
                      patch.object(immers_module, "ImmersDeepSeek", return_value=model) as immers):
                    self.assertEqual(collection.collect(
                        config, [100], tasks=["place_table"], provider=provider,
                        results_dir=Path(directory) / "results", token_file=key,
                        environment_factory=lambda: SimpleNamespace(default_params=None),
                        runtime_reader=lambda env, params: runtime,
                        episode_runner=Mock(side_effect=KeyboardInterrupt),
                    ), 130)
                selected, other = (hf, immers) if provider == "hugging_face" else (immers, hf)
                selected.assert_called_once_with(**collection.MODEL_OPTIONS, token_path=key)
                other.assert_not_called()
                model.close.assert_called_once()

    def test_main_notebook_switches_provider_and_passes_its_key_and_results(self):
        notebook = collection.STAGE_ROOT / "collect_trajectories.ipynb"
        if not notebook.exists():
            notebook = next(collection.STAGE_ROOT.glob("collect_trajectories_*.ipynb"))
        data = json.loads(notebook.read_text())
        ns = {"__name__": "__main__"}
        for cell in data["cells"][:4]:
            exec(compile(ast.parse("".join(cell["source"])), str(notebook), "exec"), ns)
        ns["PROVIDER"] = "hugging_face"
        ns["IJ"] = "12"
        process = MagicMock()
        process.stdout = iter([])
        process.wait.return_value = 0
        with patch.object(ns["subprocess"], "Popen") as popen:
            popen.return_value.__enter__.return_value = process
            self.assertEqual(ns["run_trajectories"]([100], ["place_table"]), 0)
            command = popen.call_args.args[0]
        self.assertIn("--dry-run", command)
        self.assertIn("--no-retry-invalid-responses", command)
        self.assertEqual(command[command.index("--provider") + 1], "hugging_face")
        self.assertEqual(Path(command[command.index("--token-file") + 1]).name, "hugging_face_12.txt")
        self.assertEqual(Path(command[command.index("--results-dir") + 1]),
                         collection.default_results_dir("hugging_face"))
        with (patch.object(ns["subprocess"], "Popen") as popen,
              patch.object(registry, "validate_token_file", side_effect=ValueError("empty"))):
            with self.assertRaisesRegex(ValueError, "empty"):
                ns["run_trajectories"]([100], ["place_table"], dry_run=False)
            popen.assert_not_called()

    def test_notebook_retry_flag_can_override_default_in_each_launcher(self):
        paths = [*collection.STAGE_ROOT.glob("collect_trajectories*.ipynb"),
                 *collection.STAGE_ROOT.glob("immers_cloud_collect_trajectories/*.ipynb")]
        for notebook in paths:
            with self.subTest(notebook=notebook.name):
                data = json.loads(notebook.read_text())
                ns = {"__name__": "__main__"}
                for cell in data["cells"][:4]:
                    exec("".join(cell["source"]), ns)
                self.assertIs(ns["RETRY_INVALID_RESPONSES"], False)
                for kwargs, flag in (({}, "--no-retry-invalid-responses"),
                                     ({"retry_invalid_responses": True}, "--retry-invalid-responses")):
                    process = MagicMock()
                    process.stdout = iter([])
                    process.wait.return_value = 0
                    with patch.object(ns["subprocess"], "Popen") as popen:
                        popen.return_value.__enter__.return_value = process
                        self.assertEqual(ns["run_trajectories"]([100], ["place_table"], **kwargs), 0)
                        self.assertIn(flag, popen.call_args.args[0])

    def test_normal_notebook_launch_uses_shared_16k_config_and_new_results(self):
        config = load_experiment_config()
        self.assertEqual(config["generation"]["max_tokens"], 16384)
        self.assertFalse((collection.STAGE_ROOT / "config_16k.yaml").exists())
        for notebook in collection.STAGE_ROOT.glob("collect_trajectories*.ipynb"):
            with self.subTest(notebook=notebook.name):
                ns = {"__name__": "__main__"}
                for cell in json.loads(notebook.read_text())["cells"][:4]:
                    exec("".join(cell["source"]), ns)
                process = MagicMock()
                process.stdout = iter([])
                process.wait.return_value = 0
                with patch.object(ns["subprocess"], "Popen") as popen:
                    popen.return_value.__enter__.return_value = process
                    self.assertEqual(ns["run_trajectories"]([104], ["collect_iron"]), 0)
                    command = popen.call_args.args[0]
                self.assertEqual(command[command.index("--config") + 1],
                                 str(collection.STAGE_ROOT / "config.yaml"))
                self.assertEqual(Path(command[command.index("--results-dir") + 1]).name,
                                 collection.default_results_dir(ns["PROVIDER"]).name)
                self.assertIn("--dry-run", command)


if __name__ == "__main__":
    unittest.main()
