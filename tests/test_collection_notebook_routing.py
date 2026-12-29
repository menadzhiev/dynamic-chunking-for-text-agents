"""Exercise notebook 3 through the CLI and real SDK using an in-memory HTTP transport."""

import contextlib
import importlib
import io
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx2 as httpx
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "tasks.01_zero_shot.prod.trajectory_collection"


class NotebookRoutingTests(unittest.TestCase):
    def test_notebook_three_routes_each_provider_through_cli_and_real_sdk_without_network(self):
        notebook = ROOT / "tasks/01_zero_shot/collect_trajectories_3.ipynb"
        with patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")):
            ns = {"__name__": "__main__"}
            for cell in json.loads(notebook.read_text())["cells"][:4]:
                exec("".join(cell["source"]), ns)
            self.assertEqual(ns["PROVIDER"], "immers_cloud")
            collector = importlib.import_module(f"{PACKAGE}.collect_trajectories")
            for provider, module, host, api_model in (
                ("immers_cloud", "immers_deepseek", "chat.immers.cloud", "deepseek-v4-flash-0731"),
                ("hugging_face", "hugging_face_deepseek", "router.huggingface.co",
                 "deepseek-ai/DeepSeek-V4-Flash-0731:deepinfra"),
            ):
                with self.subTest(provider=provider), tempfile.TemporaryDirectory() as directory:
                    key = Path(directory) / f"{provider}_11.txt"
                    key.write_text("offline-fixture-secret")
                    ns.update(PROVIDER=provider, TOKEN_FILE=key)
                    process = MagicMock()
                    process.stdout = iter([])
                    process.wait.return_value = 0
                    with (patch.object(ns["subprocess"], "Popen") as popen,
                          contextlib.redirect_stdout(io.StringIO())):
                        popen.return_value.__enter__.return_value = process
                        ns["run_trajectories"]([329], ["collect_stone"], dry_run=False, visualize=False)
                        command = popen.call_args.args[0]
                    self.assertEqual(command[command.index("--provider") + 1], provider)
                    self.assertEqual(Path(command[command.index("--token-file") + 1]), key)

                    calls = []
                    output = io.StringIO()

                    def handle(request):
                        # A start message must reach the notebook before a response exists.
                        self.assertIn("waiting for response; timeout: 180s", output.getvalue())
                        calls.append((request.url.host, json.loads(request.content)))
                        return httpx.Response(200, json={
                            "id": "offline-reply", "object": "chat.completion", "created": 0,
                            "model": ("deepseek/deepseek-v4-flash-0731" if provider == "hugging_face"
                                      else "deepseek-v4-flash-0731"),
                            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                                "role": "assistant", "content": "<reasoning>Wait.</reasoning><action>NOOP</action>",
                            }}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                        })

                    def client_factory(**kwargs):
                        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

                    def collect_fixture(config, worlds, **kwargs):
                        self.assertEqual(kwargs["provider"], provider)
                        self.assertEqual(kwargs["token_file"], key)
                        adapter = importlib.import_module(f"{PACKAGE}.{module}.model")
                        name = "ImmersDeepSeek" if provider == "immers_cloud" else "HuggingFaceDeepSeek"
                        with patch.object(adapter, "OpenAI", side_effect=client_factory):
                            model = getattr(adapter, name)(token_path=key, min_request_interval=0)
                        try:
                            result = ns["collection"].CollectionModel(model).generate(
                                [{"role": "user", "content": "Offline observation"}],
                                **config["generation"], seed=23, enable_thinking=config["enable_thinking"],
                            )
                            self.assertEqual(result["finish_reason"], "stop")
                        finally:
                            model.close()
                        return 0

                    with (patch.object(collector.collection, "collect", side_effect=collect_fixture),
                          patch("time.sleep", side_effect=KeyboardInterrupt("Unexpected retry")),
                          contextlib.redirect_stdout(output)):
                        self.assertEqual(collector.main(command[3:]), 0)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0][0], host)
                    self.assertEqual(calls[0][1]["model"], api_model)
                    self.assertEqual(calls[0][1]["max_tokens"], 16384)
                    self.assertEqual(calls[0][1]["seed"], 23)
                    self.assertIn("API response #1 received", output.getvalue())
                    self.assertNotIn("offline-fixture-secret", output.getvalue())


if __name__ == "__main__":
    unittest.main()
