"""Reproduce long-lived notebook kernels holding the pre-HF token registry."""

import importlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from shared.config import load_experiment_config

PACKAGE = "tasks.01_zero_shot.prod.trajectory_collection"
registry = importlib.import_module(f"{PACKAGE}.token_registry")
collection = importlib.import_module(f"{PACKAGE}.collection")
ROOT = Path(__file__).resolve().parents[1]


class CollectionReloadTests(unittest.TestCase):
    def tearDown(self):
        importlib.reload(registry)
        importlib.reload(collection)

    def make_registry_stale(self):
        registry.__dict__.pop("PROVIDERS", None)
        registry.__dict__.pop("validate_provider", None)
        registry.token_path = lambda token_id: Path(f"immers_cloud_{token_id}.txt")

    def test_reloading_collection_repairs_stale_dependency_and_preserves_protocol(self):
        config = load_experiment_config()
        before = collection.protocol_payload(config)
        self.make_registry_stale()
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            current = importlib.reload(collection)
        self.assertEqual(current.PROVIDERS, ("immers_cloud", "hugging_face"))
        self.assertEqual(current.token_path("11", provider="hugging_face").name, "hugging_face_11.txt")
        self.assertEqual(current.protocol_payload(config), before)

    def test_monitor_and_collection_notebook_import_cells_work_with_stale_registry(self):
        stage = ROOT / "tasks/01_zero_shot"
        notebooks = [stage / "monitor_results.ipynb", *stage.glob("collect_trajectories*.ipynb"),
                     *stage.glob("immers_cloud_collect_trajectories/*.ipynb")]
        for path in notebooks:
            with self.subTest(notebook=path.name):
                self.make_registry_stale()
                notebook = json.loads(path.read_text())
                with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
                    namespace = {"__name__": "__main__"}
                    exec("".join(notebook["cells"][0]["source"]), namespace)
                self.assertEqual(namespace["collection"].PROVIDERS, ("immers_cloud", "hugging_face"))

    def test_monitor_reload_updates_collection_cached_before_experiment_support(self):
        monitoring = importlib.import_module("tasks.01_zero_shot.prod.collection_analysis.monitoring")
        collection.__dict__.pop("known_results_dirs", None)
        collection.__dict__.pop("EXPERIMENT_SUFFIX", None)
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            current = importlib.reload(monitoring)
        self.assertTrue(hasattr(current.collection, "known_results_dirs"))
        self.assertTrue(current.collection.default_results_dir("hugging_face").name.endswith("_16k"))


if __name__ == "__main__":
    unittest.main()
