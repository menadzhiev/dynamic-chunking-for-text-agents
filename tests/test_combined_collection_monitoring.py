"""Aggregate provider checkpoints once while retaining their own protocol and measurements."""

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shared.config import load_experiment_config
from test_trajectory_collection import episode_for

m = importlib.import_module("tasks.01_zero_shot.prod.collection_analysis.monitoring")
c = m.collection


class CombinedMonitoringTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name, value in (("STAGE_ROOT", self.root),
                            ("RESULTS_DIR", self.root / f"results_{c.MODEL_NAME}")):
            change = patch.object(c, name, value)
            change.start()
            self.addCleanup(change.stop)
        self.config = load_experiment_config()
        self.items = c.build_plan([100], ["place_table"])
        self.monitor = m.CollectionMonitor(worlds=[100], tasks=["place_table"])

    def write(self, provider, index, *, reason="success", tokens=12, mutate=None, config=None, directory=None):
        directory = c.default_results_dir(provider) if directory is None else Path(directory)
        manifest = c.prepare_protocol(self.config if config is None else config, directory, provider=provider)
        episode = episode_for(self.items[index], reason)
        episode["collection_protocol_id"] = manifest["protocol_id"]
        for step in episode["steps"]:
            step["usage"] = {"total_tokens": tokens}
        if mutate:
            mutate(episode)
        path = c.trajectory_path(directory, self.items[index])
        c.atomic_json(path, episode)
        return path

    def test_combines_each_providers_protocol_progress_and_usage_without_network(self):
        self.write("immers_cloud", 0, tokens=12)
        hf_path = self.write("hugging_face", 1, tokens=17)
        with patch("socket.socket.connect", side_effect=AssertionError("No API requests")):
            rows = self.monitor.refresh()
        self.assertEqual(rows.status.tolist(), ["complete", "complete"])
        self.assertEqual(rows.provider.tolist(), ["immers_cloud", "hugging_face"])
        self.assertEqual(rows.iloc[1]["path"], str(hf_path))
        result = self.monitor.performance().iloc[0]
        self.assertEqual(result["planned"], 2)
        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["completed_immers_cloud"], 1)
        self.assertEqual(result["completed_hugging_face"], 1)
        self.assertEqual(self.monitor.usage().iloc[0]["total_tokens_observed"], 29)
        self.assertEqual(len(self.monitor.settings().iloc[0]["results_dirs"]), 2)

    def test_completed_duplicate_is_counted_once_and_primary_outcome_wins(self):
        self.write("immers_cloud", 0, reason="death", tokens=7)
        self.write("hugging_face", 0, tokens=500)
        self.monitor.refresh()
        performance = self.monitor.performance().iloc[0]
        self.assertEqual(performance["completed"], 1)
        self.assertEqual(performance["sr"], 0)
        self.assertEqual(self.monitor.usage().iloc[0]["total_tokens_observed"], 7)

    def test_hf_completion_overrides_incomplete_immers_and_refreshes_deleted_checkpoint(self):
        self.write("immers_cloud", 0, reason="step_error")
        path = self.write("hugging_face", 0)
        self.monitor.refresh()
        self.assertEqual(self.monitor.performance().iloc[0]["completed"], 1)
        self.write("hugging_face", 0, reason="death", tokens=99)
        self.monitor.refresh()
        self.assertEqual(self.monitor.performance().iloc[0]["sr"], 0)
        self.assertEqual(self.monitor.usage().iloc[0]["total_tokens_observed"], 99)
        path.unlink()
        self.monitor.refresh()
        self.assertEqual(self.monitor.performance().iloc[0]["completed"], 0)
        self.assertNotIn(path, self.monitor._cache)

    def test_active_hf_checkpoint_beats_stale_immers_file_with_shared_claim(self):
        self.write("immers_cloud", 0, reason="step_error")
        hf_path = self.write("hugging_face", 0, mutate=lambda e: e.update(
            status="running", steps=[], summary=None, collection_worker={"worker_id": "hf-worker"},
        ))
        with c.collection_claim(c.default_results_dir("hugging_face"), self.items[0],
                                {"worker_id": "hf-worker"}, provider="hugging_face", config=self.config):
            row = self.monitor.refresh().iloc[0]
            self.assertEqual(row["status"], "running")
            self.assertEqual(row["provider"], "hugging_face")
            self.assertEqual(row["path"], str(hf_path))
            self.assertEqual(row["decisions"], 0)

    def test_incompatible_settings_and_unaccepted_protocols_do_not_contribute(self):
        self.write("immers_cloud", 0)
        config = {**self.config, "history_steps": self.config["history_steps"] + 1}
        self.write("hugging_face", 1, config=config)
        self.monitor.refresh()
        self.assertEqual(self.monitor.performance().iloc[0]["completed"], 1)
        self.assertEqual(len(self.monitor.results_dirs), 1)

    def test_each_provider_can_be_selected_in_isolation(self):
        self.write("immers_cloud", 0)
        self.write("hugging_face", 1)
        for provider in c.PROVIDERS:
            monitor = m.CollectionMonitor(c.default_results_dir(provider), worlds=[100], tasks=["place_table"],
                                          include_other_providers=False)
            monitor.refresh()
            self.assertEqual(monitor.performance().iloc[0]["completed"], 1)
            self.assertEqual(len(monitor.results_dirs), 1)

    def test_finds_hf_when_immers_has_not_started(self):
        self.write("hugging_face", 0)
        self.assertFalse(c.default_results_dir("immers_cloud").exists())
        self.monitor.refresh()
        self.assertEqual(self.monitor.performance().iloc[0]["completed"], 1)
        self.assertEqual(self.monitor.settings().iloc[0]["protocol_state"], "frozen")
        self.assertFalse(c.default_results_dir("immers_cloud").exists())

    def test_notebook_refresh_replaces_stale_monitor_and_follows_provider_selection(self):
        self.write("immers_cloud", 0)
        self.write("hugging_face", 1)
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "tasks/01_zero_shot/monitor_results.ipynb").read_text())
        namespace = {
            "monitoring": m, "importlib": importlib, "Path": Path,
            "PROVIDER": "all", "WORLDS": [100], "TASKS": ["place_table"],
            "_MONITOR_SIGNATURE": None, "monitor": object(),
        }
        exec("".join(notebook["cells"][2]["source"]), namespace)
        namespace["refresh"]()
        fresh = namespace["monitor"]
        self.assertEqual(fresh.performance().iloc[0]["successes"], 2)
        self.assertEqual(fresh.performance().iloc[0]["completed_hugging_face"], 1)
        successes = namespace["successful_runs"]()
        self.assertEqual(len(successes), 2)
        self.assertEqual(set(successes["provider"]), {"immers_cloud", "hugging_face"})
        self.assertEqual(len(namespace["successful_runs"]("place_table")), 2)
        self.assertTrue(namespace["successful_runs"]("collect_iron").empty)
        namespace["refresh"]()
        self.assertIs(namespace["monitor"], fresh)  # Ordinary refreshes retain the incremental cache.
        namespace["PROVIDER"] = "hugging_face"
        namespace["refresh"]()
        self.assertIsNot(namespace["monitor"], fresh)
        self.assertEqual(namespace["monitor"].performance().iloc[0]["successes"], 1)
        c.trajectory_path(c.default_results_dir("hugging_face"), self.items[1]).unlink()
        self.assertTrue(namespace["successful_runs"]().empty)

    def test_monitor_discovers_16k_experiment_and_keeps_8192_history_without_duplicates(self):
        with patch.object(c, "RESULTS_DIR", self.root / f"results_{c.MODEL_NAME}_16k"):
            old_config = {**self.config, "generation": {**self.config["generation"], "max_tokens": 8192}}
            old_dir = self.root / f"results_{c.MODEL_NAME}_hugging_face"
            self.write("hugging_face", 0, config=old_config, directory=old_dir)
            new_dir = c.default_results_dir("hugging_face")
            new_dir.mkdir()
            (new_dir / ".gitkeep").touch()
            monitor = m.CollectionMonitor(worlds=[100], tasks=["place_table"])
            monitor.refresh()
            self.assertIn(new_dir, monitor.results_dirs)
            self.assertIn(old_dir, monitor.results_dirs)
            self.assertEqual(monitor.performance().iloc[0]["completed"], 1)
            self.write("hugging_face", 1)
            monitor.refresh()
            self.assertEqual(monitor.performance().iloc[0]["completed"], 2)
            self.assertEqual(set(monitor.episodes["max_tokens"]), {8192, 16384})
            self.assertEqual(monitor.settings().iloc[0]["observed_max_tokens"], [8192, 16384])
            self.assertEqual(monitor.settings().iloc[0]["configured_max_tokens"], 16384)
            self.write("hugging_face", 0)
            monitor.refresh()
            self.assertEqual(monitor.performance().iloc[0]["completed"], 2)
            row = monitor.episodes.loc[monitor.episodes.generation_seed == 0].iloc[0]
            self.assertEqual(row["experiment"], new_dir.name)
            self.assertEqual(row["max_tokens"], 16384)
            planned = c.scan_collection_results(provider="hugging_face", worlds=[100], tasks=["place_table"])
            self.assertFalse(any(c.is_pending(row) for row in planned))


if __name__ == "__main__":
    unittest.main()
