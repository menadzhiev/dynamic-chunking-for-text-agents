"""Read-only live metrics use gameplay outcomes and preserve missing measurements."""

import importlib
import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_trajectory_collection import episode_for

monitoring = importlib.import_module("tasks.01_zero_shot.prod.collection_analysis.monitoring")
collection = monitoring.collection
ROOT = Path(__file__).resolve().parents[1]


class CollectionMonitoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.plan = collection.build_plan([100, 101], ["place_table"])
        self.monitor = monitoring.CollectionMonitor(self.results, worlds=[100, 101], tasks=["place_table"])

    def write(self, index, reason="success", *, running=False, measured=True):
        item = self.plan[index]
        episode = episode_for(item, reason)
        if running:
            episode["status"] = "running"
        episode["steps"][0]["generation_seconds"] = 2.0
        episode["steps"][0]["usage"] = {
            "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 40},
        } if measured else None
        collection.atomic_json(collection.trajectory_path(self.results, item), episode)
        return episode

    def test_sr_excludes_api_failures_running_and_missing_episodes(self):
        self.write(0)
        self.write(1, "death")
        self.write(2, "step_error", measured=False)
        self.write(3, running=True)
        self.monitor.refresh()
        result = self.monitor.performance().iloc[0]
        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["successes"], 1)
        self.assertEqual(result["sr"], .5)
        self.assertEqual(result["death"], 1)
        self.assertEqual(result["incomplete"], 1)
        self.assertEqual(result["running"], 1)
        self.assertEqual(self.monitor.world_status().iloc[1]["gen_seed_0"], "incomplete")

    def test_token_usage_has_coverage_and_does_not_invent_reasoning_tokens(self):
        self.write(0)
        self.write(1, "death")
        self.write(2, "step_error", measured=False)
        self.write(3, running=True)
        self.monitor.refresh()
        completed = self.monitor.usage().iloc[0]
        self.assertEqual(completed["total_tokens_observed"], 240)
        self.assertEqual(completed["total_tokens_mean_per_episode"], 120)
        self.assertEqual(completed["total_coverage"], 1)
        self.assertIsNone(completed["reasoning_tokens_observed"])
        self.assertEqual(completed["reasoning_coverage"], 0)
        self.assertIsNone(completed["reasoning_bytes_per_token"])
        self.assertEqual(completed["reasoning_bytes_mean_per_measured_step"], len(b"Visible explanation"))
        self.assertEqual(completed["reasoning_words_mean"], 2)
        retained = self.monitor.usage(completed_only=False).iloc[0]
        self.assertEqual(retained["total_tokens_observed"], 360)
        self.assertEqual(retained["total_coverage"], .75)
        self.assertIsNone(retained["total_tokens_mean_per_episode"])
        self.assertEqual(retained["generation_seconds_observed"], 8)

    def test_refresh_caches_compact_rows_but_updates_replaced_and_deleted_files(self):
        self.write(0)
        self.monitor.refresh()
        with patch.object(monitoring.json, "loads", wraps=json.loads) as loads:
            self.monitor.refresh()
            loads.assert_not_called()
        self.write(0, "death")
        self.monitor.refresh()
        self.assertEqual(self.monitor.performance().iloc[0]["sr"], 0)
        collection.trajectory_path(self.results, self.plan[0]).unlink()
        self.monitor.refresh()
        self.assertEqual(self.monitor.performance().iloc[0]["completed"], 0)
        self.assertFalse(self.monitor._cache)

    def test_incompatible_and_corrupt_records_cannot_contribute_to_sr(self):
        episode = self.write(0)
        episode["config"]["generation_seed"] = 1
        collection.atomic_json(collection.trajectory_path(self.results, self.plan[0]), episode)
        collection.trajectory_path(self.results, self.plan[1]).write_text("{")
        self.monitor.refresh()
        result = self.monitor.performance().iloc[0]
        self.assertEqual(result["completed"], 0)
        self.assertEqual(result["incompatible"], 1)
        self.assertEqual(result["incomplete"], 1)
        self.assertIsNone(result["sr"])

    def test_monitoring_is_read_only_and_empty_plots_are_valid(self):
        import matplotlib.pyplot as plt
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            self.monitor.refresh()
            self.assertFalse(self.results.exists())
            self.assertTrue(self.monitor.usage()["total_tokens_observed"].isna().all())
            figure = self.monitor.plots()
            self.assertEqual(len(figure.axes), 4)
            plt.close(figure)
        self.assertFalse(self.results.exists())

    def test_full_pool_monitor_refreshes_new_worlds_while_custom_selection_is_preserved(self):
        current = collection.refresh_world_pool()
        full = monitoring.CollectionMonitor(self.results, tasks=["place_table"])
        updated = (*current[:-1], current[-1] + 1)
        with (patch.object(collection, "WORLD_SEEDS", current),
              patch.object(collection, "load_world_seeds", return_value=updated)):
            full.refresh()
            worlds = {item["environment_seed"] for item in full.plan}
            self.assertNotIn(current[-1], worlds)
            self.assertIn(updated[-1], worlds)
            self.assertEqual(len(full.plan), 400)
            self.monitor.refresh()
            self.assertEqual({item["environment_seed"] for item in self.monitor.plan}, {100, 101})

    def test_monitor_notebook_has_only_code_and_watch_does_not_start_collection(self):
        notebook = json.loads((ROOT / "tasks/01_zero_shot/monitor_results.ipynb").read_text())
        namespace = {"__name__": "__main__"}
        for cell in notebook["cells"]:
            self.assertEqual(cell["cell_type"], "code")
            ast.parse("".join(cell["source"]))
        for cell in notebook["cells"][:3]:
            exec("".join(cell["source"]), namespace)
        namespace["monitor"] = self.monitor
        with patch.object(collection, "collect", side_effect=AssertionError("Collection forbidden")):
            with patch.dict(namespace, {"show_dashboard": lambda **kwargs: None}):
                namespace["watch"](max_updates=1)
        for interval in (0, -1, float("inf"), float("nan"), "15"):
            with self.assertRaises(ValueError):
                namespace["watch"](interval=interval, max_updates=1)


if __name__ == "__main__":
    unittest.main()
