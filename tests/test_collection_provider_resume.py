"""Resume the same teacher's collection across transports without duplicate paid decisions."""

import contextlib
import importlib
import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from shared.config import load_experiment_config
from test_trajectory_collection import episode_for

c = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.collection")
cli = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.collect_trajectories")


class ProviderResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name, value in (("STAGE_ROOT", self.root),
                            ("RESULTS_DIR", self.root / f"results_{c.MODEL_NAME}")):
            change = patch.object(c, name, value)
            change.start()
            self.addCleanup(change.stop)
        self.source = c.default_results_dir("immers_cloud")
        self.target = c.default_results_dir("hugging_face")
        self.config = load_experiment_config()
        self.items = c.build_plan([100], ["place_table"])
        self.source_manifest = c.prepare_protocol(self.config, self.source)

    def write(self, index, reason="success", *, directory=None, provider="immers_cloud", mutate=None):
        directory = self.source if directory is None else directory
        manifest = c.prepare_protocol(self.config, directory, provider=provider)
        episode = episode_for(self.items[index], reason)
        episode["collection_protocol_id"] = manifest["protocol_id"]
        if mutate is not None:
            mutate(episode)
        path = c.trajectory_path(directory, self.items[index])
        c.atomic_json(path, episode)
        return path

    def scan(self):
        return c.scan_collection_results(provider="hugging_face", worlds=[100], tasks=["place_table"])

    def collect(self, *, factory=None, runner=None, retry_invalid_responses=False):
        model = SimpleNamespace(name=c.MODEL_NAME, close=Mock())
        factory = Mock(return_value=model) if factory is None else factory
        runner = Mock(side_effect=KeyboardInterrupt) if runner is None else runner
        runtime = json.loads(c.WORLD_SEEDS_PATH.with_suffix(".metadata.json").read_text())["runtime"]
        with contextlib.redirect_stdout(io.StringIO()):
            code = c.collect(
                self.config, [100], tasks=["place_table"], provider="hugging_face",
                model_factory=factory, episode_runner=runner,
                environment_factory=lambda: SimpleNamespace(default_params=None),
                runtime_reader=lambda env, params: runtime,
                retry_invalid_responses=retry_invalid_responses,
            )
        return code, factory, runner

    def test_valid_immers_outcome_overrides_incomplete_hf_and_source_bytes_stay_unchanged(self):
        source = self.write(0, "death")
        original = source.read_bytes()
        self.write(0, "step_error", directory=self.target, provider="hugging_face")
        rows = self.scan()
        self.assertEqual([row["status"] for row in rows], ["complete", "missing"])
        self.assertEqual(rows[0]["path"], str(source.resolve()))
        code, _, runner = self.collect()
        self.assertEqual(code, 130)
        self.assertEqual(runner.call_args.args[0]["generation_seed"], 1)
        self.assertEqual(source.read_bytes(), original)

    def test_all_ready_in_immers_returns_before_initializing_model_or_runner(self):
        self.write(0)
        self.write(1, "step_limit")
        factory = Mock(side_effect=AssertionError("No paid model should be initialized"))
        code, _, runner = self.collect(factory=factory)
        self.assertEqual(code, 0)
        factory.assert_not_called()
        runner.assert_not_called()

    def test_failed_corrupt_wrong_teacher_wrong_seed_and_wrong_protocol_remain_pending(self):
        path = self.write(0, "step_error")
        self.assertEqual(self.scan()[0]["status"], "missing")
        path.write_text("{")
        self.assertEqual(self.scan()[0]["status"], "missing")
        for mutate in (
            lambda e: e.update(model="other-model"),
            lambda e: e["config"].update(generation_seed=1),
            lambda e: e.update(collection_protocol_id="unaccepted-protocol"),
            lambda e: e.update(status="running"),
        ):
            self.write(0, mutate=mutate)
            self.assertEqual(self.scan()[0]["status"], "missing")

    def test_previous_audited_immers_protocol_ids_are_accepted(self):
        self.write(0, mutate=lambda e: e.update(collection_protocol_id="audited-previous-id"))
        manifest = c.load_manifest(self.source)
        manifest["accepted_protocol_ids"] = ["audited-previous-id"]
        c.atomic_json(self.source / "_protocol/manifest.json", manifest)
        self.assertEqual(self.scan()[0]["status"], "complete")

    def test_changed_scientific_settings_or_prompts_do_not_suppress_new_work(self):
        self.write(0)
        target = c.protocol_payload(self.config, provider="hugging_face")
        for change in (
            lambda q: q["settings"].update(history_steps=99),
            lambda q: q["inputs"].update({"shared/prompts/templates/base.txt": "different prompt"}),
        ):
            changed = deepcopy(target)
            change(changed)
            with patch.object(c, "protocol_payload", return_value=changed):
                self.assertEqual(self.scan()[0]["status"], "missing")

    def test_completion_published_after_initial_scan_is_rechecked_under_both_claims(self):
        original = c.scan_collection_results
        published = []

        def scan(*args, **kwargs):
            rows = original(*args, **kwargs)
            if not published:
                published.append(self.write(0))
            return rows

        with patch.object(c, "scan_collection_results", side_effect=scan):
            code, _, runner = self.collect()
        self.assertEqual(code, 130)
        self.assertEqual(runner.call_args.args[0]["generation_seed"], 1)

    def test_active_immers_worker_is_skipped_and_hf_claim_is_visible_to_legacy_workers(self):
        owner = {"worker_id": "immers-worker", "token_id": "11"}
        with c.trajectory_claim(self.source, self.items[0], owner):
            self.assertEqual(self.scan()[0]["status"], "running")
            code, _, runner = self.collect()
            self.assertEqual(code, 130)
            self.assertEqual(runner.call_args.args[0]["generation_seed"], 1)
        self.assertEqual(self.scan()[0]["status"], "missing")
        c.prepare_protocol(self.config, self.target, provider="hugging_face")
        with c.collection_claim(self.target, self.items[0], {"worker_id": "hf-worker"},
                                provider="hugging_face", config=self.config):
            self.assertEqual(c.active_claim(self.source, self.items[0])["worker_id"], "hf-worker")
            self.assertEqual(c.scan_results(self.source, worlds=[100], tasks=["place_table"])[0]["status"],
                             "running")
        self.assertIsNone(c.active_claim(self.source, self.items[0]))

    def test_cli_preview_reports_only_missing_combination_without_network_or_writes(self):
        self.write(0)
        with (contextlib.redirect_stdout(io.StringIO()) as output,
              patch("socket.socket.connect", side_effect=AssertionError("Network forbidden"))):
            self.assertEqual(cli.main([
                "--provider", "hugging_face", "--worlds", "100", "--tasks", "place_table", "--dry-run",
            ]), 0)
        self.assertIn("pending: 1", output.getvalue())
        self.assertNotIn("gen_seed_0.json", output.getvalue())
        self.assertFalse(self.target.exists())

    def test_new_hf_outcomes_are_also_visible_when_switching_back_to_immers(self):
        self.write(1, directory=self.target, provider="hugging_face")
        rows = c.scan_collection_results(provider="immers_cloud", worlds=[100], tasks=["place_table"])
        self.assertEqual([row["status"] for row in rows], ["missing", "complete"])
        custom = self.root / "independent-experiment"
        rows = c.scan_collection_results(custom, provider="hugging_face", worlds=[100], tasks=["place_table"])
        self.assertEqual([row["status"] for row in rows], ["missing", "missing"])

    def test_invalid_immers_attempt_is_skipped_by_hf_unless_retry_is_enabled(self):
        path = self.write(0, "invalid_response")
        original = path.read_bytes()
        rows = self.scan()
        self.assertTrue(rows[0]["invalid_response_seen"])
        self.assertFalse(c.is_pending(rows[0]))
        self.assertTrue(c.is_pending(rows[0], retry_invalid_responses=True))
        code, _, runner = self.collect()
        self.assertEqual(code, 130)
        self.assertEqual(runner.call_args.args[0]["generation_seed"], 1)
        code, _, runner = self.collect(retry_invalid_responses=True)
        self.assertEqual(code, 130)
        self.assertEqual(runner.call_args.args[0]["generation_seed"], 0)
        self.assertEqual(path.read_bytes(), original)

    def test_completed_outcome_wins_over_an_invalid_attempt_in_another_provider(self):
        self.write(0, "invalid_response")
        self.write(0, directory=self.target, provider="hugging_face")
        row = self.scan()[0]
        self.assertEqual(row["status"], "complete")
        self.assertFalse(c.is_pending(row))
        self.assertFalse(c.is_pending(row, retry_invalid_responses=True))

    def test_invalid_published_after_scan_is_skipped_under_claim(self):
        original = c.scan_collection_results
        published = []

        def scan(*args, **kwargs):
            rows = original(*args, **kwargs)
            if not published:
                published.append(self.write(0, "invalid_response"))
            return rows

        with patch.object(c, "scan_collection_results", side_effect=scan):
            code, _, runner = self.collect()
        self.assertEqual(code, 130)
        self.assertEqual(runner.call_args.args[0]["generation_seed"], 1)

    def test_cli_preview_retry_switch_and_all_skipped_avoids_model_initialization(self):
        self.write(0, "invalid_response")
        self.write(1, "invalid_response", directory=self.target, provider="hugging_face")
        for flags, expected in (([], 0), (["--retry-invalid-responses"], 2),
                                (["--no-retry-invalid-responses"], 0)):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main([
                    "--provider", "hugging_face", "--worlds", "100", "--tasks", "place_table",
                    "--dry-run", *flags,
                ]), 0)
            self.assertIn(f"pending: {expected}", output.getvalue())
            self.assertIn(f"skipped invalid_response: {2 - expected}", output.getvalue())
        factory = Mock(side_effect=AssertionError("No model initialization for skipped outcomes"))
        code, _, runner = self.collect(factory=factory)
        self.assertEqual(code, 0)
        factory.assert_not_called()
        runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
