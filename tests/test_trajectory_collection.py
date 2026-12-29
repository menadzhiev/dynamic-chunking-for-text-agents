"""Durable collection planning and resume behavior; all model calls are replaced by fakes."""

import contextlib
import hashlib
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

collection = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.collection")
scanner = importlib.import_module("tasks.01_zero_shot.prod.collection_analysis.scan_results")
collector = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.collect_trajectories")


def episode_for(item, reason="success"):
    success = reason == "success"
    count = item["max_steps"] if reason == "step_limit" else 1
    error = {"kind": reason, "message": "Simulated failure"} if reason not in collection.GAME_STOPS else None
    steps = [{"executed_action": "NOOP" if not error else None, "error": error,
              "success": success if n == count - 1 else False,
              "stop_reason": reason if n == count - 1 else None,
              "thinking": "Native thinking", "reasoning": "Visible explanation"}
             for n in range(count)]
    return {
        "schema_version": "cmc.trajectory.v3", "model": collection.MODEL_NAME,
        "config": dict(item), "status": "finished",
        "initial_state": {"map": [[5]]},
        "final_state": {"health": 0 if reason in {"death", "lava"} else 9,
                        "timestep": 10000 if reason == "environment_time_limit" else count},
        "environment": {"max_timesteps": 10000}, "steps": steps,
        "summary": {"success": success, "stop_reason": reason,
                    "num_decisions": count, "num_actions": 0 if error else count,
                    "invalid_responses": int(reason == "invalid_response")},
    }


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.results = self.root / "results"
        self.config = load_experiment_config()
        metadata = self.root / "world_seeds.metadata.json"
        checksum = hashlib.sha256(b"[[5]]").hexdigest()
        metadata.write_text(json.dumps({"runtime": {}, "worlds": [
            {"environment_seed": seed, "map_sha256": checksum} for seed in (100, 101)
        ]}))
        self.prompt = self.root / "additional.txt"
        self.prompt.write_text("Fixed prompt")
        for name, value in (("PROJECT_ROOT", self.root),
                            ("WORLD_SEEDS_PATH", self.root / "world_seeds.json"),
                            ("FROZEN_PATHS", [metadata, self.prompt])):
            patcher = patch.object(collection, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.model = SimpleNamespace(name=collection.MODEL_NAME, close=Mock())
        self.calls = []

    def run_fake(self, reasons=None, worlds=(100,), tasks=("place_table",), mutate=None,
                 on_checkpoint=None, token_id=None, retry_invalid_responses=False):
        reasons = iter(reasons or ["success"] * 20)

        def run(config, model, *, on_update, **kwargs):
            item = {k: config[k] for k in collection.RUN_KEYS}
            self.calls.append(item)
            reason = next(reasons)
            episode = episode_for(item, "success" if isinstance(reason, BaseException) else reason)
            initial = deepcopy(episode)
            initial.update(status="running", steps=[], summary=None)
            on_update(initial)
            if isinstance(reason, BaseException):
                raise reason
            if mutate:
                mutate()
            on_update(episode)
            return episode, None

        with contextlib.redirect_stdout(io.StringIO()):
            return collection.collect(
                self.config, worlds, tasks=tasks, results_dir=self.results,
                model_factory=lambda **kwargs: self.model, episode_runner=run,
                environment_factory=lambda: SimpleNamespace(default_params=None),
                runtime_reader=lambda env, params: {}, verbose=False, on_checkpoint=on_checkpoint,
                token_id=token_id, retry_invalid_responses=retry_invalid_responses,
            )

    def test_full_plan_has_2000_unique_combinations_and_stable_names(self):
        plan = collection.build_plan()
        self.assertEqual(len(plan), 2000)
        self.assertEqual(len({tuple(p[k] for k in collection.RUN_KEYS) for p in plan}), 2000)
        self.assertEqual(collection.trajectory_path(Path("results"), plan[0]),
                         Path("results/place_table/place_table_env_seed_100_gen_seed_0.json"))
        for worlds in ([99], [100, 100], [], [True], [[]], ["100"]):
            with self.assertRaises(ValueError):
                collection.build_plan(worlds)

    def test_game_outcomes_are_accepted_but_technical_stops_are_not(self):
        item = collection.build_plan([100])[0]
        for reason in collection.GAME_STOPS:
            with self.subTest(reason=reason):
                self.assertIsNone(collection.completion_problem(episode_for(item, reason), item))
        for reason in ("invalid_response", "step_error", "interrupted", "runner_error", "environment_done"):
            with self.subTest(reason=reason):
                self.assertIsNotNone(collection.completion_problem(episode_for(item, reason), item))
        for mutation in (
            lambda e: e.update(status="running"),
            lambda e: e["steps"][0].update(error={"kind": "invalid_response"}),
            lambda e: e["final_state"].update(health=9),
            lambda e: e["config"].update(generation_seed=1),
        ):
            e = episode_for(item, "death")
            mutation(e)
            self.assertIsNotNone(collection.completion_problem(e, item))
        e = episode_for(item, "step_limit")
        e["steps"].pop()
        self.assertIsNotNone(collection.completion_problem(e, item))

    def test_resume_retries_only_missing_generation_seed_and_preserves_valid_result(self):
        self.assertEqual(self.run_fake(["success", "invalid_response"]), 0)
        rows = collection.scan_results(self.results, worlds=[100], tasks=["place_table"])
        self.assertEqual([r["status"] for r in rows], ["complete", "incomplete"])
        good = Path(rows[0]["path"]).read_bytes()
        self.calls.clear()
        self.assertEqual(self.run_fake(["death"], retry_invalid_responses=True), 0)
        self.assertEqual([c["generation_seed"] for c in self.calls], [1])
        self.assertEqual(Path(rows[0]["path"]).read_bytes(), good)
        self.calls.clear()
        self.assertEqual(self.run_fake(), 0)
        self.assertEqual(self.calls, [])
        self.assertTrue(all(r["status"] == "complete" for r in
                            collection.scan_results(self.results, worlds=[100], tasks=["place_table"])))
        self.assertEqual(self.model.close.call_count, 2)
        saved = json.loads(Path(rows[1]["path"]).read_text())
        self.assertEqual(saved["steps"][0]["thinking"], "Native thinking")
        self.assertEqual(saved["steps"][0]["reasoning"], "Visible explanation")

    def test_default_resume_preserves_invalid_response_without_another_model_call(self):
        self.assertEqual(self.run_fake(["invalid_response", "success"]), 0)
        rows = collection.scan_results(self.results, worlds=[100], tasks=["place_table"])
        failed = Path(rows[0]["path"])
        original = failed.read_bytes()
        self.calls.clear()
        self.assertEqual(self.run_fake(), 0)
        self.assertEqual(self.calls, [])
        self.assertEqual(failed.read_bytes(), original)
        self.assertEqual(rows[0]["status"], "incomplete")
        self.assertTrue(rows[0]["invalid_response_seen"])
        self.assertFalse(collection.is_pending(rows[0]))
        self.assertTrue(collection.is_pending(rows[0], retry_invalid_responses=True))

    def test_both_generation_seeds_run_for_each_selected_task_and_world(self):
        self.assertEqual(self.run_fake(worlds=(100, 101), tasks=("place_table", "collect_iron")), 0)
        self.assertEqual(len(self.calls), 8)
        self.assertEqual(self.model.close.call_count, 1)

    def test_busy_combination_is_skipped_and_released_work_can_be_retried(self):
        item = collection.build_plan([100], ["place_table"])[0]
        owner = {"token_id": "12", "worker_id": "other-worker", "pid": 123}
        with collection.trajectory_claim(self.results, item, owner):
            self.assertEqual(self.run_fake(["success"]), 0)
            self.assertEqual([entry["generation_seed"] for entry in self.calls], [1])
            rows = collection.scan_results(self.results, worlds=[100], tasks=["place_table"])
            self.assertEqual(rows[0]["status"], "running")
            self.assertEqual(rows[0]["token_id"], "12")
        self.calls.clear()
        self.assertEqual(self.run_fake(["success"]), 0)
        self.assertEqual([entry["generation_seed"] for entry in self.calls], [0])

    def test_completion_is_rechecked_after_initial_scan_before_running_a_model(self):
        original = collection.scan_results
        published = []
        def scan(*args, **kwargs):
            rows = original(*args, **kwargs)
            if not published:
                item = collection.build_plan([100], ["place_table"])[0]
                document = episode_for(item)
                document["collection_protocol_id"] = collection.load_manifest(self.results)["protocol_id"]
                path = collection.trajectory_path(self.results, item)
                collection.atomic_json(path, document)
                published.append((path, path.read_bytes()))
            return rows
        with patch.object(collection, "scan_results", side_effect=scan):
            self.assertEqual(self.run_fake(["success"]), 0)
        self.assertEqual([entry["generation_seed"] for entry in self.calls], [1])
        self.assertEqual(published[0][0].read_bytes(), published[0][1])

    def test_two_workers_can_share_the_directory_and_finish_each_combination_once(self):
        started_second = []
        def progress(event):
            saved = json.loads(Path(event["path"]).read_text())
            if saved["status"] == "running" and not started_second:
                started_second.append(True)
                self.assertEqual(self.run_fake(["success"], token_id="12"), 0)
        self.assertEqual(self.run_fake(["success"], on_checkpoint=progress, token_id="11"), 0)
        self.assertEqual([item["generation_seed"] for item in self.calls], [0, 1])
        documents = [json.loads(collection.trajectory_path(self.results, item).read_text())
                     for item in collection.build_plan([100], ["place_table"])]
        self.assertEqual([doc["collection_worker"]["token_id"] for doc in documents], ["11", "12"])
        self.assertEqual(documents[0]["collection_protocol_id"], documents[1]["collection_protocol_id"])

    def test_checkpoint_events_are_emitted_only_after_the_file_is_saved(self):
        events = []

        def progress(event):
            saved = json.loads(Path(event["path"]).read_text())
            self.assertEqual(len(saved["steps"]), event["decisions"])
            self.assertEqual(saved["status"], event["status"])
            events.append(event)

        self.assertEqual(self.run_fake(on_checkpoint=progress), 0)
        self.assertEqual([e["decisions"] for e in events], [0, 1, 0, 1])

    def test_corrupt_file_is_pending_and_changed_protocol_is_refused(self):
        self.assertEqual(self.run_fake(), 0)
        path = collection.trajectory_path(self.results, collection.build_plan([100])[0])
        path.write_text("{")
        rows = collection.scan_results(self.results, worlds=[100], tasks=["place_table"])
        self.assertEqual(rows[0]["status"], "incomplete")
        self.prompt.write_text("Changed prompt")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            self.run_fake()

    def test_different_teacher_results_remain_distinct(self):
        manifest = collection.prepare_protocol(self.config, self.results)
        manifest["protocol"]["model"] = "other-teacher-model"
        manifest["protocol_id"] = hashlib.sha256(
            json.dumps(manifest["protocol"], sort_keys=True).encode()
        ).hexdigest()
        collection.atomic_json(self.results / "_protocol/manifest.json", manifest)
        item = collection.build_plan([100], ["place_table"])[0]
        episode = episode_for(item)
        episode.update(model="other-teacher-model", collection_protocol_id=manifest["protocol_id"])
        path = collection.trajectory_path(self.results, item)
        collection.atomic_json(path, episode)
        rows = collection.scan_results(self.results, worlds=[100], tasks=["place_table"])
        self.assertEqual(rows[0]["status"], "complete")
        monitoring = importlib.import_module("tasks.01_zero_shot.prod.collection_analysis.monitoring")
        monitor = monitoring.CollectionMonitor(self.results, worlds=[100], tasks=["place_table"])
        monitor.refresh()
        self.assertEqual(monitor.performance().iloc[0]["completed"], 1)
        episode["model"] = collection.MODEL_NAME
        collection.atomic_json(path, episode)
        rows = collection.scan_results(self.results, worlds=[100], tasks=["place_table"])
        self.assertEqual(rows[0]["status"], "incomplete")

    def test_mid_episode_prompt_change_stops_and_closes_without_accepting_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "changed during execution"):
            self.run_fake(mutate=lambda: self.prompt.write_text("Changed"))
        self.model.close.assert_called_once()
        rows = collection.scan_results(self.results, worlds=[100], tasks=["place_table"])
        self.assertNotEqual(rows[0]["status"], "complete")

    def test_interrupt_stops_before_next_combination_and_closes(self):
        self.assertEqual(self.run_fake(["interrupted"]), 130)
        self.assertEqual(len(self.calls), 1)
        self.model.close.assert_called_once()

    def test_step_error_restarts_same_combination_after_cooldown(self):
        with patch.object(collection, "wait_before_episode_retry") as wait:
            self.assertEqual(self.run_fake(["step_error", "step_error", "success", "death"]), 0)
        self.assertEqual(wait.call_count, 2)
        self.assertEqual(self.calls[0], self.calls[1])
        self.assertEqual(self.calls[1], self.calls[2])
        self.assertEqual([c["generation_seed"] for c in self.calls], [0, 0, 0, 1])
        self.assertTrue(all(r["status"] == "complete" for r in collection.scan_results(
            self.results, worlds=[100], tasks=["place_table"])))
        self.model.close.assert_called_once()

    def test_unknown_runner_errors_are_checkpointed_and_retried(self):
        with patch.object(collection, "wait_before_episode_retry") as wait:
            self.assertEqual(self.run_fake([RuntimeError("Unknown"), ValueError("Unexpected"),
                                            KeyError("Unexpected"), "success", "success"]), 0)
        self.assertEqual(wait.call_count, 3)
        self.assertTrue(all(c == self.calls[0] for c in self.calls[:4]))
        self.model.close.assert_called_once()

    def test_storage_error_stops_with_diagnostics_without_retry_loop(self):
        with patch.object(collection, "wait_before_episode_retry") as wait:
            with self.assertRaisesRegex(OSError, "Disk full"):
                self.run_fake([OSError("Disk full")])
        wait.assert_not_called()
        self.model.close.assert_called_once()

    def test_episode_cooldown_waits_full_five_minutes_in_short_chunks(self):
        now, sleeps = [0.0], []
        def sleep(seconds):
            sleeps.append(seconds)
            now[0] += seconds
        with (patch.object(collection.time, "monotonic", side_effect=lambda: now[0]),
              patch.object(collection.time, "sleep", side_effect=sleep),
              contextlib.redirect_stdout(io.StringIO())):
            collection.wait_before_episode_retry("Unknown error")
        self.assertEqual(sum(sleeps), 300)
        self.assertLessEqual(max(sleeps), 30)

    def test_interrupt_during_episode_cooldown_closes_client_and_leaves_pending(self):
        with patch.object(collection, "wait_before_episode_retry", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_fake(["step_error"])
        self.assertEqual(len(self.calls), 1)
        self.model.close.assert_called_once()

    def test_invalid_response_is_saved_and_skipped_while_later_worlds_continue(self):
        self.assertEqual(self.run_fake(["invalid_response", "success", "death", "success"],
                                      worlds=(100, 101)), 0)
        self.assertEqual(len(self.calls), 4)
        rows = collection.scan_results(self.results, worlds=[100, 101], tasks=["place_table"])
        self.assertEqual([r["status"] for r in rows], ["incomplete", "complete", "complete", "complete"])
        invalid = json.loads(Path(rows[0]["path"]).read_text())
        self.assertIsNone(invalid["steps"][-1]["executed_action"])
        self.model.close.assert_called_once()

    def test_slow_generation_is_saved_and_skipped_without_recovery_wait(self):
        with patch.object(collection, "wait_before_episode_retry") as wait:
            self.assertEqual(self.run_fake([
                collection.GenerationTimeout(60, 61), "success", "death", "success",
            ], worlds=(100, 101)), 0)
        wait.assert_not_called()
        self.assertEqual(len(self.calls), 4)
        rows = collection.scan_results(self.results, worlds=[100, 101], tasks=["place_table"])
        self.assertEqual([r["status"] for r in rows], ["incomplete", "complete", "complete", "complete"])
        timed_out = json.loads(Path(rows[0]["path"]).read_text())
        self.assertEqual(timed_out["run_error"]["kind"], "generation_timeout")
        self.assertEqual(timed_out["summary"]["stop_reason"], "generation_timeout")
        self.assertTrue(timed_out["summary"]["truncated"])
        self.assertEqual(timed_out["summary"]["num_actions"], 0)
        self.assertEqual(timed_out["final_state"], timed_out["initial_state"])
        self.assertEqual(timed_out["collection_limits"]["generation_request_timeout_seconds"], 180)
        self.model.close.assert_called_once()

    def test_next_invocation_retries_only_the_timed_out_combination(self):
        self.assertEqual(self.run_fake([collection.GenerationTimeout(60, 61), "success"]), 0)
        self.calls.clear()
        self.assertEqual(self.run_fake(["success"]), 0)
        self.assertEqual([item["generation_seed"] for item in self.calls], [0])

    def test_timeout_after_a_completed_step_preserves_that_step_and_state(self):
        def run(config, model, *, on_update, **kwargs):
            from shared.trajectories import episode_summary

            item = {key: config[key] for key in collection.RUN_KEYS}
            episode = episode_for(item)
            if item["generation_seed"] == 1:
                on_update(episode)
                return episode, None
            episode["status"] = "running"
            step = episode["steps"][0]
            step.update(success=False, stop_reason=None, reward=0,
                        state_after={"map": [[5]], "timestep": 1, "health": 9})
            episode["summary"] = episode_summary(episode["steps"], False, None)
            on_update(episode)
            raise collection.GenerationTimeout(60, 61)

        with (contextlib.redirect_stdout(io.StringIO()),
              patch.object(collection, "wait_before_episode_retry") as wait):
            self.assertEqual(collection.collect(
                self.config, [100], tasks=["place_table"], results_dir=self.results,
                model_factory=lambda **kwargs: self.model, episode_runner=run,
                environment_factory=lambda: SimpleNamespace(default_params=None),
                runtime_reader=lambda env, params: {}, verbose=False,
            ), 0)
        wait.assert_not_called()
        item = collection.build_plan([100], ["place_table"])[0]
        saved = json.loads(collection.trajectory_path(self.results, item).read_text())
        self.assertEqual(len(saved["steps"]), 1)
        self.assertEqual(saved["summary"]["num_actions"], 1)
        self.assertEqual(saved["final_state"]["timestep"], 1)
        self.assertEqual(saved["run_error"]["decision_index"], 2)
        self.assertIsNone(saved["steps"][0]["error"])

    def test_cli_dry_run_and_scan_do_not_create_results_or_initialize_provider(self):
        with (patch.object(collection, "collect") as collect,
              patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(collector.main(["--worlds", "100", "--results-dir", str(self.results),
                                             "--dry-run"]), 0)
            self.assertIn("pending: 10", output.getvalue())
            collect.assert_not_called()
        self.assertFalse(self.results.exists())
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(scanner.main(["--worlds", "100", "--results-dir", str(self.results),
                                           "--json"]), 0)
            self.assertEqual(len(json.loads(output.getvalue())), 10)
        self.assertFalse(self.results.exists())

    def test_cli_redirects_a_stale_notebook_results_argument(self):
        legacy = Path(collector.__file__).with_name("results")
        with (patch.object(collection, "collect", return_value=0) as run,
              contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(collector.main(["--worlds", "100", "--results-dir", str(legacy)]), 0)
        self.assertEqual(run.call_args.kwargs["results_dir"], collection.RESULTS_DIR)


if __name__ == "__main__":
    unittest.main()
