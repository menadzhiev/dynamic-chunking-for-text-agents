"""Notebook controls use the production scanner and launch only the requested CLI command."""

import ast
import contextlib
import io
import json
import signal
import inspect
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "tasks/01_zero_shot/immers_cloud_collect_trajectories/immers_cloud_collect_trajectories_11.ipynb"


class CollectionNotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text())
        self.namespace = {"__name__": "__main__"}
        for cell in self.notebook["cells"][:4]:
            exec(compile(ast.parse("".join(cell["source"])), str(NOTEBOOK), "exec"), self.namespace)
        validation = patch.object(self.namespace["token_registry"], "validate_token_file")
        self.validate = validation.start()
        self.addCleanup(validation.stop)

    def test_notebook_contains_only_nonempty_code_and_defaults_to_preview(self):
        for cell in self.notebook["cells"]:
            self.assertEqual(cell["cell_type"], "code")
            self.assertTrue("".join(cell["source"]).strip())
            ast.parse("".join(cell["source"]))
        self.assertEqual(len(self.namespace["WORLDS"]), 200)
        self.assertEqual(len(self.namespace["TASKS"]), 5)
        signature = inspect.signature(self.namespace["run_trajectories"])
        self.assertTrue(signature.parameters["dry_run"].default)
        self.assertTrue(signature.parameters["visualize"].default)
        self.assertFalse(signature.parameters["quiet"].default)

    def test_tables_distinguish_completed_missing_and_incomplete_generation_seeds(self):
        entries = [
            {"task": "place_table", "environment_seed": seed, "generation_seed": gen,
             "status": status, "stop_reason": "step_error" if status == "incomplete" else None,
             "problem": "API error" if status == "incomplete" else None, "path": "example.json"}
            for seed, gen, status in (
                (100, 0, "complete"), (100, 1, "missing"),
                (101, 0, "incomplete"), (101, 1, "complete"),
            )
        ]
        with patch.object(self.namespace["collection"], "scan_results", return_value=entries) as scan:
            summary = self.namespace["collection_summary"]([100, 101], ["place_table"])
            self.assertEqual(summary.iloc[0].to_dict(), {
                "task": "place_table", "complete": 2, "running": 0, "incomplete": 1,
                "missing": 1, "total": 4, "pending": 2,
            })
            scan.assert_called_with(self.namespace["RESULTS_DIR"], worlds=[100, 101], tasks=["place_table"])
            worlds = self.namespace["world_status"]([100, 101], ["place_table"])
            self.assertEqual(worlds["gen_seed_0"].tolist(), ["complete", "incomplete"])
            self.assertEqual(worlds["gen_seed_1"].tolist(), ["missing", "complete"])
            pending = self.namespace["pending_runs"]([100, 101], ["place_table"])
            self.assertEqual(pending["status"].tolist(), ["missing", "incomplete"])

    def test_default_world_selection_refreshes_a_cached_pool_without_overriding_a_custom_subset(self):
        module = self.namespace["collection"]
        old = tuple(self.namespace["WORLDS"])
        updated = (*old[:-1], old[-1] + 1)
        with (patch.object(module, "WORLD_SEEDS", old),
              patch.object(module, "load_world_seeds", return_value=updated)):
            self.assertEqual(self.namespace["current_worlds"](), list(updated))
            self.namespace["WORLDS"] = [100]
            self.assertEqual(self.namespace["current_worlds"](), [100])

    def test_removed_world_is_rejected_before_starting_a_collection_process(self):
        with patch.object(self.namespace["subprocess"], "Popen") as process:
            with self.assertRaisesRegex(ValueError, "fixed world pool"):
                self.namespace["run_trajectories"]([346], ["place_table"], dry_run=False)
        process.assert_not_called()

    def test_launcher_streams_output_and_defaults_to_dry_run(self):
        process = MagicMock()
        process.stdout = iter(["Preview output\n"])
        process.wait.return_value = 0
        with (patch.object(self.namespace["subprocess"], "Popen") as popen,
              contextlib.redirect_stdout(io.StringIO()) as output):
            popen.return_value.__enter__.return_value = process
            self.assertEqual(self.namespace["run_trajectories"]([104], ["collect_iron"]), 0)
            command = popen.call_args.args[0]
            self.assertIn("--dry-run", command)
            self.assertEqual(command[command.index("--worlds") + 1], "104")
            self.assertEqual(command[command.index("--tasks") + 1], "collect_iron")
            self.assertEqual(popen.call_args.kwargs["cwd"], ROOT)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            self.assertIn("Preview output\n", output.getvalue())
            process.stdout = iter([])
            self.namespace["run_trajectories"]([104], ["collect_iron"], dry_run=False)
            self.assertNotIn("--dry-run", popen.call_args.args[0])
            self.assertIn("--progress-json", popen.call_args.args[0])

    def test_launcher_ignores_stale_results_global_and_passes_selected_token(self):
        process = MagicMock()
        process.stdout = iter([])
        process.wait.return_value = 0
        self.namespace["RESULTS_DIR"] = ROOT / "tasks/01_zero_shot/prod/trajectory_collection/results"
        token = ROOT / "tasks/01_zero_shot/tokens/second_key.txt"
        with (patch.object(self.namespace["subprocess"], "Popen") as popen,
              contextlib.redirect_stdout(io.StringIO())):
            popen.return_value.__enter__.return_value = process
            self.namespace["run_trajectories"]([100], ["place_table"], token_file=token)
            command = popen.call_args.args[0]
            self.assertEqual(command[command.index("--results-dir") + 1],
                             str(ROOT / "tasks/01_zero_shot/results_deepseek-v4-flash-0731"))
            self.assertEqual(command[command.index("--token-file") + 1], str(token))

    def test_changing_only_ij_selects_its_token_without_renaming_the_notebook(self):
        process = MagicMock()
        process.stdout = iter([])
        process.wait.return_value = 0
        self.namespace["IJ"] = "12"
        self.namespace["TOKEN_FILE"] = Path("/stale/old-key.txt")
        with (patch.object(self.namespace["subprocess"], "Popen") as popen,
              contextlib.redirect_stdout(io.StringIO())):
            popen.return_value.__enter__.return_value = process
            self.namespace["run_trajectories"]([100], ["place_table"], dry_run=False)
        command = popen.call_args.args[0]
        self.assertEqual(command[command.index("--token-id") + 1], "12")
        self.assertEqual(Path(command[command.index("--token-file") + 1]).name, "immers_cloud_12.txt")
        self.validate.assert_called_once()

    def test_empty_or_missing_token_stops_before_starting_a_paid_process(self):
        self.validate.side_effect = ValueError("Token file is empty")
        with patch.object(self.namespace["subprocess"], "Popen") as popen:
            with self.assertRaisesRegex(ValueError, "empty"):
                self.namespace["run_trajectories"]([100], ["place_table"], dry_run=False)
        popen.assert_not_called()

    def test_second_notebook_has_its_own_ij_and_no_saved_outputs(self):
        other = json.loads(NOTEBOOK.with_name("immers_cloud_collect_trajectories_12.ipynb").read_text())
        namespace = {"__name__": "__main__"}
        for cell in other["cells"][:4]:
            exec("".join(cell["source"]), namespace)
        self.assertEqual(namespace["IJ"], "12")
        self.assertTrue(all(not cell.get("outputs") for cell in other["cells"]))

    def test_live_events_update_one_frame_without_erasing_step_logs(self):
        events = [{"path": "saved.json", "decisions": n, "status": "running"} for n in (0, 1)]
        process = MagicMock()
        process.wait.return_value = 0
        process.stdout = iter([
            "Episode 1/10\n",
            self.namespace["collection"].PROGRESS_PREFIX + json.dumps(events[0]) + "\n",
            self.namespace["collection"].PROGRESS_PREFIX + json.dumps(events[1]) + "\n",
            "001 | DO -> DO | success=False\n",
        ])
        with (patch.object(self.namespace["subprocess"], "Popen") as popen,
              patch.object(self.namespace["live_view"], "LiveView") as view,
              contextlib.redirect_stdout(io.StringIO()) as output):
            popen.return_value.__enter__.return_value = process
            self.namespace["run_trajectories"]([100], ["place_table"], dry_run=False)
            view.assert_called_once_with()
            self.assertEqual(view.return_value.update.call_count, 2)
            self.assertIn("001 | DO -> DO", output.getvalue())
            self.assertNotIn(self.namespace["collection"].PROGRESS_PREFIX, output.getvalue())
            process.stdout = iter([self.namespace["collection"].PROGRESS_PREFIX + json.dumps(events[1]) + "\n"])
            self.namespace["run_trajectories"]([101], ["place_table"], dry_run=False)
            view.assert_called_once_with()

    def test_render_error_logs_and_retries_next_checkpoint_without_stopping_collection(self):
        process = MagicMock()
        process.poll.return_value = None
        event = {"path": "saved.json", "decisions": 1, "status": "running"}
        process.wait.return_value = 0
        process.stdout = iter([
            self.namespace["collection"].PROGRESS_PREFIX + json.dumps(event) + "\n",
            self.namespace["collection"].PROGRESS_PREFIX + json.dumps({**event, "decisions": 2}) + "\n",
            "Collection completed\n",
        ])
        with (patch.object(self.namespace["subprocess"], "Popen") as popen,
              patch.object(self.namespace["live_view"], "LiveView") as view,
              contextlib.redirect_stdout(io.StringIO()) as output):
            popen.return_value.__enter__.return_value = process
            view.return_value.update.side_effect = [ValueError("Display failed"), None]
            self.assertEqual(self.namespace["run_trajectories"]([100], ["place_table"], dry_run=False), 0)
        self.assertEqual(view.return_value.update.call_count, 2)
        self.assertIn("Live view error: ValueError: Display failed", output.getvalue())
        self.assertIn("Collection completed", output.getvalue())
        process.send_signal.assert_not_called()

    def test_interrupt_is_forwarded_to_the_collection_process(self):
        def interrupted_output():
            raise KeyboardInterrupt
            yield ""

        process = MagicMock()
        process.stdout = interrupted_output()
        process.poll.return_value = None
        with patch.object(self.namespace["subprocess"], "Popen") as popen:
            popen.return_value.__enter__.return_value = process
            with self.assertRaises(KeyboardInterrupt):
                self.namespace["run_trajectories"]([100], ["place_table"])
        process.send_signal.assert_called_once_with(signal.SIGINT)
        process.wait.assert_called_once_with(timeout=30)


if __name__ == "__main__":
    unittest.main()
