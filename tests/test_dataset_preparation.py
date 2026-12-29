"""Conversion preserves teacher pairs, provenance and existing review edits."""

import ast
import contextlib
import hashlib
import importlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

p = importlib.import_module("tasks.02_prepare_dataset.scripts.preparation")
ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "tasks/02_prepare_dataset/prepare_dataset.ipynb"


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.source = Path(self.tmp.name) / "source"
        self.output = Path(self.tmp.name) / "output"
        self.item = p.collection.build_plan([100], ["place_table"])[0]

    def write_episode(self, item=None, *, reason="success"):
        item = self.item if item is None else item
        observation = (
            "Step: 0\nPosition [y, x]: [8, 8]; facing: DOWN.\n"
            "Health: 9/9; energy: 9/9; food: 9/9; drink: 9/9.\n"
            "Sleeping: False; light level: 0.8.\n"
            "Current inventory (all counts; zero means absent): wood=2, wood_pickaxe=0.\n"
            "Front cell [9, 8]: terrain=grass; entities=none.\n"
            "Visible entities in the 9x9 view:\nNone.\n\n"
            "All visible resources and workstations (complete 9x9 view):\n"
            "- TREE: count=0; coordinates [y, x]=[].\n\n"
            "Immediate movement options:\n"
            + "\n".join(
                f"- {a}: target={target}; terrain=GRASS; entities=none; PASSABLE; "
                f"position after={target}; facing after={a}; "
                "visible arrow hits resulting cell this step=no."
                for a, target in (("UP", "[7, 8]"), ("DOWN", "[9, 8]"),
                                  ("LEFT", "[8, 7]"), ("RIGHT", "[8, 9]"))
            )
            + "\n\nCrafting now (a station in any of the eight neighboring cells counts):\n"
            "Adjacent crafting table: NO; adjacent furnace: NO.\n"
            "Known CRAFTING_TABLE: none observed.\nKnown FURNACE: none observed.\n"
            "- MAKE_WOOD_PICKAXE: UNAVAILABLE: adjacent crafting table.\n\n"
            "Exploration memory (from received observations only):\n"
            "Observed map cells: 81/256; distinct visited positions: 1.\n"
            "Recent positions (consecutive repeats collapsed): [[8, 8]].\n\n"
            "Symbolic map 9x9 (agent in the middle). Coordinates shown as [y, x].\n"
            "y\\x 4 5 6 7 8 9 10 11 12\n"
            + "\n".join(f"{y} " + " ".join("@" if (y, x) == (8, 8) else "."
                                              for x in range(4, 13)) for y in range(4, 13))
            + "\n\nInventory: wood=2\n\nLegend: '@': You, '.': grass"
        )
        instruction = "Place a crafting table."
        response = "<reasoning>There is wood for a table.</reasoning>\n<action>PLACE_TABLE</action>"
        step = {
            "decision_index": 1, "instruction": instruction, "observation": observation,
            "messages": [{"role": "user", "content":
                          f"VERBOSE_TEACHER_POLICY\n{instruction}\n{observation}"}],
            "thinking": "PRIVATE_NATIVE_THINKING", "reasoning": "There is wood for a table.",
            "response": response, "final_response": response, "predicted_action": "PLACE_TABLE",
            "executed_action": "PLACE_TABLE", "reward": 1.0, "cost": None,
            "success": reason == "success", "episode_done": True, "terminated": True,
            "truncated": False, "environment_done": reason == "death",
            "stop_reason": reason, "error": None,
            "state_before": {"map": "HIDDEN_FULL_MAP"},
            "state_after": {"map": "HIDDEN_FUTURE_MAP"},
        }
        episode = {
            "schema_version": "cmc.trajectory.v3", "episode_id": "example_episode",
            "model": p.collection.MODEL_NAME, "config": item, "status": "finished",
            "task": {"instruction": instruction, "achievement": "PLACE_TABLE"},
            "steps": [step],
            "summary": {"success": reason == "success", "stop_reason": reason,
                        "num_decisions": 1, "num_actions": 1, "invalid_responses": 0},
            "final_state": {"health": 0 if reason == "death" else 9},
        }
        path = p.collection.trajectory_path(self.source, item)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(episode))
        return path, episode

    def scan(self):
        return p.scan_preparation(self.source, self.output, worlds=[100], tasks=["place_table"])

    def convert(self, dry_run=False):
        return p.convert_new(self.source, self.output, worlds=[100], tasks=["place_table"],
                             dry_run=dry_run)

    def test_compact_pairs_and_provenance_without_private_or_future_state(self):
        source, original = self.write_episode()
        before = source.read_bytes()
        rows = self.convert()
        self.assertTrue(rows[0]["converted_now"])
        target = Path(rows[0]["output_path"])
        document = json.loads(target.read_bytes())
        example = document["examples"][0]
        self.assertIsInstance(example["prompt"], str)
        self.assertIn("Goal: Place a crafting table.", example["prompt"])
        self.assertIn("Inventory: wood=2.", example["prompt"])
        self.assertIn("Map9x9 top-left=[4,4]", example["prompt"])
        self.assertIn("Actions: NOOP, LEFT", example["prompt"])
        self.assertNotIn("VERBOSE_TEACHER_POLICY", example["prompt"])
        self.assertEqual(example["completion"], original["steps"][0]["final_response"])
        self.assertEqual(document["source"]["sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(document["review_status"], "pending")
        self.assertEqual(source.read_bytes(), before)
        for forbidden in ("PRIVATE_NATIVE_THINKING", "HIDDEN_FULL_MAP", "HIDDEN_FUTURE_MAP", '"cost"'):
            self.assertNotIn(forbidden, target.read_text())

    def test_repeat_run_skips_conversion_and_preserves_manual_review(self):
        self.write_episode()
        target = Path(self.convert()[0]["output_path"])
        document = json.loads(target.read_bytes())
        document["review_status"] = "reviewed"
        document["examples"][0]["completion"] = "Human-corrected reasoning/action"
        target.write_text(json.dumps(document))
        before, stamp = target.read_bytes(), target.stat().st_mtime_ns
        with patch.object(p, "_make_document", side_effect=AssertionError("Converted twice")):
            self.assertFalse(self.convert()[0]["converted_now"])
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(target.stat().st_mtime_ns, stamp)

    def test_multiple_sources_are_deduplicated_and_review_source_stays_pinned(self):
        original_source = self.source
        self.write_episode()
        target = Path(self.convert()[0]["output_path"])
        document = json.loads(target.read_text())
        document["examples"][0]["completion"] = "Manual reviewed completion"
        target.write_text(json.dumps(document))
        before = target.read_bytes()
        self.source = original_source.with_name("other_provider")
        self.write_episode()
        rows = p.convert_new([self.source, original_source], self.output, worlds=[100], tasks=["place_table"])
        self.assertEqual(len(rows), 2)  # two generation seeds, not two copies per provider
        self.assertEqual(rows[0]["status"], "converted")
        self.assertTrue(rows[0]["source_path"].startswith(str(original_source.resolve())))
        self.assertEqual(target.read_bytes(), before)

    def test_completed_other_provider_wins_over_incomplete_first_source(self):
        first = self.source
        path, episode = self.write_episode()
        episode["run_error"] = "interrupted"
        path.write_text(json.dumps(episode))
        self.source = first.with_name("second_provider")
        self.write_episode()
        rows = p.convert_new([first, self.source], self.output, worlds=[100], tasks=["place_table"])
        self.assertTrue(rows[0]["converted_now"])
        self.assertTrue(rows[0]["source_path"].startswith(str(self.source.resolve())))

    def test_existing_success_is_preserved_and_game_failure_is_excluded(self):
        self.write_episode()
        first = Path(self.convert()[0]["output_path"])
        before = first.read_bytes()
        item = {**self.item, "generation_seed": 1}
        self.write_episode(item, reason="death")
        rows = self.convert()
        self.assertEqual([row["converted_now"] for row in rows], [False, False])
        self.assertEqual(first.read_bytes(), before)
        self.assertEqual(rows[1]["status"], "source_unsuccessful")
        self.assertEqual(rows[1]["stop_reason"], "death")
        self.assertFalse(Path(rows[1]["output_path"]).exists())

    def test_every_unsuccessful_gameplay_outcome_is_excluded_and_reported(self):
        helpers = importlib.import_module("tasks.02_prepare_dataset.scripts.notebook_tools")
        for reason in ("death", "lava", "step_limit", "environment_time_limit"):
            with self.subTest(reason=reason):
                path, episode = self.write_episode(reason=reason)
                if reason == "lava":
                    episode["final_state"]["health"] = 0
                if reason == "environment_time_limit":
                    episode["environment"] = dict(max_timesteps=100)
                    episode["final_state"]["timestep"] = 100
                if reason == "step_limit":
                    count = self.item["max_steps"]
                    episode["steps"] = [json.loads(json.dumps(episode["steps"][0])) for _ in range(count)]
                    for index, step in enumerate(episode["steps"], 1):
                        step.update(decision_index=index, stop_reason=reason if index == count else None)
                    episode["summary"].update(num_decisions=count, num_actions=count)
                path.write_text(json.dumps(episode))
                self.assertIsNone(p.collection.completion_problem(episode, self.item))
                before = path.read_bytes()
                row = self.convert()[0]
                self.assertEqual(row["status"], "source_unsuccessful")
                self.assertFalse(Path(row["output_path"]).exists())
                self.assertEqual(path.read_bytes(), before)
                tool = helpers.PreparationTools(self.source, self.output, [100], ["place_table"])
                table = tool.outcome_summary()
                outcome = table.loc[table["stop_reason"] == reason].iloc[0]
                self.assertEqual((outcome["trajectories"], outcome["converted"], outcome["excluded"]), (1, 0, 1))
                self.assertTrue(tool.check_outcomes()["passed"].all())
                broken = tool.conversion_status()
                broken.loc[broken["stop_reason"] == reason, "status"] = "converted"
                with self.assertRaisesRegex(ValueError, "фильтр успешных"):
                    tool.check_outcomes(broken)

    def test_export_filters_old_unsuccessful_files_and_refuses_unsafe_preview(self):
        for world in p.collection.WORLD_SEEDS[:10]:
            self.write_episode({**self.item, "environment_seed": world})
        p.convert_new(self.source, self.output, worlds=p.collection.WORLD_SEEDS[:10], tasks=["place_table"])
        item = {**self.item, "generation_seed": 1}
        source, episode = self.write_episode(item, reason="death")
        target = p.output_path(self.output, item)
        old = p._make_document(episode, item, source, hashlib.sha256(source.read_bytes()).hexdigest())
        p._write_new(target, old)
        before = target.read_bytes()
        exporter = importlib.import_module("tasks.02_prepare_dataset.scripts.export_dataset")
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = exporter.prepare_export(data_dir=self.output, plan_directory=self.output.parent / "plans")
            archive, manifest = exporter.export_dataset(prepared=prepared, export_dir=self.output.parent / "exports")
        self.assertEqual(manifest["trajectories"], 10)
        self.assertEqual(manifest["trajectory_filter"], "success_only")
        self.assertTrue(all(s["success"] is True and s["stop_reason"] == "success" for s in prepared["sources"]))
        self.assertTrue(all(r["generation_seed"] == 0 for r in prepared["examples"]))
        self.assertEqual(target.read_bytes(), before)
        prepared["sources"][0]["success"] = False
        with self.assertRaisesRegex(ValueError, "только успешные"):
            exporter.export_dataset(prepared=prepared, export_dir=self.output.parent / "exports")

    def test_dry_run_is_read_only_and_never_connects_to_network(self):
        self.write_episode()
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            self.assertEqual(self.convert(dry_run=True)[0]["status"], "pending")
            self.assertFalse(self.output.exists())
            self.convert()

    def test_incomplete_corrupt_and_inconsistent_sources_are_skipped(self):
        source, episode = self.write_episode()
        for mutate, status in (
            (lambda e: e.update(status="running"), "source_incomplete"),
            (lambda e: e["steps"][0].update(error={"kind": "step_error"}), "source_incomplete"),
            (lambda e: e["steps"][0].update(reasoning="Unrelated reasoning"), "invalid_source"),
            (lambda e: e["steps"][0].update(messages=[]), "invalid_source"),
        ):
            with self.subTest(status=status):
                value = json.loads(json.dumps(episode))
                mutate(value)
                source.write_text(json.dumps(value))
                row = self.convert()[0]
                self.assertEqual(row["status"], status)
                self.assertFalse(Path(row["output_path"]).exists())
        source.write_text("{")
        self.assertEqual(self.convert()[0]["status"], "source_incomplete")

    def test_technical_failure_excludes_entire_trajectory_and_reports_reason(self):
        source, original = self.write_episode()
        for reason in ("invalid_response", "interrupted", "generation_timeout"):
            with self.subTest(reason=reason):
                episode = json.loads(json.dumps(original))
                first = episode["steps"][0]
                first.update(success=False, episode_done=False, terminated=False, stop_reason=None)
                failed = json.loads(json.dumps(first))
                failed.update(decision_index=2, executed_action=None, stop_reason=reason,
                              error={"kind": reason, "message": "Technical failure"})
                episode["steps"].append(failed)
                episode["summary"].update(success=False, stop_reason=reason, num_decisions=2,
                                          num_actions=1, invalid_responses=int(reason == "invalid_response"))
                source.write_text(json.dumps(episode))
                before = source.read_bytes()
                row = self.convert()[0]
                self.assertEqual(row["status"], "source_incomplete")
                self.assertEqual(row["stop_reason"], reason)
                self.assertFalse(row["converted_now"])
                self.assertEqual(row["num_examples"], 0)
                self.assertFalse(Path(row["output_path"]).exists())
                self.assertEqual(source.read_bytes(), before)
                helpers = importlib.import_module("tasks.02_prepare_dataset.scripts.notebook_tools")
                table = helpers.PreparationTools(self.source, self.output, [100], ["place_table"]).excluded_trajectories()
                self.assertEqual(len(table), 1)
                self.assertEqual(table.iloc[0]["stop_reason"], reason)

    def test_changed_source_and_damaged_output_are_not_overwritten(self):
        source, episode = self.write_episode()
        target = Path(self.convert()[0]["output_path"])
        before = target.read_bytes()
        episode["elapsed_seconds"] = 42
        source.write_text(json.dumps(episode))
        self.assertEqual(self.convert()[0]["status"], "source_changed")
        self.assertEqual(target.read_bytes(), before)
        target.write_text("{")
        self.assertEqual(self.convert()[0]["status"], "invalid_output")
        self.assertEqual(target.read_text(), "{")

    def test_atomic_publication_never_replaces_existing_file(self):
        target = self.output / "existing.json"
        target.parent.mkdir()
        target.write_text("reviewed")
        with self.assertRaises(FileExistsError):
            p._write_new(target, {"new": "value"})
        self.assertEqual(target.read_text(), "reviewed")
        self.assertEqual(list(target.parent.glob("*.tmp")), [])

    def test_compact_prompt_ignores_hidden_states_and_preserves_only_past_reasoning(self):
        source, episode = self.write_episode()
        first = episode["steps"][0]
        first["reasoning"] = "PAST_REASONING"
        first["final_response"] = "<reasoning>PAST_REASONING</reasoning><action>PLACE_TABLE</action>"
        second = json.loads(json.dumps(first))
        second.update(decision_index=2, reasoning="FUTURE_REASONING", final_response=
                      "<reasoning>FUTURE_REASONING</reasoning><action>PLACE_TABLE</action>")
        episode["steps"].append(second)
        document = p._make_document(episode, self.item, source, "test")
        self.assertNotIn("PAST_REASONING", document["examples"][0]["prompt"])
        self.assertNotIn("FUTURE_REASONING", document["examples"][0]["prompt"])
        self.assertIn("PAST_REASONING", document["examples"][1]["prompt"])
        self.assertNotIn("FUTURE_REASONING", document["examples"][1]["prompt"])
        first["state_before"] = {"map": "COMPLETELY_DIFFERENT_HIDDEN_MAP"}
        second["state_after"] = {"map": "FUTURE_STATE"}
        self.assertEqual(document, p._make_document(episode, self.item, source, "test")
                         | {"created_at": document["created_at"]})

    def test_missing_map_is_rejected_and_legacy_files_are_flagged(self):
        source, episode = self.write_episode()
        episode["steps"][0]["observation"] = episode["steps"][0]["observation"].split(
            "Symbolic map 9x9")[0]
        episode["steps"][0]["messages"][0]["content"] = (
            episode["task"]["instruction"] + episode["steps"][0]["observation"])
        source.write_text(json.dumps(episode))
        self.assertEqual(self.convert()[0]["status"], "invalid_source")
        self.write_episode()
        row = self.convert()[0]
        target = Path(row["output_path"])
        legacy = json.loads(target.read_bytes())
        legacy.update(schema_version="cmc.training_trajectory.v1", conversion_version=1)
        target.write_text(json.dumps(legacy))
        before = target.read_bytes()
        self.assertEqual(self.convert()[0]["status"], "converter_changed")
        self.assertEqual(target.read_bytes(), before)

    def test_notebook_runs_all_cells_and_is_repeatable(self):
        from shared.prompts.builder import build_prompt
        for world in p.collection.WORLD_SEEDS[:10]:
            item = {**self.item, "environment_seed": world, "history_steps": 5}
            path, episode = self.write_episode(item)
            step = episode["steps"][0]
            step["observation"] = step["observation"].replace(
                "All visible resources and workstations (complete 9x9 view):",
                "Nearby hostiles (3x3 square including diagonals):\n"
                "No adjacent zombies or skeletons: continue the task.\n\n"
                "Visible arrow trajectories (you act first, then arrows advance one cell):\n"
                "No arrows currently visible.\n\n"
                "All visible resources and workstations (complete 9x9 view):")
            step["messages"][0]["content"] = build_prompt(episode["task"]["instruction"], step["observation"])
            path.write_text(json.dumps(episode))
        notebook = json.loads(NOTEBOOK.read_text())
        namespace = {"__name__": "__main__"}
        for cell in notebook["cells"]:
            self.assertEqual(cell["cell_type"], "code")
            # Saved user outputs must not affect execution of the notebook sources.
            ast.parse("".join(cell["source"]))
        for cell in notebook["cells"][:2]:
            exec("".join(cell["source"]), namespace)
        namespace.update(SOURCE_DIR=self.source, OUTPUT_DIR=self.output,
                         WORLDS=list(p.collection.WORLD_SEEDS[:10]), TASKS=["place_table"],
                         SPLIT_PLAN_DIR=self.output.parent / "plans", EXPORT_DIR=self.output.parent / "exports")
        with contextlib.redirect_stdout(io.StringIO()):
            for cell in notebook["cells"][2:]:
                exec("".join(cell["source"]), namespace)
        self.assertEqual(namespace["tools"].preview_example()["decision_index"], 1)
        with contextlib.redirect_stdout(io.StringIO()):
            report = namespace["tools"].convert_new()
        self.assertFalse(report["converted_now"].any())


if __name__ == "__main__":
    unittest.main()
