"""Run storage and orchestration checks using fake models/tokenizers only."""

import ast
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

storage = importlib.import_module("tasks.03_train_gpt2.src.storage")
training = importlib.import_module("tasks.03_train_gpt2.src.training")
workflow = importlib.import_module("tasks.03_train_gpt2.src.training_workflow")
evaluation = importlib.import_module("tasks.03_train_gpt2.src.evaluation_workflow")


class FakeTokenizer:
    def get_vocab_size(self):
        return 512

    def save(self, path):
        Path(path).write_text('{"fake_tokenizer":true}')


class FakeModel:
    def __init__(self):
        self.config = SimpleNamespace()
        self.value = 0

    def save_pretrained(self, directory, **kwargs):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text('{"fake_model":true}')
        (directory / "model.safetensors").write_text(str(self.value))

    def gradient_checkpointing_enable(self, **kwargs):
        self.gradient_checkpointing = kwargs


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.data = self.root / "prepared"
        self.settings = {"epochs": 3, "batch_size": 4, "num_threads": 1, "log_every": 20,
                         "seed": 42, "split_seed": 42, "device": "cpu", "learning_rate": 0.001,
                         "weight_decay": 0.01, "gradient_clip": 1.0, "warmup_fraction": 0.1,
                         "validation_fraction": 0.1, "test_fraction": 0.1}
        self.eval_settings = {"training_run": "latest", "checkpoint": "best", "device": "cpu",
                              "batch_size": 4, "num_threads": 1, "max_new_tokens": 64,
                              "examples_per_task": 1, "tasks": ["place_table"],
                              "world_seeds": None, "world_limit": 2}
        original_new = storage.new_run
        original_resolve = storage.resolve_training_run
        self.enterContext(patch.object(storage, "new_run", side_effect=lambda *a, **k:
                                       original_new(*a, **k, stage_root=self.root)))
        self.enterContext(patch.object(storage, "resolve_training_run", side_effect=lambda *a, **k:
                                       original_resolve(*a, **k, stage_root=self.root)))
        self.enterContext(patch.object(storage, "choose_device", return_value="cpu"))

    def write_data(self, seed):
        target = self.data / "place_table" / f"place_table_env_seed_{seed}_gen_seed_0.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        source = self.root / "raw" / f"episode_{seed}.json"
        source.parent.mkdir(exist_ok=True)
        observation = f"Step 0. Position [8, 8]. Seed {seed}."
        source.write_text(json.dumps({
            "task": {"instruction": "Place a crafting table."},
            "config": {"task": "place_table", "environment_seed": seed,
                       "generation_seed": 0, "history_steps": 5},
            "steps": [{"decision_index": 1, "observation": observation,
                       "messages": [{"role": "user", "content": workflow.prompts.build_prompt(
                           "Place a crafting table.", observation)}]}],
        }))
        target.write_text(json.dumps({
            "schema_version": "cmc.training_trajectory.v2", "task": "place_table",
            "environment_seed": seed, "generation_seed": 0,
            "review_status": "pending", "model": "deepseek-v4-flash-0731",
            "source": {"path": str(source), "sha256": storage.sha256(source)},
            "training_format": {"prompt": workflow.prompts.COMPACT_FORMAT, "history_steps": 5,
                                "loss_on": "completion", "target": "reasoning_then_action"},
            "examples": [{"id": f"example_{seed}", "decision_index": 1,
                          "prompt": "Goal: place a table.\nAnswer:\n",
                          "completion": "<reasoning>Enough wood.</reasoning><action>PLACE_TABLE</action>"}],
        }))

    def prepare(self, variant="5m"):
        for seed in range(100, 160):
            self.write_data(seed)
        return workflow.prepare_training(variant, self.settings, data_dir=self.data)

    def trained_fake(self):
        session = self.prepare()
        session.tokenizer = FakeTokenizer()
        session.encoded = {"train": [{"fake": 1}], "validation": [{"fake": 2}]}
        storage.update_manifest(session.run_dir, status="tokenized")
        model = FakeModel()

        def fake_fit(model, train, validation, *, on_epoch_end, **kwargs):
            history, epochs = [], []
            for epoch, loss in enumerate([3.0, 1.0, 2.0], 1):
                model.value = epoch
                metrics = {"epoch": epoch, "train_loss": loss, "validation_loss": loss}
                epochs.append(metrics)
                history.append({"step": epoch, "loss": loss})
                on_epoch_end(model, metrics, history)
            return history, {"epochs": epochs}

        with patch.object(workflow.model_code, "create_model", return_value=model) as factory, \
                patch.object(training, "fit", side_effect=fake_fit), \
                patch("torch.set_num_threads"):
            workflow.train_model(session)
        factory.assert_called_once_with("5m", seed=42, config_values=session.model_config)
        return session

    def test_unique_directories_and_separate_model_sizes(self):
        first, _ = storage.new_run("5m", "training", {})
        second, _ = storage.new_run("5m", "training", {})
        ten, _ = storage.new_run("10m", "evaluation", {})
        self.assertNotEqual(first, second)
        self.assertEqual(first.parent, self.root / "5m/training/runs")
        self.assertEqual(ten.parent, self.root / "10m/evaluation/runs")

    def test_new_prepared_files_are_read_but_previous_snapshot_is_unchanged(self):
        first = self.prepare()
        snapshots = {p: p.read_bytes() for p in (first.run_dir / "data").glob("*")}
        self.write_data(999)
        second = workflow.prepare_training("5m", self.settings, data_dir=self.data)
        self.assertNotEqual(first.run_dir, second.run_dir)
        self.assertEqual(len(first.sources), 60)
        self.assertEqual(len(second.sources), 61)
        self.assertTrue(all(path.read_bytes() == content for path, content in snapshots.items()))

    def test_full_prompts_are_loaded_exactly_without_rewriting_prepared_files(self):
        self.write_data(101)
        prepared = next(self.data.glob("*/*.json"))
        before = prepared.read_bytes()
        rows, sources = training.load_corpus(self.data)
        original = json.loads((self.root / "raw/episode_101.json").read_text())
        self.assertEqual(rows[0]["prompt"], original["steps"][0]["messages"][0]["content"])
        self.assertIn("# Additional decision rules", rows[0]["prompt"])
        self.assertIn("# BALROG Instruction Following", rows[0]["prompt"])
        self.assertEqual(prepared.read_bytes(), before)
        self.assertEqual(sources[0]["training_format"]["prompt"], workflow.prompts.FULL_FORMAT)
        self.assertEqual(sources[0]["original_trajectory"]["sha256"],
                         storage.sha256(self.root / "raw/episode_101.json"))

    def test_full_prompt_source_changes_fail_before_creating_a_run(self):
        self.write_data(101)
        (self.root / "raw/episode_101.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed since preparation"):
            workflow.prepare_training("5m", self.settings, data_dir=self.data)
        self.assertEqual(list(self.root.glob("5m/training/runs/*")), [])

    def test_missing_source_cannot_silently_use_a_compact_prompt(self):
        self.write_data(101)
        (self.root / "raw/episode_101.json").unlink()
        with self.assertRaisesRegex(ValueError, "unavailable"):
            training.load_corpus(self.data)
        rows, _ = training.load_corpus(self.data, input_format=workflow.prompts.COMPACT_FORMAT)
        self.assertEqual(rows[0]["prompt"], "Goal: place a table.\nAnswer:\n")

    def test_legacy_compact_runs_still_select_the_compact_gameplay_builder(self):
        self.settings["input_format"] = workflow.prompts.COMPACT_FORMAT
        session = self.trained_fake()
        prepared = evaluation.prepare_evaluation("5m", self.eval_settings)
        self.assertEqual(prepared.training_manifest["input_format"], workflow.prompts.COMPACT_FORMAT)
        self.assertEqual(prepared.test_examples, session.partitions["test"])

    def test_agent_format_is_saved_and_selected_for_gameplay(self):
        from test_gpt2_agent_prompt import observation

        original_write = self.write_data

        def write_public_observation(seed):
            original_write(seed)
            source = self.root / "raw" / f"episode_{seed}.json"
            episode = json.loads(source.read_text())
            step = episode["steps"][0]
            step["observation"] = observation()
            step["messages"][0]["content"] = workflow.prompts.build_prompt(
                episode["task"]["instruction"], step["observation"])
            source.write_text(json.dumps(episode))
            path = self.data / "place_table" / f"place_table_env_seed_{seed}_gen_seed_0.json"
            document = json.loads(path.read_text())
            document["source"]["sha256"] = storage.sha256(source)
            path.write_text(json.dumps(document))

        self.settings["input_format"] = workflow.prompts.AGENT_FORMAT
        with patch.object(self, "write_data", side_effect=write_public_observation):
            session = self.trained_fake()
        prepared = evaluation.prepare_evaluation("5m", self.eval_settings)
        self.assertEqual(prepared.training_manifest["input_format"], workflow.prompts.AGENT_FORMAT)
        self.assertEqual(prepared.test_examples, session.partitions["test"])
        self.assertIn("PLACE_TABLE costs 2 wood", prepared.test_examples[0]["prompt"])
        self.assertTrue((session.run_dir / "source_code/shared/prompt_formats/agent_prompt.py").is_file())
        original_hash = storage.sha256
        with patch.object(storage, "sha256", side_effect=lambda path:
                          "changed" if str(path).endswith("prompt_formats/agent_prompt.py") else original_hash(path)):
            with self.assertRaisesRegex(ValueError, "Prompt code differs"):
                evaluation.prepare_evaluation("5m", self.eval_settings)

    def test_full_prompt_evaluation_rejects_template_edits(self):
        session = self.trained_fake()
        original = storage.sha256

        def changed(path):
            return "changed" if str(path).endswith("templates/additional.txt") else original(path)

        with patch.object(storage, "sha256", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "differs from the saved run"):
                evaluation.prepare_evaluation("5m", self.eval_settings)

    def test_hash_split_has_no_overlap_and_is_stable_when_worlds_are_added(self):
        examples = [{"environment_seed": world} for world in range(200)]
        _, first = training.split_worlds(examples)
        _, second = training.split_worlds(examples + [{"environment_seed": 1000}])
        for name in first:
            self.assertTrue(set(first[name]) <= set(second[name]))
        self.assertFalse(set(first["train"]) & set(first["test"]))
        self.assertFalse(set(first["train"]) & set(first["validation"]))
        self.assertFalse(set(first["test"]) & set(first["validation"]))

    def test_tokenizer_receives_only_train_and_overflow_is_reported(self):
        session = self.prepare()
        session.model_config["n_positions"] = 2
        encoded = {"id": "example", "input_ids": [0, 3, 4, 1], "prompt_tokens": 2,
                   "target_tokens": 2, "source_bytes": 20}
        with patch.object(training, "train_tokenizer", return_value=FakeTokenizer()) as fit, \
                patch.object(training, "encode_example", return_value=encoded):
            with self.assertRaisesRegex(ValueError, "No examples or answers were truncated"):
                workflow.tokenize_training(session)
        self.assertIs(fit.call_args.args[0], session.partitions["train"])
        self.assertTrue((session.run_dir / "context_overflow.json").is_file())
        self.assertEqual(json.loads((session.run_dir / "manifest.json").read_text())["status"], "failed")

    def test_fresh_initialization_and_best_final_checkpoints_are_separate(self):
        session = self.trained_fake()
        self.assertEqual((session.run_dir / "checkpoints/best/model.safetensors").read_text(), "2")
        self.assertEqual((session.run_dir / "checkpoints/final/model.safetensors").read_text(), "3")
        manifest = json.loads((session.run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["best_epoch"], 2)
        with self.assertRaisesRegex(ValueError, "runs cannot be overwritten"):
            workflow.train_model(session)

    def test_latest_ignores_unfinished_runs_and_other_variant(self):
        session = self.trained_fake()
        storage.new_run("5m", "training", {})
        storage.new_run("10m", "training", {})
        selected, _ = storage.resolve_training_run("5m")
        self.assertEqual(selected, session.run_dir)
        with self.assertRaisesRegex(ValueError, "Нет завершённых"):
            storage.resolve_training_run("10m")

    def test_evaluation_uses_frozen_test_data_and_does_not_load_model_on_prepare(self):
        session = self.trained_fake()
        for path in self.data.glob("*/*.json"):
            path.write_text("changed since training")
        prepared = evaluation.prepare_evaluation("5m", self.eval_settings)
        self.assertIsNone(prepared.model)
        self.assertEqual(prepared.test_examples, session.partitions["test"])
        self.assertEqual(prepared.checkpoint_dir.name, "best")
        self.assertTrue(set(prepared.world_seeds) <= set(session.world_split["test"]))

    def test_evaluation_rejects_changed_checkpoint_before_loading(self):
        session = self.trained_fake()
        (session.run_dir / "checkpoints/best/tokenizer.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
            evaluation.prepare_evaluation("5m", self.eval_settings)

    def test_train_evaluation_uses_saved_train_examples(self):
        trained = self.trained_fake()
        settings = dict(self.eval_settings, evaluation_split='train', offline_scope='selected')
        prepared = evaluation.prepare_evaluation('5m', settings)
        self.assertEqual(prepared.world_seeds, trained.world_split['train'][:2])
        expected = [e for e in trained.partitions['train'] if e['environment_seed'] in prepared.world_seeds]
        self.assertEqual(prepared.test_examples, expected)
        self.assertIsNone(prepared.model)
        manifest = json.loads((prepared.run_dir / 'manifest.json').read_text())
        self.assertEqual(manifest['evaluation_split'], 'train')
        self.assertTrue(manifest['diagnostic_only'])

    def test_gameplay_cannot_use_train_or_validation_worlds(self):
        manifest = {"world_split": {"train": [1], "validation": [2], "test": [3, 4]}}
        for forbidden in [1, 2]:
            with self.assertRaisesRegex(ValueError, "cannot use"):
                evaluation.select_worlds(manifest, {"world_seeds": [forbidden]})
        self.assertEqual(evaluation.select_worlds(manifest, {"world_limit": 1}), [3])

    def test_training_notebooks_are_reset_and_all_notebook_code_compiles(self):
        notebooks = list((storage.STAGE_ROOT / "templates/experiment").rglob("*.ipynb"))
        self.assertEqual(len(notebooks), 4)
        for path in notebooks:
            notebook = json.loads(path.read_bytes())
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]))
                    if path.name == "01_train.ipynb":
                        self.assertIsNone(cell["execution_count"])
                        self.assertEqual(cell["outputs"], [])


if __name__ == "__main__":
    unittest.main()
