"""Experiment plans retain every episode in memory without creating output files."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from api_fixture import ScriptedModel

from shared.config import load_experiment_config
from shared.environment import create_environment
from shared.experiments import run_experiment


class ExperimentTests(unittest.TestCase):
    def test_runner_retains_every_task_seed_pair_without_writing(self):
        with tempfile.TemporaryDirectory() as root, patch('pathlib.Path.mkdir') as mkdir:
            experiment, last, _ = run_experiment(
                {**load_experiment_config(), "max_steps": 1},
                ScriptedModel(),
                tasks=["place_table", "collect_stone"],
                environment_seeds=[100, 101],
                env=create_environment(),
                verbose=False,
            )
            mkdir.assert_not_called()
            self.assertEqual(list(Path(root).iterdir()), [])
        self.assertEqual(len(experiment["planned_runs"]), 4)
        self.assertEqual(len(experiment["episodes"]), 4)
        self.assertIs(experiment["episodes"][-1], last)
        self.assertEqual(len({e["episode_id"] for e in experiment["episodes"]}), 4)
        self.assertEqual({e["config"]["task"] for e in experiment["episodes"]},
                         {"place_table", "collect_stone"})
        self.assertTrue(all(e["status"] == "finished" for e in experiment["episodes"]))
        self.assertTrue(all(e["artifact_path"] is None for e in experiment["episodes"]))
        self.assertEqual(last["summary"]["num_actions"], 1)

    def test_duplicate_or_empty_plans_are_rejected_before_generation(self):
        model = ScriptedModel()
        for options in ({"environment_seeds": [100, 100]}, {"tasks": []}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                run_experiment(load_experiment_config(), model, **options)
        self.assertEqual(model.messages, [])
