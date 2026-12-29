"""Configuration loading is independent of cwd and validates runnable API settings."""

import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from shared.config import DEFAULT_CONFIG_PATH, load_experiment_config, load_task_catalog, validate_config


class ConfigTests(unittest.TestCase):
    def test_default_config_loads_outside_the_project_directory(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                config = load_experiment_config()
            finally:
                os.chdir(previous)
        self.assertEqual(DEFAULT_CONFIG_PATH.name, "config.yaml")
        self.assertEqual(DEFAULT_CONFIG_PATH.parent.name, "01_zero_shot")
        self.assertEqual(config["generation"]["reasoning_effort"], "low")
        self.assertEqual(len(load_task_catalog()), 5)

    def test_invalid_runtime_settings_are_rejected(self):
        for changes in ({"max_steps": 0}, {"history_steps": -1}, {"environment_seed": True},
                        {"generation_seed": 2**32}, {"task": "unknown"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config({**load_experiment_config(), **changes})
        for changes in ({"max_tokens": 0}, {"reasoning_effort": "unknown"}, {"temperature": -1},
                        {"temperature": float("nan")}, {"top_p": 0}, {"top_p": 2}):
            config = deepcopy(load_experiment_config())
            config["generation"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config(config)
