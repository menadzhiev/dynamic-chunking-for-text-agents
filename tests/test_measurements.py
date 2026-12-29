"""API usage, byte counts, optional text tokenizers, and native costs stay distinct."""

import contextlib
import io
import tempfile
import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

from api_fixture import ApiFixture, ScriptedModel

from shared.config import load_experiment_config
from shared.environment import create_environment, transition_cost
from shared.experiments import run_experiment
from shared.measurements import measure_step, summarize_measurements
from shared.trajectories import run_episode

ImmersDeepSeek = import_module("tasks.01_zero_shot.prod.trajectory_collection.immers_deepseek").ImmersDeepSeek


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = create_environment()
        cls.config = {**load_experiment_config(), "max_steps": 2}

    def test_api_usage_is_retained_without_inventing_fragment_token_counts(self):
        fixture = ApiFixture(["NOOP", "NOOP"])
        with fixture.client() as client:
            episode, _ = run_episode(
                self.config, ImmersDeepSeek(client=client, min_request_interval=0), env=self.env, verbose=False,
            )
        summary = episode["summary"]
        self.assertIsNone(episode["artifact_path"])
        self.assertIsNone(episode["model_info"]["training"])
        self.assertEqual(summary["measurements"]["tokens"]["total"], 280)
        self.assertEqual(summary["measurements"]["tokens"]["native_reasoning"], 8)
        self.assertIsNone(summary["total_cost"])
        self.assertEqual(summary["measurements"]["measurement_errors"], 0)
        for step in episode["steps"]:
            measured = step["measurements"]
            self.assertIsNone(measured["tokens"]["reasoning"])
            self.assertEqual(measured["bytes"]["reasoning"], len("Test decision."))
            self.assertEqual(measured["bytes"]["thinking"], len(step["thinking"].encode("utf-8")))
            self.assertIsNone(measured["bytes_per_token"]["reasoning"])
            self.assertIsNotNone(step["generation_seed"])
        self.assertEqual(len(fixture.requests), 2)

    def test_optional_counter_failure_preserves_actions_and_api_usage(self):
        fixture = ApiFixture(["NOOP", "NOOP"])
        with fixture.client() as client:
            model = ImmersDeepSeek(client=client, min_request_interval=0)
            model.count_tokens = Mock(side_effect=ValueError("Counter unavailable"))
            episode, _ = run_episode(self.config, model, env=self.env, verbose=False)
        self.assertEqual(episode["summary"]["num_actions"], 2)
        for step in episode["steps"]:
            self.assertIsNone(step["error"])
            self.assertTrue(step["measurements"]["errors"])
            self.assertIsNone(step["measurements"]["tokens"]["reasoning"])
            self.assertEqual(step["measurements"]["tokens"]["prompt"], 123)

    def test_cost_is_taken_from_state_or_info_without_inventing_penalties(self):
        cost = transition_cost(SimpleNamespace(cost=0.5), {"cost": 99})
        self.assertEqual(
            cost, {"cost": 0.5, "cost_source": "state.cost", "constraint_violation": True}
        )
        self.assertEqual(transition_cost(object(), {"cost": 0})["constraint_violation"], False)
        self.assertIsNone(transition_cost(SimpleNamespace(player_health=1), {})["cost"])
        with self.assertRaises(ValueError):
            transition_cost(object(), {"cost": float("nan")})

    def test_cost_totals_use_executed_steps_and_count_violating_steps(self):
        base = self.env

        class CostEnv:
            static_env_params = base.static_env_params
            default_params = base.default_params

            def reset(self, *args):
                return base.reset(*args)

            def step(self, *args):
                obs, state, reward, done, info = base.step(*args)
                return (
                    obs,
                    state,
                    reward,
                    done,
                    {**info, "cost": 0.5 if int(state.timestep) == 1 else 0},
                )

        with tempfile.TemporaryDirectory() as directory:
            episode, _ = run_episode(
                self.config, ScriptedModel(), env=CostEnv(), verbose=False
            )
        summary = episode["summary"]
        self.assertEqual(summary["total_cost"], 0.5)
        self.assertEqual(summary["cost_measured_steps"], 2)
        self.assertEqual(summary["constraint_violations"], 1)
        self.assertEqual(summary["constraint_violation_rate"], 0.5)
        self.assertEqual(summary["total_reward"], sum(s["reward"] for s in episode["steps"]))

    def test_no_usage_or_partial_counts_are_not_reported_as_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            episode, _ = run_episode(
                self.config, ScriptedModel(), env=self.env, verbose=False
            )
        self.assertIsNone(episode["summary"]["measurements"]["tokens"]["prompt"])
        self.assertEqual(episode["summary"]["measurements"]["tokens"]["thinking"], 0)
        steps = [{"measurements": {"tokens": {"prompt": 10}}}, {}]
        measured = summarize_measurements(steps)
        self.assertIsNone(measured["tokens"]["prompt"])
        self.assertEqual(measured["measured_steps_tokens"]["prompt"], 1)

    def test_utf8_and_dynamic_chunks_are_measured_in_separate_units(self):
        record = {
            "messages": [{"content": "Hello"}],
            "response": "café",
            "reasoning": "café",
            "predicted_action": "NOOP",
        }
        generated = {
            "thinking": None,
            "text_tokens": {"reasoning": 2},
            "text_chunks": {"reasoning": 1},
        }
        measured = measure_step(record, generated, object())
        self.assertEqual(measured["bytes"]["reasoning"], 5)
        self.assertEqual(measured["bytes_per_token"]["reasoning"], 2.5)
        self.assertEqual(measured["bytes_per_chunk"]["reasoning"], 5)
        self.assertIsNone(measured["tokens"]["prompt"])

    def test_interruption_during_counting_preserves_generated_reply_and_action(self):
        model = ScriptedModel()
        model.count_tokens = Mock(side_effect=KeyboardInterrupt)
        with tempfile.TemporaryDirectory() as directory:
            episode, _ = run_episode(
                self.config, model, env=self.env, verbose=False
            )
            saved = episode
        self.assertEqual(saved["summary"]["stop_reason"], "interrupted")
        self.assertEqual(saved["summary"]["num_actions"], 1)
        self.assertIn("Test decision.", saved["steps"][0]["response"])

    def test_episode_number_is_printed_and_retained(self):
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(log):
            _, episode, _ = run_experiment(
                {**self.config, "max_steps": 1},
                ScriptedModel(),
                env=self.env,
                environment_seeds=[100, 101],
            )
        self.assertIn("Episode 1/2", log.getvalue())
        self.assertIn("Episode 2/2", log.getvalue())
        self.assertIn("=" * 72, log.getvalue())
        self.assertEqual(episode["episode_index"], 2)
        self.assertEqual(episode["episode_count"], 2)
