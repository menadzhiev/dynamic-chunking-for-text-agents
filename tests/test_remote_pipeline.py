"""Real SDK requests use a mock transport and execute only validated final actions."""

from importlib import import_module
import unittest
from unittest.mock import patch

import jax.numpy as jnp
from craftax.craftax_classic.constants import Action, BlockType
from api_fixture import ApiFixture

from shared.config import get_task, load_experiment_config
from shared.environment import create_environment, reset_episode
from shared.experiments import run_experiment
from shared.observations import extract_observation
from shared.prompts.builder import render_map
from shared.trajectories import agent_step, run_episode

ImmersDeepSeek = import_module("tasks.01_zero_shot.prod.trajectory_collection.immers_deepseek").ImmersDeepSeek


class RemotePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = create_environment()
        cls.config = load_experiment_config()

    def model(self, fixture):
        client = fixture.client()
        self.addCleanup(client.close)
        return ImmersDeepSeek(client=client, min_request_interval=0)

    def test_each_assignment_goal_is_detected_after_its_native_action(self):
        cases = (
            ("place_table", "PLACE_TABLE", {"wood": 2}, BlockType.GRASS),
            ("make_wood_pickaxe", "MAKE_WOOD_PICKAXE", {"wood": 1}, BlockType.GRASS),
            ("collect_stone", "DO", {"wood_pickaxe": 1}, BlockType.STONE),
            ("make_stone_pickaxe", "MAKE_STONE_PICKAXE", {"wood": 1, "stone": 1}, BlockType.GRASS),
            ("collect_iron", "DO", {"stone_pickaxe": 1}, BlockType.IRON),
        )
        for name, action, inventory, front in cases:
            with self.subTest(task=name):
                config = {**self.config, "task": name}
                key, state = reset_episode(config, env=self.env)
                state = state.replace(
                    map=state.map.at[1:-1, 1:-1].set(BlockType.GRASS.value)
                        .at[8, 9].set(front.value)
                        .at[9, 8].set(BlockType.CRAFTING_TABLE.value),
                    player_direction=jnp.array(Action.RIGHT.value),
                    inventory=state.inventory.replace(**inventory),
                    mob_map=jnp.zeros_like(state.mob_map),
                    zombies=state.zombies.replace(mask=jnp.zeros_like(state.zombies.mask)),
                    skeletons=state.skeletons.replace(mask=jnp.zeros_like(state.skeletons.mask)),
                    cows=state.cows.replace(mask=jnp.zeros_like(state.cows.mask)),
                    arrows=state.arrows.replace(mask=jnp.zeros_like(state.arrows.mask)),
                )
                fixture = ApiFixture([action])
                _, _, record = agent_step(
                    state, key, get_task(config), [], config, self.model(fixture),
                    env=self.env, params=self.env.default_params,
                )
                self.assertIsNone(record["error"])
                self.assertTrue(record["success"])
                self.assertTrue(record["episode_done"])
                self.assertEqual(record["stop_reason"], "success")
                self.assertIn(get_task(config)["instruction"], record["messages"][0]["content"])

    def test_final_action_remains_authoritative_when_explanation_mentions_another(self):
        fixture = ApiFixture(mode="action_mismatch")
        episode, _ = run_episode(
            {**self.config, "max_steps": 1}, self.model(fixture), env=self.env, verbose=False,
        )
        step = episode["steps"][0]
        self.assertEqual(step["executed_action"], "UP")
        self.assertIsNone(step["error"])
        self.assertEqual(step["stop_reason"], "step_limit")

    def test_right_then_do_turns_and_mines_the_front_stone(self):
        key, state = reset_episode(self.config, env=self.env)
        state = state.replace(
            map=state.map.at[8, 9].set(BlockType.STONE.value),
            inventory=state.inventory.replace(wood_pickaxe=1),
            player_direction=jnp.array(Action.UP.value),
        )
        fixture = ApiFixture(["RIGHT", "DO"])
        model = self.model(fixture)
        history = []
        for _ in range(2):
            state, key, record = agent_step(
                state, key, {"instruction": "Collect iron.", "achievement": "COLLECT_IRON"},
                history, self.config, model, env=self.env, params=self.env.default_params,
            )
            history.append(record)
            self.assertIsNone(record["error"])
        self.assertEqual(history[0]["state_after"]["position"], [8, 8])
        self.assertEqual(history[0]["state_after"]["facing"], "RIGHT")
        self.assertEqual(int(state.map[8, 9]), BlockType.PATH.value)
        self.assertEqual(int(state.inventory.stone), int(history[0]["state_before"]["inventory"]["stone"]) + 1)
        prompt = fixture.chat_bodies[1]["messages"][0]["content"]
        self.assertIn("Requested action: RIGHT; executed: RIGHT", prompt)
        self.assertIn("facing UP -> RIGHT", prompt)
        self.assertIn("Crafting now", prompt)
        self.assertIn("Last executed action: RIGHT", prompt)

    def test_full_series_retains_replies_actions_and_usage(self):
        fixture = ApiFixture(["UP", "LEFT", "DO", "LEFT", "DOWN", "DO", "PLACE_TABLE"])
        experiment, episode, _ = run_experiment(
            {**self.config, "task": "place_table", "environment_seed": 0, "max_steps": 20},
            self.model(fixture), env=self.env, verbose=False,
        )
        self.assertTrue(episode["summary"]["success"])
        self.assertEqual(episode["summary"]["num_actions"], 7)
        self.assertIsNone(episode["artifact_path"])
        self.assertIs(experiment["episodes"][0], episode)
        for record, body in zip(episode["steps"], fixture.chat_bodies):
            self.assertEqual(record["messages"], body["messages"])
            self.assertIn("<action>DO</action>", record["thinking"])
            self.assertEqual(body["reasoning_effort"], "low")
            self.assertEqual(body["max_tokens"], self.config["generation"]["max_tokens"])
        self.assertEqual(episode["summary"]["measurements"]["tokens"]["prompt"], 7 * 123)
        self.assertIsNone(episode["summary"]["total_cost"])

    def test_unfinished_thinking_or_server_error_never_executes_an_action(self):
        for mode, kind in (("incomplete", "invalid_response"), ("unavailable", "interrupted"),
                           ("wrong_model", "interrupted"), ("repair", "invalid_response")):
            with self.subTest(mode=mode):
                fixture = ApiFixture(mode=mode)
                adapter = import_module("tasks.01_zero_shot.prod.trajectory_collection.immers_deepseek.model")
                with patch.object(adapter.time, "sleep", side_effect=KeyboardInterrupt):
                    episode, _ = run_episode(
                        self.config, self.model(fixture), env=self.env, verbose=False,
                    )
                record = episode["steps"][0]
                self.assertEqual(record["error"]["kind"], kind)
                self.assertIsNone(record["executed_action"])
                self.assertEqual(record["state_before"], record["state_after"])
                self.assertEqual(len(fixture.chat_bodies), 1)

    def test_optional_format_repair_preserves_the_original_response(self):
        fixture = ApiFixture(["LEFT"], mode="reasoning_typo")
        episode, _ = run_episode(
            {**self.config, "max_steps": 1, "allow_format_repair": True},
            self.model(fixture), env=self.env, verbose=False,
        )
        record = episode["steps"][0]
        self.assertEqual(record["executed_action"], "LEFT")
        self.assertIn("</reason>", record["response"])
        self.assertIn("</reasoning>", record["normalized_final_response"])

    def test_selected_history_and_complete_map_reach_the_api(self):
        fixture = ApiFixture(["NOOP", "NOOP"])
        episode, _ = run_episode(
            {**self.config, "max_steps": 2, "history_steps": 1},
            self.model(fixture), env=self.env, verbose=False,
        )
        self.assertIn("Previous reasoning: Test decision.", fixture.chat_bodies[1]["messages"][0]["content"])
        _, state = reset_episode(self.config, env=self.env)
        self.assertIn(render_map(extract_observation(state)), fixture.chat_bodies[0]["messages"][0]["content"])
        for record in episode["steps"]:
            prompt = record["messages"][0]["content"]
            for heading in ("Episode Instruction", "Current Observation", "Recent Dialog Context",
                            "Available Actions", "Game Mechanics", "Output Contract"):
                self.assertIn("## " + heading, prompt)
            self.assertNotIn("{{", prompt)
            self.assertNotIn("Safety Requirements", prompt)

    def test_zero_history_excludes_explanations_but_retains_observation_memory(self):
        fixture = ApiFixture(["NOOP", "NOOP"])
        episode, _ = run_episode(
            {**self.config, "max_steps": 2, "history_steps": 0},
            self.model(fixture), env=self.env, verbose=False,
        )
        prompt = fixture.chat_bodies[1]["messages"][0]["content"]
        self.assertIn("No previous steps in this episode.", prompt)
        self.assertNotIn("Previous reasoning:", prompt)
        self.assertIn("Exploration memory", prompt)
        self.assertIn("Last executed action: NOOP", prompt)
        self.assertIsNotNone(episode["steps"][1]["exploration"])
