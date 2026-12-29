"""Exploration memory uses observed positions and visibility geometry, not hidden terrain."""

import copy
import unittest

import jax.numpy as jnp
from craftax.craftax_classic.constants import BlockType

from shared.config import load_experiment_config
from shared.environment import create_environment, reset_episode
from shared.observations import extract_observation, summarize_exploration
from shared.prompts.builder import render_exploration, render_observation


class ExplorationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = create_environment()
        _, state = reset_episode(load_experiment_config(), env=cls.env)
        cls.state = state.replace(map=state.map.at[1:-1, 1:-1].set(BlockType.GRASS.value))

    def observation(self, position=(8, 8)):
        return extract_observation(self.state.replace(player_position=jnp.array(position)))

    def moves(self, summary):
        return {move["action"]: move for move in summary["moves"]}

    def test_initial_view_and_predicted_new_cells(self):
        summary = summarize_exploration(self.observation())
        self.assertEqual(summary["observed_cells"], 81)
        self.assertEqual(summary["total_cells"], 256)
        self.assertEqual(summary["unique_positions"], 1)
        self.assertEqual(summary["recent_positions"], [[8, 8]])
        for move in summary["moves"]:
            self.assertEqual(move["status"], "PASSABLE")
            self.assertEqual(move["new_visible_cells"], 9)
            self.assertEqual(move["visits"], 0)

    def test_returning_to_old_view_has_no_new_cells(self):
        history = [{"observation_position": pos} for pos in ([8, 8], [8, 9], [8, 8], [8, 9])]
        observation = self.observation()
        summary = summarize_exploration(observation, history)
        moves = self.moves(summary)
        self.assertEqual(summary["observed_cells"], 90)
        self.assertEqual(summary["unique_positions"], 2)
        self.assertEqual(moves["RIGHT"]["visits"], 2)
        self.assertEqual(moves["RIGHT"]["new_visible_cells"], 0)
        self.assertEqual(moves["LEFT"]["visits"], 0)
        self.assertEqual(moves["LEFT"]["new_visible_cells"], 9)
        text = render_observation(observation, exploration=summary)
        self.assertIn("Exploration memory", text)
        self.assertIn("RIGHT: target=[8, 9]; visits=2", text)

    def test_waiting_and_duplicate_observations_do_not_count_as_arrivals(self):
        history = [{"observation_position": [8, 8]}] * 6
        history += [{"observation_position": [8, 9]}] * 4
        summary = summarize_exploration(self.observation(), history)
        self.assertEqual(summary["recent_positions"], [[8, 8], [8, 9], [8, 8]])
        self.assertEqual(self.moves(summary)["RIGHT"]["visits"], 1)
        alternating = [{"observation_position": [8, 8 + i % 2]} for i in range(25)]
        self.assertEqual(
            len(summarize_exploration(self.observation(), alternating)["recent_positions"]), 10
        )

    def test_border_does_not_count_fictional_cells_outside_the_map(self):
        summary = summarize_exploration(self.observation((1, 1)))
        self.assertEqual(summary["observed_cells"], 36)
        moves = self.moves(summary)
        for action in ("UP", "LEFT"):
            self.assertEqual(moves[action]["status"], "BLOCKED")
            self.assertIsNone(moves[action]["new_visible_cells"])
        self.assertEqual(moves["RIGHT"]["new_visible_cells"], 6)
        self.assertEqual(moves["DOWN"]["new_visible_cells"], 6)

    def test_hidden_terrain_and_unreceived_future_states_do_not_affect_memory(self):
        history = [
            {
                "observation": "Received view at [8, 8]",
                "state_before": {"position": [8, 8], "map": [[12345]]},
                "state_after": {"position": [1, 1]},  # Not a received observation.
            }
        ]
        summary = summarize_exploration(self.observation((8, 9)), history)
        self.assertEqual(summary["observed_cells"], 90)
        self.assertEqual(summary["recent_positions"], [[8, 8], [8, 9]])
        changed = copy.deepcopy(history)
        changed[0]["state_before"]["map"] = [[98765, 98765]]
        changed[0]["state_after"]["position"] = [14, 14]
        hidden_state = self.state.replace(map=self.state.map.at[1, 1].set(BlockType.TREE.value))
        hidden_observation = extract_observation(
            hidden_state.replace(player_position=jnp.array([8, 9]))
        )
        self.assertEqual(summary, summarize_exploration(hidden_observation, changed))
        unreceived = {"observation": None, "state_before": {"position": [1, 1]}}
        self.assertEqual(
            summary, summarize_exploration(self.observation((8, 9)), [unreceived, *history])
        )

    def test_hazards_and_sleeping_are_not_exploration_options(self):
        arrows = self.state.arrows.replace(
            position=self.state.arrows.position.at[0].set(jnp.array([8, 6])),
            mask=self.state.arrows.mask.at[0].set(True),
        )
        state = self.state.replace(
            map=self.state.map.at[8, 9].set(BlockType.LAVA.value),
            arrows=arrows,
            arrow_directions=self.state.arrow_directions.at[0].set(jnp.array([0, 1])),
        )
        moves = self.moves(summarize_exploration(extract_observation(state)))
        for action in ("LEFT", "RIGHT"):
            self.assertEqual(moves[action]["status"], "HAZARDOUS")
            self.assertIsNone(moves[action]["new_visible_cells"])
        sleeping = extract_observation(self.state.replace(is_sleeping=jnp.array(True)))
        for move in summarize_exploration(sleeping)["moves"]:
            self.assertEqual(move["status"], "SLEEPING")
            self.assertIsNone(move["new_visible_cells"])

    def test_rendered_exploration_geometry_does_not_include_threat_predictions(self):
        state = self.state.replace(
            arrows=self.state.arrows.replace(
                position=self.state.arrows.position.at[0].set(jnp.array([8, 6])),
                mask=jnp.zeros_like(self.state.arrows.mask).at[0].set(True),
            ),
            arrow_directions=self.state.arrow_directions.at[0].set(jnp.array([0, 1])),
        )
        clear = state.replace(arrows=state.arrows.replace(mask=jnp.zeros_like(state.arrows.mask)))
        with_arrow = summarize_exploration(extract_observation(state))
        without_arrow = summarize_exploration(extract_observation(clear))
        self.assertEqual(self.moves(with_arrow)["LEFT"]["new_view_cells"], 9)
        self.assertEqual(render_exploration(with_arrow), render_exploration(without_arrow))
        self.assertIn("reveals 9 new map cells", render_exploration(with_arrow))
        self.assertNotIn("HAZARDOUS", render_exploration(with_arrow))

    def test_new_episode_does_not_inherit_exploration_from_previous_episode(self):
        observation = self.observation()
        initial = summarize_exploration(observation)
        summarize_exploration(observation, [{"observation_position": [1, 1]}])
        self.assertEqual(summarize_exploration(observation), initial)

    def test_last_action_feedback_reports_turning_without_exposing_full_state(self):
        history = [
            {
                "observation_position": [8, 8],
                "executed_action": "RIGHT",
                "state_before": {
                    "position": [8, 8],
                    "facing": "UP",
                    "inventory": {"wood": 1},
                    "map": [[12345]],
                },
                "state_after": {
                    "position": [8, 8],
                    "facing": "RIGHT",
                    "inventory": {"wood": 1},
                    "entities": [98765],
                },
            }
        ]
        summary = summarize_exploration(self.observation(), history)
        self.assertEqual(
            summary["last_action_result"],
            {
                "action": "RIGHT",
                "position_before": [8, 8],
                "position_after": [8, 8],
                "facing_before": "UP",
                "facing_after": "RIGHT",
                "inventory_change": {},
            },
        )
        text = render_observation(self.observation(), exploration=summary)
        self.assertNotIn("12345", text)
        self.assertNotIn("98765", text)
        self.assertIn("Last executed action: RIGHT", text)
        self.assertIn("facing UP -> RIGHT", text)
        # A failed generation is not a new executed action.
        history.append({"observation_position": [8, 8], "executed_action": None})
        self.assertEqual(summarize_exploration(self.observation(), history), summary)
