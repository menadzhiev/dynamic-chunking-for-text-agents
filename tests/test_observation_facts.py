"""Diagnostic observation facts agree with Craftax; the base prompt stays minimal."""

import unittest

import jax
import jax.numpy as jnp
from craftax.craftax_classic import game_logic
from craftax.craftax_classic.constants import DIRECTIONS, Action, BlockType

from shared.config import load_experiment_config
from shared.environment import create_environment, reset_episode
from shared.observations import (
    CRAFTING_RECIPES,
    extract_observation,
    summarize_crafting,
    visible_objects,
)
from shared.prompts.builder import relative_position, render_observation


class ObservationFactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = create_environment()
        _, state = reset_episode(load_experiment_config(), env=cls.env)
        cls.state = state.replace(map=state.map.at[1:-1, 1:-1].set(BlockType.GRASS.value))

    def test_every_resource_and_station_at_the_view_edges_is_listed(self):
        placements = {
            "TREE": [(8, 7), (4, 4)],
            "CRAFTING_TABLE": [(4, 12)],
            "STONE": [(12, 4)],
            "IRON": [(12, 12)],
            "COAL": [(7, 7)],
            "DIAMOND": [(7, 8)],
            "FURNACE": [(7, 9)],
            "WATER": [(8, 9)],
            "PLANT": [(9, 9)],
            "RIPE_PLANT": [(9, 8)],
        }
        terrain = self.state.map.at[3, 8].set(BlockType.IRON.value)  # Outside the view.
        for name, positions in placements.items():
            for row, col in positions:
                terrain = terrain.at[row, col].set(BlockType[name].value)
        observation = extract_observation(self.state.replace(map=terrain))
        objects = visible_objects(observation)
        for name, positions in placements.items():
            self.assertEqual({tuple(pos) for pos in objects[name]}, set(positions))
        text = render_observation(observation)
        self.assertIn("Symbolic map 9x9", text)
        for name in ("iron", "crafting_table", "tree"):
            self.assertIn(name, text)
        self.assertIn("IRON: count=1; coordinates [y, x]=[[12, 12]]", text)
        self.assertIn("CRAFTING_TABLE: count=1; coordinates [y, x]=[[4, 12]]", text)

    def test_crafting_availability_matches_native_recipes_and_diagonal_adjacency(self):
        for table in ((8, 9), (9, 9), (8, 10), (8, 8), None):
            for wood, stone, coal, iron, furnace in (
                (1, 1, 1, 1, True),
                (0, 1, 1, 1, True),
                (1, 0, 1, 1, True),
                (1, 1, 1, 1, False),
            ):
                terrain = self.state.map
                if table is not None:
                    terrain = terrain.at[table].set(BlockType.CRAFTING_TABLE.value)
                if furnace:
                    terrain = terrain.at[9, 8].set(BlockType.FURNACE.value)
                state = self.state.replace(
                    map=terrain,
                    inventory=self.state.inventory.replace(
                        wood=wood, stone=stone, coal=coal, iron=iron, wood_pickaxe=1
                    ),
                )
                facts = summarize_crafting(extract_observation(state))
                for option in facts["options"]:
                    action = option["action"]
                    with self.subTest(
                        table=table, wood=wood, stone=stone, furnace=furnace, action=action
                    ):
                        after = game_logic.do_crafting(state, Action[action].value)
                        item = action.removeprefix("MAKE_").lower()
                        crafted = int(getattr(after.inventory, item)) > int(
                            getattr(state.inventory, item)
                        )
                        self.assertEqual(option["available"], crafted)
                self.assertEqual(len(facts["options"]), len(CRAFTING_RECIPES))

    def test_station_memory_uses_observed_objects_and_invalidates_removed_stations(self):
        state = self.state.replace(map=self.state.map.at[8, 9].set(BlockType.CRAFTING_TABLE.value))
        first = extract_observation(state)
        frame = {"observation_position": [8, 8], "visible_objects": visible_objects(first)}
        far = extract_observation(state.replace(player_position=jnp.array([8, 14])))
        facts = summarize_crafting(far, [frame])
        self.assertEqual(
            facts["known_stations"]["CRAFTING_TABLE"], [{"position": [8, 9], "visible": False}]
        )
        self.assertFalse(facts["adjacent_table"])
        self.assertFalse(any(option["available"] for option in facts["options"]))
        gone = extract_observation(self.state)
        removed_frame = {"observation_position": [8, 8], "visible_objects": visible_objects(gone)}
        self.assertEqual(summarize_crafting(gone, [frame])["known_stations"]["CRAFTING_TABLE"], [])
        self.assertEqual(
            summarize_crafting(far, [frame, removed_frame])["known_stations"]["CRAFTING_TABLE"], []
        )

    def test_hidden_station_is_not_reported_or_used_for_crafting(self):
        observation = extract_observation(self.state)
        hidden = extract_observation(
            self.state.replace(map=self.state.map.at[3, 8].set(BlockType.CRAFTING_TABLE.value))
        )
        self.assertEqual(visible_objects(observation), visible_objects(hidden))
        self.assertEqual(summarize_crafting(observation), summarize_crafting(hidden))
        self.assertEqual(summarize_crafting(observation)["known_stations"]["CRAFTING_TABLE"], [])

    def test_relative_positions_agree_with_engine_axes_regardless_of_facing(self):
        for facing in (Action.UP, Action.LEFT, Action.DOWN, Action.RIGHT):
            observation = extract_observation(
                self.state.replace(
                    player_direction=jnp.array(facing.value),
                    map=self.state.map.at[9, 6].set(BlockType.TREE.value),
                )
            )
            player = observation.position
            for action in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
                target = tuple(int(p + d) for p, d in zip(player, DIRECTIONS[action.value]))
                self.assertEqual(relative_position(player, target), f"{action.name} 1")
            self.assertEqual(relative_position(player, player), "HERE")

    def test_detailed_observation_exposes_resources_and_crafting_without_weapon_crafting_advice(self):
        state = self.state.replace(map=self.state.map.at[4, 12].set(BlockType.IRON.value))
        text = render_observation(extract_observation(state))
        self.assertIn("iron", text)
        self.assertIn("Symbolic map 9x9", text)
        self.assertIn("IRON: count=1; coordinates [y, x]=[[4, 12]]", text)
        self.assertIn("[4, 12]: UP 4 + RIGHT 4", text)
        self.assertIn("Crafting now", text)
        self.assertIn("MAKE_WOOD_PICKAXE: UNAVAILABLE", text)
        self.assertIn("Immediate movement options", text)
        for forbidden in ("MAKE_WOOD_SWORD", "MAKE_STONE_SWORD", "MAKE_IRON_SWORD"):
            self.assertNotIn(forbidden, text)

    def arrow_state(self, position, direction):
        return self.state.replace(
            mob_map=jnp.zeros_like(self.state.mob_map),
            zombies=self.state.zombies.replace(mask=jnp.zeros_like(self.state.zombies.mask)),
            skeletons=self.state.skeletons.replace(mask=jnp.zeros_like(self.state.skeletons.mask)),
            cows=self.state.cows.replace(mask=jnp.zeros_like(self.state.cows.mask)),
            arrows=self.state.arrows.replace(
                position=self.state.arrows.position.at[0].set(jnp.array(position)),
                mask=jnp.zeros_like(self.state.arrows.mask).at[0].set(True),
            ),
            arrow_directions=self.state.arrow_directions.at[0].set(jnp.array(direction)),
        )

    def test_visible_arrow_predictions_match_native_movement_and_damage(self):
        for position, direction in (((8, 7), (0, 1)), ((7, 9), (1, 0)), ((8, 7), (0, -1))):
            state = self.arrow_state(position, direction)
            observation = extract_observation(state)
            for move in observation.movement_options:
                with self.subTest(arrow=position, direction=direction, action=move["action"]):
                    _, after, _, _, _ = self.env.step(
                        jax.random.PRNGKey(0),
                        state,
                        Action[move["action"]].value,
                        self.env.default_params,
                    )
                    hit = int(after.player_health) == int(state.player_health) - 2
                    self.assertEqual(move["incoming_arrow"], hit)
            if direction == (0, -1):
                # Crossing an arrow's old cell is not the same as its next cell.
                left = next(m for m in observation.movement_options if m["action"] == "LEFT")
                self.assertIn("arrows", left["entities"])
                self.assertFalse(left["incoming_arrow"])

    def test_blocked_turn_does_not_dodge_but_perpendicular_movement_does(self):
        state = self.arrow_state((8, 7), (0, 1))
        blocked = state.replace(map=state.map.at[7, 8].set(BlockType.STONE.value))
        for current, expected_health in ((state, 9), (blocked, 7)):
            observation = extract_observation(current)
            up = next(m for m in observation.movement_options if m["action"] == "UP")
            self.assertEqual(up["incoming_arrow"], expected_health == 7)
            _, after, _, _, _ = self.env.step(
                jax.random.PRNGKey(0), current, Action.UP.value, self.env.default_params
            )
            self.assertEqual(int(after.player_health), expected_health)
        text = render_observation(extract_observation(blocked))
        self.assertIn("arrows at [8, 7]; direction [dy, dx]=[0, 1]", text)
        self.assertIn("next cell=[8, 8]", text)
        self.assertIn("hits if you stay this step=YES", text)
        self.assertIn("visible arrow hits resulting cell this step=YES", text)

    def test_far_visible_arrow_direction_is_exposed_but_hidden_arrows_are_not(self):
        state = self.arrow_state((8, 4), (0, 1))
        observation = extract_observation(state)
        arrow = next(e for e in observation.entities if e["kind"] == "arrows")
        self.assertEqual(arrow["direction"], (0, 1))
        self.assertEqual(arrow["next_position"], (8, 5))
        text = render_observation(observation)
        self.assertIn("arrows at [8, 4]; direction [dy, dx]=[0, 1]", text)
        self.assertIn("next cell=[8, 5]", text)
        hidden = self.arrow_state((3, 8), (1, 0))
        empty = hidden.replace(
            arrows=hidden.arrows.replace(mask=jnp.zeros_like(hidden.arrows.mask))
        )
        self.assertEqual(extract_observation(hidden), extract_observation(empty))

    def test_cow_restores_food_then_necessities_allow_gradual_health_recovery(self):
        state = self.state.replace(
            player_health=jnp.array(5),
            player_food=jnp.array(3),
            player_recover=jnp.array(0.0),
            player_direction=jnp.array(Action.RIGHT.value),
            cows=self.state.cows.replace(
                position=self.state.cows.position.at[0].set(jnp.array([8, 9])),
                health=jnp.zeros_like(self.state.cows.health).at[0].set(1),
                mask=jnp.zeros_like(self.state.cows.mask).at[0].set(True),
            ),
        )
        after = game_logic.do_action(
            jax.random.PRNGKey(0), state, Action.DO.value, self.env.static_env_params
        )
        self.assertEqual(int(after.player_food), 9)
        self.assertEqual(int(after.player_health), 5)
        for _ in range(26):
            after = game_logic.update_player_intrinsics(after, Action.NOOP.value)
        self.assertEqual(int(after.player_health), 6)
