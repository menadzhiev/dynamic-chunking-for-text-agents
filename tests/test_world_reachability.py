"""Reachability certificates replay actual Craftax mechanics without API requests or survival dynamics."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Action, BlockType

from shared.environment import create_environment, reset_episode
from shared.worlds import reachability


class ReachabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = create_environment()
        _, cls.initial = reset_episode({"environment_seed": 100}, env=cls.env)
        cls.verifier = reachability.StaticVerifier(cls.env.static_env_params)

    def world(self, cells, *, facing=Action.UP):
        terrain = np.full((16, 16), BlockType.OUT_OF_BOUNDS.value, dtype=np.int32)
        terrain[8, 8] = BlockType.PATH.value
        for position, block in cells.items():
            terrain[position] = block.value
        return self.initial.replace(
            map=jnp.asarray(terrain), player_position=jnp.array([8, 8]),
            player_direction=jnp.array(facing.value),
        )

    def assert_verified(self, state, plan):
        with patch("socket.socket.connect", side_effect=AssertionError("No network allowed")):
            self.verifier.verify(state, plan)
        self.assertTrue(all(w["verified_with_craftax"] for w in plan["witnesses"]))

    def test_stone_opens_access_to_the_fourth_tree_before_the_stone_pickaxe(self):
        state = self.world({
            (7, 8): BlockType.TREE, (6, 8): BlockType.TREE, (5, 8): BlockType.TREE,
            (8, 9): BlockType.STONE, (8, 10): BlockType.TREE, (8, 11): BlockType.IRON,
        })
        plan = reachability.plan_reachability(state)
        self.assertEqual(plan["bare_hand_reachable_wood"], 3)
        self.assertTrue(plan["all_tasks_reachable"])
        self.assert_verified(state, plan)
        actions = plan["witnesses"][0]["actions"]
        wood = actions.index("MAKE_WOOD_PICKAXE")
        stone = actions.index("MAKE_STONE_PICKAXE")
        self.assertLess(wood, plan["tasks"]["collect_stone"]["action_count"] - 1)
        self.assertLess(stone, plan["tasks"]["collect_iron"]["action_count"] - 1)
        self.assertEqual(actions.count("PLACE_TABLE"), 1)

    def test_global_quantities_do_not_make_trees_behind_stone_accessible_without_tools(self):
        state = self.world({
            (7, 8): BlockType.TREE, (6, 8): BlockType.TREE,
            (8, 9): BlockType.STONE, (8, 10): BlockType.TREE,
            (8, 11): BlockType.TREE, (8, 12): BlockType.IRON,
        })
        plan = reachability.plan_reachability(state)
        self.assertEqual(plan["bare_hand_reachable_wood"], 2)
        self.assertTrue(plan["tasks"]["place_table"]["reachable"])
        for task in ("make_wood_pickaxe", "collect_stone", "make_stone_pickaxe", "collect_iron"):
            self.assertEqual(plan["tasks"][task]["status"], "unreachable")
        self.assert_verified(state, plan)

    def test_water_and_lava_can_be_crossed_by_reclaiming_a_placed_stone(self):
        for hazard in (BlockType.WATER, BlockType.LAVA):
            with self.subTest(hazard=hazard):
                state = self.world({
                    (8, 7): BlockType.TREE, (8, 6): BlockType.TREE,
                    (8, 5): BlockType.TREE, (8, 4): BlockType.TREE,
                    (9, 8): BlockType.STONE, (8, 9): hazard, (8, 10): BlockType.IRON,
                })
                plan = reachability.plan_reachability(state)
                self.assertTrue(plan["all_tasks_reachable"])
                self.assert_verified(state, plan)
                self.assertIn("PLACE_STONE", plan["witnesses"][0]["actions"])

    def test_coal_is_a_mineable_passage_with_a_wooden_pickaxe(self):
        state = self.world({
            (7, 8): BlockType.TREE, (6, 8): BlockType.TREE,
            (5, 8): BlockType.TREE, (4, 8): BlockType.TREE,
            (8, 9): BlockType.COAL, (8, 10): BlockType.STONE, (8, 11): BlockType.IRON,
        })
        plan = reachability.plan_reachability(state)
        self.assertTrue(plan["all_tasks_reachable"])
        self.assert_verified(state, plan)

    def test_diagonal_trees_cannot_be_chopped_from_a_single_isolated_cell(self):
        state = self.world({
            (7, 7): BlockType.TREE, (7, 9): BlockType.TREE,
            (9, 7): BlockType.TREE, (9, 9): BlockType.TREE,
            (3, 3): BlockType.STONE, (3, 4): BlockType.IRON,
        })
        plan = reachability.plan_reachability(state)
        self.assertEqual(plan["bare_hand_reachable_wood"], 0)
        self.assertTrue(all(r["status"] == "unreachable" for r in plan["tasks"].values()))
        self.assertEqual(plan["witnesses"], [])

    def test_lava_cannot_be_used_as_a_blocked_turn_to_face_a_bridge(self):
        state = self.world({(8, 9): BlockType.LAVA})
        state = state.replace(inventory=state.inventory.replace(wood_pickaxe=1, stone=1))
        explorer = reachability.Explorer(state)
        self.assertNotIn((8, 8, Action.RIGHT.value), explorer.poses())
        explorer.expand()
        self.assertEqual(explorer.actions, [])
        facing_lava = state.replace(player_direction=jnp.array(Action.RIGHT.value))
        explorer = reachability.Explorer(facing_lava)
        explorer.expand()
        self.assertEqual(explorer.actions, ["PLACE_STONE", "DO"])

    def test_inventory_cap_is_respected_in_witnesses_with_many_trees(self):
        cells = {(8, x): BlockType.TREE for x in range(1, 8)}
        cells.update({(7, x): BlockType.TREE for x in range(1, 8)})
        cells.update({(8, 9): BlockType.STONE, (8, 10): BlockType.IRON})
        state = self.world(cells)
        plan = reachability.plan_reachability(state)
        self.assertEqual(plan["bare_hand_reachable_wood"], 14)
        self.assertTrue(plan["all_tasks_reachable"])
        self.assert_verified(state, plan)
        self.assertTrue(all(max(t["inventory"].values()) <= 9 for t in plan["tasks"].values()))

    def test_a_failed_construction_search_is_not_misreported_as_unreachable(self):
        state = self.world({
            (7, 8): BlockType.TREE, (6, 8): BlockType.TREE,
            (5, 8): BlockType.TREE, (4, 8): BlockType.TREE,
            (8, 9): BlockType.STONE, (8, 10): BlockType.DIAMOND, (8, 11): BlockType.IRON,
        })
        plan = reachability.plan_reachability(state)
        self.assertEqual(plan["tasks"]["collect_iron"]["status"], "unresolved")
        self.assertIsNone(plan["tasks"]["collect_iron"]["reachable"])
        self.assert_verified(state, plan)

    def test_verifier_rejects_an_invented_goal_and_a_lava_entering_certificate(self):
        state = self.world({(7, 8): BlockType.LAVA})
        false_goal = {
            "tasks": {task: {"witness_id": 0, "action_count": 1} for task in reachability.TASK_ACHIEVEMENTS},
            "witnesses": [{"actions": ["NOOP"]}],
        }
        with self.assertRaisesRegex(ValueError, "did not confirm"):
            self.verifier.verify(state, false_goal)
        false_goal["witnesses"][0]["actions"] = ["UP"]
        with self.assertRaisesRegex(ValueError, "lava entry"):
            self.verifier.verify(state, false_goal)

    def test_static_verification_disables_creatures_including_their_positive_health(self):
        state = self.world({
            (7, 8): BlockType.TREE, (6, 8): BlockType.TREE,
            (5, 8): BlockType.TREE, (4, 8): BlockType.TREE,
            (8, 9): BlockType.STONE, (8, 10): BlockType.IRON,
        })
        state = state.replace(
            zombies=state.zombies.replace(
                position=state.zombies.position.at[0].set(jnp.array([8, 9])),
                mask=state.zombies.mask.at[0].set(True), health=state.zombies.health.at[0].set(5),
            ),
            mob_map=state.mob_map.at[8, 9].set(True),
        )
        plan = reachability.plan_reachability(state)
        self.assertTrue(plan["all_tasks_reachable"])
        self.assert_verified(state, plan)

    def test_cli_writes_a_separate_report_and_preserves_other_audits(self):
        report = {"reachability_summary": {
            "all_tasks_reachable_count": 1,
            "by_task": {"place_table": {"reachable_seeds": [100], "unreachable_seeds": [237],
                                       "unresolved_seeds": []}},
        }}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "reachability.json"
            with (patch.object(reachability, "audit_reachability", return_value=report),
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(reachability.main(["--output", str(output)]), 0)
            self.assertEqual(json.loads(output.read_text()), report)
        for protected in (reachability.WORLD_SEEDS_PATH,
                          reachability.metadata_path(reachability.WORLD_SEEDS_PATH),
                          reachability.resources.DEFAULT_OUTPUT):
            with (self.subTest(path=protected),
                  patch.object(reachability, "audit_reachability") as audit,
                  contextlib.redirect_stderr(io.StringIO())):
                with self.assertRaises(SystemExit):
                    reachability.main(["--output", str(protected)])
                audit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
