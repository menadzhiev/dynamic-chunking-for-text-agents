"""Student prompt information retention, source integrity and causal history."""

import hashlib
import importlib
import json
from pathlib import Path
import re
import tempfile
import unittest

prompts = importlib.import_module("shared.prompt_formats")
agent = prompts.agent_prompt
training = importlib.import_module("tasks.03_train_gpt2.src.training")
from shared.prompts.actions import ACTION_NAMES


def observation():
    rows = "\n".join(f"{y} " + " ".join("@" if (y, x) == (8, 8) else "."
                                         for x in range(4, 13)) for y in range(4, 13))
    return "\n\n".join([
        "Step: 1\nPosition [y, x]: [8, 8]; facing: UP.\nHealth: 8/9; energy: 7/9; food: 6/9; drink: 5/9.\n"
        "Sleeping: False; light level: 0.900.\n"
        "Current inventory (all counts; zero means absent): wood=2, stone=0, wood_pickaxe=1.\n"
        "Front cell [7, 8]: terrain=grass; entities=zombies.\n"
        "Visible entities in the 9x9 view:\nzombies at [7, 8]; arrows at [8, 10].",
        "Nearby hostiles (3x3 square including diagonals):\n- zombies at [7, 8]; in Front cell=yes.",
        "Visible arrow trajectories (you act first, then arrows advance one cell):\n"
        "- ARROW at [8, 10]; direction=LEFT; next cell=[8, 9]; "
        "on a line toward you if unobstructed=YES; hits if you stay this step=no.\n"
        "Predictions cover existing visible arrows, not new shots.",
        "All visible resources and workstations (complete 9x9 view):\n"
        "- TREE: count=1; coordinates [y, x]=[[5, 5]].\n"
        "  Relative positions: [5, 5]: UP 3 + LEFT 3.\n"
        "- STONE: count=0; coordinates [y, x]=[].",
        "Immediate movement options:\n" + "\n".join(
            f"- {action}: target={target}; terrain=GRASS; entities=none; {status}; "
            f"position after={target}; facing after={action}; "
            f"visible arrow hits resulting cell this step={hit}."
            for action, target, status, hit in (
                ("UP", "[7, 8]", "BLOCKED", "no"),
                ("RIGHT", "[8, 9]", "PASSABLE", "YES"),
                ("DOWN", "[9, 8]", "LETHAL (entering lava causes death)", "no"),
                ("LEFT", "[8, 7]", "PASSABLE", "no"))),
        "Crafting now (a station in any of the eight neighboring cells counts):\n"
        "Adjacent crafting table: NO; adjacent furnace: NO.\n"
        "Known CRAFTING_TABLE: [1, 1]: UP 7 + LEFT 7 (last seen; currently outside view).\n"
        "Known FURNACE: none observed.\n"
        "- MAKE_WOOD_PICKAXE: UNAVAILABLE: adjacent crafting table.\n"
        "- MAKE_STONE_PICKAXE: UNAVAILABLE: adjacent crafting table; stone: need 1, have 0.\n"
        "- MAKE_IRON_PICKAXE: UNAVAILABLE: adjacent furnace; coal: need 1, have 0.",
        "Exploration memory (from received observations only):\n"
        "Observed map cells: 90/256; distinct visited positions: 3.\n"
        "Recent positions (consecutive repeats collapsed): [[8, 7], [8, 8]].\n"
        "Last executed action: DO; position [8, 8] -> [8, 8]; inventory change {'wood': 1}.\n"
        "- LEFT: target=[8, 7]; visits=1; reveals 0 new map cells.",
        "Symbolic map 9x9 (agent in the middle). Coordinates shown as [y, x].\n"
        "y\\x 4 5 6 7 8 9 10 11 12\n" + rows + "\n\nInventory: wood=2\n\nLegend: '@': You, '.': grass",
    ])


def history_step(index):
    return {"decision_index": index, "executed_action": "DO", "predicted_action": "DO",
            "reasoning": f"past-reason-{index}",
            "state_before": {"inventory": {"wood": 1}, "position": [8, 8],
                             "facing": "UP", "health": 9, "map": "SECRET_MAP"},
            "state_after": {"inventory": {"wood": 2}, "position": [8, 8],
                            "facing": "UP", "health": 8, "entities": "SECRET_MOBS"}}


class AgentPromptTests(unittest.TestCase):
    def test_all_actions_and_progression_have_explicit_rules(self):
        names = re.search(r"Actions: (.+)\.", agent.RULES)[1].split(", ")
        self.assertEqual(tuple(names), ACTION_NAMES)
        rules = agent.RULES + agent.task_rules(agent.task_for("Collect iron."))
        for fact in ("PLACE_TABLE costs 2 wood", "MAKE_WOOD_PICKAXE costs 1 wood",
                     "STONE requires an owned wood_pickaxe", "IRON requires an owned stone_pickaxe",
                     "MAKE_STONE_PICKAXE costs 1 wood + 1 stone"):
            self.assertIn(fact, rules)


    def test_observation_keeps_grid_inventory_threats_and_station_memory(self):
        rendered = agent.render_observation(observation(), task=agent.task_for("Craft a wooden pickaxe."))
        for fact in ("Inventory: wood=2,wood_pickaxe=1", "Health: 8/9", "energy: 7/9",
                     "food: 6/9", "drink: 5/9", "Sleeping: False", "light level: 0.900",
                     "Front cell [7, 8]", "in Front cell=yes", "next cell=[8, 9]",
                     "arrow_hit=YES", "LETHAL", "TREE=[[5,5]]", "MAKE_WOOD_PICKAXE: UNAVAILABLE",
                     "last seen; currently outside view", "Observed map cells: 90/256",
                     "Recent positions", "visits=1; reveals 0", "Legend:"):
            self.assertIn(fact, rendered)
        grid = rendered.split("Map9x9 top-left=[4,4]; rows increase y, columns increase x:\n")[1]
        self.assertEqual(grid.splitlines()[:9], ["........."] * 4 + ["....@...."] + ["........."] * 4)
        self.assertNotIn("Relative positions:", rendered)

    def test_history_uses_past_observed_results_and_skips_unexecuted(self):
        history = [history_step(i) for i in range(1, 8)]
        history[5]["executed_action"] = None
        output = agent.build_prompt("Place a crafting table.", observation(), history, history_steps=2)
        self.assertIn("past-reason-5", output)
        self.assertIn("past-reason-7", output)
        self.assertNotIn("past-reason-6", output)
        self.assertNotIn("past-reason-4", output)
        self.assertIn('inventory_delta={"wood":1}', output)
        self.assertIn("health=9->8", output)
        self.assertNotIn("SECRET", output)
        empty = agent.build_prompt("Place a crafting table.", observation(), history, history_steps=0)
        self.assertNotIn("past-reason", empty)
        for bad in (-1, True, 2.5):
            with self.assertRaises(ValueError):
                agent.build_prompt("Place a crafting table.", observation(), history, history_steps=bad)

    def test_malformed_observations_fail_instead_of_silently_losing_facts(self):
        for broken in (observation().replace("count=1", "count=2"),
                       observation().replace("Nearby hostiles", "Unknown hostiles"),
                       observation().replace("12 . . . . . . . . .", "12 . .")):
            with self.assertRaises(ValueError):
                agent.render_observation(broken, task=agent.task_for("Place a crafting table."))

    def test_each_goal_has_only_its_dependencies_and_relevant_observation_fields(self):
        from shared.config import load_task_catalog

        self.assertEqual(set(agent.TASKS), {task["instruction"] for task in load_task_catalog().values()})
        extra = observation().replace(
            "- STONE: count=0; coordinates [y, x]=[].",
            "- STONE: count=1; coordinates [y, x]=[[6, 6]].\n"
            "- IRON: count=1; coordinates [y, x]=[[7, 7]].\n"
            "- COAL: count=1; coordinates [y, x]=[[9, 9]].\n"
            "- WATER: count=1; coordinates [y, x]=[[10, 10]].\n"
            "- DIAMOND: count=1; coordinates [y, x]=[[11, 11]].")
        for instruction, task in agent.TASKS.items():
            result = agent.build_prompt(instruction, extra)
            without_actions = "\n".join(line for line in result.splitlines() if not line.startswith("Actions:"))
            for unused in ("FURNACE", "MAKE_IRON_PICKAXE", "MAKE_WOOD_SWORD", "DIAMOND=", "COAL=", "WATER="):
                self.assertNotIn(unused, without_actions)
            self.assertIn("TREE=[[5,5]]", result)
            self.assertEqual("STONE=[[6,6]]" in result, "STONE" in task["resources"])
            self.assertEqual("IRON=[[7,7]]" in result, "IRON" in task["resources"])
            for action in ("MAKE_WOOD_PICKAXE", "MAKE_STONE_PICKAXE"):
                self.assertEqual(f"{action}: UNAVAILABLE" in result, action in task["crafts"])
            self.assertIn("Known CRAFTING_TABLE: [1, 1]", result)
            self.assertIn("Map9x9 top-left=[4,4]", result)
        table = agent.build_prompt("Place a crafting table.", observation())
        table = "\n".join(line for line in table.splitlines() if not line.startswith("Actions:"))
        self.assertNotIn("MAKE_WOOD_PICKAXE", table)
        self.assertNotIn("MAKE_STONE_PICKAXE", table)
        with self.assertRaisesRegex(ValueError, "Unsupported episode instruction"):
            agent.build_prompt("Explore the world.", observation())

    def test_previous_agent_version_is_still_reproducible(self):
        digest = '41ed7615db30dc14eba65fccdaa9d533d36e6243d29d26b9e11fa13609036f52'
        self.assertEqual(hashlib.sha256(prompts.builder_path(prompts.LEGACY_AGENT_FORMAT).read_bytes()).hexdigest(),
                         digest)
        previous = prompts.build_prompt("Place a crafting table.", observation(),
                                        input_format=prompts.LEGACY_AGENT_FORMAT)
        self.assertIn("PLACE_FURNACE costs 1 stone", previous)
        self.assertNotEqual(previous, agent.build_prompt("Place a crafting table.", observation()))

    def test_legacy_full_fingerprint_and_prompts_remain_compatible(self):
        self.assertEqual(hashlib.sha256(prompts.builder_path(prompts.FULL_FORMAT).read_bytes()).hexdigest(),
                         "cd88b91fe439243df2e439ecf1094ebe76a965e96c8649fec49fccb5fe05e07d")
        self.assertEqual(prompts.build_prompt("Goal", observation()),
                         prompts.legacy.build_prompt("Goal", observation()))

    def test_source_conversion_equals_live_builder_without_current_or_future_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            steps = []
            for index in range(1, 4):
                step = history_step(index)
                step["observation"] = observation()
                step["messages"] = [{"role": "user", "content": prompts.build_prompt(
                    "Place a crafting table.", step["observation"], steps)}]
                steps.append(step)
            source = root / "episode.json"
            source.write_text(json.dumps({"task": {"instruction": "Place a crafting table."},
                "config": {"task": "place_table", "environment_seed": 1,
                           "generation_seed": 0, "history_steps": 5}, "steps": steps}))
            document = {"schema_version": "cmc.training_trajectory.v2", "task": "place_table",
                        "environment_seed": 1, "generation_seed": 0, "review_status": "pending",
                        "model": "test", "source": {"path": str(source),
                        "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
                        "training_format": {"prompt": prompts.COMPACT_FORMAT, "history_steps": 5},
                        "examples": [{"id": "decision2", "decision_index": 2, "prompt": "old prompt",
                                      "completion": "MANUALLY_EDITED_CURRENT_ANSWER"}]}
            data = root / "data/place_table"
            data.mkdir(parents=True)
            prepared = data / "example.json"
            prepared.write_text(json.dumps(document))
            before = prepared.read_bytes()
            rows, _ = training.load_corpus(data.parent, input_format=prompts.AGENT_FORMAT)
            self.assertEqual(rows[0]["prompt"], prompts.build_prompt(
                "Place a crafting table.", observation(), steps[:1], input_format=prompts.AGENT_FORMAT))
            self.assertIn("past-reason-1", rows[0]["prompt"])
            self.assertNotIn("past-reason-2", rows[0]["prompt"])
            self.assertNotIn("past-reason-3", rows[0]["prompt"])
            self.assertNotIn("MANUALLY_EDITED_CURRENT_ANSWER", rows[0]["prompt"])
            self.assertEqual(rows[0]["completion"], "MANUALLY_EDITED_CURRENT_ANSWER")
            self.assertEqual(prepared.read_bytes(), before)
            source.write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed since preparation"):
                training.load_corpus(data.parent, input_format=prompts.AGENT_FORMAT)


if __name__ == "__main__":
    unittest.main()
