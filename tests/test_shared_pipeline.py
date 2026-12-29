"""The base prompt uses local observations and documented Craftax mechanics."""

import dataclasses
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
from craftax.craftax_classic.constants import Action, BlockType

from shared.config import load_experiment_config, load_task_catalog
from shared.environment import create_environment, reset_episode
from shared.observations import extract_observation
from shared.prompts.actions import ACTION_NAMES
from shared.prompts.builder import build_messages, load_template, render_map, render_threats
from shared.prompts import builder

ROOT = Path(__file__).resolve().parents[1]


class SharedPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = create_environment()
        cls.config = load_experiment_config()

    def reset(self, seed=100):
        return reset_episode({**self.config, "environment_seed": seed}, env=self.env)

    def test_hidden_map_and_entities_do_not_enter_the_prompt(self):
        _, state = self.reset()
        baseline = extract_observation(state)
        hidden = state.replace(
            map=state.map.at[1, 1].set(BlockType.DIAMOND.value),
            zombies=state.zombies.replace(
                position=state.zombies.position.at[0].set(jnp.array([1, 1])),
                mask=state.zombies.mask.at[0].set(True),
            ),
        )
        self.assertEqual(extract_observation(hidden), baseline)
        self.assertEqual(build_messages("Collect iron.", baseline),
                         build_messages("Collect iron.", extract_observation(hidden)))
        self.assertEqual(len(baseline.terrain), 9)
        self.assertTrue(all(len(row) == 9 for row in baseline.terrain))
        self.assertNotIn("map", dataclasses.asdict(baseline))

    def test_all_five_instructions_and_all_actions_reach_the_single_template(self):
        _, state = self.reset()
        observation = extract_observation(state)
        self.assertEqual(ACTION_NAMES, tuple(a.name for a in Action))
        for task in load_task_catalog().values():
            text = build_messages(task["instruction"], observation)[0]["content"]
            self.assertIn(task["instruction"], text)
            self.assertNotIn("{{", text)
            for action in ACTION_NAMES:
                self.assertIn(f"- {action}:", text)
            for section in ("Crafting now", "Exploration memory", "Immediate movement options",
                            "All visible resources and workstations"):
                self.assertIn(section, text)
            self.assertIn("## Defense protocol", text)
            self.assertIn("Nearby hostiles", text)
            for forbidden in ("make exactly ONE", "MAKE_WOOD_SWORD consumes exactly"):
                self.assertNotIn(forbidden, text)
        self.assertIn("changes facing even when", load_template())
        self.assertIn("does not instantly restore health", load_template())
        self.assertIn("<reasoning>", load_template())
        self.assertIn("<action>", load_template())
        literal = build_messages("Place a table.", "Literal {{goal}}")[0]["content"]
        self.assertIn("Literal {{goal}}", literal)

    def test_invalid_instruction_or_observation_is_rejected(self):
        with self.assertRaises(ValueError):
            build_messages("", "Observation")
        with self.assertRaises(TypeError):
            build_messages("Collect iron.", object())

    def test_coordination_notes_reach_the_model_without_replacing_the_base(self):
        _, state = self.reset()
        prompt = build_messages("Collect iron.", extract_observation(state))[0]["content"]
        notes = builder.load_additional()
        self.assertTrue(prompt.startswith(notes + "\n\n# BALROG Instruction Following"))
        self.assertIn("[y, x] = [row, column]", notes)
        self.assertIn("UP turns toward the tree without moving", notes)
        self.assertIn("including all edges and corners", notes)
        self.assertIn("eight neighboring cells", notes)
        self.assertIn("## Defense protocol", notes)
        self.assertIn("do not add a weapon-crafting prerequisite", notes)
        for forbidden in ("sword", "make_wood_sword", "make_stone_sword", "make_iron_sword"):
            self.assertNotIn(forbidden, notes.lower())
        self.assertIn("## Output Contract", prompt)

    def test_nearby_threats_include_diagonals_but_not_distant_hostiles(self):
        _, state = self.reset()
        state = state.replace(
            zombies=state.zombies.replace(
                position=state.zombies.position.at[0].set(jnp.array([9, 9])),
                mask=state.zombies.mask.at[0].set(True),
            ),
            skeletons=state.skeletons.replace(
                position=state.skeletons.position.at[0].set(jnp.array([8, 10])),
                mask=state.skeletons.mask.at[0].set(True),
            ),
        )
        text = render_threats(extract_observation(state))
        self.assertIn("zombies at [9, 9]", text)
        self.assertNotIn("skeletons at [8, 10]", text)

    def test_additional_notes_are_optional_reloadable_and_not_template_expanded(self):
        base = load_template()
        with tempfile.TemporaryDirectory() as directory:
            templates = Path(directory)
            (templates / "base.txt").write_text(base, encoding="utf-8")
            with patch.object(builder, "TEMPLATE_DIR", templates):
                original = build_messages("Collect iron.", "Visible map")[0]["content"]
                notes = templates / "additional.txt"
                notes.write_text("First note: literal {{goal}}.", encoding="utf-8")
                first = build_messages("Collect iron.", "Visible map")[0]["content"]
                self.assertEqual(first, "First note: literal {{goal}}.\n\n" + original)
                notes.write_text("Updated note.", encoding="utf-8")
                updated = build_messages("Collect iron.", "Visible map")[0]["content"]
                self.assertEqual(updated, "Updated note.\n\n" + original)
                notes.write_text("\n", encoding="utf-8")
                self.assertEqual(build_messages("Collect iron.", "Visible map")[0]["content"], original)

    def test_map_grid_and_legend_match_the_external_reference(self):
        path = ROOT / "external/Thinking-Fast-and-Slow/vendor/MegaPrompts/megaprompt/obs/_shared.py"
        spec = importlib.util.spec_from_file_location("_reference_observation", path)
        reference = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: reference}):
            spec.loader.exec_module(reference)
        _, initial = self.reset()
        for position in ([8, 8], [1, 1], [14, 14]):
            state = initial.replace(player_position=jnp.array(position))
            expected_grid, expected_legend = reference.render_map(state)
            diagram = render_map(extract_observation(state))
            lines = diagram.splitlines()
            self.assertEqual("\n".join(lines[1:11]), expected_grid)
            self.assertEqual(len(lines[1].split()), 10)
            self.assertTrue(all(len(row.split()) == 10 for row in lines[2:11]))
            legend = "Legend: " + ", ".join(f"'{i.symbol}': {i.name}" for i in expected_legend)
            self.assertEqual(lines[-1], legend)
            self.assertIn(diagram, build_messages("Collect iron.", extract_observation(state))[0]["content"])
