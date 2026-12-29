"""Resource auditing uses saved seeds and checks recipe prerequisites without model requests."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from craftax.craftax_classic.constants import BlockType

from shared.worlds import resources


def terrain(wood=4, stone=1, iron=1):
    result = np.full((16, 16), BlockType.OUT_OF_BOUNDS.value, dtype=int)
    result[1:-1, 1:-1] = BlockType.GRASS.value
    for index, block in enumerate(
        [BlockType.TREE] * wood + [BlockType.STONE] * stone + [BlockType.IRON] * iron
    ):
        result[1 + index // 14, 1 + index % 14] = block.value
    return result


def checksum(value):
    return hashlib.sha256(json.dumps(value.tolist(), separators=(",", ":")).encode()).hexdigest()


class ResourceAssessmentTests(unittest.TestCase):
    def test_counts_use_tree_not_grass_or_wood_tiles_and_keep_stone_separate_from_ore(self):
        world = terrain(wood=1, stone=0, iron=3)
        world[2, 2] = BlockType.WOOD.value
        world[2, 3] = BlockType.COAL.value
        self.assertEqual(resources.resource_counts(world), {"wood": 1, "stone": 0, "iron": 3})

    def test_each_task_includes_the_full_toolchain_and_one_reusable_table(self):
        self.assertEqual(resources.TASK_REQUIREMENTS, {
            "place_table": {"wood": 2, "stone": 0, "iron": 0},
            "make_wood_pickaxe": {"wood": 3, "stone": 0, "iron": 0},
            "collect_stone": {"wood": 3, "stone": 1, "iron": 0},
            "make_stone_pickaxe": {"wood": 4, "stone": 1, "iron": 0},
            "collect_iron": {"wood": 4, "stone": 1, "iron": 1},
        })
        for wood, expected in (
            (1, []), (2, ["place_table"]),
            (3, ["place_table", "make_wood_pickaxe", "collect_stone"]),
            (4, list(resources.TASK_REQUIREMENTS)),
        ):
            with self.subTest(wood=wood):
                result = resources.assess_resources({"wood": wood, "stone": 1, "iron": 1})
                self.assertEqual([task for task, r in result.items() if r["sufficient"]], expected)

    def test_missing_resources_are_reported_individually(self):
        result = resources.assess_resources({"wood": 1, "stone": 0, "iron": 0})
        self.assertEqual(result["collect_iron"]["missing"], {"wood": 3, "stone": 1, "iron": 1})
        result = resources.assess_resources({"wood": 4, "stone": 1, "iron": 0})
        self.assertTrue(result["make_stone_pickaxe"]["sufficient"])
        self.assertFalse(result["collect_iron"]["sufficient"])


class SavedPoolResourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "world_seeds.json"
        self.seeds = list(range(100, 300))
        self.path.write_text(json.dumps(self.seeds))
        self.maps = {seed: terrain(wood=1 if seed == 237 else 4) for seed in self.seeds}
        self.metadata = {
            "selection": {"selected_count": 200}, "runtime": {"fixture": True},
            "worlds": [
                {"environment_seed": seed, "iron_blocks": 1, "map_sha256": checksum(self.maps[seed])}
                for seed in self.seeds
            ],
        }
        self.save_metadata()
        self.inventory = SimpleNamespace(wood=0, stone=0, iron=0, wood_pickaxe=0, stone_pickaxe=0)
        self.env = SimpleNamespace(default_params=object())
        for name, kwargs in (
            ("shared.environment.create_environment", {"return_value": self.env}),
            ("shared.environment.reset_episode", {"side_effect": self.reset}),
            ("shared.worlds.resources.runtime_metadata", {"return_value": {"fixture": True}}),
        ):
            p = patch(name, **kwargs)
            value = p.start()
            self.addCleanup(p.stop)
            if name.endswith("reset_episode"):
                self.reset_mock = value

    def reset(self, config, *, env, params):
        return None, SimpleNamespace(map=self.maps[config["environment_seed"]], inventory=self.inventory)

    def save_metadata(self):
        resources.metadata_path(self.path).write_text(json.dumps(self.metadata))

    def audit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return resources.audit_worlds(self.path)

    def test_only_saved_worlds_are_reset_and_source_files_are_preserved(self):
        before = {p: p.read_bytes() for p in (self.path, resources.metadata_path(self.path))}
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            report = self.audit()
        self.assertEqual([c.args[0]["environment_seed"] for c in self.reset_mock.call_args_list], self.seeds)
        self.assertEqual({p: p.read_bytes() for p in before}, before)
        self.assertEqual(report["summary"]["worlds_checked"], 200)
        self.assertEqual(report["summary"]["sufficient_count"], 199)
        self.assertEqual(report["summary"]["insufficient_seeds"], [237])
        self.assertEqual(report["summary"]["by_task"]["collect_iron"]["insufficient_seeds"], [237])
        world = next(w for w in report["worlds"] if w["environment_seed"] == 237)
        self.assertEqual(world["tasks"]["collect_iron"]["missing"], {"wood": 3})

    def test_changed_maps_runtime_and_metadata_are_rejected(self):
        self.maps[100] = terrain(wood=5)
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            self.audit()
        self.maps[100] = terrain(wood=4)
        with patch.object(resources, "runtime_metadata", return_value={"different": True}):
            with self.assertRaisesRegex(ValueError, "runtime or environment"):
                self.audit()
        self.metadata["worlds"].reverse()
        self.save_metadata()
        with self.assertRaisesRegex(ValueError, "seed array"):
            self.audit()

    def test_nonempty_initial_inventory_is_rejected_instead_of_using_wrong_requirements(self):
        self.inventory.wood = 1
        with self.assertRaisesRegex(ValueError, "empty initial inventory"):
            self.audit()

    def test_cli_writes_only_a_separate_report_and_protects_selection_files(self):
        output = self.path.with_name("audit.json")
        report = self.audit()
        with (patch.object(resources, "audit_worlds", return_value=report),
              contextlib.redirect_stdout(io.StringIO()) as stdout):
            self.assertEqual(resources.main(["--output", str(output)]), 0)
        self.assertEqual(json.loads(output.read_text()), report)
        self.assertIn("237", stdout.getvalue())
        self.assertIn("insufficient: 1", stdout.getvalue())
        for protected in (resources.WORLD_SEEDS_PATH, resources.metadata_path(resources.WORLD_SEEDS_PATH)):
            with (self.subTest(path=protected), patch.object(resources, "audit_worlds") as audit,
                  contextlib.redirect_stderr(io.StringIO())):
                with self.assertRaises(SystemExit) as exit:
                    resources.main(["--output", str(protected)])
                self.assertEqual(exit.exception.code, 2)
                audit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
