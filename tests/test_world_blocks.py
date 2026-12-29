"""One fixed pool of 200 worlds, divided into twenty non-overlapping blocks."""

import json
import tempfile
import unittest
from pathlib import Path

from shared.config import load_experiment_config, load_task_catalog
from shared.worlds.pool import (
    BLOCK_COUNT,
    BLOCK_SIZE,
    GENERATION_SEEDS,
    WORLD_SEEDS,
    block_seeds,
    load_world_seeds,
    world_block,
    world_number,
)


class WorldBlockTests(unittest.TestCase):
    def test_blocks_cover_exactly_the_same_200_worlds_for_all_tasks(self):
        self.assertEqual(BLOCK_COUNT, 20)
        self.assertEqual(BLOCK_SIZE, 10)
        self.assertEqual(block_seeds(1), WORLD_SEEDS[:10])
        self.assertEqual(block_seeds(20), WORLD_SEEDS[-10:])
        self.assertEqual(WORLD_SEEDS[0], 100)
        self.assertNotIn(103, WORLD_SEEDS)
        flattened = [seed for block in range(1, 21) for seed in block_seeds(block)]
        self.assertEqual(tuple(flattened), WORLD_SEEDS)
        self.assertEqual(len(set(flattened)), 200)
        self.assertEqual(len(load_task_catalog()) * len(flattened) * len(GENERATION_SEEDS), 2000)
        for number in range(1, 21):
            for offset, seed in enumerate(block_seeds(number), start=1):
                self.assertEqual(world_block(seed), number)
                self.assertEqual(world_number(seed), (number - 1) * 10 + offset)

    def test_invalid_blocks_are_rejected_and_old_seeds_are_recognized_as_outside_pool(self):
        for value in (0, 21, -1, True, 1.5, "1"):
            with self.assertRaises(ValueError):
                block_seeds(value)
        self.assertIsNone(world_block(99))
        self.assertIsNone(world_block(103))
        self.assertIsNone(world_number(WORLD_SEEDS[-1] + 1))

    def test_malformed_pool_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seeds.json"
            for values in (
                [],
                list(WORLD_SEEDS[:-1]),
                [WORLD_SEEDS[0]] * 200,
                list(reversed(WORLD_SEEDS)),
                [True, *WORLD_SEEDS[1:]],
                [-1, *WORLD_SEEDS[1:]],
                [*WORLD_SEEDS[:-1], 2**32],
                {"seeds": list(WORLD_SEEDS)},
            ):
                with self.subTest(values_type=type(values).__name__):
                    path.write_text(json.dumps(values), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_world_seeds(path)

    def test_initial_world_is_identical_for_every_task_and_both_attempts(self):
        from shared.environment import create_environment, reset_episode, snapshot_state

        env = create_environment()
        config = load_experiment_config()
        snapshots = []
        for task in load_task_catalog():
            for generation_seed in GENERATION_SEEDS:
                _, state = reset_episode(
                    {
                        **config,
                        "task": task,
                        "environment_seed": 100,
                        "generation_seed": generation_seed,
                    },
                    env=env,
                )
                snapshots.append(snapshot_state(state))
        self.assertTrue(all(state == snapshots[0] for state in snapshots))
