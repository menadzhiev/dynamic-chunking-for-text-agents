"""The same 200 resource-qualified, statically reachable worlds for all five tasks."""

import json
from pathlib import Path

WORLD_SEEDS_PATH = Path(__file__).with_name("data") / "world_seeds.json"


def load_world_seeds(path=WORLD_SEEDS_PATH):
    seeds = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(seeds, list)
        or len(seeds) != 200
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or seeds != sorted(set(seeds))
    ):
        raise ValueError("The world pool must contain 200 distinct, increasing integer seeds.")
    return tuple(seeds)


WORLD_SEEDS = load_world_seeds()
BLOCK_SIZE = 10
BLOCK_COUNT = len(WORLD_SEEDS) // BLOCK_SIZE
GENERATION_SEEDS = (0, 1)


def block_seeds(block):
    if type(block) is not int or not 1 <= block <= BLOCK_COUNT:
        raise ValueError(f"The block number must be between 1 and {BLOCK_COUNT}.")
    start = (block - 1) * BLOCK_SIZE
    return WORLD_SEEDS[start : start + BLOCK_SIZE]


def world_number(environment_seed):
    try:
        return WORLD_SEEDS.index(environment_seed) + 1
    except ValueError:
        return None


def world_block(environment_seed):
    number = world_number(environment_seed)
    return (number - 1) // BLOCK_SIZE + 1 if number is not None else None
