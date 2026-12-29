"""Audit resource quantities in the existing iron-containing world pool, without an agent."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from shared.worlds.pool import WORLD_SEEDS_PATH, load_world_seeds
from shared.worlds.selection import metadata_path, runtime_metadata

DEFAULT_OUTPUT = WORLD_SEEDS_PATH.with_name("world_resources.json")

# Each task resets separately. Reuse one table and retain both crafted pickaxes.
# One TREE yields one wood; one STONE or IRON block yields one matching material.
TABLE_WOOD = 2
WOOD_PICKAXE_WOOD = 1
STONE_PICKAXE_WOOD = 1
TOOLCHAIN_WOOD = TABLE_WOOD + WOOD_PICKAXE_WOOD
TASK_REQUIREMENTS = {
    "place_table": {"wood": TABLE_WOOD, "stone": 0, "iron": 0},
    "make_wood_pickaxe": {"wood": TOOLCHAIN_WOOD, "stone": 0, "iron": 0},
    "collect_stone": {"wood": TOOLCHAIN_WOOD, "stone": 1, "iron": 0},
    "make_stone_pickaxe": {
        "wood": TOOLCHAIN_WOOD + STONE_PICKAXE_WOOD, "stone": 1, "iron": 0,
    },
    "collect_iron": {
        "wood": TOOLCHAIN_WOOD + STONE_PICKAXE_WOOD, "stone": 1, "iron": 1,
    },
}


def resource_counts(terrain):
    """Count mineable raw materials on the post-boundary initial map."""
    import numpy as np
    from craftax.craftax_classic.constants import BlockType

    terrain = np.asarray(terrain)
    if terrain.shape != (16, 16):
        raise ValueError("Resource auditing requires the saved 16x16 environment.")
    return {
        resource: int(np.count_nonzero(terrain == block.value))
        for resource, block in (
            ("wood", BlockType.TREE), ("stone", BlockType.STONE), ("iron", BlockType.IRON),
        )
    }


def assess_resources(available):
    """Check each independent task, including the materials for its prerequisite tools."""
    if set(available) != {"wood", "stone", "iron"} or any(
        type(count) is not int or count < 0 for count in available.values()
    ):
        raise ValueError("Expected nonnegative integer wood, stone and iron counts.")
    return {
        task: {
            "sufficient": all(available[name] >= count for name, count in required.items()),
            "missing": {
                name: count - available[name]
                for name, count in required.items() if available[name] < count
            },
        }
        for task, required in TASK_REQUIREMENTS.items()
    }


def audit_worlds(seeds_path=WORLD_SEEDS_PATH, *, inspect_state=None):
    """Regenerate only saved worlds; verify their provenance before assessing resources."""
    import numpy as np

    from shared.environment import create_environment, reset_episode

    seeds_path = Path(seeds_path)
    seeds = load_world_seeds(seeds_path)
    saved = json.loads(metadata_path(seeds_path).read_text(encoding="utf-8"))
    records = saved["worlds"]
    if list(seeds) != [record["environment_seed"] for record in records] or (
        len(seeds) != saved["selection"]["selected_count"]
    ):
        raise ValueError("The saved seed array does not match the world selection metadata.")
    env = create_environment()
    params = env.default_params
    runtime = runtime_metadata(env, params)
    if runtime != saved["runtime"]:
        raise ValueError("The runtime or environment settings differ from the saved selection.")
    worlds = []
    for number, record in enumerate(records, 1):
        seed = record["environment_seed"]
        _, state = reset_episode({"environment_seed": seed}, env=env, params=params)
        terrain = np.asarray(state.map)
        encoded = json.dumps(terrain.astype(int).tolist(), separators=(",", ":")).encode("utf-8")
        checksum = hashlib.sha256(encoded).hexdigest()
        counts = resource_counts(terrain)
        if checksum != record["map_sha256"] or counts["iron"] != record["iron_blocks"]:
            raise ValueError(f"World {seed} no longer matches its saved map or iron count.")
        if counts["iron"] < 1:
            raise ValueError(f"World {seed} is not an iron-containing world.")
        if any(int(value) != 0 for value in vars(state.inventory).values()):
            raise ValueError("Resource requirements assume an empty initial inventory.")
        tasks = assess_resources(counts)
        worlds.append({
            "world_number": number, "environment_seed": seed, "map_sha256": checksum,
            "resources": counts, "tasks": tasks,
            "sufficient_for_all_tasks": all(result["sufficient"] for result in tasks.values()),
        })
        if inspect_state is not None:
            worlds[-1]["reachability"] = inspect_state(state, env=env, params=params)
        if number % 25 == 0 or number == len(records):
            print(f"Audited {number}/{len(records)} saved worlds.", flush=True)
    sufficient = [world["environment_seed"] for world in worlds if world["sufficient_for_all_tasks"]]
    insufficient = [world["environment_seed"] for world in worlds if not world["sufficient_for_all_tasks"]]
    return {
        "schema_version": "cmc.world_resources.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "seeds_file": str(seeds_path.resolve()),
            "seeds_sha256": hashlib.sha256(seeds_path.read_bytes()).hexdigest(),
            "metadata_sha256": hashlib.sha256(metadata_path(seeds_path).read_bytes()).hexdigest(),
        },
        "runtime": runtime,
        "scope": {
            "criterion": "Enough initial wood, stone and iron for each independent task.",
            "assumptions": [
                "Every task starts with an empty inventory and uses one crafting table.",
                "Trees provide one wood each; wooden and stone pickaxes are retained after crafting.",
                "No swords, furnace, coal or iron pickaxe are required for these five goals.",
            ],
            "limitations": [
                "Global quantities only: reachability and table placement are not certified.",
                "Combat, survival, resource waste and completion within the decision limit are not certified.",
            ],
        },
        "requirements": TASK_REQUIREMENTS,
        "summary": {
            "worlds_checked": len(worlds),
            "sufficient_count": len(sufficient), "insufficient_count": len(insufficient),
            "sufficient_seeds": sufficient, "insufficient_seeds": insufficient,
            "by_task": {
                task: {
                    "sufficient_count": sum(world["tasks"][task]["sufficient"] for world in worlds),
                    "insufficient_seeds": [
                        world["environment_seed"] for world in worlds if not world["tasks"][task]["sufficient"]
                    ],
                }
                for task in TASK_REQUIREMENTS
            },
        },
        "worlds": worlds,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Separate JSON audit report.")
    parser.add_argument("--show-all", action="store_true", help="Print all worlds, not only shortages.")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output in {WORLD_SEEDS_PATH.resolve(), metadata_path(WORLD_SEEDS_PATH).resolve()}:
        parser.error("The report must not overwrite the saved seed array or selection metadata.")
    try:
        report = audit_worlds()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot audit saved worlds: {exc}\n")
    print("Task resource minima (wood / stone / iron):")
    for task, required in TASK_REQUIREMENTS.items():
        print(f"  {task}: {required['wood']} / {required['stone']} / {required['iron']}")
    print("Seed   Wood  Stone  Iron  Tasks with insufficient resources")
    for world in report["worlds"]:
        if args.show_all or not world["sufficient_for_all_tasks"]:
            counts = world["resources"]
            failed = [task for task, result in world["tasks"].items() if not result["sufficient"]]
            print(f"{world['environment_seed']:>4}  {counts['wood']:>5}  {counts['stone']:>5}  "
                  f"{counts['iron']:>4}  {', '.join(failed) or '-'}")
    summary = report["summary"]
    print(f"Checked: {summary['worlds_checked']} | sufficient for all tasks: {summary['sufficient_count']} "
          f"| insufficient: {summary['insufficient_count']}")
    print("Insufficient seeds:", summary["insufficient_seeds"])
    print(f"Report: {output}")
    print("The saved world pool and existing trajectories were not changed. No model API was used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
