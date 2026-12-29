"""Select and verify resource-qualified worlds without calling a model API."""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).with_name("data") / "world_seeds.json"
REACHABILITY_VALIDATION = "resources_and_static_reachability"


def metadata_path(output):
    return output.with_suffix(".metadata.json")


def runtime_metadata(env, params):
    import jax

    metadata = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("craftax", "jax", "jaxlib", "numpy")},
        "jax": {
            "backend": jax.default_backend(),
            "default_prng_impl": jax.config.jax_default_prng_impl,
            "enable_x64": jax.config.jax_enable_x64,
            "threefry_partitionable": jax.config.jax_threefry_partitionable,
        },
        "static_env_params": asdict(env.static_env_params),
        "env_params": asdict(params),
    }
    return json.loads(json.dumps(metadata))


def inspect_world(seed, *, env, params):
    from shared.environment import reset_episode

    _, state = reset_episode({"environment_seed": seed}, env=env, params=params)
    return world_record(seed, state)


def world_record(seed, state):
    import numpy as np
    from craftax.craftax_classic.constants import BlockType

    terrain = np.asarray(state.map)
    # Hash canonical JSON, so the checksum does not depend on array dtype or byte order.
    encoded = json.dumps(terrain.astype(int).tolist(), separators=(",", ":")).encode("utf-8")
    return {
        "environment_seed": seed,
        "iron_blocks": int(np.count_nonzero(terrain == BlockType.IRON.value)),
        "map_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def select_worlds(*, start_seed=100, count=200):
    from shared.environment import create_environment

    if type(start_seed) is not int or not 0 <= start_seed < 2**32:
        raise ValueError("start_seed must be an integer between 0 and 2**32 - 1.")
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive integer.")
    env = create_environment()
    params = env.default_params
    worlds = []
    seed = start_seed
    while len(worlds) < count:
        if seed >= 2**32:
            raise ValueError("The seed range was exhausted before enough worlds were found.")
        world = inspect_world(seed, env=env, params=params)
        if world["iron_blocks"] > 0:
            worlds.append(world)
        if (seed - start_seed + 1) % 25 == 0:
            print(f"Scanned {seed - start_seed + 1} seeds; selected {len(worlds)}/{count}.", flush=True)
        seed += 1
    seeds = [world["environment_seed"] for world in worlds]
    metadata = {
        "schema_version": "cmc.world_selection.v1",
        "selection": {
            "criterion": "At least one IRON block after reset_episode applies the map boundary.",
            "start_seed": start_seed,
            "last_scanned_seed": seed - 1,
            "scanned_count": seed - start_seed,
            "selected_count": count,
        },
        "runtime": runtime_metadata(env, params),
        "worlds": worlds,
    }
    return seeds, metadata


def qualify_world(state, verifier):
    """Require enough raw materials and independently verified access for all five tasks."""
    from shared.worlds.reachability import plan_reachability
    from shared.worlds.resources import assess_resources, resource_counts

    counts = resource_counts(state.map)
    result = {"resources": counts, "accepted": False}
    if counts["iron"] < 1:
        return {**result, "reason": "no_iron"}
    if not all(task["sufficient"] for task in assess_resources(counts).values()):
        return {**result, "reason": "insufficient_resources"}
    plan = plan_reachability(state)
    if not plan["all_tasks_reachable"]:
        return {**result, "reason": "unreachable_or_unresolved_resources",
                "task_statuses": {task: value["status"] for task, value in plan["tasks"].items()}}
    verifier.verify(state, plan)
    if not plan["witnesses"] or not all(w["verified_with_craftax"] for w in plan["witnesses"]):
        raise ValueError("A qualifying world has no independently verified reachability witness.")
    return {**result, "accepted": True, "reason": "resources_and_access_verified",
            "bare_hand_reachable_wood": plan["bare_hand_reachable_wood"],
            "verified_with_craftax": True}


def select_reachable_worlds(*, start_seed=100, count=200, expected_runtime=None):
    """Keep the first consecutive candidates satisfying resource and static-access checks."""
    from shared.environment import create_environment, reset_episode
    from shared.worlds.reachability import StaticVerifier

    if type(start_seed) is not int or not 0 <= start_seed < 2**32:
        raise ValueError("start_seed must be an integer between 0 and 2**32 - 1.")
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive integer.")
    env = create_environment()
    params = env.default_params
    runtime = runtime_metadata(env, params)
    if expected_runtime is not None and runtime != expected_runtime:
        raise ValueError("The runtime or environment settings differ from the saved selection.")
    verifier = StaticVerifier(env.static_env_params)
    worlds, checks = [], []
    seed = start_seed
    while len(worlds) < count:
        if seed >= 2**32:
            raise ValueError("The seed range was exhausted before enough worlds were found.")
        _, state = reset_episode({"environment_seed": seed}, env=env, params=params)
        record = world_record(seed, state)
        check = {**record, **qualify_world(state, verifier)}
        checks.append(check)
        print(f"Seed {seed}: {check['reason']} | accepted {len(worlds) + int(check['accepted'])}/{count}",
              flush=True)
        if check["accepted"]:
            worlds.append(record)
        seed += 1
    return [world["environment_seed"] for world in worlds], {
        "schema_version": "cmc.world_selection.v1",
        "selection": {
            "criterion": "Enough initial resources and verified static reachability for all five tasks.",
            "validation": REACHABILITY_VALIDATION,
            "start_seed": start_seed, "last_scanned_seed": seed - 1,
            "scanned_count": seed - start_seed, "selected_count": count,
        },
        "runtime": runtime, "worlds": worlds, "candidate_checks": checks,
    }


def verify_worlds(seeds, metadata):
    from shared.environment import create_environment

    env = create_environment()
    params = env.default_params
    if runtime_metadata(env, params) != metadata["runtime"]:
        raise ValueError("The runtime or environment settings differ from the saved selection.")
    records = metadata["worlds"]
    if seeds != [world["environment_seed"] for world in records]:
        raise ValueError("The seed array does not match the selection metadata.")
    if len(seeds) != metadata["selection"]["selected_count"] or len(set(seeds)) != len(seeds):
        raise ValueError("The seed array has an invalid size or contains duplicates.")
    strict = metadata["selection"].get("validation") == REACHABILITY_VALIDATION
    if strict:
        from shared.environment import reset_episode
        from shared.worlds.reachability import StaticVerifier

        verifier = StaticVerifier(env.static_env_params)
    for expected in records:
        seed = expected["environment_seed"]
        if strict:
            _, state = reset_episode({"environment_seed": seed}, env=env, params=params)
            actual = world_record(seed, state)
            if not qualify_world(state, verifier)["accepted"]:
                raise ValueError(f"World {seed} no longer passes resource and static reachability checks.")
        else:
            actual = inspect_world(seed, env=env, params=params)
        if actual["iron_blocks"] < 1 or actual != expected:
            raise ValueError(f"World {seed} no longer matches its saved map or iron count.")
    return len(seeds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, default=100)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Regenerate and verify the saved worlds.")
    parser.add_argument("--iron-only", action="store_true", help="Reproduce the historical iron-only filter.")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    metadata_file = metadata_path(output)
    if args.verify:
        seeds = json.loads(output.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        verified = verify_worlds(seeds, metadata)
        print(f"Verified {verified} worlds: maps and saved selection criteria match.")
    else:
        selector = select_worlds if args.iron_only else select_reachable_worlds
        seeds, metadata = selector(start_seed=args.start_seed, count=args.count)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(seeds, indent=2) + "\n", encoding="utf-8")
        metadata_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(seeds)} seeds to {output}.")
        print(f"Scanned seeds {args.start_seed} through {metadata['selection']['last_scanned_seed']}.")
        print(f"Saved settings and map checksums to {metadata_file}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
