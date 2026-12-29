"""Construct and verify static resource-access witnesses for the saved world pool.

This offline audit has full-map access. It is never used to choose agent actions.
Mob movement, survival and decision budgets are excluded from static reachability.
"""

import argparse
import copy
import hashlib
import json
from collections import deque
from pathlib import Path

from craftax.craftax_classic.constants import SOLID_BLOCKS, Achievement, Action, BlockType

from shared.worlds import resources
from shared.worlds.pool import WORLD_SEEDS_PATH
from shared.worlds.selection import metadata_path

DEFAULT_OUTPUT = WORLD_SEEDS_PATH.with_name("world_reachability.json")
MOVES = {
    Action.LEFT.value: (0, -1), Action.RIGHT.value: (0, 1),
    Action.UP.value: (-1, 0), Action.DOWN.value: (1, 0),
}
SOLID = set(map(int, SOLID_BLOCKS)) | {BlockType.OUT_OF_BOUNDS.value}
TASK_ACHIEVEMENTS = {task: Achievement[task.upper()].value for task in resources.TASK_REQUIREMENTS}


class Explorer:
    """A deterministic, survival-free planner with explicit position, facing and inventory."""

    def __init__(self, state):
        self.terrain = [[int(cell) for cell in row] for row in state.map]
        self.position = tuple(map(int, state.player_position))
        self.facing = int(state.player_direction)
        self.inventory = {name: int(value) for name, value in vars(state.inventory).items()}
        self.actions = []
        self.achieved = {}
        self.bridges = []
        self.harvested = {"wood": 0, "stone": 0, "coal": 0, "iron": 0}

    def front(self, pose=None):
        y, x, facing = (*self.position, self.facing) if pose is None else pose
        dy, dx = MOVES[facing]
        return y + dy, x + dx

    def block(self, position):
        y, x = position
        if not (0 <= y < len(self.terrain) and 0 <= x < len(self.terrain[0])):
            return BlockType.OUT_OF_BOUNDS.value
        return self.terrain[y][x]

    def poses(self):
        """BFS over safe position/facing pairs, including turns caused by blocked moves."""
        start = (*self.position, self.facing)
        parents = {start: None}
        pending = deque([start])
        while pending:
            y, x, facing = pending.popleft()
            for action, (dy, dx) in MOVES.items():
                target = y + dy, x + dx
                block = self.block(target)
                if block == BlockType.LAVA.value:
                    continue
                position = (y, x) if block in SOLID else target
                pose = (*position, action)
                if pose not in parents:
                    parents[pose] = ((y, x, facing), action)
                    pending.append(pose)
        return parents

    def follow(self, parents, pose):
        path = []
        while parents[pose] is not None:
            pose, action = parents[pose]
            path.append(action)
        for action in reversed(path):
            self.apply(action)

    def near_table(self, position=None):
        y, x = self.position if position is None else position
        return any(
            self.block((y + dy, x + dx)) == BlockType.CRAFTING_TABLE.value
            for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx
        )

    def mark(self, task):
        if task not in self.achieved:
            self.achieved[task] = {
                "action_count": len(self.actions), "position": list(self.position),
                "inventory": dict(self.inventory),
            }

    def apply(self, action):
        """Apply only the static mechanics needed for these five goals."""
        action = int(action)
        target = self.front()
        block = self.block(target)
        inv = self.inventory
        self.actions.append(Action(action).name)
        if action in MOVES:
            dy, dx = MOVES[action]
            target = self.position[0] + dy, self.position[1] + dx
            block = self.block(target)
            if block == BlockType.LAVA.value:
                raise ValueError("A static witness attempted to enter lava.")
            self.facing = action
            if block not in SOLID:
                self.position = target
            return
        if action == Action.DO.value:
            material = {
                BlockType.TREE.value: "wood", BlockType.STONE.value: "stone",
                BlockType.COAL.value: "coal", BlockType.IRON.value: "iron",
            }.get(block)
            if material is None or (material in {"stone", "coal"} and not inv["wood_pickaxe"]) or (
                material == "iron" and not inv["stone_pickaxe"]
            ):
                raise ValueError("Invalid mining action in the static witness.")
            inv[material] = min(9, inv[material] + 1)
            self.harvested[material] += 1
            self.terrain[target[0]][target[1]] = (
                BlockType.GRASS.value if material == "wood" else BlockType.PATH.value
            )
            if material in {"stone", "iron"}:
                self.mark(f"collect_{material}")
        elif action == Action.PLACE_TABLE.value:
            if inv["wood"] < 2 or block in SOLID:
                raise ValueError("Invalid table placement in the static witness.")
            inv["wood"] -= 2
            self.terrain[target[0]][target[1]] = BlockType.CRAFTING_TABLE.value
            self.mark("place_table")
        elif action == Action.PLACE_STONE.value:
            if inv["stone"] < 1 or (block in SOLID and block != BlockType.WATER.value):
                raise ValueError("Invalid bridge placement in the static witness.")
            inv["stone"] -= 1
            self.terrain[target[0]][target[1]] = BlockType.STONE.value
            self.bridges.append({"position": list(target), "replaced": BlockType(block).name})
        elif action in {Action.MAKE_WOOD_PICKAXE.value, Action.MAKE_STONE_PICKAXE.value}:
            stone = int(action == Action.MAKE_STONE_PICKAXE.value)
            if not self.near_table() or inv["wood"] < 1 or inv["stone"] < stone:
                raise ValueError("Invalid crafting action in the static witness.")
            inv["wood"] -= 1
            inv["stone"] -= stone
            tool = "stone_pickaxe" if stone else "wood_pickaxe"
            inv[tool] = min(9, inv[tool] + 1)
            self.mark(f"make_{tool}")
        else:
            raise ValueError(f"Unsupported static witness action: {action}.")

    def expand(self, *, stop_on=None):
        """Collect reachable resources and clear passages until the frontier stops expanding."""
        while True:
            parents = self.poses()
            selected = None
            for pose in parents:
                block = self.block(self.front(pose))
                mineable = block == BlockType.TREE.value or (
                    self.inventory["wood_pickaxe"] and block in {BlockType.STONE.value, BlockType.COAL.value}
                ) or (self.inventory["stone_pickaxe"] and block == BlockType.IRON.value)
                bridgeable = self.inventory["wood_pickaxe"] and self.inventory["stone"] and (
                    block in {BlockType.WATER.value, BlockType.LAVA.value}
                )
                if mineable or bridgeable:
                    selected = pose, bool(bridgeable)
                    break
            if selected is None:
                return
            pose, bridgeable = selected
            self.follow(parents, pose)
            if bridgeable:
                self.apply(Action.PLACE_STONE.value)
            self.apply(Action.DO.value)
            if stop_on in self.achieved:
                return

    def craft_stone_pickaxe(self):
        if self.inventory["wood"] < 1 or self.inventory["stone"] < 1:
            return
        parents = self.poses()
        pose = next((pose for pose in parents if self.near_table(pose[:2])), None)
        if pose is None:
            return
        self.follow(parents, pose)
        self.apply(Action.MAKE_STONE_PICKAXE.value)


def plan_reachability(state):
    """Certify successes by witnesses; do not label a failed heuristic search as impossibility."""
    counts = resources.resource_counts(state.map)
    quantities = resources.assess_resources(counts)
    explorer = Explorer(state)
    explorer.expand()
    bare_wood = explorer.harvested["wood"]
    tasks = {}
    for task, assessment in quantities.items():
        if not assessment["sufficient"]:
            status, reason = "unreachable", f"Insufficient total resources: {assessment['missing']}."
        elif bare_wood < (2 if task == "place_table" else 3):
            status, reason = "unreachable", (
                f"Only {bare_wood} wood is reachable without tools; "
                "a table needs 2 and the first wooden pickaxe needs 3 total."
            )
        else:
            status, reason = "unresolved", "No verified witness has been found yet."
        tasks[task] = {"status": status, "reachable": False if status == "unreachable" else None,
                       "reason": reason}
    parents = explorer.poses()
    candidates = []
    if any(task["status"] == "unresolved" for task in tasks.values()):
        candidates = [pose for pose in parents if explorer.block(explorer.front(pose)) not in SOLID]
    witnesses = []
    for candidate in candidates:
        trial = copy.deepcopy(explorer)
        trial.follow(parents, candidate)
        trial.apply(Action.PLACE_TABLE.value)
        if trial.inventory["wood"]:
            trial.apply(Action.MAKE_WOOD_PICKAXE.value)
            trial.expand()
            trial.craft_stone_pickaxe()
            if trial.inventory["stone_pickaxe"] and tasks["collect_iron"]["status"] == "unresolved":
                trial.expand(stop_on="collect_iron")
        new = {task: hit for task, hit in trial.achieved.items() if tasks[task]["status"] == "unresolved"}
        if new:
            witness_id = len(witnesses)
            end = max(hit["action_count"] for hit in new.values())
            actions = trial.actions[:end]
            witnesses.append({
                "actions": actions, "action_count": len(actions),
                "bridge_count": actions.count("PLACE_STONE"), "verified_with_craftax": False,
            })
            for task, hit in new.items():
                tasks[task] = {
                    "status": "reachable", "reachable": True,
                    "reason": "A static action witness reaches this achievement.",
                    "witness_id": witness_id, **hit,
                }
        if all(task["status"] != "unresolved" for task in tasks.values()):
            break
    return {
        "bare_hand_reachable_wood": bare_wood,
        "tasks": tasks, "witnesses": witnesses,
        "all_tasks_reachable": all(task["reachable"] is True for task in tasks.values()),
    }


class StaticVerifier:
    """Replay certificates using installed Craftax mechanics, with dynamic hazards disabled."""

    MAX_ACTIONS = 65536

    def __init__(self, static_params):
        import jax
        import jax.numpy as jnp
        from craftax.craftax_classic import game_logic

        indices = jnp.array(list(TASK_ACHIEVEMENTS.values()))

        @jax.jit
        def replay(initial, actions, count):
            def step(index, carry):
                current, hits, entered_lava = carry
                action = actions[index]
                current = game_logic.do_crafting(current, action)
                current = game_logic.do_action(jax.random.PRNGKey(0), current, action, static_params)
                current = game_logic.place_block(current, action, static_params)
                current = game_logic.move_player(current, action)
                current = game_logic.cap_inventory(current)
                hits = jnp.where((hits < 0) & current.achievements[indices], index + 1, hits)
                entered_lava = entered_lava | (current.map[tuple(current.player_position)] == BlockType.LAVA.value)
                return current, hits, entered_lava

            initial = initial.replace(
                mob_map=jnp.zeros_like(initial.mob_map),
                cows=initial.cows.replace(mask=jnp.zeros_like(initial.cows.mask),
                                          health=jnp.zeros_like(initial.cows.health)),
                zombies=initial.zombies.replace(mask=jnp.zeros_like(initial.zombies.mask),
                                                health=jnp.zeros_like(initial.zombies.health)),
                skeletons=initial.skeletons.replace(mask=jnp.zeros_like(initial.skeletons.mask),
                                                    health=jnp.zeros_like(initial.skeletons.health)),
            )
            return jax.lax.fori_loop(
                0, count, step, (initial, jnp.full((len(indices),), -1), jnp.array(False)),
            )

        self.replay = replay

    def verify(self, state, plan):
        import numpy as np

        for number, witness in enumerate(plan["witnesses"]):
            if len(witness["actions"]) > self.MAX_ACTIONS:
                raise ValueError("A reachability witness exceeded the verification buffer.")
            actions = np.zeros(self.MAX_ACTIONS, dtype=np.int32)
            actions[:len(witness["actions"])] = [Action[action].value for action in witness["actions"]]
            _, hits, lava = self.replay(state, actions, np.int32(len(witness["actions"])))
            if bool(lava):
                raise ValueError("Craftax verification detected lava entry in a witness.")
            for task, hit in zip(TASK_ACHIEVEMENTS, np.asarray(hits).tolist(), strict=True):
                expected = plan["tasks"][task]
                if expected.get("witness_id") == number and expected["action_count"] != hit:
                    raise ValueError(f"Craftax did not confirm the witness for {task}.")
            witness["verified_with_craftax"] = True


def audit_reachability():
    verifier = None

    def inspect(state, *, env, params):
        nonlocal verifier
        if verifier is None:
            verifier = StaticVerifier(env.static_env_params)
        result = plan_reachability(state)
        verifier.verify(state, result)
        return result

    report = resources.audit_worlds(inspect_state=inspect)
    report["schema_version"] = "cmc.world_reachability.v1"
    report["quantity_summary"] = report.pop("summary")
    root = Path(__file__).resolve().parents[2]
    report["source"]["audit_files_sha256"] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("shared/worlds/reachability.py", "shared/worlds/resources.py", "shared/environment.py")
    }
    report["scope"] = {
        "criterion": "Static access to goal resources with verified action witnesses.",
        "assumptions": [
            "Full-map offline inspection; every task starts from the saved empty-inventory reset.",
            "Cardinal movement and facing, blocked turns, tool requirements, inventory cap 9 and table adjacency.",
            "Trees, stone and coal can open passages with the required tools.",
            "Water/lava bridges place a stone and mine it into PATH, recovering the stone.",
            "Witnesses replay installed Craftax crafting, interaction, placement and movement mechanics.",
        ],
        "limitations": [
            "Mobs, arrows, hunger, thirst, energy and health dynamics are excluded.",
            "Witnesses establish static reachability, not survival or completion within the episode decision budget.",
            "Witness routes are not optimized: their lengths are not lower bounds on required gameplay decisions.",
            "A failed construction search is unresolved unless a resource/prerequisite impossibility is established.",
            "Witness plans are offline certificates and are not model trajectories or agent action overrides.",
        ],
    }
    worlds = report["worlds"]
    all_reachable = [world["environment_seed"] for world in worlds if world["reachability"]["all_tasks_reachable"]]
    report["reachability_summary"] = {
        "all_tasks_reachable_count": len(all_reachable), "all_tasks_reachable_seeds": all_reachable,
        "worlds_checked": len(worlds),
        "not_all_tasks_reachable_seeds": [
            world["environment_seed"] for world in worlds if not world["reachability"]["all_tasks_reachable"]
        ],
        "by_task": {
            task: {
                **{
                    status + "_seeds": [
                        world["environment_seed"] for world in worlds
                        if world["reachability"]["tasks"][task]["status"] == status
                    ]
                    for status in ("reachable", "unreachable", "unresolved")
                },
                **{
                    status + "_count": sum(
                        world["reachability"]["tasks"][task]["status"] == status for world in worlds
                    )
                    for status in ("reachable", "unreachable", "unresolved")
                },
            }
            for task in resources.TASK_REQUIREMENTS
        },
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output in {
        WORLD_SEEDS_PATH.resolve(), metadata_path(WORLD_SEEDS_PATH).resolve(),
        resources.DEFAULT_OUTPUT.resolve(),
    }:
        parser.error("Reachability must be saved separately from the pool and quantity report.")
    try:
        report = audit_reachability()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot audit reachability: {exc}\n")
    print("Task                  Reachable  Unreachable  Unresolved")
    for task, entry in report["reachability_summary"]["by_task"].items():
        print(f"{task:<22}{len(entry['reachable_seeds']):>9}{len(entry['unreachable_seeds']):>13}"
              f"{len(entry['unresolved_seeds']):>12}")
        if entry["unreachable_seeds"]:
            print("  Unreachable seeds:", entry["unreachable_seeds"])
        if entry["unresolved_seeds"]:
            print("  Unresolved seeds:", entry["unresolved_seeds"])
    print("All five tasks statically reachable:", report["reachability_summary"]["all_tasks_reachable_count"])
    print(f"Report: {output}")
    print("World pool and model trajectories unchanged; no model API used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
