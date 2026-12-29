"""Deterministic world-level stratification; persisted assignments never migrate."""

from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4

SPLITS = ("train", "validation", "test")
ALGORITHM = "cmc.world_split.v2_task_balanced"
DEFAULT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}


def validate_ratios(ratios):
    if (set(ratios) != set(SPLITS)
            or any(type(ratios[s]) not in (int, float) or not math.isfinite(ratios[s])
                   or not 0 < ratios[s] < 1 for s in SPLITS)
            or not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-9)):
        raise ValueError("Ratios must contain positive train/validation/test fractions summing to 1.")
    return {s: float(ratios[s]) for s in SPLITS}


def target_counts(size, ratios):
    raw = {s: size * ratios[s] for s in SPLITS}
    counts = {s: math.floor(raw[s]) for s in SPLITS}
    order = sorted(SPLITS, key=lambda s: (-(raw[s] - counts[s]), SPLITS.index(s)))
    for split in order[:size - sum(counts.values())]:
        counts[split] += 1
    return counts


def _tie(seed, world):
    return hashlib.sha256(f"{ALGORITHM}:{seed}:{world}".encode()).hexdigest()


def _balanced_assignment(features, ratios, seed, fixed=None):
    fixed = dict(fixed or {})
    totals = Counter(task for tasks in features.values() for task in tasks)
    targets = {task: target_counts(n, ratios) for task, n in totals.items()}
    quotas = target_counts(len(features), ratios)
    assigned = dict(fixed)
    sizes = Counter(fixed.values())
    counts = {s: Counter(task for world, split in fixed.items() if split == s
                         for task in features[world]) for s in SPLITS}
    remaining = sorted(set(features) - set(fixed), key=lambda world: (
        min(totals[t] for t in features[world]), -len(features[world]), _tie(seed, world)))

    def cost_delta(world, split, change):
        return sum(((counts[split][task] + change - targets[task][split]) ** 2
                    - (counts[split][task] - targets[task][split]) ** 2) / totals[task]
                   for task in sorted(features[world]))

    for world in remaining:
        possible = [s for s in SPLITS if sizes[s] < quotas[s]]
        # Existing assignments take precedence if added worlds change rounding quotas.
        if not possible:
            possible = list(SPLITS)
        split = min(possible, key=lambda s: (cost_delta(world, s, 1),
                                            sizes[s] / max(quotas[s], 1), SPLITS.index(s)))
        assigned[world] = split
        sizes[split] += 1
        counts[split].update(features[world])

    # Swap only newly assigned worlds. Group capacities and old assignments stay fixed.
    movable = sorted(set(features) - set(fixed), key=lambda world: _tie(seed, world))
    for _ in range(100):
        best, best_delta = None, -1e-12
        for i, left in enumerate(movable):
            a = assigned[left]
            for right in movable[i + 1:]:
                b = assigned[right]
                if a == b or features[left] == features[right]:
                    continue
                delta = 0.0
                for task in sorted(features[left] ^ features[right]):
                    direction = 1 if task in features[right] else -1
                    for split, change in ((a, direction), (b, -direction)):
                        old = counts[split][task] - targets[task][split]
                        delta += ((old + change) ** 2 - old ** 2) / totals[task]
                if delta < best_delta:
                    best, best_delta = (left, right), delta
        if best is None:
            break
        left, right = best
        a, b = assigned[left], assigned[right]
        for task in features[left]:
            counts[a][task] -= 1
            counts[b][task] += 1
        for task in features[right]:
            counts[b][task] -= 1
            counts[a][task] += 1
        assigned[left], assigned[right] = b, a
    return assigned


def plan_path(directory, ratios, seed):
    key = hashlib.sha256(json.dumps({"ratios": validate_ratios(ratios), "seed": seed},
                                   sort_keys=True).encode()).hexdigest()[:12]
    return Path(directory) / f"world_split_{key}.json"


def build_plan(examples, *, ratios=None, seed=42, path=None):
    ratios = validate_ratios(DEFAULT_RATIOS if ratios is None else ratios)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("split_seed must be an integer in [0, 2**32).")
    features = defaultdict(set)
    for row in examples:
        features[row["environment_seed"]].add(row["task"])
    if len(features) < 3 or min(target_counts(len(features), ratios).values()) == 0:
        raise ValueError("Not enough worlds for three nonempty splits with these ratios.")

    def create():
        fixed = {}
        if path and Path(path).exists():
            saved = json.loads(Path(path).read_text())
            if (saved["algorithm"] != ALGORITHM or saved["ratios"] != ratios or saved["seed"] != seed):
                raise ValueError("Saved world plan uses different settings. Choose another plan path.")
            for split in SPLITS:
                for world in saved["world_split"][split]:
                    if world in fixed:
                        raise ValueError("Saved world plan contains overlapping worlds.")
                    fixed[world] = split
            fingerprint = hashlib.sha256(json.dumps(saved["world_split"], sort_keys=True).encode()).hexdigest()
            if saved.get("assignment_sha256") != fingerprint:
                raise ValueError("Saved world assignments were changed.")
        # Keep missing old worlds in the registry, but balance/emit only the current data.
        assignment = _balanced_assignment(features, ratios, seed,
            {world: split for world, split in fixed.items() if world in features})
        assignment = fixed | assignment
        worlds = {s: sorted(w for w, split in assignment.items() if split == s) for s in SPLITS}
        plan = {"algorithm": ALGORITHM, "ratios": ratios, "seed": seed, "world_split": worlds,
                "assignment_sha256": hashlib.sha256(json.dumps(worlds, sort_keys=True).encode()).hexdigest()}
        if path:
            target = Path(path)
            temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
            try:
                temporary.write_text(json.dumps(plan, indent=2) + "\n")
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        return plan

    if path is None:
        return create()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return create()


def partition(examples, plan):
    membership = {w: split for split, worlds in plan["world_split"].items() for w in worlds}
    parts = {s: [] for s in SPLITS}
    for row in examples:
        parts[membership[row["environment_seed"]]].append(row)
    worlds = {s: sorted({r["environment_seed"] for r in rows}) for s, rows in parts.items()}
    return parts, worlds


def validate_partition(parts, *, expected_ids=None, expected_worlds=None, require_place_table_subset=True):
    """Raise before export on cross-task/world leakage, omissions or duplicates."""
    if set(parts) != set(SPLITS):
        raise ValueError("Missing train/validation/test partition.")
    worlds, tasks, ids, trajectories = {}, {}, set(), {}
    for split, rows in parts.items():
        if not rows:
            raise ValueError(f"Empty partition: {split}.")
        worlds[split] = {r["environment_seed"] for r in rows}
        tasks[split] = defaultdict(set)
        for row in rows:
            if row["id"] in ids:
                raise ValueError(f"Repeated example across partitions: {row['id']}")
            ids.add(row["id"])
            tasks[split][row["task"]].add(row["environment_seed"])
            key = (row["task"], row["environment_seed"], row["generation_seed"])
            if key in trajectories and trajectories[key] != split:
                raise ValueError("One trajectory belongs to multiple partitions.")
            trajectories[key] = split
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            overlap = worlds[left] & worlds[right]
            if overlap:
                raise ValueError(f"World leakage between {left} and {right}: {sorted(overlap)}")
    if expected_ids is not None and ids != set(expected_ids):
        raise ValueError("Examples were lost or added during partitioning.")
    if expected_worlds is not None and worlds != {s: set(expected_worlds[s]) for s in SPLITS}:
        raise ValueError("Data world assignments differ from the displayed/saved world lists.")
    all_tasks = set().union(*(set(v) for v in tasks.values()))
    if require_place_table_subset and "place_table" in all_tasks:
        for split in SPLITS:
            for task in all_tasks:
                extra = tasks[split][task] - tasks[split]["place_table"]
                if extra:
                    raise ValueError(f"{task}/{split} contains worlds absent from place_table: {sorted(extra)}")
    return {"worlds_disjoint": True, "trajectories_disjoint": True, "examples_unique": True,
            "all_examples_assigned": True,
            "saved_worlds_match": True if expected_worlds is not None else "not requested",
            "place_table_subset": True if "place_table" in all_tasks else "not applicable"}


def reports(parts, ratios):
    task_totals = defaultdict(set)
    world_rows, by_world = [], defaultdict(list)
    for split, rows in parts.items():
        for row in rows:
            task_totals[row["task"]].add(row["environment_seed"])
            by_world[(split, row["environment_seed"])].append(row)
    for (split, world), rows in sorted(by_world.items(), key=lambda item: item[0][1]):
        world_rows.append({"world": world, "split": split, "tasks": ", ".join(sorted({r["task"] for r in rows})),
            "trajectories": len({(r["task"], r["generation_seed"]) for r in rows}), "examples": len(rows)})
    task_rows = []
    for task in sorted(task_totals):
        targets = target_counts(len(task_totals[task]), ratios)
        for split in SPLITS:
            rows = [r for r in parts[split] if r["task"] == task]
            n = len({r["environment_seed"] for r in rows})
            task_rows.append({"task": task, "split": split, "worlds": n, "target_worlds": targets[split],
                "world_fraction": n / len(task_totals[task]),
                "trajectories": len({(r["environment_seed"], r["generation_seed"]) for r in rows}),
                "examples": len(rows)})
    return world_rows, task_rows
