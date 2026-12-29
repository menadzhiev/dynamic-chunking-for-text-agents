"""List completed and pending task/world/generation combinations without model requests."""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

PROJECT_ROOT = next(path for path in Path(__file__).resolve().parents
                    if (path / "shared/worlds/pool.py").is_file())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

collection = import_module("tasks.01_zero_shot.prod.trajectory_collection.collection")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=collection.RESULTS_DIR)
    parser.add_argument("--worlds", nargs="+", type=int, help="Environment seeds, not pool indices.")
    parser.add_argument("--tasks", nargs="+", choices=list(collection.TASK_LIMITS))
    parser.add_argument("--show-missing", action="store_true", help="Also list absent combinations.")
    parser.add_argument("--json", action="store_true", help="Print all statuses as JSON.")
    args = parser.parse_args(argv)
    try:
        entries = collection.scan_results(
            args.results_dir, worlds=args.worlds if args.worlds is not None
            else collection.WORLD_SEEDS, tasks=args.tasks,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot inspect collection: {exc}\n")
    if args.json:
        print(json.dumps(entries, indent=2))
        return 0
    for task in dict.fromkeys(e["task"] for e in entries):
        rows = [e for e in entries if e["task"] == task]
        counts = {s: sum(e["status"] == s for e in rows)
                  for s in ("complete", "running", "incomplete", "missing")}
        print(f"{task}: complete={counts['complete']}/{len(rows)} | "
              f"running={counts['running']} | incomplete={counts['incomplete']} | missing={counts['missing']}")
        for row in rows:
            if row["status"] == "missing" and not args.show_missing:
                continue
            detail = row["problem"] or row["stop_reason"] or "no file"
            print(f"  env_seed={row['environment_seed']} gen_seed={row['generation_seed']} "
                  f"{row['status']}: {detail}")
    complete = sum(e["status"] == "complete" for e in entries)
    print(f"Total: {complete}/{len(entries)} complete; {len(entries) - complete} pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
