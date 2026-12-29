"""Collect missing outcomes for selected fixed worlds and both generation seeds."""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

PROJECT_ROOT = next(path for path in Path(__file__).resolve().parents
                    if (path / "shared/worlds/pool.py").is_file())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.config import DEFAULT_CONFIG_PATH, load_experiment_config

collection = import_module("tasks.01_zero_shot.prod.trajectory_collection.collection")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    worlds = parser.add_mutually_exclusive_group(required=True)
    worlds.add_argument("--worlds", nargs="+", type=int, help="Environment seeds, not pool indices.")
    worlds.add_argument("--worlds-file", type=Path, help="JSON array of environment seeds.")
    parser.add_argument("--tasks", nargs="+", choices=list(collection.TASK_LIMITS))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--provider", choices=collection.PROVIDERS, default="immers_cloud")
    parser.add_argument("--results-dir", type=Path, help="Defaults to a separate directory for each provider.")
    parser.add_argument("--token-file", type=Path, help="Optional explicit local token file.")
    parser.add_argument("--token-id", help="Account/token identifier ij, for example 11 or 12.")
    parser.add_argument("--retry-invalid-responses", action=argparse.BooleanOptionalAction, default=False,
                        help="Include previous invalid_response outcomes in the queue (default: skip them).")
    parser.add_argument("--dry-run", action="store_true", help="List pending runs without writing or using API.")
    parser.add_argument("--quiet", action="store_true", help="Print episode outcomes without every decision.")
    parser.add_argument("--progress-json", action="store_true", help="Emit saved-checkpoint events for notebook display.")
    args = parser.parse_args(argv)
    if args.results_dir is None:
        args.results_dir = collection.default_results_dir(args.provider)
    if args.results_dir.resolve() in {
        Path(__file__).with_name("results").resolve(), (collection.STAGE_ROOT / "results").resolve(),
    }:
        args.results_dir = collection.default_results_dir(args.provider)
        print(f"Legacy results path redirected to: {args.results_dir}", flush=True)
    try:
        token_id, token_file = collection.resolve_selection(
            token_id=args.token_id, token_file=args.token_file, provider=args.provider,
        )
        seeds = json.loads(args.worlds_file.read_text(encoding="utf-8")) if args.worlds_file else args.worlds
        if not isinstance(seeds, list):
            raise ValueError("The worlds file must contain a JSON array of environment seeds.")
        collection.build_plan(seeds, args.tasks)
        config = load_experiment_config(args.config)
        if args.dry_run:
            # Check a previous protocol without creating or updating it.
            manifest = collection.load_manifest(args.results_dir)
            if manifest and manifest["protocol"] != collection.protocol_payload(config, provider=args.provider):
                raise ValueError("Collection inputs differ from the frozen protocol.")
            entries = collection.scan_collection_results(
                args.results_dir, provider=args.provider, worlds=seeds, tasks=args.tasks, config=config,
            )
            pending = [e for e in entries if collection.is_pending(
                e, retry_invalid_responses=args.retry_invalid_responses,
            )]
            for item in pending:
                print(collection.trajectory_path(args.results_dir, item))
            busy = sum(e["status"] == "running" for e in entries)
            skipped_invalid = sum(e["status"] in {"missing", "incomplete"} and collection.skip_invalid_response(
                e, retry_invalid_responses=args.retry_invalid_responses,
            ) for e in entries)
            print(f"Selected: {len(entries)} | pending: {len(pending)} | running: {busy} "
                  f"| skipped invalid_response: {skipped_invalid} | no model requests made.")
            return 0
        def progress(event):
            print(collection.PROGRESS_PREFIX + json.dumps(event), flush=True)

        return collection.collect(config, seeds, tasks=args.tasks,
                                  results_dir=args.results_dir, verbose=not args.quiet,
                                  on_checkpoint=progress if args.progress_json else None,
                                  token_file=token_file, token_id=token_id, provider=args.provider,
                                  retry_invalid_responses=args.retry_invalid_responses)
    except KeyboardInterrupt:
        print("Collection interrupted.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot collect trajectories: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
