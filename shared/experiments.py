"""Run one episode for every selected task and pair of seeds."""

import itertools
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

from .config import validate_config


def run_key(config):
    return config["task"], config["environment_seed"], config["generation_seed"]


def load_experiment(directory):
    manifest = yaml.safe_load((Path(directory) / "config.yaml").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not manifest.get("planned_runs"):
        raise ValueError("The archived config.yaml has no run plan.")
    return manifest


def run_experiment(
    config,
    model,
    *,
    tasks=None,
    environment_seeds=None,
    generation_seeds=None,
    env=None,
    params=None,
    verbose=True,
    stop_on_error=False,
):
    from .environment import create_environment
    from .trajectories import run_episode

    cfg = validate_config(config)
    selected_tasks = list(tasks) if tasks is not None else [cfg["task"]]
    seeds = list(environment_seeds) if environment_seeds is not None else [cfg["environment_seed"]]
    gen_seeds = list(generation_seeds) if generation_seeds is not None else [cfg["generation_seed"]]
    if not selected_tasks or not seeds or not gen_seeds:
        raise ValueError("Task and seed lists must be nonempty.")
    configs = [
        validate_config({**cfg, "task": task, "environment_seed": seed, "generation_seed": gen})
        for task, seed, gen in itertools.product(selected_tasks, seeds, gen_seeds)
    ]
    if len({run_key(c) for c in configs}) != len(configs):
        raise ValueError("The run plan contains duplicate task/seed combinations.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    experiment = {
        "experiment_id": f"zero_shot_{stamp}_{uuid4().hex[:8]}",
        "model": model.name,
        "settings": cfg,
        "planned_runs": [
            {k: c[k] for k in ("task", "environment_seed", "generation_seed")} for c in configs
        ],
        "episodes": [],
    }
    env = create_environment() if env is None else env
    if verbose:
        print("Experiment:", experiment["experiment_id"], "| episodes:", len(configs))
    episode = state = None
    for index, run_config in enumerate(configs, start=1):
        if verbose:
            print("\n" + "=" * 72, flush=True)
            print(
                f"Episode {index}/{len(configs)} | task: {run_config['task']} | "
                f"environment_seed={run_config['environment_seed']} | "
                f"generation_seed={run_config['generation_seed']}",
                flush=True,
            )
            print("-" * 72, flush=True)
        episode, state = run_episode(
            run_config,
            model,
            env=env,
            params=params,
            experiment_id=experiment["experiment_id"],
            episode_index=index,
            episode_count=len(configs),
            verbose=verbose,
        )
        experiment["episodes"].append(episode)
        if verbose:
            print("=" * 72, flush=True)
        reason = episode["summary"]["stop_reason"]
        if reason == "interrupted" or (
            stop_on_error and reason in {"step_error", "invalid_response"}
        ):
            break
    return experiment, episode, state
