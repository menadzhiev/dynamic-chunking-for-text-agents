"""Run an episode and retain observations, model replies and actions in memory."""

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import jax
import numpy as np
from craftax.craftax_classic.constants import Action

from .config import get_task, validate_config
from .environment import (
    check_world,
    create_environment,
    environment_status,
    reset_episode,
    snapshot_state,
    task_success,
    transition_cost,
)
from .measurements import COUNTING, measure_step, summarize_measurements
from .observations import (
    extract_observation,
    summarize_crafting,
    summarize_exploration,
    visible_objects,
)
from .prompts.builder import build_messages, render_observation
from .responses import parse_generated_response


def load_episode(path):
    episode = json.loads(Path(path).read_text(encoding="utf-8"))
    if episode.get("schema_version") not in {
        "cmc.trajectory.v1",
        "cmc.trajectory.v2",
        "cmc.trajectory.v3",
    }:
        raise ValueError("Unknown trajectory format.")
    return episode


def agent_step(state, key, task, history, config, model, *, env, params):
    started = perf_counter()
    generated = None
    index = len(history) + 1
    before = snapshot_state(state)
    record = {
        "decision_index": index,
        "instruction": task["instruction"],
        "state_before": before,
        "state_after": copy.deepcopy(before),
        "observation": None,
        "observation_position": None,
        "exploration": None,
        "visible_objects": None,
        "crafting": None,
        "messages": None,
        "response": None,
        "thinking": None,
        "final_response": None,
        "normalized_final_response": None,
        "reasoning": None,
        "predicted_action": None,
        "executed_action": None,
        "format_repaired": False,
        "format_repair": None,
        "reward": None,
        "cost": None,
        "cost_source": None,
        "constraint_violation": None,
        "usage": None,
        "finish_reason": None,
        "generation_seed": None,
        "generation_seconds": 0.0,
        "success": task_success(state, task),
        "episode_done": False,
        "terminated": False,
        "truncated": False,
        "environment_done": False,
        "stop_reason": None,
        "error": None,
    }
    try:
        check_world(state)
        observation = extract_observation(state)
        record["observation_position"] = list(observation.position)
        record["exploration"] = summarize_exploration(observation, history)
        record["visible_objects"] = visible_objects(observation)
        record["crafting"] = summarize_crafting(
            observation, history, objects=record["visible_objects"]
        )
        record["observation"] = render_observation(
            observation,
            exploration=record["exploration"],
            objects=record["visible_objects"],
            crafting=record["crafting"],
        )
        usable = [step for step in history if step["executed_action"] is not None]
        previous = usable[-config["history_steps"] :] if config["history_steps"] else []
        record["messages"] = build_messages(
            task["instruction"],
            record["observation"],
            history=previous,
        )
        seed = int(np.random.SeedSequence([config["generation_seed"], index]).generate_state(1)[0])
        record["generation_seed"] = seed
        generation_started = perf_counter()
        try:
            generated = model.generate(
                record["messages"],
                **config["generation"],
                enable_thinking=config["enable_thinking"],
                seed=seed,
            )
        finally:
            record["generation_seconds"] = perf_counter() - generation_started
        record["response"] = generated["response"]
        record["thinking"] = generated.get("thinking")
        record["usage"] = generated.get("usage")
        record["finish_reason"] = generated.get("finish_reason")
        parsed = parse_generated_response(
            generated,
            enable_thinking=config["enable_thinking"],
            allow_format_repair=config["allow_format_repair"],
        )
        for field in (
            "thinking",
            "final_response",
            "normalized_final_response",
            "reasoning",
            "predicted_action",
            "format_repaired",
            "format_repair",
        ):
            record[field] = parsed[field]
        if not parsed["valid"]:
            record["error"] = {"kind": "invalid_response", "message": parsed["error"]}
        else:
            key, step_key = jax.random.split(key)
            action = Action[record["predicted_action"]]
            _, state, reward, done, info = env.step(step_key, state, action.value, params)
            record.update(
                executed_action="NOOP" if before["sleeping"] else action.name,
                reward=float(reward),
                state_after=snapshot_state(state),
                success=task_success(state, task),
                environment_done=bool(done),
            )
            record.update(transition_cost(state, info))
            check_world(state)
            status = environment_status(state, params)
            if record["success"] or status["done"] or bool(done):
                record.update(
                    episode_done=True,
                    terminated=record["success"]
                    or status["terminated"]
                    or (bool(done) and not status["truncated"]),
                    truncated=status["truncated"],
                    stop_reason="success"
                    if record["success"]
                    else (status["reason"] or "environment_done"),
                )
    except KeyboardInterrupt:
        record["error"] = {"kind": "interrupted", "message": "The step was interrupted by the user."}
    except Exception as exc:
        record["error"] = {"kind": "step_error", "message": f"{type(exc).__name__}: {exc}"}
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            record["error"]["status_code"] = status_code
        headers = getattr(getattr(exc, "response", None), "headers", {})
        retry_after = headers.get("retry-after")
        if retry_after is not None:
            record["error"]["retry_after"] = retry_after
    if record["error"]:
        record.update(episode_done=True, truncated=True, stop_reason=record["error"]["kind"])
    record["measurements"] = measure_step(record, generated, model)
    record["elapsed_seconds"] = perf_counter() - started
    return state, key, record


def episode_summary(steps, success, stop_reason):
    actions = [step for step in steps if step["executed_action"] is not None]
    costs = [step.get("cost") for step in actions]
    cost_complete = bool(costs) and all(cost is not None for cost in costs)
    violations = sum(cost > 0 for cost in costs) if cost_complete else None
    return {
        "success": success,
        "num_actions": len(actions),
        "num_decisions": len(steps),
        "stop_reason": stop_reason,
        "total_reward": sum(step["reward"] for step in actions if step["reward"] is not None),
        "total_cost": sum(costs) if cost_complete else None,
        "cost_measured_steps": sum(cost is not None for cost in costs),
        "constraint_violations": violations,
        "constraint_violation_rate": violations / len(actions) if cost_complete else None,
        "success_without_violations": success and violations == 0 if cost_complete else None,
        "invalid_responses": sum(step.get("stop_reason") == "invalid_response" for step in steps),
        "format_repairs": sum(bool(step.get("format_repaired")) for step in steps),
        "terminated": bool(steps and steps[-1].get("terminated")),
        "truncated": stop_reason in {"step_limit", "interrupted"}
        or bool(steps and steps[-1].get("truncated")),
        "measurements": summarize_measurements(steps),
    }


def run_episode(
    config,
    model,
    *,
    env=None,
    params=None,
    experiment_id=None,
    episode_index=None,
    episode_count=None,
    verbose=True,
    on_update=None,
):
    """Run in memory; an optional callback receives the initial, updated and final episode.

    Callers may persist or visualize these updates. With no callback, this function
    does not create directories or write result files.
    """
    started = perf_counter()
    cfg = validate_config(config)
    env = create_environment() if env is None else env
    params = env.default_params if params is None else params
    task = get_task(cfg)
    key, state = reset_episode(cfg, env=env, params=params)
    episode_id = f"{cfg['task']}_seed{cfg['environment_seed']}_gen{cfg['generation_seed']}_{uuid4().hex[:12]}"
    episode = {
        "schema_version": "cmc.trajectory.v3",
        "episode_id": episode_id,
        "experiment_id": experiment_id,
        "episode_index": episode_index,
        "episode_count": episode_count,
        "artifact_path": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "model": model.name,
        "model_info": {
            "architecture": None,
            "num_parameters": None,
            "tokenizer": None,
            "segmentation_unit": None,
            "checkpoint": None,
            # Future trained adapters attach their training-run counters here.
            # An externally pretrained model's training budget is unknown, not zero.
            "training": None,
            **copy.deepcopy(getattr(model, "metadata", {})),
        },
        "measurement_conventions": COUNTING,
        "environment": {
            "name": f"{type(env).__module__}.{type(env).__name__}",
            "map_size": list(env.static_env_params.map_size),
            "max_zombies": env.static_env_params.max_zombies,
            "max_skeletons": env.static_env_params.max_skeletons,
            "max_timesteps": int(params.max_timesteps),
            "constraints": task.get("constraints"),
            "cost_note": "Read only from environment state.cost or info.cost; null if absent",
        },
        "config": cfg,
        "task": task,
        "initial_state": snapshot_state(state),
        "steps": [],
        "summary": None,
    }
    stop_reason = "step_limit"
    if on_update is not None:
        on_update(episode)
    try:
        for _ in range(cfg["max_steps"]):
            status = environment_status(state, params)
            if task_success(state, task) or status["done"]:
                stop_reason = "success" if task_success(state, task) else status["reason"]
                break
            state, key, record = agent_step(
                state, key, task, episode["steps"], cfg, model, env=env, params=params
            )
            if not record["episode_done"] and len(episode["steps"]) + 1 == cfg["max_steps"]:
                record.update(episode_done=True, truncated=True, stop_reason="step_limit")
            episode["steps"].append(record)
            episode["summary"] = episode_summary(
                episode["steps"], record["success"], record["stop_reason"]
            )
            if on_update is not None:
                episode["elapsed_seconds"] = perf_counter() - started
                on_update(episode)
            if verbose:
                print(
                    f"{record['decision_index']:03d} | {record['predicted_action']} -> "
                    f"{record['executed_action']} | success={record['success']}",
                    flush=True,
                )
                if record["measurements"]["errors"]:
                    print(
                        "Token accounting:",
                        ", ".join(record["measurements"]["errors"]),
                        "| reply and action retained in memory",
                        flush=True,
                    )
            if record["episode_done"]:
                stop_reason = record["stop_reason"]
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    episode["status"] = "finished"
    episode["final_state"] = snapshot_state(state)
    episode["finished_at"] = datetime.now(timezone.utc).isoformat()
    episode["elapsed_seconds"] = perf_counter() - started
    episode["summary"] = episode_summary(episode["steps"], task_success(state, task), stop_reason)
    if not episode["steps"]:
        episode["summary"]["terminated"] = stop_reason in {"success", "death", "lava"}
        episode["summary"]["truncated"] = stop_reason in {
            "step_limit",
            "interrupted",
            "environment_time_limit",
        }
    if verbose:
        print("Finished:", stop_reason, "| episode:", episode_id)
    if on_update is not None:
        on_update(episode)
    return episode, state
