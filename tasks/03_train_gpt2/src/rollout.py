"""Evaluate the trained local model; every executed action comes from its generated XML."""

import importlib
from pathlib import Path
from time import perf_counter

import jax
import pandas as pd
from craftax.craftax_classic.constants import Action
from IPython.display import display

from shared.config import load_task_catalog
from shared.environment import (
    check_world,
    environment_status,
    reset_episode,
    snapshot_state,
    task_success,
)
from shared.observations import (
    extract_observation,
    summarize_crafting,
    summarize_exploration,
    visible_objects,
)
from shared.prompts.builder import render_observation
from shared.responses import parse_response
from shared.visualization import show_world

training = importlib.import_module("tasks.03_train_gpt2.src.training")
replay = importlib.import_module("tasks.03_train_gpt2.src.replay")
prompts = importlib.import_module("shared.prompt_formats")


def run_episode(model, tokenizer, env, *, task_name, seed, max_steps, output_path,
                history_steps=5, max_new_tokens=256, variant="5m", verbose=True,
                expected_map_sha256=None, input_format=prompts.FULL_FORMAT, prompt_builder=None):
    task = load_task_catalog()[task_name]
    key, state = reset_episode({"environment_seed": seed}, env=env)
    if expected_map_sha256 is not None:
        from shared.worlds.selection import world_record

        if world_record(seed, state)["map_sha256"] != expected_map_sha256:
            raise ValueError(f"World {seed} differs from its saved map. Check environment versions.")
    episode = {"schema_version": "cmc.gpt2_rollout.v1", "task": task_name,
               "artifact_path": str(Path(output_path).resolve()),
               "instruction": task["instruction"], "environment_seed": seed, "variant": variant,
               "max_steps": max_steps, "initial_state": snapshot_state(state),
               "input_format": input_format,
               "prompt": prompt_builder.metadata if prompt_builder else None,
               "decoding": {"do_sample": False, "max_new_tokens": max_new_tokens,
                            "action_filter": False, "format_repair": False},
               "steps": [], "status": "running"}
    training.save_json(output_path, episode)
    started = perf_counter()
    reason = "step_limit"
    for index in range(1, max_steps + 1):
        observation = extract_observation(state)
        objects = visible_objects(observation)
        crafting = summarize_crafting(observation, episode["steps"], objects=objects)
        exploration = summarize_exploration(observation, episode["steps"])
        text = render_observation(observation, objects=objects, crafting=crafting,
                                  exploration=exploration)
        if prompt_builder is not None:
            prompt = prompt_builder.build(task['instruction'], text, episode['steps'])
        else:
            prompt = prompts.build_prompt(task["instruction"], text, episode["steps"],
                                          history_steps=history_steps, input_format=input_format)
        record = {"decision_index": index, "observation_position": list(observation.position),
                  "visible_objects": objects, "crafting": crafting, "exploration": exploration,
                  "observation": text, "prompt": prompt, "state_before": snapshot_state(state),
                  "state_after": snapshot_state(state), "predicted_action": None,
                  "executed_action": None, "reasoning": None, "reward": None, "error": None}
        reply_started = perf_counter()
        try:
            generated = training.generate_reply(model, tokenizer, prompt, max_new_tokens=max_new_tokens)
        except ValueError as exc:
            record["error"] = str(exc)
            reason = "context_limit"
            episode["steps"].append(record)
            break
        record.update(**generated, generation_seconds=perf_counter() - reply_started)
        parsed = parse_response(generated["response"], allow_format_repair=False)
        record.update(reasoning=parsed["reasoning"], predicted_action=parsed["predicted_action"])
        if not parsed["valid"]:
            record["error"] = parsed["error"]
            reason = "invalid_response"
            episode["steps"].append(record)
            if verbose:
                print(f"{index:03d} | invalid_response | {generated['response']!r}", flush=True)
            break
        key, step_key = jax.random.split(key)
        _, state, reward, done, _ = env.step(step_key, state, Action[parsed["predicted_action"]].value,
                                            env.default_params)
        record.update(executed_action="NOOP" if record["state_before"]["sleeping"]
                      else parsed["predicted_action"], reward=float(reward),
                      state_after=snapshot_state(state))
        check_world(state)
        record["success"] = task_success(state, task)
        status = environment_status(state, env.default_params)
        episode["steps"].append(record)
        training.save_json(output_path, episode)
        if verbose:
            print(f"{index:03d} | {record['predicted_action']} | pos={record['state_after']['position']} "
                  f"| reward={record['reward']:.1f} | success={record['success']}", flush=True)
        if record["success"] or status["done"] or bool(done):
            reason = "success" if record["success"] else (status["reason"] or "environment_done")
            break
    episode.update(status="finished", final_state=snapshot_state(state))
    episode["summary"] = {"success": task_success(state, task), "stop_reason": reason,
                          "decisions": len(episode["steps"]),
                          "actions": sum(s["executed_action"] is not None for s in episode["steps"]),
                          "reward": sum(s["reward"] or 0.0 for s in episode["steps"]),
                          "seconds": perf_counter() - started}
    training.save_json(output_path, episode)
    return episode


def show_episode(episode):
    print(episode["summary"])
    replay_path = Path(episode["artifact_path"]).with_suffix(".html") if episode.get("artifact_path") else None
    display(replay.world_replay(episode, replay_path))
    display(show_world(episode["final_state"],
                       f"GPT-2 {episode.get('variant', '5m').upper()} · {episode['task']} · "
                       f"seed {episode['environment_seed']}",
                       return_figure=True))
    rows = [{"step": s["decision_index"], "reasoning": s.get("reasoning"),
             "action": s["predicted_action"], "executed": s["executed_action"],
             "position": s["state_after"]["position"], "wood": s["state_after"]["inventory"]["wood"],
             "reward": s["reward"], "error": s["error"]} for s in episode["steps"]]
    display(pd.DataFrame(rows).style.set_properties(**{
        "white-space": "normal", "text-align": "left", "max-width": "520px",
    }))
    if episode["steps"]:
        print("First generated response:\n" + (episode["steps"][0].get("response") or ""))


def summary_table(episodes):
    return pd.DataFrame([{"task": e["task"], "world": e["environment_seed"], **e["summary"]}
                         for e in episodes])
