"""Evaluate one saved training run without fitting weights or a tokenizer."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from shared.responses import parse_response
from shared.experiment_tools.results import inference_source
from shared.experiment_tools import prompting

from . import storage, training
from shared import prompt_formats as prompts

TASK_LIMITS = {"place_table": 50, "make_wood_pickaxe": 75, "collect_stone": 100,
               "make_stone_pickaxe": 125, "collect_iron": 150}


@dataclass
class EvaluationSession:
    variant: str
    run_dir: Path
    settings: dict
    training_dir: Path
    training_manifest: dict
    checkpoint_dir: Path
    test_examples: list
    world_seeds: list
    prompt_builder: object = None
    model: object = None
    tokenizer: object = None
    offline_metrics: list = field(default_factory=list)
    predictions: list = field(default_factory=list)
    online_rows: list = field(default_factory=list)
    episode_paths: list = field(default_factory=list)


def select_worlds(manifest, settings):
    split = settings.get("evaluation_split", "test")
    if split not in ("train", "validation", "test"):
        raise ValueError("evaluation_split must be train, validation or test.")
    worlds = settings.get("world_seeds")
    worlds = list(manifest["world_split"][split] if worlds is None else worlds)
    if (not worlds or len(worlds) != len(set(worlds))
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in worlds)):
        raise ValueError("Evaluation worlds must be distinct integer seeds in [0, 2**32).")
    source_worlds = manifest.get("source_world_split", manifest["world_split"])
    forbidden = set(source_worlds["train"]) | set(source_worlds["validation"])
    if split == "test" and forbidden.intersection(worlds):
        raise ValueError("Gameplay evaluation cannot use training or validation worlds.")
    if split != "test" and not set(worlds) <= set(manifest["world_split"][split]):
        raise ValueError(f"{split} diagnostics must use only saved {split} worlds.")
    limit = settings.get("world_limit")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("world_limit must be a positive integer or None.")
    return worlds if limit is None else worlds[:limit]


def select_examples(source, settings, worlds):
    """Read the chosen frozen split; optionally restrict diagnostics to gameplay scope."""
    split = settings.setdefault("evaluation_split", "test")
    scope = settings.setdefault("offline_scope", "all")
    if scope not in ("all", "selected"):
        raise ValueError("offline_scope must be all or selected.")
    examples = storage.read_rows(source / f"data/{split}.jsonl")
    if scope == "selected":
        examples = [e for e in examples if e["environment_seed"] in worlds
                    and e["task"] in settings["tasks"]]
    if not examples:
        raise ValueError(f"No saved {split} examples match the offline evaluation scope.")
    return examples


def prepare_evaluation(variant, settings):
    settings = deepcopy(settings)
    for key in ("batch_size", "max_new_tokens", "num_threads", "examples_per_task"):
        if type(settings.get(key)) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    tasks = settings.get("tasks")
    limits = settings.get("task_limits", TASK_LIMITS)
    if (not isinstance(tasks, list) or not tasks or len(tasks) != len(set(tasks))
            or any(task not in TASK_LIMITS for task in tasks)
            or any(type(limits.get(task)) is not int or limits[task] <= 0 for task in tasks)):
        raise ValueError("Select distinct supported tasks and positive decision limits.")
    settings["task_limits"] = dict(limits)
    if settings.get("checkpoint") not in ("best", "final"):
        raise ValueError("checkpoint must be 'best' or 'final'.")
    settings["device"] = storage.choose_device(settings.get("device", "auto"))
    source, manifest = storage.resolve_training_run(variant, settings.get("training_run", "latest"),
        allow_interrupted=settings.get('allow_interrupted', False))
    if 'loss' in manifest:
        settings['loss'] = deepcopy(manifest['loss'])
    for relative, expected in manifest["snapshots"].items():
        if storage.sha256(source / relative) != expected:
            raise ValueError(f"Training data snapshot was changed: {relative}.")
    input_format = manifest["input_format"]
    frozen_prompt = prompting.from_run(source, manifest)
    if frozen_prompt is None and manifest["input_builder_sha256"] != storage.sha256(prompts.builder_path(input_format)):
        raise ValueError("Prompt code differs from this training run's saved version.")
    for relative, expected in manifest["source_code"].items():
        if frozen_prompt and relative.startswith("shared/prompt_formats/"):
            continue
        if inference_source(relative, "gpt2") and storage.sha256(storage.PROJECT_ROOT / relative) != expected:
            raise ValueError(f"Environment/observation code differs from the saved run: {relative}.")
    checkpoint = source / "checkpoints" / settings["checkpoint"]
    expected_files = {relative: digest for relative, digest in manifest["checkpoint_files"].items()
                      if Path(relative).parent == checkpoint.relative_to(source)}
    if not expected_files:
        raise ValueError("Selected checkpoint has no recorded files.")
    for relative, expected in expected_files.items():
        if storage.sha256(source / relative) != expected:
            raise ValueError(f"Checkpoint file was changed: {relative}.")
    worlds = select_worlds(manifest, settings)
    examples = select_examples(source, settings, worlds)
    split = settings["evaluation_split"]
    run_dir, _ = storage.new_run(variant, "evaluation", settings)
    storage.update_manifest(
        run_dir, status="prepared", training_run=source.name,
        training_run_path=str(source), training_manifest_sha256=storage.sha256(source / "manifest.json"),
        checkpoint=settings["checkpoint"], checkpoint_files=expected_files,
        training_status=manifest['status'],
        checkpoint_verification=manifest.get('checkpoint_verification', {'mode': 'training_manifest'}),
        world_seeds=worlds, heldout_source_worlds=manifest["world_split"]["test"],
        test_examples=len(examples) if split == "test" else 0, teacher_models=manifest["teacher_models"],
        selected_source_worlds=manifest["world_split"][split],
        input_format=input_format, prompt=manifest.get("prompt"),
        evaluation_split=split, offline_scope=settings["offline_scope"],
        evaluation_examples=len(examples), diagnostic_only=split != "test",
        data_scope=f"saved {split} snapshot; offline scope={settings['offline_scope']}",
    )
    print(f"Evaluation: {run_dir.name}\nTraining: {source.name}\n"
          f"Checkpoint: {settings['checkpoint']}\nDevice: {settings['device']}\n"
          f"Split: {split.upper()} ({'training-world diagnostic' if split == 'train' else 'evaluation'})\n"
          f"Gameplay: {len(worlds)} worlds × {len(tasks)} tasks; offline: {len(examples)} examples.")
    return EvaluationSession(variant, run_dir, settings, source, manifest, checkpoint, examples, worlds, prompt_builder=frozen_prompt)


def load_model(session):
    if session.model is None:
        import torch
        from tokenizers import Tokenizer
        from transformers import GPT2LMHeadModel

        torch.set_num_threads(session.settings["num_threads"])
        session.model = GPT2LMHeadModel.from_pretrained(
            session.checkpoint_dir, local_files_only=True).to(session.settings["device"]).eval()
        session.tokenizer = Tokenizer.from_file(str(session.checkpoint_dir / "tokenizer.json"))


def _failed(session, exc):
    status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
    storage.update_manifest(session.run_dir, status=status, error=f"{type(exc).__name__}: {exc}")


def evaluate_offline(session):
    if session.offline_metrics:
        raise ValueError("Offline evaluation already completed. Run All creates a new evaluation.")
    try:
        load_model(session)
        storage.update_manifest(session.run_dir, status="evaluating_offline")
        groups = {"all": session.test_examples}
        for task in sorted({e["task"] for e in session.test_examples}):
            groups[task] = [e for e in session.test_examples if e["task"] == task]
        metrics, predictions = [], []
        for name, examples in groups.items():
            encoded = [training.encode_example(e, session.tokenizer, session.model.config.n_positions,
                                               section_loss=session.settings.get('loss') is not None)
                       for e in examples]
            result = training.measure_loss(session.model, encoded,
                                           batch_size=session.settings["batch_size"],
                                           device=session.settings["device"], loss_spec=session.settings.get('loss'))
            metrics.append({"task": name, "examples": len(examples), **result})
        for task in session.settings["tasks"]:
            examples = [e for e in session.test_examples if e["task"] == task]
            for example in examples[:session.settings["examples_per_task"]]:
                generated = training.generate_reply(
                    session.model, session.tokenizer, example["prompt"],
                    max_new_tokens=session.settings["max_new_tokens"])
                expected = parse_response(example["completion"], allow_format_repair=False)
                parsed = parse_response(generated["response"], allow_format_repair=False)
                predictions.append({"id": example["id"], "task": task,
                                    "prompt": example["prompt"], "expected": example["completion"],
                                    "generated": generated["response"], "valid_xml": parsed["valid"],
                                    "expected_action": expected["predicted_action"],
                                    "predicted_action": parsed["predicted_action"],
                                    "teacher_action_match": bool(parsed["valid"] and
                                        parsed["predicted_action"] == expected["predicted_action"]),
                                    "prompt_tokens": generated["prompt_tokens"],
                                    "completion_tokens": generated["completion_tokens"]})
        storage.save_json(session.run_dir / "offline_metrics.json", metrics)
        storage.save_json(session.run_dir / "predictions.json", predictions)
        session.offline_metrics, session.predictions = metrics, predictions
        storage.update_manifest(session.run_dir, status="offline_complete")
        return metrics, predictions
    except BaseException as exc:
        _failed(session, exc)
        raise


def evaluate_online(session):
    if session.online_rows:
        raise ValueError("Gameplay already evaluated. Run All creates a separate evaluation.")
    if not session.offline_metrics:
        raise ValueError("Complete offline evaluation first.")
    try:
        from importlib import reload

        from shared.environment import create_environment

        from . import rollout

        rollout = reload(rollout)

        load_model(session)
        storage.update_manifest(session.run_dir, status="evaluating_gameplay")
        metadata = session.training_dir / "data/world_pool.metadata.json"
        expected_maps = {}
        if metadata.exists():
            pool = json.loads(metadata.read_text())
            expected_maps = {w["environment_seed"]: w["map_sha256"] for w in pool["worlds"]}
        env = create_environment()
        total = len(session.world_seeds) * len(session.settings["tasks"])
        for seed in session.world_seeds:
            for task in session.settings["tasks"]:
                index = len(session.online_rows) + 1
                print(f"Episode {index}/{total}: {task}, world {seed}", flush=True)
                destination = session.run_dir / "episodes" / f"{task}_env_seed_{seed}.json"
                episode = rollout.run_episode(
                    session.model, session.tokenizer, env, task_name=task, seed=seed,
                    max_steps=session.settings["task_limits"][task], output_path=destination,
                    max_new_tokens=session.settings["max_new_tokens"],
                    history_steps=session.training_manifest["history_steps"],
                    input_format=session.training_manifest["input_format"],
                    variant=session.variant, verbose=session.settings.get("verbose_steps", False),
                    expected_map_sha256=expected_maps.get(seed), prompt_builder=session.prompt_builder,
                )
                episode.update(evaluation_split=session.settings.get("evaluation_split", "test"),
                               training_run=session.training_dir.name)
                storage.save_json(destination, episode)
                rollout.replay.world_replay(episode, destination.with_suffix(".html"))
                row = {"task": task, "world": seed, **episode["summary"],
                       "prompt_tokens": sum(s.get("prompt_tokens", 0) for s in episode["steps"]),
                       "completion_tokens": sum(s.get("completion_tokens", 0) for s in episode["steps"]),
                       "reasoning_tokens": sum(len(session.tokenizer.encode(s.get("reasoning") or "").ids)
                                               for s in episode["steps"]),
                       "response_bytes": sum(len((s.get("response") or "").encode("utf-8"))
                                             for s in episode["steps"])}
                session.online_rows.append(row)
                session.episode_paths.append(destination)
                storage.save_json(session.run_dir / "online_results.json", session.online_rows)
                print(f"  {row['stop_reason']}; actions={row['actions']}; success={row['success']}")
        storage.update_manifest(session.run_dir, status="gameplay_complete")
        return session.online_rows
    except BaseException as exc:
        _failed(session, exc)
        raise


def finish_evaluation(session):
    expected = {(task, seed) for task in session.settings["tasks"] for seed in session.world_seeds}
    actual = {(row["task"], row["world"]) for row in session.online_rows}
    if (not session.offline_metrics or actual != expected
            or len(session.online_rows) != len(expected)):
        raise ValueError("Complete both offline and gameplay evaluation before finishing.")
    table = []
    for task in session.settings["tasks"]:
        rows = [r for r in session.online_rows if r["task"] == task]
        table.append({"task": task, "episodes": len(rows),
                      "success_rate": sum(r["success"] for r in rows) / len(rows)})
    summary = {"training_run": session.training_dir.name, "checkpoint": session.settings["checkpoint"],
               "offline_metrics": session.offline_metrics, "gameplay": table,
               "world_seeds": session.world_seeds,
               "evaluation_split": session.settings.get("evaluation_split", "test"),
               "offline_scope": session.settings.get("offline_scope", "all"),
               "evaluation_examples": len(session.test_examples),
               "diagnostic_only": session.settings.get("evaluation_split", "test") != "test",
               "is_full_test_world_set": session.settings.get("evaluation_split", "test") == "test"
                   and session.world_seeds == session.training_manifest["world_split"]["test"]}
    storage.save_json(session.run_dir / "summary.json", summary)
    storage.update_manifest(session.run_dir, status="completed")
    return summary


def show_replays(session, limit=3):
    from . import rollout

    selected = session.episode_paths if limit is None else session.episode_paths[:limit]
    for path in selected:
        rollout.show_episode(json.loads(path.read_text(encoding="utf-8")))
    print(f"All {len(session.episode_paths)} episode JSON/HTML files: {session.run_dir / 'episodes'}")
