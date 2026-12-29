"""Convert successful gameplay into unreviewed, architecture-independent training pairs."""

import fcntl
import hashlib
import importlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from shared.config import PROJECT_ROOT
from shared.prompts.actions import ACTION_NAMES
from shared.responses import parse_response

collection = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.collection")
compact_prompt = importlib.import_module("tasks.02_prepare_dataset.scripts.compact_prompt")
SOURCE_DIR = collection.RESULTS_DIR
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "training_data"
SCHEMA_VERSION = "cmc.training_trajectory.v2"
CONVERSION_VERSION = 2
STATUSES = (
    "converted", "pending", "source_unsuccessful", "source_incomplete", "source_missing",
    "source_changed", "converter_changed", "invalid_output", "invalid_source",
)


def source_directories(source_dir=None):
    """Default to the same compatible provider/experiment union as the collector."""
    if source_dir is None:
        paths = [collection.RESULTS_DIR, *collection.compatible_collection_dirs(
            collection.RESULTS_DIR, provider="immers_cloud")]
    else:
        paths = list(source_dir) if isinstance(source_dir, (list, tuple)) else [source_dir]
    if not paths:
        raise ValueError("At least one source directory is required.")
    return list(dict.fromkeys(Path(path).resolve() for path in paths))


def _source_metadata(directory):
    manifest = collection.load_manifest(directory)
    return (collection.manifest_protocol_ids(manifest) if manifest else None,
            manifest["protocol"]["model"] if manifest else collection.MODEL_NAME)


def output_path(output_dir, item):
    return collection.trajectory_path(output_dir, item)


def _read_source(path, item, protocol_id, model_name=None):
    raw = path.read_bytes()
    episode = json.loads(raw)
    problem = collection.completion_problem(episode, item, protocol_id, model_name=model_name)
    return episode, hashlib.sha256(raw).hexdigest(), problem


def _validate_step(step, index, instruction):
    if step.get("decision_index") != index or step.get("instruction") != instruction:
        raise ValueError(f"Decision {index}: inconsistent index or instruction.")
    observation, messages = step.get("observation"), step.get("messages")
    if not isinstance(observation, str) or not observation.strip():
        raise ValueError(f"Decision {index}: observation is missing.")
    if not isinstance(messages, list) or not messages or any(
        not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant"}
        or not isinstance(m.get("content"), str) or not m["content"].strip()
        for m in messages
    ):
        raise ValueError(f"Decision {index}: model messages are missing or invalid.")
    contents = "\n".join(m["content"] for m in messages)
    if observation not in contents or instruction not in contents:
        raise ValueError(f"Decision {index}: prompt does not contain the observation/instruction.")
    response = step.get("final_response")
    if not isinstance(response, str):
        raise ValueError(f"Decision {index}: final response is missing.")
    parsed = parse_response(response, allow_format_repair=False)
    if (not parsed["valid"] or parsed["reasoning"] != step.get("reasoning")
            or parsed["predicted_action"] != step.get("predicted_action")):
        raise ValueError(f"Decision {index}: reasoning/action do not match the final response.")
    if step.get("executed_action") not in ACTION_NAMES:
        raise ValueError(f"Decision {index}: executed action is invalid.")
    reward = step.get("reward")
    if type(reward) not in {int, float} or not math.isfinite(reward):
        raise ValueError(f"Decision {index}: reward must be a finite number.")
    if any(type(step.get(k)) is not bool for k in (
        "success", "episode_done", "terminated", "truncated", "environment_done",
    )):
        raise ValueError(f"Decision {index}: completion flags are missing.")


def _output_problem(document, item, source_hash):
    if isinstance(document, dict) and document.get("schema_version") == "cmc.training_trajectory.v1":
        return "converter_changed", "Legacy full-prompt format; existing output was preserved."
    if not isinstance(document, dict) or document.get("schema_version") != SCHEMA_VERSION:
        return "invalid_output", "Unsupported or damaged training trajectory."
    if any(document.get(k) != item[k] for k in ("task", "environment_seed", "generation_seed")):
        return "invalid_output", "Output task/seeds do not match its path."
    source = document.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("sha256"), str):
        return "invalid_output", "Source fingerprint is missing."
    if source["sha256"] != source_hash:
        return "source_changed", "Source changed; existing output was preserved."
    if document.get("conversion_version") != CONVERSION_VERSION:
        return "converter_changed", "Conversion version changed; existing output was preserved."
    examples = document.get("examples")
    if not isinstance(examples, list) or not examples:
        return "invalid_output", "Training examples are missing."
    for example in examples:
        if not isinstance(example, dict) or not isinstance(example.get("metadata"), dict):
            return "invalid_output", "Invalid example metadata."
        for field in ("prompt", "completion"):
            text = example.get(field)
            if not isinstance(text, str) or not text.strip():
                return "invalid_output", f"Invalid example {field}."
    return None, None


def scan_preparation(source_dir=None, output_dir=OUTPUT_DIR, *, worlds=None, tasks=None):
    """Read statuses without creating files, calling models or loading the environment."""
    directories = source_directories(source_dir)
    metadata = {path: _source_metadata(path) for path in directories}
    rows = []
    for item in collection.build_plan(collection.WORLD_SEEDS if worlds is None else worlds, tasks):
        candidates = [collection.trajectory_path(directory, item) for directory in directories]
        target = output_path(output_dir, item)
        # Prefer the source already used by an existing review file. New provider
        # copies must never invalidate or overwrite a manual completion correction.
        document = None
        output_error = None
        if target.exists():
            try:
                document = json.loads(target.read_bytes())
                recorded = Path(document.get("source", {}).get("path", ""))
                recorded = recorded if recorded.is_absolute() else PROJECT_ROOT / recorded
                candidates.sort(key=lambda path: path.resolve() != recorded.resolve())
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                output_error = str(exc)
        source = candidates[0]
        row = {**item, "source_path": str(source.resolve()), "output_path": str(target.resolve()),
               "status": "source_missing", "problem": None, "success": None,
               "stop_reason": None, "num_examples": 0, "source_sha256": None,
               "converted_now": False, "output_exists": target.exists()}
        rows.append(row)
        selected = None
        for candidate in candidates:
            if not candidate.exists():
                continue
            protocol_id, model_name = metadata[candidate.parent.parent]
            episode = None
            try:
                episode, source_hash, problem = _read_source(candidate, item, protocol_id, model_name)
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                problem = str(exc)
            if problem:
                if row["status"] == "source_missing":
                    row.update(status="source_incomplete", problem=problem, source_path=str(candidate.resolve()))
                    summary = episode.get("summary") if isinstance(episode, dict) else None
                    if isinstance(summary, dict):
                        row.update(success=summary.get("success"), stop_reason=summary.get("stop_reason"))
                continue
            if episode["summary"]["success"] is not True:
                if row["status"] in {"source_missing", "source_incomplete"}:
                    row.update(status="source_unsuccessful", source_path=str(candidate.resolve()),
                               success=False, stop_reason=episode["summary"]["stop_reason"],
                               problem="Only successful trajectories are used for training.")
                continue
            selected = (candidate, episode, source_hash)
            break
        if selected is None:
            continue
        source, episode, source_hash = selected
        row.update(source_path=str(source.resolve()), source_sha256=source_hash, problem=None)
        row.update(success=episode["summary"]["success"],
                   stop_reason=episode["summary"]["stop_reason"])
        if target.exists():
            try:
                if output_error:
                    raise ValueError(output_error)
                status, problem = _output_problem(document, item, source_hash)
                row.update(status=status or "converted", problem=problem,
                           num_examples=len(document.get("examples", []))
                           if isinstance(document, dict)
                           and isinstance(document.get("examples"), list) else 0)
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                row.update(status="invalid_output", problem=str(exc))
            continue
        try:
            instruction = episode["task"]["instruction"]
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("Episode instruction is missing.")
            for index, step in enumerate(episode["steps"], 1):
                _validate_step(step, index, instruction)
                compact_prompt.build_prompt(instruction, step["observation"],
                                            episode["steps"][:index - 1],
                                            history_steps=episode["config"].get("history_steps", 5))
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            row.update(status="invalid_source", problem=str(exc))
            continue
        row.update(status="pending", num_examples=len(episode["steps"]))
    return rows


def _make_document(episode, item, source_path, source_hash):
    instruction = episode["task"]["instruction"]
    examples = []
    for index, step in enumerate(episode["steps"], 1):
        _validate_step(step, index, instruction)
        examples.append({
            "id": f"{source_path.stem}_step_{index}",
            "decision_index": index,
            "prompt": compact_prompt.build_prompt(
                instruction, step["observation"], episode["steps"][:index - 1],
                history_steps=episode["config"].get("history_steps", 5),
            ),
            "completion": step["final_response"],
            "metadata": {key: step[key] for key in (
                "predicted_action", "executed_action", "reward", "success", "episode_done",
                "terminated", "truncated", "environment_done", "stop_reason",
            )},
        })
    try:
        relative_source = str(source_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        relative_source = str(source_path.resolve())
    return {
        "schema_version": SCHEMA_VERSION,
        "conversion_version": CONVERSION_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": item["task"],
        "environment_seed": item["environment_seed"],
        "generation_seed": item["generation_seed"],
        "instruction": instruction,
        "model": episode["model"],
        "source": {"path": relative_source, "sha256": source_hash,
                   "episode_id": episode.get("episode_id"),
                   "collection_protocol_id": episode.get("collection_protocol_id")},
        "review_status": "pending",
        "training_format": {"type": "prompt_completion",
                            "loss_on": "completion", "target": "reasoning_then_action",
                            "prompt": compact_prompt.INPUT_FORMAT,
                            "history_steps": episode["config"].get("history_steps", 5),
                            "native_thinking_included": False},
        "summary": {"success": episode["summary"]["success"],
                    "stop_reason": episode["summary"]["stop_reason"],
                    "num_examples": len(examples)},
        "examples": examples,
    }


def _write_new(path, document):
    """Publish a complete JSON atomically, never replacing an existing review file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(document, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def convert_new(source_dir=None, output_dir=OUTPUT_DIR, *, worlds=None, tasks=None,
                dry_run=False):
    """Add only pending trajectories; preserve every existing file and manual edit."""
    directories, output_dir = source_directories(source_dir), Path(output_dir).resolve()
    if any(source == output_dir or source in output_dir.parents or output_dir in source.parents
           for source in directories):
        raise ValueError("Source and output directories must be separate.")
    if dry_run:
        return scan_preparation(directories, output_dir, worlds=worlds, tasks=tasks)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".preparation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another conversion is using this output directory.") from exc
        rows = scan_preparation(directories, output_dir, worlds=worlds, tasks=tasks)
        metadata = {path: _source_metadata(path) for path in directories}
        for row in rows:
            if row["status"] != "pending":
                continue
            source = Path(row["source_path"])
            protocol_id, model_name = metadata[source.parent.parent]
            episode, source_hash, problem = _read_source(source, row, protocol_id, model_name)
            if problem or source_hash != row["source_sha256"]:
                row.update(status="source_changed", problem=problem or "Source changed during conversion.")
                continue
            document = _make_document(episode, row, source, source_hash)
            _write_new(Path(row["output_path"]), document)
            row.update(status="converted", converted_now=True, output_exists=True)
        return rows
