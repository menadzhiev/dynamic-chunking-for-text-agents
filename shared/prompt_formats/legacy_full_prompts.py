"""Full teacher inputs for new runs, with compact-input support for saved runs."""

import hashlib
import importlib
import json
from pathlib import Path

from shared.prompts import builder

COMPACT_FORMAT = "cmc.compact_prompt.v1"
FULL_FORMAT = "cmc.full_prompt.v1"
FORMATS = (COMPACT_FORMAT, FULL_FORMAT)
compact = importlib.import_module("tasks.02_prepare_dataset.scripts.compact_prompt")


def build_prompt(instruction, observation, history=(), *, history_steps=5,
                 input_format=FULL_FORMAT):
    if input_format == COMPACT_FORMAT:
        return compact.build_prompt(instruction, observation, history, history_steps=history_steps)
    if input_format != FULL_FORMAT:
        raise ValueError(f"Unsupported input format: {input_format!r}.")
    if type(history_steps) is not int or history_steps < 0:
        raise ValueError("history_steps must be a nonnegative integer.")
    usable = [step for step in history if step["executed_action"] is not None]
    previous = usable[-history_steps:] if history_steps else []
    return builder.build_prompt(instruction, observation, history=previous)


def builder_path(input_format):
    if input_format == FULL_FORMAT:
        return Path(__file__)
    if input_format == COMPACT_FORMAT:
        return Path(compact.__file__)
    raise ValueError(f"Unsupported input format: {input_format!r}.")


def original_prompts(document, *, project_root):
    """Read exact teacher text; never recover inputs from hidden world snapshots."""
    source = document.get("source", {})
    if not source.get("path") or not source.get("sha256"):
        raise ValueError("Full prompts require the prepared trajectory's source path and SHA-256.")
    path = Path(source["path"])
    if not path.is_absolute():
        path = project_root / path
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Original trajectory required for full prompts is unavailable: {path}") from exc
    digest = hashlib.sha256(raw).hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"Original trajectory changed since preparation: {path}")
    episode = json.loads(raw)
    if (episode["config"]["task"] != document["task"]
            or episode["config"]["environment_seed"] != document["environment_seed"]
            or episode["config"]["generation_seed"] != document["generation_seed"]
            or episode["config"]["history_steps"] != document["training_format"]["history_steps"]):
        raise ValueError(f"Original trajectory task, seeds or history differ: {path}")
    rows = {}
    for example in document["examples"]:
        index = example.get("decision_index")
        if type(index) is not int or not 1 <= index <= len(episode["steps"]) or index in rows:
            raise ValueError(f"Invalid or repeated source decision index: {path}")
        step = episode["steps"][index - 1]
        messages = step.get("messages")
        if (step.get("decision_index") != index or not isinstance(messages, list)
                or len(messages) != 1 or messages[0].get("role") != "user"
                or not isinstance(messages[0].get("content"), str)
                or not messages[0]["content"].strip()):
            raise ValueError(f"Expected one saved user prompt at decision {index}: {path}")
        prompt = messages[0]["content"]
        reproduced = build_prompt(
            episode["task"]["instruction"], step["observation"], episode["steps"][:index - 1],
            history_steps=document["training_format"]["history_steps"],
        )
        if prompt != reproduced:
            raise ValueError(f"Saved full prompt differs from the gameplay builder at decision {index}: {path}")
        rows[index] = prompt
    return rows, {"path": str(path.resolve()), "sha256": digest}
