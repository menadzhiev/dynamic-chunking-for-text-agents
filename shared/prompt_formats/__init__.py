"""Versioned teacher and student inputs shared by training and gameplay."""

import hashlib
import json
from pathlib import Path

from . import agent_prompt
from . import legacy_agent_prompt
from . import legacy_full_prompts as legacy

COMPACT_FORMAT = legacy.COMPACT_FORMAT
FULL_FORMAT = legacy.FULL_FORMAT
AGENT_FORMAT = agent_prompt.INPUT_FORMAT
LEGACY_AGENT_FORMAT = legacy_agent_prompt.INPUT_FORMAT
EXPERIMENT_FORMAT = "cmc.experiment_prompt.v1"
FORMATS = (COMPACT_FORMAT, FULL_FORMAT, LEGACY_AGENT_FORMAT, AGENT_FORMAT, EXPERIMENT_FORMAT)
compact = legacy.compact
original_prompts = legacy.original_prompts


def build_prompt(instruction, observation, history=(), *, history_steps=5,
                 input_format=FULL_FORMAT):
    if input_format == AGENT_FORMAT:
        return agent_prompt.build_prompt(instruction, observation, history, history_steps=history_steps)
    if input_format == LEGACY_AGENT_FORMAT:
        return legacy_agent_prompt.build_prompt(instruction, observation, history, history_steps=history_steps)
    return legacy.build_prompt(instruction, observation, history,
                               history_steps=history_steps, input_format=input_format)


def builder_path(input_format):
    if input_format == AGENT_FORMAT:
        return Path(agent_prompt.__file__)
    if input_format == LEGACY_AGENT_FORMAT:
        return Path(legacy_agent_prompt.__file__)
    # The legacy file is a byte-for-byte copy of the original prompts.py. Its hash
    # preserves compatibility with existing full-prompt training manifests.
    return legacy.builder_path(input_format)


def training_prompts(document, *, project_root, input_format):
    """Verify the source, then render preceding public observations for the student."""
    rows, source = original_prompts(document, project_root=project_root)
    if input_format == FULL_FORMAT:
        return rows, source
    if input_format not in (AGENT_FORMAT, LEGACY_AGENT_FORMAT):
        raise ValueError(f"Unsupported source-based input format: {input_format!r}.")
    raw = Path(source["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError(f"Original trajectory changed since preparation: {source['path']}")
    episode = json.loads(raw)
    for index in rows:
        step = episode["steps"][index - 1]
        rows[index] = build_prompt(
            episode["task"]["instruction"], step["observation"], episode["steps"][:index - 1],
            history_steps=document["training_format"]["history_steps"], input_format=input_format,
        )
    return rows, source
