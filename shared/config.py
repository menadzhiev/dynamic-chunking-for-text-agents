"""Experiment settings and natural-language task instructions loaded from YAML."""

import copy
import math
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLLECTION_DIR = PROJECT_ROOT / "tasks" / "01_zero_shot"
DEFAULT_CONFIG_PATH = COLLECTION_DIR / "config.yaml"
TASKS_PATH = Path(__file__).with_name("tasks.yaml")


def load_task_catalog(path=TASKS_PATH):
    catalog = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(catalog, dict) or not catalog:
        raise ValueError("The task catalog must be a nonempty dictionary.")
    for name, task in catalog.items():
        if not isinstance(task, dict) or not all(
            isinstance(task.get(k), str) and task[k].strip() for k in ("instruction", "achievement")
        ):
            raise ValueError(f"Invalid task: {name}")
    return catalog


def get_task(config):
    return copy.deepcopy(load_task_catalog()[config["task"]])


def load_experiment_config(path=DEFAULT_CONFIG_PATH):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a dictionary.")
    return validate_config(config)


def validate_config(config):
    cfg = copy.deepcopy(config)
    if cfg["task"] not in load_task_catalog():
        raise ValueError(f"Unknown task: {cfg['task']}")
    for name in ("environment_seed", "generation_seed"):
        if type(cfg[name]) is not int or not 0 <= cfg[name] < 2**32:
            raise ValueError(f"{name} must be an integer between 0 and 2**32-1.")
    if type(cfg["max_steps"]) is not int or cfg["max_steps"] <= 0:
        raise ValueError("max_steps must be a positive integer.")
    if type(cfg["history_steps"]) is not int or cfg["history_steps"] < 0:
        raise ValueError("history_steps must be a nonnegative integer.")
    if type(cfg["enable_thinking"]) is not bool:
        raise ValueError("enable_thinking must be True or False.")
    cfg.setdefault("allow_format_repair", False)
    if type(cfg["allow_format_repair"]) is not bool:
        raise ValueError("allow_format_repair must be True or False.")
    gen = cfg["generation"]
    if type(gen["max_tokens"]) is not int or gen["max_tokens"] <= 0:
        raise ValueError("max_tokens must be a positive integer.")
    if cfg["enable_thinking"] and gen["temperature"] == 0:
        raise ValueError("Thinking mode requires temperature > 0.")
    if not math.isfinite(gen["temperature"]) or gen["temperature"] < 0:
        raise ValueError("temperature must be finite and nonnegative.")
    if not 0 < gen["top_p"] <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1.")
    if gen.get("reasoning_effort") not in {"low", "medium", "high"}:
        raise ValueError("reasoning_effort must be low, medium, or high.")
    return cfg
