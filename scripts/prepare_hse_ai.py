"""Rebuild both hse_ai uploads without starting training or writing to earlier runs.

Run from the repository root with python -m scripts.prepare_hse_ai.
"""

import importlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from shared.experiment_tools import benchmark, config, packaging
from shared.experiment_tools.dataset_view import write_preview

TASKS = config.PROJECT_ROOT / "tasks"
DATASET_ID = "27883086daf7120d"
EXPERIMENTS = [
    TASKS / config.STAGES[family] / "experiments" / f"20261216_001_{family}_10m_kaggle_hse_ai"
    for family in ("gpt2", "hnet")
]


def ensure_archive(archive):
    """Recreate a missing, Git-ignored ZIP only from the same prepared trajectories."""
    if archive.is_file():
        with zipfile.ZipFile(archive) as source:
            manifest = json.loads(source.read("dataset_manifest.json"))
        if manifest["dataset_id"] != DATASET_ID:
            raise ValueError(f"Другая версия данных в {archive}")
        return

    exporter = importlib.import_module("tasks.02_prepare_dataset.scripts.export_dataset")
    stage = TASKS / "02_prepare_dataset"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        # prepare_export writes its split registry. Keep the original plan read-only.
        plan = Path(tmp) / "world_split_hse_ai.json"
        shutil.copyfile(stage / "split_plans/world_split_cfb37f5abfda.json", plan)
        prepared = exporter.prepare_export(
            data_dir=stage / "training_data", split_seed=42, split_plan_path=plan
        )
        candidate, manifest = exporter.export_dataset(Path(tmp) / archive.name, prepared=prepared)
        if manifest["dataset_id"] != DATASET_ID:
            raise ValueError("Состав данных изменился. Для этой серии нужен исходный ZIP hse_ai.")
        os.link(candidate, archive)


def check_experiment(cfg):
    data = benchmark.prepare_data(cfg)
    report = benchmark.preflight(cfg, data)
    write_preview(data, cfg["directory"] / "checks/dataset_preview.json")
    print(cfg["directory"].name, report["model_parameters"], data["manifest"]["example_counts"])
    return {
        "archive": report["dataset_sha256"],
        "prompt": report["prompt_sha256"],
        "worlds": report["world_split"],
        "loss": report["loss"],
        "splits": [data["manifest"]["files"][f"{s}.jsonl"] for s in ("train", "validation", "test")],
    }


def main():
    left, right = map(config.load, EXPERIMENTS)
    for key in ("comparison_group", "training", "data", "prompt"):
        if left[key] != right[key]:
            raise ValueError(f"Настройка {key} различается у моделей.")
    for cfg in (left, right):
        if cfg["model"]["size"] != "10m" or cfg["platform"] != "kaggle":
            raise ValueError("Для hse_ai ожидаются две модели 10M на Kaggle.")
        if cfg["training"]["resume_from"] is not None or cfg["training"]["max_optimizer_steps"]:
            raise ValueError("Ожидается полное обучение с нуля.")
    ensure_archive(left["archive"])
    if check_experiment(left) != check_experiment(right):
        raise ValueError("Не совпадают данные, промпт, разбиение или функция потерь.")
    for cfg in (left, right):
        bundle, notebook = packaging.build(cfg)
        print(notebook, bundle, sep="\n")


if __name__ == "__main__":
    main()
