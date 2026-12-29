"""Export ready UTF-8 prompt/answer pairs shared by token and byte models."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import io
import json
import os
import re
from pathlib import Path
import sys
from uuid import uuid4
from zoneinfo import ZoneInfo
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def next_export_path(directory, *, export_date=None):
    """Choose the next daily index; gaps are never reused and files are not overwritten."""
    directory = Path(directory)
    export_date = export_date or datetime.now(ZoneInfo("Europe/Moscow")).date().isoformat()
    pattern = re.compile(rf"cmc_dataset_{re.escape(export_date)}_(\d+)\.zip")
    indices = [int(match.group(1)) for path in directory.glob("*.zip")
               if (match := pattern.fullmatch(path.name))]
    index = max(indices, default=0) + 1
    return directory / f"cmc_dataset_{export_date}_{index:03d}.zip", export_date, index


def export_dataset(destination=None, *, data_dir=None, split_seed=42,
                   validation_fraction=0.1, test_fraction=0.1, split_ratios=None,
                   split_plan_path=None, worlds=None, tasks=None, prepared=None, export_dir=None):
    training = importlib.import_module("shared.experiment_tools.sources")
    prompts = importlib.import_module("shared.prompt_formats")
    portable = importlib.import_module("shared.experiment_tools.portable_data")
    storage = importlib.import_module("shared.experiment_tools.io")
    data_dir = storage.DATA_DIR if data_dir is None else Path(data_dir)
    if prepared is None:
        ratios = split_ratios or {"train": 1 - validation_fraction - test_fraction,
                                   "validation": validation_fraction, "test": test_fraction}
        directory = Path(destination).parent if destination else PROJECT_ROOT / "tasks/02_prepare_dataset/split_plans"
        prepared = prepare_export(data_dir=data_dir, split_ratios=ratios, split_seed=split_seed,
                                  split_plan_path=split_plan_path, plan_directory=directory,
                                  worlds=worlds, tasks=tasks)
    else:
        # The preview is an exact snapshot. Manual edits or new source contents
        # between preview and export require refreshing that preview.
        for source in prepared["sources"]:
            for record in (source, source.get("original_trajectory")):
                if record:
                    path = Path(record["path"])
                    path = path if path.is_absolute() else PROJECT_ROOT / path
                    if storage.sha256(path) != record["sha256"]:
                        raise ValueError(f"Source changed after split preview: {path}")
    splitter = importlib.import_module("tasks.02_prepare_dataset.scripts.dataset_split")
    examples, sources = prepared["examples"], prepared["sources"]
    if not sources or any(source.get("success") is not True or source.get("stop_reason") != "success"
                          for source in sources):
        raise ValueError("В экспорт разрешены только успешные траектории. Обновите split_preview через prepare_export.")
    parts, worlds = prepared["partitions"], prepared["world_split"]
    checks = splitter.validate_partition(parts, expected_ids=[row["id"] for row in examples], expected_worlds=worlds)
    contextual = "contexts" in prepared
    if not contextual and prepared["input_builder_sha256"] != storage.sha256(prompts.builder_path(prompts.AGENT_FORMAT)):
        raise ValueError("Prompt builder changed after the split preview.")
    sources = json.loads(json.dumps(sources))
    for source in sources:
        for record in (source, source.get("original_trajectory")):
            if record and record.get("path"):
                path = Path(record["path"])
                record["path"] = (path.relative_to(PROJECT_ROOT).as_posix()
                                  if path.is_relative_to(PROJECT_ROOT) else path.name)
    content = {f"{name}.jsonl": ("\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"))
               for row in rows) + "\n").encode("utf-8") for name, rows in parts.items()}
    if contextual:
        content['contexts.jsonl'] = ('\n'.join(json.dumps(c, ensure_ascii=False, separators=(',', ':'))
            for c in prepared['contexts']) + '\n').encode('utf-8')
    content["sources.json"] = json.dumps(sources, ensure_ascii=False, indent=2).encode("utf-8")
    content["world_split.json"] = json.dumps(worlds, indent=2).encode("utf-8")
    for filename, rows in (("world_assignments.csv", prepared["world_rows"]),
                           ("split_summary.csv", prepared["task_rows"])):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        content[filename] = stream.getvalue().encode("utf-8")
    manifest = {"schema": portable.SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
                "input_format": prompts.AGENT_FORMAT,
                "input_builder_sha256": storage.sha256(prompts.builder_path(prompts.AGENT_FORMAT)),
                "encoding": "utf-8", "loss_on": "completion_and_eos", "history_steps": sources[0]["training_format"]["history_steps"],
                "trajectories": len(sources), "example_counts": {k: len(v) for k,v in parts.items()},
                "tasks": dict(Counter(row["task"] for row in examples)),
                "world_split": worlds, "split_settings": prepared["split_settings"],
                "split_ratios": prepared["plan"]["ratios"], "split_algorithm": splitter.ALGORITHM,
                "split_plan_sha256": prepared["plan"]["assignment_sha256"],
                "world_counts": {name: len(values) for name, values in worlds.items()},
                "validation_checks": checks,
                "trajectory_filter": "success_only",
                "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in content.items()}}
    if contextual:
        from shared.experiment_tools.prompting import CONTEXT_SCHEMA, CONTEXT_FORMAT
        manifest['schema'] = CONTEXT_SCHEMA
        manifest['input_format'] = CONTEXT_FORMAT
        manifest.pop('input_builder_sha256')
    manifest["dataset_id"] = hashlib.sha256(json.dumps(
        {k:v for k,v in manifest.items() if k != "created_at"}, sort_keys=True).encode()).hexdigest()[:16]
    automatic = destination is None
    if automatic:
        directory = Path(export_dir) if export_dir else PROJECT_ROOT / "tasks/02_prepare_dataset/exports"
        destination, export_date, export_index = next_export_path(directory)
        manifest.update(export_date=export_date, export_index=export_index)
    else:
        destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with zipfile.ZipFile(destination) as archive:
            existing = json.loads(archive.read(portable.MANIFEST))
            if existing.get("dataset_id") != manifest["dataset_id"]:
                raise FileExistsError(f"Different dataset already exists: {destination}")
            if (set(archive.namelist()) != {*content, portable.MANIFEST}
                    or any(archive.read(name) != raw for name, raw in content.items())):
                raise ValueError("Existing export is incomplete or changed.")
        return destination, existing
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, raw in content.items():
                archive.writestr(name, raw)
            archive.writestr(portable.MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
        if automatic:
            # Publish without replacing an existing archive, even if two exports started together.
            while True:
                try:
                    os.link(temporary, destination)
                    break
                except FileExistsError:
                    destination, export_date, export_index = next_export_path(destination.parent)
                    manifest.update(export_date=export_date, export_index=export_index)
                    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                        for name, raw in content.items():
                            archive.writestr(name, raw)
                        archive.writestr(portable.MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
        else:
            os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Архив: {destination}\nПримеров: {sum(manifest['example_counts'].values())}; "
          f"траекторий: {len(sources)}; формат: {manifest['input_format']}", flush=True)
    return destination, manifest



def prepare_export(*, data_dir=None, split_ratios=None, split_seed=42, split_plan_path=None,
                   plan_directory=None, worlds=None, tasks=None):
    training = importlib.import_module("shared.experiment_tools.sources")
    prompts = importlib.import_module("shared.prompt_formats")
    storage = importlib.import_module("shared.experiment_tools.io")
    splitter = importlib.import_module("tasks.02_prepare_dataset.scripts.dataset_split")
    print("Проверка источников, сборка промпта и разбиение по мирам...", flush=True)
    examples, sources, contexts = training.load_corpus(storage.DATA_DIR if data_dir is None else data_dir,
                                           input_format=prompts.AGENT_FORMAT, with_context=True, successful_only=True)
    if worlds is not None:
        selected = set(worlds)
        examples = [r for r in examples if r["environment_seed"] in selected]
        sources = [r for r in sources if r["environment_seed"] in selected]
    if tasks is not None:
        selected = set(tasks)
        examples = [r for r in examples if r["task"] in selected]
        sources = [r for r in sources if r["task"] in selected]
    ratios = splitter.validate_ratios(splitter.DEFAULT_RATIOS if split_ratios is None else split_ratios)
    if not examples:
        raise ValueError("No prepared examples match the selected worlds/tasks.")
    if split_plan_path is None:
        directory = plan_directory or PROJECT_ROOT / "tasks/02_prepare_dataset/split_plans"
        split_plan_path = splitter.plan_path(directory, ratios, split_seed)
    plan = splitter.build_plan(examples, ratios=ratios, seed=split_seed, path=split_plan_path)
    parts, assigned_worlds = splitter.partition(examples, plan)
    checks = splitter.validate_partition(parts, expected_ids=[r["id"] for r in examples], expected_worlds=assigned_worlds)
    world_rows, task_rows = splitter.reports(parts, ratios)
    retained = {row["context"]["trajectory_id"] for row in examples}
    contexts = [c for c in contexts if c["trajectory_id"] in retained]
    return {"examples": examples, "sources": sources, "contexts": contexts, "partitions": parts, "world_split": assigned_worlds,
            "plan": plan, "plan_path": str(split_plan_path), "checks": checks,
            "world_rows": world_rows, "task_rows": task_rows,
            "selection": {"worlds": None if worlds is None else sorted(set(worlds)),
                          "tasks": None if tasks is None else sorted(set(tasks))},
            "input_builder_sha256": storage.sha256(prompts.builder_path(prompts.AGENT_FORMAT)),
            "split_settings": {"split_seed": split_seed, "validation_fraction": ratios["validation"],
                               "test_fraction": ratios["test"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path)
    args = parser.parse_args()
    export_dataset(args.destination)
