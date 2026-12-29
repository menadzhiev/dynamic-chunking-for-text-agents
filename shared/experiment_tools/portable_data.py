"""Read checksummed, model-independent prompt/answer text exported by stage 02."""

import hashlib
import json
from pathlib import Path

SCHEMA = "cmc.text_dataset.v1"
MANIFEST = "dataset_manifest.json"
SPLITS = ("train", "validation", "test")
REPORT_FILES = {"world_split.json", "world_assignments.csv", "split_summary.csv", "prompt.py"}
CONTEXT_SCHEMA = "cmc.context_dataset.v2"


def read_manifest(directory):
    manifest = json.loads((Path(directory) / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") not in (SCHEMA, CONTEXT_SCHEMA):
        raise ValueError("Unsupported portable dataset schema.")
    return manifest


def load_corpus(directory, *, input_format=None, builder_sha256=None):
    directory = Path(directory)
    manifest = read_manifest(directory)
    contextual = manifest["schema"] == CONTEXT_SCHEMA
    if not contextual and (manifest["input_format"] != input_format or manifest["input_builder_sha256"] != builder_sha256):
        raise ValueError("Dataset prompt version differs from the notebook code. Re-export/import matching versions.")
    expected_names = {"sources.json", *(f"{name}.jsonl" for name in SPLITS)}
    if contextual:
        expected_names.add("contexts.jsonl")
    if not expected_names <= set(manifest["files"]) <= expected_names | REPORT_FILES:
        raise ValueError("Portable dataset must contain the three splits and sources.json.")
    contents = {}
    for name, expected in manifest["files"].items():
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Dataset checksum mismatch: {name}")
        contents[name] = raw
    if "world_split.json" in contents and json.loads(contents["world_split.json"]) != manifest["world_split"]:
        raise ValueError("World assignment file differs from dataset manifest.")
    examples, ids, all_worlds = [], set(), set()
    for split in SPLITS:
        worlds = set(manifest["world_split"][split])
        if not worlds or worlds & all_worlds:
            raise ValueError("Dataset world splits are empty or overlap.")
        all_worlds |= worlds
        rows = [json.loads(line) for line in contents[f"{split}.jsonl"].decode("utf-8").splitlines()]
        if len(rows) != manifest["example_counts"][split]:
            raise ValueError(f"Dataset example count differs: {split}")
        if {r["environment_seed"] for r in rows} != worlds:
            raise ValueError(f"Dataset world membership differs: {split}")
        for row in rows:
            if (any(not isinstance(row.get(key), str) or not row[key].strip()
                    for key in (("id", "completion", "task") if contextual else ("id", "prompt", "completion", "task"))) or row["id"] in ids):
                raise ValueError("Invalid or repeated portable example.")
            ids.add(row["id"])
        examples.extend(rows)
    sources = json.loads(contents["sources.json"])
    if (len(sources) != manifest["trajectories"] or not sources
            or sum(s["examples"] for s in sources) != len(examples)):
        raise ValueError("Portable dataset source counts differ.")
    if contextual:
        contexts = read_contexts(directory)
        used = set()
        if len(contexts) != manifest['trajectories']:
            raise ValueError('Context trajectory count differs.')
        for row in examples:
            key = row.get('context', {}).get('trajectory_id')
            context = contexts.get(key)
            if context is None or any(context[k] != row[k] for k in ('task', 'environment_seed', 'generation_seed')):
                raise ValueError('Example context belongs to a different trajectory.')
            index = row.get('decision_index')
            if type(index) is not int or not 1 <= index <= len(context['steps']):
                raise ValueError('Example context decision is absent.')
            used.add(key)
        if used != set(contexts):
            raise ValueError('Unused or missing context trajectories.')
    if manifest.get('prompt'):
        if (manifest['prompt']['builder_sha256'] != manifest['input_builder_sha256']
                or hashlib.sha256(contents['prompt.py']).hexdigest() != manifest['input_builder_sha256']):
            raise ValueError('Experiment prompt checksum mismatch.')
    return examples, sources


def read_contexts(directory):
    contexts = {}
    with (Path(directory) / 'contexts.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            context = json.loads(line)
            key = context['trajectory_id']
            if key in contexts or not context.get('instruction') or not context.get('steps'):
                raise ValueError('Repeated or empty trajectory context.')
            for i, step in enumerate(context['steps'], 1):
                if step.get('decision_index') != i or not isinstance(step.get('observation'), str):
                    raise ValueError('Invalid public context step.')
            contexts[key] = context
    return contexts


def partition_saved(examples, manifest):
    """Consume the exact local assignment; cloud training never draws a new split."""
    membership = {}
    for split in SPLITS:
        for world in manifest["world_split"][split]:
            if world in membership:
                raise ValueError("World belongs to multiple saved partitions.")
            membership[world] = split
    parts = {s: [] for s in SPLITS}
    for row in examples:
        if row["environment_seed"] not in membership:
            raise ValueError("Example world is absent from the saved partition.")
        parts[membership[row["environment_seed"]]].append(row)
    worlds = {s: sorted({row["environment_seed"] for row in rows}) for s, rows in parts.items()}
    return parts, worlds


def validate_split(directory, settings, worlds):
    manifest = read_manifest(directory)
    for key in ("split_seed", "validation_fraction", "test_fraction"):
        if settings[key] != manifest["split_settings"][key]:
            raise ValueError(f"{key} differs from the exported dataset. Use the saved split settings.")
    if worlds != manifest["world_split"]:
        raise ValueError("Computed world split differs from the exported dataset.")
