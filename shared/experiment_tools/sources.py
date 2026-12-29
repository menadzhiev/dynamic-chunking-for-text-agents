"""Load model-independent prepared trajectories or an exported text dataset."""
import hashlib
import json
from pathlib import Path
from shared import prompt_formats as prompts
from . import io as storage
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def load_corpus(directory, *, input_format=prompts.FULL_FORMAT, with_context=False, successful_only=False):
    if input_format not in prompts.FORMATS:
        raise ValueError(f"Unsupported input format: {input_format!r}.")
    if (Path(directory) / "dataset_manifest.json").is_file():
        if successful_only:
            raise ValueError("Success-only export requires prepared trajectory files, not a frozen dataset.")
        from . import portable_data
        from .prompting import FORMAT
        m = portable_data.read_manifest(directory)
        digest = m['input_builder_sha256'] if input_format == FORMAT else storage.sha256(prompts.builder_path(input_format))
        return portable_data.load_corpus(directory, input_format=input_format, builder_sha256=digest)
    examples, sources, contexts = [], [], []
    for path in sorted(Path(directory).glob("*/*.json")):
        raw = path.read_bytes()
        document = json.loads(raw)
        if document["schema_version"] != "cmc.training_trajectory.v2":
            raise ValueError(f"Unsupported prepared data: {path}")
        outcome = document.get("summary") or {}
        if successful_only and not (outcome.get("success") is True and outcome.get("stop_reason") == "success"):
            continue
        if not document.get("examples"):
            raise ValueError(f"No examples: {path}")
        if document["training_format"].get("prompt") not in prompts.FORMATS:
            raise ValueError(f"Unsupported prepared prompt format: {path}")
        for example in document["examples"]:
            if any(not isinstance(example.get(key), str) or not example[key].strip()
                   for key in ("id", "prompt", "completion")):
                raise ValueError(f"Invalid prompt/completion example: {path}")
        full_prompts, original = ({}, None)
        if with_context:
            from .prompting import load_context
            context, original = load_context(document, storage.PROJECT_ROOT)
            contexts.append(context)
        elif input_format != prompts.COMPACT_FORMAT:
            full_prompts, original = prompts.training_prompts(
                document, project_root=storage.PROJECT_ROOT, input_format=input_format)
        source_format = dict(document["training_format"])
        source_format["prompt"] = input_format
        sources.append({"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
                        "task": document["task"], "environment_seed": document["environment_seed"],
                        "generation_seed": document["generation_seed"],
                        "review_status": document["review_status"],
                        "model": document["model"],
                        "training_format": source_format,
                        "prepared_input_format": document["training_format"]["prompt"],
                        "original_trajectory": original,
                        "success": outcome.get("success"), "stop_reason": outcome.get("stop_reason"),
                        "examples": len(document["examples"])})
        for example in document["examples"]:
            if with_context:
                row = {k: v for k, v in example.items() if k != 'prompt'}
                examples.append({**row, 'task': document['task'],
                    'environment_seed': document['environment_seed'], 'generation_seed': document['generation_seed'],
                    'context': {'trajectory_id': context['trajectory_id']}})
                continue
            prompt = (full_prompts[example["decision_index"]]
                      if input_format != prompts.COMPACT_FORMAT else example["prompt"])
            examples.append({**example, "prompt": prompt, "task": document["task"],
                             "environment_seed": document["environment_seed"],
                             "generation_seed": document["generation_seed"]})
    if not examples:
        qualifier = "successful " if successful_only else ""
        raise ValueError(f"No {qualifier}prepared training trajectories in {directory}.")
    if len({e["id"] for e in examples}) != len(examples):
        raise ValueError("Duplicate training example IDs.")
    return (examples, sources, contexts) if with_context else (examples, sources)
