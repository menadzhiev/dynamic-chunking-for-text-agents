"""Notebook-controlled training from prepared examples, always from random weights."""

import json
import shutil
import tempfile
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from . import model as model_code
from . import storage, training
from shared import prompt_formats as prompts
from shared.experiment_tools import prompting
from shared.experiment_tools.config import validate_training as validate_settings


@dataclass
class TrainingSession:
    variant: str
    run_dir: Path
    settings: dict
    model_config: dict
    partitions: dict
    world_split: dict
    sources: list
    tokenizer: object = None
    encoded: dict = field(default_factory=dict)
    token_statistics: list = field(default_factory=list)
    resume_dir: Path = None



def prepare_training(variant, settings, *, data_dir=storage.DATA_DIR, stage_root=None, config=None, resume_dir=None):
    settings = validate_settings(settings)
    config = model_code.load_config(variant) if config is None else deepcopy(config)
    if resume_dir is not None:
        resume_dir = Path(resume_dir)
        if json.loads((resume_dir / 'model_config.json').read_text()) != config:
            raise ValueError('Архитектура отличается от checkpoint продолжения.')
    input_format = settings["input_format"]
    examples, sources = training.load_corpus(data_dir, input_format=input_format)
    formats = [source["training_format"] for source in sources]
    if any(f.get("prompt") != input_format or f.get("loss_on") != "completion"
           or f.get("target") != "reasoning_then_action"
           or f.get("history_steps") != formats[0].get("history_steps") for f in formats):
        raise ValueError("Prepared files have inconsistent input/history/loss formats.")
    portable_manifest = Path(data_dir) / "dataset_manifest.json"
    if portable_manifest.is_file():
        from shared.experiment_tools import portable_data
        dataset_manifest = portable_data.read_manifest(data_dir)
        partitions, worlds = portable_data.partition_saved(examples, dataset_manifest)
        portable_data.validate_split(data_dir, settings, worlds)
        split_algorithm = dataset_manifest.get("split_algorithm", "cmc.world_split.v1_sha256")
    else:
        partitions, worlds = training.split_worlds(
            examples, settings["split_seed"],
            validation_fraction=settings["validation_fraction"],
            test_fraction=settings["test_fraction"],
        )
        split_algorithm = "cmc.world_split.v1_sha256"
    options = {} if stage_root is None else {"stage_root": Path(stage_root)}
    run_dir, _ = storage.new_run(variant, "training", settings, **options)
    try:
        storage.save_json(run_dir / "model_config.json", config)
        spec = json.loads((storage.STAGE_ROOT / "src/tokenizer_spec.json").read_text())
        spec["vocab_size"] = config["vocab_size"]
        storage.save_json(run_dir / "tokenizer_spec.json", spec)
        snapshots = {}
        if portable_manifest.is_file():
            shutil.copy2(portable_manifest, run_dir / "dataset_manifest.json")
            snapshots["dataset_manifest.json"] = storage.sha256(run_dir / "dataset_manifest.json")
        for name, rows in partitions.items():
            relative = f"data/{name}.jsonl"
            storage.write_rows(run_dir / relative, rows)
            snapshots[relative] = storage.sha256(run_dir / relative)
        storage.save_json(run_dir / "data/world_split.json", worlds)
        storage.save_json(run_dir / "data/sources.json", sources)
        code_hashes = {}
        paths = [*Path(__file__).parent.glob("*.py"),
                 *storage.PROJECT_ROOT.glob("shared/prompt_formats/*.py"),
                 *storage.PROJECT_ROOT.glob("shared/experiment_tools/**/*.py"),
                 storage.PROJECT_ROOT / "tasks/02_prepare_dataset/scripts/compact_prompt.py",
                 *[storage.PROJECT_ROOT / name for name in (
                     "shared/environment.py", "shared/observations.py", "shared/responses.py",
                     "shared/tasks.yaml", "shared/prompts/builder.py", "shared/prompts/actions.py")]]
        if input_format == prompts.FULL_FORMAT:
            paths.extend(sorted((storage.PROJECT_ROOT / "shared/prompts/templates").glob("*.txt")))
        for path in paths:
            relative = path.relative_to(storage.PROJECT_ROOT)
            destination = run_dir / "source_code" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            code_hashes[str(relative)] = storage.sha256(destination)
        prompt_spec = prompting.freeze(data_dir, run_dir) if portable_manifest.is_file() else None
        if prompt_spec:
            snapshots['prompt.py'] = storage.sha256(run_dir / 'prompt.py')
        pool = storage.PROJECT_ROOT / "shared/worlds/data/world_seeds.metadata.json"
        if pool.exists():
            shutil.copy2(pool, run_dir / "data/world_pool.metadata.json")
            snapshots["data/world_pool.metadata.json"] = storage.sha256(
                run_dir / "data/world_pool.metadata.json")
        storage.update_manifest(
            run_dir, status="prepared", initialization="random", pretrained_weights=False,
            data_directory=str(Path(data_dir).resolve()),
            teacher_models=sorted({source["model"] for source in sources}),
            review_statuses=sorted({source["review_status"] for source in sources}),
            example_counts={name: len(rows) for name, rows in partitions.items()},
            trajectory_count=len(sources), world_split=worlds,
            split_algorithm=split_algorithm,
            source_world_split=(dataset_manifest.get("source_world_split", worlds)
                                if portable_manifest.is_file() else worlds),
            input_format=input_format, history_steps=formats[0]["history_steps"],
            input_builder_sha256=(dataset_manifest['input_builder_sha256'] if input_format == prompting.FORMAT
                                  else storage.sha256(prompts.builder_path(input_format))),
            prompt=prompt_spec,
            snapshots=snapshots, source_code=code_hashes,
            **({'loss': settings['loss']} if 'loss' in settings else {}),
        )
    except BaseException as exc:
        storage.update_manifest(run_dir, status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    print(f"New {variant} run: {run_dir.name}\nDevice: {settings['device']}\n"
          f"Input: {input_format}; context: {config['n_positions']} tokens\n"
          f"Prepared trajectories: {len(sources)}; examples: {len(examples)}", flush=True)
    if resume_dir is not None:
        storage.update_manifest(run_dir, initialization='resumed', resumed_from=resume_dir.name)
    return TrainingSession(variant, run_dir, settings, config, partitions, worlds, sources, resume_dir=resume_dir)


def tokenize_training(session):
    if session.tokenizer is not None:
        raise ValueError("This run is already tokenized. Use Run All to start a fresh run.")
    try:
        spec = json.loads((session.run_dir / "tokenizer_spec.json").read_text())
        if spec["vocab_size"] != session.model_config["vocab_size"]:
            raise ValueError("Tokenizer vocabulary capacity differs from the model config.")
        if session.resume_dir is None:
            tokenizer = training.train_tokenizer(
                session.partitions["train"], spec, session.run_dir / "tokenizer")
        else:
            from tokenizers import Tokenizer
            from .resuming import read_state
            frozen = session.resume_dir / 'checkpoints/last/tokenizer.json'
            state = read_state(session.resume_dir / 'checkpoints/last/trainer_state.pt')
            if storage.sha256(frozen) != state['tokenizer_sha256']:
                raise ValueError('Токенизатор продолжения повреждён.')
            tokenizer = Tokenizer.from_file(str(frozen))
            shutil.copytree(session.resume_dir / 'tokenizer', session.run_dir / 'tokenizer')
        statistics, encoded, overflow = [], {}, []
        for name, examples in session.partitions.items():
            encoded[name] = []
            for example in examples:
                row = training.encode_example(example, tokenizer, context=2**63 - 1,
                                              section_loss='loss' in session.settings)
                statistics.append({"split": name, "id": example["id"],
                                   "prompt_tokens": row["prompt_tokens"],
                                   "target_tokens": row["target_tokens"],
                                   "total_tokens": len(row["input_ids"]),
                                   "source_bytes": row["source_bytes"]})
                if len(row["input_ids"]) > session.model_config["n_positions"]:
                    overflow.append({"id": row["id"], "tokens": len(row["input_ids"])})
                encoded[name].append(row)
        storage.save_json(session.run_dir / "token_lengths.json", statistics)
        if overflow:
            storage.save_json(session.run_dir / "context_overflow.json", overflow)
            raise ValueError(f"{len(overflow)} examples exceed context "
                             f"{session.model_config['n_positions']}. No examples or answers "
                             "were truncated; see context_overflow.json.")
        session.tokenizer, session.encoded = tokenizer, encoded
        session.token_statistics = statistics
        storage.update_manifest(session.run_dir, status="tokenized",
                                actual_vocab_size=tokenizer.get_vocab_size())
        return session
    except BaseException as exc:
        storage.update_manifest(session.run_dir, status="failed", error=f"{type(exc).__name__}: {exc}")
        raise


def train_model(session, *, on_epoch_end=None):
    import torch

    manifest = json.loads((session.run_dir / "manifest.json").read_text())
    if manifest["status"] != "tokenized" or not session.encoded:
        raise ValueError("Prepare and tokenize a new run before training; runs cannot be overwritten.")
    storage.update_manifest(session.run_dir, status="training")
    try:
        torch.set_num_threads(session.settings["num_threads"])
        resume_state = None
        if session.resume_dir is None:
            model = model_code.create_model(session.variant, seed=session.settings["seed"],
                                            config_values=session.model_config)
        else:
            from transformers import GPT2LMHeadModel
            from .resuming import read_state
            resume_state = read_state(session.resume_dir / 'checkpoints/last/trainer_state.pt')
            model = GPT2LMHeadModel.from_pretrained(session.resume_dir / 'checkpoints/last', local_files_only=True)
        model.config.loss_type = "ForCausalLM"
        if session.settings["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        best = dict(resume_state['best']) if resume_state else {"loss": float("inf"), "epoch": None}
        if session.resume_dir is not None:
            shutil.copytree(session.resume_dir / 'checkpoints/best', session.run_dir / 'checkpoints/best')
            marker = session.run_dir / 'checkpoints/best/training_run.json'
            inherited = json.loads(marker.read_text())
            inherited.update(run_id=session.run_dir.name, resumed_checkpoint_from=session.resume_dir.name)
            storage.save_json(marker, inherited)

        def save_checkpoint(model, name, metrics, trainer_state=None):
            destination = session.run_dir / "checkpoints" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f'.{name}_') as temporary:
                target = Path(temporary) / name
                model.save_pretrained(target, safe_serialization=True)
                session.tokenizer.save(str(target / "tokenizer.json"))
                if trainer_state is not None:
                    state = dict(trainer_state, best=dict(best), tokenizer_sha256=storage.sha256(target / 'tokenizer.json'))
                    torch.save(state, target / 'trainer_state.pt')
                storage.save_json(target / "training_run.json", {
                    "run_id": session.run_dir.name, "variant": session.variant,
                    "initialization": "resumed" if session.resume_dir else "random", "metrics": metrics,
                    "input_format": manifest["input_format"], "history_steps": manifest["history_steps"],
                })
                backup = destination.with_name('.' + name + '_previous')
                if destination.exists(): destination.rename(backup)
                try:
                    target.rename(destination)
                except BaseException:
                    if backup.exists(): backup.rename(destination)
                    raise
                if backup.exists(): shutil.rmtree(backup)

        def epoch_finished(model, metrics, history):
            if metrics["validation_loss"] < best["loss"]:
                save_checkpoint(model, "best", metrics)
                best.update(loss=metrics["validation_loss"], epoch=metrics["epoch"])
            storage.update_manifest(session.run_dir, completed_epochs=metrics.get("completed_epochs", metrics["epoch"]),
                                    best_epoch=best["epoch"], best_validation_loss=best["loss"])
            if on_epoch_end is not None:
                on_epoch_end(metrics, history)

        def save_progress(model, state, metrics):
            save_checkpoint(model, 'last', metrics, state)
            save_checkpoint(model, 'final', metrics)

        history, summary = training.fit(
            model, session.encoded["train"], session.encoded["validation"],
            output_dir=session.run_dir / "logs", settings=session.settings,
            on_epoch_end=epoch_finished,
            resume_state=resume_state,
            on_save=save_progress,
        )
        save_checkpoint(model, "final", summary["epochs"][-1])
        storage.save_json(session.run_dir / "training_summary.json", summary)
        artifacts = {str(p.relative_to(session.run_dir)): storage.sha256(p)
                     for p in (session.run_dir / "checkpoints").rglob("*") if p.is_file()}
        storage.update_manifest(session.run_dir, status="completed", checkpoint_files=artifacts,
                                num_parameters=summary.get('num_parameters', model_code.parameter_breakdown(session.model_config)['total']),
                                best_epoch=best["epoch"], best_validation_loss=best["loss"],
                                stop_reason=summary.get('stop_reason', 'epochs_completed'),
                                optimizer_steps=summary.get('optimizer_steps'),
                                completed_epochs=summary.get('completed_epochs', summary['epochs'][-1]['epoch']),
                                epoch_progress=summary.get('epoch_progress', summary['epochs'][-1]['epoch']))
        print(f"Saved best and final checkpoints: {session.run_dir / 'checkpoints'}", flush=True)
        return history, summary
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        storage.update_manifest(session.run_dir, status=status, error=f"{type(exc).__name__}: {exc}")
        raise
