"""One exported corpus, byte encoding, completion-only H-Net + GPT-2 training."""
from copy import deepcopy
from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path
import shutil
import tempfile

import torch

from . import model as model_code, storage
from .byte_codec import ByteCodec, encode_example
from shared.experiment_tools import prompting

portable = importlib.import_module('shared.experiment_tools.portable_data')
prompts = importlib.import_module('shared.prompt_formats')
primitives = importlib.import_module('shared.experiment_tools.sequence')
from shared.experiment_tools.config import validate_training as validate_base

DEFAULT_SETTINGS = dict(input_format=prompts.AGENT_FORMAT, seed=42, split_seed=42,
    validation_fraction=.1, test_fraction=.1, device='auto', epochs=1, batch_size=1,
    gradient_accumulation_steps=4, gradient_checkpointing=True, learning_rate=8e-4,
    weight_decay=.01, warmup_fraction=.1, gradient_clip=1., num_threads=2, log_every=20,
    initial_validation=False)


@dataclass
class TrainingSession:
    run_dir: Path
    settings: dict
    model_config: dict
    partitions: dict
    world_split: dict
    sources: list
    encoded: dict = field(default_factory=dict)
    token_statistics: list = field(default_factory=list)
    tokenizer: object = field(default_factory=ByteCodec)
    resume_dir: Path = None


def code_paths():
    root = storage.PROJECT_ROOT
    return sorted({*storage.STAGE_ROOT.glob('src/**/*.py'), *storage.STAGE_ROOT.glob('vendor/**/*.py'),
        *storage.STAGE_ROOT.glob('vendor/*LICENSE'), *storage.STAGE_ROOT.glob('vendor/*.json'),
        *storage.STAGE_ROOT.glob('vendor/*.diff'),
        *root.glob('shared/**/*.py'), *root.glob('shared/prompts/templates/*.txt'),
        *root.glob('tasks/03_train_gpt2/src/*.py'),
        *root.glob('tasks/04_train_hnet/src/**/*.py'),
        *root.glob('tasks/04_train_hnet/vendor/*LICENSE'),
        *root.glob('tasks/04_train_hnet/vendor/*.json'),
        root / 'shared/tasks.yaml', root / 'tasks/02_prepare_dataset/scripts/compact_prompt.py'})


def prepare(settings, data_dir, *, stage_root=storage.STAGE_ROOT, config=None, resume_dir=None, target_format=None):
    settings = validate_base({**DEFAULT_SETTINGS, **deepcopy(settings)})
    from shared.experiment_tools import section_loss
    settings['loss'] = section_loss.validate(settings.get('loss'))
    if type(settings['initial_validation']) is not bool:
        raise ValueError('initial_validation must be boolean.')
    cfg = model_code.load_config(storage.variant()) if config is None else model_code.architecture.resolve(config)
    m = portable.read_manifest(data_dir)
    examples, sources = portable.load_corpus(data_dir, input_format=settings['input_format'],
        builder_sha256=(m['input_builder_sha256'] if settings['input_format'] == prompting.FORMAT
                        else storage.sha256(prompts.builder_path(settings['input_format']))))
    parts, worlds = portable.partition_saved(examples, m)
    portable.validate_split(data_dir, settings, worlds)
    formats = [s['training_format'] for s in sources]
    if any(f.get('prompt') != settings['input_format'] or f.get('loss_on') != 'completion'
           or f.get('target') != 'reasoning_then_action'
           or f.get('history_steps') != formats[0]['history_steps'] for f in formats):
        raise ValueError('Dataset target/history format is inconsistent.')
    run = storage.new_run('training', settings, stage_root=stage_root)
    try:
        storage.save_json(run / 'model_config.json', cfg)
        snapshots = {}
        # Copy the actual exported files: same texts, IDs and world membership as GPT-2.
        for name in m['files']:
            target = run / 'data' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(data_dir) / name, target)
            snapshots[f'data/{name}'] = storage.sha256(target)
        shutil.copy2(Path(data_dir) / portable.MANIFEST, run / portable.MANIFEST)
        snapshots[portable.MANIFEST] = storage.sha256(run / portable.MANIFEST)
        pool = storage.PROJECT_ROOT / 'shared/worlds/data/world_seeds.metadata.json'
        if pool.exists():
            shutil.copy2(pool, run / 'data/world_pool.metadata.json')
            snapshots['data/world_pool.metadata.json'] = storage.sha256(run / 'data/world_pool.metadata.json')
        hashes = {}
        for path in code_paths():
            relative = path.relative_to(storage.PROJECT_ROOT)
            dst = run / 'source_code' / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
            hashes[relative.as_posix()] = storage.sha256(dst)
        prompt_spec = prompting.freeze(data_dir, run)
        if prompt_spec:
            snapshots['prompt.py'] = storage.sha256(run / 'prompt.py')
        ByteCodec().save(run / 'byte_codec.json')
        storage.update_manifest(run, status='prepared', initialization='random', pretrained_weights=False,
            dataset_id=m['dataset_id'], dataset_manifest_sha256=snapshots[portable.MANIFEST],
            data_directory=str(Path(data_dir).resolve()), example_counts=m['example_counts'],
            trajectory_count=len(sources), teacher_models=sorted({s['model'] for s in sources}),
            world_split=worlds, source_world_split=m.get("source_world_split", worlds), split_algorithm=m.get('split_algorithm'),
            input_format=settings['input_format'], history_steps=formats[0]['history_steps'],
            input_builder_sha256=m['input_builder_sha256'], prompt=prompt_spec, snapshots=snapshots, source_code=hashes,
            encoding='utf8_bytes', loss_unit='byte_or_eos', implementation=cfg['implementation'],
            architecture_sha256=model_code.architecture.fingerprint(cfg),
            upstream=json.loads((storage.STAGE_ROOT / 'vendor/UPSTREAM.json').read_text()),
            target_format=target_format, loss=settings['loss'])
        if resume_dir is not None:
            storage.update_manifest(run, initialization='resumed', resumed_from=Path(resume_dir).name)
        print(f'H-Net + GPT-2 run: {run}\nDataset: {m["dataset_id"]}; examples: {m["example_counts"]}', flush=True)
        return TrainingSession(run, settings, cfg, parts, worlds, sources, resume_dir=resume_dir)
    except BaseException as exc:
        storage.update_manifest(run, status='failed', error=f'{type(exc).__name__}: {exc}')
        raise


def encode(session):
    if session.encoded:
        raise ValueError('This run is already encoded.')
    try:
        for split, rows in session.partitions.items():
            session.encoded[split] = []
            for example in rows:
                row = encode_example(example, session.model_config['n_positions'])
                session.encoded[split].append(row)
                session.token_statistics.append(dict(split=split, id=row['id'],
                    prompt_bytes=row['prompt_tokens'] - 1, answer_bytes=row['target_tokens'] - 1,
                    total_symbols=len(row['input_ids'])))
        storage.save_json(session.run_dir / 'byte_lengths.json', session.token_statistics)
        storage.update_manifest(session.run_dir, status='encoded', actual_vocab_size=259)
        for split, rows in session.encoded.items():
            print(f'{split}: {len(rows)} examples; max {max(len(r["input_ids"]) for r in rows)} symbols', flush=True)
        return session
    except BaseException as exc:
        storage.update_manifest(session.run_dir, status='failed', error=f'{type(exc).__name__}: {exc}')
        raise



def measure(model, rows, *, batch_size=1, device='cpu', loss_spec=None):
    from .training import measure as calculate
    return calculate(model, rows, batch_size=batch_size, device=device, loss_spec=loss_spec)


def train(session, *, on_epoch_end=None):
    from . import training, resuming
    run, settings = session.run_dir, session.settings
    if json.loads((run/'manifest.json').read_text())['status'] != 'encoded':
        raise ValueError('Prepare/encode a fresh run; training runs cannot be overwritten.')
    storage.update_manifest(run, status='training')
    try:
        torch.set_num_threads(settings['num_threads'])
        state = None
        if session.resume_dir is None:
            model = model_code.create_model(seed=settings['seed'], config=session.model_config)
        else:
            model = model_code.HNetGPTLM.from_pretrained(session.resume_dir/'checkpoints/last')
            state = resuming.read_state(session.resume_dir/'checkpoints/last/trainer_state.pt')
            if state.get('byte_codec') != ByteCodec.SPEC:
                raise ValueError('Кодировка продолжения отличается от checkpoint.')
            print(f"Продолжение H-Net + GPT-2: {session.resume_dir.name}; обновлений: {state['progress']['step']}; "
                  f"полных эпох: {state['progress']['completed_epochs']}", flush=True)
            if model.values != session.model_config:
                raise ValueError('Архитектура продолжения отличается от конфигурации.')
        if settings['gradient_checkpointing']:
            model.gradient_checkpointing_enable()
        parameters = sum(p.numel() for p in model.parameters())
        print(f'H-Net + GPT-2: {parameters:,} parameters; device={settings["device"]}; loss={settings["loss"]}', flush=True)
        best = dict(state['best']) if state else dict(loss=float('inf'), epoch=None)
        root = run/'checkpoints'; root.mkdir()
        if session.resume_dir is not None:
            shutil.copytree(session.resume_dir/'checkpoints/best', root/'best')

        def checkpoint(name, metrics, trainer_state=None):
            with tempfile.TemporaryDirectory(prefix='.'+name+'-', dir=root) as temporary:
                tmp = Path(temporary)/'checkpoint'
                model.save_pretrained(tmp)
                session.tokenizer.save(tmp/'byte_codec.json')
                storage.save_json(tmp/'training_run.json', dict(run_id=run.name, model_family='hnet_gpt',
                    input_format=settings['input_format'], metrics=metrics))
                if trainer_state is not None:
                    torch.save(trainer_state, tmp/'trainer_state.pt')
                destination = root/name
                if destination.exists(): shutil.rmtree(destination)
                tmp.rename(destination)

        def save(model, trainer_state, metrics):
            if metrics['validation_loss'] < best['loss']:
                best.update(loss=metrics['validation_loss'], epoch=metrics['epoch'])
                checkpoint('best', metrics)
            trainer_state['best'] = dict(best)
            trainer_state['byte_codec'] = ByteCodec.SPEC
            checkpoint('last', metrics, trainer_state)
            checkpoint('final', metrics)
            storage.update_manifest(run, completed_epochs=metrics['completed_epochs'],
                best_epoch=best['epoch'], best_validation_loss=best['loss'],
                optimizer_steps=metrics['optimizer_steps'], latest_metrics=metrics)

        history, summary = training.fit(model, session.encoded['train'], session.encoded['validation'],
            output_dir=run/'logs', settings=settings, on_epoch_end=on_epoch_end,
            resume_state=state, on_save=save)
        storage.save_json(run/'training_summary.json', summary)
        hashes = {p.relative_to(run).as_posix():storage.sha256(p) for p in root.rglob('*') if p.is_file()}
        storage.update_manifest(run, status='completed', checkpoint_files=hashes,
                                num_parameters=parameters, stop_reason=summary['stop_reason'])
        return history, summary
    except BaseException as exc:
        storage.update_manifest(run, status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                                error=f'{type(exc).__name__}: {exc}')
        raise
