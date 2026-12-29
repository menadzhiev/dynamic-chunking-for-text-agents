"""Verified GPT-2 continuation, portable RNG state and training identities."""
from pathlib import Path
import hashlib
import json
import random

import numpy as np
import torch

from shared.experiment_tools import config, results
from shared.experiment_tools.io import sha256

SCHEMA = 'cmc.gpt2_trainer_state.v1'


def rng_state():
    numpy = np.random.get_state()
    state = dict(python=random.getstate(), torch=torch.get_rng_state(),
        numpy=dict(kind=numpy[0], keys=torch.tensor(numpy[1].astype(np.int64)),
                   position=numpy[2], gaussian=numpy[3], cached=numpy[4]))
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state['mps'] = torch.mps.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'].cpu())
    n = state['numpy']
    np.random.set_state((n['kind'], n['keys'].cpu().numpy().astype(np.uint32),
                         n['position'], n['gaussian'], n['cached']))
    if 'cuda' in state and torch.cuda.is_available():
        for index, value in enumerate(state['cuda'][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(value.cpu(), index)
    if 'mps' in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state['mps'].cpu())


def settings_identity(settings):
    identity = {key: settings.get(key, default) for key, default in dict(
        seed=42, batch_size=1, gradient_accumulation_steps=1, learning_rate=8e-4,
        weight_decay=.01, gradient_clip=1., gradient_checkpointing=False,
        lr_schedule='cosine', warmup_steps=100).items()}
    if identity['lr_schedule'] == 'cosine':
        identity.update(epochs=settings['epochs'], warmup_fraction=settings.get('warmup_fraction', .1))
    if 'loss' in settings:
        from shared.experiment_tools.section_loss import validate
        identity['loss'] = validate(settings['loss'])
    return identity


def data_identity(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps([row.get('id'), row['input_ids'], row['labels']],
                                  separators=(',', ':')).encode())
        digest.update(b'\n')
    return digest.hexdigest()


def read_state(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or state.get('schema') != SCHEMA:
        raise ValueError('Неподдерживаемое состояние продолжения GPT-2.')
    return state


def resolve(experiment, prepared=None):
    selection = experiment['training'].get('resume_from')
    if selection is None:
        return None
    if experiment['model']['family'] != 'gpt2':
        raise ValueError('Продолжение обучения пока поддерживается только для GPT-2.')
    directory = experiment['directory']
    config.activate(directory, 'gpt2', experiment['model']['size'])
    if selection != 'latest':
        path = Path(selection).expanduser()
        if not path.is_absolute() and path.parts[0] in ('imports', 'runs'):
            selection = str((directory / path).resolve())
    source, manifest = results.resolve('gpt2', experiment['model']['size'], selection, directory / 'runs')
    if manifest.get('experiment_id') != directory.name:
        raise ValueError('Продолжение должно принадлежать этому же эксперименту.')
    state_path = source / 'checkpoints/last/trainer_state.pt'
    if not state_path.is_file():
        raise ValueError('В запуске нет trainer_state.pt. Полное продолжение доступно для новых запусков с checkpoint last.')
    if json.loads((source / 'model_config.json').read_text()) != experiment['model_config']:
        raise ValueError('Архитектура модели отличается от сохранённой для продолжения.')
    recorded = json.loads((source / 'experiment_data.json').read_text())
    if recorded['archive_sha256'] != sha256(experiment['archive']):
        raise ValueError('Датасет отличается от сохранённого для продолжения.')
    state = read_state(state_path)
    if state['identity']['settings'] != settings_identity(experiment['training']):
        raise ValueError('Настройки оптимизатора, batch, seed или learning rate отличаются от продолжения.')
    if experiment['training']['epochs'] <= state['progress']['completed_epochs']:
        raise ValueError('Указанные эпохи уже завершены. Увеличьте training.epochs для продолжения.')
    saved = json.loads((source / 'dataset_manifest.json').read_text())
    selection = dict(tasks=experiment['data'].get('tasks'), worlds=experiment['data'].get('worlds') or {})
    if saved.get('selection') != selection:
        raise ValueError('Отбор задач или миров изменился после сохранённого запуска.')
    if experiment.get('prompt'):
        from shared.experiment_tools.prompting import for_experiment
        if saved.get('prompt') != for_experiment(experiment).metadata:
            raise ValueError('Построитель промпта или история изменились после сохранённого запуска.')
    if manifest.get('target_format', saved.get('target_transformation', {}).get('format')) != experiment['data'].get('target_format'):
        raise ValueError('Формат целевых ответов изменился после сохранённого запуска.')
    if prepared is not None:
        for split in ('train', 'validation', 'test'):
            if sha256(prepared['directory'] / f'{split}.jsonl') != sha256(source / f'data/{split}.jsonl'):
                raise ValueError(f'Примеры {split} отличаются от сохранённых для продолжения.')
    p = state['progress']
    print(f"Продолжение: {source.name}; обновлений: {p['step']}; полных эпох: {p['completed_epochs']}; "
          f"пакетов в текущей эпохе: {p['batch_index']}", flush=True)
    return source
