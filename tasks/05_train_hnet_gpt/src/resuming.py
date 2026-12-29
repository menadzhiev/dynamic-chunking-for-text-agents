"""Strict H-Net + GPT-2 continuation with the same saved architecture, data and objective."""
from pathlib import Path
import hashlib
import importlib
import json
import torch
from shared.experiment_tools import config, results, section_loss
from shared.experiment_tools.io import sha256

common = importlib.import_module('tasks.03_train_gpt2.src.resuming')
rng_state, restore_rng = common.rng_state, common.restore_rng
SCHEMA = 'cmc.hnet_gpt_trainer_state.v1'


def settings_identity(settings):
    return {**common.settings_identity(settings), 'loss': section_loss.validate(settings.get('loss'))}


def data_identity(rows):
    digest = hashlib.sha256(common.data_identity(rows).encode())
    for row in rows:
        digest.update(bytes(row['action_mask']))
    return digest.hexdigest()


def read_state(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or state.get('schema') != SCHEMA:
        raise ValueError('Неподдерживаемое состояние продолжения H-Net + GPT-2.')
    return state


def resolve(experiment, prepared=None):
    selection = experiment['training'].get('resume_from')
    if selection is None:
        return None
    directory = experiment['directory']
    config.activate(directory, 'hnet_gpt', experiment['model']['size'])
    if selection != 'latest':
        path = Path(selection).expanduser()
        if not path.is_absolute() and path.parts[0] in ('imports', 'runs'):
            selection = str((directory / path).resolve())
    source, manifest = results.resolve('hnet_gpt', experiment['model']['size'], selection, directory/'runs')
    if manifest.get('experiment_id') != directory.name:
        raise ValueError('Продолжение должно принадлежать этому же эксперименту.')
    if json.loads((source/'model_config.json').read_text()) != experiment['model_config']:
        raise ValueError('Архитектура модели отличается от checkpoint продолжения.')
    if json.loads((source/'experiment_data.json').read_text())['archive_sha256'] != sha256(experiment['archive']):
        raise ValueError('Датасет отличается от сохранённого для продолжения.')
    state = read_state(source/'checkpoints/last/trainer_state.pt')
    from .byte_codec import ByteCodec
    if state.get('byte_codec') != ByteCodec.SPEC:
        raise ValueError('Кодировка продолжения отличается от checkpoint.')
    if state['identity']['settings'] != settings_identity(experiment['training']):
        raise ValueError('Настройки обучения или loss отличаются от продолжения.')
    if experiment['training']['epochs'] <= state['progress']['completed_epochs']:
        raise ValueError('Эти эпохи уже завершены. Увеличьте training.epochs.')
    saved = json.loads((source/'dataset_manifest.json').read_text())
    selection = dict(tasks=experiment['data'].get('tasks'), worlds=experiment['data'].get('worlds') or {})
    if saved.get('selection') != selection:
        raise ValueError('Отбор задач/миров изменился после сохранения.')
    from shared.experiment_tools.prompting import for_experiment
    if experiment.get('prompt') and saved.get('prompt') != for_experiment(experiment).metadata:
        raise ValueError('Промпт изменился после сохранения.')
    if manifest.get('target_format') != experiment['data'].get('target_format'):
        raise ValueError('Формат целевых ответов изменился после сохранения.')
    if prepared is not None:
        for split in ('train', 'validation', 'test'):
            if sha256(prepared['directory']/f'{split}.jsonl') != sha256(source/f'data/{split}.jsonl'):
                raise ValueError(f'Примеры {split} отличаются от сохранённых.')
    return source
