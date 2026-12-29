"""Read-only verification of GPT-2 checkpoints saved before a local interruption."""
from copy import deepcopy
import json
import math
from pathlib import Path

from .io import sha256


def expected_shapes(configuration):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    # Reconstruct shapes without allocating training weights or using the GPU.
    with torch.device('meta'):
        model = GPT2LMHeadModel(GPT2Config.from_dict(configuration))
    return {name: list(value.shape) for name, value in model.state_dict().items()}


def checkpoint_files(directory, manifest):
    """Return evaluation-time hashes; never mark a stopped training run completed."""
    from safetensors import SafetensorError, safe_open
    from tokenizers import Tokenizer

    directory = Path(directory)
    root = directory / 'checkpoints'
    if root.is_symlink():
        raise ValueError('Каталог checkpoint не должен быть ссылкой.')
    original = json.loads((directory / 'model_config.json').read_text())
    shapes = expected_shapes(original)
    files, epochs, issues = {}, {}, {}
    for name in ('best', 'final'):
        checkpoint = root / name
        if not checkpoint.exists():
            continue
        try:
            required = ('model.safetensors', 'config.json', 'tokenizer.json', 'training_run.json')
            if checkpoint.is_symlink() or not checkpoint.is_dir():
                raise ValueError('Некорректный каталог checkpoint.')
            for filename in required:
                path = checkpoint / filename
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f'Нет полного файла {filename}.')
            marker = checkpoint / 'training_run.json'
            metadata = json.loads(marker.read_text())
            epoch = metadata.get('metrics', {}).get('epoch')
            if (metadata.get('run_id') != manifest['run_id'] or metadata.get('variant') != manifest['variant']
                    or type(epoch) is not int or not 1 <= epoch <= manifest['settings']['epochs']):
                raise ValueError('Checkpoint относится к другому запуску или эпохе.')
            loss = metadata['metrics'].get('validation_loss')
            if not isinstance(loss, (int, float)) or not math.isfinite(loss):
                raise ValueError('Нет корректной метрики сохранённой эпохи.')
            # training_run.json is written last. A newer weights/config/tokenizer
            # file indicates that overwriting this checkpoint was interrupted.
            paths = list(checkpoint.iterdir())
            if any(not p.is_file() or p.is_symlink() or p.stat().st_mtime_ns > marker.stat().st_mtime_ns
                   for p in paths):
                raise ValueError('Запись checkpoint не завершена: файлы новее training_run.json.')
            cfg = json.loads((checkpoint / 'config.json').read_text())
            for key in ('model_type', 'vocab_size', 'n_positions', 'n_embd', 'n_head', 'n_layer', 'n_inner'):
                if cfg.get(key) != original.get(key):
                    raise ValueError(f'Архитектура checkpoint отличается: {key}.')
            tokenizer = Tokenizer.from_file(str(checkpoint / 'tokenizer.json'))
            if (not tokenizer.get_vocab() or max(tokenizer.get_vocab().values()) >= cfg['vocab_size']
                    or any(tokenizer.token_to_id(token) != value for token, value in
                           (('<|bos|>', 0), ('<|eos|>', 1), ('<|pad|>', 2)))):
                raise ValueError('Некорректный токенизатор checkpoint.')
            with safe_open(str(checkpoint / 'model.safetensors'), framework='np') as weights:
                expected = dict(shapes)
                if cfg.get('tie_word_embeddings', True) and 'lm_head.weight' not in weights.keys():
                    expected.pop('lm_head.weight')
                if set(weights.keys()) != set(expected):
                    raise ValueError('Набор параметров checkpoint не соответствует архитектуре.')
                for key, shape in expected.items():
                    if weights.get_slice(key).get_shape() != shape:
                        raise ValueError(f'Размер параметра не соответствует конфигурации: {key}.')
            hashes = {p.relative_to(directory).as_posix(): sha256(p) for p in paths}
            for path, digest in hashes.items():
                recorded = manifest.get('checkpoint_files', {}).get(path)
                if recorded is not None and recorded != digest:
                    raise ValueError(f'Контрольная сумма checkpoint не совпала: {path}.')
            files.update(hashes)
            epochs[name] = epoch
        except (OSError, ValueError, KeyError, TypeError, SafetensorError) as exc:
            issues[name] = str(exc)
    if not files:
        detail = '; '.join(f'{name}: {reason}' for name, reason in issues.items())
        raise ValueError('У прерванного запуска нет полностью записанного checkpoint. ' + detail)
    result = deepcopy(manifest)
    result['checkpoint_files'] = files
    result['checkpoint_verification'] = dict(
        mode='computed_after_interruption', epochs=epochs, unavailable=issues,
        note='Hashes computed when opening evaluation; no completion-time hashes were available.')
    return result
