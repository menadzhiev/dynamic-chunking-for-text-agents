"""Hybrid-only checkpoint identity, source provenance and tensor integrity."""
import hashlib
import json
from pathlib import Path

import torch
from .architecture import fingerprint, IMPLEMENTATION

SCHEMA = 'cmc.hnet_gpt_checkpoint.v1'


def save(model, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'config.json').write_text(json.dumps(model.values, indent=2) + '\n')
    weights = directory / 'model.pt'
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, weights)
    metadata = dict(schema=SCHEMA, implementation=IMPLEMENTATION,
        architecture_sha256=fingerprint(model.values),
        weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        parameter_shapes={k: list(v.shape) for k, v in model.state_dict().items()},
        upstream=json.loads((Path(__file__).resolve().parents[1] / 'vendor/UPSTREAM.json').read_text()))
    (directory / 'checkpoint.json').write_text(json.dumps(metadata, indent=2) + '\n')


def read(directory):
    directory = Path(directory)
    values = json.loads((directory / 'config.json').read_text())
    metadata = json.loads((directory / 'checkpoint.json').read_text())
    if (metadata.get('schema') != SCHEMA or metadata.get('implementation') != IMPLEMENTATION
            or metadata.get('architecture_sha256') != fingerprint(values)):
        raise ValueError('Архитектура checkpoint отличается от сохранённой H-Net + GPT-2.')
    if hashlib.sha256((directory / 'model.pt').read_bytes()).hexdigest() != metadata['weights_sha256']:
        raise ValueError('Веса checkpoint повреждены.')
    state = torch.load(directory / 'model.pt', map_location='cpu', weights_only=True)
    if metadata['parameter_shapes'] != {k: list(v.shape) for k, v in state.items()}:
        raise ValueError('Размеры параметров checkpoint не соответствуют manifest.')
    return values, state, metadata
