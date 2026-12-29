"""Canonical upstream parameter names; strict architecture and checkpoint integrity."""
from pathlib import Path
import hashlib
import json
import re
import torch
from .architecture import fingerprint

SCHEMA = 'cmc.hnet_checkpoint.v2'


def canonical_state(state):
    result = {}
    for key, value in state.items():
        # Legacy portable v1 used different names, but its explicit headdim stays 32.
        key = key.replace('.mixer.conv.', '.mixer.conv1d.').replace('.mixer.qkv.', '.mixer.Wqkv.')
        key = re.sub(r'(\.layers\.\d+)\.(fc[12])\.', r'\1.mlp.\2.', key)
        if key in result:
            raise ValueError(f'Duplicate canonical checkpoint key: {key}')
        result[key] = value
    return result


def save(model, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'config.json').write_text(json.dumps(model.values, indent=2) + '\n')
    weights = directory / 'model.pt'
    torch.save({k: v.detach().cpu() for k,v in model.state_dict().items()}, weights)
    metadata = dict(schema=SCHEMA, implementation='portable',
        architecture_sha256=fingerprint(model.values),
        weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        parameter_shapes={k:list(v.shape) for k,v in model.state_dict().items()},
        upstream=json.loads((Path(__file__).resolve().parents[1] / 'vendor/UPSTREAM.json').read_text()))
    (directory / 'checkpoint.json').write_text(json.dumps(metadata, indent=2) + '\n')


def read(directory):
    directory = Path(directory)
    values = json.loads((directory / 'config.json').read_text())
    marker = directory / 'checkpoint.json'
    metadata = json.loads(marker.read_text()) if marker.exists() else None
    if metadata:
        if metadata.get('schema') != SCHEMA or metadata['architecture_sha256'] != fingerprint(values):
            raise ValueError('Архитектура checkpoint отличается от сохранённой.')
        if hashlib.sha256((directory / 'model.pt').read_bytes()).hexdigest() != metadata['weights_sha256']:
            raise ValueError('Веса checkpoint повреждены.')
    state = canonical_state(torch.load(directory / 'model.pt', map_location='cpu', weights_only=True))
    if metadata and metadata['parameter_shapes'] != {k:list(v.shape) for k,v in state.items()}:
        raise ValueError('Размеры параметров checkpoint не соответствуют manifest.')
    return values, state, metadata
