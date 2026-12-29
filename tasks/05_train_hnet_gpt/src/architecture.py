"""One-stage byte H-Net with a GPT-2 main network; no BPE vocabulary."""
from copy import deepcopy
import hashlib
import importlib
import json
import math
import re

base = importlib.import_module('tasks.04_train_hnet.src.architecture')
IMPLEMENTATION = 'cmc.hnet_gpt.v1'


def resolve(values):
    values = deepcopy(values)
    if values.get('model_type') != 'hnet_gpt' or values.get('implementation') != IMPLEMENTATION:
        raise ValueError('Expected the H-Net + GPT-2 architecture cmc.hnet_gpt.v1.')
    layout = values.get('arch_layout')
    if (not isinstance(layout, list) or len(layout) != 3
            or not isinstance(layout[1], list) or len(layout[1]) != 1
            or not isinstance(layout[1][0], str) or not re.fullmatch(r'G[1-9]\d*', layout[1][0])
            or any(not isinstance(s, str) or not re.fullmatch(r'm[1-9]\d*', s) for s in (layout[0], layout[2]))):
        raise ValueError('Use one hierarchy: [mN, [GN], mN]; G denotes GPT-2 blocks.')
    for key in ('d_model', 'd_intermediate'):
        if (not isinstance(values.get(key), list) or len(values[key]) != 2
                or any(type(x) is not int or x < 0 for x in values[key])):
            raise ValueError(f'{key} must contain two nonnegative integer widths.')
    outer, width = values['d_model']
    if outer <= 0 or width < outer or values['d_intermediate'][1] <= 0:
        raise ValueError('Require 0 < outer width <= GPT-2 width and a positive GPT-2 MLP width.')
    if type(values.get('n_positions')) is not int or values['n_positions'] < 2:
        raise ValueError('n_positions must be an integer >= 2.')
    if values.get('tie_embeddings') is not False:
        raise ValueError('The hybrid uses separate byte input/output embeddings.')
    for key, lower in (('target_chunk_ratio', 1), ('ratio_loss_weight', 0)):
        value = values.get(key)
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < lower or (key == 'target_chunk_ratio' and value == lower)):
            raise ValueError(f'Invalid {key}.')
    gpt = values.get('gpt2', {})
    expected = {'activation_function', 'resid_pdrop', 'embd_pdrop', 'attn_pdrop',
                'layer_norm_epsilon', 'initializer_range', 'attention_implementation'}
    if not isinstance(gpt, dict) or set(gpt) != expected:
        raise ValueError('Provide the explicit GPT-2 activation, dropout, normalization and attention settings.')
    if gpt['activation_function'] != 'gelu_new' or gpt['attention_implementation'] != 'eager':
        raise ValueError('This version uses GPT-2 GELU and eager causal attention.')
    for key in ('resid_pdrop', 'embd_pdrop', 'attn_pdrop'):
        if type(gpt[key]) not in (int, float) or not 0 <= gpt[key] < 1:
            raise ValueError(f'Invalid GPT-2 {key}.')
    for key in ('layer_norm_epsilon', 'initializer_range'):
        if type(gpt[key]) not in (int, float) or not math.isfinite(gpt[key]) or gpt[key] <= 0:
            raise ValueError(f'Invalid GPT-2 {key}.')
    # Reuse the checked H-Net outer architecture, but construct no old main blocks.
    outer_values = deepcopy(values)
    outer_values.update(model_type='hnet', implementation='cmc.hnet_portable.v2',
                        arch_layout=[layout[0], ['T0'], layout[2]])
    checked = base.resolve(outer_values)
    values['ssm_cfg'], values['attn_cfg'] = checked['ssm_cfg'], checked['attn_cfg']
    heads = values['attn_cfg']['num_heads']
    if len(heads) != 2 or type(heads[1]) is not int or heads[1] <= 0 or width % heads[1]:
        raise ValueError('GPT-2 width must be divisible by its number of heads.')
    return values


def backbone_config(values):
    values = resolve(values)
    values['arch_layout'][1] = ['T0']
    return base.backbone_config(values)


def fingerprint(values):
    return hashlib.sha256(json.dumps(resolve(values), sort_keys=True).encode()).hexdigest()
