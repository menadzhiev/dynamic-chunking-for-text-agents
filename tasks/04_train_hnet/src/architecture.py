"""Explicit portable architecture, checked against the pinned author implementation."""
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json

@dataclass
class SSMConfig:
    d_conv: int = 4
    expand: int = 2
    d_state: int = 128
    chunk_size: int = 256
    headdim: int = 64
    ngroups: int = 1
    d_ssm: object = None
    D_has_hdim: bool = False
    rmsnorm: bool = True
    norm_before_gate: bool = False
    bias: bool = False
    conv_bias: bool = True

@dataclass
class AttnConfig:
    num_heads: list = field(default_factory=list)
    rotary_emb_dim: list = field(default_factory=list)
    window_size: list = field(default_factory=list)
    rotary_emb_base: float = 10000.0
    rotary_emb_interleaved: bool = False
    qkv_proj_bias: bool = False
    out_proj_bias: bool = False
    softmax_scale: object = None

@dataclass
class HNetConfig:
    arch_layout: list
    d_model: list
    d_intermediate: list
    vocab_size: int
    tie_embeddings: bool
    ssm_cfg: SSMConfig
    attn_cfg: AttnConfig


def resolve(values):
    values = deepcopy(values)
    if values.get('implementation') not in ('cmc.hnet_portable.v2', 'cmc.hnet_backends.v2', 'goombalab_hnet_pytorch_backend_v1'):
        raise ValueError('Unsupported H-Net implementation version.')
    ssm = dict(values['ssm_cfg'])
    if 'headdim' not in ssm and values.get('implementation') == 'goombalab_hnet_pytorch_backend_v1':
        ssm['headdim'] = 32  # Old weights retain their original architecture.
    ssm = vars(SSMConfig(**ssm))
    attn = vars(AttnConfig(**values['attn_cfg']))
    if (ssm['ngroups'] != 1 or ssm['d_ssm'] is not None or ssm['D_has_hdim']
            or not ssm['rmsnorm'] or ssm['norm_before_gate'] or ssm['bias'] or not ssm['conv_bias']):
        raise ValueError('Unsupported portable Mamba configuration.')
    if (any(w != -1 for w in attn['window_size']) or attn['rotary_emb_interleaved']
            or attn['qkv_proj_bias'] or attn['out_proj_bias'] or attn['softmax_scale'] is not None):
        raise ValueError('Only full causal attention with non-interleaved RoPE is supported by this implementation.')
    if values.get('model_type') != 'hnet' or values['vocab_size'] != 259:
        raise ValueError('Expected a byte-level H-Net with 259 symbols.')
    for width in values['d_model']:
        if width * ssm['expand'] % ssm['headdim']:
            raise ValueError('Mamba inner width must be divisible by headdim.')
    values['ssm_cfg'], values['attn_cfg'] = ssm, attn
    return values


def backbone_config(values):
    return HNetConfig(**{k: values[k] for k in ('arch_layout','d_model','d_intermediate','vocab_size','tie_embeddings')},
                      ssm_cfg=SSMConfig(**values['ssm_cfg']), attn_cfg=AttnConfig(**values['attn_cfg']))


def fingerprint(values):
    values = resolve(values)
    keys = ('model_type','arch_layout','d_model','d_intermediate','vocab_size','n_positions',
            'ssm_cfg','attn_cfg','tie_embeddings','target_chunk_ratio','ratio_loss_weight')
    return hashlib.sha256(json.dumps({k: values[k] for k in keys},sort_keys=True).encode()).hexdigest()
