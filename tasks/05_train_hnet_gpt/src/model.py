"""Byte H-Net encoder/router/decoder surrounding a randomly initialized GPT-2."""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from . import architecture, checkpoints
from .gpt2_backbone import GPT2ChunkNetwork

base = importlib.import_module('tasks.04_train_hnet.src.model')
STAGE_ROOT = Path(__file__).resolve().parents[1]


def load_config(variant='5m'):
    if variant not in ('5m', '10m'):
        raise ValueError('Choose 5m or 10m.')
    return architecture.resolve(json.loads((STAGE_ROOT / 'configs' / variant / 'model.json').read_text()))


class HNetGPTLM(base.HNetLM):
    def __init__(self, values):
        nn.Module.__init__(self)
        self.values = architecture.resolve(values)
        self.config = SimpleNamespace(**self.values)
        self.gradient_checkpointing = False
        cfg = architecture.backbone_config(self.values)
        self.embeddings = nn.Embedding(259, cfg.d_model[0])
        self.backbone = base.portable.build(cfg)
        self.lm_head = nn.Linear(cfg.d_model[0], 259, bias=False)
        nn.init.normal_(self.lm_head.weight, std=.02)
        nn.init.normal_(self.embeddings.weight, std=1.)
        # Initialize the unchanged outer modules before attaching native GPT-2.
        self.backbone._init_weights()
        self.backbone.main_network.main_network = GPT2ChunkNetwork(self.values)

    @property
    def chunk_network(self):
        return self.backbone.main_network.main_network

    def save_pretrained(self, directory):
        checkpoints.save(self, directory)

    @classmethod
    def from_pretrained(cls, directory):
        values, state, metadata = checkpoints.read(directory)
        model = create_model(config=values)
        model.load_state_dict(state, strict=True)
        model.training_implementation = metadata['implementation']
        return model


def create_model(*, seed=42, config=None):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32).')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return HNetGPTLM(load_config() if config is None else config)


def parameter_breakdown(model):
    groups = dict(byte_embeddings=model.embeddings, encoder=model.backbone.encoder,
        router=model.backbone.routing_module, gpt2=model.chunk_network,
        dechunk=model.backbone.dechunk_layer, residual=model.backbone.residual_proj,
        decoder=model.backbone.decoder, byte_head=model.lm_head)
    counts = {key: sum(p.numel() for p in module.parameters()) for key, module in groups.items()}
    counts['width_bridge'] = model.backbone.main_network.pad_dimension.numel() if model.backbone.main_network.pad_dimension is not None else 0
    counts['total'] = sum(counts.values())
    if counts['total'] != sum(p.numel() for p in model.parameters()):
        raise RuntimeError('Unaccounted hybrid parameters.')
    return counts
