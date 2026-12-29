"""One portable H-Net on CPU, MPS and CUDA, with checkpoint-defined architecture."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from . import architecture, checkpoints, portable

STAGE_ROOT = Path(__file__).resolve().parents[1]


def load_config(variant='5m'):
    return architecture.resolve(json.loads((STAGE_ROOT / 'configs' / variant / 'model.json').read_text()))


class HNetLM(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = architecture.resolve(values)
        self.config = SimpleNamespace(**self.values)
        self.gradient_checkpointing = False
        cfg = architecture.backbone_config(self.values)
        self.embeddings = nn.Embedding(259, cfg.d_model[0])
        self.backbone = portable.build(cfg)
        self.lm_head = nn.Linear(cfg.d_model[0], 259, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embeddings.weight
        # Same initialization policy and ordering as HNetForCausalLM.init_weights.
        nn.init.normal_(self.lm_head.weight, std=.02)
        nn.init.normal_(self.embeddings.weight, std=1.)
        self.backbone._init_weights()

    def gradient_checkpointing_enable(self, **kwargs):
        self.gradient_checkpointing = True

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        if input_ids.shape[1] > self.config.n_positions:
            raise ValueError('Byte context exceeded; truncation is disabled.')
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if not valid[:, 0].all() or ((~valid[:, :-1]) & valid[:, 1:]).any():
            raise ValueError('Only nonempty, right-padded sequences are supported.')
        embeddings = self.embeddings(input_ids)
        if self.training and self.gradient_checkpointing:
            hidden, routes = checkpoint(lambda x: self.backbone(x, mask=valid), embeddings, use_reentrant=False)
        else:
            hidden, routes = self.backbone(embeddings, mask=valid)
        logits = self.lm_head(hidden)
        p = routes[0].boundary_prob[..., 1].float()
        chosen = routes[0].boundary_mask
        f = chosen.float().sum() / valid.sum()
        g = (p * valid).sum() / valid.sum()
        n = self.config.target_chunk_ratio
        ratio_loss = n / (n - 1) * ((n - 1) * f * g + (1 - f) * (1 - g))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, 259), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(logits=logits, loss=loss, ratio_loss=ratio_loss,
            selected_chunks=chosen.sum().detach(), input_symbols=valid.sum().detach())

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, do_sample=False, **kwargs):
        if do_sample or input_ids.shape[0] != 1:
            raise ValueError('Evaluation uses greedy single-example generation.')
        if input_ids.shape[1] + max_new_tokens > self.config.n_positions:
            raise ValueError('Generation would exceed byte context.')
        self.eval()
        dtype = self.embeddings.weight.dtype
        cache = self.backbone.allocate_inference_cache(1, self.config.n_positions, dtype=dtype)
        hidden, _ = self.backbone(self.embeddings(input_ids), mask=torch.ones_like(input_ids, dtype=torch.bool), inference_params=cache)
        result = [input_ids]
        for i in range(max_new_tokens):
            token = self.lm_head(hidden[:, -1:]).argmax(-1)
            result.append(token)
            if token.item() == 1 or i == max_new_tokens - 1:
                break
            hidden, _ = self.backbone.step(self.embeddings(token), cache)
        return torch.cat(result, dim=1)

    def save_pretrained(self, directory):
        checkpoints.save(self, directory)

    @classmethod
    def from_pretrained(cls, directory):
        # Architecture comes exclusively from the checkpoint, never current templates.
        values, state, metadata = checkpoints.read(directory)
        model = create_model(config=values)
        model.load_state_dict(state, strict=True)
        model.training_implementation = metadata.get('implementation', metadata.get('training_backend', 'portable')) if metadata else 'portable_v1'
        return model


def create_model(*, seed=42, config=None):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return HNetLM(load_config() if config is None else config)
