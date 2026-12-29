"""GPT-2 on continuous chunk vectors, with a cache indexed by chunk position."""
from dataclasses import dataclass

import torch
from torch import nn
from transformers import GPT2Config, GPT2Model


@dataclass
class ChunkCache:
    past_key_values: object = None
    seqlen_offset: int = 0


class GPT2ChunkNetwork(nn.Module):
    def __init__(self, values):
        super().__init__()
        cfg = dict(values['gpt2'])
        implementation = cfg.pop('attention_implementation')
        layers = int(values['arch_layout'][1][0][1:])
        config = GPT2Config(vocab_size=1, n_positions=values['n_positions'],
            n_ctx=values['n_positions'], n_embd=values['d_model'][1], n_layer=layers,
            n_head=values['attn_cfg']['num_heads'][1], n_inner=values['d_intermediate'][1],
            bos_token_id=None, eos_token_id=None, pad_token_id=None, use_cache=True, **cfg)
        config._attn_implementation = implementation
        self.transformer = GPT2Model(config)
        # H-Net supplies continuous embeddings; no unused vocabulary parameters.
        self.transformer.wte = None
        self.max_positions = config.n_positions
        self.height = 2 * layers

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None):
        if batch_size != 1:
            raise ValueError('Cached hybrid generation supports one example at a time.')
        return ChunkCache()

    def forward(self, hidden_states, mask=None, cu_seqlens=None, inference_params=None, **kwargs):
        if mask is None or cu_seqlens is not None:
            raise ValueError('GPT-2 chunks require an unpacked right-padded mask.')
        offset = 0 if inference_params is None else inference_params.seqlen_offset
        length = hidden_states.shape[1]
        if offset + length > self.max_positions:
            raise ValueError('GPT-2 chunk context exceeded; truncation is disabled.')
        if inference_params is not None and (hidden_states.shape[0] != 1 or not mask.all()):
            raise ValueError('Cached chunks must be a single example without padding.')
        attention_mask = mask.long()
        if offset:
            attention_mask = torch.cat((mask.new_ones((1, offset)), mask), dim=1).long()
        positions = torch.arange(offset, offset + length, device=hidden_states.device)[None, :]
        output = self.transformer(inputs_embeds=hidden_states, attention_mask=attention_mask,
            position_ids=positions, past_key_values=(None if inference_params is None else inference_params.past_key_values),
            use_cache=inference_params is not None, return_dict=True)
        if inference_params is not None:
            inference_params.past_key_values = output.past_key_values
            inference_params.seqlen_offset += length
        return output.last_hidden_state

    def step(self, hidden_states, inference_params):
        return self.forward(hidden_states,
            mask=torch.ones(hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device),
            inference_params=inference_params)
