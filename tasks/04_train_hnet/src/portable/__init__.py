"""PyTorch backend for the authors' HNet hierarchy (no compiled extensions).

Mamba-2 uses the authors' reference SSD recurrence. HNet's routing, STE,
chunking, EMA dechunking and recursive hierarchy remain in the upstream files.
Only right-padded, unpacked sequences and single-example cached generation
are supported. Float32 is deliberate: it also works on Tesla T4 and CPU.
"""

from dataclasses import dataclass, field
import math
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ._ssd_reference import ssd_minimal_discrete
from ._utils import get_stage_cfg


def mamba_chunk_scan_combined(x, dt, A, B, C, chunk_size=64, seq_idx=None,
                             D=None, return_final_states=False, **kwargs):
    if seq_idx is not None or kwargs:
        raise ValueError("Portable SSD supports unpacked sequences only.")
    length, heads = x.shape[1:3]
    B = B.repeat_interleave(heads // B.shape[2], dim=2).float()
    C = C.repeat_interleave(heads // C.shape[2], dim=2).float()
    xd = x.float() * dt.float().unsqueeze(-1)
    ad = dt.float() * A.float()
    pad = (-length) % chunk_size
    if pad:
        xd = F.pad(xd, (0, 0, 0, 0, 0, pad))
        ad = F.pad(ad, (0, 0, 0, pad))
        B, C = [F.pad(v, (0, 0, 0, 0, 0, pad)) for v in (B, C)]
    y, state = ssd_minimal_discrete(xd, ad, B, C, chunk_size)
    y = y[:, :length]
    if D is not None:
        y = y + x.float() * D[None, None, :, None]
    return (y, state) if return_final_states else y


class RMSNorm(nn.Module):
    def __init__(self, width, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, **kwargs))

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
                * self.weight).to(x.dtype)


class Mamba2(nn.Module):
    """Pinned Mamba2 equations with one B/C group and a PyTorch SSD backend."""
    def __init__(self, width, d_state=16, expand=2, d_conv=4, chunk_size=64,
                 device=None, dtype=None, headdim=64, ngroups=1, d_ssm=None, D_has_hdim=False,
                 rmsnorm=True, norm_before_gate=False, bias=False, conv_bias=True):
        super().__init__()
        if ngroups != 1 or d_ssm is not None or D_has_hdim or not rmsnorm or norm_before_gate or bias or not conv_bias:
            raise ValueError("Unsupported Mamba architecture.")
        kw = dict(device=device, dtype=dtype)
        self.inner, self.state_dim, self.conv_len = width * expand, d_state, d_conv
        self.head_dim = headdim
        if self.inner % self.head_dim:
            raise ValueError("Mamba inner width must be divisible by headdim.")
        self.heads, self.chunk_size = self.inner // self.head_dim, chunk_size
        self.in_proj = nn.Linear(width, 2 * self.inner + 2 * d_state + self.heads, bias=False, **kw)
        channels = self.inner + 2 * d_state
        self.conv1d = nn.Conv1d(channels, channels, d_conv, groups=channels,
                              padding=d_conv - 1, **kw)
        dt = torch.exp(torch.empty(self.heads, **kw).uniform_(math.log(.001), math.log(.1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.heads, **kw).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.heads, **kw))
        self.norm = RMSNorm(self.inner, **kw)
        self.out_proj = nn.Linear(self.inner, width, bias=False, **kw)

    def allocate_cache(self, batch):
        p = self.in_proj.weight
        return [p.new_zeros(batch, self.conv1d.in_channels, self.conv_len - 1),
                p.new_zeros(batch, self.heads, self.head_dim, self.state_dim)]

    def forward(self, u, cache=None):
        z, xbc, dt = self.in_proj(u).split(
            [self.inner, self.inner + 2 * self.state_dim, self.heads], dim=-1)
        raw = xbc.transpose(1, 2)
        xbc = F.silu(self.conv1d(raw)[..., :u.shape[1]].transpose(1, 2))
        x, b, c = xbc.split([self.inner, self.state_dim, self.state_dim], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias.float())
        x = x.reshape(*x.shape[:2], self.heads, self.head_dim)
        y, state = mamba_chunk_scan_combined(x, dt, -self.A_log.float().exp(),
            b.unsqueeze(2), c.unsqueeze(2), chunk_size=self.chunk_size,
            D=self.D, return_final_states=True)
        if cache is not None:
            cache[0].copy_(F.pad(raw, (max(0, self.conv_len - 1 - raw.shape[-1]), 0))
                           [..., -(self.conv_len - 1):])
            cache[1].copy_(state)
        return self.out_proj(self.norm(y.flatten(2) * F.silu(z)))

    def step(self, u, cache):
        z, xbc, dt = self.in_proj(u).split(
            [self.inner, self.inner + 2 * self.state_dim, self.heads], dim=-1)
        window = torch.cat((cache[0], xbc.transpose(1, 2)), dim=-1)
        xbc = F.silu((window * self.conv1d.weight[:, 0]).sum(-1) + self.conv1d.bias)
        cache[0].copy_(window[..., 1:])
        x, b, c = xbc.split([self.inner, self.state_dim, self.state_dim], dim=-1)
        dt = F.softplus(dt[:, 0].float() + self.dt_bias.float())
        x = x.reshape(-1, self.heads, self.head_dim)
        decay = torch.exp(-self.A_log.float().exp() * dt)
        state = cache[1] * decay[..., None, None] + torch.einsum(
            'bhp,bn,bh->bhpn', x, b, dt)
        cache[1].copy_(state)
        y = torch.einsum('bhpn,bn->bhp', state, c) + x * self.D[None, :, None]
        return self.out_proj(self.norm(y.flatten(1).unsqueeze(1) * F.silu(z)))


class Attention(nn.Module):
    def __init__(self, width, num_heads, rotary_emb_dim, rotary_emb_base=10000., **kwargs):
        super().__init__()
        self.heads, self.head_dim = num_heads, width // num_heads
        if width % num_heads or rotary_emb_dim % 2 or rotary_emb_dim > self.head_dim:
            raise ValueError("Invalid attention dimensions.")
        self.rotary_dim = rotary_emb_dim
        self.rotary_base = rotary_emb_base
        self.Wqkv = nn.Linear(width, 3 * width, bias=False, **kwargs)
        self.out_proj = nn.Linear(width, width, bias=False, **kwargs)

    def _rope(self, x, offset=0):
        half = self.rotary_dim // 2
        inv = self.rotary_base ** (-torch.arange(half, device=x.device).float() / half)
        phase = torch.arange(offset, offset + x.shape[2], device=x.device)[:, None] * inv
        a, b = x[..., :half], x[..., half:2 * half]
        return torch.cat((a * phase.cos() - b * phase.sin(),
                          a * phase.sin() + b * phase.cos(), x[..., 2 * half:]), dim=-1)

    def forward(self, x, cache=None):
        q, k, v = [t.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)
                   for t in self.Wqkv(x).chunk(3, -1)]
        offset = 0 if cache is None or cache[0] is None else cache[0].shape[2]
        q, k = self._rope(q, offset), self._rope(k, offset)
        if cache is not None:
            if cache[0] is not None:
                k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
            cache[:] = [k, v]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(offset == 0))
        return self.out_proj(y.transpose(1, 2).reshape_as(x))


class SwiGLU(nn.Module):
    def __init__(self, width, inner, **kwargs):
        super().__init__()
        inner = (inner + 127) // 128 * 128
        self.fc1 = nn.Linear(width, 2 * inner, bias=False, **kwargs)
        self.fc2 = nn.Linear(inner, width, bias=False, **kwargs)

    def forward(self, x):
        value, gate = self.fc1(x).chunk(2, -1)
        return self.fc2(value * F.silu(gate))


class Block(nn.Module):
    def __init__(self, arch, width, inner, ssm_cfg, attn_cfg, **kwargs):
        super().__init__()
        self.norm1 = RMSNorm(width, **kwargs)
        self.mixer = (Mamba2(width, **ssm_cfg, **kwargs) if arch.lower() == 'm'
                      else Attention(width, attn_cfg['num_heads'], attn_cfg['rotary_emb_dim'],
                                     rotary_emb_base=attn_cfg['rotary_emb_base'], **kwargs))
        if arch.isupper():
            self.norm2 = RMSNorm(width, **kwargs)
            self.mlp = SwiGLU(width, inner, **kwargs)

    def forward(self, x, cache=None, step=False):
        u = self.norm1(x)
        y = self.mixer.step(u, cache) if step and isinstance(self.mixer, Mamba2) else self.mixer(u, cache)
        x = x + y
        if hasattr(self, 'mlp'):
            x = x + self.mlp(self.norm2(x))
        return x


@dataclass
class IsotropicInferenceParams:
    key_value_memory_dict: dict = field(default_factory=dict)
    seqlen_offset: int = 0


class Isotropic(nn.Module):
    """Backend adapter implementing the upstream Isotropic forward/step API."""
    def __init__(self, config, pos_idx, stage_idx, device=None, dtype=None):
        super().__init__()
        width = config.d_model[stage_idx]
        layout = config.arch_layout
        for _ in range(stage_idx):
            layout = layout[1]
        spec = layout[pos_idx]
        parsed = re.findall(r'([mMtT])(\d+)', spec)
        if ''.join(a + n for a, n in parsed) != spec:
            raise ValueError("Unsupported H-Net layout.")
        self.height = sum(int(n) * (2 if a.isupper() else 1) for a, n in parsed)
        self.layers = nn.ModuleList(Block(a, width, config.d_intermediate[stage_idx],
            get_stage_cfg(config.ssm_cfg, stage_idx), get_stage_cfg(config.attn_cfg, stage_idx),
            device=device, dtype=dtype) for a, n in parsed for _ in range(int(n)))
        self.rmsnorm = RMSNorm(width, device=device, dtype=dtype)
        self.gradient_checkpointing = False

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None):
        return IsotropicInferenceParams({i: (b.mixer.allocate_cache(batch_size)
            if isinstance(b.mixer, Mamba2) else [None, None]) for i, b in enumerate(self.layers)})

    def forward(self, hidden_states, mask=None, cu_seqlens=None, inference_params=None, **kwargs):
        if mask is None or cu_seqlens is not None:
            raise ValueError("Portable H-Net uses unpacked right-padded sequences.")
        x = hidden_states
        for i, layer in enumerate(self.layers):
            cache = None if inference_params is None else inference_params.key_value_memory_dict[i]
            if self.training and self.gradient_checkpointing and cache is None:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x, cache)
        if inference_params is not None:
            inference_params.seqlen_offset += x.shape[1]
        return self.rmsnorm(x)

    def step(self, hidden_states, inference_params):
        x = hidden_states
        for i, layer in enumerate(self.layers):
            x = layer(x, inference_params.key_value_memory_dict[i], step=True)
        inference_params.seqlen_offset += 1
        return self.rmsnorm(x)


def build(config):
    from ._hierarchy import HNet
    return HNet(config, stage_idx=0)
