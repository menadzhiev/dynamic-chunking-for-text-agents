"""Execute pinned authors' class bodies on CPU with reference math in place of CUDA kernels.

Production backends are not patched. Used only by independent architecture/weight tests.
"""
import ast
import math
import re
from collections import namedtuple
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Optional, Union, List

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from einops import rearrange, repeat

ROOT = Path(__file__).resolve().parents[1] / 'tasks/04_train_hnet/vendor'


def scan(x, dt, A, B, C, chunk_size=64, D=None, dt_bias=None, dt_softplus=False,
         return_final_states=False, **kwargs):
    if dt_bias is not None:dt = dt + dt_bias
    if dt_softplus:dt = F.softplus(dt)
    B = B.repeat_interleave(x.shape[2] // B.shape[2], dim=2)
    C = C.repeat_interleave(x.shape[2] // C.shape[2], dim=2)
    state = x.new_zeros(x.shape[0], x.shape[2], x.shape[3], B.shape[-1])
    outputs = []
    for i in range(x.shape[1]):
        state = state * torch.exp(dt[:, i] * A)[..., None, None] + torch.einsum('bh,bhp,bhn->bhpn',dt[:,i],x[:,i],B[:,i])
        y = torch.einsum('bhpn,bhn->bhp',state,C[:,i])
        if D is not None:y = y + x[:,i] * D[None,:,None]
        outputs.append(y)
    y = torch.stack(outputs,dim=1)
    return (y,state) if return_final_states else y


class RMSNorm(nn.Module):
    def __init__(self,width,eps=1e-5,device=None,dtype=None):
        super().__init__();self.weight=nn.Parameter(torch.ones(width,device=device,dtype=dtype));self.eps=eps
    def forward(self,x,residual=None,prenorm=False,residual_in_fp32=True):
        residual=x if residual is None else x+residual
        y=residual*torch.rsqrt(residual.square().mean(-1,keepdim=True)+self.eps)*self.weight
        return (y,residual) if prenorm else y


def load():
    ns=dict(globals())
    def extract(file,names):
        tree=ast.parse(file.read_text())
        for node in tree.body:
            if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names:
                exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),ns)
    extract(ROOT/'mamba_reference/layernorm_gated.py',{'rms_norm_ref'})
    ref_norm=ns['rms_norm_ref']
    class RMSNormGated(nn.Module):
        def __init__(self,width,eps=1e-5,group_size=None,norm_before_gate=True,device=None,dtype=None):
            super().__init__();self.weight=nn.Parameter(torch.ones(width,device=device,dtype=dtype))
            self.eps,self.group_size,self.norm_before_gate=eps,group_size,norm_before_gate
        def forward(self,x,z=None):return ref_norm(x,self.weight,None,z,eps=self.eps,group_size=self.group_size,norm_before_gate=self.norm_before_gate)
    ns.update(RMSNormGated=RMSNormGated,PyTorchModelHubMixin=type('Mixin',(),{}),
        causal_conv1d_fn=None,causal_conv1d_update=None,causal_conv1d_varlen_states=None,
        selective_state_update=None,mamba_chunk_scan_combined=scan)
    extract(ROOT/'mamba_reference/mamba2.py',{'Mamba2'})
    original_mamba=ns['Mamba2']
    class MambaCPU(original_mamba):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs,use_mem_eff_path=False)
    ns['Mamba2']=MambaCPU
    extract(ROOT/'hnet/modules/rotary.py',{'rotate_half','apply_rotary_emb_torch'})
    rotary=ns['apply_rotary_emb_torch']
    class RotaryEmbedding(nn.Module):
        def __init__(self,dim,base=10000.,interleaved=False,device=None):
            super().__init__();self.dim,self.base,self.interleaved=dim,base,interleaved
        def forward(self,qkv,seqlen_offset=0,**kwargs):
            inv=self.base**(-torch.arange(0,self.dim,2,device=qkv.device).float()/self.dim)
            phase=torch.arange(seqlen_offset,seqlen_offset+qkv.shape[1],device=qkv.device)[:,None]*inv
            return torch.stack([rotary(qkv[:,:,i],phase.cos(),phase.sin(),self.interleaved) if i<2 else qkv[:,:,i]
                                for i in range(3)],dim=2)
    class AttentionKernel(nn.Module):
        def __init__(self,softmax_scale=None,window_size=-1):super().__init__();self.softmax_scale=softmax_scale
        def forward(self,qkv,**kwargs):
            q,k,v=[qkv[:,:,i].transpose(1,2) for i in range(3)]
            return F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=self.softmax_scale).transpose(1,2)
    ns.update(RotaryEmbedding=RotaryEmbedding,FlashCausalSelfAttention=AttentionKernel,
              FlashCausalCrossAttention=AttentionKernel,swiglu=lambda gate,value:F.silu(gate)*value)
    extract(ROOT/'hnet/modules/mha.py',{'CausalMHA'})
    extract(ROOT/'hnet/modules/mlp.py',{'SwiGLU'})
    extract(ROOT/'hnet/modules/block.py',{'Mamba2Wrapper','create_block','Block'})
    extract(ROOT/'hnet/modules/utils.py',{'get_seq_idx','get_stage_cfg','apply_optimization_params'})
    # Module utils require dataclasses.asdict in their original bodies.
    from dataclasses import asdict
    ns['asdict']=asdict
    extract(ROOT/'hnet/models/config_hnet.py',{'SSMConfig','AttnConfig','HNetConfig'})
    extract(ROOT/'hnet/modules/isotropic.py',{'IsotropicInferenceParams','Isotropic'})
    import copy
    ns['copy']=copy
    extract(ROOT/'hnet/modules/dc.py',{'RoutingModuleState','RoutingModuleOutput','DeChunkState','RoutingModule','ChunkLayer','DeChunkLayer'})
    # Only precision differs: the graph and parameters stay intact.
    original_dechunk=ns['DeChunkLayer']
    class DeChunkCPU(original_dechunk):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs,dtype=torch.float32)
    ns['DeChunkLayer']=DeChunkCPU
    extract(ROOT/'hnet/models/hnet.py',{'STE','ste_func','HNetState','HNet'})
    ns['GenerationMixin']=type('GenerationMixin',(),{})
    extract(ROOT/'hnet/models/mixer_seq.py',{'CausalLMOutput','HNetForCausalLM'})
    return ns['HNetForCausalLM']
