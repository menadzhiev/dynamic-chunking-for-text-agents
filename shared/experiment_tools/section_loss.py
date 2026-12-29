"""Causal answer loss with a separate, length-independent action contribution."""
import math
import torch
from torch.nn import functional as F


def validate(spec=None):
    spec = dict(spec or {})
    if set(spec) - {'mode', 'action_weight'}:
        raise ValueError('Unknown loss setting.')
    spec.setdefault('mode', 'token_mean')
    spec.setdefault('action_weight', .5)
    if spec['mode'] not in ('token_mean', 'weighted_sections'):
        raise ValueError('loss.mode must be token_mean or weighted_sections.')
    weight = spec['action_weight']
    if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 < weight < 1:
        raise ValueError('loss.action_weight must be between 0 and 1.')
    return spec


def parts(logits, labels, action_mask):
    targets = labels[:, 1:]
    valid = targets != -100
    action = action_mask[:, 1:].bool() & valid
    reasoning = valid & ~action
    values = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                             targets.reshape(-1), ignore_index=-100, reduction='none').reshape_as(targets)
    return dict(reasoning_sum=(values * reasoning).sum(), action_sum=(values * action).sum(),
                reasoning_tokens=int(reasoning.sum()), action_tokens=int(action.sum()))


def metrics(sums, spec, ratio_loss, ratio_weight):
    r, a = sums['reasoning_tokens'], sums['action_tokens']
    if not r or not a:
        raise ValueError('Both reasoning/format and action targets are required.')
    reasoning = sums['reasoning_sum'] / r
    action = sums['action_sum'] / a
    token = (sums['reasoning_sum'] + sums['action_sum']) / (r + a)
    weighted = (1-spec['action_weight'])*reasoning + spec['action_weight']*action
    lm = weighted if spec['mode']=='weighted_sections' else token
    return dict(loss=lm, token_loss=token, reasoning_loss=reasoning, action_loss=action,
                weighted_loss=weighted, ratio_loss=ratio_loss, objective=lm + ratio_weight*ratio_loss,
                reasoning_tokens=r, action_tokens=a, target_tokens=r+a)
