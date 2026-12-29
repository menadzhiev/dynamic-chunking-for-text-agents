"""Greedy evaluation and measured routing, without changing trained model sources."""
import re

from shared.responses import parse_response


class ContextLimitError(ValueError):
    """The agent's complete prompt no longer fits its checkpoint context."""


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _fragment(response, tag):
    match = re.search(r'<' + tag + r'>(.*?)</' + tag + r'>', response, re.S)
    if not match:
        return None
    start, end = match.span(1)
    start += len(match.group(1)) - len(match.group(1).lstrip())
    end -= len(match.group(1)) - len(match.group(1).rstrip())
    return response[start:end], len(response[:start].encode('utf-8')), len(response[:end].encode('utf-8'))


def text_measurements(tokenizer, prompt, generated, *, dynamic=False, boundaries=None):
    """Fragment tokens are independent encodings, not additive generation counts.

    Dynamic boundaries are attributed to the byte position selected by the router,
    in the full prompt/continuation context (never by rerouting isolated fragments).
    """
    response = generated['response']
    parsed = parse_response(response, allow_format_repair=False)
    ids = generated['generated_ids']
    content = [i for i in ids if i >= (3 if dynamic else 4)]
    raw = bytes(i - 3 for i in content) if dynamic else response.encode('utf-8')
    try:
        utf8_valid = raw.decode('utf-8') == response
    except UnicodeDecodeError:
        utf8_valid = False
    result = dict(prompt_bytes=len(prompt.encode('utf-8')), response_bytes=len(raw),
        decoded_response_bytes=len(response.encode('utf-8')), response_utf8_valid=utf8_valid,
        prompt_content_tokens=len(tokenizer.encode(prompt).ids),
        response_content_tokens=len(content), prompt_tokens=generated['prompt_tokens'],
        completion_tokens=generated['completion_tokens'],
        special_completion_tokens=len(ids)-len(content), valid_response=parsed['valid'],
        eos_reached=generated['eos_reached'], prompt_chunks=None, response_chunks=None,
        service_chunks=generated.get('service_chunks'),
        output_budget_reduced_by_context=generated.get('output_budget_reduced_by_context', False),
        requested_output_budget=generated.get('requested_output_budget'),
        available_output_budget=generated.get('available_output_budget'))
    if dynamic:
        result.update(prompt_chunks=generated['prompt_chunks'], response_chunks=sum(boundaries or []))
    for tag in ('reasoning', 'action'):
        fragment = _fragment(response, tag)
        result[tag+'_bytes'] = len(fragment[0].encode('utf-8')) if fragment else None
        result[tag+'_tokens'] = len(tokenizer.encode(fragment[0]).ids) if fragment else None
        result[tag+'_chunks'] = (sum(boundaries[fragment[1]:fragment[2]])
            if dynamic and fragment and utf8_valid else None)
    for part in ('prompt', 'response', 'reasoning', 'action'):
        count = result.get(part+'_bytes')
        tokens = result.get(part+'_content_tokens', result.get(part+'_tokens'))
        result[part+'_bytes_per_token'] = ratio(count, tokens) if count is not None else None
        result[part+'_bytes_per_chunk'] = ratio(count, result.get(part+'_chunks')) if count is not None else None
    return result


def generate(model, tokenizer, prompt, *, family, max_new_tokens):
    import torch
    from .sequence import generate_reply

    prefix = [0] + tokenizer.encode(prompt).ids
    available = model.config.n_positions - len(prefix)
    if available < 1:
        raise ContextLimitError(f'Полный вход: {len(prefix)} позиций; контекст: {model.config.n_positions}.')
    if family == 'gpt2':
        reply = generate_reply(model, tokenizer, prompt, max_new_tokens=max_new_tokens)
        reply.update(output_budget_reduced_by_context=available < max_new_tokens,
                     requested_output_budget=max_new_tokens, available_output_budget=min(max_new_tokens,available))
        reply['measurements'] = text_measurements(tokenizer, prompt, reply)
        return reply

    # Same cached greedy recurrence as HNetLM.generate. Route the last emitted
    # text byte too, purely to measure the complete continuation; EOS is excluded.
    model.eval()
    budget = min(max_new_tokens, available)
    device = next(model.parameters()).device
    inputs = torch.tensor([prefix], dtype=torch.long, device=device)
    chosen, boundaries = [], []
    service_chunks = 0
    with torch.inference_mode():
        cache = model.backbone.allocate_inference_cache(1, model.config.n_positions,
                                                       dtype=model.embeddings.weight.dtype)
        hidden, routes = model.backbone(model.embeddings(inputs),
            mask=torch.ones_like(inputs, dtype=torch.bool), inference_params=cache)
        flags = routes[0].boundary_mask.flatten().tolist()
        prompt_chunks = sum(flag for token, flag in zip(prefix[1:], flags[1:]) if token >= 3)
        service_chunks += int(flags[0]) + sum(flag for token, flag in zip(prefix[1:], flags[1:]) if token < 3)
        for _ in range(budget):
            token = model.lm_head(hidden[:, -1:]).argmax(-1)
            value = token.item()
            chosen.append(value)
            if value == 1:
                break
            hidden, routes = model.backbone.step(model.embeddings(token), cache)
            flag = int(routes[0].boundary_mask.item())
            if value >= 3:
                boundaries.append(flag)
            else:
                service_chunks += flag
    reply = dict(response=tokenizer.decode(chosen, skip_special_tokens=True), generated_ids=chosen,
        prompt_tokens=len(prefix), completion_tokens=len(chosen),
        eos_reached=bool(chosen and chosen[-1] == 1), prompt_chunks=prompt_chunks,
        service_chunks=service_chunks, response_byte_boundaries=boundaries,
        output_budget_reduced_by_context=available < max_new_tokens,
        requested_output_budget=max_new_tokens, available_output_budget=budget)
    reply['measurements'] = text_measurements(tokenizer, prompt, reply, dynamic=True, boundaries=boundaries)
    return reply
