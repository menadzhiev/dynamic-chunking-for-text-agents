"""Measurements saved with trajectories; no prices or model-specific token estimates."""

from statistics import mean, median
from time import perf_counter

TEXT_PARTS = ("prompt_text", "response", "thinking", "reasoning", "action")
USAGE_PARTS = ("prompt", "completion", "total", "cached_prompt", "native_reasoning")
TOKEN_PARTS = (*USAGE_PARTS, *TEXT_PARTS)
COUNTING = {
    "bytes": "UTF-8; prompt_text concatenates message contents without roles/chat markers",
    "usage": "Server counts include chat/control tokens; completion includes native thinking",
    "text_tokens": "Each text part independently tokenized without added special tokens",
    "reasoning": "Parsed <reasoning> text; native thinking is a separate, non-additive measure",
    "ratios": "Source text bytes / its own tokens or dynamic chunks, not API usage tokens",
    "missing": "null means unavailable, never an estimated zero",
    "time": "Client wall-clock seconds including network; not GPU compute or training time",
}


def _ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def measure_step(record, generated, model):
    """Adapters may supply text_tokens/text_chunks; otherwise use count_tokens(text).

    Future dynamic models must report actual chunk counts from their forward pass;
    chunks cannot be inferred from a different model's tokenizer. Accounting failure
    preserves the action/response and is recorded separately from an agent failure.
    """
    started = perf_counter()
    usage = (generated or {}).get("usage") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    tokens = dict.fromkeys(TOKEN_PARTS)
    tokens.update(
        prompt=usage.get("prompt_tokens"),
        completion=usage.get("completion_tokens"),
        total=usage.get("total_tokens"),
        cached_prompt=prompt_details.get("cached_tokens"),
        native_reasoning=completion_details.get("reasoning_tokens"),
    )
    texts = {
        "prompt_text": "".join(m["content"] for m in record["messages"])
        if record["messages"] is not None
        else None,
        "response": record["response"],
        "thinking": (generated.get("thinking") or "") if generated is not None else None,
        "reasoning": record["reasoning"],
        "action": record["predicted_action"],
    }
    byte_counts = {
        key: len(text.encode("utf-8")) if text is not None else None for key, text in texts.items()
    }
    chunks = {key: ((generated or {}).get("text_chunks") or {}).get(key) for key in TEXT_PARTS}
    errors = []
    supplied = (generated or {}).get("text_tokens") or {}
    counter = getattr(model, "count_tokens", None)
    for key, text in texts.items():
        if key in supplied:
            tokens[key] = supplied[key]
        elif text == "":
            tokens[key] = 0
        elif text is not None and generated is not None and counter is not None:
            try:
                tokens[key] = counter(text)
            except KeyboardInterrupt:
                errors.append("interrupted")
                record.update(episode_done=True, truncated=True, stop_reason="interrupted")
                break
            except Exception as exc:
                # Do not repeat failed HTTP requests for every fragment of this reply.
                errors.append(f"{key}: {type(exc).__name__}")
                break
    return {
        "tokens": tokens,
        "bytes": byte_counts,
        "chunks": chunks,
        "bytes_per_token": {key: _ratio(byte_counts[key], tokens[key]) for key in TEXT_PARTS},
        "bytes_per_chunk": {key: _ratio(byte_counts[key], chunks[key]) for key in TEXT_PARTS},
        "errors": errors,
        "seconds": perf_counter() - started,
    }


def _complete_sum(values):
    """A partial sum must not masquerade as the complete episode's consumption."""
    return sum(values) if values and all(v is not None for v in values) else None


def summarize_measurements(steps):
    """Totals and per-decision means, with coverage for missing/old measurements."""
    result = {}
    for group, keys in (("tokens", TOKEN_PARTS), ("bytes", TEXT_PARTS), ("chunks", TEXT_PARTS)):
        rows = [step.get("measurements", {}).get(group, {}) for step in steps]
        values = {key: [row.get(key) for row in rows] for key in keys}
        result[group] = {key: _complete_sum(items) for key, items in values.items()}
        result[f"mean_{group}"] = {
            key: mean(items) if items and all(v is not None for v in items) else None
            for key, items in values.items()
        }
        result[f"measured_steps_{group}"] = {
            key: sum(v is not None for v in items) for key, items in values.items()
        }
    for group, denominator in (("bytes_per_token", "tokens"), ("bytes_per_chunk", "chunks")):
        result[group] = {
            key: _ratio(result["bytes"][key], result[denominator][key]) for key in TEXT_PARTS
        }
    reasoning = [step.get("measurements", {}).get("tokens", {}).get("reasoning") for step in steps]
    result["median_reasoning_tokens"] = (
        median(reasoning) if reasoning and all(v is not None for v in reasoning) else None
    )
    result["generation_seconds"] = sum(step.get("generation_seconds", 0.0) for step in steps)
    result["measurement_seconds"] = sum(
        step.get("measurements", {}).get("seconds", 0.0) for step in steps
    )
    result["measurement_errors"] = sum(
        bool(step.get("measurements", {}).get("errors")) for step in steps
    )
    return result
