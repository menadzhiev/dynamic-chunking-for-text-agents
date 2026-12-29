"""Build the project's compact GPT-2 from a local config and random weights."""

import json
from pathlib import Path

STAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATHS = {name: STAGE_ROOT / "configs" / name / "model.json" for name in ("5m", "10m")}


def load_config(variant="5m"):
    if variant not in CONFIG_PATHS:
        raise ValueError("Choose variant='5m' or variant='10m'.")
    config = json.loads(CONFIG_PATHS[variant].read_text(encoding="utf-8"))
    if (config["model_type"] != "gpt2" or config["n_embd"] % config["n_head"]
            or not config["tie_word_embeddings"] or config.get("add_cross_attention")):
        raise ValueError("Unsupported GPT-2 architecture configuration.")
    return config


def parameter_breakdown(config):
    """Exact unique weights for GPT-2 with tied embeddings, biases and final layer norm."""
    width, inner, layers = config["n_embd"], config["n_inner"], config["n_layer"]
    counts = {
        "token_embeddings": config["vocab_size"] * width,
        "position_embeddings": config["n_positions"] * width,
        "transformer_blocks": layers * (4 * width**2 + 2 * width * inner + 9 * width + inner),
        "final_layer_norm": 2 * width,
    }
    return {**counts, "total": sum(counts.values())}


def create_model(variant="5m", *, seed=0, config_values=None):
    """Initialize on CPU; no from_pretrained(), Hub access or downloaded checkpoint."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32-1.")
    try:
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError as exc:
        raise ImportError("Install the packages in tasks/03_train_gpt2/requirements.txt first.") from exc

    values = load_config(variant) if config_values is None else dict(config_values)
    config = GPT2Config(**values)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = GPT2LMHeadModel(config)
    expected = parameter_breakdown(values)["total"]
    actual = sum(parameter.numel() for parameter in model.parameters())
    if actual != expected:
        raise RuntimeError(f"GPT-2 implementation changed: expected {expected}, got {actual} weights.")
    if model.lm_head.weight is not model.transformer.wte.weight:
        raise RuntimeError("GPT-2 input and output embeddings must share weights.")
    return model


def architecture_table():
    return [
        {"variant": name, "layers": cfg["n_layer"], "width": cfg["n_embd"],
         "heads": cfg["n_head"], "mlp_width": cfg["n_inner"],
         "vocab_size": cfg["vocab_size"], "context_tokens": cfg["n_positions"],
         **parameter_breakdown(cfg)}
        for name in CONFIG_PATHS for cfg in [load_config(name)]
    ]
