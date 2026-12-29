"""Batching and autoregressive generation shared by both language models."""
import torch

def collate(rows):
    length = max(len(row["input_ids"]) for row in rows)
    inputs = torch.full((len(rows), length), 2, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    attention = torch.zeros_like(inputs)
    for index, row in enumerate(rows):
        count = len(row["input_ids"])
        inputs[index, :count] = torch.tensor(row["input_ids"])
        labels[index, :count] = torch.tensor(row["labels"])
        attention[index, :count] = 1
    return {"input_ids": inputs, "labels": labels, "attention_mask": attention}

def generate_reply(model, tokenizer, prompt, *, max_new_tokens=160):
    model.eval()
    ids = [0] + tokenizer.encode(prompt).ids
    limit = model.config.n_positions
    budget = min(max_new_tokens, limit - len(ids))
    if budget < 1:
        raise ValueError(f"Prompt has {len(ids)} tokens, context limit is {limit}.")
    device = next(model.parameters()).device
    inputs = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs),
            max_new_tokens=budget, do_sample=False, pad_token_id=2, eos_token_id=1,
            use_cache=True,
        )
    generated = output[0, len(ids):].tolist()
    return {"response": tokenizer.decode(generated, skip_special_tokens=True),
            "prompt_tokens": len(ids), "completion_tokens": len(generated),
            "generated_ids": generated, "eos_reached": bool(generated and generated[-1] == 1)}
