"""Train a byte-level BPE tokenizer on train examples only."""
from pathlib import Path
import hashlib
import re
from shared.experiment_tools.io import save_json
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

def train_tokenizer(train_examples, spec, output_dir):
    specials = list(spec["special_tokens"])
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=spec["add_prefix_space"])
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=spec["vocab_size"], min_frequency=spec["min_frequency"],
        special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(
        (e["prompt"] + e["completion"] for e in train_examples), trainer=trainer,
        length=len(train_examples),
    )
    for token, expected in spec["special_tokens"].items():
        if tokenizer.token_to_id(token) != expected:
            raise ValueError("Tokenizer special IDs do not match the model config.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    tokenizer.save(str(output_dir / "tokenizer.json"))
    save_json(output_dir / "training_manifest.json", {
        "spec": spec, "actual_vocab_size": tokenizer.get_vocab_size(),
        "train_example_ids_sha256": hashlib.sha256(
            "\n".join(e["id"] for e in train_examples).encode()).hexdigest(),
        "train_worlds": sorted({e["environment_seed"] for e in train_examples}),
    })
    return tokenizer

def encode_example(example, tokenizer, context=2048, *, section_loss=False):
    prefix = [0] + tokenizer.encode(example["prompt"]).ids
    encoded = tokenizer.encode(example["completion"])
    target = encoded.ids + [1]
    if len(prefix) + len(target) > context:
        raise ValueError(f"{example['id']}: {len(prefix) + len(target)} tokens exceed {context}; no truncation.")
    row = {"id": example["id"], "input_ids": prefix + target,
            "labels": [-100] * len(prefix) + target, "prompt_tokens": len(prefix),
            "target_tokens": len(target), "source_bytes": len(
                (example["prompt"] + example["completion"]).encode("utf-8"))}
    if section_loss:
        matches = list(re.finditer(r'<action>\s*([A-Z_]+)\s*</action>', example['completion']))
        if len(matches) != 1:
            raise ValueError('Exactly one action name is required: '+example['id'])
        start, end = matches[0].span(1)
        mask = [a < end and b > start for a,b in encoded.offsets]
        if not any(mask) or any(selected and not (start <= a and b <= end)
                               for selected,(a,b) in zip(mask,encoded.offsets)):
            raise ValueError('Action token crosses a section boundary: '+example['id'])
        row['action_mask'] = [False]*len(prefix) + mask + [False]
    return row
