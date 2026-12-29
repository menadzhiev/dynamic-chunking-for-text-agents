"""Lossless UTF-8 bytes; no vocabulary fitting and no access to held-out data."""
import json
import re
from pathlib import Path
from types import SimpleNamespace


class ByteCodec:
    SPEC = {"schema": "cmc.utf8_bytes.v1", "byte_offset": 3,
            "bos_id": 0, "eos_id": 1, "pad_id": 2, "vocab_size": 259}

    def encode(self, text):
        raw = text.encode("utf-8")
        return SimpleNamespace(ids=[b + 3 for b in raw], tokens=[f"{b:02x}" for b in raw])

    def decode(self, ids, skip_special_tokens=True):
        if any(type(i) is not int or not 0 <= i < 259 for i in ids):
            raise ValueError("Invalid byte vocabulary ID.")
        if not skip_special_tokens and any(i < 3 for i in ids):
            return ''.join({0: '<BOS>', 1: '<EOS>', 2: '<PAD>'}.get(i, chr(i - 3)) for i in ids)
        return bytes(i - 3 for i in ids if i >= 3).decode("utf-8", errors="replace")

    def get_vocab_size(self):
        return 259

    def save(self, path):
        Path(path).write_text(json.dumps(self.SPEC, indent=2) + "\n")

    @classmethod
    def from_file(cls, path):
        if json.loads(Path(path).read_text()) != cls.SPEC:
            raise ValueError("Checkpoint byte encoding differs from this implementation.")
        return cls()


def encode_example(example, context):
    codec = ByteCodec()
    prefix = [0] + codec.encode(example['prompt']).ids
    target = codec.encode(example['completion']).ids + [1]
    # Weight only the action NAME, never XML tags, whitespace, EOS or prompt bytes.
    matches = list(re.finditer(r'<action>\s*([A-Z_]+)\s*</action>', example['completion']))
    if len(matches) != 1:
        raise ValueError(f"{example['id']}: exactly one action field is required.")
    start, end = matches[0].span(1)
    start = len(example['completion'][:start].encode('utf-8'))
    end = len(example['completion'][:end].encode('utf-8'))
    action_mask = [False] * (len(prefix) + len(target))
    action_mask[len(prefix)+start:len(prefix)+end] = [True] * (end-start)
    if len(prefix) + len(target) > context:
        raise ValueError(f"{example['id']}: {len(prefix) + len(target)} bytes exceed {context}; no truncation.")
    return {'id': example['id'], 'input_ids': prefix + target,
            'labels': [-100] * len(prefix) + target, 'prompt_tokens': len(prefix),
            'action_mask': action_mask,
            'target_tokens': len(target),
            'source_bytes': len(prefix) + len(target) - 2}
