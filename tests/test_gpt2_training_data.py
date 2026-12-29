"""World splits and supervised-token boundaries must not leak labels or validation text."""

import copy
import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

training = importlib.import_module("tasks.03_train_gpt2.src.training")


class TrainingDataTests(unittest.TestCase):
    def examples(self):
        return [{"id": f"{world}_{task}_{gen}", "environment_seed": world, "task": task,
                 "prompt": "Goal: place a table. Inventory: wood=2.\nAnswer:\n",
                 "completion": "<reasoning>Enough wood.</reasoning><action>PLACE_TABLE</action>"}
                for world in range(200) for task in ("table", "wood") for gen in (0, 1)]

    def test_splits_group_every_task_and_generation_of_a_world(self):
        parts, worlds = training.split_worlds(self.examples())
        self.assertEqual(sum(len(v) for v in parts.values()), 800)
        self.assertFalse(set(worlds["train"]) & set(worlds["validation"]))
        self.assertFalse(set(worlds["train"]) & set(worlds["test"]))
        self.assertFalse(set(worlds["test"]) & set(worlds["validation"]))
        for name, rows in parts.items():
            self.assertEqual({e["environment_seed"] for e in rows}, set(worlds[name]))

    def test_encoding_masks_only_input_and_padding_and_keeps_eos_supervised(self):
        spec = {"vocab_size": 512, "min_frequency": 1, "add_prefix_space": False,
                "special_tokens": {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2, "<|unk|>": 3}}
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer = training.train_tokenizer(self.examples(), spec, Path(tmp) / "tokenizer")
            row = training.encode_example(self.examples()[0], tokenizer)
            prefix = row["prompt_tokens"]
            self.assertTrue(all(v == -100 for v in row["labels"][:prefix]))
            self.assertEqual(row["labels"][prefix:], row["input_ids"][prefix:])
            self.assertEqual(row["labels"][-1], 1)
            self.assertEqual(tokenizer.decode(row["input_ids"][1:-1]),
                             self.examples()[0]["prompt"] + self.examples()[0]["completion"])
            short = {**row, "input_ids": row["input_ids"][:-2], "labels": row["labels"][:-2]}
            batch = training.collate([row, short])
            self.assertTrue((batch["labels"][1, -2:] == -100).all())
            self.assertTrue((batch["attention_mask"][1, -2:] == 0).all())
            with self.assertRaisesRegex(ValueError, "no truncation"):
                training.encode_example(self.examples()[0], tokenizer, context=5)

    def test_accumulation_matches_a_larger_batch_with_uneven_answers_and_partial_group(self):
        import torch
        import torch.nn.functional as F

        class TinyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(16, 4)
                self.output = torch.nn.Linear(4, 16)

            def forward(self, input_ids, labels, **kwargs):
                logits = self.output(self.embedding(input_ids))[:, :-1]
                return SimpleNamespace(loss=F.cross_entropy(
                    logits.reshape(-1, 16), labels[:, 1:].reshape(-1), ignore_index=-100))

        first = TinyLM()
        second = copy.deepcopy(first)
        rows = [{"input_ids": [0] + [3] * n + [1],
                 "labels": [-100] + [3] * n + [1], "source_bytes": n + 1}
                for n in (1, 4, 2, 3, 1)]
        settings = {"seed": 42, "device": "cpu", "epochs": 1,
                    "batch_size": 2, "learning_rate": 1e-3,
                    "gradient_clip": 1.0, "log_every": 100}
        with tempfile.TemporaryDirectory() as tmp:
            _, direct = training.fit(first, rows, rows, output_dir=Path(tmp) / "direct",
                                     settings=settings)
            _, accumulated = training.fit(second, rows, rows, output_dir=Path(tmp) / "accumulated",
                                          settings={**settings, "batch_size": 1,
                                                    "gradient_accumulation_steps": 2})
        self.assertEqual(direct["optimizer_steps"], 3)
        self.assertEqual(accumulated["optimizer_steps"], 3)
        self.assertEqual(direct["processed_target_tokens"], accumulated["processed_target_tokens"])
        for actual, expected in zip(second.parameters(), first.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
