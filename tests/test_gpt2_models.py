"""Verify actual compact GPT-2 sizes, random initialization and masked causal loss."""

import importlib
import json
import unittest
from unittest.mock import patch

models = importlib.import_module("tasks.03_train_gpt2.src.model")


class CompactGPT2Tests(unittest.TestCase):
    def test_configs_have_shared_tokenizer_context_and_budget(self):
        spec = json.loads((models.STAGE_ROOT / "src/tokenizer_spec.json").read_text())
        for variant, expected in (("5m", 6_043_648), ("10m", 11_176_192)):
            cfg = models.load_config(variant)
            self.assertEqual(models.parameter_breakdown(cfg)["total"], expected)
            self.assertEqual(cfg["vocab_size"], spec["vocab_size"])
            self.assertEqual(cfg["n_positions"], 6144)
            self.assertEqual(cfg["bos_token_id"], spec["special_tokens"]["<|bos|>"])
            self.assertEqual(cfg["eos_token_id"], spec["special_tokens"]["<|eos|>"])
            self.assertEqual(cfg["pad_token_id"], spec["special_tokens"]["<|pad|>"])

    def test_real_models_match_counts_and_use_no_downloads(self):
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            for variant in ("5m", "10m"):
                model = models.create_model(variant)
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 models.parameter_breakdown(models.load_config(variant))["total"])
                self.assertIs(model.lm_head.weight, model.transformer.wte.weight)
                self.assertEqual(model.device.type, "cpu")

    def test_seed_reproduces_initial_weights_and_preserves_cpu_rng(self):
        import torch

        before = torch.random.get_rng_state()
        first = models.create_model(seed=7)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        second = models.create_model(seed=7)
        third = models.create_model(seed=8)
        self.assertTrue(torch.equal(first.transformer.wte.weight, second.transformer.wte.weight))
        self.assertFalse(torch.equal(first.transformer.wte.weight, third.transformer.wte.weight))

    def test_masked_forward_backward_has_finite_loss_and_gradients(self):
        import torch

        model = models.create_model()
        model.eval()
        ids = torch.tensor([[0, 100, 101, 102, 103, 104, 1]])
        labels = ids.clone()
        labels[:, :3] = -100
        output = model(input_ids=ids, labels=labels, use_cache=False)
        self.assertEqual(tuple(output.logits.shape), (1, 7, 4096))
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        gradients = model.transformer.wte.weight.grad
        self.assertIsNotNone(gradients)
        self.assertTrue(torch.isfinite(gradients).all())
        self.assertGreater(float(gradients.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
