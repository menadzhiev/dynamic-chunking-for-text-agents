"""H-Net backend correctness, fixed byte data and portable notebook integration."""
from copy import deepcopy
import hashlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

model_code = importlib.import_module('tasks.04_train_hnet.src.model')
codec_code = importlib.import_module('tasks.04_train_hnet.src.byte_codec')
workflow = importlib.import_module('tasks.04_train_hnet.src.workflow')
evaluation = importlib.import_module('tasks.04_train_hnet.src.evaluation')
backend = importlib.import_module('tasks.04_train_hnet.src.portable')


def tiny_config():
    c = model_code.load_config()
    c.update(arch_layout=['m1', ['T1'], 'm1'], d_model=[32, 64],
             d_intermediate=[0, 128], n_positions=512)
    c['attn_cfg'] = dict(num_heads=[1, 2], rotary_emb_dim=[32, 32], window_size=[-1, -1])
    c['ssm_cfg'] = dict(d_conv=4, expand=2, d_state=4, chunk_size=16)
    return c


def corpus(root):
    root.mkdir()
    worlds = dict(train=[11], validation=[12], test=[13])
    files, sources = {}, []
    for split, seeds in worlds.items():
        rows = []
        for i in range(2 if split == 'train' else 1):
            row = dict(id=f'{split}_{i}', task='place_table', environment_seed=seeds[0],
                generation_seed=i, decision_index=1, prompt=f'wood={i}; choose action.\n',
                completion='<reasoning>Need wood.</reasoning><action>DO</action>')
            rows.append(row)
            sources.append(dict(path=f'{split}_{i}.json', model='fixture', review_status='pending',
                examples=1, training_format=dict(prompt=workflow.prompts.AGENT_FORMAT, history_steps=5,
                                               loss_on='completion', target='reasoning_then_action')))
        workflow.storage.write_rows(root / f'{split}.jsonl', rows)
    workflow.storage.save_json(root / 'sources.json', sources)
    for p in root.iterdir():
        files[p.name] = workflow.storage.sha256(p)
    m = dict(schema=workflow.portable.SCHEMA, dataset_id='hnet-fixture', files=files,
        trajectories=len(sources), example_counts=dict(train=2, validation=1, test=1), world_split=worlds,
        input_format=workflow.prompts.AGENT_FORMAT,
        input_builder_sha256=workflow.storage.sha256(workflow.prompts.builder_path(workflow.prompts.AGENT_FORMAT)),
        split_settings=dict(split_seed=42, validation_fraction=.1, test_fraction=.2))
    workflow.storage.save_json(root / workflow.portable.MANIFEST, m)
    return m


class HNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_utf8_roundtrip_and_completion_only_mask(self):
        codec = codec_code.ByteCodec()
        text = 'Верстак 🪵\x00\n'
        self.assertEqual(codec.decode(codec.encode(text).ids), text)
        e = dict(id='one', prompt=text, completion='<action>DO</action>')
        row = codec_code.encode_example(e, 512)
        self.assertEqual(row['labels'][:row['prompt_tokens']], [-100] * row['prompt_tokens'])
        self.assertEqual(codec.decode(row['labels'][row['prompt_tokens']:]), e['completion'])
        self.assertEqual(row['input_ids'][0], 0)
        self.assertEqual(row['input_ids'][-1], 1)
        with self.assertRaisesRegex(ValueError, 'no truncation'):
            codec_code.encode_example(e, 5)

    def test_mamba_parallel_scan_matches_stateful_steps(self):
        torch.manual_seed(5)
        m = backend.Mamba2(32, d_state=4, chunk_size=16).eval()
        x = torch.randn(1, 37, 32)
        with torch.inference_mode():
            cache = m.allocate_cache(1)
            full = m(x)
            stepped = torch.cat([m.step(x[:, i:i + 1], cache) for i in range(x.shape[1])], dim=1)
        torch.testing.assert_close(full, stepped, atol=3e-5, rtol=3e-5)

    def test_causality_and_right_padding(self):
        m = model_code.create_model(config=tiny_config()).eval()
        torch.manual_seed(9)
        x = torch.randint(3, 259, (2, 39))
        mask = torch.ones_like(x)
        mask[1, 23:] = 0
        x[1, 23:] = 2
        with torch.inference_mode():
            full = m(x, attention_mask=mask).logits
            short = m(x[:1, :21]).logits
            alone = m(x[1:2, :23]).logits
        torch.testing.assert_close(full[:1, :21], short, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(full[1:2, :23], alone, atol=3e-5, rtol=3e-5)

    def test_router_and_mamba_receive_finite_gradients(self):
        m = model_code.create_model(config=tiny_config())
        m.gradient_checkpointing_enable()
        x = torch.randint(3, 259, (1, 51))
        labels = x.clone()
        labels[:, :40] = -100
        out = m(x, labels=labels)
        (out.loss + .03 * out.ratio_loss).backward()
        self.assertTrue(torch.isfinite(out.loss))
        route = m.backbone.routing_module.q_proj_layer.weight.grad
        self.assertGreater(float(route.abs().sum()), 0)
        for p in m.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(int(out.selected_chunks), 0)
        self.assertLessEqual(int(out.selected_chunks), x.numel())

    def test_cached_generation_matches_full_recomputation(self):
        m = model_code.create_model(config=tiny_config()).eval()
        for seed in [3, 12]:
            torch.manual_seed(seed)
            x = torch.randint(3, 259, (1, 43))
            with torch.inference_mode():
                cached = m.generate(x, max_new_tokens=9)
                naive = x
                for _ in range(9):
                    token = m(naive).logits[:, -1:].argmax(-1)
                    naive = torch.cat((naive, token), dim=1)
                    if token.item() == 1:
                        break
            self.assertTrue(torch.equal(cached, naive))

    def test_default_model_parameter_budget(self):
        m = model_code.create_model()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 5780656)
        self.assertIsNot(m.embeddings.weight, m.lm_head.weight)





    def test_export_fit_checkpoint_reload_offline_and_world_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = corpus(root / 'data')
            settings = {**workflow.DEFAULT_SETTINGS, **manifest['split_settings'], 'device': 'cpu', 'batch_size': 1,
                        'gradient_accumulation_steps': 3}
            session = workflow.prepare(settings, root / 'data', stage_root=root / 'runs', config=tiny_config())
            workflow.encode(session)
            for split in manifest['world_split']:
                self.assertEqual((session.run_dir / f'data/{split}.jsonl').read_bytes(),
                                 (root / f'data/{split}.jsonl').read_bytes())
            history, summary = workflow.train(session)
            self.assertEqual(summary['optimizer_steps'], 1)  # Partial final accumulation group.
            self.assertEqual(summary['epochs'][0]['epoch'], 1)
            with self.assertRaisesRegex(ValueError, 'fresh run'):
                workflow.train(session)
            loaded = model_code.HNetLM.from_pretrained(session.run_dir / 'checkpoints/best').eval()
            self.assertEqual(loaded.config.implementation, session.model_config['implementation'])
            self.assertEqual(codec_code.ByteCodec.from_file(session.run_dir / 'checkpoints/best/byte_codec.json').SPEC,
                             codec_code.ByteCodec.SPEC)
            e_settings = dict(training_run=str(session.run_dir), checkpoint='best', device='cpu',
                batch_size=1, num_threads=2, max_new_tokens=4, examples_per_task=1,
                tasks=['place_table'], world_seeds=None, world_limit=3)
            new_run = workflow.storage.new_run
            with patch.object(workflow.storage, 'new_run', side_effect=lambda phase, cfg:
                              new_run(phase, cfg, stage_root=root / 'runs')), patch.object(
                    workflow.storage, 'sha256', side_effect=lambda path: 'changed reporting code'
                    if str(path) == str(workflow.storage.STAGE_ROOT / 'src/evaluation.py')
                    else hashlib.sha256(Path(path).read_bytes()).hexdigest()):
                e = evaluation.prepare(e_settings)
            self.assertEqual(e.world_seeds, [13])
            with patch.object(workflow.storage, 'new_run', side_effect=lambda phase, cfg:
                              new_run(phase, cfg, stage_root=root / 'runs')):
                train_eval = evaluation.prepare(dict(e_settings, evaluation_split='train', offline_scope='selected'))
            self.assertEqual(train_eval.world_seeds, [11])
            self.assertEqual(len(train_eval.test_examples), 2)
            self.assertTrue(all(r['environment_seed'] == 11 for r in train_eval.test_examples))
            self.assertIsNone(train_eval.model)
            metrics, predictions = evaluation.offline(e)
            self.assertEqual(metrics[0]['examples'], 1)
            self.assertGreater(metrics[0]['dynamic_chunks'], 0)
            for forbidden in [11, 12]:
                with self.assertRaisesRegex(ValueError, 'cannot use'):
                    evaluation.base.select_worlds(manifest, dict(world_seeds=[forbidden]))
            # Changed checkpoint is detected before loading executable model code.
            (session.run_dir / 'checkpoints/best/byte_codec.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Контрольная сумма'):
                evaluation.prepare(e_settings)



if __name__ == '__main__':
    unittest.main()
