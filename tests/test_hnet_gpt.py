"""Hybrid causality/cache parity, trainable routing, checkpoint and experiment lifecycle."""
from contextlib import redirect_stdout
from copy import deepcopy
import importlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch
import yaml

from shared.experiment_tools import config, datasets, evaluation, packaging, results
from shared.experiment_tools.platforms import local

model_code = importlib.import_module('tasks.05_train_hnet_gpt.src.model')
codec = importlib.import_module('tasks.05_train_hnet_gpt.src.byte_codec')
training = importlib.import_module('tasks.05_train_hnet_gpt.src.training')
workflow = importlib.import_module('tasks.05_train_hnet_gpt.src.workflow')
resuming = importlib.import_module('tasks.05_train_hnet_gpt.src.resuming')


def tiny():
    cfg = model_code.load_config()
    cfg.update(arch_layout=['m1', ['G1'], 'm1'], d_model=[32, 64],
               d_intermediate=[0, 128], n_positions=512)
    cfg['ssm_cfg'].update(d_state=4, chunk_size=16)
    cfg['attn_cfg'].update(num_heads=[1, 2], rotary_emb_dim=[32, 32], window_size=[-1, -1])
    return cfg


class HybridArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_default_variants_are_native_gpt2_and_within_budget(self):
        from transformers import GPT2Model
        with patch('socket.socket.connect', side_effect=AssertionError('No network')):
            for variant, count, layers in [('5m', 5260720, 2), ('10m', 9999280, 8)]:
                with self.subTest(variant=variant):
                    model = model_code.create_model(config=model_code.load_config(variant))
                    self.assertIsInstance(model.chunk_network.transformer, GPT2Model)
                    self.assertIsNone(model.chunk_network.transformer.wte)
                    self.assertEqual(len(model.chunk_network.transformer.h), layers)
                    self.assertEqual(model_code.parameter_breakdown(model)['total'], count)
                    self.assertLessEqual(count, 10_000_000)
                    self.assertFalse(any('Wqkv' in name for name in model.state_dict()))
                    model.eval()
                    ids = torch.tensor([[0, 70, 80, 90, 1]])
                    with torch.no_grad():
                        self.assertEqual(model(ids).logits.shape, (1, 5, 259))

    def test_prefix_logits_causal_padding_invariant_and_all_components_receive_gradients(self):
        model = model_code.create_model(config=tiny()).eval()
        torch.manual_seed(4)
        ids = torch.randint(3, 259, (1, 37)); changed = ids.clone(); changed[:, 19:] = 100
        a, b = model(ids), model(changed)
        torch.testing.assert_close(a.logits[:, :19], b.logits[:, :19], atol=2e-6, rtol=2e-5)
        padded = torch.cat((ids, torch.full((1, 7), 2)), 1)
        mask = padded != 2
        torch.testing.assert_close(a.logits, model(padded, attention_mask=mask).logits[:, :37], atol=2e-6, rtol=2e-5)
        both = torch.cat((padded, torch.randint(3, 259, padded.shape)), dim=0)
        masks = torch.cat((mask, torch.ones_like(mask)), dim=0)
        torch.testing.assert_close(a.logits, model(both, attention_mask=masks).logits[:1, :37], atol=2e-6, rtol=2e-5)
        row = codec.encode_example(dict(id='unicode', prompt='Дерево 🪵',
            completion='<reasoning>Get wood.</reasoning><action>DO</action>'), 512)
        ids = torch.tensor([row['input_ids']]); labels = torch.tensor([row['labels']])
        model.train(); model.gradient_checkpointing_enable()
        output = model(ids, labels=labels)
        (output.loss + .03 * output.ratio_loss).backward()
        for name in ('embeddings.weight', 'backbone.encoder.layers.0.mixer.in_proj.weight',
                     'backbone.routing_module.q_proj_layer.weight',
                     'backbone.main_network.main_network.transformer.h.0.attn.c_attn.weight',
                     'backbone.decoder.layers.0.mixer.in_proj.weight', 'lm_head.weight'):
            grad = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(float(grad.abs().sum()), 0, name)
        self.assertEqual(codec.ByteCodec().decode([i for i,m in zip(row['input_ids'],row['action_mask']) if m]), 'DO')
        self.assertTrue(all(i == -100 for i in row['labels'][:row['prompt_tokens']]))

    def test_full_and_cached_hierarchy_match_with_sparse_and_dense_boundaries(self):
        model = model_code.create_model(config=tiny()).eval()
        torch.manual_seed(6)
        ids = torch.randint(3, 259, (1, 41))
        with torch.inference_mode():
            for dense in (False, True):
                with self.subTest(dense=dense):
                    if dense:
                        # Zero cosine similarity gives tie=non-boundary; opposite projections
                        # produce dense boundaries for a repeated byte after the first one.
                        router = model.backbone.routing_module
                        router.q_proj_layer.weight.copy_(torch.eye(32))
                        router.k_proj_layer.weight.copy_(-torch.eye(32))
                        sample = torch.full_like(ids, 90)
                    else:
                        sample = ids
                    embeddings = model.embeddings(sample)
                    full, routes = model.backbone(embeddings, mask=torch.ones_like(sample, dtype=torch.bool))
                    cache = model.backbone.allocate_inference_cache(1, 512)
                    first, _ = model.backbone(embeddings[:, :7], mask=torch.ones_like(sample[:, :7], dtype=torch.bool), inference_params=cache)
                    pieces = [first]
                    for i in range(7, sample.shape[1]):
                        out, _ = model.backbone.step(embeddings[:, i:i+1], cache)
                        pieces.append(out)
                    torch.testing.assert_close(full, torch.cat(pieces, 1), atol=3e-5, rtol=3e-4)
                    self.assertEqual(cache.main_network_state.main_network_state.seqlen_offset,
                                     int(routes[0].boundary_mask.sum()))
                    generated = model.generate(sample[:, :7], max_new_tokens=5)
                    expected = sample[:, :7]
                    for i in range(5):
                        nxt = model(expected).logits[:, -1].argmax(-1)[:, None]
                        expected = torch.cat((expected, nxt), dim=1)
                        if nxt.item() == 1:
                            break
                    self.assertTrue(torch.equal(generated, expected))

    def test_checkpoint_is_exact_self_describing_and_rejects_cross_model_or_corruption(self):
        base = importlib.import_module('tasks.04_train_hnet.src.model')
        model = model_code.create_model(config=tiny()).eval()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/'model'; model.save_pretrained(directory)
            with patch.object(model_code, 'load_config', side_effect=AssertionError('No templates')):
                loaded = model_code.HNetGPTLM.from_pretrained(directory).eval()
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[name]), name)
            with self.assertRaises(ValueError):
                base.HNetLM.from_pretrained(directory)
            values = json.loads((directory/'config.json').read_text()); values['gpt2']['attn_pdrop'] = .2
            (directory/'config.json').write_text(json.dumps(values))
            with self.assertRaisesRegex(ValueError, 'Архитектура'):
                model_code.HNetGPTLM.from_pretrained(directory)
            other = Path(tmp)/'weights'; model.save_pretrained(other)
            with (other/'model.pt').open('ab') as f:
                f.write(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'повреждены'):
                model_code.HNetGPTLM.from_pretrained(other)
        invalid = tiny(); invalid['arch_layout'][1] = ['T1']
        with self.assertRaises(ValueError): model_code.create_model(config=invalid)
        with self.assertRaisesRegex(ValueError, 'context'):
            model(torch.zeros((1, 513), dtype=torch.long))

    def test_optimizer_resume_preserves_dropout_rng_and_matches_uninterrupted(self):
        rows = [codec.encode_example(dict(id=str(i), prompt=f'wood={i}',
            completion='<reasoning>Get wood.</reasoning><action>DO</action>'), 512) for i in range(3)]
        settings = {**workflow.DEFAULT_SETTINGS, 'device':'cpu', 'num_threads':1, 'epochs':2,
            'batch_size':1, 'gradient_accumulation_steps':2, 'lr_schedule':'constant_with_warmup',
            'warmup_steps':1, 'loss':dict(mode='weighted_sections', action_weight=.5)}
        full = model_code.create_model(config=tiny()); partial = deepcopy(full)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            training.fit(full, rows, rows, output_dir=root/'full', settings=settings)
            training.fit(partial, rows, rows, output_dir=root/'partial',
                settings={**settings, 'max_optimizer_steps':1},
                on_save=lambda model,state,metrics: torch.save(state, root/'state.pt'))
            state = resuming.read_state(root/'state.pt')
            resumed = model_code.create_model(config=tiny()); resumed.load_state_dict(partial.state_dict())
            training.fit(resumed, rows, rows, output_dir=root/'resumed', settings=settings, resume_state=state)
            for name, value in full.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.state_dict()[name]), name)


class HybridExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        config._active.set(None)
        self.addCleanup(lambda: config._active.set(None))

    def test_local_workflow_import_and_evaluation_recover_hybrid_identity(self):
        from test_experiment_layout import dataset
        stage = config.PROJECT_ROOT/'tasks/05_train_hnet_gpt'
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(prefix='test_hybrid_',dir=stage/'experiments') as expdir:
            archive = dataset(Path(tmp)); exp = Path(expdir)
            shutil.copytree(stage/'templates/experiment', exp, dirs_exist_ok=True)
            doc = yaml.safe_load((exp/'experiment.yaml').read_text()); doc.pop('prompt')
            doc['data']['archive'] = str(archive); doc['model']['overrides'] = tiny()
            doc['training'].update(device='cpu', num_threads=1)
            doc['evaluation'].update(device='cpu', max_new_tokens=4, evaluation_split='train',offline_scope='all',world_limit=1)
            (exp/'experiment.yaml').write_text(yaml.safe_dump(doc)); cfg = config.load(exp)
            with redirect_stdout(io.StringIO()):
                data = datasets.prepare(cfg); session, summary = local.run(cfg, data)
                cfg['evaluation']['training_run'] = str(session.run_dir)
                checked = evaluation.prepare(cfg); metrics, predictions = evaluation.offline(cfg,checked)
            self.assertEqual(summary['optimizer_steps'],1)
            self.assertEqual(json.loads((session.run_dir/'manifest.json').read_text())['model_family'],'hnet_gpt')
            self.assertEqual(checked.model.config.model_type, 'hnet_gpt')
            self.assertEqual(metrics[0]['loss_unit'],'byte_or_eos')
            self.assertEqual(metrics[0]['examples'],2)
            exported = results.export_run(session.run_dir, exp/'imports')
            self.assertEqual(results.import_archive(exported,'hnet_gpt','5m'),session.run_dir)
            self.assertTrue(any(p.startswith('tasks/04_train_hnet/src/portable')
                for p in json.loads((session.run_dir/'manifest.json').read_text())['source_code']))
            # Source drift in the new GPT-2 adapter is protected during evaluation.
            self.assertTrue(results.inference_source('tasks/05_train_hnet_gpt/src/gpt2_backbone.py','hnet_gpt'))
            self.assertTrue(results.inference_source('tasks/04_train_hnet/src/model.py','hnet_gpt'))

    def test_cloud_bundle_contains_dependencies_and_imports_in_isolation(self):
        from test_experiment_layout import dataset
        stage = config.PROJECT_ROOT/'tasks/05_train_hnet_gpt'
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(prefix='test_hybrid_bundle_',dir=stage/'experiments') as expdir:
            root = Path(tmp); exp = Path(expdir)
            shutil.copytree(stage/'templates/experiment',exp,dirs_exist_ok=True)
            doc = yaml.safe_load((exp/'experiment.yaml').read_text()); doc.pop('prompt')
            doc['data']['archive'] = str(dataset(root));doc['model']['overrides'] = tiny()
            doc['platform'] = 'kaggle'; (exp/'experiment.yaml').write_text(yaml.safe_dump(doc))
            cfg = config.load(exp); archive, notebook = packaging.build(cfg)
            with zipfile.ZipFile(archive) as z:
                m = json.loads(z.read('manifest.json'))
                self.assertEqual(m['implementation'],'hnet_gpt_portable')
                self.assertIn('code/tasks/04_train_hnet/src/portable/_hierarchy.py',z.namelist())
                self.assertIn('code/tasks/05_train_hnet_gpt/src/gpt2_backbone.py',z.namelist())
                self.assertFalse(any('/tokens/' in p or '/runs/' in p or p.endswith('.pt') for p in z.namelist()))
            bootstrap = ''.join(json.loads(notebook.read_text())['cells'][1]['source'])
            bootstrap = bootstrap.replace('BUNDLE_PATH = ""', f'BUNDLE_PATH = {str(archive)!r}')
            bootstrap = bootstrap.replace('Path("/kaggle/working/cmc-test-assignment")', f'Path({str(root/"cloud")!r})')
            code = bootstrap + '''
import importlib, runpy, torch
from shared.experiment_tools import datasets
api = runpy.run_path(str(EXPERIMENT_DIR/'scripts/train.py'))
cfg = api['settings'](); data = api['prepare'](cfg)
torch.set_num_threads(1)
module = importlib.import_module('tasks.05_train_hnet_gpt.src.model')
model = module.create_model(config=cfg['model_config']).eval()
with torch.inference_mode():
    result = model(torch.tensor([[0,80,90]]))
assert result.logits.shape == (1,3,259)
assert data['manifest']['example_counts']['train'] == 2
print('HYBRID_BUNDLE_OK')
'''
            result = subprocess.run([sys.executable,'-c',code],cwd=root,
                env={**os.environ,'PYTHONPATH':''},capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout[-1000:]+result.stderr[-3000:])
            self.assertIn('HYBRID_BUNDLE_OK',result.stdout)


if __name__ == '__main__': unittest.main()
