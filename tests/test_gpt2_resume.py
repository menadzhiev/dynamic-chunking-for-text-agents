"""Exact continuation across an update cap, epoch boundaries and a cloud round trip."""
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file

from shared.experiment_tools import config, packaging, results
from shared.experiment_tools.platforms import local
from test_experiment_prompts import raw_dataset, builder_source

training = importlib.import_module('tasks.03_train_gpt2.src.training')
resuming = importlib.import_module('tasks.03_train_gpt2.src.resuming')


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 8)
        self.dropout = torch.nn.Dropout(.25)
        self.output = torch.nn.Linear(8, 16)

    def forward(self, input_ids, labels, **kwargs):
        logits = self.output(self.dropout(self.embedding(input_ids)))[:, :-1]
        return SimpleNamespace(loss=F.cross_entropy(logits.reshape(-1, 16),
                              labels[:, 1:].reshape(-1), ignore_index=-100))


class ResumeLoopTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        torch.manual_seed(8); self.base = TinyLM()
        self.rows = [dict(id=str(i), input_ids=[0]+[3+i%8]*n+[1],
            labels=[-100]+[3+i%8]*n+[1], source_bytes=n+1) for i,n in enumerate([1,4,2,3,1,5,3,1,2,4,2,1,3])]
        self.settings = dict(seed=42, device='cpu', epochs=2, batch_size=2,
            gradient_accumulation_steps=2, learning_rate=.001, weight_decay=.01,
            gradient_clip=1., log_every=100, lr_schedule='constant_with_warmup',
            warmup_steps=2, initial_validation=False)

    def fit(self, model, name, settings=None, state=None):
        path = self.root/(name+'.pt')
        history, summary = training.fit(model,self.rows,self.rows,output_dir=self.root/name,
            settings=self.settings if settings is None else settings, resume_state=state,
            on_save=lambda model,state,metrics:torch.save(state,path))
        return history,summary,resuming.read_state(path)

    def compare(self, full, resumed, left, right):
        for key,value in full.state_dict().items():
            self.assertTrue(torch.equal(value,resumed.state_dict()[key]),key)
        self.assertEqual([(r['step'],r['loss'],r['learning_rate']) for r in left],
                         [(r['step'],r['loss'],r['learning_rate']) for r in right])

    def test_partial_epoch_restores_dropout_optimizer_shuffle_and_partial_accumulation(self):
        full,partial=deepcopy(self.base),deepcopy(self.base)
        full_history,full_summary,_=self.fit(full,'full')
        _,short,state=self.fit(partial,'short',{**self.settings,'max_optimizer_steps':2})
        self.assertEqual(short['stop_reason'],'max_optimizer_steps')
        self.assertEqual(short['completed_epochs'],0)
        self.assertEqual(state['progress']['batch_index'],4)
        restored=TinyLM();restored.load_state_dict(partial.state_dict())
        history,summary,_=self.fit(restored,'resumed',state=state)
        self.compare(full,restored,full_history,history)
        for key in ('optimizer_steps','processed_tokens','processed_target_tokens','processed_source_bytes','epochs'):
            self.assertEqual(summary[key],full_summary[key])
        self.assertEqual(summary['optimizer_steps_this_run'],6)

    def test_can_extend_epoch_target_without_restarting_warmup(self):
        full,first=deepcopy(self.base),deepcopy(self.base)
        expected,_,_=self.fit(full,'full')
        _,one,state=self.fit(first,'one',{**self.settings,'epochs':1})
        self.assertEqual(one['completed_epochs'],1)
        self.assertEqual(state['progress']['batch_index'],0)
        self.assertIsNone(state['progress']['sample_order'])
        history,summary,_=self.fit(first,'two',state=state)
        self.compare(full,first,expected,history)
        self.assertEqual(summary['completed_epochs'],2)
        self.assertEqual(history[4]['learning_rate'],self.settings['learning_rate'])

    def test_budget_is_per_launch_and_invalid_resume_inputs_are_rejected(self):
        model=deepcopy(self.base)
        _,_,state=self.fit(model,'first',{**self.settings,'max_optimizer_steps':1})
        _,summary,_=self.fit(model,'second',{**self.settings,'max_optimizer_steps':1},state=state)
        self.assertEqual(summary['optimizer_steps'],2)
        self.assertEqual(summary['optimizer_steps_this_run'],1)
        with self.assertRaisesRegex(ValueError,'отличаются'):
            self.fit(model,'bad',{**self.settings,'learning_rate':.01},state=state)


class ResumeRoundTripTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve();self.archive=raw_dataset(self.root)
        self.exp_tmp=tempfile.TemporaryDirectory(prefix='test_resume_',dir=config.PROJECT_ROOT/'tasks/03_train_gpt2/experiments')
        self.addCleanup(self.exp_tmp.cleanup);self.exp=Path(self.exp_tmp.name)
        shutil.copytree(config.PROJECT_ROOT/'tasks/03_train_gpt2/templates/experiment',self.exp,dirs_exist_ok=True)
        doc=yaml.safe_load((self.exp/'experiment.yaml').read_text())
        doc['data']['archive']=str(self.archive)
        doc['model']['overrides']=dict(n_embd=16,n_head=2,n_inner=32,n_layer=1,vocab_size=512,n_positions=256,n_ctx=256)
        doc['training'].update(device='cpu',num_threads=1,batch_size=1,gradient_accumulation_steps=1,
            gradient_checkpointing=False,epochs=1,max_optimizer_steps=1,warmup_steps=1)
        (self.exp/'experiment.yaml').write_text(yaml.safe_dump(doc))
        (self.exp/'scripts/prompt.py').write_text(builder_source('RESUME'))
        self.addCleanup(lambda:config._active.set(None))

    def test_import_package_cloud_resume_and_uninterrupted_weights_match(self):
        cfg=config.load(self.exp);api=runpy.run_path(str(self.exp/'scripts/train.py'))
        data=api['prepare'](cfg)
        parent,summary=local.run(cfg,data)
        self.assertEqual(summary['optimizer_steps'],1)
        self.assertEqual(summary['completed_epochs'],0)
        self.assertTrue((parent.run_dir/'checkpoints/last/trainer_state.pt').is_file())
        results.verify(parent.run_dir,'gpt2','5m')
        export=results.export_run(parent.run_dir,self.exp/'imports')
        original=self.root/parent.run_dir.name;parent.run_dir.rename(original)
        original_manifest=(original/'manifest.json').read_bytes()
        doc=yaml.safe_load((self.exp/'experiment.yaml').read_text())
        doc['platform']='kaggle';doc['training'].update(resume_from='latest',max_optimizer_steps=None)
        (self.exp/'experiment.yaml').write_text(yaml.safe_dump(doc));cfg=config.load(self.exp)
        bundle,notebook=packaging.build(cfg)
        self.assertTrue((self.exp/'runs'/original.name).is_dir())
        import zipfile
        inputs=self.root/'input'
        with zipfile.ZipFile(bundle) as z:
            manifest=json.loads(z.read('manifest.json'))
            self.assertEqual(manifest['resume_payload']['run_id'],original.name)
            z.extractall(inputs)
        self.assertFalse(list(inputs.rglob('*.zip')))
        book=json.loads(notebook.read_text());bootstrap=''.join(book['cells'][1]['source'])
        bootstrap=bootstrap.replace('/kaggle/input',str(inputs)).replace('/kaggle/working',str(self.root/'working'))
        harness=self.root/'cloud.py'
        harness.write_text(bootstrap+'''
import subprocess
subprocess.run([sys.executable,str(EXPERIMENT_DIR/'scripts/train.py'),'--cloud',
                '--result-dir',str(WORK_DIR/'results')],check=True)
''')
        proc=subprocess.run([sys.executable,str(harness)],cwd=self.root,
            env=dict(os.environ,PYTHONPATH='',MPLBACKEND='Agg',MPLCONFIGDIR=str(self.root/'mpl'),USE_TF='0',USE_FLAX='0'),
            capture_output=True,text=True,timeout=90)
        self.assertEqual(proc.returncode,0,proc.stdout[-3000:]+proc.stderr[-4000:])
        cloud_exp=self.root/'working/cmc-test-assignment'/('bundle_'+manifest['bundle_id'][:16])/'code'/manifest['experiment_path']
        child=next(path.parent for path in cloud_exp.glob('runs/*/manifest.json') if path.parent.name!=original.name)
        child_manifest=results.verify(child,'gpt2','5m')
        self.assertEqual(child_manifest['resumed_from'],original.name)
        self.assertEqual(child_manifest['completed_epochs'],1)
        self.assertEqual(child_manifest['optimizer_steps'],3)
        self.assertTrue(list((self.root/'working/cmc-test-assignment/results').glob('results_*.zip')))
        self.assertEqual((original/'manifest.json').read_bytes(),original_manifest)
        self.assertEqual((child/'tokenizer/tokenizer.json').read_bytes(),(original/'tokenizer/tokenizer.json').read_bytes())
        # A separate fresh launch over the same examples must reach exactly these weights.
        doc['platform']='local';doc['training'].update(resume_from=None,max_optimizer_steps=None)
        (self.exp/'experiment.yaml').write_text(yaml.safe_dump(doc));reference_cfg=config.load(self.exp)
        reference,_=local.run(reference_cfg,api['prepare'](reference_cfg))
        expected=load_file(reference.run_dir/'checkpoints/final/model.safetensors')
        actual=load_file(child/'checkpoints/final/model.safetensors')
        for key in expected:self.assertTrue(torch.equal(expected[key],actual[key]),key)
        cfg['training']['batch_size']=2
        with self.assertRaisesRegex(ValueError,'Настройки оптимизатора'):
            resuming.resolve(cfg,data)
