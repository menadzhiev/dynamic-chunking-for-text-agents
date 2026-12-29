"""Weighted causal byte loss, exact H-Net continuation and single-stream cloud output."""
from copy import deepcopy
from contextlib import redirect_stdout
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
import zipfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import yaml
from shared.experiment_tools import section_loss, config, datasets, packaging, results
from shared.experiment_tools.platforms import local, cloud
from test_hnet import tiny_config
from test_experiment_prompts import raw_dataset, builder_source

model_code = importlib.import_module('tasks.04_train_hnet.src.model')
codec = importlib.import_module('tasks.04_train_hnet.src.byte_codec')
training = importlib.import_module('tasks.04_train_hnet.src.training')
workflow = importlib.import_module('tasks.04_train_hnet.src.workflow')
resuming = importlib.import_module('tasks.04_train_hnet.src.resuming')


class SectionLossTests(unittest.TestCase):
    def test_exact_separate_normalization_shift_and_prompt_padding_mask(self):
        torch.manual_seed(7)
        logits=torch.randn(1,8,5,requires_grad=True)
        labels=torch.tensor([[-100,-100,0,1,2,3,-100,-100]])
        mask=torch.tensor([[False,False,False,False,True,True,False,False]])
        part=section_loss.parts(logits,labels,mask)
        ce=F.cross_entropy(logits[:,:-1].reshape(-1,5),labels[:,1:].reshape(-1),ignore_index=-100,reduction='none')
        torch.testing.assert_close(part['reasoning_sum'],ce[1:3].sum())
        torch.testing.assert_close(part['action_sum'],ce[3:5].sum())
        self.assertEqual((part['reasoning_tokens'],part['action_tokens']),(2,2))
        weighted=.5*part['reasoning_sum']/2+.5*part['action_sum']/2
        weighted.backward()
        self.assertEqual(float(logits.grad[0,0].abs().sum()),0.)
        self.assertEqual(float(logits.grad[0,5:].abs().sum()),0.)

    def test_utf8_action_name_only_and_legacy_token_mean(self):
        e=dict(id='unicode',prompt='Карта 🪵',completion='<reasoning>Нужна древесина.</reasoning>\n<action>  LEFT  </action>')
        row=codec.encode_example(e,512)
        selected=[i for i,m in zip(row['input_ids'],row['action_mask']) if m]
        self.assertEqual(codec.ByteCodec().decode(selected),'LEFT')
        self.assertFalse(any(row['action_mask'][:row['prompt_tokens']]))
        self.assertFalse(row['action_mask'][-1])
        sums=dict(reasoning_sum=90.,reasoning_tokens=90,action_sum=20.,action_tokens=2)
        metrics=section_loss.metrics(sums,section_loss.validate(dict(mode='weighted_sections',action_weight=.5)),2.,.03)
        self.assertEqual(metrics['weighted_loss'],5.5)
        self.assertAlmostEqual(metrics['objective'],5.56)
        self.assertAlmostEqual(section_loss.metrics(sums,section_loss.validate(),2.,.03)['loss'],110/92)
        for alpha in [-1,0,1,float('nan')]:
            with self.assertRaises(ValueError):section_loss.validate(dict(action_weight=alpha))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.settings={**workflow.DEFAULT_SETTINGS, 'device':'cpu','epochs':2,'batch_size':1,
            'gradient_accumulation_steps':2,'lr_schedule':'constant_with_warmup','warmup_steps':1,
            'max_optimizer_steps':None,'resume_from':None,'loss':dict(mode='weighted_sections',action_weight=.5)}
        self.rows=[codec.encode_example(dict(id=str(i),prompt='wood='+str(i)+'; ',
            completion='<reasoning>Get wood.</reasoning><action>DO</action>'),512) for i in range(5)]

    def fit(self,model,name,settings=None,state=None):
        path=self.root/(name+'.pt')
        history,summary=training.fit(model,self.rows,self.rows,output_dir=self.root/name,
            settings=settings or self.settings,resume_state=state,
            on_save=lambda model,state,metrics:torch.save(state,path))
        return history,summary,resuming.read_state(path)

    def test_partial_epoch_and_extended_epoch_target_match_uninterrupted_weights(self):
        full=model_code.create_model(config=tiny_config());first=deepcopy(full)
        expected,summary,_=self.fit(full,'full')
        _,short,state=self.fit(first,'short',{**self.settings,'epochs':1,'max_optimizer_steps':2})
        self.assertEqual(short['completed_epochs'],0)
        self.assertEqual(state['progress']['batch_index'],4)
        resumed=model_code.create_model(config=tiny_config());resumed.load_state_dict(first.state_dict())
        actual,continued,_=self.fit(resumed,'continued',state=state)
        for key,value in full.state_dict().items():self.assertTrue(torch.equal(value,resumed.state_dict()[key]),key)
        self.assertEqual([(r['step'],r['loss'],r['action_loss']) for r in expected],
                         [(r['step'],r['loss'],r['action_loss']) for r in actual])
        self.assertEqual(continued['epochs'],summary['epochs'])
        self.assertEqual(continued['completed_epochs'],2)
        with self.assertRaisesRegex(ValueError,'отличаются'):
            self.fit(resumed,'bad',{**self.settings,'loss':dict(mode='weighted_sections',action_weight=.8)},state)

    def test_completed_epoch_can_extend_without_repeating_warmup(self):
        full=model_code.create_model(config=tiny_config());first=deepcopy(full)
        expected,_,_=self.fit(full,'full2')
        _,one,state=self.fit(first,'one',{**self.settings,'epochs':1})
        self.assertEqual(one['completed_epochs'],1)
        self.assertIsNone(state['progress']['sample_order'])
        actual,_,_=self.fit(first,'two',state=state)
        for key,value in full.state_dict().items():self.assertTrue(torch.equal(value,first.state_dict()[key]),key)
        self.assertEqual([r['learning_rate'] for r in actual],[r['learning_rate'] for r in expected])

    def test_accumulation_normalizes_sections_over_whole_update(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding=torch.nn.Embedding(259,8)
                self.head=torch.nn.Linear(8,259)
                self.config=SimpleNamespace(ratio_loss_weight=0.)
            def forward(self,input_ids,attention_mask):
                logits=self.head(self.embedding(input_ids))
                return SimpleNamespace(logits=logits,ratio_loss=logits.sum()*0,
                    selected_chunks=attention_mask.sum(),input_symbols=attention_mask.sum())
        torch.manual_seed(9);large=Tiny();micro=deepcopy(large)
        rows=[codec.encode_example(dict(id=str(i),prompt='P',
            completion=f'<reasoning>{reason}</reasoning><action>{action}</action>'),512)
            for i,(reason,action) in enumerate([('A','DO'),('Longer reasoning','LEFT'),('Факт','UP')])]
        base={**self.settings,'epochs':1,'gradient_clip':100.,'gradient_accumulation_steps':1,'batch_size':3}
        one,summary=training.fit(large,rows,rows,output_dir=self.root/'batch',settings=base)
        many,other=training.fit(micro,rows,rows,output_dir=self.root/'micro',
            settings={**base,'batch_size':1,'gradient_accumulation_steps':3})
        for key,value in large.state_dict().items():torch.testing.assert_close(value,micro.state_dict()[key],atol=5e-7,rtol=5e-7)
        self.assertAlmostEqual(one[0]['weighted_loss'],many[0]['weighted_loss'],places=5)


class CloudLogTests(unittest.TestCase):
    def test_stdout_and_stderr_are_forwarded_once_and_real_repeats_remain(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/'train.py'
            script.write_text("import sys\nprint('step 1',flush=True)\nprint('warning',file=sys.stderr,flush=True)\nprint('step 1',flush=True)\n")
            output=io.StringIO()
            with redirect_stdout(output):cloud.train(sys.executable,script,Path(tmp))
            self.assertEqual(output.getvalue().splitlines(),['step 1','warning','step 1'])
            script.write_text("import sys\nprint('failed',flush=True)\nsys.exit(3)\n")
            with redirect_stdout(io.StringIO()),self.assertRaises(subprocess.CalledProcessError) as caught:
                cloud.train(sys.executable,script,Path(tmp))
            self.assertEqual(caught.exception.returncode,3)


class ResumePackageTests(unittest.TestCase):
    def test_hnet_cloud_bundle_restores_parent_and_continues_identical_final_weights(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(prefix='test_hnet_resume_',
                dir=config.PROJECT_ROOT/'tasks/04_train_hnet/experiments') as exptmp:
            root=Path(tmp);exp=Path(exptmp)
            self.addCleanup(lambda:config._active.set(None))
            archive=raw_dataset(root)
            shutil.copytree(config.PROJECT_ROOT/'tasks/04_train_hnet/templates/experiment',exp,dirs_exist_ok=True)
            (exp/'scripts/prompt.py').write_text(builder_source('HNET'))
            doc=yaml.safe_load((exp/'experiment.yaml').read_text())
            doc.update(platform='local');doc['data'].update(archive=str(archive),target_format='cmc.original_reasoning.v1')
            doc['model']['overrides']=tiny_config()
            doc['training'].update(device='cpu',num_threads=1,epochs=1,max_optimizer_steps=1,
                gradient_accumulation_steps=2,lr_schedule='constant_with_warmup',warmup_steps=1,
                loss=dict(mode='weighted_sections',action_weight=.5))
            path=exp/'experiment.yaml';path.write_text(yaml.safe_dump(doc))
            cfg=config.load(exp);data=datasets.prepare(cfg);session,_=local.run(cfg,data)
            original=session.run_dir
            self.assertTrue((original/'checkpoints/last/trainer_state.pt').is_file())
            doc['platform']='kaggle';doc['training'].update(epochs=2,resume_from='latest',max_optimizer_steps=None)
            path.write_text(yaml.safe_dump(doc));cfg=config.load(exp)
            bundle,notebook=packaging.build(cfg)
            with zipfile.ZipFile(bundle) as z:
                manifest=json.loads(z.read('manifest.json'))
                self.assertEqual(manifest['resume_payload']['run_id'],original.name)
                z.extractall(root/'input')
            bootstrap=''.join(json.loads(notebook.read_text())['cells'][1]['source'])
            bootstrap=bootstrap.replace('Path("/kaggle/input")',f'Path({str(root/"input")!r})')
            bootstrap=bootstrap.replace('Path("/kaggle/working/cmc-test-assignment")',f'Path({str(root/"working")!r})')
            extra="""
import runpy
from shared.experiment_tools.platforms import local
api=runpy.run_path(str(EXPERIMENT_DIR/'scripts/train.py'))
cfg=api['settings']();cfg['training']['device']='cpu';cfg['training']['num_threads']=1
data=api['prepare'](cfg)
session,summary=local.run(cfg,data)
assert summary['completed_epochs']==2
print('CONTINUED_RUN',session.run_dir)
"""
            result=subprocess.run([sys.executable,'-c',bootstrap+extra],cwd=root,
                env=dict(os.environ,PYTHONPATH='',MPLCONFIGDIR=str(root/'mpl')),capture_output=True,text=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout[-2000:]+result.stderr[-3000:])
            line=next(s for s in result.stdout.splitlines() if s.startswith('CONTINUED_RUN '))
            child=Path(line.split(' ',1)[1])
            child_manifest=json.loads((child/'manifest.json').read_text())
            self.assertEqual(child_manifest['resumed_from'],original.name)
            doc['platform']='local';doc['training'].update(resume_from=None)
            path.write_text(yaml.safe_dump(doc));cfg=config.load(exp)
            data=datasets.prepare(cfg);fresh,_=local.run(cfg,data)
            expected=model_code.HNetLM.from_pretrained(fresh.run_dir/'checkpoints/final')
            actual=model_code.HNetLM.from_pretrained(child/'checkpoints/final')
            for key,value in expected.state_dict().items():self.assertTrue(torch.equal(value,actual.state_dict()[key]),key)
            self.assertEqual(child_manifest['loss']['action_weight'],.5)
            # The actual experiment evaluator must recover the saved weighted objective.
            evaluate_path=config.PROJECT_ROOT/'tasks/04_train_hnet/experiments/20261119_001_hnet_10m_kaggle_original_reasoning/scripts/evaluate.py'
            api=runpy.run_path(str(evaluate_path))
            api['prepare_suite'].__globals__['EXPERIMENT_DIR']=exp
            cfg['evaluation'].update(device='cpu',num_threads=1,max_new_tokens=4,
                examples_per_task=2,world_limit=None,tasks=['place_table'],checkpoint='final')
            suite=api['prepare_suite'](cfg,split='train',training_run=str(fresh.run_dir))
            rows=api['offline_suite'](suite)
            self.assertEqual(rows[0]['split'],'train')
            self.assertAlmostEqual(rows[0]['loss'],.5*rows[0]['reasoning_loss']+.5*rows[0]['action_loss'])
            self.assertEqual(api['plan'](suite)[0]['worlds'],[11])
            with self.assertRaisesRegex(ValueError,'validation'):api['prepare_suite'](cfg,split='test')


if __name__=='__main__':unittest.main()
