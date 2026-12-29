"""Four matched experiments, BPE action masks, shared data delivery and final test scope."""
from contextlib import redirect_stdout
from copy import deepcopy
import importlib
import io
import json
import os
import runpy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from types import SimpleNamespace

import torch
import yaml
from shared.experiment_tools import benchmark, cloud_bootstrap, cloud_data, config, datasets, packaging, results
from shared.experiment_tools.io import save_json, sha256, write_rows
from shared.experiment_tools.platforms import local
from test_experiment_prompts import raw_dataset, builder_source
from test_hnet import tiny_config

gpt=importlib.import_module('tasks.03_train_gpt2.src.model')
tokenize=importlib.import_module('tasks.03_train_gpt2.src.tokenizer')

PROFILES=[('gpt2','standard'),('gpt2','weighted'),('hnet','standard'),('hnet','weighted')]

def profile(family,mode):
    return config.PROJECT_ROOT/'tasks'/config.STAGES[family]/'experiments'/(
        f'20261119_{2 if mode=="standard" else 3:03d}_{family}_5m_kaggle_{mode}')


def all_tasks_archive(root):
    archive=raw_dataset(root);source=root/'raw'
    contexts=[json.loads(s) for s in (source/'contexts.jsonl').read_text().splitlines()]
    sources=json.loads((source/'sources.json').read_text());new_contexts=[];new_sources=[]
    instructions=['Place a crafting table.','Craft a wooden pickaxe.','Collect stone.',
                  'Craft a stone pickaxe.','Collect iron.']
    for task,instruction in zip(benchmark.TASKS,instructions):
        for context in contexts:
            copy=deepcopy(context);copy['task']=task;copy['instruction']=instruction
            copy['trajectory_id']=f'{task}:{copy["environment_seed"]}:0';new_contexts.append(copy)
        for entry in sources:
            copy=deepcopy(entry);copy['task']=task;new_sources.append(copy)
    for split in ['train','validation','test']:
        original=[json.loads(s) for s in (source/f'{split}.jsonl').read_text().splitlines()]
        rows=[]
        for task in benchmark.TASKS:
            for row in original:
                copy=deepcopy(row);copy['task']=task;copy['id']=task+'_'+row['id']
                copy['context']['trajectory_id']=f'{task}:{row["environment_seed"]}:0';rows.append(copy)
        (source/f'{split}.jsonl').unlink()
        write_rows(source/f'{split}.jsonl',rows)
    (source/'contexts.jsonl').unlink()
    write_rows(source/'contexts.jsonl',new_contexts);save_json(source/'sources.json',new_sources)
    m=json.loads((source/'dataset_manifest.json').read_text());m.update(trajectories=15,
        example_counts=dict(train=15,validation=15,test=15))
    m['files']={p.name:sha256(p) for p in source.iterdir() if p.name!='dataset_manifest.json'}
    save_json(source/'dataset_manifest.json',m)
    with zipfile.ZipFile(archive,'w') as z:
        for p in source.iterdir():z.write(p,p.name)
    return archive


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.archive=all_tasks_archive(self.root)
        self.addCleanup(lambda:config._active.set(None))

    def experiment(self,family,mode,epochs=1):
        original=profile(family,mode)
        tmp=tempfile.TemporaryDirectory(prefix='test_loss_comparison_',dir=original.parent)
        self.addCleanup(tmp.cleanup);exp=Path(tmp.name)
        shutil.copytree(original,exp,dirs_exist_ok=True,
            ignore=shutil.ignore_patterns('.cache','checks','runs','imports','evaluations','*.zip','__pycache__'))
        for folder in ['runs','imports','evaluations']:(exp/folder).mkdir(exist_ok=True)
        (exp/'scripts/prompt.py').write_text(builder_source('SAME'))
        doc=yaml.safe_load((exp/'experiment.yaml').read_text())
        doc['data']['archive']=str(self.archive)
        doc['training'].update(epochs=epochs,device='cpu',num_threads=1,warmup_steps=1,log_every=100)
        doc['evaluation'].update(device='cpu',num_threads=1,max_new_tokens=4,examples_per_task=1)
        doc['model']['overrides']=(dict(n_positions=512,n_ctx=512,n_embd=32,n_head=2,n_layer=1,n_inner=64,vocab_size=512)
                                   if family=='gpt2' else tiny_config())
        (exp/'experiment.yaml').write_text(yaml.safe_dump(doc))
        for path in (exp/'packages').rglob('*.ipynb'):
            text=path.read_text().replace(original.name,exp.name);path.write_text(text)
        return exp,config.load(exp)

    def test_bpe_action_mask_excludes_prompt_xml_eos_and_handles_utf8(self):
        examples=[dict(id=str(i),environment_seed=11,prompt='Карта 🪵; action?',
            completion=f'<reasoning>Нужно дерево.</reasoning><action>{action}</action>')
            for i,action in enumerate(['LEFT','MAKE_WOOD_PICKAXE','DO'])]
        spec=json.loads((config.PROJECT_ROOT/'tasks/03_train_gpt2/src/tokenizer_spec.json').read_text())
        spec['vocab_size']=512
        tok=tokenize.train_tokenizer(examples,spec,self.root/'tok')
        for example in examples:
            row=tokenize.encode_example(example,tok,512,section_loss=True)
            masked=[v for v,m in zip(row['input_ids'],row['action_mask']) if m]
            self.assertEqual(tok.decode(masked),example['completion'].split('<action>')[1].split('</action>')[0])
            self.assertFalse(any(row['action_mask'][:row['prompt_tokens']]))
            self.assertFalse(row['action_mask'][-1])

    def test_cloud_entry_points_do_not_duplicate_the_notebook_dataset_preview(self):
        for family,mode in PROFILES:
            script=profile(family,mode)/'scripts/train.py'
            with patch.object(sys,'argv',[str(script),'--cloud']), \
                 patch.object(benchmark,'prepare_data',return_value={'fixture':True}), \
                 patch.object(benchmark,'execute') as execute, patch.object(datasets,'show') as show:
                runpy.run_path(str(script),run_name='__main__')
                show.assert_not_called()
                self.assertTrue(execute.call_args.kwargs['cloud'])

    def test_five_epoch_training_export_reload_and_test_on_all_tasks_for_all_four_modes(self):
        tokenizers={};weights={}
        for family,mode in PROFILES:
            with self.subTest(family=family,mode=mode):
                exp,cfg=self.experiment(family,mode,epochs=5)
                data=datasets.prepare(cfg)
                session,summary=local.run(cfg,data)
                self.assertEqual(summary['completed_epochs'],5)
                self.assertEqual(summary['stop_reason'],'epochs_completed')
                manifest=results.verify(session.run_dir,family,'5m')
                self.assertEqual(manifest['loss']['mode'],'token_mean' if mode=='standard' else 'weighted_sections')
                rows=[json.loads(s) for s in (session.run_dir/'logs/train_log.jsonl').read_text().splitlines()]
                for row in rows:
                    self.assertAlmostEqual(row['loss'],row['token_loss'] if mode=='standard' else row['weighted_loss'])
                    self.assertAlmostEqual(row['weighted_loss'],.5*row['reasoning_loss']+.5*row['action_loss'])
                final=session.run_dir/'checkpoints/final'
                self.assertEqual(json.loads((final/'training_run.json').read_text())['metrics']['epoch'],5)
                self.assertTrue((session.run_dir/'checkpoints/last/trainer_state.pt').is_file())
                exported=results.export_run(session.run_dir,self.root/(family+'_'+mode))
                self.assertTrue(exported.is_file())
                if family=='gpt2':
                    tokenizers[mode]=(final/'tokenizer.json').read_bytes()
                    from safetensors.torch import load_file
                    weights[(family,mode)]=load_file(final/'model.safetensors')
                else:
                    model=importlib.import_module('tasks.04_train_hnet.src.model').HNetLM.from_pretrained(final)
                    weights[(family,mode)]={k:v.detach().clone() for k,v in model.state_dict().items()}
                cfg['evaluation']['training_run']=str(session.run_dir)
                state=benchmark.prepare_test(cfg)
                plan=benchmark.plan(state)
                self.assertEqual([r['task'] for r in plan],benchmark.TASKS)
                self.assertTrue(all(r['worlds']==[13] and r['split']=='test' for r in plan))
                offline=benchmark.offline(state)
                self.assertEqual(sum(r['loss_examples'] for r in offline),15)
                def mock_online(cfg,session):
                    session.online_rows=[dict(task=session.settings['tasks'][0],world=w,success=True)
                                         for w in session.world_seeds]
                with patch.object(benchmark.evaluation,'online',side_effect=mock_online):
                    overall,tasks,worlds=benchmark.online(state)
                self.assertEqual((overall['episodes'],overall['successes']),(5,5))
                self.assertEqual(overall['macro_task_success_rate'],1.)
                self.assertEqual(len(tasks),5)
                report=json.loads((state['destination']/'benchmark_results.json').read_text())
                self.assertEqual(report['overall']['epoch'],5)
                wrong=deepcopy(cfg);wrong['evaluation']['checkpoint']='best'
                with self.assertRaisesRegex(ValueError,'final'):benchmark.prepare_test(wrong)
                wrong=deepcopy(cfg);wrong['evaluation']['evaluation_split']='train'
                with self.assertRaisesRegex(ValueError,'test'):benchmark.prepare_test(wrong)
        self.assertEqual(tokenizers['standard'],tokenizers['weighted'])
        table=benchmark.comparison(cfg)
        self.assertEqual(len(table),4)
        self.assertTrue(all(row['epochs']==5 and row['success_rate']==1. for row in table))
        for family in ['gpt2','hnet']:
            a,b=weights[(family,'standard')],weights[(family,'weighted')]
            self.assertTrue(any(not torch.equal(a[k],b[k]) for k in a),'Loss switch had no effect')

    def test_embedded_dataset_loads_without_any_other_input_for_all_four_experiments(self):
        for family,mode in PROFILES:
            exp,cfg=self.experiment(family,mode)
            bundle,book=packaging.build(cfg)
            with zipfile.ZipFile(bundle) as z:
                m=json.loads(z.read('manifest.json'))
                self.assertNotIn('dataset_external',m)
                self.assertIn('dataset_payload',m)
                self.assertIn('code/data/dataset.zip.b64',z.namelist())
            for unpacked in [False,True]:
                with self.subTest(family=family,mode=mode,unpacked=unpacked):
                    base=self.root/(family+mode+str(unpacked));inputs=base/'input';inputs.mkdir(parents=True)
                    for source,target in [(bundle,'code')]:
                        if unpacked:
                            with zipfile.ZipFile(source) as z:z.extractall(inputs/target)
                        else:shutil.copy2(source,inputs/(target+'.zip'))
                    if unpacked:self.assertFalse(list(inputs.rglob('*.zip')))
                    boot=''.join(json.loads(book.read_text())['cells'][1]['source'])
                    boot=boot.replace("Path('/kaggle/input')",f'Path({str(inputs)!r})')
                    boot=boot.replace("Path('/kaggle/working/cmc-test-assignment')",f'Path({str(base/"work")!r})')
                    extra="""
import runpy
from shared.experiment_tools import config,benchmark
cfg=config.load(EXPERIMENT_DIR)
data=benchmark.prepare_data(cfg)
assert sum(map(len,data['parts'].values()))==45
assert cfg['training']['loss']['mode'] in ('token_mean','weighted_sections')
assert not list((EXPERIMENT_DIR/'runs').glob('*/manifest.json'))
"""
                    p=subprocess.run([sys.executable,'-c',boot+extra],cwd=base,
                        env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=40)
                    self.assertEqual(p.returncode,0,p.stdout[-1000:]+p.stderr[-2000:])
                    restored=next((base/'work').glob('bundle_*/code/data/dataset.zip'))
                    self.assertEqual(restored.read_bytes(),self.archive.read_bytes())

    def test_shared_data_missing_wrong_version_and_corruption_are_rejected(self):
        exp,cfg=self.experiment('gpt2','standard')
        doc=yaml.safe_load((exp/'experiment.yaml').read_text());doc['data']['cloud_delivery']='shared'
        (exp/'experiment.yaml').write_text(yaml.safe_dump(doc));cfg=config.load(exp)
        bundle,_=packaging.build(cfg)
        base=self.root/'bad';inputs=base/'input'
        with zipfile.ZipFile(bundle) as z:z.extractall(inputs/'code')
        with self.assertRaisesRegex(ValueError,'общий датасет'):
            cloud_bootstrap.load(inputs,base/'work',exp.name)
        shared,_=cloud_data.build(self.archive)
        with zipfile.ZipFile(shared) as z:z.extractall(inputs/'data')
        project,_,_=cloud_bootstrap.load(inputs,base/'work',exp.name)
        self.assertEqual((project/'data/dataset.zip').read_bytes(),self.archive.read_bytes())
        payload=inputs/'data/dataset.zip.b64';payload.write_bytes(payload.read_bytes()+b'bad')
        with self.assertRaisesRegex(ValueError,'Повреждён общий'):
            cloud_bootstrap.load(inputs,base/'work2',exp.name)
        (inputs/'data').rename(inputs/'broken')
        m=inputs/'broken/cloud_dataset_manifest.json';doc=json.loads(m.read_text());doc['archive_sha256']='0'*64;m.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError,'общий датасет'):
            cloud_bootstrap.load(inputs,base/'work3',exp.name)

    def test_both_gpt2_loss_modes_resume_exactly_and_reject_changed_loss(self):
        from safetensors.torch import load_file
        resuming=importlib.import_module('tasks.03_train_gpt2.src.resuming')
        for mode in ['standard','weighted']:
            exp,cfg=self.experiment('gpt2',mode)
            data=datasets.prepare(cfg);first,one=local.run(cfg,data)
            self.assertEqual(one['completed_epochs'],1)
            doc=yaml.safe_load((exp/'experiment.yaml').read_text());doc['training'].update(epochs=2,resume_from='latest')
            (exp/'experiment.yaml').write_text(yaml.safe_dump(doc));cfg=config.load(exp);data=datasets.prepare(cfg)
            continued,two=local.run(cfg,data)
            self.assertEqual(two['completed_epochs'],2)
            doc['training']['resume_from']=None;(exp/'experiment.yaml').write_text(yaml.safe_dump(doc))
            fresh_cfg=config.load(exp);fresh,_=local.run(fresh_cfg,datasets.prepare(fresh_cfg))
            expected=load_file(fresh.run_dir/'checkpoints/final/model.safetensors')
            actual=load_file(continued.run_dir/'checkpoints/final/model.safetensors')
            for key in expected:self.assertTrue(torch.equal(expected[key],actual[key]),key)
            cfg['training']['loss']['action_weight']=.8
            with self.assertRaisesRegex(ValueError,'Настройки'):resuming.resolve(cfg,data)

    def test_partial_smoke_can_be_evaluated_only_when_explicitly_enabled(self):
        exp,cfg=self.experiment('gpt2','standard')
        cfg['training']['max_optimizer_steps']=1
        data=datasets.prepare(cfg);session,summary=local.run(cfg,data)
        self.assertEqual(summary['completed_epochs'],0)
        self.assertEqual(summary['optimizer_steps'],1)
        with self.assertRaisesRegex(ValueError,'числа эпох'):benchmark.prepare_test(cfg)
        cfg['evaluation']['allow_partial_training']=True
        state=benchmark.prepare_test(cfg)
        self.assertEqual(len(state['sessions']),5)
        self.assertLess(state['epoch'],1)

    def test_exact_200_update_budget_and_separate_fresh_main_configuration(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding=torch.nn.Embedding(8,8);self.head=torch.nn.Linear(8,8)
                self.config=SimpleNamespace(model_type='gpt2')
            def forward(self,input_ids,attention_mask,**kwargs):
                return SimpleNamespace(logits=self.head(self.embedding(input_ids)))
        row=dict(id='one',input_ids=[0,3,4,5,1],labels=[-100,3,4,5,1],
                 action_mask=[False,False,False,True,False],target_tokens=4,source_bytes=3)
        rows=[{**row,'id':str(i)} for i in range(201)]
        train=importlib.import_module('tasks.03_train_gpt2.src.training')
        settings=dict(seed=42,device='cpu',epochs=1,batch_size=1,gradient_accumulation_steps=1,
            learning_rate=.001,weight_decay=.01,gradient_clip=1.,log_every=200,
            max_optimizer_steps=200,resume_from=None,lr_schedule='constant_with_warmup',warmup_steps=1,
            initial_validation=False,loss=dict(mode='token_mean',action_weight=.5))
        saved=[]
        with redirect_stdout(io.StringIO()):
            _,summary=train.fit(Tiny(),rows,[row],output_dir=self.root/'200_updates',settings=settings,
                                on_save=lambda model,state,metrics:saved.append(state['progress']['step']))
        self.assertEqual(summary['optimizer_steps'],200)
        self.assertEqual(summary['stop_reason'],'max_optimizer_steps')
        self.assertEqual(summary['completed_epochs'],0)
        self.assertEqual(saved,[200])
        smoke=profile('gpt2','standard').parent/'20261119_004_gpt2_5m_kaggle_standard_smoke_200'
        self.assertFalse(smoke.exists())
        main=yaml.safe_load((profile('gpt2','standard')/'experiment.yaml').read_text())
        self.assertEqual(main['training']['epochs'],5)
        self.assertIsNone(main['training']['max_optimizer_steps'])
        self.assertIsNone(main['training']['resume_from'])

    def test_embedded_data_and_named_cloud_notebook_restore_resume_for_both_families(self):
        for family in ['gpt2','hnet']:
            exp,cfg=self.experiment(family,'weighted')
            data=datasets.prepare(cfg);parent,_=local.run(cfg,data)
            doc=yaml.safe_load((exp/'experiment.yaml').read_text())
            doc['training'].update(epochs=2,resume_from='latest')
            (exp/'experiment.yaml').write_text(yaml.safe_dump(doc));cfg=config.load(exp)
            bundle,book=packaging.build(cfg)
            with zipfile.ZipFile(bundle) as z:
                meta=json.loads(z.read('manifest.json'))
                self.assertEqual(meta['resume_payload']['run_id'],parent.run_dir.name)
                self.assertNotIn('dataset_external',meta)
                self.assertIn('dataset_payload',meta)
            base=self.root/('resume_'+family);inputs=base/'input';inputs.mkdir(parents=True)
            for archive,folder in [(bundle,'code')]:
                with zipfile.ZipFile(archive) as z:z.extractall(inputs/folder)
            boot=''.join(json.loads(book.read_text())['cells'][1]['source'])
            boot=boot.replace("Path('/kaggle/input')",f'Path({str(inputs)!r})')
            boot=boot.replace("Path('/kaggle/working/cmc-test-assignment')",f'Path({str(base/"work")!r})')
            extra="""
from shared.experiment_tools import config,benchmark,results
from shared.experiment_tools.platforms import local
cfg=config.load(EXPERIMENT_DIR);data=benchmark.prepare_data(cfg)
session,summary=local.run(cfg,data)
assert summary['completed_epochs']==2
archive=results.export_run(session.run_dir,WORK_DIR/'results')
print('CHILD',session.run_dir)
"""
            proc=subprocess.run([sys.executable,'-c',boot+extra],cwd=base,
                env=dict(os.environ,PYTHONPATH='',MPLCONFIGDIR=str(base/'mpl')),capture_output=True,text=True,timeout=90)
            self.assertEqual(proc.returncode,0,proc.stdout[-2000:]+proc.stderr[-3000:])
            child=Path(next(line for line in proc.stdout.splitlines() if line.startswith('CHILD ')).split(' ',1)[1])
            m=results.verify(child,family,'5m')
            self.assertEqual(m['resumed_from'],parent.run_dir.name)
            self.assertEqual(m['completed_epochs'],2)
            self.assertTrue(list((base/'work/results').glob('results_*.zip')))


if __name__=='__main__':unittest.main()
