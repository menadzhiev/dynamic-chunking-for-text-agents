"""Structured public inputs, unchanged actions/splits and standalone cloud packaging."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import importlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import yaml
from shared.experiment_tools import config, packaging, portable_data, prompting
from shared.experiment_tools.io import save_json, sha256, write_rows
from shared.responses import parse_response
from shared.prompts.actions import ACTION_NAMES
from test_gpt2_agent_prompt import observation, history_step

EXPERIMENT = config.PROJECT_ROOT/'tasks/03_train_gpt2/experiments/20261119_001_gpt2_10m_kaggle_all_tasks'
PROMPT = runpy.run_path(str(EXPERIMENT/'scripts/prompt.py'))


def public_observation():
    text = observation().replace('zombies at [7, 8]; arrows at [8, 10].',
        '- zombies at [7, 8].\n- arrows at [8, 10]; direction [dy, dx]=[0, -1].')
    text = text.replace('- STONE: count=0; coordinates [y, x]=[].',
        '- STONE: count=0; coordinates [y, x]=[].\n- IRON: count=0; coordinates [y, x]=[].')
    text = text.replace('- LEFT: target=[8, 7]; visits=1; reveals 0 new map cells.',
        '\n'.join(f'- {d}: target={p}; visits={v}; reveals {n} new map cells.' for d,p,v,n in
                  [('UP','[7, 8]',0,9),('RIGHT','[8, 9]',0,9),('DOWN','[9, 8]',0,9),('LEFT','[8, 7]',1,0)]))
    text = text.replace('5 . . . . . . . . .','5 . T . . . . . . .')
    return text.replace("Legend: '@': You, '.': grass", "Legend: '@': You, '.': grass, 'T': tree")


def context_archive(root):
    directory = root/'raw';directory.mkdir()
    worlds = dict(train=[11],validation=[12],test=[13])
    contexts,sources = [],[]
    for split,seeds in worlds.items():
        rows = []
        for instruction,spec in PROMPT['TASKS'].items():
            task = spec[0];world=seeds[0];key=prompting.trajectory_id(task,world,0)
            action = {'place_table':'PLACE_TABLE','make_wood_pickaxe':'MAKE_WOOD_PICKAXE',
                      'make_stone_pickaxe':'MAKE_STONE_PICKAXE'}.get(task,'DO')
            steps = []
            for i in (1,2):
                step = history_step(i)
                step.update(observation=public_observation(),predicted_action=action,executed_action=action,
                            reasoning='ORIGINAL_REASONING_SECRET')
                steps.append(step)
                rows.append(dict(id=f'{task}_{world}_{i}',task=task,environment_seed=world,generation_seed=0,
                    decision_index=i,context=dict(trajectory_id=key),
                    completion=f'<reasoning>ORIGINAL_REASONING_SECRET</reasoning><action>{action}</action>'))
            contexts.append(dict(trajectory_id=key,task=task,environment_seed=world,generation_seed=0,
                                 instruction=instruction,steps=steps))
            sources.append(dict(task=task,environment_seed=world,generation_seed=0,model='fixture',
                review_status='pending',examples=2,training_format=dict(prompt='cmc.context.v2',
                    history_steps=5,loss_on='completion',target='reasoning_then_action')))
        write_rows(directory/f'{split}.jsonl',rows)
    write_rows(directory/'contexts.jsonl',contexts)
    save_json(directory/'sources.json',sources)
    save_json(directory/'world_split.json',worlds)
    save_json(directory/'dataset_manifest.json',dict(schema=prompting.CONTEXT_SCHEMA,input_format=prompting.CONTEXT_FORMAT,
        dataset_id='structured-fixture',trajectories=len(sources),world_split=worlds,
        example_counts=dict(train=10,validation=10,test=10),world_counts=dict(train=1,validation=1,test=1),
        split_settings=dict(split_seed=42,validation_fraction=.1,test_fraction=.2),history_steps=5,
        files={p.name:sha256(p) for p in directory.iterdir()}))
    archive = root/'dataset.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for p in directory.iterdir():z.write(p,p.name)
    return archive


class StructuredPromptTests(unittest.TestCase):
    def test_memory_keeps_previously_seen_resources_and_invalidates_reobserved_cells(self):
        obs=public_observation()
        past=history_step(1);past['observation']=obs
        current=PROMPT['parse_observation'](obs)
        current['position']=[12,12]
        current['resources']['TREE']=[]
        task=PROMPT['task_for']('Collect iron.')
        remembered=PROMPT['remembered_resources']([past],current,task)
        self.assertEqual(remembered['TREE'],[[-7,-7]])
        current['position']=[8,8]
        cleared=PROMPT['remembered_resources']([past],current,task)
        self.assertEqual(cleared['TREE'],[])

    def test_prompt_is_identical_across_process_hash_seeds(self):
        history=[history_step(1)]
        history[0]['state_after']['inventory']['stone']=1
        payload=json.dumps(dict(observation=public_observation(),history=history))
        script="import json,runpy,sys,hashlib; d=json.loads(sys.stdin.read()); a=runpy.run_path(sys.argv[1]); print(hashlib.sha256(a['build_prompt']('Collect iron.',d['observation'],d['history']).encode()).hexdigest())"
        values=[]
        for seed in ('1','42'):
            r=subprocess.run([sys.executable,'-c',script,str(EXPERIMENT/'scripts/prompt.py')],
                input=payload,text=True,capture_output=True,env=dict(os.environ,PYTHONHASHSEED=seed),timeout=10)
            self.assertEqual(r.returncode,0,r.stderr)
            values.append(r.stdout)
        self.assertEqual(values[0],values[1])

    def test_map_relative_resources_station_memory_and_threats_are_retained(self):
        raw = public_observation()
        parsed = PROMPT['parse_observation'](raw)
        self.assertEqual(parsed['resources']['TREE'],[[-3,-3]])
        self.assertEqual(parsed['tables'],[dict(abs=[1,1],rel=[-7,-7])])
        self.assertEqual(len(parsed['map']),9)
        self.assertTrue(all(len(row)==9 for row in parsed['map']))
        text = PROMPT['build_prompt']('Collect iron.',raw)
        for field in ('TREE_rel=[[-3,-3]]','"next":[0,1]','"in_front":true',
                      'RIGHT GRASS PASSABLE none 1 0 9','LEFT GRASS PASSABLE none 0 1 0',
                      'map_rel columns_dx: -4 -3 -2 -1 0 1 2 3 4','dy=-4: ', 'dy=0: ', 'dy=4: ',
                      'Negative dy is above; positive dy is below.', 'wood_pickaxe=1',
                      'stone_pickaxe=0','known=[{"abs":[1,1],"rel":[-7,-7]}]'):
            self.assertIn(field,text)
        self.assertEqual(tuple(PROMPT['ACTIONS']),ACTION_NAMES)
        self.assertEqual(parsed['map'][4][4],'@')

    def test_history_drops_old_thoughts_hidden_state_and_unexecuted_actions(self):
        history=[history_step(i) for i in range(1,8)]
        history[-2]['executed_action']=None
        text=PROMPT['build_prompt']('Place a crafting table.',public_observation(),history,history_steps=2)
        self.assertNotIn('past-reason',text)
        self.assertNotIn('SECRET',text)
        self.assertEqual(text.count('inv_delta='),2)
        self.assertIn('inv_delta={"wood":1}',text)

    def test_short_targets_use_current_observation_and_preserve_each_action(self):
        for action in ACTION_NAMES:
            reason=PROMPT['short_reasoning']('Collect iron.',public_observation(),action)
            text=f'<reasoning>{reason}</reasoning><action>{action}</action>'
            parsed=parse_response(text)
            self.assertTrue(parsed['valid'],text)
            self.assertEqual(parsed['predicted_action'],action)
            self.assertNotIn('[',reason)
        reason=PROMPT['short_reasoning']('Place a crafting table.',public_observation(),'PLACE_TABLE')
        self.assertIn('wood=2',reason)
        for broken in (public_observation().replace('count=1','count=2'),
                       public_observation().replace('12 . . . . . . . . .','12 . .')):
            with self.assertRaises(ValueError):PROMPT['parse_observation'](broken)


class StructuredDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()
        self.archive=context_archive(self.root)
        self.exp_tmp=tempfile.TemporaryDirectory(prefix='test_structured_',dir=EXPERIMENT.parent)
        self.addCleanup(self.exp_tmp.cleanup)
        self.exp=Path(self.exp_tmp.name)
        shutil.copytree(EXPERIMENT,self.exp,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('.cache','checks','runs','imports','evaluations',
                                                     '*.zip','*.tmp','__pycache__'))
        doc=yaml.safe_load((self.exp/'experiment.yaml').read_text())
        doc['data']['archive']=str(self.archive)
        # The real experiment can advance to a continuation; this fixture starts fresh.
        doc['training'].update(epochs=1,resume_from=None,max_optimizer_steps=200)
        (self.exp/'experiment.yaml').write_text(yaml.safe_dump(doc))
        self.cfg=config.load(self.exp)
        self.api=runpy.run_path(str(self.exp/'scripts/train.py'))
        config._active.set(None);self.addCleanup(lambda:config._active.set(None))

    def test_every_split_keeps_its_examples_actions_and_provenance(self):
        data=self.api['prepare'](self.cfg)
        self.assertEqual(data['manifest']['example_counts'],dict(train=10,validation=10,test=10))
        self.assertEqual(data['manifest']['world_split'],dict(train=[11],validation=[12],test=[13]))
        for rows in data['parts'].values():
            for row in rows:
                self.assertNotIn('ORIGINAL_REASONING_SECRET',row['prompt']+row['completion'])
                self.assertIn('ORIGINAL_REASONING_SECRET',row['metadata']['target_transformation']['original_completion'])
                self.assertEqual(parse_response(row['completion'])['predicted_action'],
                    parse_response(row['metadata']['target_transformation']['original_completion'])['predicted_action'])
        report=self.api['preflight'](self.cfg,data)
        self.assertTrue(report['all_examples_checked'])
        self.assertEqual(report['tokenizer_training_split'],'train')
        self.assertEqual(report['model_parameters'],10127616)
        self.assertTrue(all(r['max_total_tokens']<=2048 for r in report['statistics']))
        frozen_dir=self.root/'frozen';frozen_dir.mkdir()
        spec=prompting.freeze(data['directory'],frozen_dir)
        frozen=prompting.from_run(frozen_dir,dict(prompt=spec,input_format=prompting.FORMAT,
            history_steps=spec['history_steps'],input_builder_sha256=spec['builder_sha256']))
        expected=data['parts']['train'][1]['prompt']
        with zipfile.ZipFile(self.archive) as z:
            context=json.loads(z.read('contexts.jsonl').splitlines()[0])
        self.assertEqual(frozen.build(context['instruction'],context['steps'][1]['observation'],context['steps'][:1]),expected)

    def test_cloud_bundle_is_self_contained_and_check_only_never_trains(self):
        archive,notebook=packaging.build(self.cfg)
        with zipfile.ZipFile(archive) as z:
            manifest=json.loads(z.read('manifest.json'))
            self.assertEqual(manifest['size'],'10m')
            self.assertEqual(manifest['platform'],'kaggle')
            self.assertTrue(any(name.endswith('/scripts/prepare_data.py') for name in z.namelist()))
            frozen=yaml.safe_load(z.read('code/'+manifest['experiment_path']+'/experiment.yaml'))
            self.assertEqual(frozen['data']['archive'],'data/dataset.zip')
            self.assertEqual(frozen['training']['epochs'],1)
            self.assertEqual(frozen['training']['max_optimizer_steps'],200)
            self.assertFalse(any('/runs/' in n or '/tokens/' in n or '/imports/' in n for n in z.namelist()))
            z.extractall(self.root/'input')
        # Reproduce Kaggle's upload processing before running the actual notebook loader.
        # No nested ZIP should remain for Kaggle to unpack recursively.
        self.assertFalse(list((self.root/'input').rglob('*.zip')))
        book=json.loads(notebook.read_text())
        bootstrap=''.join(book['cells'][1]['source']).replace(EXPERIMENT.name,self.exp.name)
        bootstrap=bootstrap.replace('Path("/kaggle/input")',f'Path({str(self.root/"input")!r})')
        bootstrap=bootstrap.replace('Path("/kaggle/working/cmc-test-assignment")',f'Path({str(self.root/"working")!r})')
        subprocess.run([sys.executable,'-c',bootstrap],cwd=self.root,check=True,capture_output=True,text=True)
        code=self.root/'working'/('bundle_'+manifest['bundle_id'][:16])/'code';exp=code/manifest['experiment_path']
        self.assertEqual((code/'data/dataset.zip').read_bytes(),self.archive.read_bytes())
        env=dict(os.environ,PYTHONPATH='',MPLBACKEND='Agg',MPLCONFIGDIR=str(self.root/'mpl'),USE_TF='0',USE_FLAX='0')
        result=subprocess.run([sys.executable,str(exp/'scripts/train.py'),'--check-only'],cwd=code,
                              env=env,capture_output=True,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stdout[-1000:]+result.stderr[-3000:])
        self.assertFalse((exp/'runs').exists())
        self.assertTrue((exp/'checks/preflight.json').is_file())
        preview=exp/'preview.json'
        result=subprocess.run([sys.executable,str(exp/'scripts/train.py'),'--preview-json',str(preview)],
                              cwd=code,env=env,capture_output=True,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stderr)
        document=json.loads(preview.read_text())
        self.assertEqual(document['total_examples'],30)
        self.assertEqual(len(document['examples']),5)
        self.assertTrue(all(e['prompt'].endswith('ANSWER:\n') for e in document['examples']))
        self.assertFalse((exp/'runs').exists())


class StructuredEvaluationTests(unittest.TestCase):
    def test_historical_10m_uses_the_common_report_protocol(self):
        from shared.experiment_tools import report_evaluation as report
        api = runpy.run_path(str(EXPERIMENT/'scripts/evaluate.py'))
        self.assertIs(api['prepare'], report.prepare)
        self.assertIs(api['offline'], report.offline)
        self.assertIs(api['online'], report.online)
        self.assertIs(api['behavior'], report.behavior)
        self.assertNotIn('prepare_suite', api)
        self.assertNotIn('show_replays', api)
        cfg = api['settings']()
        self.assertEqual(cfg['evaluation']['evaluation_split'], 'test')
        self.assertEqual(cfg['evaluation']['tasks'], report.TASKS)
        self.assertIsNone(cfg['evaluation']['world_limit'])
        self.assertEqual(cfg['data']['target_format'], 'cmc.short_observation_reasoning.v1')
        self.assertEqual(cfg['training']['epochs'], 5)
        config._active.set(None)


if __name__=='__main__': unittest.main()
