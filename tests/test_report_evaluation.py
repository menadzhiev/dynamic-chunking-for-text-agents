"""Report arithmetic, interrupted work and notebook wiring, without model inference."""
from copy import deepcopy
from contextlib import redirect_stdout
import importlib
import io
import json
import math
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from shared.experiment_tools import report_evaluation as report, report_generation as generation
from shared.experiment_tools import report_figures as figures
from shared.experiment_tools.io import save_json

Codec = importlib.import_module('tasks.04_train_hnet.src.byte_codec').ByteCodec


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.train = self.root/'training'
        self.cfg = dict(directory=self.root, model=dict(family='gpt2',size='5m'),
            training=dict(epochs=5), evaluation=dict(tasks=['place_table'], evaluation_split='validation',
                checkpoint='final',max_new_tokens=256,batch_size=1,device='cpu',num_threads=1))
        save_json(self.train/'training_summary.json',dict(num_parameters=10,completed_epochs=5,
            epoch_progress=5,processed_tokens=100,processed_source_bytes=200))
        save_json(self.train/'dataset_manifest.json',dict(dataset_id='fixture'))
        save_json(self.train/'checkpoints/final/training_run.json',dict(metrics=dict(epoch=5)))
        self.serial = 0

    def base_prepare(self, cfg):
        self.serial += 1
        run = self.root/'evaluations'/f'run_{self.serial:03}'
        save_json(run/'manifest.json',dict(training_manifest_sha256='training-hash',
            checkpoint_files={'checkpoints/final/model.pt':'weights-hash'},runtime={'fixture':True},status='prepared'))
        m = dict(experiment_id=self.root.name,model_family='gpt2',completed_epochs=5,history_steps=5,
            world_split=dict(train=[1],validation=[2],test=[10,20]),input_format='fixture')
        return SimpleNamespace(run_dir=run,settings=deepcopy(cfg['evaluation']),training_dir=self.train,
            checkpoint_dir=self.train/'checkpoints/final',training_manifest=m,world_seeds=[10,20],
            test_examples=[dict(id=t,task=t,environment_seed=10,decision_index=1,prompt='P',
                completion='<reasoning>r</reasoning><action>DO</action>') for t in report.TASKS],
            prompt_builder=None,model=None,tokenizer=Codec(),offline_metrics=[])

    def prepare(self, resume=None):
        with patch.object(report.evaluation,'prepare',side_effect=self.base_prepare),redirect_stdout(io.StringIO()):
            return report.prepare(self.cfg,resume=resume)

    def episode(self, session, task, world, *, success=False, status='finished', valid=True):
        text='<reasoning>é</reasoning><action>DO</action>' if valid else 'broken'
        ids=Codec().encode(text).ids+[1]
        generated=dict(response=text,generated_ids=ids,prompt_tokens=3,completion_tokens=len(ids),
                       eos_reached=True,prompt_chunks=1,service_chunks=1)
        measurement=generation.text_measurements(Codec(),'é',generated,dynamic=True,boundaries=[1]*len(text.encode()))
        state=dict(position=[1,1],facing='UP',inventory={'wood':0})
        episode=dict(task=task,environment_seed=world,report_identity=session.report_identity,status=status,
            steps=[dict(decision_index=1,prompt='é',observation='public',state_before=state,state_after=state,
                predicted_action='DO' if valid else None,executed_action='DO' if valid else None,
                reasoning='é' if valid else None,response=text,measurements=measurement)],
            summary=dict(success=success,stop_reason='success' if success else ('step_limit' if valid else 'invalid_response'),
                decisions=1,actions=int(valid),reward=0.,seconds=1.))
        path=session.run_dir/'episodes'/f'{task}_env_seed_{world}.json'
        save_json(path,episode)
        return path

    def test_prepare_uses_every_heldout_world_and_resume_checks_protocol(self):
        first=self.prepare()
        self.assertEqual(first.settings['tasks'],report.TASKS)
        self.assertEqual(first.settings['evaluation_split'],'test')
        self.assertIsNone(first.settings['world_seeds'])
        self.assertEqual([r['worlds'] for r in report.plan(first)],[2]*5)
        with patch.object(report.evaluation,'prepare',side_effect=self.base_prepare),redirect_stdout(io.StringIO()):
            resumed=report.prepare(self.cfg,resume='latest')
            self.assertEqual(resumed.run_dir,first.run_dir)
            wrong=deepcopy(self.cfg);wrong['evaluation']['max_new_tokens']=7
            with self.assertRaisesRegex(ValueError,'отличаются'):
                report.prepare(wrong,resume=first.run_dir)
        self.assertEqual(len(list((self.root/'evaluations').glob('*/manifest.json'))),1)

    def test_partial_sr_not_reported_as_complete_and_invalid_xml_is_failure(self):
        session=self.prepare()
        self.episode(session,'place_table',10,success=True)
        partial=report.tables(session)['tasks'][0]
        self.assertIsNone(partial['success_rate'])
        self.assertEqual(partial['observed_success_rate'],1.)
        self.episode(session,'place_table',20,valid=False)
        self.episode(session,'collect_iron',10,status='technical_error')
        tables=report.tables(session)
        self.assertEqual((tables['tasks'][0]['successes'],tables['tasks'][0]['episodes']),(1,2))
        self.assertEqual(tables['tasks'][0]['success_rate'],.5)
        self.assertEqual(tables['tasks'][-1]['episodes'],0)
        self.assertEqual(tables['reasoning_outcomes'][1]['mean_episode_reasoning_bytes'],None)
        # Missing reasoning stays missing, while its measurement coverage is explicit.
        self.assertEqual(tables['tasks'][0]['reasoning_measured_decisions'],1)

    def test_utf8_and_contextual_chunk_attribution_are_exact(self):
        text='<reasoning> é </reasoning><action>DO</action>'
        ids=Codec().encode(text).ids+[1]
        flags=[0]*len(text.encode());a=len(text[:text.index('é')].encode());flags[a:a+2]=[1,1]
        generated=dict(response=text,generated_ids=ids,prompt_tokens=3,completion_tokens=len(ids),
            eos_reached=True,prompt_chunks=1,service_chunks=1)
        m=generation.text_measurements(Codec(),'é',generated,dynamic=True,boundaries=flags)
        self.assertEqual((m['reasoning_bytes'],m['reasoning_tokens'],m['reasoning_chunks']),(2,2,2))
        self.assertEqual(m['response_content_tokens'],len(text.encode()))
        self.assertEqual(m['special_completion_tokens'],1)
        self.assertEqual(m['response_chunks'],2)
        self.assertIsNone(m['action_bytes_per_chunk'])
        generated.update(response='�',generated_ids=[258,1])
        bad=generation.text_measurements(Codec(),'P',generated,dynamic=True,boundaries=[1])
        self.assertEqual(bad['response_bytes'],1)
        self.assertEqual(bad['decoded_response_bytes'],3)
        self.assertFalse(bad['response_utf8_valid'])

    def test_offline_aggregation_uses_target_counts_and_completion_bytes(self):
        def part(r,a,rl,al,b):
            return dict(reasoning_tokens=r,action_tokens=a,reasoning_loss=rl,action_loss=al,
                target_tokens=r+a,ratio_loss=1.,examples=1,input_symbols=10,dynamic_chunks=2,
                source_bytes=20,completion_bytes=b,loss_unit='byte_or_eos')
        result=report._aggregate_offline([part(9,1,2.,1.,5),part(1,9,1.,3.,15)],
            dict(mode='weighted_sections',action_weight=.5),.03)
        self.assertAlmostEqual(result['token_loss'],2.35)
        self.assertAlmostEqual(result['weighted_loss'],2.35)
        self.assertAlmostEqual(result['objective'],2.38)
        self.assertAlmostEqual(result['nll_bits_per_completion_byte_including_eos'],47/math.log(2)/20)

    def test_cached_routing_counts_last_byte_at_budget_without_model_inference(self):
        import torch
        class Embeddings:
            weight=torch.tensor(0.)
            def __call__(self,ids):return ids.float().unsqueeze(-1)
        class Backbone:
            def __init__(self):self.steps=0
            def allocate_inference_cache(self,*args,**kwargs):return None
            def __call__(self,hidden,**kwargs):
                flags=torch.ones(hidden.shape[:2],dtype=torch.bool)
                return hidden,[SimpleNamespace(boundary_mask=flags)]
            def step(self,hidden,cache):
                self.steps+=1
                return hidden,[SimpleNamespace(boundary_mask=torch.tensor([self.steps==1]))]
        class Model:
            def __init__(self):
                self.config=SimpleNamespace(n_positions=100)
                self.embeddings=Embeddings();self.backbone=Backbone();self.values=iter([198,172,1])
            def parameters(self):return iter([torch.tensor(0.)])
            def eval(self):pass
            def lm_head(self,hidden):
                logits=torch.zeros(1,1,259);logits[0,0,next(self.values)]=1
                return logits
        model=Model()
        reply=generation.generate(model,Codec(),'P',family='hnet',max_new_tokens=2)
        self.assertEqual(reply['response'],'é')
        self.assertEqual(model.backbone.steps,2)
        self.assertEqual(reply['measurements']['response_bytes'],2)
        self.assertEqual(reply['measurements']['response_chunks'],1)
        self.assertEqual(reply['measurements']['prompt_chunks'],1)
        self.assertFalse(reply['eos_reached'])
        reply=generation.generate(Model(),Codec(),'P',family='hnet_gpt',max_new_tokens=3)
        self.assertTrue(reply['eos_reached'])
        self.assertEqual(reply['measurements']['special_completion_tokens'],1)

    def test_zero_context_raises_specific_error_without_loading_model(self):
        model=SimpleNamespace(config=SimpleNamespace(n_positions=2))
        with self.assertRaises(generation.ContextLimitError):
            generation.generate(model,Codec(),'long',family='gpt2',max_new_tokens=5)

    def test_online_skips_finished_and_preserves_unfinished_attempt(self):
        session=self.prepare()
        self.episode(session,'place_table',10,success=True)
        self.episode(session,'place_table',20,status='technical_error')
        rollout=importlib.import_module('shared.experiment_tools.report_rollout')
        calls=[]
        def fake_rollout(s,env,*,task_name,seed,**kwargs):
            calls.append((task_name,seed));path=self.episode(s,task_name,seed)
            return json.loads(path.read_text())
        with patch.object(report,'load_model'),patch('shared.environment.create_environment',return_value=object()), \
             patch.object(rollout,'run_episode',side_effect=fake_rollout),redirect_stdout(io.StringIO()):
            report.online(session)
            self.assertEqual(len(calls),9)
            report.online(session)
            self.assertEqual(len(calls),9)
        self.assertEqual(len(list((session.run_dir/'technical_attempts').glob('*.json'))),1)
        self.assertEqual(len(report.tables(session)['episodes']),10)

    def test_offline_resumes_after_a_batch_and_never_repeats_completed_work(self):
        session=self.prepare()
        session.model=SimpleNamespace(config=SimpleNamespace(n_positions=128,ratio_loss_weight=0.))
        primitive=importlib.import_module('shared.experiment_tools.section_training')
        tokenize=importlib.import_module('tasks.03_train_gpt2.src.tokenizer')
        calls=[]
        def score(*args,**kwargs):
            calls.append(1)
            if len(calls)==2:raise KeyboardInterrupt()
            return dict(reasoning_tokens=9,action_tokens=1,reasoning_loss=2.,action_loss=1.,
                token_loss=1.9,target_tokens=10,ratio_loss=0.,input_symbols=20,dynamic_chunks=20,loss_unit='token_or_eos')
        with patch.object(report,'load_model'),patch.object(tokenize,'encode_example',return_value={}), \
             patch.object(primitive,'measure',side_effect=score),redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):report.offline(session)
            report.offline(session)
            count=len(calls);report.offline(session)
        self.assertEqual(count,6)  # five successful task batches plus one interrupted batch
        self.assertEqual(len(calls),count)
        self.assertEqual(len(session.offline_metrics),6)

    def test_offline_refreshes_legacy_cached_encoder_and_keeps_action_supervision(self):
        session=self.prepare()
        session.model=SimpleNamespace(config=SimpleNamespace(n_positions=128,ratio_loss_weight=0.))
        class CharacterTokenizer:
            def encode(self,text):
                return SimpleNamespace(ids=[ord(c)+4 for c in text],
                                       offsets=[(i,i+1) for i in range(len(text))])
        session.tokenizer=CharacterTokenizer()
        primitive=importlib.import_module('shared.experiment_tools.section_training')
        tokenize=importlib.import_module('tasks.03_train_gpt2.src.tokenizer')
        def legacy_encoder(example,tokenizer,context=2048):
            raise AssertionError('The cached legacy encoder must never be called.')
        checked=[]
        def score(model,rows,**kwargs):
            row=rows[0]
            self.assertEqual(sum(row['action_mask']),2)  # both characters of DO
            self.assertFalse(any(row['action_mask'][:row['prompt_tokens']]))
            self.assertFalse(row['action_mask'][-1])  # EOS is not an action name
            checked.append(row['id'])
            return dict(reasoning_tokens=9,action_tokens=2,reasoning_loss=2.,action_loss=1.,
                token_loss=20/11,target_tokens=11,ratio_loss=0.,input_symbols=20,
                dynamic_chunks=20,loss_unit='token_or_eos')
        with patch.object(report,'load_model'),patch.object(tokenize,'encode_example',legacy_encoder), \
             patch.object(primitive,'measure',side_effect=score),redirect_stdout(io.StringIO()):
            output=report.offline(session)
        self.assertEqual(checked,report.TASKS)
        self.assertEqual(output[0]['action_tokens'],10)

    def test_encoder_reload_never_falls_back_to_missing_action_mask(self):
        tokenize=importlib.import_module('tasks.03_train_gpt2.src.tokenizer')
        def legacy(example,tokenizer,context=2048):return {}
        with patch.object(tokenize,'encode_example',legacy), \
             patch.object(report.importlib,'reload',return_value=tokenize):
            with self.assertRaisesRegex(RuntimeError,'несовместимый код токенизации'):
                report._gpt_encoder()

    def test_figures_and_tables_export_without_any_inference(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        session=self.prepare()
        for task in report.TASKS:
            self.episode(session,task,10,success=True)
            self.episode(session,task,20)
        with patch.object(report,'load_model',side_effect=AssertionError('No model allowed')), \
             patch.object(plt,'show'),redirect_stdout(io.StringIO()):
            paths=figures.plot(session)
            behavior=report.behavior(session,task='place_table',world=10)
        self.assertEqual(len(paths),7)
        self.assertTrue(all(Path(p).stat().st_size>1000 for p in paths))
        self.assertEqual(len(list((session.run_dir/'figures').glob('*.pdf'))),7)
        self.assertEqual(behavior.iloc[0]['reasoning'],'é')
        self.assertEqual(len(list((session.run_dir/'tables').glob('*.csv'))),6)


class NotebookTests(unittest.TestCase):
    def test_experiments_and_templates_use_report_contract(self):
        root=Path(__file__).resolve().parents[1]
        experiments=[];templates=[]
        for stage in ('03_train_gpt2','04_train_hnet','05_train_hnet_gpt'):
            base=root/'tasks'/stage
            experiments.extend(p.parent for p in (base/'experiments').glob('*/experiment.yaml'))
            templates.append(base/'templates/experiment')
        hse_ai = [p for p in experiments if p.name.endswith('_hse_ai')]
        self.assertCountEqual([p.name for p in hse_ai], [
            '20261216_001_gpt2_10m_kaggle_hse_ai',
            '20261216_001_hnet_10m_kaggle_hse_ai',
        ])
        self.assertEqual(len(experiments) - len(hse_ai), 6)
        self.assertFalse(any('smoke' in p.name for p in experiments))
        self.assertFalse(any('hnet_10m' in p.name and p not in hse_ai for p in experiments))
        for exp in experiments+templates:
            cfg=yaml.safe_load((exp/'experiment.yaml').read_text())
            self.assertEqual(cfg['evaluation']['tasks'],report.TASKS)
            self.assertEqual(cfg['evaluation']['evaluation_split'],'test')
            self.assertIsNone(cfg['evaluation']['world_limit'])
            books=list(exp.glob('02_evaluate*.ipynb'));self.assertEqual(len(books),1)
            n=json.loads(books[0].read_text())
            for cell in n['cells']:
                if cell['cell_type']=='code':
                    if exp in templates or exp in hse_ai:
                        self.assertEqual(cell['outputs'],[]);self.assertIsNone(cell['execution_count'])
                    source=''.join(cell['source']);compile(source,str(books[0]),'exec')
                    self.assertNotIn('show_replays',source)
                    self.assertNotIn('world_replay',source)
                    self.assertNotIn('benchmark.comparison',source)
            api=runpy.run_path(str(exp/'scripts/evaluate.py'))
            self.assertIs(api['prepare'],report.prepare)


if __name__=='__main__':unittest.main()
