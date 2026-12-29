"""Portable experiment data, cloud bundles and result integrity."""
from copy import deepcopy
import base64
from pathlib import Path
import hashlib
import importlib
from itertools import product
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
from shared.experiment_tools import config, datasets, packaging, portable_data, report_evaluation, results
from shared.experiment_tools import evaluation as diagnostics
from shared.experiment_tools.io import save_json, sha256, write_rows
from shared import prompt_formats

R = config.PROJECT_ROOT


def dataset(root, *, test_tasks=('place_table',)):
    d = root / 'data'
    d.mkdir()
    worlds = dict(train=[11, 14], validation=[12], test=[13])
    sources = []
    for split, seeds in worlds.items():
        rows = []
        tasks = test_tasks if split == 'test' else ('place_table',)
        for seed, task in product(seeds, tasks):
            rows.append(dict(id=f'{split}_{seed}_{task}', task=task, environment_seed=seed,
                generation_seed=0, decision_index=1, prompt='Goal: wood.\n',
                completion='<reasoning>Get wood.</reasoning><action>DO</action>'))
            sources.append(dict(task=task, environment_seed=seed, generation_seed=0,
                model='fixture', review_status='pending', examples=1,
                training_format=dict(prompt=prompt_formats.AGENT_FORMAT, history_steps=5,
                                     loss_on='completion', target='reasoning_then_action')))
        write_rows(d / f'{split}.jsonl', rows)
    save_json(d / 'sources.json', sources)
    save_json(d / 'world_split.json', worlds)
    m = dict(schema=portable_data.SCHEMA, dataset_id='fixture', trajectories=len(sources),
        input_format=prompt_formats.AGENT_FORMAT,
        input_builder_sha256=sha256(prompt_formats.builder_path(prompt_formats.AGENT_FORMAT)),
        world_split=worlds, example_counts=dict(train=2, validation=1, test=len(test_tasks)),
        split_settings=dict(split_seed=42, validation_fraction=.1, test_fraction=.2),
        files={p.name: sha256(p) for p in d.iterdir()})
    save_json(d / portable_data.MANIFEST, m)
    archive = root / 'dataset.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for p in d.iterdir():z.write(p, p.name)
    return archive


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        config._active.set(None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: config._active.set(None))
        self.root = Path(self.tmp.name).resolve()

    def cfg(self):
        archive = dataset(self.root)
        return dict(archive=archive, directory=self.root / 'experiment', training=dict(epochs=1),
                    data=dict(tasks=None, worlds=dict(train=None, validation=None, test=None)))

    def test_same_zip_and_saved_worlds_for_full_dataset_and_selection(self):
        cfg = self.cfg()
        before = sha256(cfg['archive'])
        all_data = datasets.prepare(cfg)
        self.assertEqual(all_data['manifest']['example_counts'], dict(train=2, validation=1, test=1))
        cfg['data']['worlds']['train'] = [11]
        selected = datasets.prepare(cfg)
        self.assertEqual(selected['manifest']['world_split'], dict(train=[11], validation=[12], test=[13]))
        self.assertEqual(selected['manifest']['source_world_split']['train'], [11, 14])
        self.assertEqual(selected['manifest']['trajectories'], 3)
        self.assertEqual(datasets.prepare(cfg)['directory'], selected['directory'])
        self.assertEqual(sha256(cfg['archive']), before)
        # An excluded training world still cannot be used for held-out testing.
        evaluation = importlib.import_module('tasks.03_train_gpt2.src.evaluation_workflow')
        with self.assertRaisesRegex(ValueError, 'cannot use'):
            evaluation.select_worlds(selected['manifest'], dict(world_seeds=[14]))
        cfg['data']['worlds']['train'] = [13]
        with self.assertRaisesRegex(ValueError, 'исходной части'):
            datasets.prepare(cfg)

    def test_stage02_exports_one_zip_without_an_unpacked_copy(self):
        cfg=self.cfg()
        data=datasets.prepare(cfg)
        parts=data['parts']
        sources=json.loads((data['directory']/'sources.json').read_text())
        for i, source in enumerate(sources):
            path=self.root/f'source_{i}.json';path.write_text('{}')
            source.update(path=str(path),sha256=sha256(path),success=True,stop_reason='success')
        splitter=importlib.import_module('tasks.02_prepare_dataset.scripts.dataset_split')
        ratios=dict(train=.5,validation=.25,test=.25)
        world_rows,task_rows=splitter.reports(parts,ratios)
        prepared=dict(examples=[r for rows in parts.values() for r in rows],sources=sources,
            partitions=parts,world_split=data['manifest']['world_split'],world_rows=world_rows,
            task_rows=task_rows,plan=dict(ratios=ratios,assignment_sha256='fixture'),
            input_builder_sha256=data['manifest']['input_builder_sha256'],
            split_settings=dict(split_seed=42,validation_fraction=.25,test_fraction=.25))
        exporter=importlib.import_module('tasks.02_prepare_dataset.scripts.export_dataset')
        target=self.root/'exports/dataset.zip'
        archive,m=exporter.export_dataset(target,prepared=prepared)
        self.assertTrue(archive.is_file());self.assertFalse(archive.with_suffix('').exists())
        self.assertEqual(exporter.export_dataset(target,prepared=prepared)[1],m)
        cfg['archive']=archive
        self.assertEqual(datasets.prepare(cfg)['manifest']['example_counts'],dict(train=2,validation=1,test=1))
        first,m1=exporter.export_dataset(prepared=prepared,export_dir=self.root/'dated')
        before=sha256(first)
        second,m2=exporter.export_dataset(prepared=prepared,export_dir=self.root/'dated')
        self.assertTrue(first.name.endswith('_001.zip'))
        self.assertTrue(second.name.endswith('_002.zip'))
        self.assertEqual(m1['dataset_id'],m2['dataset_id'])
        self.assertEqual((m1['export_index'],m2['export_index']),(1,2))
        self.assertEqual(sha256(first),before)
        cfg['archive']=second
        self.assertEqual(datasets.prepare(cfg)['manifest']['example_counts'],dict(train=2,validation=1,test=1))


    def test_daily_export_name_uses_maximum_index_without_reusing_gaps(self):
        exporter=importlib.import_module('tasks.02_prepare_dataset.scripts.export_dataset')
        d=self.root/'exports';d.mkdir()
        def name():return exporter.next_export_path(d,export_date='2026-11-18')[0].name
        self.assertEqual(name(),'cmc_dataset_2026-11-18_001.zip')
        (d/name()).touch()
        self.assertEqual(name(),'cmc_dataset_2026-11-18_002.zip')
        (d/'cmc_dataset_2026-11-18_007.zip').touch()
        (d/'cmc_dataset_2026-11-17_099.zip').touch()
        (d/'other.zip').touch()
        self.assertEqual(name(),'cmc_dataset_2026-11-18_008.zip')

    def test_tampered_dataset_cache_is_rejected(self):
        cfg = self.cfg()
        data = datasets.prepare(cfg)
        (data['directory'] / 'train.jsonl').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            datasets.prepare(cfg)

    def _run(self, name='run_fixture', family='gpt2', size='5m'):
        p = self.root / 'source' / name
        p.mkdir(parents=True)
        save_json(p / 'manifest.json', dict(schema_version=f'cmc.{family}_run.v1', model_family=family,
            run_id=name, phase='training', variant=size, status='completed', experiment_id='experiment',
            created_at='2026-11-18T00:00:00+00:00'))
        for file, content in [('data/train.jsonl', b'{}\n'), ('checkpoints/best/model.pt', b'weights'),
                              ('source_code/shared/model.py', b'code')]:
            target = p / file;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
        m=json.loads((p/'manifest.json').read_text())
        m.update(snapshots={'data/train.jsonl':sha256(p/'data/train.jsonl')},
            checkpoint_files={'checkpoints/best/model.pt':sha256(p/'checkpoints/best/model.pt')},
            source_code={'shared/model.py':sha256(p/'source_code/shared/model.py')})
        save_json(p/'manifest.json',m)
        return p

    def test_result_export_auto_import_idempotence_and_no_overwrite(self):
        config.activate(self.root/'experiment', 'gpt2', '5m')
        source=self._run()
        archive=results.export_run(source,self.root/'experiment/imports')
        target=results.import_pending('gpt2','5m')[0]
        self.assertEqual(target,self.root/'experiment/runs'/source.name)
        before=(target/'checkpoints/best/model.pt').stat().st_mtime_ns
        self.assertEqual(results.resolve('gpt2','5m','latest',self.root/'unused')[0],target)
        self.assertEqual(before,(target/'checkpoints/best/model.pt').stat().st_mtime_ns)
        (target/'checkpoints/best/model.pt').write_bytes(b'local changes')
        with self.assertRaisesRegex(ValueError,'Контрольная сумма'):
            results.import_archive(archive,'gpt2','5m')
        self.assertEqual((target/'checkpoints/best/model.pt').read_bytes(),b'local changes')

    def test_result_import_checks_model_experiment_and_paths(self):
        config.activate(self.root/'experiment','hnet','10m')
        source=self._run(family='hnet',size='10m')
        archive=results.export_run(source,self.root/'packages')
        self.assertEqual(results.import_archive(archive,'hnet','10m').name,source.name)
        with self.assertRaises(ValueError):results.import_archive(archive,'gpt2','10m')
        config.activate(self.root/'another','hnet','10m')
        with self.assertRaisesRegex(ValueError,'другому эксперименту'):
            results.import_archive(archive,'hnet','10m')
        evil=self.root/'unsafe.zip'
        with zipfile.ZipFile(evil,'w') as z:z.writestr('../escape',b'bad')
        with self.assertRaisesRegex(ValueError,'Недопустимый путь'):
            results.import_archive(evil,'hnet','10m')
        self.assertFalse((self.root/'escape').exists())

    def test_results_prefix_keeps_the_run_id_and_default_naming(self):
        source = self._run(size='10m')
        destination = self.root / 'results'
        regular = results.export_run(source, destination)
        self.assertEqual(regular.name, 'results_gpt2_10m_run_fixture.zip')
        tagged = results.export_run(source, destination, filename_prefix='results_gpt2_10m_hse_ai')
        self.assertEqual(tagged.name, 'results_gpt2_10m_hse_ai_run_fixture.zip')
        restored = results.import_archive(tagged, 'gpt2', '10m', self.root / 'restored')
        self.assertEqual(restored.name, source.name)
        with self.assertRaises(ValueError):
            results.export_run(source, destination, filename_prefix='../outside')

    def test_bundle_is_standalone_and_preserves_cloud_notebook_edits(self):
        # Build under the project, so the same relative layout is exercised as real experiments.
        base=R/'tasks/04_train_hnet/experiments'
        with tempfile.TemporaryDirectory(prefix='test_',dir=base) as temporary:
            exp=Path(temporary)
            shutil.copytree(R/'tasks/04_train_hnet/templates/experiment',exp,dirs_exist_ok=True)
            cfgfile=exp/'experiment.yaml';m=yaml.safe_load(cfgfile.read_text());m.pop('prompt',None)
            m['platform']='kaggle';m['data']['archive']=str(dataset(self.root));m['model']['size']='10m'
            cfgfile.write_text(yaml.safe_dump(m))
            cfg=config.load(exp)
            cloud=exp/'packages/kaggle/train.ipynb';notebook=json.loads(cloud.read_text())
            notebook['cells'].append(dict(cell_type='markdown',metadata={},source=['My custom note']))
            cloud.write_text(json.dumps(notebook));before=cloud.read_bytes()
            archive,_=packaging.build(cfg)
            first=sha256(archive)
            self.assertEqual(packaging.build(cfg)[0],archive)
            self.assertEqual(sha256(archive),first)
            self.assertEqual(cloud.read_bytes(),before)
            with zipfile.ZipFile(archive) as z:
                self.assertIn('code/shared/experiment_tools/config.py',z.namelist())
                self.assertIn('code/tasks/04_train_hnet/vendor/hnet/models/hnet.py',z.namelist())
                self.assertFalse(any('/runs/' in n or '/tokens/' in n or n.endswith('.pt') for n in z.namelist()))
                self.assertNotIn('code/data/dataset.zip',z.namelist())
                self.assertEqual(base64.b64decode(z.read('code/data/dataset.zip.b64'),validate=True),cfg['archive'].read_bytes())
                manifest=json.loads(z.read('manifest.json'))
            bootstrap=''.join(notebook['cells'][1]['source'])
            bootstrap=bootstrap.replace('BUNDLE_PATH = ""',f'BUNDLE_PATH = {str(archive)!r}')
            bootstrap=bootstrap.replace('Path("/kaggle/working/cmc-test-assignment")',f'Path({str(self.root/"cloud")!r})')
            namespace={}
            # Execute bootstrap in a separate process: no local modules can mask bundle omissions.
            harness=self.root/'bootstrap.py'
            harness.write_text(bootstrap+'\nimport runpy\napi = runpy.run_path(str(EXPERIMENT_DIR / "scripts/train.py"))\ncfg = api["settings"]()\ndata = api["prepare"](cfg)\nassert data["manifest"]["example_counts"]["train"] == 2\nassert cfg["model"]["size"] == "10m"\nprint("BUNDLE_OK")\n')
            result=subprocess.run([sys.executable,str(harness)],cwd=self.root,env={**os.environ,'PYTHONPATH':''},capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('BUNDLE_OK',result.stdout)

    def test_local_entry_points_train_and_evaluate_both_models_on_tiny_fixture(self):
        archive = dataset(self.root, test_tasks=report_evaluation.TASKS)
        for family, stage in config.STAGES.items():
            with self.subTest(family=family), tempfile.TemporaryDirectory(prefix='test_',dir=R/'tasks'/stage/'experiments') as tmp:
                exp=Path(tmp)
                shutil.copytree(R/'tasks'/stage/'templates/experiment',exp,dirs_exist_ok=True)
                m=yaml.safe_load((exp/'experiment.yaml').read_text());m.pop('prompt',None)
                m['data']['archive']=str(archive)
                m['training'].update(device='cpu',num_threads=1)
                m['evaluation'].update(device='cpu',max_new_tokens=4,evaluation_split='train',offline_scope='all',world_limit=1)
                if family=='gpt2':
                    m['model']['overrides']=dict(n_embd=32,n_head=2,n_inner=64,n_layer=1,
                        vocab_size=512,n_positions=512,n_ctx=512)
                else:
                    m['model']['overrides']=dict(arch_layout=['m1',['G1' if family=='hnet_gpt' else 'T1'],'m1'],d_model=[32,64],
                        d_intermediate=[0,128],n_positions=512,
                        attn_cfg=dict(num_heads=[1,2],rotary_emb_dim=[32,32],window_size=[-1,-1]),
                        ssm_cfg=dict(d_conv=4,expand=2,d_state=4,chunk_size=16))
                (exp/'experiment.yaml').write_text(yaml.safe_dump(m))
                train=runpy.run_path(str(exp/'scripts/train.py'))
                cfg=train['settings']();data=train['prepare'](cfg)
                session,summary=train['execute'](cfg,data)
                self.assertEqual(session.run_dir.parent,exp/'runs')
                self.assertEqual(summary['optimizer_steps'],1)
                saved=json.loads((session.run_dir/'manifest.json').read_text())
                self.assertEqual(saved['experiment_id'],exp.name)
                self.assertEqual(saved['model_family'],family)
                ev=runpy.run_path(str(exp/'scripts/evaluate.py'))
                cfg=ev['settings']()
                # Only the diagnostic API permits evaluation on training worlds.
                evaluation=diagnostics.prepare(cfg)
                metrics,predictions=diagnostics.offline(cfg,evaluation)
                self.assertEqual(evaluation.run_dir.parent,exp/'evaluations')
                self.assertEqual(metrics[0]['examples'],2)
                self.assertEqual(evaluation.world_seeds,[11])
                self.assertEqual(evaluation.settings['evaluation_split'],'train')
                self.assertTrue(metrics[0]['loss']>0)
                held_out = ev['prepare'](cfg)
                self.assertEqual(held_out.world_seeds, [13])
                self.assertEqual(held_out.settings['evaluation_split'], 'test')
                summary = ev['offline'](held_out)
                self.assertEqual(summary[0]['examples'], len(report_evaluation.TASKS))
                self.assertGreater(summary[0]['loss'], 0)
                config._active.set(None)

    def test_notebooks_compile_clean_and_defaults_use_one_epoch(self):
        for stage in config.STAGES.values():
            template=R/'tasks'/stage/'templates/experiment'
            cfg=config.load(template)
            self.assertEqual(cfg['training']['epochs'],1)
            for p in template.rglob('*.ipynb'):
                for c in json.loads(p.read_text())['cells']:
                    if c['cell_type']=='code':
                        compile(''.join(c['source']),str(p),'exec')
                        self.assertIsNone(c['execution_count']);self.assertEqual(c['outputs'],[])
            self.assertFalse(list((R/'tasks'/stage).rglob('README*')))


if __name__=='__main__':unittest.main()
