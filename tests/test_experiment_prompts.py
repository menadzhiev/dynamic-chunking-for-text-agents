"""Independent prompts, public causal inputs, frozen evaluation and portable bundles."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml
from shared.experiment_tools import config, datasets, packaging, prompting, portable_data
from shared.experiment_tools import evaluation as diagnostics
from shared.experiment_tools.io import save_json, sha256, write_rows

R = config.PROJECT_ROOT


def builder_source(prefix):
    return f'''PREFIX = {prefix!r}
def build_prompt(instruction, observation, history=(), *, history_steps=5):
    assert all('map' not in s['state_before'] and 'entities' not in s['state_after'] for s in history)
    assert all('final_response' not in s and 'messages' not in s for s in history)
    return PREFIX + '|' + instruction + '|' + observation + '|past=' + ','.join(s['observation'] for s in history)
'''


def raw_dataset(root):
    d = root / 'raw'
    d.mkdir()
    worlds = dict(train=[11], validation=[12], test=[13])
    sources, contexts = [], []
    for split, seeds in worlds.items():
        rows = []
        for world in seeds:
            key = prompting.trajectory_id('place_table', world, 0)
            steps = []
            for index in range(1, 4):
                state = dict(position=[8, 8], facing='LEFT', health=9, inventory=dict(wood=0),
                             map='HIDDEN_MAP', entities='HIDDEN_ENTITY')
                steps.append(dict(decision_index=index, observation=f'OBS_{index}',
                    reasoning=f'REASONING_SECRET_{index}', predicted_action='DO', executed_action='DO',
                    reward=0, state_before=state, state_after=state,
                    messages=['HIDDEN_NATIVE_THINKING'], final_response=f'TARGET_SECRET_{index}'))
                rows.append(dict(id=f'{world}_{index}', task='place_table', environment_seed=world,
                    generation_seed=0, decision_index=index, context=dict(trajectory_id=key),
                    completion='<reasoning>Get wood.</reasoning><action>DO</action>'))
            contexts.append(dict(trajectory_id=key, task='place_table', environment_seed=world,
                generation_seed=0, instruction='Place a crafting table.', steps=[prompting.public_step(s) for s in steps]))
            sources.append(dict(task='place_table', environment_seed=world, generation_seed=0,
                model='fixture', review_status='pending', examples=3,
                training_format=dict(prompt='cmc.context.v2', history_steps=5, loss_on='completion', target='reasoning_then_action')))
        write_rows(d / f'{split}.jsonl', rows)
    write_rows(d / 'contexts.jsonl', contexts)
    save_json(d / 'sources.json', sources)
    save_json(d / 'world_split.json', worlds)
    m = dict(schema=prompting.CONTEXT_SCHEMA, input_format=prompting.CONTEXT_FORMAT,
        dataset_id='raw-fixture', trajectories=3, history_steps=5, world_split=worlds,
        example_counts=dict(train=3, validation=3, test=3), world_counts=dict(train=1, validation=1, test=1),
        split_settings=dict(split_seed=42, validation_fraction=.1, test_fraction=.2),
        files={p.name: sha256(p) for p in d.iterdir()})
    save_json(d / portable_data.MANIFEST, m)
    archive = root / 'dataset.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for p in d.iterdir():z.write(p, p.name)
    return archive


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.archive = raw_dataset(self.root)
        config._active.set(None)
        self.addCleanup(lambda: config._active.set(None))

    def experiment(self, family='gpt2', prefix='A'):
        stage = config.STAGES[family]
        tmp = tempfile.TemporaryDirectory(prefix='test_prompt_', dir=R / 'tasks' / stage / 'experiments')
        self.addCleanup(tmp.cleanup)
        exp = Path(tmp.name)
        shutil.copytree(R / 'tasks' / stage / 'templates/experiment', exp, dirs_exist_ok=True)
        cfg = yaml.safe_load((exp / 'experiment.yaml').read_text())
        cfg['data']['archive'] = str(self.archive)
        cfg['training'].update(device='cpu', num_threads=1)
        cfg['evaluation'].update(device='cpu', max_new_tokens=4, evaluation_split='train', world_limit=1)
        if family == 'gpt2':
            cfg['model']['overrides'] = dict(n_embd=32, n_head=2, n_inner=64, n_layer=1,
                vocab_size=512, n_positions=512, n_ctx=512)
        else:
            cfg['model']['overrides'] = dict(arch_layout=['m1', ['G1' if family == 'hnet_gpt' else 'T1'], 'm1'], d_model=[32, 64],
                d_intermediate=[0, 128], n_positions=512,
                attn_cfg=dict(num_heads=[1, 2], rotary_emb_dim=[32, 32], window_size=[-1, -1]),
                ssm_cfg=dict(d_conv=4, expand=2, d_state=4, chunk_size=16))
        (exp / 'experiment.yaml').write_text(yaml.safe_dump(cfg))
        (exp / 'scripts/prompt.py').write_text(builder_source(prefix))
        return exp

    def test_parallel_experiments_render_different_inputs_from_the_same_archive(self):
        a, b = self.experiment(prefix='A'), self.experiment(prefix='B')
        original = sha256(self.archive)
        with ThreadPoolExecutor(2) as pool:
            data_a, data_b = list(pool.map(lambda p: datasets.prepare(config.load(p)), [a, b]))
        for split in portable_data.SPLITS:
            self.assertEqual([r['id'] for r in data_a['parts'][split]], [r['id'] for r in data_b['parts'][split]])
            self.assertEqual([r['completion'] for r in data_a['parts'][split]], [r['completion'] for r in data_b['parts'][split]])
            self.assertTrue(all(r['prompt'].startswith('A|') for r in data_a['parts'][split]))
            self.assertTrue(all(r['prompt'].startswith('B|') for r in data_b['parts'][split]))
        self.assertNotEqual(data_a['manifest']['dataset_id'], data_b['manifest']['dataset_id'])
        self.assertEqual(original, sha256(self.archive))
        self.assertEqual(data_a['prompt_builder'].build('i', 'o'), 'A|i|o|past=')

    def test_only_prior_public_steps_are_visible_and_offline_matches_online_builder(self):
        exp = self.experiment()
        data = datasets.prepare(config.load(exp))
        prompts = [r['prompt'] for r in data['parts']['train']]
        self.assertTrue(prompts[0].endswith('past='))
        self.assertTrue(prompts[1].endswith('past=OBS_1'))
        self.assertTrue(prompts[2].endswith('past=OBS_1,OBS_2'))
        self.assertNotIn('OBS_3', prompts[1])
        self.assertNotIn('HIDDEN', ''.join(prompts))
        with zipfile.ZipFile(self.archive) as z:
            context = json.loads(z.read('contexts.jsonl').splitlines()[0])
        builder = data['prompt_builder']
        for index, text in enumerate(prompts):
            self.assertEqual(builder.build(context['instruction'], context['steps'][index]['observation'],
                                            context['steps'][:index]), text)

    def test_cache_tracks_code_and_history_and_refuses_training_stale_inputs(self):
        exp = self.experiment()
        cfg = config.load(exp)
        first = datasets.prepare(cfg)
        (exp / 'scripts/prompt.py').write_text(builder_source('CHANGED'))
        with self.assertRaisesRegex(ValueError, 'изменился после подготовки'):
            prompting.check_prepared(cfg, first)
        second = datasets.prepare(cfg)
        self.assertNotEqual(first['directory'], second['directory'])
        self.assertTrue(second['parts']['train'][0]['prompt'].startswith('CHANGED'))
        cfg['prompt']['history_steps'] = 0
        third = datasets.prepare(cfg)
        self.assertNotEqual(second['directory'], third['directory'])
        self.assertTrue(third['parts']['train'][-1]['prompt'].endswith('past='))
        self.assertEqual(first['prompt_builder'].build('i', 'o'), 'A|i|o|past=')

    def test_default_experiment_prompt_preserves_current_format(self):
        module = importlib.import_module('shared.prompt_formats.agent_prompt')
        from test_gpt2_agent_prompt import observation
        for stage in config.STAGES.values():
            path = R / 'tasks' / stage / 'templates/experiment/scripts/prompt.py'
            builder = prompting.load_builder(path)
            self.assertEqual(builder.raw, Path(module.__file__).read_bytes())
            self.assertEqual(builder.build('Place a crafting table.', observation()),
                             module.build_prompt('Place a crafting table.', observation()))

    def test_frozen_prompt_is_used_after_editing_current_file_for_both_models(self):
        for family in config.STAGES:
            with self.subTest(family=family):
                exp = self.experiment(family)
                api = runpy.run_path(str(exp / 'scripts/train.py'))
                cfg = api['settings']();data = api['prepare'](cfg)
                session, summary = api['execute'](cfg, data)
                saved = json.loads((session.run_dir / 'manifest.json').read_text())
                self.assertEqual(saved['prompt'], data['prompt_builder'].metadata)
                self.assertEqual((session.run_dir / 'prompt.py').read_bytes(), data['prompt_builder'].raw)
                (exp / 'scripts/prompt.py').write_text(builder_source('EDITED_AFTER_TRAINING'))
                api = runpy.run_path(str(exp / 'scripts/evaluate.py'))
                cfg = api['settings']();evaluation = api['prepare'](cfg)
                self.assertEqual(evaluation.prompt_builder.build('i', 'o'), 'A|i|o|past=')
                # This one-task fixture exercises the diagnostic rollout and replay,
                # while the report entry point evaluates all five tasks together.
                metrics, _ = diagnostics.offline(cfg, evaluation)
                self.assertEqual(metrics[0]['examples'], 3)
                # The online evaluator must pass this same frozen builder to the rollout.
                base = importlib.import_module('tasks.03_train_gpt2.src.evaluation_workflow')
                rollout = importlib.import_module('tasks.03_train_gpt2.src.rollout')
                with patch('importlib.reload', side_effect=lambda m: m), patch('shared.environment.create_environment'), \
                     patch.object(rollout, 'run_episode', return_value=dict(steps=[], summary=dict(
                         stop_reason='step_limit', actions=0, success=False))), \
                     patch.object(rollout.replay, 'world_replay'):
                    diagnostics.online(cfg, evaluation)
                    self.assertIs(rollout.run_episode.call_args.kwargs['prompt_builder'], evaluation.prompt_builder)
                (session.run_dir / 'prompt.py').write_text('raise AssertionError("must never execute")')
                with self.assertRaises(ValueError):
                    api['prepare'](cfg)
                config._active.set(None)

    def test_custom_builder_survives_cloud_bundle_without_local_sources(self):
        exp = self.experiment('hnet', 'CLOUD_CUSTOM')
        file = exp / 'experiment.yaml';m = yaml.safe_load(file.read_text());m['platform'] = 'kaggle'
        file.write_text(yaml.safe_dump(m));cfg = config.load(exp)
        bundle, notebook = packaging.build(cfg)
        n = json.loads(notebook.read_text());bootstrap = ''.join(n['cells'][1]['source'])
        bootstrap = bootstrap.replace('BUNDLE_PATH = ""', f'BUNDLE_PATH = {str(bundle)!r}')
        bootstrap = bootstrap.replace('Path("/kaggle/working/cmc-test-assignment")', f'Path({str(self.root / "cloud")!r})')
        harness = self.root / 'cloud.py'
        harness.write_text(bootstrap + '''
import runpy
api=runpy.run_path(str(EXPERIMENT_DIR/'scripts/train.py'))
cfg=api['settings']();data=api['prepare'](cfg)
assert data['parts']['train'][0]['prompt'].startswith('CLOUD_CUSTOM|')
assert data['manifest']['example_counts']==dict(train=3,validation=3,test=3)
print('CUSTOM_CLOUD_OK')
''')
        result = subprocess.run([sys.executable, str(harness)], cwd=self.root,
            env={**os.environ, 'PYTHONPATH': ''}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('CUSTOM_CLOUD_OK', result.stdout)


if __name__ == '__main__': unittest.main()
