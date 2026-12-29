"""H-Net + GPT-2 checkpoints; the same saved test examples, gameplay and replays as GPT-2."""
from copy import deepcopy
import importlib
import json
from pathlib import Path

import torch

from shared.responses import parse_response
from shared.experiment_tools.results import inference_source
from shared.experiment_tools import prompting, section_loss
from . import storage, workflow, model as model_code
from .byte_codec import ByteCodec, encode_example

base = importlib.import_module('tasks.03_train_gpt2.src.evaluation_workflow')
presentation = importlib.import_module('tasks.03_train_gpt2.src.presentation')
prompts = workflow.prompts


def prepare(settings):
    settings = deepcopy(settings)
    for key in ('batch_size', 'num_threads', 'max_new_tokens', 'examples_per_task'):
        if type(settings.get(key)) is not int or settings[key] <= 0:
            raise ValueError(f'{key} must be a positive integer.')
    tasks = settings.get('tasks')
    limits = settings.setdefault('task_limits', dict(base.TASK_LIMITS))
    if (not isinstance(tasks, list) or not tasks or len(set(tasks)) != len(tasks)
            or any(t not in base.TASK_LIMITS or type(limits.get(t)) is not int or limits[t] <= 0 for t in tasks)):
        raise ValueError('Choose distinct supported tasks and positive decision limits.')
    if settings.get('checkpoint') not in ('best', 'final'):
        raise ValueError('checkpoint must be best or final.')
    settings['device'] = storage.choose_device(settings.get('device', 'auto'))
    source, manifest = storage.resolve_training_run(settings.get('training_run', 'latest'))
    settings['loss'] = section_loss.validate(manifest.get('loss'))
    for relative, expected in manifest['snapshots'].items():
        if storage.sha256(source / relative) != expected:
            raise ValueError(f'Training snapshot changed: {relative}')
    frozen_prompt = prompting.from_run(source, manifest)
    if frozen_prompt is None and storage.sha256(prompts.builder_path(manifest['input_format'])) != manifest['input_builder_sha256']:
        raise ValueError('Prompt builder differs from training.')
    for relative, expected in manifest['source_code'].items():
        # Check all archived source copies, while allowing the local run manager,
        # importer and reporting code to evolve independently of model semantics.
        if storage.sha256(source / 'source_code' / relative) != expected:
            raise ValueError(f'Saved source code changed: {relative}')
        inference_code = inference_source(relative, 'hnet_gpt')
        if frozen_prompt and relative.startswith('shared/prompt_formats/'):
            inference_code = False
        if (inference_code
                and storage.sha256(storage.PROJECT_ROOT / relative) != expected):
            raise ValueError(f'H-Net + GPT-2/environment code differs from training: {relative}')
    checkpoint = source / 'checkpoints' / settings['checkpoint']
    files = {p: h for p, h in manifest['checkpoint_files'].items()
             if Path(p).parent == checkpoint.relative_to(source)}
    if not files:
        raise ValueError('Selected checkpoint has no recorded files.')
    for relative, expected in files.items():
        if storage.sha256(source / relative) != expected:
            raise ValueError(f'Checkpoint changed: {relative}')
    worlds = base.select_worlds(manifest, settings)
    examples = base.select_examples(source, settings, worlds)
    split = settings['evaluation_split']
    run = storage.new_run('evaluation', settings)
    storage.update_manifest(run, status='prepared', training_run=source.name,
        training_run_path=str(source), checkpoint=settings['checkpoint'], checkpoint_files=files,
        training_manifest_sha256=storage.sha256(source / 'manifest.json'), world_seeds=worlds,
        heldout_source_worlds=manifest['world_split']['test'], input_format=manifest['input_format'], prompt=manifest.get('prompt'),
        training_implementation=manifest['implementation'], evaluation_implementation=model_code.architecture.IMPLEMENTATION,
        test_examples=len(examples) if split == 'test' else 0, encoding='utf8_bytes', loss_unit='byte_or_eos',
        selected_source_worlds=manifest['world_split'][split],
        evaluation_split=split, offline_scope=settings['offline_scope'],
        evaluation_examples=len(examples), diagnostic_only=split != 'test')
    print(f'H-Net + GPT-2: {source.name}; checkpoint={settings["checkpoint"]}; device={settings["device"]}\n'
          f'Split: {split.upper()}; gameplay: {worlds} × {tasks}; offline: {len(examples)} saved examples.')
    return base.EvaluationSession(manifest['variant'], run, settings, source, manifest, checkpoint, examples, worlds, prompt_builder=frozen_prompt)


def load_model(session):
    if session.model is None:
        torch.set_num_threads(session.settings['num_threads'])
        session.model = model_code.HNetGPTLM.from_pretrained(session.checkpoint_dir).to(session.settings['device']).eval()
        session.tokenizer = ByteCodec.from_file(session.checkpoint_dir / 'byte_codec.json')


def offline(session):
    if session.offline_metrics:
        raise ValueError('Offline evaluation already completed; start a new evaluation.')
    try:
        load_model(session)
        storage.update_manifest(session.run_dir, status='evaluating_offline')
        metrics, predictions = [], []
        # Per-task groups cover the test set exactly once; aggregate sufficient statistics.
        for task in sorted({e['task'] for e in session.test_examples}):
            examples = [e for e in session.test_examples if e['task'] == task]
            rows = [encode_example(e, session.model.config.n_positions) for e in examples]
            print(f'Offline {task}: {len(rows)} examples...', flush=True)
            result = workflow.measure(session.model, rows, batch_size=session.settings['batch_size'],
                                      device=session.settings['device'], loss_spec=session.settings['loss'])
            metrics.append(dict(task=task, examples=len(rows), **result))
        targets = sum(r['target_tokens'] for r in metrics)
        chunks = sum(r['dynamic_chunks'] for r in metrics)
        symbols = sum(r['input_symbols'] for r in metrics)
        sums = dict(reasoning_tokens=sum(r['reasoning_tokens'] for r in metrics),
            action_tokens=sum(r['action_tokens'] for r in metrics),
            reasoning_sum=sum(r['reasoning_loss']*r['reasoning_tokens'] for r in metrics),
            action_sum=sum(r['action_loss']*r['action_tokens'] for r in metrics))
        ratio = sum(r['ratio_loss']*r['target_tokens'] for r in metrics)/targets
        aggregate = dict(task='all', examples=len(session.test_examples),
            input_symbols=symbols, dynamic_chunks=chunks, symbols_per_chunk=symbols / chunks,
            loss_unit='byte_or_eos',
            **section_loss.metrics(sums, session.settings['loss'], ratio, session.model.config.ratio_loss_weight))
        metrics.insert(0, aggregate)
        for task in session.settings['tasks']:
            examples = [e for e in session.test_examples if e['task'] == task]
            for e in examples[:session.settings['examples_per_task']]:
                generated = workflow.primitives.generate_reply(session.model, session.tokenizer, e['prompt'],
                    max_new_tokens=session.settings['max_new_tokens'])
                expected = parse_response(e['completion'], allow_format_repair=False)
                actual = parse_response(generated['response'], allow_format_repair=False)
                predictions.append(dict(id=e['id'], task=task, prompt=e['prompt'], expected=e['completion'],
                    generated=generated['response'], valid_xml=actual['valid'],
                    expected_action=expected['predicted_action'], predicted_action=actual['predicted_action'],
                    teacher_action_match=bool(actual['valid'] and actual['predicted_action'] == expected['predicted_action']),
                    prompt_bytes=len(e['prompt'].encode()), response_bytes=len(generated['response'].encode()),
                    prompt_tokens=generated['prompt_tokens'], completion_tokens=generated['completion_tokens']))
        storage.save_json(session.run_dir / 'offline_metrics.json', metrics)
        storage.save_json(session.run_dir / 'predictions.json', predictions)
        session.offline_metrics, session.predictions = metrics, predictions
        storage.update_manifest(session.run_dir, status='offline_complete')
        return metrics, predictions
    except BaseException as exc:
        base._failed(session, exc)
        raise


def online(session):
    load_model(session)
    # The common rollout calls model.generate with the same prompt builder,
    # world validation, XML parser, decision limits and action execution as GPT-2.
    rows = base.evaluate_online(session)
    for path in session.episode_paths:
        episode = json.loads(path.read_text())
        episode.update(model_family='hnet_gpt', encoding='utf8_bytes')
        storage.save_json(path, episode)
    return rows


def show_replays(session, limit=3):
    from IPython.display import display
    import pandas as pd
    replay = importlib.import_module('tasks.03_train_gpt2.src.replay')
    selected = session.episode_paths if limit is None else session.episode_paths[:limit]
    for path in selected:
        episode = json.loads(path.read_text())
        print(f'H-Net + GPT-2 {session.variant} · {episode["task"]} · мир {episode["environment_seed"]}')
        print(episode['summary'])
        display(replay.world_replay(episode, path.with_suffix('.html')))
        display(pd.DataFrame([dict(step=s['decision_index'], action=s['predicted_action'],
            reasoning=s.get('reasoning'), position=s['state_after']['position'],
            wood=s['state_after']['inventory']['wood'], error=s.get('error')) for s in episode['steps']]))
    print(f'Все {len(session.episode_paths)} JSON/HTML эпизодов: {session.run_dir / "episodes"}')


finish = base.finish_evaluation
show_results = presentation.show_online_results
list_training_runs = storage.list_runs
