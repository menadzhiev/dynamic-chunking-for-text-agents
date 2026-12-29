"""One experiment's reproducible report evaluation, with restartable checkpoints.

Nothing runs on import. Preparation verifies existing checkpoints; inference starts
only in offline()/online(). Training weights and frozen training data are read-only.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import shutil

from . import config, evaluation, results, section_loss
from .io import read_rows, save_json, sha256, update_manifest
from .report_generation import ratio

SCHEMA = 'cmc.report_evaluation.v1'
TASKS = ['place_table', 'make_wood_pickaxe', 'collect_stone', 'make_stone_pickaxe', 'collect_iron']
LIMITS = dict(zip(TASKS, (50, 75, 100, 125, 150)))
MEASUREMENTS = dict(
    decoding='Greedy; no action filter or XML repair. Complete held-out world pool for every task.',
    failures='Death, step/context limit and invalid response are agent failures; technical attempts are not outcomes.',
    tokens='Native generation counts include BOS/EOS/service symbols; content counts exclude service symbols.',
    fragments='Reasoning/action contents, trimmed; independently encoded, not additive BPE token counts.',
    bytes='UTF-8; dynamic response_bytes counts emitted raw bytes; decoded_response_bytes is stored separately.',
    chunks='Actual outer router selections attributed to source-byte positions in context, not target compression ratio.',
    routing='Continuation routing includes the last text byte measured after selection; EOS is not routed. BOS/service chunks separate.',
    efficiency='Sum source bytes / sum content tokens or attributed chunks; zero denominator means unavailable.',
    context='Full prompt, no truncation. Available output budget may shrink at the context boundary and is recorded.',
    source_volume='Complete prompt counted at every decision, including repeated history; not GPU FLOPs or uncached work.',
    loss='Completion + EOS only; action-name loss separate from reasoning/format/EOS loss. NLL bits per completion byte includes EOS.',
    nll='BPE NLL is for the canonical tokenization, not a sum over all possible segmentations.',
    resume='Completed episodes skipped. An unfinished episode restarts from its initial world; prior attempt retained.',
    coverage='SR is final only after all planned task/world episodes; partial observed SR is separate.',
)


def _read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else default


@contextmanager
def _lock(directory):
    import fcntl
    with (Path(directory)/'.report.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Эта оценка уже выполняется в другом ядре.') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _identity(session):
    manifest = _read(session.run_dir/'manifest.json')
    sources = {p.name: sha256(p) for p in Path(__file__).parent.glob('report_*.py')}
    return dict(schema=SCHEMA, training_manifest_sha256=manifest['training_manifest_sha256'],
        checkpoint=session.settings['checkpoint'], checkpoint_files=manifest['checkpoint_files'],
        tasks=session.settings['tasks'], worlds=session.world_seeds,
        split=session.settings['evaluation_split'], max_new_tokens=session.settings['max_new_tokens'],
        task_limits=session.settings['task_limits'], offline_batch_size=session.settings['batch_size'],
        loss=section_loss.validate(session.settings.get('loss')), greedy=True, seed=42,
        device=session.settings['device'], runtime=manifest.get('runtime'),
        report_sources=sources, measurement_definitions=MEASUREMENTS)


def prepare(cfg, *, resume='latest'):
    """Validate through existing model-specific readers, then restore a compatible report."""
    cfg = deepcopy(cfg)
    cfg['evaluation'].update(tasks=list(TASKS), evaluation_split='test', offline_scope='selected',
        world_seeds=None, world_limit=None, task_limits=dict(LIMITS), allow_interrupted=False)
    session = evaluation.prepare(cfg)
    if session.training_manifest.get('experiment_id') != cfg['directory'].name:
        raise ValueError('Веса относятся к другому эксперименту.')
    if session.training_manifest.get('completed_epochs', 0) < cfg['training']['epochs']:
        raise ValueError('Нужен запуск после полного запланированного обучения, не smoke.')
    identity = _identity(session)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    fresh = session.run_dir
    if resume is not None:
        if resume == 'latest':
            candidates = sorted(fresh.parent.glob('*/manifest.json'), reverse=True)
            candidates = [p.parent for p in candidates if p.parent != fresh
                          and _read(p).get('report_identity') == digest]
        else:
            target = Path(resume).expanduser()
            target = target if target.is_absolute() else fresh.parent/target
            candidates = [target]
            if _read(target/'manifest.json', {}).get('report_identity') != digest:
                shutil.rmtree(fresh)
                raise ValueError('Продолжение невозможно: веса, протокол или код измерений отличаются.')
        if candidates:
            session.run_dir = candidates[0]
            shutil.rmtree(fresh)  # only the just-created, empty validation shell
    session.report_identity = digest
    session.report_cfg = cfg
    session.offline_metrics = _read(session.run_dir/'offline_metrics.json', [])
    session.episode_paths = sorted((session.run_dir/'episodes').glob('*.json'))
    update_manifest(session.run_dir, report_schema=SCHEMA, report_identity=digest, report_protocol=identity)
    save_json(session.run_dir/'measurement_definitions.json', MEASUREMENTS)
    save_json(session.run_dir/'passport.json', passport(session))
    print('Оценка:', session.run_dir, '\nПлан:', len(TASKS)*len(session.world_seeds), 'эпизодов.')
    return session


def passport(session):
    m = session.training_manifest
    summary = _read(session.training_dir/'training_summary.json', {})
    dataset = _read(session.training_dir/'dataset_manifest.json', {})
    checkpoint = _read(session.checkpoint_dir/'training_run.json', {})
    current_budget = checkpoint.get('metrics', {}).get('epoch') == summary.get('epoch_progress', summary.get('completed_epochs'))
    return dict(experiment=m.get('experiment_id'), family=m.get('model_family', 'gpt2'),
        parameters=summary.get('num_parameters'), training_run=session.training_dir.name,
        checkpoint=session.settings['checkpoint'], checkpoint_metrics=checkpoint.get('metrics'),
        initialization=m.get('initialization'), resumed_from=m.get('resumed_from'),
        pretrained_weights=m.get('pretrained_weights'), completed_epochs=m.get('completed_epochs'),
        training_tokens=summary.get('processed_tokens') if current_budget else None,
        training_target_tokens=summary.get('processed_target_tokens') if current_budget else None,
        training_source_bytes=summary.get('processed_source_bytes') if current_budget else None,
        training_seconds=summary.get('training_seconds') if current_budget else None,
        loss=section_loss.validate(m.get('loss')), example_counts=m.get('example_counts'),
        dataset_id=dataset.get('dataset_id'), target_format=m.get('target_format',
            (dataset.get('target_transformation') or {}).get('format', 'cmc.original_reasoning.v1')),
        prompt=m.get('prompt'), world_seeds=session.world_seeds, task_limits=session.settings['task_limits'],
        evaluation_split='test', planned_episodes=len(session.world_seeds)*len(TASKS),
        device=session.settings['device'], max_new_tokens=session.settings['max_new_tokens'],
        generation='greedy', report_identity=session.report_identity)


def plan(session):
    return [dict(task=task, worlds=len(session.world_seeds), episodes=len(session.world_seeds),
                 decisions_limit=session.settings['task_limits'][task],
                 offline_examples=sum(e['task']==task for e in session.test_examples)) for task in TASKS]


def load_model(session):
    import torch
    torch.manual_seed(42)
    evaluation.implementation(session.report_cfg).load_model(session)


def prompt_example(session, *, task='place_table', world=None, decision=None):
    rows = [e for e in session.test_examples if e['task']==task
            and (world is None or e['environment_seed']==world)
            and (decision is None or e['decision_index']==decision)]
    if not rows:
        raise ValueError('Нет сохранённого примера для выбранных задачи/мира/шага.')
    e = sorted(rows, key=lambda e:(e['environment_seed'],e['decision_index'],e['id']))[0]
    load_model(session)
    example = {k:e.get(k) for k in ('id','task','environment_seed','decision_index','prompt','completion')}
    example.update(prompt_bytes=len(e['prompt'].encode('utf-8')),
                   prompt_content_tokens=len(session.tokenizer.encode(e['prompt']).ids))
    save_json(session.run_dir/'prompt_example.json', example)
    print(example['prompt'])
    return {k:v for k,v in example.items() if k not in ('prompt','completion')}


def _aggregate_offline(parts, spec, ratio_weight):
    r = sum(p['reasoning_tokens'] for p in parts)
    a = sum(p['action_tokens'] for p in parts)
    count = r+a
    sums = dict(reasoning_tokens=r, action_tokens=a,
        reasoning_sum=sum(p['reasoning_loss']*p['reasoning_tokens'] for p in parts),
        action_sum=sum(p['action_loss']*p['action_tokens'] for p in parts))
    measured_ratio = sum(p['ratio_loss']*p['target_tokens'] for p in parts)/count
    result = section_loss.metrics(sums, spec, measured_ratio, ratio_weight)
    for key in ('examples','input_symbols','dynamic_chunks','source_bytes','completion_bytes'):
        result[key] = sum(p[key] for p in parts)
    result['symbols_per_chunk'] = ratio(result['input_symbols'], result['dynamic_chunks'])
    result['nll_bits_per_completion_byte_including_eos'] = ratio(
        result['token_loss']*count/math.log(2), result['completion_bytes'])
    result['loss_unit'] = parts[0]['loss_unit']
    return result


def _gpt_encoder():
    """Refresh only a cached pre-section-loss encoder, never drop the action mask."""
    module = importlib.import_module('tasks.03_train_gpt2.src.tokenizer')

    def supports_sections(encode):
        parameters = inspect.signature(encode).parameters
        return ('section_loss' in parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()))

    if not supports_sections(module.encode_example):
        module = importlib.reload(module)
    if not supports_sections(module.encode_example):
        raise RuntimeError('Загружен несовместимый код токенизации: '
                           f'{module.__file__}. Обновите проект и перезапустите ядро ноутбука.')
    return module.encode_example


def offline(session):
    """Save sufficient statistics after every batch, so long text scoring resumes too."""
    from . import section_training
    family = session.training_manifest.get('model_family', 'gpt2')
    spec = section_loss.validate(session.settings.get('loss'))
    progress_path = session.run_dir/'offline_progress.json'
    if {r['task'] for r in session.offline_metrics} == {'all', *TASKS}:
        return session.offline_metrics
    with _lock(session.run_dir):
        progress = _read(progress_path, {})
        load_model(session)
        encode_gpt = _gpt_encoder() if family == 'gpt2' else None
        ratio_weight = getattr(session.model.config, 'ratio_loss_weight', 0.)
        for task in TASKS:
            examples = [e for e in session.test_examples if e['task']==task]
            if not examples:
                raise ValueError('Нет текстовых test-примеров: '+task)
            state = progress.setdefault(task, dict(next_index=0, metric=None))
            start = state['next_index']
            batch_size = session.settings['batch_size']
            print('Текстовая оценка:', task, f'{start}/{len(examples)}', flush=True)
            for offset in range(start, len(examples), batch_size):
                batch = examples[offset:offset+batch_size]
                if family == 'gpt2':
                    encoded = [encode_gpt(e, session.tokenizer, session.model.config.n_positions, section_loss=True) for e in batch]
                else:
                    encode = importlib.import_module(f'tasks.{config.STAGES[family]}.src.byte_codec').encode_example
                    encoded = [encode(e, session.model.config.n_positions) for e in batch]
                metric = section_training.measure(session.model, encoded, batch_size=batch_size,
                    device=session.settings['device'], loss_spec=spec)
                metric.update(examples=len(batch),
                    source_bytes=sum(len((e['prompt']+e['completion']).encode('utf-8')) for e in batch),
                    completion_bytes=sum(len(e['completion'].encode('utf-8')) for e in batch))
                state['metric'] = _aggregate_offline(
                    [state['metric'],metric] if state['metric'] else [metric], spec, ratio_weight)
                state['next_index'] = offset+len(batch)
                save_json(progress_path, progress)
            result = state['metric']
            completed = [p for p in session.offline_metrics if p['task'] not in (task,'all')]
            completed.append(dict(task=task, **result))
            session.offline_metrics = completed
            save_json(session.run_dir/'offline_metrics.json', completed)
        parts = [next(p for p in session.offline_metrics if p['task']==task) for task in TASKS]
        session.offline_metrics = [dict(task='all', **_aggregate_offline(parts, spec, ratio_weight)), *parts]
        save_json(session.run_dir/'offline_metrics.json', session.offline_metrics)
        update_manifest(session.run_dir, status='offline_complete')
    return session.offline_metrics


def online(session):
    from . import report_rollout
    from shared.environment import create_environment
    with _lock(session.run_dir):
        load_model(session)
        expected = _read(session.training_dir/'data/world_pool.metadata.json', {})
        maps = {w['environment_seed']:w['map_sha256'] for w in expected.get('worlds', [])}
        previous, _ = records(session)
        progress_rows = [dict(task=e['task'],world=e['world'],success=e['success'],
            stop_reason=e['stop_reason'],decisions=e['decisions']) for e in previous]
        env = None
        update_manifest(session.run_dir, status='evaluating_gameplay')
        for task in TASKS:
            for world in session.world_seeds:
                path = session.run_dir/'episodes'/f'{task}_env_seed_{world}.json'
                existing = _read(path)
                if existing and existing.get('report_identity') != session.report_identity:
                    raise ValueError('Эпизод относится к другому протоколу: '+str(path))
                if existing and existing.get('status') == 'finished':
                    continue
                if existing:
                    from uuid import uuid4
                    attempt = session.run_dir/'technical_attempts'/(path.stem+'_'+uuid4().hex[:8]+'.json')
                    save_json(attempt, existing)
                if env is None:
                    env = create_environment()
                print('Эпизод:', task, world, flush=True)
                try:
                    episode = report_rollout.run_episode(session, env, task_name=task, seed=world,
                        output_path=path, expected_map_sha256=maps.get(world))
                except BaseException as exc:
                    update_manifest(session.run_dir, status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'technical_error',
                                    error=f'{type(exc).__name__}: {exc}')
                    export(session)
                    raise
                progress_rows.append(dict(task=task,world=world,success=episode['summary']['success'],
                    stop_reason=episode['summary']['stop_reason'],decisions=episode['summary']['decisions']))
                save_json(session.run_dir/'progress.json',dict(
                    completed=len(progress_rows),planned=len(TASKS)*len(session.world_seeds),episodes=progress_rows))
                print('  ',episode['summary']['stop_reason'],
                      f"({len(progress_rows)}/{len(TASKS)*len(session.world_seeds)})",flush=True)
        update_manifest(session.run_dir, status='gameplay_complete')
    return export(session)


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values)/len(values) if values else None


def _total(values):
    values = list(values)
    return sum(values) if values and all(v is not None for v in values) else None


def records(session):
    episodes, steps = [], []
    for path in sorted((session.run_dir/'episodes').glob('*.json')):
        e = _read(path)
        if e.get('report_identity') != session.report_identity:
            raise ValueError('Несовместимый эпизод: '+str(path))
        if e.get('status') != 'finished':
            continue
        if e['task'] not in TASKS or e['environment_seed'] not in session.world_seeds:
            raise ValueError('Эпизод вне плана оценки.')
        row = dict(task=e['task'], world=e['environment_seed'], **e['summary'])
        measurements = []
        for s in e['steps']:
            m = s.get('measurements', {})
            measurements.append(m)
            steps.append(dict(task=e['task'], world=e['environment_seed'], episode_success=e['summary']['success'],
                step=s['decision_index'], predicted_action=s.get('predicted_action'),
                executed_action=s.get('executed_action'), reasoning=s.get('reasoning'),
                response=s.get('response'), prompt=s['prompt'], observation=s['observation'],
                error=s.get('error'), **m))
        for field in ('prompt_bytes','response_bytes','prompt_content_tokens','response_content_tokens',
                      'prompt_tokens','completion_tokens','prompt_chunks','response_chunks',
                      'reasoning_bytes','reasoning_tokens','reasoning_chunks',
                      'action_bytes','action_tokens','action_chunks'):
            row[field] = _total(m.get(field) for m in measurements)
        row['measured_decisions'] = sum('response_bytes' in m for m in measurements)
        row['reasoning_measured_decisions'] = sum(m.get('reasoning_bytes') is not None for m in measurements)
        row['mean_reasoning_bytes_per_decision'] = _mean([m.get('reasoning_bytes') for m in measurements])
        row['mean_reasoning_tokens_per_decision'] = _mean([m.get('reasoning_tokens') for m in measurements])
        row['unchanged_position_facing_inventory'] = sum(
            all(s['state_before'].get(k)==s['state_after'].get(k) for k in ('position','facing','inventory'))
            for s in e['steps'] if s.get('executed_action') is not None)
        episodes.append(row)
    keys = [(r['task'],r['world']) for r in episodes]
    if len(keys) != len(set(keys)):
        raise ValueError('Повторные эпизоды в результатах.')
    return episodes, steps


def tables(session):
    episodes, steps = records(session)
    task_rows, outcome_rows, reason_rows = [], [], []
    for task in TASKS:
        es = [e for e in episodes if e['task']==task]
        ss = [s for s in steps if s['task']==task]
        n, planned = len(es), len(session.world_seeds)
        successes = sum(e['success'] for e in es)
        row = dict(task=task, episodes=n, planned_episodes=planned, complete=n==planned,
            successes=successes, success_rate=ratio(successes,n) if n==planned else None,
            observed_success_rate=ratio(successes,n), mean_decisions=_mean([e['decisions'] for e in es]),
            mean_episode_seconds=_mean([e['seconds'] for e in es]),
            measured_decisions=sum('response_bytes' in s for s in ss),
            reasoning_measured_decisions=sum(s.get('reasoning_bytes') is not None for s in ss),
            valid_response_rate=_mean([s.get('valid_response') for s in ss]),
            invalid_utf8_responses=sum(s.get('response_utf8_valid') is False for s in ss),
            mean_completion_tokens_per_decision=_mean([s.get('completion_tokens') for s in ss]),
            mean_completion_tokens_per_episode=_mean([e.get('completion_tokens') for e in es]),
            mean_reasoning_bytes_per_decision=_mean([s.get('reasoning_bytes') for s in ss]),
            mean_reasoning_tokens_per_decision=_mean([s.get('reasoning_tokens') for s in ss]))
        for part in ('prompt','response','reasoning','action'):
            for unit in ('bytes','tokens','content_tokens','chunks'):
                key = part+'_'+unit
                row['mean_'+key+'_per_decision'] = _mean([s.get(key) for s in ss])
                row['mean_'+key+'_per_episode'] = _mean([e.get(key) for e in es])
            for unit,denom in (('token','content_tokens' if part in ('prompt','response') else 'tokens'),('chunk','chunks')):
                measured = [s for s in ss if s.get(part+'_bytes') is not None and s.get(part+'_'+denom) is not None]
                row[part+'_bytes_per_'+unit] = ratio(sum(s[part+'_bytes'] for s in measured),sum(s[part+'_'+denom] for s in measured))
        task_rows.append(row)
        for success in (True,False):
            selected = [e for e in es if e['success']==success]
            outcome_rows.append(dict(task=task, success=success, episodes=len(selected),
                mean_episode_reasoning_bytes=_mean([e['mean_reasoning_bytes_per_decision'] for e in selected]),
                mean_episode_reasoning_tokens=_mean([e['mean_reasoning_tokens_per_decision'] for e in selected])))
        for reason in sorted({e['stop_reason'] for e in es}):
            reason_rows.append(dict(task=task, stop_reason=reason, episodes=sum(e['stop_reason']==reason for e in es)))
    return dict(tasks=task_rows, episodes=episodes, steps=steps, reasoning_outcomes=outcome_rows,
                stop_reasons=reason_rows, offline=session.offline_metrics)


def export(session):
    import pandas as pd
    data = tables(session)
    folder = session.run_dir/'tables'
    folder.mkdir(exist_ok=True)
    for name, rows in data.items():
        pd.DataFrame(rows).to_csv(folder/(name+'.csv'), index=False)
    save_json(session.run_dir/'report_tables.json', data)
    save_json(session.run_dir/'online_results.json', data['episodes'])
    return data


def behavior(session, *, task='place_table', world=None, start=1, stop=None):
    candidates = []
    for path in sorted((session.run_dir/'episodes').glob('*.json')):
        e = _read(path)
        if e['task']==task and (world is None or e['environment_seed']==world):
            candidates.append(e)
    if not candidates:
        raise ValueError('Нет сохранённого эпизода. Сначала выполните оценку поведения.')
    e = sorted(candidates,key=lambda e:e['environment_seed'])[0]
    rows = []
    for s in e['steps']:
        if s['decision_index'] < start or (stop is not None and s['decision_index']>stop):
            continue
        before,after = s['state_before'],s['state_after']
        changes = {k:dict(before=before.get(k),after=after.get(k))
                   for k in ('position','facing','inventory','achievements','health') if before.get(k)!=after.get(k)}
        rows.append(dict(step=s['decision_index'], observation=s['observation'], reasoning=s.get('reasoning'),
            predicted_action=s.get('predicted_action'), executed_action=s.get('executed_action'),
            result=json.dumps(changes,ensure_ascii=False), reward=s.get('reward'),
            success=s.get('success'), error=s.get('error')))
    import pandas as pd
    frame = pd.DataFrame(rows)
    frame.to_csv(session.run_dir/f'behavior_{task}_{e["environment_seed"]}.csv',index=False)
    print('Мир:',e['environment_seed'],'; правило выбора: указанный мир или минимальный seed задачи.')
    print(e.get('summary',{'status':e['status']}))
    return frame


def finish(session):
    data = export(session)
    complete = all(r['complete'] for r in data['tasks']) and len(session.offline_metrics)==len(TASKS)+1
    summary = dict(schema=SCHEMA, complete=complete, passport=passport(session), tasks=data['tasks'],
        offline_metrics=session.offline_metrics, measurement_definitions=MEASUREMENTS)
    save_json(session.run_dir/'summary.json',summary)
    update_manifest(session.run_dir,status='completed' if complete else 'partial')
    return summary
