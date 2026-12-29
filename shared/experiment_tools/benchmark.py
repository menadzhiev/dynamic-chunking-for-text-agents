"""Matched architecture/loss experiments with original answers and test-only evaluation."""
from collections import defaultdict, deque
from copy import deepcopy
import importlib
import json
from pathlib import Path

from . import config, datasets, prompting, portable_data, results, evaluation, section_loss
from .io import read_rows, save_json, sha256

TASKS = ['place_table','make_wood_pickaxe','collect_stone','make_stone_pickaxe','collect_iron']
TARGET_FORMAT = 'cmc.original_reasoning.v1'


def prepare_data(cfg):
    if cfg['data'].get('target_format')!=TARGET_FORMAT:
        raise ValueError('Нужны исходные reasoning → action без преобразований.')
    return datasets.prepare(cfg)


def preflight(cfg, data):
    prompting.check_prepared(cfg,data)
    family = cfg['model']['family']
    stage = config.STAGES[family]
    model_code = importlib.import_module(f'tasks.{stage}.src.model')
    resume = importlib.import_module(f'tasks.{stage}.src.resuming').resolve(cfg,data)
    spec = section_loss.validate(cfg['training'].get('loss'))
    root = cfg['directory']
    source = root/'.cache'/('dataset_'+data['archive_sha256'][:16])
    originals = {r['id']:r['completion'] for split in portable_data.SPLITS for r in read_rows(source/f'{split}.jsonl')}
    tokenizer_sha = None
    if family=='gpt2':
        tokenize = importlib.import_module(f'tasks.{stage}.src.tokenizer')
        tokenizer_spec = json.loads((cfg['stage']/'src/tokenizer_spec.json').read_text())
        tokenizer_spec['vocab_size'] = cfg['model_config']['vocab_size']
        directory = root/'.cache/preflight_tokenizer'
        from tokenizers import Tokenizer
        identity = dict(train_sha256=sha256(data['directory']/'train.jsonl'),spec=tokenizer_spec,
                        resume_sha256=sha256(resume/'checkpoints/last/tokenizer.json') if resume else None)
        marker = directory/'preflight_identity.json'
        if marker.exists() and json.loads(marker.read_text())==identity:
            tokenizer = Tokenizer.from_file(str(directory/'tokenizer.json'))
        else:
            import shutil
            if directory.exists(): shutil.rmtree(directory)
            if resume:
                directory.mkdir(parents=True)
                tokenizer = Tokenizer.from_file(str(resume/'checkpoints/last/tokenizer.json'))
                tokenizer.save(str(directory/'tokenizer.json'))
            else:
                tokenizer = tokenize.train_tokenizer(data['parts']['train'],tokenizer_spec,directory)
            save_json(marker,identity)
        tokenizer_sha = sha256(directory/'tokenizer.json')
        def encode(row):
            return tokenize.encode_example(row,tokenizer,cfg['model_config']['n_positions'],section_loss=True)
        parameters = model_code.parameter_breakdown(cfg['model_config'])['total']
        unit = 'tokens'
    else:
        codec = importlib.import_module(f'tasks.{stage}.src.byte_codec')
        def encode(row):
            return codec.encode_example(row,cfg['model_config']['n_positions'])
        model = model_code.create_model(config=cfg['model_config'])
        parameters = sum(p.numel() for p in model.parameters()); del model
        unit = 'bytes'
    if parameters>10_000_000:
        raise ValueError('Превышен лимит 10M параметров.')
    stats = []
    for split,rows in data['parts'].items():
        maximum_prompt = maximum_target = maximum_total = 0
        target_sum = 0
        for row in rows:
            if row['completion']!=originals[row['id']]:
                raise ValueError('Исходный ответ изменён: '+row['id'])
            from shared.responses import parse_response
            parsed = parse_response(row['completion'],allow_format_repair=False)
            if not parsed['valid'] or not parsed['reasoning']:
                raise ValueError('Некорректный исходный reasoning/action: '+row['id'])
            encoded = encode(row)
            if encoded['prompt_tokens']+cfg['evaluation']['max_new_tokens']>cfg['model_config']['n_positions']:
                raise ValueError('Недостаточно контекста для полного резерва генерации: '+row['id'])
            maximum_prompt=max(maximum_prompt,encoded['prompt_tokens'])
            maximum_target=max(maximum_target,encoded['target_tokens'])
            maximum_total=max(maximum_total,len(encoded['input_ids']))
            target_sum+=encoded['target_tokens']
        if maximum_target>cfg['evaluation']['max_new_tokens']:
            raise ValueError('Лимит генерации обрезает экспертные ответы.')
        stats.append(dict(split=split,worlds=len(data['manifest']['world_split'][split]),examples=len(rows),
            max_prompt=maximum_prompt,max_target=maximum_target,max_total=maximum_total,
            mean_target=round(target_sum/len(rows),1),unit=unit))
    worlds = data['manifest']['world_split']
    for i,a in enumerate(portable_data.SPLITS):
        for b in portable_data.SPLITS[i+1:]:
            if set(worlds[a]) & set(worlds[b]):raise ValueError('Миры пересекаются.')
    report=dict(schema='cmc.comparison_preflight.v1',family=family,size=cfg['model']['size'],
        model_parameters=parameters,model_config=cfg['model_config'],loss=spec,
        dataset_sha256=data['archive_sha256'],dataset_id=data['manifest']['dataset_id'],
        prompt_sha256=data['prompt_builder'].digest,tokenizer_sha256=tokenizer_sha,
        original_answers_unchanged=True,all_examples_checked=True,statistics=stats,
        world_split=worlds,resumed_from=resume.name if resume else None)
    save_json(root/'checks/preflight.json',report)
    return report


def execute(cfg,data,*,cloud=False,result_dir=None):
    from .platforms import local
    preflight(cfg,data)
    if cfg['platform'] in ('kaggle','colab') and not cloud:
        from .packaging import build
        archive,notebook = build(cfg)
        shared = None
        if cfg['data'].get('cloud_delivery', 'embedded')=='shared':
            from .cloud_data import build as dataset_bundle
            shared,_ = dataset_bundle(cfg['archive'])
            print('Общий датасет:',shared)
        print('Пакет эксперимента:',archive)
        print('Ноутбук:',notebook)
        return dict(archive=archive,notebook=notebook,dataset=shared)
    if cloud:
        import torch
        if not torch.cuda.is_available():raise RuntimeError('Включи GPU перед обучением.')
    session,summary=local.run(cfg,data)
    print('Завершено эпох:',summary['completed_epochs'],'; обновлений:',summary['optimizer_steps'],flush=True)
    if cloud:
        archive = results.export_run(
            session.run_dir, result_dir or cfg['directory'] / 'packages/results',
            filename_prefix=cfg.get('artifacts', {}).get('results_prefix'),
        )
        print('Готовый ZIP результатов:',archive,flush=True)
    return session,summary


def balanced(rows):
    groups=defaultdict(list)
    for row in rows:groups[row['environment_seed']].append(row)
    queues={}
    for index,world in enumerate(sorted(groups)):
        trajectories=defaultdict(list)
        for row in groups[world]:trajectories[row.get('generation_seed',0)].append(row)
        ranked=[]
        for trajectory in trajectories.values():
            trajectory.sort(key=lambda row:(row['decision_index'],row['id']))
            ranked.extend((i/max(1,len(trajectory)-1),row) for i,row in enumerate(trajectory))
        target=(0.,.5,1.)[index%3]
        ranked.sort(key=lambda item:(abs(item[0]-target),item[1]['id']))
        queues[world]=deque(row for _,row in ranked)
    output=[]
    while any(queues.values()):
        for world in sorted(queues):
            if queues[world]:output.append(queues[world].popleft())
    return output


def prepare_test(cfg):
    settings=cfg['evaluation']
    if (settings.get('evaluation_split')!='test' or settings.get('tasks')!=TASKS
            or settings.get('checkpoint')!='final' or settings.get('world_limit') is not None
            or settings.get('world_seeds') is not None):
        raise ValueError('Для сравнения нужны final, test, все пять задач и все test-миры.')
    root=cfg['directory'];family=cfg['model']['family'];size=cfg['model']['size']
    config.activate(root,family,size)
    source,manifest=results.resolve(family,size,settings['training_run'],root/'runs')
    if manifest.get('experiment_id')!=root.name:
        raise ValueError('Модель принадлежит другому эксперименту.')
    checkpoint=json.loads((source/'checkpoints/final/training_run.json').read_text())
    partial = settings.get('allow_partial_training', False)
    if partial and (not cfg['training'].get('max_optimizer_steps')
                    or checkpoint['metrics']['optimizer_steps']!=cfg['training']['max_optimizer_steps']
                    or manifest.get('stop_reason')!='max_optimizer_steps'):
        raise ValueError('Проверочный запуск должен завершить заданное число обновлений.')
    if not partial and checkpoint['metrics']['epoch']!=cfg['training']['epochs']:
        raise ValueError('Нужен final после запланированного числа эпох.')
    if manifest.get('loss')!=section_loss.validate(cfg['training']['loss']):
        raise ValueError('Режим loss модели отличается от эксперимента.')
    frozen=json.loads((source/'dataset_manifest.json').read_text())
    if manifest.get('target_format')!=TARGET_FORMAT:
        raise ValueError('Нужна модель с исходными reasoning → action.')
    if json.loads((source/'experiment_data.json').read_text())['archive_sha256']!=sha256(cfg['archive']):
        raise ValueError('Версия датасета отличается от обучающей.')
    rows=read_rows(source/'data/test.jsonl')
    state=dict(cfg=deepcopy(cfg),source=source,training_manifest=manifest,split='test',
               epoch=checkpoint['metrics']['epoch'],sessions={},configs={},model=None,results=[])
    for task in TASKS:
        worlds=sorted({r['environment_seed'] for r in rows if r['task']==task})
        if not worlds or not set(worlds)<=set(frozen['world_split']['test']):
            raise ValueError('Неверное test-покрытие задачи '+task)
        variant=deepcopy(cfg)
        variant['evaluation'].update(training_run=str(source),tasks=[task],world_seeds=worlds,
                                    offline_scope='selected',allow_interrupted=False)
        session=evaluation.prepare(variant)
        session.test_examples=balanced(session.test_examples)
        state['sessions'][task]=session;state['configs'][task]=variant
    return state


def plan(state):
    return [dict(task=task,split='test',checkpoint='final',epoch=state['epoch'],worlds=s.world_seeds,
        episodes=len(s.world_seeds),loss_examples=len(s.test_examples),
        generated_examples=min(len(s.test_examples),s.settings['examples_per_task'])) for task,s in state['sessions'].items()]


def load_model(state,task):
    session=state['sessions'][task]
    if state['model'] is None:
        evaluation.implementation(state['configs'][task]).load_model(session)
        state['model']=(session.model,session.tokenizer)
    else:session.model,session.tokenizer=state['model']


def metrics(state,task):
    session=state['sessions'][task]
    loss=next(r for r in session.offline_metrics if r['task']=='all')
    return dict(task=task,split='test',checkpoint='final',epoch=state['epoch'],loss_examples=loss['examples'],
        **{k:loss[k] for k in ('loss','token_loss','reasoning_loss','action_loss','weighted_loss','ratio_loss','objective',
                             'reasoning_tokens','action_tokens','target_tokens')},
        loss_unit='token' if state['cfg']['model']['family']=='gpt2' else 'byte',
        generated_examples=len(session.predictions),valid_xml=sum(p['valid_xml'] for p in session.predictions),
        action_matches=sum(p['teacher_action_match'] for p in session.predictions),evaluation_run=str(session.run_dir))


def offline(state):
    for task,session in state['sessions'].items():
        if session.offline_metrics:continue
        load_model(state,task)
        print('OFFLINE test',task,flush=True)
        evaluation.offline(state['configs'][task],session)
    return [metrics(state,task) for task in state['sessions']]


def online(state):
    import pandas as pd
    if any(not s.offline_metrics for s in state['sessions'].values()):
        raise ValueError('Сначала выполни offline-оценку.')
    tasks=[];worlds=[]
    for task,session in state['sessions'].items():
        load_model(state,task)
        if not session.online_rows:
            print('GAMEPLAY test',task,flush=True)
            evaluation.online(state['configs'][task],session)
        evaluation.finish(state['configs'][task],session)
        row=metrics(state,task)
        row.update(episodes=len(session.online_rows),successes=sum(r['success'] for r in session.online_rows))
        row['success_rate']=row['successes']/row['episodes'];tasks.append(row)
        worlds.extend(session.online_rows)
    sums=dict(reasoning_tokens=sum(r['reasoning_tokens'] for r in tasks),
        action_tokens=sum(r['action_tokens'] for r in tasks),
        reasoning_sum=sum(r['reasoning_loss']*r['reasoning_tokens'] for r in tasks),
        action_sum=sum(r['action_loss']*r['action_tokens'] for r in tasks))
    n=sum(r['target_tokens'] for r in tasks)
    ratio=sum(r['ratio_loss']*r['target_tokens'] for r in tasks)/n
    values=json.loads((state['source']/'model_config.json').read_text())
    overall=section_loss.metrics(sums,state['training_manifest']['loss'],ratio,values.get('ratio_loss_weight',0.))
    episodes=sum(r['episodes'] for r in tasks);generated=sum(r['generated_examples'] for r in tasks)
    overall.update(task='all',episodes=episodes,successes=sum(r['successes'] for r in tasks),
        success_rate=sum(r['successes'] for r in tasks)/episodes,
        macro_task_success_rate=sum(r['success_rate'] for r in tasks)/len(tasks),
        valid_xml_rate=sum(r['valid_xml'] for r in tasks)/generated,
        action_match_rate=sum(r['action_matches'] for r in tasks)/generated,
        loss_unit=tasks[0]['loss_unit'],epoch=state['epoch'],checkpoint='final',split='test')
    destination=next(iter(state['sessions'].values())).run_dir
    report=dict(schema='cmc.comparison_evaluation.v1',experiment_id=state['cfg']['directory'].name,
        family=state['cfg']['model']['family'],size=state['cfg']['model']['size'],loss_mode=state['training_manifest']['loss']['mode'],
        comparison_group=state['cfg'].get('comparison_group'),dataset_sha256=sha256(state['cfg']['archive']),
        training_run=state['source'].name,model_parameters=state['training_manifest']['num_parameters'],
        overall=overall,tasks=tasks,worlds=worlds)
    save_json(destination/'benchmark_results.json',report)
    pd.DataFrame(tasks).to_csv(destination/'test_tasks.csv',index=False)
    pd.DataFrame(worlds).to_csv(destination/'test_worlds.csv',index=False)
    state.update(results=report,destination=destination)
    return overall,tasks,worlds


def comparison(cfg):
    import yaml
    rows=[]
    for stage in config.STAGES.values():
        for path in (config.PROJECT_ROOT/'tasks'/stage/'experiments').glob('*/experiment.yaml'):
            try:
                doc=yaml.safe_load(path.read_text())
            except (OSError,yaml.YAMLError):
                continue
            if not isinstance(doc,dict):continue
            if doc.get('comparison_group')!=cfg.get('comparison_group'):continue
            reports=sorted((path.parent/'evaluations').glob('*/benchmark_results.json'))
            if not reports:continue
            compatible=[json.loads(p.read_text()) for p in reversed(reports)]
            report=next((r for r in compatible if r['dataset_sha256']==sha256(cfg['archive'])
                         and r['overall']['epoch']==cfg['training']['epochs']),None)
            if report is None:continue
            all_=report['overall']
            rows.append(dict(experiment=path.parent.name,family=report['family'],loss_mode=report['loss_mode'],
                parameters=report['model_parameters'],epochs=all_['epoch'],episodes=all_['episodes'],
                successes=all_['successes'],success_rate=all_['success_rate'],
                macro_task_success_rate=all_['macro_task_success_rate'],loss=all_['loss'],loss_unit=all_['loss_unit']))
    return rows
