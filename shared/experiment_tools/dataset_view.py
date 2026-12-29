"""Serializable dataset overview and the exact model input, before training starts."""
from collections import defaultdict

from .io import save_json
from .portable_data import SPLITS


def _trajectory(row):
    return (row.get('context') or {}).get('trajectory_id') or (
        row['task'],row['environment_seed'],row.get('generation_seed',0))


def describe(data):
    manifest,parts = data['manifest'],data['parts']
    world_count = sum(len(manifest['world_split'][s]) for s in SPLITS)
    example_count = sum(len(parts[s]) for s in SPLITS)
    split_rows,task_rows,examples = [],[],[]
    tasks = sorted({r['task'] for rows in parts.values() for r in rows})
    for split in SPLITS:
        rows = parts[split]
        groups = defaultdict(list)
        for row in rows: groups[row['task']].append(row)
        split_rows.append(dict(split=split,worlds=len(manifest['world_split'][split]),
            trajectories=len({_trajectory(r) for r in rows}),examples=len(rows),
            world_percent=round(100*len(manifest['world_split'][split])/world_count,2),
            example_percent=round(100*len(rows)/example_count,2)))
        for task in tasks:
            group = groups[task]
            task_rows.append(dict(split=split,task=task,worlds=len({r['environment_seed'] for r in group}),
                trajectories=len({_trajectory(r) for r in group}),examples=len(group)))
            if split=='train' and group:
                row = group[0]
                examples.append({key:row[key] for key in ('id','task','environment_seed','prompt','completion')})
    settings = manifest.get('split_settings',{})
    ratios = manifest.get('split_ratios')
    if ratios is None and {'validation_fraction','test_fraction'}<=settings.keys():
        ratios = dict(train=round(1-settings['validation_fraction']-settings['test_fraction'],10),
                      validation=settings['validation_fraction'],test=settings['test_fraction'])
    return dict(schema='cmc.dataset_preview.v1',dataset_id=manifest['dataset_id'],
        target_format=manifest.get('target_transformation',{}).get('format'),
        source_archive_sha256=data.get('archive_sha256'),split_ratios=ratios,
        total_examples=example_count,total_worlds=world_count,
        split_summary=split_rows,task_summary=task_rows,world_split=manifest['world_split'],
        examples=examples)


def write_preview(data,path):
    document = describe(data)
    save_json(path,document)
    return document


def show_preview(document,task=None):
    import pandas as pd
    from IPython.display import JSON,display

    print('Датасет:',document['dataset_id'])
    print('Всего миров:',document['total_worlds'],'| примеров:',document['total_examples'])
    print('Доли по мирам в сохранённом плане:',document['split_ratios'])
    if document.get('target_format'): print('Формат целевых ответов:',document['target_format'])
    print('Разбивка:')
    display(pd.DataFrame(document['split_summary']))
    print('По задачам:')
    display(pd.DataFrame(document['task_summary']))
    print('Миры каждой части (можно раскрыть):')
    display(JSON(document['world_split'],expanded=False))
    examples = document['examples']
    if not examples: raise ValueError('В train нет примера для предпросмотра.')
    chosen = next((row for row in examples if row['task']==task),None) if task else examples[0]
    if chosen is None:
        raise ValueError('Выберите PREVIEW_TASK из: '+', '.join(row['task'] for row in examples))
    print('\nПример train:',chosen['id'],'| задача:',chosen['task'],'| мир:',chosen['environment_seed'])
    print('\nТЕКУЩИЙ PROMPT — именно этот текст поступит модели:\n')
    print(chosen['prompt'])
    print('\nЦЕЛЕВОЙ ОТВЕТ:\n')
    print(chosen['completion'])


def show(data,task=None):
    return show_preview(describe(data),task=task)
