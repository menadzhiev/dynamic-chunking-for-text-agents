"""Select a shared context dataset and render it with this experiment's prompt."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import tempfile

from shared import prompt_formats
from . import portable_data, prompting
from .archives import unpack
from .io import save_json, sha256, write_rows


def prepare(cfg):
    archive = cfg['archive']
    if not archive.is_file() or archive.suffix.lower() != '.zip':
        raise FileNotFoundError(f'Укажите ZIP из 02_prepare_dataset: {archive}')
    cache = cfg['directory'] / '.cache'
    cache.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(archive)
    source = cache / ('dataset_' + source_hash[:16])
    if not source.exists():
        with tempfile.TemporaryDirectory(dir=cache, prefix='.dataset-') as tmp:
            unpack(archive, tmp)
            portable_data.read_manifest(tmp)
            Path(tmp).rename(source)
    m = portable_data.read_manifest(source)
    contextual = m['schema'] == prompting.CONTEXT_SCHEMA
    if contextual:
        builder = prompting.for_experiment(cfg)
        examples, sources = portable_data.load_corpus(source)
    else:
        if cfg.get('prompt'):
            raise ValueError('Для собственного построителя нужен новый ZIP с контекстами из 02_prepare_dataset.')
        builder = None
        examples, sources = portable_data.load_corpus(source, input_format=m['input_format'],
            builder_sha256=sha256(prompt_formats.builder_path(m['input_format'])))
    parts, worlds = portable_data.partition_saved(examples, m)
    selection = cfg['data']
    tasks = selection.get('tasks')
    if tasks is not None:
        if (not isinstance(tasks, list) or not tasks or len(tasks) != len(set(tasks))
                or not set(tasks) <= {r['task'] for r in examples}):
            raise ValueError('data.tasks должен содержать существующие неповторяющиеся задачи.')
    specified = selection.get('worlds') or {}
    if set(specified) - set(portable_data.SPLITS):
        raise ValueError('В data.worlds допустимы только train, validation и test.')
    chosen = {}
    for split, rows in parts.items():
        selected = specified.get(split)
        if selected is not None:
            if (not isinstance(selected, list) or not selected or len(selected) != len(set(selected))
                    or any(type(w) is not int for w in selected)
                    or not set(selected) <= set(worlds[split])):
                raise ValueError(f'data.worlds.{split}: миры должны принадлежать исходной части {split}.')
        chosen[split] = [r for r in rows if (tasks is None or r['task'] in tasks)
                         and (selected is None or r['environment_seed'] in selected)]
        if not chosen[split]:
            raise ValueError(f'После отбора часть {split} пуста.')
        if selected is not None and {r['environment_seed'] for r in chosen[split]} != set(selected):
            raise ValueError(f'Не для всех миров {split} найдены выбранные задачи.')
    filtered = any(len(chosen[s]) != len(parts[s]) for s in parts)
    directory = source
    if filtered or contextual:
        identity = dict(tasks=tasks, worlds=specified, prompt=builder.fingerprint if builder else None)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        directory = cache / f'prepared_{source_hash[:16]}_{key}'
        if not directory.exists():
            contexts = portable_data.read_contexts(source) if contextual else None
            if builder:
                chosen = {s: [{**row, 'prompt': builder.render(row, contexts)} for row in group]
                          for s, group in chosen.items()}
            with tempfile.TemporaryDirectory(dir=cache, prefix='.prepared-') as tmp:
                tmp = Path(tmp)
                rows = [r for group in chosen.values() for r in group]
                counts = Counter((r['task'], r['environment_seed'], r['generation_seed']) for r in rows)
                selected_sources = []
                for s in sources:
                    identity = (s['task'], s['environment_seed'], s['generation_seed'])
                    if counts[identity]:
                        entry = deepcopy(s)
                        entry['examples'] = counts[identity]
                        if builder:
                            entry['training_format'].update(prompt=prompting.FORMAT, history_steps=builder.history_steps)
                        selected_sources.append(entry)
                for split, group in chosen.items():
                    write_rows(tmp / f'{split}.jsonl', group)
                w = {s: sorted({r['environment_seed'] for r in group}) for s, group in chosen.items()}
                save_json(tmp / 'sources.json', selected_sources)
                save_json(tmp / 'world_split.json', w)
                subset = deepcopy(m)
                subset.update(schema=portable_data.SCHEMA, dataset_id=f"{m['dataset_id']}_{key}",
                    parent_dataset_id=m['dataset_id'], source_world_split=worlds,
                    selection=dict(tasks=tasks, worlds=specified),
                    example_counts={s: len(group) for s, group in chosen.items()}, world_split=w,
                    world_counts={s: len(group) for s, group in w.items()}, trajectories=len(selected_sources),
                    tasks=dict(Counter(r['task'] for r in rows)))
                if builder:
                    (tmp / 'prompt.py').write_bytes(builder.raw)
                    subset.update(prompt=builder.metadata, input_format=prompting.FORMAT,
                                  input_builder_sha256=builder.digest, history_steps=builder.history_steps)
                subset['files'] = {p.name: sha256(p) for p in tmp.iterdir() if p.is_file()}
                save_json(tmp / portable_data.MANIFEST, subset)
                tmp.rename(directory)
        m = portable_data.read_manifest(directory)
        digest = builder.digest if builder else sha256(prompt_formats.builder_path(m['input_format']))
        examples, sources = portable_data.load_corpus(directory, input_format=m['input_format'], builder_sha256=digest)
        chosen, _ = portable_data.partition_saved(examples, m)
    selected_worlds = m['world_split']
    for split, group in selected_worlds.items():
        if not set(group) <= set(worlds[split]):
            raise ValueError('Отбор изменил исходную принадлежность миров.')
    for i, a in enumerate(portable_data.SPLITS):
        for b in portable_data.SPLITS[i + 1:]:
            if set(selected_worlds[a]) & set(selected_worlds[b]):
                raise ValueError('Обнаружено пересечение миров.')
    settings = {**cfg['training'], **m['split_settings'], 'input_format': m['input_format']}
    return dict(directory=directory, manifest=m, settings=settings, parts=chosen,
                archive_sha256=source_hash, prompt_builder=builder)


def show(data,task=None):
    from .dataset_view import show as show_dataset
    return show_dataset(data,task=task)
