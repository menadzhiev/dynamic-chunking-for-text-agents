"""Same split and demonstrated actions; compact inputs and current-fact target rationales."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import tempfile

from shared.responses import parse_response
from shared.experiment_tools import datasets, portable_data, prompting
from shared.experiment_tools.io import save_json, sha256, write_rows


def prepare(cfg):
    base = datasets.prepare(cfg)
    path = cfg['directory'] / 'scripts/prompt.py'
    api = runpy.run_path(str(path))
    if cfg['data'].get('target_format') != api['TARGET_FORMAT']:
        raise ValueError('data.target_format не соответствует построителю промпта.')
    source = cfg['directory'] / '.cache' / ('dataset_' + base['archive_sha256'][:16])
    if portable_data.read_manifest(source)['schema'] != prompting.CONTEXT_SCHEMA:
        raise ValueError('Нужен ZIP с публичными контекстами из 02_prepare_dataset.')
    identity = dict(parent_manifest=sha256(base['directory'] / portable_data.MANIFEST),
                    code_sha256=sha256(Path(__file__)), prompt_sha256=sha256(path),
                    target_format=api['TARGET_FORMAT'])
    key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    directory = cfg['directory'] / '.cache' / ('short_targets_' + key)
    if not directory.exists():
        contexts = portable_data.read_contexts(source)
        parts = {}
        for split, rows in base['parts'].items():
            parts[split] = []
            for row in rows:
                parsed = parse_response(row['completion'])
                if not parsed['valid']:
                    raise ValueError(f"Некорректный исходный ответ: {row['id']}")
                context = contexts[row['context']['trajectory_id']]
                step = context['steps'][row['decision_index']-1]
                action = parsed['predicted_action']
                if action != step['executed_action']:
                    raise ValueError(f"Ответ и выполненное действие различаются: {row['id']}")
                reason = api['short_reasoning'](context['instruction'],step['observation'],action)
                derived = deepcopy(row)
                derived['completion'] = f'<reasoning>{reason}</reasoning>\n<action>{action}</action>'
                derived['metadata'] = deepcopy(row.get('metadata') or {})
                derived['metadata']['target_transformation'] = dict(format=api['TARGET_FORMAT'],
                    original_completion=row['completion'], source_example_id=row['id'])
                if not parse_response(derived['completion'])['valid']:
                    raise ValueError(f"Некорректный короткий ответ: {row['id']}")
                parts[split].append(derived)
        with tempfile.TemporaryDirectory(dir=directory.parent,prefix='.targets-') as tmp:
            tmp = Path(tmp)
            for split, rows in parts.items(): write_rows(tmp / f'{split}.jsonl',rows)
            for name in ('world_split.json','sources.json','prompt.py'):
                shutil.copy2(base['directory']/name,tmp/name)
            manifest = deepcopy(base['manifest'])
            manifest.update(dataset_id=base['manifest']['dataset_id']+'_short_'+key,
                parent_dataset_id=base['manifest']['dataset_id'],
                target_transformation=dict(format=api['TARGET_FORMAT'],identity=identity,
                    actions_unchanged=True,examples_unchanged=True,
                    rationale_inputs='current public observation and demonstrated action only'))
            manifest['files'] = {p.name:sha256(p) for p in tmp.iterdir() if p.is_file()}
            save_json(tmp/portable_data.MANIFEST,manifest)
            tmp.rename(directory)
    manifest = portable_data.read_manifest(directory)
    rows,_ = portable_data.load_corpus(directory,input_format=manifest['input_format'],
                                     builder_sha256=base['prompt_builder'].digest)
    parts,worlds = portable_data.partition_saved(rows,manifest)
    if worlds != base['manifest']['world_split']:
        raise ValueError('Преобразование изменило распределение миров.')
    for split, originals in base['parts'].items():
        if [r['id'] for r in parts[split]] != [r['id'] for r in originals]:
            raise ValueError(f'Преобразование изменило состав {split}.')
        if [parse_response(r['completion'])['predicted_action'] for r in parts[split]] != [parse_response(r['completion'])['predicted_action'] for r in originals]:
            raise ValueError(f'Преобразование изменило действия {split}.')
    return {**base,'directory':directory,'manifest':manifest,'parts':parts}


def show(data,preview_task='collect_iron'):
    return datasets.show(data,task=preview_task)


def preflight(cfg,data):
    """Fit a train-only tokenizer and check EVERY split before packaging; no model training."""
    check_prepared(cfg,data)
    import importlib
    from statistics import mean
    training = importlib.import_module('tasks.03_train_gpt2.src.training')
    model = importlib.import_module('tasks.03_train_gpt2.src.model')
    parent = importlib.import_module('tasks.03_train_gpt2.src.resuming').resolve(cfg,data)
    identity = dict(dataset_manifest=sha256(data['directory']/portable_data.MANIFEST),
                    model=cfg['model_config'],max_new_tokens=cfg['evaluation']['max_new_tokens'])
    if parent is not None:
        identity['resume_tokenizer_sha256'] = sha256(parent/'checkpoints/last/tokenizer.json')
    key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    directory = cfg['directory']/'.cache'/('preflight_'+key)
    directory.mkdir(parents=True,exist_ok=True)
    report_file = directory/'summary.json'
    if not report_file.exists():
        spec = json.loads((cfg['stage']/'src/tokenizer_spec.json').read_text())
        spec['vocab_size'] = cfg['model_config']['vocab_size']
        tokenizer_dir = directory/'tokenizer'
        if tokenizer_dir.exists(): shutil.rmtree(tokenizer_dir)
        if parent is None:
            tokenizer = training.train_tokenizer(data['parts']['train'],spec,tokenizer_dir)
        else:
            from tokenizers import Tokenizer
            tokenizer_dir.mkdir()
            tokenizer = Tokenizer.from_file(str(parent/'checkpoints/last/tokenizer.json'))
            tokenizer.save(str(tokenizer_dir/'tokenizer.json'))
        statistics, overflow = [], []
        for split,rows in data['parts'].items():
            for row in rows:
                encoded = training.encode_example(row,tokenizer,context=2**63-1)
                total = len(encoded['input_ids'])
                budget = encoded['prompt_tokens']+cfg['evaluation']['max_new_tokens']
                statistics.append(dict(split=split,task=row['task'],prompt_tokens=encoded['prompt_tokens'],
                                       target_tokens=encoded['target_tokens'],total_tokens=total))
                if max(total,budget)>cfg['model_config']['n_positions']:
                    overflow.append(dict(id=row['id'],split=split,total_tokens=total,generation_context=budget))
        if overflow:
            save_json(directory/'overflow.json',overflow)
            raise ValueError(f'{len(overflow)} примеров не помещаются в контекст; обрезание запрещено.')
        table = []
        for split in portable_data.SPLITS:
            group = [r for r in statistics if r['split']==split]
            table.append(dict(split=split,examples=len(group),max_prompt_tokens=max(r['prompt_tokens'] for r in group),
                max_total_tokens=max(r['total_tokens'] for r in group),
                mean_prompt_tokens=round(mean(r['prompt_tokens'] for r in group),1),
                mean_target_tokens=round(mean(r['target_tokens'] for r in group),1)))
        report = dict(identity=identity,model_parameters=model.parameter_breakdown(cfg['model_config'])['total'],
            context=cfg['model_config']['n_positions'],tokenizer_training_split='train',
            public_memory_steps=cfg['prompt']['history_steps'],recent_action_steps=5,
            tokenizer_sha256=sha256(tokenizer_dir/'tokenizer.json'),actual_vocab_size=tokenizer.get_vocab_size(),
            all_examples_checked=True,split_worlds=data['manifest']['world_split'],statistics=table)
        save_json(report_file,report)
    else: report = json.loads(report_file.read_text())
    checks = cfg['directory']/'checks'
    save_json(checks/'preflight.json',report)
    examples = [next(r for r in data['parts']['train'] if r['task']==task) for task in sorted(data['manifest']['tasks'])]
    save_json(checks/'prompt_examples.json',[{k:r[k] for k in ('id','task','prompt','completion')} for r in examples])
    return report


def check_prepared(cfg,data):
    prompting.check_prepared(cfg,data)
    spec = data['manifest']['target_transformation']
    if (spec['identity']['code_sha256'] != sha256(Path(__file__))
            or spec['format'] != cfg['data'].get('target_format')
            or data['archive_sha256'] != sha256(cfg['archive'])):
        raise ValueError('Изменилась подготовка данных. Повторите ячейку prepare перед упаковкой/обучением.')
