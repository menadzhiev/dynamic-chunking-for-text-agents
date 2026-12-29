"""Per-experiment runs and verified, idempotent cloud result imports."""
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import tempfile
from uuid import uuid4
import zipfile

from . import config
from .archives import unpack
from .io import save_json, sha256, versions


def root(phase):
    active = config.current()
    if active is None:
        return None
    return active['directory'] / ('runs' if phase == 'training' else 'evaluations')


def new_run(family, size, phase, settings, fallback):
    directory = root(phase)
    directory = Path(fallback) if directory is None else directory
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_' + uuid4().hex[:8]
    path = directory / run_id
    path.mkdir(parents=True, exist_ok=False)
    m = dict(schema_version=f'cmc.{family}_run.v1', model_family=family, variant=size,
             run_id=run_id, phase=phase, created_at=datetime.now(timezone.utc).isoformat(),
             status='preparing', settings=settings, runtime=versions())
    active = config.current()
    if active:
        m['experiment_id'] = active['directory'].name
        original = active['directory'] / 'experiment.yaml'
        if original.is_file():
            shutil.copy2(original, path / 'experiment.yaml')
    save_json(path / 'manifest.json', m)
    return path, m


def list_runs(family, size, phase, fallback):
    directory = root(phase)
    directory = Path(fallback) if directory is None else directory
    rows = []
    for p in sorted(directory.glob('*/manifest.json')):
        m = json.loads(p.read_text())
        if m.get('model_family', 'gpt2') == family and m.get('variant') == size:
            rows.append(dict(run_id=p.parent.name, path=str(p.parent.resolve()),
                status=m['status'], created_at=m['created_at'], variant=size, phase=phase,
                best_validation_loss=m.get('best_validation_loss')))
    return rows


def verify(directory, family, size, *, allow_interrupted=False):
    directory = Path(directory)
    m = json.loads((directory / 'manifest.json').read_text())
    if allow_interrupted and m.get('status') == 'training':
        raise ValueError('Запуск ещё обучается. Для оценки прерванного запуска сначала остановите его вручную.')
    interrupted = allow_interrupted and family == 'gpt2' and m.get('status') == 'interrupted'
    if (m.get('schema_version') != f'cmc.{family}_run.v1'
            or m.get('model_family', 'gpt2') != family or m.get('variant') != size
            or m.get('phase') != 'training' or (m.get('status') != 'completed' and not interrupted)
            or m.get('run_id') != directory.name):
        raise ValueError('Архив должен содержать завершённый запуск выбранной модели и размера.')
    from .archives import relative
    for section, prefix in (('snapshots', ''), ('checkpoint_files', ''), ('source_code', 'source_code/')):
        if interrupted and section == 'checkpoint_files':
            continue
        if not m.get(section):
            raise ValueError(f'Нет контрольных сумм: {section}')
        for name, digest in m[section].items():
            p = directory / relative(prefix + name)
            if not p.is_file() or p.is_symlink() or sha256(p) != digest:
                raise ValueError(f'Контрольная сумма не совпала: {prefix}{name}')
    if interrupted:
        from .interrupted import checkpoint_files
        return checkpoint_files(directory, m)
    return m


def import_archive(archive, family, size, destination=None):
    directory = root('training') if destination is None else Path(destination)
    if directory is None:
        raise ValueError('Сначала выберите папку эксперимента.')
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.import-', dir=directory) as tmp:
        unpack(archive, tmp)
        children = list(Path(tmp).iterdir())
        if len(children) != 1 or not children[0].is_dir():
            raise ValueError('В ZIP должен быть один каталог запуска.')
        source = children[0]
        m = verify(source, family, size)
        active = config.current()
        if active and m.get('experiment_id') != active['directory'].name:
            raise ValueError('Результат относится к другому эксперименту.')
        target = directory / source.name
        if target.exists():
            if verify(target, family, size) != m:
                raise FileExistsError(f'Другой запуск уже существует: {target}')
            return target
        save_json(source / 'import_report.json', dict(archive_sha256=sha256(archive),
            imported_at=datetime.now(timezone.utc).isoformat()))
        source.rename(target)
    return target


def import_pending(family, size):
    active = config.current()
    if not active:
        return []
    return [import_archive(p, family, size) for p in sorted((active['directory'] / 'imports').glob('*.zip'))]


def resolve(family, size, selection, fallback, *, allow_interrupted=False):
    directory = root('training')
    directory = Path(fallback) if directory is None else directory
    import_pending(family, size)
    if selection == 'latest':
        statuses = ('completed', 'interrupted', 'training') if allow_interrupted and family == 'gpt2' else ('completed',)
        rows = [r for r in list_runs(family, size, 'training', fallback) if r['status'] in statuses]
        if not rows:
            raise ValueError('Нет завершённых запусков. Обучите модель или положите ZIP результатов в imports/.')
        path = Path(max(rows, key=lambda r: r['created_at'])['path'])
    else:
        path = Path(selection).expanduser()
        if not path.is_absolute():
            if path.suffix.lower() == '.zip' and config.current():
                path = config.current()['directory'] / 'imports' / path
            else:
                path = directory / path
        if path.suffix.lower() == '.zip':
            path = import_archive(path, family, size, directory)
    path = path.resolve()
    return path, verify(path, family, size, allow_interrupted=allow_interrupted)


def export_run(directory, destination, *, filename_prefix=None):
    directory, destination = Path(directory), Path(destination)
    m = json.loads((directory / 'manifest.json').read_text())
    verify(directory, m.get('model_family', 'gpt2'), m['variant'])
    destination.mkdir(parents=True, exist_ok=True)
    if filename_prefix is None:
        filename_prefix = f"results_{m.get('model_family', 'gpt2')}_{m['variant']}"
    if not filename_prefix or Path(filename_prefix).name != filename_prefix:
        raise ValueError('Result prefix must be a simple filename.')
    archive = destination / f"{filename_prefix}_{directory.name}.zip"
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as out:
        for p in sorted(directory.rglob('*')):
            if p.is_file():
                out.write(p, directory.name + '/' + p.relative_to(directory).as_posix())
    return archive


def inference_source(relative, family):
    common = relative.startswith(('shared/prompts/', 'shared/prompt_formats/')) or relative in (
        'shared/environment.py', 'shared/observations.py', 'shared/responses.py',
        'shared/tasks.yaml', 'shared/experiment_tools/sequence.py', 'shared/experiment_tools/prompting.py')
    if family == 'hnet_gpt':
        return inference_source(relative, 'hnet') or relative in (
            'tasks/05_train_hnet_gpt/src/model.py', 'tasks/05_train_hnet_gpt/src/byte_codec.py',
            'tasks/05_train_hnet_gpt/src/architecture.py', 'tasks/05_train_hnet_gpt/src/checkpoints.py',
            'tasks/05_train_hnet_gpt/src/gpt2_backbone.py')
    if family == 'hnet':
        return common or relative.startswith(('tasks/04_train_hnet/vendor/', 'tasks/04_train_hnet/src/portable/')) or relative in (
            'tasks/04_train_hnet/src/model.py', 'tasks/04_train_hnet/src/byte_codec.py',
            'tasks/04_train_hnet/src/architecture.py', 'tasks/04_train_hnet/src/checkpoints.py')
    return common
