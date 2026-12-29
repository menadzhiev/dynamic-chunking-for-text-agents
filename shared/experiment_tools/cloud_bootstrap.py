"""Standard-library-only loading of an experiment and its verified dataset."""
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


def read(source, name):
    relative = PurePosixPath(name)
    if not relative.parts or relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name:
        raise ValueError('Недопустимый путь в пакете: '+name)
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            if len(z.namelist())!=len(set(z.namelist())):
                raise ValueError('Повторяющиеся имена в ZIP.')
            return z.read(name)
    path = source/name
    if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
        raise ValueError('Недопустимый файл пакета: '+name)
    return path.read_bytes()


def candidates(root, manifest_name, explicit=''):
    if explicit:
        path = Path(explicit)
        return [path.parent if path.name==manifest_name else path]
    return [p.parent for p in root.rglob(manifest_name)] + [p for p in root.rglob('*.zip') if zipfile.is_zipfile(p)]


def find_bundle(root, experiment_id, explicit=''):
    found = {}
    for source in candidates(root, 'manifest.json', explicit):
        try:
            m = json.loads(read(source,'manifest.json'))
            if m.get('schema')=='cmc.experiment_bundle.v1' and m.get('experiment_id')==experiment_id:
                found[m['bundle_id']] = (source,m)
        except (OSError,ValueError,KeyError,zipfile.BadZipFile):
            continue
    if len(found)!=1:
        raise ValueError(f'Для {experiment_id} нужен один пакет эксперимента; найдено {len(found)}. '
                         'Обнови Add Input или укажи BUNDLE_PATH.')
    return next(iter(found.values()))


def put(path, raw):
    if path.exists():
        if path.is_symlink() or path.read_bytes()!=raw:
            raise ValueError('Рабочая копия изменена: '+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_bytes(raw); tmp.replace(path)


def shared_dataset(root, expected_sha, explicit=''):
    found = {}
    for source in candidates(root,'cloud_dataset_manifest.json',explicit):
        try:
            m = json.loads(read(source,'cloud_dataset_manifest.json'))
            if m.get('schema')=='cmc.cloud_dataset.v1' and m.get('archive_sha256')==expected_sha:
                found[m['archive_sha256']] = (source,m)
        except (OSError,ValueError,KeyError,zipfile.BadZipFile):
            continue
    if not found:
        raise ValueError('Не подключён общий датасет нужной версии. Добавь cmc_dataset_…_cloud.zip через Add Input '
                         'или укажи DATASET_PATH. Ожидается SHA-256 '+expected_sha)
    source,m = next(iter(found.values()))
    if m.get('encoding')!='base64' or m.get('payload')!='dataset.zip.b64':
        raise ValueError('Неизвестный формат общего датасета.')
    payload = read(source,m['payload'])
    if hashlib.sha256(payload).hexdigest()!=m['payload_sha256']:
        raise ValueError('Повреждён общий датасет.')
    raw = base64.b64decode(payload,validate=True)
    if hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise ValueError('Контрольная сумма ZIP датасета не совпала.')
    return raw


def load(input_root, work_dir, experiment_id, *, bundle_path='', dataset_path=''):
    input_root, work_dir = Path(input_root).resolve(),Path(work_dir).resolve()
    source,m = find_bundle(input_root,experiment_id,bundle_path)
    identity = {k:v for k,v in m.items() if k!='bundle_id'}
    if hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()!=m['bundle_id']:
        raise ValueError('Повреждён manifest пакета эксперимента.')
    destination = work_dir/('bundle_'+m['bundle_id'][:16])
    for name,digest in m['files'].items():
        raw = read(source,name)
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('Повреждён файл: '+name)
        put(destination/name,raw)
    project = destination/'code'
    experiment = project/m['experiment_path']
    if not experiment.resolve().is_relative_to(project.resolve()):
        raise ValueError('Недопустимый путь эксперимента.')
    if m.get('dataset_external'):
        raw = shared_dataset(input_root,m['dataset_sha256'],dataset_path)
    else:
        payload = m.get('dataset_payload')
        if payload != dict(encoding='base64',path='code/data/dataset.zip.b64'):
            raise ValueError('Нужен актуальный пакет данных.')
        raw = base64.b64decode((destination/payload['path']).read_bytes(),validate=True)
    if hashlib.sha256(raw).hexdigest()!=m['dataset_sha256']:
        raise ValueError('Повреждён ZIP датасета.')
    put(project/'data/dataset.zip',raw)
    resume = m.get('resume_payload')
    if resume:
        if resume.get('encoding')!='base64' or resume.get('path')!='code/resume/parent_run.zip.b64':
            raise ValueError('Неизвестный формат продолжения.')
        raw = base64.b64decode((destination/resume['path']).read_bytes(),validate=True)
        if hashlib.sha256(raw).hexdigest()!=resume['sha256']:
            raise ValueError('Повреждён ZIP продолжения.')
        put(experiment/'imports/resume_parent.zip',raw)
        print('Продолжение включено:',resume['run_id'])
    print('Эксперимент:',experiment_id)
    print('Датасет проверен:',m['dataset_sha256'])
    return project,experiment,m


def notebook_source(experiment_id, platform='kaggle'):
    input_root = '/kaggle/input' if platform=='kaggle' else '/content'
    working = '/kaggle/working/cmc-test-assignment' if platform=='kaggle' else '/content/cmc-test-assignment'
    return f'''from pathlib import Path
import hashlib, json, os, sys, zipfile
EXPECTED_EXPERIMENT = {experiment_id!r}
BUNDLE_PATH = ""  # Обычно определяется автоматически.
DATASET_PATH = ""  # ZIP общего датасета или распакованный каталог; обычно автоматически.
INPUT_ROOT = Path({input_root!r})
WORK_DIR = Path({working!r})
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sources = [Path(BUNDLE_PATH)] if BUNDLE_PATH else [p.parent for p in INPUT_ROOT.rglob("manifest.json")]
if not BUNDLE_PATH:
    sources += [p for p in INPUT_ROOT.rglob("*.zip") if zipfile.is_zipfile(p)]
found = {{}}
for source in sources:
    try:
        if source.is_dir():
            meta = json.loads((source / "manifest.json").read_text())
        else:
            with zipfile.ZipFile(source) as z:
                meta = json.loads(z.read("manifest.json"))
        if meta.get("schema") == "cmc.experiment_bundle.v1" and meta.get("experiment_id") == EXPECTED_EXPERIMENT:
            found[meta["bundle_id"]] = (source, meta)
    except (KeyError, ValueError, OSError):
        continue
if len(found) != 1:
    raise ValueError(f"Нужен один пакет кода для {{EXPECTED_EXPERIMENT}}; найдено {{len(found)}}. Проверь Add Input.")
source, meta = next(iter(found.values()))
helper = "code/shared/experiment_tools/cloud_bootstrap.py"
if source.is_file():
    with zipfile.ZipFile(source) as z:
        raw = z.read(helper)
else:
    helper_path = source / helper
    if helper_path.is_symlink() or not helper_path.resolve().is_relative_to(source.resolve()):
        raise ValueError("Недопустимый загрузчик.")
    raw = helper_path.read_bytes()
if hashlib.sha256(raw).hexdigest() != meta["files"][helper]:
    raise ValueError("Повреждён загрузчик пакета.")
namespace = {{"__name__": "_cmc_cloud_loader"}}
exec(compile(raw, helper, "exec"), namespace)
PROJECT_ROOT, EXPERIMENT_DIR, manifest = namespace["load"](
    INPUT_ROOT, WORK_DIR, EXPECTED_EXPERIMENT, bundle_path=BUNDLE_PATH, dataset_path=DATASET_PATH)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
'''
