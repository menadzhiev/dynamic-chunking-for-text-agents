"""Freeze experiment code with embedded/shared data; preserve the editable notebook."""
from pathlib import Path
import base64
import hashlib
import json
import tempfile
import zipfile

from .config import PROJECT_ROOT, STAGES
from .io import sha256

SCHEMA = 'cmc.experiment_bundle.v1'


def build(cfg):
    if cfg['platform'] not in ('kaggle', 'colab'):
        raise ValueError('Выберите Kaggle или Colab.')
    root = PROJECT_ROOT
    directory = cfg['directory']
    if not directory.is_relative_to(root):
        raise ValueError('Папка эксперимента должна находиться внутри проекта.')
    # Explicit source allowlist: exclude results, credentials and unrelated tasks.
    paths = set(root.glob('shared/**/*.py')) | set(root.glob('shared/prompts/templates/*.txt'))
    paths |= set(root.glob('shared/worlds/data/*.json')) | {root / 'shared/tasks.yaml'}
    paths |= {root / 'tasks/02_prepare_dataset/scripts/compact_prompt.py'}
    families = {'gpt2', cfg['model']['family']}
    if cfg['model']['family'] == 'hnet_gpt':
        families.add('hnet')  # Shared causal H-Net hierarchy and portable kernels.
    for family in sorted(families):
        stage = root / 'tasks' / STAGES[family]
        paths |= set(stage.glob('src/**/*.py')) | set(stage.glob('src/*.json'))
        paths |= set(stage.glob('configs/**/*.json')) | set(stage.glob('configs/**/*.yaml'))
        paths.add(stage / 'requirements.txt')
        if family in ('hnet', 'hnet_gpt'):
            paths |= {p for p in (stage / 'vendor').rglob('*') if p.is_file()
                      and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    contents = {'code/' + p.relative_to(root).as_posix(): p.read_bytes() for p in paths}
    for p in (directory / 'scripts').glob('*.py'):
        contents['code/' + p.relative_to(root).as_posix()] = p.read_bytes()
    if cfg.get('prompt'):
        builder_path = (directory / cfg['prompt']['builder']).resolve()
        if not builder_path.is_relative_to(directory):
            raise ValueError('Построитель должен находиться внутри эксперимента.')
        contents['code/' + builder_path.relative_to(root).as_posix()] = builder_path.read_bytes()
    import yaml
    original = yaml.safe_load((directory / 'experiment.yaml').read_text())
    original['data']['archive'] = 'data/dataset.zip'
    original['model'].pop('backend', None)
    resume_payload = None
    if cfg['training'].get('resume_from') is not None:
        import importlib
        from . import results
        stage = STAGES[cfg['model']['family']]
        parent = importlib.import_module(f'tasks.{stage}.src.resuming').resolve(cfg)
        with tempfile.TemporaryDirectory(prefix='cmc_resume_bundle_') as temporary:
            parent_zip = results.export_run(parent, temporary)
            parent_raw = parent_zip.read_bytes()
        payload_path = 'code/resume/parent_run.zip.b64'
        contents[payload_path] = base64.b64encode(parent_raw)
        resume_payload = dict(encoding='base64', path=payload_path, run_id=parent.name,
                              sha256=hashlib.sha256(parent_raw).hexdigest())
        original['training']['resume_from'] = 'imports/resume_parent.zip'
    experiment_path = directory.relative_to(root).as_posix()
    contents[f'code/{experiment_path}/experiment.yaml'] = yaml.safe_dump(original, allow_unicode=True, sort_keys=False).encode()
    # Kaggle recursively unpacks ZIP uploads. Transport the original ZIP as text
    # and restore its exact bytes in the writable cloud workspace after verification.
    delivery = cfg['data'].get('cloud_delivery', 'embedded')
    if delivery not in ('embedded', 'shared'):
        raise ValueError('data.cloud_delivery must be embedded or shared.')
    dataset_payload = 'code/data/dataset.zip.b64'
    if delivery == 'embedded':
        contents[dataset_payload] = base64.b64encode(cfg['archive'].read_bytes())
    else:
        from .cloud_data import build as dataset_bundle
        dataset_bundle(cfg['archive'])
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in sorted(contents.items())}
    manifest = dict(schema=SCHEMA, experiment_id=directory.name, family=cfg['model']['family'],
        size=cfg['model']['size'], platform=cfg['platform'],
        implementation={'hnet': 'hnet_portable', 'hnet_gpt': 'hnet_gpt_portable', 'gpt2': 'gpt2'}[cfg['model']['family']],
        experiment_path=experiment_path,
        dataset_sha256=sha256(cfg['archive']), files=hashes)
    if delivery == 'embedded':
        manifest['dataset_payload'] = dict(encoding='base64', path=dataset_payload)
    else:
        manifest['dataset_external'] = dict(schema='cmc.cloud_dataset.v1', manifest='cloud_dataset_manifest.json')
    if resume_payload:
        manifest['resume_payload'] = resume_payload
    manifest['bundle_id'] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    target = directory / 'packages' / cfg['platform']
    target.mkdir(parents=True, exist_ok=True)
    names = cfg.get('artifacts', {})
    notebook_name = names.get('train_notebook', 'train.ipynb')
    bundle_name = names.get('bundle', 'experiment_bundle.zip')
    if any(Path(name).name != name for name in (notebook_name, bundle_name)):
        raise ValueError('Artifact names must be simple filenames.')
    notebook = target / notebook_name
    if not notebook.is_file():
        raise FileNotFoundError('Нет train.ipynb для выбранной площадки: скопируйте полный шаблон эксперимента.')
    # Content-addressed bundles are reusable; an updated bundle replaces only its generated ZIP.
    archive = target / bundle_name
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            old = json.loads(z.read('manifest.json'))
            if old == manifest and set(z.namelist()) == set(contents) | {'manifest.json'}:
                if all(hashlib.sha256(z.read(n)).hexdigest() == digest for n, digest in hashes.items()):
                    return archive, notebook
    with tempfile.NamedTemporaryFile(dir=target, suffix='.tmp', delete=False) as f:
        temporary = Path(f.name)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for name, raw in contents.items():
                z.writestr(name, raw)
            z.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive, notebook
