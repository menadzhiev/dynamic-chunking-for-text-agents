"""Cloud bootstrap survives recursive ZIP extraction without changing dataset bytes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import yaml

from shared.experiment_tools import config, packaging
from test_experiment_layout import dataset


class CloudPayloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.data = dataset(self.root)

    def bundle(self, family='gpt2', platform='kaggle'):
        stage = config.PROJECT_ROOT / 'tasks' / config.STAGES[family]
        tmp = tempfile.TemporaryDirectory(prefix='test_payload_', dir=stage / 'experiments')
        self.addCleanup(tmp.cleanup)
        exp = Path(tmp.name)
        shutil.copytree(stage / 'templates/experiment', exp, dirs_exist_ok=True)
        path = exp / 'experiment.yaml'
        doc = yaml.safe_load(path.read_text())
        doc['data']['archive'] = str(self.data)
        doc['platform'] = platform
        path.write_text(yaml.safe_dump(doc))
        bundle, notebook = packaging.build(config.load(exp))
        bootstrap = ''.join(json.loads(notebook.read_text())['cells'][1]['source'])
        return bundle, bootstrap

    def run_bootstrap(self, code, inputs, working):
        for original in ('/kaggle/input', '/content'):
            code = code.replace(f'INPUT_ROOT = Path("{original}")', f'INPUT_ROOT = Path({str(inputs)!r})')
        for original in ('/kaggle/working/cmc-test-assignment', '/content/cmc-test-assignment'):
            code = code.replace(f'WORK_DIR = Path("{original}")', f'WORK_DIR = Path({str(working)!r})')
        return subprocess.run([sys.executable, '-c', code], cwd=self.root,
            env=dict(os.environ, PYTHONPATH=''), capture_output=True, text=True, timeout=30)

    def unpack(self, archive, destination):
        with zipfile.ZipFile(archive) as z:
            z.extractall(destination)
        # Reproduce the automatic recursive extraction seen on Kaggle.
        for nested in destination.rglob('*.zip'):
            with zipfile.ZipFile(nested) as z:
                z.extractall(nested.with_suffix(''))
            nested.unlink()

    def assert_restored(self, working):
        paths = list(working.glob('bundle_*/code/data/dataset.zip'))
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0].read_bytes(), self.data.read_bytes())
        with zipfile.ZipFile(paths[0]) as z:
            self.assertIsNone(z.testzip())
        return paths[0]

    def test_both_models_and_platforms_load_zip_and_recursively_unpacked_input(self):
        for family in ('gpt2', 'hnet'):
            for platform in ('kaggle', 'colab'):
                archive, code = self.bundle(family, platform)
                for mode in ('zip', 'unpacked'):
                    with self.subTest(family=family, platform=platform, mode=mode):
                        base = self.root / f'{family}_{platform}_{mode}'
                        inputs = base / 'input'; inputs.mkdir(parents=True)
                        working = base / 'working'
                        if mode == 'zip':
                            shutil.copy2(archive, inputs / 'experiment_bundle.zip')
                        else:
                            self.unpack(archive, inputs / 'dataset')
                            payload = inputs / 'dataset/code/data/dataset.zip.b64'
                            self.assertTrue(payload.is_file())
                            self.assertFalse(zipfile.is_zipfile(payload))
                            self.assertFalse(list(inputs.rglob('*.zip')))
                        before = {p.relative_to(inputs): p.read_bytes() for p in inputs.rglob('*') if p.is_file()}
                        result = self.run_bootstrap(code, inputs, working)
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        restored = self.assert_restored(working)
                        stamp = restored.stat().st_mtime_ns
                        result = self.run_bootstrap(code, inputs, working)
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertEqual(restored.stat().st_mtime_ns, stamp)
                        after = {p.relative_to(inputs): p.read_bytes() for p in inputs.rglob('*') if p.is_file()}
                        self.assertEqual(after, before)

    def test_corrupt_transport_is_rejected_before_dataset_is_created(self):
        archive, code = self.bundle()
        inputs = self.root / 'input'; self.unpack(archive, inputs)
        payload = inputs / 'code/data/dataset.zip.b64'
        payload.write_bytes(payload.read_bytes() + b'corrupt')
        result = self.run_bootstrap(code, inputs, self.root / 'working')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Повреждён файл', result.stderr)
        self.assertFalse(list((self.root / 'working').rglob('dataset.zip')))

    def test_restored_dataset_hash_and_existing_file_are_checked(self):
        archive, code = self.bundle()
        inputs = self.root / 'input'; self.unpack(archive, inputs)
        path = inputs / 'manifest.json'; manifest = json.loads(path.read_text())
        original_hash = manifest['dataset_sha256']
        manifest['dataset_sha256'] = '0' * 64
        path.write_text(json.dumps(manifest))
        result = self.run_bootstrap(code, inputs, self.root / 'working')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Повреждён восстановленный ZIP', result.stderr)
        manifest['dataset_sha256'] = original_hash; path.write_text(json.dumps(manifest))
        result = self.run_bootstrap(code, inputs, self.root / 'working')
        self.assertEqual(result.returncode, 0, result.stderr)
        restored = self.assert_restored(self.root / 'working')
        restored.write_bytes(b'local changes')
        result = self.run_bootstrap(code, inputs, self.root / 'working')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Рабочая копия датасета изменена', result.stderr)
        self.assertEqual(restored.read_bytes(), b'local changes')

    def test_legacy_intact_zip_works_and_unpacked_legacy_reports_required_update(self):
        archive, code = self.bundle()
        inputs = self.root / 'input'; self.unpack(archive, inputs)
        path = inputs / 'manifest.json'; manifest = json.loads(path.read_text())
        del manifest['dataset_payload']
        del manifest['files']['code/data/dataset.zip.b64']
        (inputs / 'code/data/dataset.zip.b64').unlink()
        nested = inputs / 'code/data/dataset.zip'; nested.write_bytes(self.data.read_bytes())
        manifest['files']['code/data/dataset.zip'] = hashlib.sha256(nested.read_bytes()).hexdigest()
        path.write_text(json.dumps(manifest))
        result = self.run_bootstrap(code, inputs, self.root / 'legacy_intact')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_restored(self.root / 'legacy_intact')
        with zipfile.ZipFile(nested) as z:
            z.extractall(nested.with_suffix(''))
        nested.unlink()
        result = self.run_bootstrap(code, inputs, self.root / 'legacy_unpacked')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Загрузите обновлённые experiment_bundle.zip и train.ipynb', result.stderr)
