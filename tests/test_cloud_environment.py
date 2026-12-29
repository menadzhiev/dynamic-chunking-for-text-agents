"""Cloud setup must run in the notebook kernel before project packages exist."""
from pathlib import Path
import os
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DependencyFreeEnvironmentTests(unittest.TestCase):
    def test_kaggle_and_colab_setup_without_site_packages_for_every_model_family(self):
        # -S is essential: a normal test runner already has Craftax installed and
        # cannot catch a bootstrap accidentally importing the training config.
        harness = r'''
import importlib, pathlib, subprocess, sys, tempfile
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
for platform in ('kaggle', 'colab'):
    api = importlib.import_module('shared.experiment_tools.platforms.' + platform)
    for family, stage in (('gpt2','03_train_gpt2'), ('hnet','04_train_hnet'), ('hnet_gpt','05_train_hnet_gpt')):
        for existing in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                python = root/'env/bin/python'
                if existing:
                    python.parent.mkdir(parents=True)
                    python.touch()
                with patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0)) as run:
                    result = api.environment(root, family, root/'env')
                assert result == python
                commands = [call.args[0] for call in run.call_args_list]
                assert len(commands) == (2 if existing else 3), commands
                if not existing:
                    assert commands[0][:3] == [sys.executable, '-m', 'venv']
                install, verify = commands[-2:]
                assert install[:6] == [sys.executable,'-m','pip','--python',str(python),'install'], install
                assert pathlib.Path(install[-1]) == root/'tasks'/stage/'requirements.txt'
                assert verify[:2] == [str(python), '-c']
                assert all(call.kwargs['check'] for call in run.call_args_list)
for prefix in ('craftax','jax','torch','yaml','transformers','einops','shared.prompt_formats','shared.experiment_tools.config'):
    assert not any(name == prefix or name.startswith(prefix+'.') for name in sys.modules), prefix
print('STDLIB_ONLY_SETUP_OK')
'''
        result = subprocess.run([sys.executable, '-S', '-c', harness, str(ROOT)],
            cwd=ROOT, env={**os.environ, 'PYTHONPATH':''}, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('STDLIB_ONLY_SETUP_OK', result.stdout)


if __name__ == '__main__': unittest.main()
