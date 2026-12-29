"""Same PyTorch training environment for Kaggle and Colab, including Tesla T4."""
from pathlib import Path
import os
import subprocess
import sys


def environment(project_root, family, environment_dir):
    # The notebook kernel need not have Craftax, Torch or even PyYAML yet.
    from shared.experiment_tools.registry import STAGES
    if family not in STAGES:
        raise ValueError(f'Unknown model family: {family!r}')
    stage = Path(project_root) / 'tasks' / STAGES[family]
    directory = Path(environment_dir)
    python = directory / 'bin/python'
    if not python.is_file():
        subprocess.run([sys.executable, '-m', 'venv', '--without-pip', '--system-site-packages', str(directory)], check=True)
    subprocess.run([sys.executable, '-m', 'pip', '--python', str(python), 'install',
                    '--disable-pip-version-check', '--quiet', '-r', str(stage / 'requirements.txt')], check=True)
    check = 'import torch; print("PyTorch:",torch.__version__); print("CUDA:",torch.cuda.is_available())'
    if family in ('gpt2', 'hnet_gpt'):
        check += '; from transformers import GPT2Model; print("GPT-2 import: OK")'
    if family in ('hnet', 'hnet_gpt'):
        check += '; import einops; print("H-Net portable: OK")'
    subprocess.run([str(python), '-c', check], check=True)
    return python


def train(python, script, output):
    env = dict(os.environ)
    env.update(JAX_PLATFORMS='cpu', TOKENIZERS_PARALLELISM='false', MPLBACKEND='Agg',
               HF_HUB_OFFLINE='1', USE_TF='0', USE_FLAX='0', PYTHONUNBUFFERED='1')
    command = [str(python), '-u', str(script), '--cloud', '--result-dir', str(output)]
    # A single captured stream prevents the notebook and inherited subprocess
    # descriptors from both publishing training output to Kaggle's log collector.
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)
