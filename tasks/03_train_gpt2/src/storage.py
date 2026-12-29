"""GPT-2 run routing; file operations and imports are shared."""
from pathlib import Path
from shared.experiment_tools.io import save_json, sha256, versions, read_rows, write_rows
from shared.experiment_tools.devices import choose_device
from shared.experiment_tools import results
from shared.experiment_tools.io import update_manifest

STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = STAGE_ROOT.parents[1]
DATA_DIR = PROJECT_ROOT / 'tasks/02_prepare_dataset/training_data'
VARIANTS = ('5m', '10m')


def runs_root(variant, phase, *, stage_root=STAGE_ROOT):
    if variant not in VARIANTS or phase not in ('training', 'evaluation'):
        raise ValueError('Choose 5m/10m and training/evaluation.')
    return results.root(phase) or Path(stage_root) / variant / phase / 'runs'


def new_run(variant, phase, settings, *, stage_root=STAGE_ROOT):
    return results.new_run('gpt2', variant, phase, settings, runs_root(variant, phase, stage_root=stage_root))



def list_runs(variant, phase='training', *, stage_root=STAGE_ROOT):
    return results.list_runs('gpt2', variant, phase, runs_root(variant, phase, stage_root=stage_root))


def resolve_training_run(variant, selection='latest', *, stage_root=STAGE_ROOT, allow_interrupted=False):
    return results.resolve('gpt2', variant, selection, runs_root(variant, 'training', stage_root=stage_root),
                           allow_interrupted=allow_interrupted)
