"""H-Net + GPT-2 run routing using the common experiment registry."""
from pathlib import Path
from shared.experiment_tools.io import save_json, sha256, versions, read_rows, write_rows
from shared.experiment_tools.devices import choose_device
from shared.experiment_tools import config, results
from shared.experiment_tools.io import update_manifest
STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = STAGE_ROOT.parents[1]
SCHEMA = 'cmc.hnet_gpt_run.v1'


def variant():
    return config.current()['size'] if config.current() else '5m'


def fallback(phase, stage_root):
    return Path(stage_root) / variant() / phase / 'runs'


def new_run(phase, settings, *, stage_root=STAGE_ROOT):
    return results.new_run('hnet_gpt', variant(), phase, settings, fallback(phase, stage_root))[0]


def list_runs(phase='training', *, stage_root=STAGE_ROOT):
    return results.list_runs('hnet_gpt', variant(), phase, fallback(phase, stage_root))


def resolve_training_run(selection='latest', *, stage_root=STAGE_ROOT):
    return results.resolve('hnet_gpt', variant(), selection, fallback('training', stage_root))


def import_training_archive(path, *, stage_root=STAGE_ROOT):
    return results.import_archive(path, 'hnet_gpt', variant(), results.root('training') or fallback('training', stage_root))


def import_pending_archives(*, stage_root=STAGE_ROOT):
    return results.import_pending('hnet_gpt', variant())


def verify_run_integrity(directory, manifest):
    results.verify(directory, 'hnet_gpt', manifest['variant'])
