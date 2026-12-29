"""H-Net run routing using the common experiment registry."""
from pathlib import Path
from shared.experiment_tools.io import save_json, sha256, versions, read_rows, write_rows
from shared.experiment_tools.devices import choose_device
from shared.experiment_tools import config, results
from shared.experiment_tools.io import update_manifest
STAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = STAGE_ROOT.parents[1]
SCHEMA = 'cmc.hnet_run.v1'


def variant():
    return config.current()['size'] if config.current() else '5m'


def fallback(phase, stage_root):
    return Path(stage_root) / variant() / phase / 'runs'


def new_run(phase, settings, *, stage_root=STAGE_ROOT):
    return results.new_run('hnet', variant(), phase, settings, fallback(phase, stage_root))[0]


def list_runs(phase='training', *, stage_root=STAGE_ROOT):
    return results.list_runs('hnet', variant(), phase, fallback(phase, stage_root))


def resolve_training_run(selection='latest', *, stage_root=STAGE_ROOT):
    return results.resolve('hnet', variant(), selection, fallback('training', stage_root))


def import_training_archive(path, *, stage_root=STAGE_ROOT):
    return results.import_archive(path, 'hnet', variant(), results.root('training') or fallback('training', stage_root))


def import_pending_archives(*, stage_root=STAGE_ROOT):
    return results.import_pending('hnet', variant())


def verify_run_integrity(directory, manifest):
    results.verify(directory, 'hnet', manifest['variant'])
