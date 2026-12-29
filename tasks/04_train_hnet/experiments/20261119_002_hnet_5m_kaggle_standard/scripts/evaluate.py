"""This experiment's report evaluation. Inference starts only on explicit calls."""
from pathlib import Path
import importlib
import os
import sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = next(p for p in EXPERIMENT_DIR.parents if (p/'shared/experiment_tools/config.py').is_file())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from shared.experiment_tools import config, results
from shared.experiment_tools import report_evaluation as report, report_figures as figures

# Re-running the setup cell must pick up reporting fixes in an existing kernel.
report = importlib.reload(report)
figures = importlib.reload(figures)


def settings():
    cfg = config.load(EXPERIMENT_DIR)
    config.activate(EXPERIMENT_DIR, cfg['model']['family'], cfg['model']['size'])
    return cfg


def import_models(cfg):
    return results.import_pending(cfg['model']['family'], cfg['model']['size'])


def list_runs(cfg):
    return results.list_runs(cfg['model']['family'], cfg['model']['size'], 'training', EXPERIMENT_DIR/'runs')


prepare = report.prepare
offline = report.offline
online = report.online
finish = report.finish
passport = report.passport
plan = report.plan
prompt_example = report.prompt_example
behavior = report.behavior
export = report.export
plot = figures.plot
checkpoint_inventory = figures.checkpoint_inventory


if __name__ == '__main__':
    cfg = settings()
    import_models(cfg)
    session = prepare(cfg)
    offline(session)
    online(session)
    finish(session)
    plot(session)
    print('Результаты:', session.run_dir)
