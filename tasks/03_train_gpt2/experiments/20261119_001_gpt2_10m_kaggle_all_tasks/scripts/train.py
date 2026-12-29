"""Experiment entry point. Customize selection or training here when needed."""
from pathlib import Path
import os
import runpy
import sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = next(p for p in EXPERIMENT_DIR.parents if (p / 'shared/experiment_tools/config.py').is_file())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from shared.experiment_tools import config, datasets, packaging, results
from shared.experiment_tools.platforms import local


def settings():
    return config.load(EXPERIMENT_DIR)


def prepare(cfg):
    return runpy.run_path(str(EXPERIMENT_DIR/'scripts/prepare_data.py'))['prepare'](cfg)


def preflight(cfg, data):
    return runpy.run_path(str(EXPERIMENT_DIR/'scripts/prepare_data.py'))['preflight'](cfg,data)


def show_data(data,preview_task='collect_iron'):
    return runpy.run_path(str(EXPERIMENT_DIR/'scripts/prepare_data.py'))['show'](data,preview_task)


def train(cfg, data):
    return local.run(cfg, data)


def execute(cfg, data, *, cloud=False, result_dir=None):
    from shared.experiment_tools.prompting import check_prepared
    check_prepared(cfg, data)
    runpy.run_path(str(EXPERIMENT_DIR/'scripts/prepare_data.py'))['check_prepared'](cfg,data)
    if cfg['platform'] in ('kaggle', 'colab') and not cloud:
        preflight(cfg, data)
        archive, notebook = packaging.build(cfg)
        print('Импортируй ноутбук в', cfg['platform'], ':', notebook)
        print('Подключи архив эксперимента:', archive)
        return dict(archive=archive, notebook=notebook)
    if cloud and cfg['training']['device'] != 'cpu':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Включи GPU в настройках облачного ноутбука перед обучением.')
    session, summary = train(cfg, data)
    print('Каталог запуска:', session.run_dir)
    print('Остановка:', summary.get('stop_reason'), '| обновлений за запуск:', summary.get('optimizer_steps_this_run'),
          '| всего обновлений:', summary.get('optimizer_steps'), '| полных эпох:', summary.get('completed_epochs'),
          '| позиция в эпохах:', summary.get('epoch_progress'), flush=True)
    if cloud:
        archive = results.export_run(session.run_dir, result_dir or EXPERIMENT_DIR / 'packages/results')
        print('Скачай результат до остановки сессии:', archive, flush=True)
    return session, summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cloud', action='store_true')
    parser.add_argument('--result-dir', type=Path)
    parser.add_argument('--preview-json', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cfg = settings()
    data = prepare(cfg)
    if args.preview_json:
        from shared.experiment_tools.dataset_view import write_preview
        write_preview(data,args.preview_json)
        print('Предпросмотр подготовлен:',args.preview_json)
    elif args.check_only:
        print(preflight(cfg,data))
    else:
        show_data(data)
        execute(cfg, data, cloud=args.cloud, result_dir=args.result_dir)
