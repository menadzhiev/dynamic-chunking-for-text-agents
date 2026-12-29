from pathlib import Path
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = next(p for p in EXPERIMENT_DIR.parents if (p/'shared/experiment_tools/config.py').is_file())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from shared.experiment_tools import benchmark, config, datasets, results


def settings():
    return config.load(EXPERIMENT_DIR)

prepare = benchmark.prepare_data
preflight = benchmark.preflight
execute = benchmark.execute

def show_data(data, preview_task=None):
    return datasets.show(data, task=preview_task)

if __name__ == '__main__':
    import argparse
    from shared.experiment_tools.dataset_view import write_preview
    parser=argparse.ArgumentParser()
    parser.add_argument('--cloud',action='store_true')
    parser.add_argument('--result-dir',type=Path)
    parser.add_argument('--preview-json',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    cfg=settings();data=prepare(cfg)
    if args.preview_json:
        write_preview(data,args.preview_json)
    elif args.check_only:
        print(preflight(cfg,data))
    else:
        if not args.cloud:
            show_data(data)
        execute(cfg,data,cloud=args.cloud,result_dir=args.result_dir)
