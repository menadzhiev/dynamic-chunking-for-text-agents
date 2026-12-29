"""Resolve one copied experiment and its model defaults."""
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
import json
import math
from shared import prompt_formats as prompts
from .devices import choose_device
from .registry import STAGES
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_active = ContextVar('cmc_experiment', default=None)


def current():
    return _active.get()


def activate(directory, family, size):
    value = dict(directory=Path(directory).resolve(), family=family, size=size)
    _active.set(value)
    return value


def load(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path /= 'experiment.yaml'
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict) or cfg.get('schema') != 'cmc.experiment.v1':
        raise ValueError('Нужен experiment.yaml формата cmc.experiment.v1.')
    family, size = cfg['model']['family'], cfg['model']['size']
    if family not in STAGES or size not in ('5m', '10m'):
        raise ValueError('Выберите gpt2/hnet/hnet_gpt и 5m/10m.')
    if cfg['platform'] not in ('local', 'kaggle', 'colab'):
        raise ValueError('Выберите local, kaggle или colab.')
    stage = PROJECT_ROOT / 'tasks' / STAGES[family]
    defaults = yaml.safe_load((stage / 'configs' / size / 'training.yaml').read_text())
    cfg = deepcopy(cfg)
    cfg['training'] = {**defaults, **cfg.get('training', {})}
    cfg['model_config'] = {**json.loads((stage / 'configs' / size / 'model.json').read_text()),
                           **cfg['model'].get('overrides', {})}
    # Old auto/portable settings are accepted, but the removed CUDA variant must never run silently.
    legacy_backend = cfg['model'].pop('backend', None)
    allowed = (None, 'auto', 'portable') if family in ('hnet', 'hnet_gpt') else (None, 'auto', 'torch')
    if legacy_backend not in allowed:
        raise ValueError('Выбор backend удалён. H-Net использует одну portable-реализацию на всех площадках.')
    if family in ('hnet', 'hnet_gpt'):
        import importlib
        cfg['model_config'] = importlib.import_module(f'tasks.{STAGES[family]}.src.architecture').resolve(cfg['model_config'])
    cfg['directory'] = path.parent
    cfg['stage'] = stage
    archive = Path(cfg['data']['archive']).expanduser()
    cfg['archive'] = archive.resolve() if archive.is_absolute() else (PROJECT_ROOT / archive).resolve()
    return cfg


def validate_training(settings):
    settings = deepcopy(settings)
    if 'loss' in settings:
        from .section_loss import validate
        settings['loss'] = validate(settings['loss'])
    settings.setdefault("input_format", prompts.FULL_FORMAT)
    if settings["input_format"] not in prompts.FORMATS:
        raise ValueError("Unsupported input format.")
    settings.setdefault("gradient_checkpointing", settings["input_format"] == prompts.FULL_FORMAT)
    if type(settings["gradient_checkpointing"]) is not bool:
        raise ValueError("gradient_checkpointing must be a boolean.")
    settings.setdefault("gradient_accumulation_steps", 1)
    settings.setdefault('max_optimizer_steps', None)
    settings.setdefault('resume_from', None)
    settings.setdefault('lr_schedule', 'cosine')
    settings.setdefault('warmup_steps', 100)
    settings.setdefault('initial_validation', True)
    if settings['max_optimizer_steps'] is not None and (
            type(settings['max_optimizer_steps']) is not int or settings['max_optimizer_steps'] <= 0):
        raise ValueError('max_optimizer_steps must be a positive integer or null.')
    if settings['resume_from'] is not None and (
            not isinstance(settings['resume_from'], str) or not settings['resume_from'].strip()):
        raise ValueError('resume_from must be a nonempty run ID/path, latest, or null.')
    if settings['lr_schedule'] not in ('cosine', 'constant_with_warmup'):
        raise ValueError('lr_schedule must be cosine or constant_with_warmup.')
    if type(settings['warmup_steps']) is not int or settings['warmup_steps'] < 0:
        raise ValueError('warmup_steps must be a nonnegative integer.')
    if type(settings['initial_validation']) is not bool:
        raise ValueError('initial_validation must be boolean.')
    for key in ("epochs", "batch_size", "num_threads", "log_every", "gradient_accumulation_steps"):
        if type(settings.get(key)) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("seed", "split_seed"):
        if type(settings.get(key)) is not int or not 0 <= settings[key] < 2**32:
            raise ValueError(f"{key} must be an integer in [0, 2**32).")
    for key in ("learning_rate", "gradient_clip"):
        if (type(settings.get(key)) not in (int, float)
                or not math.isfinite(settings[key]) or settings[key] <= 0):
            raise ValueError(f"{key} must be a positive finite number.")
    if (not math.isfinite(settings.get("weight_decay", -1))
            or settings["weight_decay"] < 0):
        raise ValueError("weight_decay must be finite and nonnegative.")
    if not 0 <= settings.get("warmup_fraction", -1) < 1:
        raise ValueError("warmup_fraction must be in [0, 1).")
    settings["device"] = choose_device(settings.get("device", "auto"))
    return settings
