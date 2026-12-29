"""Evaluation dispatch and result import for a copied experiment."""
import importlib
from . import config, results


def prepare(cfg):
    family, size = cfg['model']['family'], cfg['model']['size']
    config.activate(cfg['directory'], family, size)
    results.import_pending(family, size)
    settings = cfg['evaluation']
    if family == 'gpt2':
        module = importlib.import_module('tasks.03_train_gpt2.src.evaluation_workflow')
        return module.prepare_evaluation(size, settings)
    module = importlib.import_module(f'tasks.{config.STAGES[family]}.src.evaluation')
    return module.prepare(settings)


def implementation(cfg):
    if cfg['model']['family'] == 'gpt2':
        return importlib.import_module('tasks.03_train_gpt2.src.evaluation_workflow')
    return importlib.import_module(f"tasks.{config.STAGES[cfg['model']['family']]}.src.evaluation")


def offline(cfg, session):
    module = implementation(cfg)
    return module.evaluate_offline(session) if cfg['model']['family'] == 'gpt2' else module.offline(session)


def online(cfg, session):
    module = implementation(cfg)
    return module.evaluate_online(session) if cfg['model']['family'] == 'gpt2' else module.online(session)


def finish(cfg, session):
    module = implementation(cfg)
    return module.finish_evaluation(session) if cfg['model']['family'] == 'gpt2' else module.finish(session)


def replays(cfg, session, limit=3):
    return implementation(cfg).show_replays(session, limit=limit)
