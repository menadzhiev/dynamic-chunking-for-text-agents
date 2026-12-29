"""GPT-2 adapter; ordinary and weighted losses share the same optimization path."""
from shared.experiment_tools.section_training import measure, collate
from shared.experiment_tools.section_training import fit as shared_fit
from . import resuming


def fit(model, *args, on_epoch_end=None, **kwargs):
    callback = (lambda metrics, history: on_epoch_end(model, metrics, history)) if on_epoch_end else None
    history, summary = shared_fit(model, *args, on_epoch_end=callback, resuming_module=resuming, **kwargs)
    summary['initial_validation_loss'] = summary['initial_validation']
    return history, summary
