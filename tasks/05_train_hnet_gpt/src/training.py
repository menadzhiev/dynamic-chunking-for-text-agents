"""H-Net + GPT-2 adapter for the shared, separately normalized language-model objective."""
from shared.experiment_tools.section_training import collate, empty_sums, add, forward, measure
from shared.experiment_tools.section_training import fit as shared_fit
from . import resuming


def fit(*args, **kwargs):
    return shared_fit(*args, **kwargs, resuming_module=resuming)
