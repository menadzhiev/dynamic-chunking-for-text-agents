"""Independent experiment prompt functions, public inputs and frozen run copies."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json


FORMAT = 'cmc.experiment_prompt.v1'
CONTEXT_FORMAT = 'cmc.context.v2'
CONTEXT_SCHEMA = 'cmc.context_dataset.v2'
STATE_FIELDS = ('timestep', 'position', 'facing', 'health', 'energy', 'food', 'drink',
                'sleeping', 'light_level', 'inventory')


def public_step(step):
    """Keep received observations and visible action results; drop maps and hidden entities."""
    out = {key: deepcopy(step.get(key)) for key in (
        'decision_index', 'observation', 'reasoning', 'predicted_action', 'executed_action', 'reward')}
    for name in ('state_before', 'state_after'):
        state = step.get(name) or {}
        out[name] = {key: deepcopy(state[key]) for key in STATE_FIELDS if key in state}
    return out


def trajectory_id(task, world, generation):
    return f'{task}:{world}:{generation}'


def load_context(document, project_root):
    source = document.get('source') or {}
    path = Path(source['path'])
    if not path.is_absolute():
        path = Path(project_root) / path
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != source['sha256']:
        raise ValueError(f'Original trajectory changed since preparation: {path}')
    episode = json.loads(raw)
    for key in ('task', 'environment_seed', 'generation_seed'):
        if episode['config'][key] != document[key]:
            raise ValueError(f'Context identity differs: {path}')
    steps = episode['steps']
    if any(s.get('decision_index') != i for i, s in enumerate(steps, 1)):
        raise ValueError(f'Context step indices differ: {path}')
    instruction = episode['task']['instruction']
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError(f'Context instruction is empty: {path}')
    for row in document['examples']:
        index = row['decision_index']
        if type(index) is not int or not 1 <= index <= len(steps):
            raise ValueError(f'Context decision is absent: {path}')
        if not isinstance(steps[index - 1].get('observation'), str) or not steps[index - 1]['observation'].strip():
            raise ValueError(f'Context observation is empty: {path}')
    context = dict(trajectory_id=trajectory_id(document['task'], document['environment_seed'], document['generation_seed']),
        task=document['task'], environment_seed=document['environment_seed'], generation_seed=document['generation_seed'],
        instruction=instruction, steps=[public_step(s) for s in steps])
    return context, dict(path=str(path.resolve()), sha256=digest)


@dataclass(frozen=True)
class PromptBuilder:
    path: Path
    raw: bytes
    history_steps: int
    function: object

    @property
    def digest(self):
        return hashlib.sha256(self.raw).hexdigest()

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.metadata, sort_keys=True).encode()).hexdigest()

    @property
    def metadata(self):
        return dict(schema='cmc.experiment_prompt.v1', file='prompt.py',
                    builder_sha256=self.digest, history_steps=self.history_steps)

    def build(self, instruction, observation, history=()):
        # Both offline and online callers expose exactly the same public history shape.
        previous = [public_step(s) for s in history if s.get('executed_action') is not None]
        previous = previous[-self.history_steps:] if self.history_steps else []
        text = self.function(instruction, observation, previous, history_steps=self.history_steps)
        if not isinstance(text, str) or not text.strip():
            raise ValueError('build_prompt должен вернуть непустую строку.')
        return text

    def render(self, row, contexts):
        context = contexts[row['context']['trajectory_id']]
        index = row['decision_index'] - 1
        # Never pass this decision's answer/results or any following decision to user code.
        return self.build(context['instruction'], context['steps'][index]['observation'], context['steps'][:index])


def load_builder(path, history_steps=5, *, expected_sha256=None):
    path = Path(path).resolve()
    if type(history_steps) is not int or history_steps < 0:
        raise ValueError('prompt.history_steps должен быть целым неотрицательным числом.')
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('Построитель промпта отличается от сохранённой версии обучения.')
    # Each load has its own globals. No shared import name or sys.path mutation.
    namespace = {'__file__': str(path), '__name__': '_cmc_prompt_' + hashlib.sha256(raw).hexdigest()}
    exec(compile(raw, str(path), 'exec'), namespace)
    function = namespace.get('build_prompt')
    if not callable(function):
        raise ValueError(f'В {path} нужна функция build_prompt(instruction, observation, history, *, history_steps).')
    return PromptBuilder(path, raw, history_steps, function)


def for_experiment(cfg):
    spec = cfg.get('prompt')
    if not isinstance(spec, dict):
        raise ValueError('Добавьте prompt.builder: scripts/prompt.py в experiment.yaml.')
    path = (cfg['directory'] / spec.get('builder', 'scripts/prompt.py')).resolve()
    if not path.is_relative_to(cfg['directory']):
        raise ValueError('Построитель промпта должен находиться внутри папки эксперимента.')
    return load_builder(path, spec.get('history_steps', 5))


def freeze(data_dir, run_dir):
    m = json.loads((Path(data_dir) / 'dataset_manifest.json').read_text())
    spec = m.get('prompt')
    if not spec:
        return None
    builder = load_builder(Path(data_dir) / 'prompt.py', spec['history_steps'], expected_sha256=spec['builder_sha256'])
    if builder.metadata != spec or m['input_builder_sha256'] != builder.digest:
        raise ValueError('Сохранённый построитель не соответствует подготовленным данным.')
    destination = Path(run_dir) / 'prompt.py'
    destination.write_bytes(builder.raw)
    return builder.metadata


def from_run(directory, manifest):
    spec = manifest.get('prompt')
    if not spec:
        if manifest.get('input_format') == FORMAT:
            raise ValueError('В запуске отсутствует сохранённый построитель промпта.')
        return None
    builder = load_builder(Path(directory) / 'prompt.py', spec['history_steps'], expected_sha256=spec['builder_sha256'])
    if (builder.metadata != spec or manifest['input_builder_sha256'] != builder.digest
            or manifest['history_steps'] != builder.history_steps or manifest['input_format'] != FORMAT):
        raise ValueError('Построитель промпта отличается от сохранённой версии обучения.')
    return builder


def check_prepared(cfg, prepared):
    builder = prepared.get('prompt_builder')
    if builder is not None:
        current = for_experiment(cfg)
        if current.fingerprint != builder.fingerprint:
            raise ValueError('Промпт изменился после подготовки данных. Повторите ячейку подготовки.')
