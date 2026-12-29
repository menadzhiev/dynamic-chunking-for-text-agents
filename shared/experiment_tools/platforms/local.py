"""Local training dispatch without installing or modifying packages."""
def run(experiment, prepared):
    import importlib
    from shared.experiment_tools.prompting import check_prepared
    check_prepared(experiment, prepared)
    from IPython import get_ipython
    if get_ipython() is None:
        import matplotlib
        matplotlib.use('Agg')
    from shared.experiment_tools.config import activate, STAGES
    activate(experiment['directory'], experiment['model']['family'], experiment['model']['size'])
    family, size = experiment['model']['family'], experiment['model']['size']
    model_code = importlib.import_module(f'tasks.{STAGES[family]}.src.model')
    if family == 'gpt2':
        count = model_code.parameter_breakdown(experiment['model_config'])['total']
    else:
        model = model_code.create_model(config=experiment['model_config'])
        count = sum(p.numel() for p in model.parameters())
        del model
    print(f'Модель: {family} {size}; параметров: {count:,}', flush=True)
    if family == 'gpt2':
        workflow = importlib.import_module('tasks.03_train_gpt2.src.training_workflow')
        resume_dir = importlib.import_module('tasks.03_train_gpt2.src.resuming').resolve(experiment, prepared)
        session = workflow.prepare_training(size, prepared['settings'], data_dir=prepared['directory'],
                                            config=experiment['model_config'], resume_dir=resume_dir)
        encode, train = workflow.tokenize_training, workflow.train_model
    else:
        workflow = importlib.import_module(f'tasks.{STAGES[family]}.src.workflow')
        resume_dir = importlib.import_module(f'tasks.{STAGES[family]}.src.resuming').resolve(experiment, prepared)
        session = workflow.prepare(prepared['settings'], prepared['directory'], config=experiment['model_config'],
                                   resume_dir=resume_dir, target_format=experiment['data'].get('target_format'))
        encode, train = workflow.encode, workflow.train
    from shared.experiment_tools.io import save_json, sha256
    save_json(session.run_dir / 'experiment_data.json', dict(
        archive_sha256=prepared['archive_sha256'], dataset_id=prepared['manifest']['dataset_id'],
        source_world_split=prepared['manifest'].get('source_world_split', prepared['manifest']['world_split'])))
    storage = workflow.storage
    storage.update_manifest(session.run_dir, source_world_split=prepared['manifest'].get(
        'source_world_split', prepared['manifest']['world_split']),
        target_format=experiment['data'].get('target_format'))
    # Freeze the experiment entry points and configuration alongside shared/model code.
    import shutil
    code_hashes = __import__('json').loads((session.run_dir / 'manifest.json').read_text())['source_code']
    for path in (experiment['directory'] / 'scripts').glob('*.py'):
        relative = path.relative_to(workflow.storage.PROJECT_ROOT)
        target = session.run_dir / 'source_code' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        code_hashes[relative.as_posix()] = sha256(target)
    storage.update_manifest(session.run_dir, source_code=code_hashes)
    encode(session)
    presentation = importlib.import_module('tasks.03_train_gpt2.src.presentation')
    progress = presentation.TrainingProgress(session.run_dir)
    history, summary = train(session, on_epoch_end=progress)
    import matplotlib.pyplot as plt
    fig = presentation.plot_training(history, summary['epochs'], output_path=session.run_dir / 'learning_curves.png')
    plt.close(fig)
    return session, summary
