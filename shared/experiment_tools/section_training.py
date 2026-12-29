"""Causal LM optimization with separately normalized reasoning/action losses."""
import json
import math
from pathlib import Path
from time import perf_counter
import torch
from shared.experiment_tools import section_loss
from shared.experiment_tools.sequence import collate as base_collate
from types import SimpleNamespace


def collate(rows):
    batch = base_collate(rows)
    mask = torch.zeros_like(batch['input_ids'], dtype=torch.bool)
    for i, row in enumerate(rows):
        mask[i, :len(row['action_mask'])] = torch.tensor(row['action_mask'], dtype=torch.bool)
    batch['action_mask'] = mask
    return batch


def empty_sums():
    return dict(reasoning_sum=0., action_sum=0., reasoning_tokens=0, action_tokens=0)


def add(sums, part):
    for key in sums:
        value = part[key]
        sums[key] += float(value.detach()) if isinstance(value, torch.Tensor) else value


def forward(model, batch, device):
    kwargs = {'use_cache': False} if getattr(model.config, 'model_type', None)=='gpt2' else {}
    output = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device), **kwargs)
    count = batch['attention_mask'].sum()
    output = SimpleNamespace(logits=output.logits,
        ratio_loss=getattr(output, 'ratio_loss', output.logits.new_zeros(())),
        selected_chunks=getattr(output, 'selected_chunks', count),
        input_symbols=getattr(output, 'input_symbols', count))
    values = section_loss.parts(output.logits, batch['labels'].to(device), batch['action_mask'].to(device))
    return output, values


def measure(model, rows, *, batch_size=1, device='cpu', loss_spec=None):
    spec = section_loss.validate(loss_spec)
    model.eval()
    sums = empty_sums(); ratio = chunks = symbols = 0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = collate(rows[start:start+batch_size])
            result, part = forward(model, batch, device)
            count = part['reasoning_tokens'] + part['action_tokens']
            add(sums, part)
            ratio += float(result.ratio_loss)*count
            chunks += int(result.selected_chunks); symbols += int(result.input_symbols)
    targets = sums['reasoning_tokens'] + sums['action_tokens']
    if not targets:
        raise RuntimeError('Empty evaluation.')
    metrics = section_loss.metrics(sums, spec, ratio/targets, getattr(model.config, 'ratio_loss_weight', 0.))
    if not all(math.isfinite(metrics[k]) for k in ('loss', 'objective')):
        raise RuntimeError('Non-finite evaluation.')
    return dict(**metrics, input_symbols=symbols, dynamic_chunks=chunks,
                symbols_per_chunk=symbols/chunks, loss_unit='token_or_eos' if getattr(model.config, 'model_type', 'hnet')=='gpt2' else 'byte_or_eos')


def fit(model, train, validation, *, output_dir, settings, on_epoch_end=None, resume_state=None, on_save=None, resuming_module=None):
    resuming = resuming_module
    if resuming is None:
        raise ValueError("Provide the architecture-specific resume implementation.")
    spec = section_loss.validate(settings.get('loss'))
    device = settings['device']; model.to(device)
    # Identical seeds/order across a fresh run and any continuation.
    import random
    import numpy as np
    random.seed(settings['seed']); np.random.seed(settings['seed']); torch.manual_seed(settings['seed'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    sampler = torch.Generator().manual_seed(settings['seed'])
    identity = dict(train=resuming.data_identity(train), validation=resuming.data_identity(validation),
                    settings=resuming.settings_identity(settings))
    batches = math.ceil(len(train)/settings['batch_size'])
    accumulation = settings['gradient_accumulation_steps']
    total_steps = math.ceil(batches/accumulation)*settings['epochs']
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=False)
    if resume_state:
        if resume_state.get('schema') != resuming.SCHEMA or resume_state['identity'] != identity:
            raise ValueError('Данные, кодировка или настройки обучения отличаются от продолжения.')
        optimizer.load_state_dict(resume_state['optimizer'])
        sampler.set_state(resume_state['sampler_rng'].cpu())
        p = dict(resume_state['progress']); p['epoch_sums'] = dict(p['epoch_sums'])
        history = list(resume_state['history']); epochs = list(resume_state['epochs'])
        initial = resume_state['initial_validation']; previous = resume_state['training_seconds']
        resuming.restore_rng(resume_state['rng'])
    else:
        p = dict(step=0, completed_epochs=0, batch_index=0, sample_order=None, epoch_sums=empty_sums(),
                 epoch_ratio=0., processed_tokens=0, processed_targets=0, processed_bytes=0)
        history, epochs, initial, previous = [], [], None, 0.
    if settings['epochs'] <= p['completed_epochs']:
        raise ValueError('Указанные эпохи уже завершены.')
    started = perf_counter(); start_step = p['step']; final_metrics = None; stop = 'epochs_completed'
    def validation_metrics():
        rng = resuming.rng_state()
        try:
            return measure(model, validation, batch_size=settings['batch_size'], device=device, loss_spec=spec)
        finally:
            resuming.restore_rng(rng)
    if initial is None and settings['initial_validation'] and not resume_state:
        initial = validation_metrics()
        print('Initial validation:', initial, flush=True)
    def save():
        if on_save:
            state = dict(schema=resuming.SCHEMA, identity=identity, optimizer=optimizer.state_dict(),
                progress=p, sampler_rng=sampler.get_state(), rng=resuming.rng_state(),
                history=history, epochs=epochs, initial_validation=initial,
                training_seconds=previous+perf_counter()-started)
            on_save(model, state, final_metrics)
            resuming.restore_rng(state['rng'])
    with (output_dir/'train_log.jsonl').open('x') as log:
        while p['completed_epochs'] < settings['epochs']:
            epoch = p['completed_epochs']+1
            if p['sample_order'] is None:
                p['sample_order'] = torch.randperm(len(train), generator=sampler).tolist()
            model.train()
            while p['batch_index'] < batches:
                first = p['batch_index']; last = min(first+accumulation, batches)
                groups = [train[i] for i in p['sample_order'][first*settings['batch_size']:last*settings['batch_size']]]
                # Normalize over the ENTIRE optimizer update, including a short final group.
                na = sum(sum(row['action_mask']) for row in groups)
                nr = sum(row['target_tokens'] for row in groups)-na
                if not na or not nr:
                    raise ValueError('Both loss sections must contain targets.')
                sums = empty_sums(); ratio = chunks = symbols = 0
                optimizer.zero_grad(set_to_none=True)
                for index in range(first, last):
                    rows = [train[i] for i in p['sample_order'][index*settings['batch_size']:(index+1)*settings['batch_size']]]
                    batch = collate(rows); result, part = forward(model, batch, device)
                    count = part['reasoning_tokens']+part['action_tokens']
                    if spec['mode']=='weighted_sections':
                        lm = (1-spec['action_weight'])*part['reasoning_sum']/nr + spec['action_weight']*part['action_sum']/na
                    else:
                        lm = (part['reasoning_sum']+part['action_sum'])/(nr+na)
                    objective = lm + getattr(model.config, 'ratio_loss_weight', 0.)*result.ratio_loss*count/(nr+na)
                    if not torch.isfinite(objective):
                        raise RuntimeError('Non-finite training loss.')
                    objective.backward()
                    add(sums, part); add(p['epoch_sums'], part)
                    value = float(result.ratio_loss.detach())*count
                    ratio += value; p['epoch_ratio'] += value
                    chunks += int(result.selected_chunks); symbols += int(result.input_symbols)
                    p['processed_tokens'] += int(batch['attention_mask'].sum())
                    p['processed_targets'] += count
                    p['processed_bytes'] += sum(row['source_bytes'] for row in rows)
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip'], error_if_nonfinite=True)
                step = p['step']+1
                if settings['lr_schedule']=='constant_with_warmup':
                    factor = min(step/max(1, settings['warmup_steps']), 1.)
                else:
                    warmup = max(1, int(total_steps*settings['warmup_fraction']))
                    factor = min(step/warmup, 1.)*max(.1, .5*(1+math.cos(math.pi*step/total_steps)))
                for group in optimizer.param_groups:
                    group['lr'] = settings['learning_rate']*factor
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
                p.update(step=step, batch_index=last)
                metrics = section_loss.metrics(sums, spec, ratio/(nr+na), getattr(model.config, 'ratio_loss_weight', 0.))
                record = dict(step=step, epoch=epoch, **metrics, gradient_norm=float(grad),
                    learning_rate=optimizer.param_groups[0]['lr'], seconds=previous+perf_counter()-started,
                    symbols_per_chunk=symbols/chunks)
                history.append(record); log.write(json.dumps(record)+'\n'); log.flush()
                if step==start_step+1 or step%settings['log_every']==0 or step==total_steps:
                    print(f"{step}/{total_steps} | epoch {epoch} | reasoning={metrics['reasoning_loss']:.4f} | "
                          f"action={metrics['action_loss']:.4f} | weighted={metrics['weighted_loss']:.4f} | "
                          f"ratio={metrics['ratio_loss']:.4f} | objective={metrics['objective']:.4f}", flush=True)
                budget = settings.get('max_optimizer_steps')
                if budget is not None and step-start_step >= budget:
                    stop = 'max_optimizer_steps'; break
            complete = p['batch_index']==batches
            position = epoch if complete else p['completed_epochs']+p['batch_index']/batches
            val = validation_metrics()
            n = p['epoch_sums']['reasoning_tokens']+p['epoch_sums']['action_tokens']
            training = section_loss.metrics(p['epoch_sums'], spec, p['epoch_ratio']/n, getattr(model.config, 'ratio_loss_weight', 0.))
            final_metrics = dict(epoch=position, epoch_complete=complete,
                completed_epochs=p['completed_epochs']+int(complete), optimizer_steps=p['step'],
                **{'train_'+k:v for k,v in training.items()}, **{'validation_'+k:v for k,v in val.items()})
            if complete:
                epochs.append(final_metrics)
                p.update(completed_epochs=epoch, batch_index=0, sample_order=None, epoch_sums=empty_sums(), epoch_ratio=0.)
            print(f"Epoch {position:.4f}: train={training['loss']:.4f}; validation={val['loss']:.4f}; complete={complete}", flush=True)
            if on_epoch_end:
                rng = resuming.rng_state()
                try: on_epoch_end(final_metrics, history)
                finally: resuming.restore_rng(rng)
            save()
            if p['completed_epochs'] >= settings['epochs']:
                stop = 'epochs_completed'
                break
            if stop=='max_optimizer_steps': break
    visible = list(epochs)
    if not final_metrics['epoch_complete']: visible.append(final_metrics)
    summary = dict(settings=settings, epochs=visible, initial_validation=initial,
        optimizer_steps=p['step'], optimizer_steps_this_run=p['step']-start_step,
        completed_epochs=p['completed_epochs'], epoch_progress=final_metrics['epoch'], stop_reason=stop,
        processed_tokens=p['processed_tokens'], processed_target_tokens=p['processed_targets'],
        processed_source_bytes=p['processed_bytes'], training_seconds=previous+perf_counter()-started,
        num_parameters=sum(p.numel() for p in model.parameters()), loss_unit='token_or_eos' if getattr(model.config, 'model_type', 'hnet')=='gpt2' else 'byte_or_eos')
    return history, summary
