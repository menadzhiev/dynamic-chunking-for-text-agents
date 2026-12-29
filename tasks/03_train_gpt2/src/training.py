"""Completion-only GPT-2 training primitives shared by the two model sizes."""

import hashlib
import importlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from .tokenizer import train_tokenizer, encode_example
from shared.experiment_tools.sequence import collate, generate_reply
from shared.experiment_tools.sources import load_corpus
from torch.utils.data import DataLoader

model_code = importlib.import_module("tasks.03_train_gpt2.src.model")
storage = importlib.import_module("tasks.03_train_gpt2.src.storage")
prompts = importlib.import_module("shared.prompt_formats")


def save_json(path, value):
    storage.save_json(Path(path), value)



def split_worlds(examples, seed=42, *, validation_fraction=0.1, test_fraction=0.1):
    """Hash each world independently; added worlds cannot reassign existing worlds."""
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1
            and validation_fraction + test_fraction < 1):
        raise ValueError("Validation/test fractions must be positive and sum to less than one.")
    worlds = sorted({e["environment_seed"] for e in examples})
    if len(worlds) < 3:
        raise ValueError("At least three distinct worlds are required.")
    groups = {name: [] for name in ("train", "validation", "test")}
    for world in worlds:
        digest = hashlib.sha256(f"cmc.world_split.v1:{seed}:{world}".encode()).digest()
        fraction = int.from_bytes(digest[:8], "big") / 2**64
        name = ("test" if fraction < test_fraction else "validation"
                if fraction < test_fraction + validation_fraction else "train")
        groups[name].append(world)
    if any(not group for group in groups.values()):
        raise ValueError("A split is empty. Add more worlds or change split_seed/fractions.")
    partitions = {name: [e for e in examples if e["environment_seed"] in seeds]
                  for name, seeds in groups.items()}
    return partitions, groups


def measure_loss(model, examples, *, batch_size=4, device="cpu", loss_spec=None):
    if loss_spec is not None:
        from .section_training import measure
        return measure(model, examples, batch_size=batch_size, device=device, loss_spec=loss_spec)
    model.eval()
    loss_sum, count = 0.0, 0
    with torch.no_grad():
        for batch in DataLoader(examples, batch_size=batch_size, collate_fn=collate):
            tokens = int((batch["labels"][:, 1:] != -100).sum())
            result = model(**{k: v.to(device) for k, v in batch.items()}, use_cache=False)
            loss_sum += float(result.loss) * tokens
            count += tokens
    return {"loss": loss_sum / count, "target_tokens": count}


def fit(model, train, validation, *, output_dir, settings, on_epoch_end=None,
        resume_state=None, on_save=None):
    """Train to a total epoch target, optionally stopping at an update budget per launch."""
    if 'loss' in settings:
        from .section_training import fit as section_fit
        return section_fit(model, train, validation, output_dir=output_dir, settings=settings,
                           on_epoch_end=on_epoch_end, resume_state=resume_state, on_save=on_save)
    from . import resuming
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    device = settings["device"]
    model.to(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    accumulation = settings.get("gradient_accumulation_steps", 1)
    batches_per_epoch = math.ceil(len(train) / settings["batch_size"])
    steps_per_epoch = math.ceil(batches_per_epoch / accumulation)
    total_steps = steps_per_epoch * settings["epochs"]
    identity = dict(train=resuming.data_identity(train), validation=resuming.data_identity(validation),
                    settings=resuming.settings_identity(settings))
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings.get("weight_decay", 0.01))
    sampler = torch.Generator().manual_seed(settings['seed'])
    started = perf_counter()
    if resume_state is not None:
        if resume_state.get('schema') != resuming.SCHEMA or resume_state['identity'] != identity:
            raise ValueError('Данные, токенизатор или настройки обучения отличаются от checkpoint last.')
        optimizer.load_state_dict(resume_state['optimizer'])
        sampler.set_state(resume_state['sampler_rng'].cpu())
        p = dict(resume_state['progress'])
        history = list(resume_state['history'])
        epochs = list(resume_state['epochs'])
        initial = resume_state['initial_validation_loss']
        previous_seconds = resume_state.get('training_seconds', 0.)
        resuming.restore_rng(resume_state['rng'])
    else:
        p = dict(step=0, completed_epochs=0, batch_index=0, sample_order=None,
                 epoch_loss=0., epoch_targets=0, processed_tokens=0, processed_targets=0,
                 processed_bytes=0)
        history, epochs, previous_seconds = [], [], 0.
        initial = None
    if p['completed_epochs'] >= settings['epochs']:
        raise ValueError('Указанные эпохи уже завершены. Увеличьте epochs.')
    start_step = p['step']
    budget = settings.get('max_optimizer_steps')
    stop_reason = 'epochs_completed'
    final_metrics = None

    def validation_loss():
        # A diagnostic pass must not alter the RNG stream used by training dropout.
        rng = resuming.rng_state()
        try:
            result = measure_loss(model, validation, batch_size=settings['batch_size'], device=device)
            if not math.isfinite(result['loss']):
                raise RuntimeError('Validation loss is non-finite.')
            return result['loss']
        finally:
            resuming.restore_rng(rng)

    def report(metrics):
        if on_epoch_end is not None:
            rng = resuming.rng_state()
            try:
                on_epoch_end(model, metrics, history)
            finally:
                resuming.restore_rng(rng)

    def save():
        if on_save is not None:
            state = dict(schema=resuming.SCHEMA, identity=identity, optimizer=optimizer.state_dict(),
                progress=dict(p), sampler_rng=sampler.get_state(), rng=resuming.rng_state(),
                history=list(history), epochs=list(epochs), initial_validation_loss=initial,
                training_seconds=previous_seconds + perf_counter() - started,
                scheduler=dict(kind=settings.get('lr_schedule', 'cosine'), step=p['step']))
            on_save(model, state, final_metrics)
            resuming.restore_rng(state['rng'])

    if initial is None and settings.get('initial_validation', True) and resume_state is None:
        initial = validation_loss()
        print(f'Initial validation loss: {initial:.4f}', flush=True)
    optimizer.zero_grad(set_to_none=True)
    with (output_dir / 'train_log.jsonl').open('w', encoding='utf-8') as log:
        while p['completed_epochs'] < settings['epochs']:
            epoch = p['completed_epochs'] + 1
            if p['sample_order'] is None:
                p['sample_order'] = torch.randperm(len(train), generator=sampler).tolist()
            order = p['sample_order']
            model.train()
            group_loss, group_targets = 0., 0
            for index in range(p['batch_index'], batches_per_epoch):
                selected = order[index * settings['batch_size']:(index + 1) * settings['batch_size']]
                batch = collate([train[i] for i in selected])
                target_count = int((batch['labels'][:, 1:] != -100).sum())
                p['processed_tokens'] += int(batch['attention_mask'].sum())
                p['processed_targets'] += target_count
                p['processed_bytes'] += sum(train[i]['source_bytes'] for i in selected)
                result = model(**{k: v.to(device) for k, v in batch.items()}, use_cache=False)
                if not torch.isfinite(result.loss):
                    raise RuntimeError('Training loss became non-finite.')
                (result.loss * target_count).backward()
                loss = float(result.loss.detach())
                p['epoch_loss'] += loss * target_count
                p['epoch_targets'] += target_count
                group_loss += loss * target_count
                group_targets += target_count
                p['batch_index'] = index + 1
                if p['batch_index'] % accumulation and p['batch_index'] != batches_per_epoch:
                    continue
                p['step'] += 1
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(group_targets)
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings.get('gradient_clip', 1.0))
                if settings.get('lr_schedule', 'cosine') == 'constant_with_warmup':
                    factor = min(p['step'] / max(1, settings.get('warmup_steps', 100)), 1.)
                else:
                    warmup = max(1, int(total_steps * settings.get('warmup_fraction', .1)))
                    factor = min(p['step'] / warmup, 1.) * max(.1, .5 * (1 + math.cos(math.pi * p['step'] / total_steps)))
                for group in optimizer.param_groups:
                    group['lr'] = settings['learning_rate'] * factor
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                record = dict(step=p['step'], epoch=epoch, loss=group_loss / group_targets,
                              learning_rate=optimizer.param_groups[0]['lr'],
                              seconds=previous_seconds + perf_counter() - started)
                history.append(record)
                log.write(json.dumps(record) + '\n'); log.flush()
                group_loss, group_targets = 0., 0
                if p['step'] == start_step + 1 or p['step'] % settings.get('log_every', 20) == 0:
                    print(f"{p['step']}/{total_steps} | epoch {epoch} | loss {record['loss']:.4f} | "
                          f"{record['seconds']:.1f}s", flush=True)
                if budget is not None and p['step'] - start_step >= budget:
                    stop_reason = 'max_optimizer_steps'
                    break
            complete = p['batch_index'] == batches_per_epoch
            epoch_position = epoch if complete else p['completed_epochs'] + p['batch_index'] / batches_per_epoch
            final_metrics = dict(epoch=epoch_position, epoch_complete=complete,
                completed_epochs=p['completed_epochs'] + int(complete), optimizer_steps=p['step'],
                train_loss=p['epoch_loss'] / p['epoch_targets'], validation_loss=validation_loss())
            if complete:
                epochs.append(final_metrics)
                p.update(completed_epochs=epoch, batch_index=0, sample_order=None, epoch_loss=0., epoch_targets=0)
            print(f"Epoch {epoch_position:.4f}: train={final_metrics['train_loss']:.4f}; "
                  f"validation={final_metrics['validation_loss']:.4f}; complete={complete}", flush=True)
            report(final_metrics)
            save()
            if p['completed_epochs'] == settings['epochs']:
                stop_reason = 'epochs_completed'
                break
            if stop_reason == 'max_optimizer_steps':
                break
    visible_epochs = list(epochs)
    if not final_metrics['epoch_complete']:
        visible_epochs.append(final_metrics)
    summary = dict(settings=settings, initial_validation_loss=initial, epochs=visible_epochs,
        optimizer_steps=p['step'], optimizer_steps_this_run=p['step'] - start_step,
        completed_epochs=p['completed_epochs'], epoch_progress=final_metrics['epoch'], stop_reason=stop_reason,
        processed_tokens=p['processed_tokens'], processed_target_tokens=p['processed_targets'],
        processed_source_bytes=p['processed_bytes'], training_seconds=previous_seconds + perf_counter() - started,
        num_parameters=sum(parameter.numel() for parameter in model.parameters()))
    save_json(output_dir / 'training_summary.json', summary)
    model.eval()
    return history, summary
