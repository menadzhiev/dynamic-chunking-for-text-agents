"""Text-only held-out episodes; atomic per-decision checkpoints, no world replay."""
from pathlib import Path
from time import perf_counter

from .io import save_json
from .report_generation import ContextLimitError, generate


def run_episode(session, env, *, task_name, seed, output_path, expected_map_sha256=None):
    import jax
    from craftax.craftax_classic.constants import Action
    from shared.config import load_task_catalog
    from shared.environment import reset_episode, snapshot_state, task_success, environment_status, check_world
    from shared.observations import extract_observation, visible_objects, summarize_crafting, summarize_exploration
    from shared.prompts.builder import render_observation
    from shared import prompt_formats
    from shared.responses import parse_response

    task = load_task_catalog()[task_name]
    key, state = reset_episode({'environment_seed': seed}, env=env)
    if expected_map_sha256 is not None:
        from shared.worlds.selection import world_record
        if world_record(seed, state)['map_sha256'] != expected_map_sha256:
            raise ValueError(f'Мир {seed} отличается от сохранённой карты.')
    max_steps = session.settings['task_limits'][task_name]
    episode = dict(schema_version='cmc.report_episode.v1', task=task_name,
        environment_seed=seed, instruction=task['instruction'], max_steps=max_steps,
        model_family=session.training_manifest.get('model_family', 'gpt2'),
        training_run=session.training_dir.name, checkpoint=session.settings['checkpoint'],
        report_identity=session.report_identity, evaluation_split='test',
        decoding=dict(do_sample=False, max_new_tokens=session.settings['max_new_tokens'],
                      action_filter=False, format_repair=False),
        artifact_path=str(Path(output_path).resolve()),
        initial_state=snapshot_state(state), steps=[], status='running')
    save_json(output_path, episode)
    started = perf_counter()
    reason = 'step_limit'
    try:
        for index in range(1, max_steps + 1):
            observation = extract_observation(state)
            objects = visible_objects(observation)
            crafting = summarize_crafting(observation, episode['steps'], objects=objects)
            exploration = summarize_exploration(observation, episode['steps'])
            text = render_observation(observation, objects=objects, crafting=crafting, exploration=exploration)
            prompt = (session.prompt_builder.build(task['instruction'], text, episode['steps'])
                if session.prompt_builder else prompt_formats.build_prompt(task['instruction'], text, episode['steps'],
                    history_steps=session.training_manifest['history_steps'],
                    input_format=session.training_manifest['input_format']))
            record = dict(decision_index=index, observation_position=list(observation.position),
                observation=text, visible_objects=objects, crafting=crafting, exploration=exploration,
                prompt=prompt, state_before=snapshot_state(state), state_after=snapshot_state(state),
                predicted_action=None, executed_action=None, reasoning=None, reward=None, error=None)
            episode['steps'].append(record)
            reply_started = perf_counter()
            try:
                generated = generate(session.model, session.tokenizer, prompt,
                    family=episode['model_family'], max_new_tokens=session.settings['max_new_tokens'])
            except ContextLimitError as exc:
                record['error'] = str(exc)
                reason = 'context_limit'
                break
            record.update(**generated, generation_seconds=perf_counter()-reply_started)
            parsed = parse_response(generated['response'], allow_format_repair=False)
            record.update(reasoning=parsed['reasoning'], predicted_action=parsed['predicted_action'])
            if not parsed['valid']:
                record['error'] = parsed['error']
                reason = 'invalid_response'
                break
            key, step_key = jax.random.split(key)
            _, state, reward, done, _ = env.step(step_key, state, Action[parsed['predicted_action']].value,
                                                env.default_params)
            record.update(executed_action='NOOP' if record['state_before']['sleeping'] else parsed['predicted_action'],
                reward=float(reward), state_after=snapshot_state(state), success=task_success(state, task))
            check_world(state)
            status = environment_status(state, env.default_params)
            save_json(output_path, episode)
            if record['success'] or status['done'] or bool(done):
                reason = 'success' if record['success'] else (status['reason'] or 'environment_done')
                break
        episode.update(status='finished', final_state=snapshot_state(state), summary=dict(
            success=task_success(state, task), stop_reason=reason, decisions=len(episode['steps']),
            actions=sum(s['executed_action'] is not None for s in episode['steps']),
            reward=sum(s['reward'] or 0. for s in episode['steps']), seconds=perf_counter()-started))
    except BaseException as exc:
        episode.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'technical_error',
                       error=f'{type(exc).__name__}: {exc}')
        save_json(output_path, episode)
        raise
    save_json(output_path, episode)
    return episode
