"""Native mob capacities apply to spawning, resets, and experiment metadata."""

import unittest

import jax
import jax.numpy as jnp
from craftax.craftax_classic import game_logic
from craftax.craftax_classic.constants import BlockType
from craftax.craftax_classic.envs.craftax_state import StaticEnvParams
from api_fixture import ScriptedModel

from shared.config import load_experiment_config
from shared.environment import create_environment, reset_episode
from shared.trajectories import run_episode


class EnvironmentLimitTests(unittest.TestCase):
    def test_native_spawning_never_exceeds_one_mob_per_hostile_type(self):
        env = create_environment()
        _, state = reset_episode(load_experiment_config(), env=env)
        self.assertEqual(state.zombies.mask.shape, (1,))
        self.assertEqual(state.skeletons.mask.shape, (1,))
        self.assertEqual(env.static_env_params.max_cows, StaticEnvParams().max_cows)
        self.assertEqual(env.static_env_params.max_arrows, StaticEnvParams().max_arrows)
        state = state.replace(
            map=state.map.at[1:-1, 1:-1].set(BlockType.PATH.value),
            mob_map=jnp.zeros_like(state.mob_map),
            zombies=state.zombies.replace(mask=jnp.zeros_like(state.zombies.mask)),
            skeletons=state.skeletons.replace(mask=jnp.zeros_like(state.skeletons.mask)),
            cows=state.cows.replace(mask=jnp.zeros_like(state.cows.mask)),
        )
        params = env.default_params.replace(
            spawn_cow_chance=0.0,
            spawn_zombie_base_chance=1.0,
            spawn_zombie_night_chance=0.0,
            spawn_skeleton_chance=1.0,
        )
        spawn = jax.jit(lambda current, key: game_logic.spawn_mobs(
            current, key, params, env.static_env_params,
        ))
        for seed in range(10):
            state = spawn(state, jax.random.PRNGKey(seed))
            self.assertEqual(int(state.zombies.mask.sum()), 1)
            self.assertEqual(int(state.skeletons.mask.sum()), 1)
        position = tuple(map(int, state.zombies.position[0]))
        state = state.replace(
            zombies=state.zombies.replace(mask=state.zombies.mask.at[0].set(False)),
            mob_map=state.mob_map.at[position].set(False),
        )
        state = spawn(state, jax.random.PRNGKey(100))
        self.assertEqual(int(state.zombies.mask.sum()), 1)
        self.assertEqual(int(state.skeletons.mask.sum()), 1)

    def test_old_environment_capacities_are_rejected_on_reset(self):
        env = create_environment()
        old_env = type(env)(StaticEnvParams(map_size=(16, 16)))
        with self.assertRaisesRegex(RuntimeError, "mob limits"):
            reset_episode(load_experiment_config(), env=old_env)

    def test_episode_metadata_records_the_active_caps(self):
        episode, _ = run_episode(
            {**load_experiment_config(), "max_steps": 1}, ScriptedModel(), verbose=False,
        )
        self.assertEqual(episode["environment"]["max_zombies"], 1)
        self.assertEqual(episode["environment"]["max_skeletons"], 1)
