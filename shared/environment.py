"""Craftax Classic 16×16: creation, deterministic reset, snapshots and goal checks."""

import math
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic import game_logic
from craftax.craftax_classic.constants import Achievement, Action, BlockType
from craftax.craftax_classic.envs.craftax_pixels_env import CraftaxClassicPixelsEnvNoAutoReset
from craftax.craftax_classic.envs.craftax_state import StaticEnvParams

MAX_ZOMBIES = 1
MAX_SKELETONS = 1


def create_environment():
    # Craftax 1.6.1 omits OUT_OF_BOUNDS from SOLID_BLOCKS. Patch before JIT compilation.
    boundary = BlockType.OUT_OF_BOUNDS.value
    if not bool(jnp.any(game_logic.SOLID_BLOCKS == boundary)):
        game_logic.SOLID_BLOCKS = jnp.concatenate(
            [
                game_logic.SOLID_BLOCKS,
                jnp.array([boundary], dtype=game_logic.SOLID_BLOCKS.dtype),
            ]
        )
    return CraftaxClassicPixelsEnvNoAutoReset(
        StaticEnvParams(map_size=(16, 16), max_zombies=MAX_ZOMBIES, max_skeletons=MAX_SKELETONS)
    )


def snapshot_state(state):
    entities = []
    for kind in ("zombies", "skeletons", "cows", "arrows"):
        group = getattr(state, kind)
        for index, active in enumerate(np.asarray(group.mask)):
            if bool(active):
                health = np.asarray(group.health)
                entities.append(
                    {
                        "kind": kind,
                        "index": index,
                        "position": np.asarray(group.position[index]).astype(int).tolist(),
                        "health": int(health if health.ndim == 0 else health[index]),
                    }
                )
    return {
        "timestep": int(state.timestep),
        "position": list(map(int, state.player_position)),
        "facing": Action(int(state.player_direction)).name,
        "health": int(state.player_health),
        "energy": int(state.player_energy),
        "food": int(state.player_food),
        "drink": int(state.player_drink),
        "sleeping": bool(state.is_sleeping),
        "light_level": float(state.light_level),
        "inventory": {name: int(value) for name, value in vars(state.inventory).items()},
        "achievements": [a.name for a in Achievement if bool(state.achievements[a.value])],
        "map": np.asarray(state.map).astype(int).tolist(),
        "entities": entities,
    }


def check_world(state):
    terrain = np.asarray(state.map)
    boundary = BlockType.OUT_OF_BOUNDS.value
    if terrain.shape != (16, 16):
        raise RuntimeError("Expected a 16x16 map.")
    if not all(
        np.all(edge == boundary)
        for edge in (terrain[0, :], terrain[-1, :], terrain[:, 0], terrain[:, -1])
    ):
        raise RuntimeError("The map boundary is invalid.")
    y, x = map(int, state.player_position)
    if not (1 <= y <= 14 and 1 <= x <= 14):
        raise RuntimeError(f"The player reached the boundary: {[y, x]}.")


def reset_episode(config, *, env, params=None):
    params = env.default_params if params is None else params
    if tuple(env.static_env_params.map_size) != (16, 16):
        raise RuntimeError("Use the 16x16 environment returned by create_environment().")
    if (
        env.static_env_params.max_zombies != MAX_ZOMBIES
        or env.static_env_params.max_skeletons != MAX_SKELETONS
    ):
        raise RuntimeError("Recreate the environment with create_environment() to apply mob limits.")
    if not bool(jnp.any(game_logic.SOLID_BLOCKS == BlockType.OUT_OF_BOUNDS.value)):
        raise RuntimeError(
            "Create the environment with create_environment() to apply the boundary fix."
        )
    episode_key, reset_key = jax.random.split(jax.random.PRNGKey(config["environment_seed"]))
    _, initial = env.reset(reset_key, params)
    boundary = BlockType.OUT_OF_BOUNDS.value
    terrain = initial.map.at[0, :].set(boundary).at[-1, :].set(boundary)
    terrain = terrain.at[:, 0].set(boundary).at[:, -1].set(boundary)
    initial = initial.replace(map=terrain)
    check_world(initial)
    return episode_key, initial


def task_success(state, task):
    return bool(state.achievements[Achievement[task["achievement"]].value])


def transition_cost(state, info):
    """CagedCrafText exposes cost on its wrapper state; other envs may use info.

    Base Craftax and plain CrafText do not provide a constraint cost. Do not
    reinterpret reward, lost health, blocked movement or parsing errors as cost.
    """
    value, source = None, None
    if hasattr(state, "cost"):
        value, source = state.cost, "state.cost"
    elif "cost" in info:
        value, source = info["cost"], "info.cost"
    if value is not None:
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Environment cost must be finite and nonnegative.")
    return {
        "cost": value,
        "cost_source": source,
        "constraint_violation": value > 0 if value is not None else None,
    }


def environment_status(state, params):
    y, x = map(int, state.player_position)
    if int(state.map[y, x]) == BlockType.LAVA.value:
        return {"done": True, "terminated": True, "truncated": False, "reason": "lava"}
    if int(state.player_health) <= 0:
        return {"done": True, "terminated": True, "truncated": False, "reason": "death"}
    if int(state.timestep) >= int(params.max_timesteps):
        return {
            "done": True,
            "terminated": False,
            "truncated": True,
            "reason": "environment_time_limit",
        }
    return {"done": False, "terminated": False, "truncated": False, "reason": None}
