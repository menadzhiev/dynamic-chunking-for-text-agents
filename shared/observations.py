"""Extract only player-visible data; text rendering belongs to shared.prompts."""

from collections import Counter
from dataclasses import dataclass

import jax
import numpy as np
from craftax.craftax_classic import game_logic
from craftax.craftax_classic.constants import Action, BlockType

DIRECTION_OFFSETS = {"UP": (-1, 0), "RIGHT": (0, 1), "DOWN": (1, 0), "LEFT": (0, -1)}
RESOURCE_TILES = {"water", "stone", "tree", "coal", "iron", "diamond", "plant", "ripe_plant"}
ENTITY_KINDS = ("zombies", "skeletons", "cows", "arrows")
VISIBLE_OBJECT_TYPES = (
    "TREE",
    "CRAFTING_TABLE",
    "STONE",
    "IRON",
    "COAL",
    "DIAMOND",
    "FURNACE",
    "WATER",
    "PLANT",
    "RIPE_PLANT",
)
CRAFTING_RECIPES = {
    "MAKE_WOOD_PICKAXE": {"wood": 1},
    "MAKE_STONE_PICKAXE": {"wood": 1, "stone": 1},
    "MAKE_IRON_PICKAXE": {"wood": 1, "stone": 1, "coal": 1, "iron": 1},
    "MAKE_WOOD_SWORD": {"wood": 1},
    "MAKE_STONE_SWORD": {"wood": 1, "stone": 1},
    "MAKE_IRON_SWORD": {"wood": 1, "stone": 1, "coal": 1, "iron": 1},
}


@dataclass(frozen=True)
class PlayerObservation:
    """A 9×9 view and public player statistics, with no hidden entities or full state."""

    position: tuple[int, int]
    facing: str
    timestep: int
    health: int
    energy: int
    food: int
    drink: int
    sleeping: bool
    light_level: float
    inventory: dict[str, int]
    origin: tuple[int, int]
    map_size: tuple[int, int]
    terrain: tuple[tuple[int, ...], ...]
    entities: tuple[dict, ...]
    movement_options: tuple[dict, ...]

    def tile_at(self, row, column):
        y, x = row - self.origin[0], column - self.origin[1]
        if not (0 <= y < 9 and 0 <= x < 9):
            raise ValueError("The cell is outside the visible area.")
        return self.terrain[y][x]

    def entities_at(self, position):
        return [e["kind"] for e in self.entities if tuple(e["position"]) == tuple(position)]


def visible_objects(observation):
    """All resource/workstation coordinates in the received square, without a nearest-N cap."""
    objects = {name: [] for name in VISIBLE_OBJECT_TYPES}
    names = {BlockType[name].value: name for name in VISIBLE_OBJECT_TYPES}
    for row, values in enumerate(observation.terrain):
        for col, value in enumerate(values):
            if value in names:
                objects[names[value]].append(
                    [observation.origin[0] + row, observation.origin[1] + col]
                )
    y, x = observation.position
    for positions in objects.values():
        positions.sort(key=lambda pos: (abs(pos[0] - y) + abs(pos[1] - x), pos))
    return objects


def summarize_crafting(observation, history=(), *, objects=None):
    """Current recipe facts and last-seen stations, using only received observations."""
    objects = visible_objects(observation) if objects is None else objects
    station_types = ("CRAFTING_TABLE", "FURNACE")
    known = {name: set() for name in station_types}
    frames = [
        (step["observation_position"], step["visible_objects"])
        for step in history
        if step.get("observation_position") is not None and step.get("visible_objects") is not None
    ]
    frames.append((observation.position, objects))
    half = len(observation.terrain) // 2
    for (y, x), frame_objects in frames:
        for name in station_types:
            # Seeing a station's old cell without the station invalidates that memory.
            known[name] = {
                pos for pos in known[name] if abs(pos[0] - y) > half or abs(pos[1] - x) > half
            } | {tuple(pos) for pos in frame_objects.get(name, [])}
    y, x = observation.position
    adjacent = {
        name: any(max(abs(row - y), abs(col - x)) == 1 for row, col in objects[name])
        for name in station_types
    }
    stations = {
        name: [
            {"position": list(pos), "visible": list(pos) in objects[name]}
            for pos in sorted(known[name], key=lambda pos: (abs(pos[0] - y) + abs(pos[1] - x), pos))
        ]
        for name in station_types
    }
    options = []
    for action, materials in CRAFTING_RECIPES.items():
        missing = ["adjacent crafting table"] if not adjacent["CRAFTING_TABLE"] else []
        if action.startswith("MAKE_IRON_") and not adjacent["FURNACE"]:
            missing.append("adjacent furnace")
        missing.extend(
            f"{name}: need {count}, have {observation.inventory.get(name, 0)}"
            for name, count in materials.items()
            if observation.inventory.get(name, 0) < count
        )
        if observation.sleeping:
            missing.append("player must be awake")
        options.append({"action": action, "available": not missing, "missing": missing})
    return {
        "adjacent_table": adjacent["CRAFTING_TABLE"],
        "adjacent_furnace": adjacent["FURNACE"],
        "known_stations": stations,
        "options": options,
    }


def summarize_exploration(observation, history=()):
    """Remember observed view centers, never historical full maps or future states.

    A visit is an arrival, so waiting, turning and blocked movement do not inflate
    visit counts. New-cell counts use geometry, not the unseen terrain's contents.
    History is the full episode and is independent of the reasoning history window.
    """
    positions = []
    for step in history:
        position = step.get("observation_position")
        if position is None and step.get("observation") is not None:
            # Compatibility with earlier records: the player's position was public.
            position = step.get("state_before", {}).get("position")
        if position is not None:
            positions.append(tuple(position))
    positions.append(observation.position)
    path = []
    for position in positions:
        if not path or path[-1] != position:
            path.append(position)
    visits = Counter(path)
    height, width = observation.map_size
    half = len(observation.terrain) // 2

    def visible_cells(position):
        y, x = position
        return {
            (row, col)
            for row in range(max(0, y - half), min(height, y + half + 1))
            for col in range(max(0, x - half), min(width, x + half + 1))
        }

    seen = {cell for position in set(positions) for cell in visible_cells(position)}
    moves = []
    for move in observation.movement_options:
        if observation.sleeping:
            status = "SLEEPING"
        elif move["blocked"]:
            status = "BLOCKED"
        elif move["terrain"] == "LAVA" or move["incoming_arrow"]:
            status = "HAZARDOUS"
        else:
            status = "PASSABLE"
        moves.append(
            {
                "action": move["action"],
                "target": list(move["target"]),
                "status": status,
                "visits": visits[tuple(move["target"])],
                # Geometric visibility is independent of diagnostic hazard classifications.
                "new_view_cells": len(visible_cells(move["position_after"]) - seen)
                if not observation.sleeping and not move["blocked"]
                else None,
                "new_visible_cells": len(visible_cells(move["position_after"]) - seen)
                if status == "PASSABLE"
                else None,
            }
        )
    last_result = None
    for step in reversed(history):
        if step.get("executed_action") is None:
            continue
        before, after = step.get("state_before", {}), step.get("state_after", {})
        if "position" not in before or "position" not in after:
            continue
        before_items, after_items = before.get("inventory", {}), after.get("inventory", {})
        last_result = {
            "action": step["executed_action"],
            "position_before": before["position"],
            "position_after": after["position"],
            "facing_before": before.get("facing"),
            "facing_after": after.get("facing"),
            "inventory_change": {
                name: after_items.get(name, 0) - before_items.get(name, 0)
                for name in sorted(before_items.keys() | after_items.keys())
                if after_items.get(name, 0) != before_items.get(name, 0)
            },
        }
        break
    return {
        "observed_cells": len(seen),
        "total_cells": height * width,
        "unique_positions": len(visits),
        "recent_positions": [list(position) for position in path[-10:]],
        "last_action_result": last_result,
        "moves": moves,
    }


def extract_observation(state):
    """Read the current state once; never step the environment or expose unseen cells."""
    local = jax.device_get(state)
    y, x = map(int, local.player_position)
    shape = tuple(map(int, local.map.shape))
    origin = (y - 4, x - 4)
    oob = BlockType.OUT_OF_BOUNDS.value
    terrain = tuple(
        tuple(
            int(local.map[row, col]) if 0 <= row < shape[0] and 0 <= col < shape[1] else oob
            for col in range(x - 4, x + 5)
        )
        for row in range(y - 4, y + 5)
    )
    entities = []
    for kind in ENTITY_KINDS:
        group = getattr(local, kind)
        for index, (pos, active) in enumerate(zip(group.position, group.mask)):
            row, col = map(int, pos)
            if bool(active) and abs(row - y) <= 4 and abs(col - x) <= 4:
                entity = {"kind": kind, "position": (row, col)}
                if kind == "arrows":
                    dy, dx = map(int, local.arrow_directions[index])
                    entity.update(direction=(dy, dx), next_position=(row + dy, col + dx))
                entities.append(entity)
    facing = Action(int(local.player_direction)).name
    sleeping = bool(local.is_sleeping)
    movement = []
    for action, (dy, dx) in DIRECTION_OFFSETS.items():
        target = (y + dy, x + dx)
        inside = 0 <= target[0] < shape[0] and 0 <= target[1] < shape[1]
        tile = BlockType(int(local.map[target])).name if inside else "OUT_OF_BOUNDS"
        occupants = [e["kind"] for e in entities if e["position"] == target]
        passable = inside and bool(
            game_logic.is_position_in_bounds_not_in_wall_not_in_mob_not_in_lava(
                local, np.array(target, dtype=np.int32)
            )
        )
        blocked = not passable and tile != "LAVA"
        position_after = (y, x) if sleeping or blocked else target
        movement.append(
            {
                "action": action,
                "target": target,
                "inside_map": inside,
                "terrain": tile,
                "entities": occupants,
                "blocked": blocked,
                "position_after": position_after,
                "facing_after": facing if sleeping else action,
                "incoming_arrow": any(
                    e["kind"] == "arrows" and e["next_position"] == position_after for e in entities
                ),
            }
        )
    return PlayerObservation(
        position=(y, x),
        facing=facing,
        timestep=int(local.timestep),
        health=int(local.player_health),
        energy=int(local.player_energy),
        food=int(local.player_food),
        drink=int(local.player_drink),
        sleeping=sleeping,
        light_level=float(local.light_level),
        inventory={name: int(value) for name, value in vars(local.inventory).items()},
        origin=origin,
        map_size=shape,
        terrain=terrain,
        entities=tuple(entities),
        movement_options=tuple(movement),
    )
