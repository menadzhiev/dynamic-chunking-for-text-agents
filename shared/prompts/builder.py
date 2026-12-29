"""Render a BALROG-derived prompt using current and previously received observations.

The reference is Thinking-Fast-and-Slow/caged_16x16.ipynb and its MegaPrompts
BARLOG renderer. The local template is adapted for instruction following and
Craftax Classic mechanics. Optional task and coordination notes are kept separately in
additional.txt and prepended without modifying the base template.
"""

import re
from pathlib import Path

from craftax.craftax_classic.constants import BlockType

from ..observations import (
    DIRECTION_OFFSETS,
    PlayerObservation,
    summarize_crafting,
    summarize_exploration,
    visible_objects,
)
from .actions import render_actions

TEMPLATE_DIR = Path(__file__).parent / "templates"

ASCII_MAPPING = {
    "out_of_bounds": "#",
    "unknown": "?",
    "water": "~",
    "grass": ".",
    "stone": "%",
    "tree": "T",
    "wood": "w",
    "sand": ":",
    "lava": "L",
    "coal": "c",
    "iron": "i",
    "diamond": "d",
    "gold": "g",
    "path": "_",
    "table": "A",
    "crafting_table": "A",
    "furnace": "F",
    "plant": "*",
    "ripe_plant": "P",
    "bed": "B",
}
MOB_SYMBOLS = {"zombies": "Z", "skeletons": "S", "cows": "C", "arrows": "!"}



def tile_name(block_id, title=False):
    try:
        name = BlockType(int(block_id)).name
    except ValueError:
        name = "UNKNOWN"
    return name.title().replace("_", " ") if title else name.lower()


def active_entities(observation):
    return {
        tuple(e["position"]): (MOB_SYMBOLS[e["kind"]], e["kind"].rstrip("s"))
        for e in observation.entities
    }


def relative_position(player, target):
    """World-axis offsets, independent of facing; not a path recommendation."""
    dy, dx = target[0] - player[0], target[1] - player[1]
    parts = []
    if dy:
        parts.append(f"{'DOWN' if dy > 0 else 'UP'} {abs(dy)}")
    if dx:
        parts.append(f"{'RIGHT' if dx > 0 else 'LEFT'} {abs(dx)}")
    return " + ".join(parts) or "HERE"


def render_map(observation):
    y, x = observation.position
    top, left = observation.origin
    rows = ["y\\x " + " ".join(f"{left + j:2d}" for j in range(9))]
    entities, seen = active_entities(observation), {}
    for row, values in enumerate(observation.terrain):
        cells = []
        for col, value in enumerate(values):
            pos = (top + row, left + col)
            if pos == (y, x):
                cells.append("@")
                continue
            if pos in entities:
                symbol, name = entities[pos]
            elif not (
                0 <= pos[0] < observation.map_size[0] and 0 <= pos[1] < observation.map_size[1]
            ):
                symbol, name = "#", "out_of_bounds"
            else:
                name = tile_name(value)
                symbol = ASCII_MAPPING.get(name, name[0].upper() if name else "?")
            cells.append(symbol)
            seen[symbol] = name
        rows.append(f"{top + row:3d} " + "  ".join(cells))
    inventory = ", ".join(
        sorted(f"{name}={value}" for name, value in observation.inventory.items() if value > 0)
    )
    legend = "'@': You" + "".join(f", '{symbol}': {seen[symbol]}" for symbol in sorted(seen))
    return (
        "Symbolic map 9x9 (agent in the middle). Coordinates shown as [y, x].\n"
        + "\n".join(rows)
        + f"\n\nInventory: {inventory or 'empty'}\n\nLegend: {legend}"
    )


def render_history(records):
    if not records:
        return "No previous steps in this episode."
    parts = []
    for record in records:
        before, after = record["state_before"], record["state_after"]
        delta = {
            name: after["inventory"][name] - value
            for name, value in before["inventory"].items()
            if after["inventory"][name] != value
        }
        parts.append(
            f"Step {record['decision_index']}:\n"
            f"Previous reasoning: {record['reasoning']}\n"
            f"Requested action: {record['predicted_action']}; executed: {record['executed_action']}.\n"
            f"Observed result: position {before['position']} -> {after['position']}; "
            f"facing {before['facing']} -> {after['facing']}; "
            f"inventory change {delta}; health {before['health']} -> {after['health']}."
        )
    return "\n\n".join(parts)


def load_template():
    return (TEMPLATE_DIR / "base.txt").read_text(encoding="utf-8")


def load_additional():
    """Read optional notes on each call so text edits apply without a kernel restart."""
    try:
        return (TEMPLATE_DIR / "additional.txt").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def render_resources(observation, objects):
    lines = ["All visible resources and workstations (complete 9x9 view):"]
    for name, positions in objects.items():
        lines.append(f"- {name}: count={len(positions)}; coordinates [y, x]={positions}.")
        if positions:
            offsets = "; ".join(
                f"{position}: {relative_position(observation.position, position)}"
                for position in positions
            )
            lines.append(f"  Relative positions: {offsets}.")
    lines.append("A zero count means absent from this view only. Other cells are unknown.")
    return "\n".join(lines)


def render_crafting(crafting, position):
    lines = [
        "Crafting now (a station in any of the eight neighboring cells counts):",
        f"Adjacent crafting table: {'yes' if crafting['adjacent_table'] else 'NO'}; "
        f"adjacent furnace: {'yes' if crafting['adjacent_furnace'] else 'NO'}.",
    ]
    for name, stations in crafting["known_stations"].items():
        descriptions = [
            f"{station['position']}: {relative_position(position, station['position'])} "
            f"({'visible now' if station['visible'] else 'last seen; currently outside view'})"
            for station in stations
        ]
        lines.append(f"Known {name}: {'; '.join(descriptions) or 'none observed'}.")
    for option in crafting["options"]:
        if not option["action"].endswith("_PICKAXE"):
            continue
        status = "AVAILABLE" if option["available"] else "UNAVAILABLE: " + "; ".join(option["missing"])
        lines.append(f"- {option['action']}: {status}.")
    return "\n".join(lines)


def render_movements(observation):
    lines = ["Immediate movement options:"]
    required_tools = {"STONE": "wood_pickaxe", "COAL": "wood_pickaxe", "IRON": "stone_pickaxe",
                      "DIAMOND": "iron_pickaxe"}
    for move in observation.movement_options:
        if observation.sleeping:
            status = "SLEEPING"
        elif not move["inside_map"]:
            status = "BLOCKED (outside the map)"
        elif move["terrain"] == "LAVA":
            status = "LETHAL (entering lava causes death)"
        elif move["blocked"]:
            status = "BLOCKED"
        else:
            status = "PASSABLE"
        line = (
            f"- {move['action']}: target={list(move['target'])}; terrain={move['terrain']}; "
            f"entities={','.join(move['entities']) or 'none'}; {status}; "
            f"position after={list(move['position_after'])}; facing after={move['facing_after']}; "
            f"visible arrow hits resulting cell this step={'YES' if move['incoming_arrow'] else 'no'}."
        )
        tool = required_tools.get(move["terrain"])
        if tool:
            owned = ", ".join(
                f"{name}={observation.inventory.get(name, 0)}"
                for name in ("wood_pickaxe", "stone_pickaxe", "iron_pickaxe")
            )
            line += f" Mining with DO requires {tool} in inventory; owned tools: {owned}."
        lines.append(line)
    return "\n".join(lines)


def render_threats(observation):
    y, x = observation.position
    dy, dx = DIRECTION_OFFSETS[observation.facing]
    front = (y + dy, x + dx)
    nearby = [
        entity for entity in observation.entities
        if entity["kind"] in {"zombies", "skeletons"}
        and abs(entity["position"][0] - y) <= 1
        and abs(entity["position"][1] - x) <= 1
    ]
    lines = ["Nearby hostiles (3x3 square including diagonals):"]
    for entity in nearby:
        position = entity["position"]
        lines.append(
            f"- {entity['kind']} at {list(position)}; "
            f"in Front cell={'yes' if tuple(position) == front else 'no'}."
        )
    if not nearby:
        lines.append("No adjacent zombies or skeletons: continue the episode task; do not chase distant hostiles.")
    else:
        lines.append("Attack an adjacent hostile now: DO if in Front, otherwise turn or align to attack.")
    return "\n".join(lines)


def render_projectiles(observation):
    y, x = observation.position
    directions = {offset: name for name, offset in DIRECTION_OFFSETS.items()}
    lines = ["Visible arrow trajectories (you act first, then arrows advance one cell):"]
    arrows = [entity for entity in observation.entities if entity["kind"] == "arrows"]
    for arrow in arrows:
        row, col = arrow["position"]
        dy, dx = arrow["direction"]
        towards = (
            (dx == 0 and col == x and (y - row) * dy > 0)
            or (dy == 0 and row == y and (x - col) * dx > 0)
        )
        lines.append(
            f"- ARROW at [{row}, {col}]; direction={directions.get((dy, dx), 'STATIONARY')}; "
            f"next cell={list(arrow['next_position'])}; "
            f"on a line toward you if unobstructed={'YES' if towards else 'no'}; "
            f"hits if you stay this step={'YES' if arrow['next_position'] == observation.position else 'no'}."
        )
    if not arrows:
        lines.append("No arrows currently visible.")
    else:
        lines.append("Predictions cover existing visible arrows, not new shots.")
    return "\n".join(lines)


def render_exploration(memory):
    lines = [
        "Exploration memory (from received observations only):",
        f"Observed map cells: {memory['observed_cells']}/{memory['total_cells']}; "
        f"distinct visited positions: {memory['unique_positions']}.",
        f"Recent positions (consecutive repeats collapsed): {memory['recent_positions']}.",
    ]
    last = memory.get("last_action_result")
    if last is not None:
        lines.append(
            f"Last executed action: {last['action']}; position {last['position_before']} -> "
            f"{last['position_after']}; facing {last['facing_before']} -> {last['facing_after']}; "
            f"inventory change {last['inventory_change']}."
        )
    for move in memory["moves"]:
        # Keep route history separate from the diagnostic threat classifications.
        new_cells = move["new_view_cells"]
        visibility = f"reveals {new_cells} new map cells" if new_cells is not None else "no movement view"
        lines.append(
            f"- {move['action']}: target={move['target']}; visits={move['visits']}; {visibility}."
        )
    return "\n".join(lines)


def render_observation(observation, *, history=(), exploration=None, objects=None, crafting=None):
    objects = visible_objects(observation) if objects is None else objects
    crafting = summarize_crafting(observation, history, objects=objects) if crafting is None else crafting
    exploration = summarize_exploration(observation, history) if exploration is None else exploration
    y, x = observation.position
    dy, dx = DIRECTION_OFFSETS[observation.facing]
    front = (y + dy, x + dx)
    occupants = observation.entities_at(front)
    lines = [
        f"Step: {observation.timestep}",
        f"Position [y, x]: [{y}, {x}]; facing: {observation.facing}.",
        f"Health: {observation.health}/9; energy: {observation.energy}/9; "
        f"food: {observation.food}/9; drink: {observation.drink}/9.",
        f"Sleeping: {observation.sleeping}; light level: {observation.light_level:.3f}.",
        "Current inventory (all counts; zero means absent): "
        + ", ".join(f"{name}={count}" for name, count in observation.inventory.items())
        + ".",
        f"Front cell [{front[0]}, {front[1]}]: "
        f"terrain={tile_name(observation.tile_at(*front))}; "
        f"entities={', '.join(occupants) or 'none'}.",
        "Visible entities in the 9x9 view:",
    ]
    for entity in observation.entities:
        row, col = entity["position"]
        line = f"- {entity['kind']} at [{row}, {col}]"
        if entity["kind"] == "arrows":
            line += f"; direction [dy, dx]={list(entity['direction'])}"
        lines.append(line + ".")
    if not observation.entities:
        lines.append("None.")
    sections = [
        "\n".join(lines),
        render_threats(observation),
        render_projectiles(observation),
        render_resources(observation, objects),
        render_movements(observation),
        render_crafting(crafting, observation.position),
        render_exploration(exploration),
        render_map(observation),
    ]
    return "\n\n".join(sections)


def build_prompt(instruction, observation, *, history=()):
    """Fill the base template once, keeping observation text as literal data."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("The instruction must be a nonempty string.")
    text = render_observation(observation, history=history) if isinstance(observation, PlayerObservation) else observation
    if not isinstance(text, str):
        raise TypeError("Expected a player observation or its text representation.")
    replacements = {
        "goal": instruction,
        "observation": text,
        "action": render_actions(),
        "dialog": render_history(history),
    }
    prompt = re.sub(
        r"\{\{(goal|observation|action|dialog)\}\}",
        lambda match: replacements[match.group(1)],
        load_template(),
    )
    additional = load_additional()
    return f"{additional}\n\n{prompt}" if additional else prompt


def build_messages(instruction, observation, *, history=()):
    return [{"role": "user", "content": build_prompt(instruction, observation, history=history)}]
