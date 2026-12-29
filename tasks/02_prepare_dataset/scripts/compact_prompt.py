"""A short training/inference input built only from received observations and past replies."""

import json
import re

from shared.prompts.actions import ACTION_NAMES

INPUT_FORMAT = "cmc.compact_prompt.v1"
RULES = (
    "Choose one action in Craftax Classic. Return "
    "<reasoning>short explanation</reasoning> followed by <action>ACTION_NAME</action>.\n"
    "Coordinates [y,x]: UP y-1, DOWN y+1, LEFT x-1, RIGHT x+1. "
    "Movement turns even when blocked. DO interacts with Front. "
    "Craft beside a table (8 neighbors). Lava is lethal. "
    "Unlisted inventory items have count 0. History reasoning may be wrong; use current facts.\n"
    "Actions: " + ", ".join(ACTION_NAMES) + "."
)


def _section(observation, start, end):
    try:
        begin = observation.index(start) + len(start)
        finish = len(observation) if end == "\0" else observation.index(end, begin)
        return observation[begin:finish].strip()
    except ValueError as exc:
        raise ValueError(f"Observation section is missing: {start}") from exc


def _compact_map(observation):
    text = _section(observation, "Symbolic map 9x9", "\0")
    header = next((line for line in text.splitlines() if line.startswith("y\\x ")), "")
    columns = header.split()[1:]
    rows = [line.split() for line in text.splitlines() if re.match(r"^\s*-?\d+\s", line)]
    if len(columns) != 9 or len(rows) != 9 or any(len(row) != 10 for row in rows):
        raise ValueError("Expected a complete saved 9x9 symbolic map.")
    ys, xs = [int(row[0]) for row in rows], list(map(int, columns))
    if ys != list(range(ys[0], ys[0] + 9)) or xs != list(range(xs[0], xs[0] + 9)):
        raise ValueError("Map coordinates are inconsistent.")
    legend = next((line for line in text.splitlines() if line.startswith("Legend: ")), "")
    if not legend:
        raise ValueError("Map legend is missing.")
    grid = "\n".join("".join(row[1:]) for row in rows)
    return f"Map9x9 top-left=[{ys[0]},{xs[0]}]:\n{grid}\n{legend}"


def compact_observation(observation):
    """Compress the public text; never inspect full states or recompute hidden terrain."""
    header = observation.split("\n\n", 1)[0]
    inventory = re.search(r"Current inventory \(all counts; zero means absent\): (.+)\.", header)
    if inventory is None:
        raise ValueError("Saved observation has no complete inventory.")
    counts = [item.split("=") for item in inventory.group(1).split(", ")]
    present = ",".join(f"{name}={int(value)}" for name, value in counts if int(value))
    header = header.replace(inventory.group(0), "Inventory: " + (present or "empty") + ".")
    header = (header.replace("Position [y, x]: ", "Position: ")
              .replace("Current inventory", "Inventory").replace(" in the 9x9 view", ""))

    resources = _section(observation, "All visible resources and workstations (complete 9x9 view):",
                         "Immediate movement options:")
    resource_lines = []
    for line in resources.splitlines():
        match = re.fullmatch(r"- ([A-Z_]+): count=(\d+); coordinates \[y, x\]=(.*)\.", line)
        if match and int(match[2]):
            coordinates = json.loads(match[3])
            if len(coordinates) != int(match[2]):
                raise ValueError("Visible-resource count does not match coordinates.")
            resource_lines.append(match[1] + "=" + json.dumps(coordinates, separators=(",", ":")))

    movement = _section(observation, "Immediate movement options:", "Crafting now (")
    moves = []
    for line in movement.splitlines():
        if not line.startswith("- "):
            continue
        # Tool prerequisites repeat inventory/recipe facts. Retain movement outcomes and hazards.
        line = line.split(" Mining with DO requires ", 1)[0]
        line = (line.removeprefix("- ").replace(" (entering lava causes death)", "")
                .replace(" (outside the map)", "")
                .replace("position after=", "after=").replace("facing after=", "face=")
                .replace("visible arrow hits resulting cell this step=", "arrow_hit="))
        moves.append(line)
    if len(moves) != 4:
        raise ValueError("Saved observation must describe all four movement options.")

    crafting = _section(observation, "Crafting now (", "Exploration memory (")
    crafting_lines = [line.removeprefix("- ") for line in crafting.splitlines()
                      if line.startswith(("Adjacent ", "Known ", "- MAKE_"))]
    if not crafting_lines:
        raise ValueError("Saved observation has no station/recipe facts.")

    exploration = _section(observation, "Exploration memory (", "Symbolic map 9x9")
    exploration_lines = exploration.splitlines()[1:]
    exploration_lines = [line.removeprefix("- ") for line in exploration_lines]

    return "\n".join([
        header, _compact_map(observation),
        "Visible resources (unlisted=none in this view): " + "; ".join(resource_lines),
        "Moves:", *moves, "Crafting/stations:", *crafting_lines,
        "Exploration:", *exploration_lines,
    ])


def build_prompt(instruction, observation, history=(), *, history_steps=5):
    """Use the same formatter during dataset preparation and later live inference."""
    if type(history_steps) is not int or history_steps < 0:
        raise ValueError("history_steps must be a nonnegative integer.")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Instruction must be a nonempty string.")
    previous = list(history)[-history_steps:] if history_steps else []
    lines = [RULES, "Goal: " + instruction, "History:"]
    for step in previous:
        lines.append(f"{step['decision_index']}: predicted={step['predicted_action']}; "
                     f"executed={step['executed_action']}; reasoning={step['reasoning']}")
    if not previous:
        lines.append("none")
    # Current facts follow past intentions, immediately before the generated response.
    lines.extend(["Current observation:", compact_observation(observation), "Answer:\n"])
    return "\n".join(lines)
