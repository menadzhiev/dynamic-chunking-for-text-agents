"""Versioned student prompt, built exclusively from public observations and past results.

Keep this module self-contained: its file hash identifies the inference formatter.
The legacy compact formatter and teacher templates are deliberately independent.
"""

import json
import re

INPUT_FORMAT = "cmc.agent_prompt.v1"

RULES = """Play Craftax Classic on a flat 16x16 map. Complete Goal, choosing one action per step.

Mechanics:
- Coordinates [y,x]: UP y-1, DOWN y+1, LEFT x-1, RIGHT x+1. While awake, movement turns even if BLOCKED; PASSABLE also moves. Sleeping prevents movement and turning. Never step into LAVA, even to turn. OUT_OF_BOUNDS is blocked.
- DO acts only on Front, without moving or turning: TREE gives 1 wood and becomes a path; STONE/COAL require wood_pickaxe; IRON requires stone_pickaxe; DIAMOND requires iron_pickaxe. Tools must be owned, not merely raw materials. Grass gives no wood. Align cardinally before DO; diagonal targets cannot be reached directly.
- DO drinks from water, eats ripe plants or attacks a creature in Front. Killing a cow restores 6 food (maximum 9), not instant health. Swords increase attack damage automatically; bare hands can attack. SLEEP restores energy over time; NOOP waits.
- PLACE_TABLE costs 2 wood; PLACE_FURNACE costs 1 stone; PLACE_STONE costs 1 stone; PLACE_PLANT costs 1 sapling. Placement affects Front, which must be inside the map and free of creatures. Table/furnace require non-solid terrain; stone also permits water; plants require grass. Placement consumes materials only on success. A safe table site is empty grass, sand or path; turn toward it first.
- All MAKE_* actions require a table in any of the 8 neighboring cells, including diagonals; facing is irrelevant. WOOD tools cost 1 wood; STONE tools cost 1 wood + 1 stone; IRON tools cost 1 wood + 1 stone + 1 coal + 1 iron and also an adjacent furnace. Materials are consumed, tools remain owned. AVAILABLE means you can craft another copy, not that you own it.

Plan and verify:
- Trust current inventory, Front and actual results over previous reasoning. An executed action is an attempt, not proof of success. Inventory already includes past results: never add a history change twice. Unlisted inventory counts are 0; unlisted resources are absent only from this view. The whole 9x9 map, including edges, is visible.
- Place table: obtain 2 wood, face a suitable free cell, PLACE_TABLE. Make wood pickaxe: table plus 1 remaining wood, MAKE_WOOD_PICKAXE. Collect stone: own wood_pickaxe, face STONE, DO. Make stone pickaxe: table plus 1 wood and 1 stone, MAKE_STONE_PICKAXE. Collect iron: own stone_pickaxe, face a distinct IRON cell, DO; ordinary stone does not yield iron. No furnace is needed for these five goals.
- Fresh-start cumulative wood/stone harvest totals: place table 2/0; wood pickaxe 3/0; collect stone 3/1; stone pickaxe 4/1; collect iron 4/1, then 1 iron. These are totals harvested, not current inventory requirements. Subtract completed recipes and reuse owned tools. Reserve materials for the next tool after spending 2 wood on a new table.
- Reuse Known CRAFTING_TABLE, including outside the view; non-adjacent does not mean absent. Keep its coordinate in reasoning while a return is needed. Gather missing materials, return to any neighboring cell, craft only a missing needed tool, and verify the result. Do not place redundant tables or recraft owned tools.
- Keep one needed resource target or search waypoint. Prefer known reachable resources and useful nearby collection. BLOCKED resources can be cleared with DO if prerequisites hold. When searching, use visits and new-cell counts; keep useful transit even with 0 new cells. If a route loops without progress, change branch. Do not invent unseen resources or coordinates.
- Adjacent zombies/skeletons (abs(dy)<=1 AND abs(dx)<=1, including diagonals) take priority: DO if in Front, otherwise turn or align without entering lava; recheck after each action, then resume the goal. No weapon-crafting prerequisite; do not repeatedly retreat or chase distant hostiles. Existing visible arrows advance after your action; inspect next cells and arrow_hit. Predictions exclude new shots.

Actions: NOOP, LEFT, RIGHT, UP, DOWN, DO, SLEEP, PLACE_STONE, PLACE_TABLE, PLACE_FURNACE, PLACE_PLANT, MAKE_WOOD_PICKAXE, MAKE_STONE_PICKAXE, MAKE_IRON_PICKAXE, MAKE_WOOD_SWORD, MAKE_STONE_SWORD, MAKE_IRON_SWORD.
Reply exactly: <reasoning>Brief current fact, milestone and immediate choice; retain a needed target/table coordinate.</reasoning><action>ACTION_NAME</action>
Use one listed action. No extra text or Markdown."""


def _section(observation, start, end):
    try:
        begin = observation.index(start) + len(start)
        finish = len(observation) if end is None else observation.index(end, begin)
    except ValueError as exc:
        raise ValueError(f"Observation section is missing: {start}") from exc
    return observation[begin:finish].strip()


def _map(observation):
    text = _section(observation, "Symbolic map 9x9", None)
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
    return (f"Map9x9 top-left=[{ys[0]},{xs[0]}]; rows increase y, columns increase x:\n"
            + "\n".join("".join(row[1:]) for row in rows) + "\n" + legend)


def render_observation(observation):
    """Remove duplicate representations, retaining public facts and all 81 map cells."""
    header = observation.split("\n\n", 1)[0]
    inventory = re.search(r"Current inventory \(all counts; zero means absent\): (.+)\.", header)
    if inventory is None:
        raise ValueError("Saved observation has no complete inventory.")
    counts = [item.split("=") for item in inventory.group(1).split(", ")]
    present = ",".join(f"{name}={int(value)}" for name, value in counts if int(value))
    header = header.replace(inventory.group(0), "Inventory: " + (present or "empty") + ".")
    header = header.replace("Position [y, x]: ", "Position: ")

    hostiles = _section(observation, "Nearby hostiles (3x3 square including diagonals):",
                        "Visible arrow trajectories (")
    arrows = _section(observation,
                      "Visible arrow trajectories (you act first, then arrows advance one cell):",
                      "All visible resources and workstations (complete 9x9 view):")
    resources = _section(observation, "All visible resources and workstations (complete 9x9 view):",
                         "Immediate movement options:")
    resource_lines = []
    for line in resources.splitlines():
        if not line.startswith("- "):
            continue  # Relative coordinates duplicate absolute coordinates.
        match = re.fullmatch(r"- ([A-Z_]+): count=(\d+); coordinates \[y, x\]=(.*)\.", line)
        if match is None:
            raise ValueError(f"Unrecognized resource fact: {line}")
        coordinates = json.loads(match[3])
        if len(coordinates) != int(match[2]):
            raise ValueError("Visible-resource count does not match coordinates.")
        if coordinates:
            resource_lines.append(match[1] + "=" + json.dumps(coordinates, separators=(",", ":")))

    movement = _section(observation, "Immediate movement options:", "Crafting now (")
    moves = []
    for line in movement.splitlines():
        if not line.startswith("- "):
            continue
        line = line.split(" Mining with DO requires ", 1)[0]
        moves.append(line.removeprefix("- ").replace(" (entering lava causes death)", "")
                     .replace(" (outside the map)", "").replace("position after=", "after=")
                     .replace("facing after=", "face=")
                     .replace("visible arrow hits resulting cell this step=", "arrow_hit="))
    if len(moves) != 4:
        raise ValueError("Saved observation must describe all four movement options.")
    crafting = _section(observation, "Crafting now (", "Exploration memory (")
    crafting_lines = [line.removeprefix("- ") for line in crafting.splitlines()
                      if line.startswith(("Adjacent ", "Known ", "- MAKE_"))]
    if not crafting_lines:
        raise ValueError("Saved observation has no station/recipe facts.")
    exploration = _section(observation, "Exploration memory (from received observations only):",
                           "Symbolic map 9x9")
    return "\n".join([
        header, "Nearby hostiles:", hostiles, "Arrows:", arrows, _map(observation),
        "Visible resources (unlisted=none in this view): " + "; ".join(resource_lines),
        "Moves:", *moves, "Crafting/stations:", *crafting_lines,
        "Exploration:", exploration,
    ])


def render_history(history, history_steps):
    # Match the teacher's selection: an unexecuted response is not a past world step.
    usable = [step for step in history if step["executed_action"] is not None]
    previous = usable[-history_steps:] if history_steps else []
    lines = []
    for step in previous:
        before, after = step["state_before"], step["state_after"]
        # Never serialize maps, entities or future responses from state snapshots.
        delta = {key: after["inventory"][key] - value
                 for key, value in before["inventory"].items()
                 if after["inventory"][key] != value}
        result = (f"position={before['position']}->{after['position']}; "
                  f"facing={before['facing']}->{after['facing']}; "
                  f"inventory_delta={json.dumps(delta, separators=(',', ':'))}; "
                  f"health={before['health']}->{after['health']}")
        lines.append(f"{step['decision_index']}: requested={step['predicted_action']}; "
                     f"executed={step['executed_action']}; {result}\nReasoning: {step['reasoning']}")
    return "\n".join(lines) or "none"


def build_prompt(instruction, observation, history=(), *, history_steps=5):
    if type(history_steps) is not int or history_steps < 0:
        raise ValueError("history_steps must be a nonnegative integer.")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Instruction must be a nonempty string.")
    return "\n".join([
        RULES, "Goal: " + instruction,
        "Past attempts and observed results:", render_history(history, history_steps),
        "Current observation:", render_observation(observation), "Answer:\n",
    ])
