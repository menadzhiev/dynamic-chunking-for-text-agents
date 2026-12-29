"""Versioned student prompt, built exclusively from public observations and past results.

Keep this module self-contained: its file hash identifies the inference formatter.
The legacy compact formatter and teacher templates are deliberately independent.
"""

import json
import re

INPUT_FORMAT = "cmc.agent_prompt.v2"

RULES = """Play Craftax Classic on a flat 16x16 map. Complete Goal, choosing one action per step.

Mechanics:
- Coordinates [y,x]: UP y-1, DOWN y+1, LEFT x-1, RIGHT x+1. While awake, movement turns even if BLOCKED; PASSABLE also moves. Sleeping prevents movement and turning. Never step into LAVA, even to turn. OUT_OF_BOUNDS is blocked.
- DO acts only on Front, without moving or turning. TREE gives 1 wood and becomes a path; grass gives no wood. Align cardinally before DO; diagonal targets cannot be reached directly.
- DO also drinks from water, eats ripe plants or attacks a creature in Front. Bare hands can attack. Killing a cow restores 6 food (maximum 9), not instant health. SLEEP restores energy over time; NOOP waits.
- PLACE_TABLE costs 2 wood and puts a table in Front. Choose empty grass, sand or path inside the map, turn toward it, then place. Successful placement consumes 2 wood; it does not produce a tool.

Plan and verify:
- Trust current inventory, Front and actual results over previous reasoning. An executed action is an attempt, not proof of success. Inventory already includes past results: never add a history change twice. Unlisted inventory counts are 0. Unlisted target resources are absent only from this view; other terrain remains on the complete 9x9 map.
- Reuse Known CRAFTING_TABLE, including outside the view; non-adjacent does not mean absent. Keep its coordinate in reasoning while a return is needed. Verify actual inventory and station after each attempted placement or craft.
- Keep one needed resource target or search waypoint. Prefer known reachable resources and useful nearby collection. BLOCKED resources can be cleared with DO if prerequisites hold. When searching, use visits and new-cell counts; keep useful transit even with 0 new cells. If a route loops without progress, change branch. Do not invent unseen resources or coordinates.
- Adjacent zombies/skeletons (abs(dy)<=1 AND abs(dx)<=1, including diagonals) take priority: DO if in Front, otherwise turn or align without entering lava; recheck after each action, then resume the goal. No weapon-crafting prerequisite; do not repeatedly retreat or chase distant hostiles. Existing visible arrows advance after your action; inspect next cells and arrow_hit. Predictions exclude new shots.

Actions: NOOP, LEFT, RIGHT, UP, DOWN, DO, SLEEP, PLACE_STONE, PLACE_TABLE, PLACE_FURNACE, PLACE_PLANT, MAKE_WOOD_PICKAXE, MAKE_STONE_PICKAXE, MAKE_IRON_PICKAXE, MAKE_WOOD_SWORD, MAKE_STONE_SWORD, MAKE_IRON_SWORD.
Reply exactly: <reasoning>Brief current fact, milestone and immediate choice; retain a needed target/table coordinate.</reasoning><action>ACTION_NAME</action>
Use one listed action. No extra text or Markdown."""

CRAFTING_RULES = (
    "Crafting: MAKE_WOOD_PICKAXE costs 1 wood. A table in any of the 8 neighboring cells "
    "enables crafting, regardless of facing. Materials are consumed; owned tools remain. "
    "AVAILABLE means you can craft another copy, not that you own it. Craft only a missing "
    "needed tool. Before placing a new table, reserve the next recipe's materials after "
    "spending 2 wood; gather missing materials and return to the known table."
)
STONE_RULES = "STONE tools: MAKE_STONE_PICKAXE costs 1 wood + 1 stone at a neighboring table."

# Select only by the public instruction, never by a trajectory's answer or outcome.
TASKS = {
    "Place a crafting table.": {
        "name": "place_table", "resources": ("TREE", "CRAFTING_TABLE"), "crafts": (),
        "chain": "Collect 2 wood from trees -> face a suitable free cell -> PLACE_TABLE. "
                 "Fresh-start total: 2 wood. Do not make tools for this goal.",
    },
    "Craft a wooden pickaxe.": {
        "name": "make_wood_pickaxe", "resources": ("TREE", "CRAFTING_TABLE"),
        "crafts": ("MAKE_WOOD_PICKAXE",),
        "chain": "Collect wood -> obtain/reuse a table -> retain 1 wood -> MAKE_WOOD_PICKAXE. "
                 "Fresh-start total with no table: 3 wood (2 for table, 1 for pickaxe).",
    },
    "Collect stone.": {
        "name": "collect_stone", "resources": ("TREE", "STONE", "CRAFTING_TABLE"),
        "crafts": ("MAKE_WOOD_PICKAXE",),
        "chain": "Collect wood -> obtain/reuse a table -> MAKE_WOOD_PICKAXE -> face STONE -> DO. "
                 "Mining STONE requires an owned wood_pickaxe and leaves a walkable path. "
                 "Fresh-start harvest total with no table: 3 wood, then 1 stone.",
    },
    "Craft a stone pickaxe.": {
        "name": "make_stone_pickaxe", "resources": ("TREE", "STONE", "CRAFTING_TABLE"),
        "crafts": ("MAKE_WOOD_PICKAXE", "MAKE_STONE_PICKAXE"),
        "chain": "Collect wood -> obtain/reuse a table -> MAKE_WOOD_PICKAXE -> face STONE -> DO "
                 "-> return beside the table with 1 wood + 1 stone -> MAKE_STONE_PICKAXE. "
                 "Mining STONE requires an owned wood_pickaxe and leaves a walkable path. "
                 "Fresh-start harvest total with no table: 4 wood and 1 stone.",
    },
    "Collect iron.": {
        "name": "collect_iron", "resources": ("TREE", "STONE", "IRON", "CRAFTING_TABLE"),
        "crafts": ("MAKE_WOOD_PICKAXE", "MAKE_STONE_PICKAXE"),
        "chain": "Collect wood -> obtain/reuse a table -> MAKE_WOOD_PICKAXE -> face STONE -> DO "
                 "-> return beside the table with 1 wood + 1 stone -> MAKE_STONE_PICKAXE "
                 "-> face IRON -> DO. STONE requires an owned wood_pickaxe; IRON requires "
                 "an owned stone_pickaxe. Mining leaves a walkable path; ordinary stone yields "
                 "no iron. Fresh-start harvest total with no table: 4 wood, 1 stone, then 1 iron.",
    },
}


def task_for(instruction):
    if not isinstance(instruction, str) or instruction.strip() not in TASKS:
        raise ValueError(f"Unsupported episode instruction for {INPUT_FORMAT}: {instruction!r}")
    return TASKS[instruction.strip()]


def task_rules(task):
    parts = ["Goal chain: " + task["chain"]]
    if task["crafts"]:
        parts.extend([CRAFTING_RULES,
                      "Harvest totals are cumulative, not current inventory requirements. "
                      "Skip completed recipes and reuse owned tools; do not collect consumed materials again."])
    if "MAKE_STONE_PICKAXE" in task["crafts"]:
        parts.append(STONE_RULES)
    return "\n".join(parts)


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


def render_observation(observation, *, task):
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
    if hostiles.startswith("No adjacent zombies or skeletons:"):
        hostiles = "none"
    if arrows == "No arrows currently visible.":
        arrows = "none"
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
        if coordinates and match[1] in task["resources"]:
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
    crafting_lines = []
    for line in crafting.splitlines():
        if line.startswith("Adjacent crafting table:"):
            crafting_lines.append(line.split(";", 1)[0] + ".")
        elif line.startswith("Known CRAFTING_TABLE:"):
            crafting_lines.append(line)
        elif line.startswith("- ") and line[2:].split(":", 1)[0] in task["crafts"]:
            crafting_lines.append(line[2:])
    expected = 2 + len(task["crafts"])
    if len(crafting_lines) != expected:
        raise ValueError("Saved observation has no station/recipe facts.")
    exploration = _section(observation, "Exploration memory (from received observations only):",
                           "Symbolic map 9x9")
    return "\n".join([
        header, "Nearby hostiles:", hostiles, "Arrows:", arrows, _map(observation),
        "Target resources (unlisted=none in this view): " + "; ".join(resource_lines),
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
    task = task_for(instruction)
    return "\n".join([
        RULES, "Goal: " + instruction, task_rules(task),
        "Past attempts and observed results:", render_history(history, history_steps),
        "Current observation:", render_observation(observation, task=task), "Answer:\n",
    ])
