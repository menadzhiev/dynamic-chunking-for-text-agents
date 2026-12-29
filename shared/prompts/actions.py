"""Text descriptions of all 17 Craftax Classic actions, used by the base prompt.

Adapted from Thinking-Fast-and-Slow/MegaPrompts; iron recipes corrected for Craftax 1.6.1.
This module describes mechanics; actual actions are implemented by Craftax.
"""

ACTION_DESCRIPTIONS = {
    "NOOP": "do nothing",
    "LEFT": "move west on flat ground",
    "RIGHT": "move east on flat ground",
    "UP": "move north on flat ground",
    "DOWN": "move south on flat ground",
    "DO": "multiuse action to collect material, drink from lake, mine, chop trees, and hit the "
    "creature in front",
    "SLEEP": "sleep to restore energy",
    "PLACE_STONE": "place a stone in front when nothing is in front; requires 1 stone",
    "PLACE_TABLE": "place a crafting table in front when nothing is in front; requires 2 wood",
    "PLACE_FURNACE": "place a furnace in front when nothing is in front; requires 4 stone",
    "PLACE_PLANT": "place a plant in front; requires 1 sapling",
    "MAKE_WOOD_PICKAXE": "craft a wood pickaxe; requires standing next to a table and 1 wood",
    "MAKE_STONE_PICKAXE": "craft a stone pickaxe; requires standing next to a table, 1 wood, and 1 "
    "stone",
    "MAKE_IRON_PICKAXE": "craft an iron pickaxe; requires a nearby table and furnace, plus 1 wood, 1 "
    "stone, 1 coal, and 1 iron",
    "MAKE_WOOD_SWORD": "craft a wood sword; requires standing next to a table and 1 wood",
    "MAKE_STONE_SWORD": "craft a stone sword; requires standing next to a table, 1 wood, and 1 stone",
    "MAKE_IRON_SWORD": "craft an iron sword; requires a nearby table and furnace, plus 1 wood, 1 "
    "stone, 1 coal, and 1 iron",
}

ACTION_NAMES = tuple(ACTION_DESCRIPTIONS)


def render_actions():
    return "\n".join(
        f"- {name}: {description}." for name, description in ACTION_DESCRIPTIONS.items()
    )
