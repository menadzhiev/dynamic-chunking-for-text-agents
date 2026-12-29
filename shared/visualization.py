"""Human-facing maps and trajectory summaries; never passed to the model."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

COLORS = [
    "#111827",
    "#374151",
    "#8fbd69",
    "#4b9cce",
    "#a1a1aa",
    "#28633d",
    "#a47148",
    "#d3ba8a",
    "#303039",
    "#c79272",
    "#65d7d7",
    "#a85f32",
    "#737373",
    "#eed7a1",
    "#ec7040",
    "#57a04f",
    "#e1c34a",
]


def show_world(state, title="World", *, return_figure=False):
    """Draw a saved state dictionary; no environment reset or model call is needed."""
    from craftax.craftax_classic.constants import BlockType

    fig, ax = plt.subplots(figsize=(7, 7))
    terrain = np.asarray(state["map"])
    ax.imshow(terrain, cmap=ListedColormap(COLORS), vmin=-0.5, vmax=16.5)
    y, x = state["position"]
    ax.scatter(x, y, marker="*", s=200, c="#ffea00", edgecolor="black", zorder=4)
    markers = {
        "zombies": ("X", "#e5484d"),
        "skeletons": ("s", "#f9fafb"),
        "cows": ("o", "#b679d1"),
        "arrows": (">", "#ffffff"),
    }
    for entity in state["entities"]:
        yy, xx = entity["position"]
        marker, color = markers[entity["kind"]]
        ax.scatter(xx, yy, marker=marker, s=100, c=color, edgecolor="black", zorder=3)
    ax.set_title(f"energy={state['energy']} · step={state['timestep']}")
    ax.set_xticks(range(terrain.shape[1]))
    ax.set_yticks(range(terrain.shape[0]))
    ax.set_xticks(np.arange(-0.5, terrain.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, terrain.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.3, alpha=0.35)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    legend = [
        Patch(facecolor=COLORS[v], label=BlockType(v).name)
        for v in sorted({int(v) for v in terrain.flat})
    ]
    fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=8)
    fig.suptitle(title + " · ★ player, X zombie, □ skeleton, ○ cow")
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    if not return_figure:
        plt.show()
    plt.close(fig)
    print(f"Step: {state['timestep']} | health: {state['health']} | energy: {state['energy']}")
    print("Inventory:", {k: v for k, v in state["inventory"].items() if v} or "empty")
    if return_figure:
        return fig


def _show_table(columns, rows):
    from html import escape

    from IPython.display import HTML, display

    header = "".join(f"<th>{escape(column)}</th>" for column in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    display(HTML(f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"))


def show_episode(episode):
    columns = (
        "step",
        "predicted",
        "executed",
        "position",
        "health",
        "energy",
        "wood",
        "reward",
        "success",
        "stop",
    )
    rows = []
    for r in episode["steps"]:
        s = r["state_after"]
        rows.append(
            [
                r["decision_index"],
                r["predicted_action"] or "—",
                r["executed_action"] or "—",
                s["position"],
                s["health"],
                s["energy"],
                s["inventory"]["wood"],
                r["reward"],
                r["success"],
                r["stop_reason"] or "",
            ]
        )
    _show_table(columns, rows)
    print(
        json.dumps(
            {
                k: v
                for k, v in (episode.get("summary") or {}).items()
                if k in ("success", "num_actions", "stop_reason")
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def show_step(episode, index=0, include_prompt=False, include_thinking=False):
    record = episode["steps"][index]
    if include_thinking and record.get("thinking") is not None:
        print("Thinking:\n", record["thinking"])
    print("Reasoning:", record["reasoning"])
    print("Predicted:", record["predicted_action"], "| executed:", record["executed_action"])
    if record.get("format_repaired"):
        print("Repaired XML formatting only:", record["format_repair"])
    print("Position:", record["state_before"]["position"], "→", record["state_after"]["position"])
    print("Inventory before:", record["state_before"]["inventory"])
    print("Inventory after:", record["state_after"]["inventory"])
    print("Reward:", record["reward"], "| success:", record["success"], "| error:", record["error"])
    if include_prompt:
        print("\nModel messages:\n", record["messages"])
    return record
