"""One replaceable notebook frame, independent of the append-only collection log."""

import base64
import io
import json
from contextlib import redirect_stdout
from html import escape
from pathlib import Path


def render_checkpoint(event, *, include_thinking=False):
    from IPython.display import HTML

    from shared.visualization import show_step, show_world

    episode = json.loads(Path(event["path"]).read_text(encoding="utf-8"))
    if event.get("episode_id") is not None and event["episode_id"] != episode.get("episode_id"):
        return None
    if event.get("worker_id") is not None and event["worker_id"] != episode.get("collection_worker", {}).get("worker_id"):
        return None
    count = event["decisions"]
    cfg = episode["config"]
    model = episode.get("model", "unknown")
    model_label = model
    text = io.StringIO()
    with redirect_stdout(text):
        print(f"Episode {episode.get('episode_index')}/{episode.get('episode_count')} | "
              f"{cfg['task']} | {model_label} | decision {count}/{cfg['max_steps']}")
        print(f"Environment seed: {cfg['environment_seed']} | generation seed: {cfg['generation_seed']}")
        print("Checkpoint:", event["path"])
        if count:
            record = show_step(episode, index=count - 1, include_thinking=include_thinking)
            state = record["state_after"]
            print("Generation finish reason:", record["finish_reason"])
            print("API usage:", record["usage"])
            print("Generation seconds:", record["generation_seconds"])
        else:
            state = episode["initial_state"]
        figure = show_world(state, f"{cfg['task']} | seed {cfg['environment_seed']} | decision {count}",
                            return_figure=True)
        if event["status"] == "finished":
            print("Outcome:", (episode.get("summary") or {}).get("stop_reason"))
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return HTML(
        '<div><pre style="white-space:pre-wrap">' + escape(text.getvalue())
        + '</pre><img alt="Current world" style="max-width:100%" src="data:image/png;base64,'
        + encoded + '"></div>'
    )


class LiveView:
    def __init__(self):
        from IPython.display import HTML, display

        self.handle = display(HTML(""), display_id=True)
        self.last_frame = None

    def update(self, event, *, include_thinking=False):
        frame = (event["path"], event["decisions"], event["status"],
                 event.get("episode_id"), event.get("worker_id"))
        if frame != self.last_frame:
            rendered = render_checkpoint(event, include_thinking=include_thinking)
            if rendered is None:
                return
            self.handle.update(rendered)
            self.last_frame = frame
