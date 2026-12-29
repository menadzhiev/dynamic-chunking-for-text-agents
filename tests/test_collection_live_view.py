"""Live notebook output uses shared renderers and a single replaceable display frame."""

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

view = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.live_view")


class LiveViewTests(unittest.TestCase):
    def test_checkpoint_renders_the_event_step_even_if_the_file_already_advanced(self):
        state = {
            "map": [[2] * 16 for _ in range(16)], "position": [8, 8], "entities": [],
            "timestep": 1, "health": 9, "energy": 9, "inventory": {"wood": 1},
        }
        record = {
            "reasoning": "First <explanation>", "predicted_action": "DO", "executed_action": "DO",
            "state_before": state, "state_after": state, "reward": 0, "success": False,
            "error": None, "finish_reason": "stop", "usage": {"total_tokens": 10},
            "generation_seconds": 1.2,
        }
        episode = {
            "config": {"task": "collect_iron", "environment_seed": 100,
                       "generation_seed": 0, "max_steps": 150},
            "episode_index": 1, "episode_count": 10, "initial_state": state,
            "steps": [record, {**record, "reasoning": "Later explanation"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            path.write_text(json.dumps(episode))
            frame = view.render_checkpoint({"path": str(path), "decisions": 1, "status": "running"})
        self.assertIn("First &lt;explanation&gt;", frame.data)
        self.assertNotIn("Later explanation", frame.data)
        self.assertIn("data:image/png;base64,", frame.data)
        self.assertIn("Inventory before:", frame.data)
        self.assertIn("API usage:", frame.data)

    def test_one_display_handle_is_updated_and_duplicate_events_are_skipped(self):
        handle = Mock()
        with (patch("IPython.display.display", return_value=handle) as display,
              patch.object(view, "render_checkpoint", return_value="frame") as render):
            live = view.LiveView()
            event = {"path": "episode.json", "decisions": 1, "status": "running"}
            live.update(event)
            live.update(event)
            live.update({**event, "status": "finished"})
            display.assert_called_once()
            self.assertEqual(handle.update.call_count, 2)
            self.assertEqual(render.call_count, 2)

    def test_stale_notification_does_not_render_another_workers_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            path.write_text(json.dumps({"episode_id": "new-attempt",
                                        "collection_worker": {"worker_id": "worker-12"}}))
            event = {"path": str(path), "decisions": 0, "status": "running",
                     "episode_id": "old-attempt", "worker_id": "worker-11"}
            self.assertIsNone(view.render_checkpoint(event))
        handle = Mock()
        with (patch("IPython.display.display", return_value=handle),
              patch.object(view, "render_checkpoint", side_effect=[None, "correct-frame"])):
            live = view.LiveView()
            live.update(event)
            handle.update.assert_not_called()
            live.update({**event, "episode_id": "new-attempt", "worker_id": "worker-12"})
            handle.update.assert_called_once_with("correct-frame")


if __name__ == "__main__":
    unittest.main()
