"""Replay must show initial state and every actual decision, including invalid outputs."""

import copy
import importlib
import tempfile
import unittest
from pathlib import Path

replay = importlib.import_module("tasks.03_train_gpt2.src.replay")


class ReplayTests(unittest.TestCase):
    def test_initial_frame_and_all_decisions_preserve_states_and_failures(self):
        state = {"map": [[0]], "position": [0, 0]}
        episode = {"task": "place_table", "environment_seed": 1000, "initial_state": state,
                   "steps": [{"decision_index": 1, "state_after": state, "error": "Invalid XML",
                              "response": "</script><script>not executed</script>",
                              "predicted_action": None, "executed_action": None}]}
        before = copy.deepcopy(episode)
        frames = replay.replay_frames(episode)
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0]["state"], state)
        self.assertEqual(frames[1]["error"], "Invalid XML")
        self.assertIsNone(frames[1]["executed"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.html"
            rendered = replay.world_replay(episode, path)
            text = path.read_text()
            self.assertIn('id="step" type="range"', text)
            self.assertIn('id="play"', text)
            self.assertNotIn("</script><script>not executed", text)
            self.assertIn('sandbox="allow-scripts"', rendered.data)
        self.assertEqual(episode, before)


if __name__ == "__main__":
    unittest.main()
