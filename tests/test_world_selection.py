"""Sequential selection and map verification without model API requests."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from shared.worlds import selection as selector


class WorldSelectionTests(unittest.TestCase):
    def setUp(self):
        self.env = SimpleNamespace(default_params=object(), static_env_params=object())
        self.create = patch("shared.environment.create_environment", return_value=self.env)
        self.create.start()
        self.addCleanup(self.create.stop)
        runtime = patch.object(selector, "runtime_metadata", return_value={"runtime": "test"})
        runtime.start()
        self.addCleanup(runtime.stop)

    @staticmethod
    def inspect(seed, **kwargs):
        return {
            "environment_seed": seed,
            "iron_blocks": int(seed % 3 == 0),
            "map_sha256": f"map-{seed}",
        }

    def select(self):
        with (
            patch.object(selector, "inspect_world", side_effect=self.inspect) as inspect,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            seeds, metadata = selector.select_worlds(start_seed=100, count=3)
        self.assertEqual([call.args[0] for call in inspect.call_args_list], list(range(100, 109)))
        self.assertEqual(seeds, [102, 105, 108])
        self.assertEqual(metadata["selection"]["last_scanned_seed"], 108)
        self.assertEqual(metadata["selection"]["scanned_count"], 9)
        return seeds, metadata

    def test_selection_keeps_the_first_matching_worlds_in_order(self):
        self.select()

    def test_invalid_selection_arguments_are_rejected(self):
        for options in ({"start_seed": -1}, {"start_seed": 2**32}, {"count": 0}, {"count": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                selector.select_worlds(**options)

    def test_verification_detects_changed_maps_and_missing_iron(self):
        seeds, metadata = self.select()
        with patch.object(selector, "inspect_world", side_effect=self.inspect):
            self.assertEqual(selector.verify_worlds(seeds, metadata), 3)
        for changes in ({"map_sha256": "different"}, {"iron_blocks": 0}):
            with (
                self.subTest(changes=changes),
                patch.object(selector, "inspect_world", return_value={**metadata["worlds"][0], **changes}),
                self.assertRaisesRegex(ValueError, "no longer matches"),
            ):
                selector.verify_worlds(seeds, metadata)

    def test_verification_rejects_changed_settings_or_seed_array(self):
        seeds, metadata = self.select()
        with self.assertRaisesRegex(ValueError, "seed array"):
            selector.verify_worlds(seeds[::-1], metadata)
        with patch.object(selector, "runtime_metadata", return_value={"runtime": "changed"}):
            with self.assertRaisesRegex(ValueError, "runtime or environment"):
                selector.verify_worlds(seeds, metadata)

    def test_cli_saves_an_array_and_separate_metadata_then_verifies_them(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "selected.json"
            args = ["--iron-only", "--start-seed", "100", "--count", "3", "--output", str(output)]
            with (
                patch.object(selector, "inspect_world", side_effect=self.inspect),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(selector.main(args), 0)
                self.assertEqual(json.loads(output.read_text()), [102, 105, 108])
                self.assertTrue(selector.metadata_path(output).is_file())
                self.assertEqual(selector.main(["--verify", "--output", str(output)]), 0)

    def test_qualified_selection_checks_consecutive_candidates_and_skips_unsuitable_iron_worlds(self):
        def record(seed, state):
            return {"environment_seed": seed, "iron_blocks": 1, "map_sha256": f"map-{seed}"}
        def qualify(state, verifier):
            return {"accepted": state.seed in {448, 454}, "reason": "fixture criterion"}
        def reset(config, **kwargs):
            return None, SimpleNamespace(seed=config["environment_seed"])
        with (patch("shared.environment.reset_episode", side_effect=reset) as resets,
              patch("shared.worlds.reachability.StaticVerifier"),
              patch.object(selector, "world_record", side_effect=record),
              patch.object(selector, "qualify_world", side_effect=qualify),
              contextlib.redirect_stdout(io.StringIO())):
            seeds, metadata = selector.select_reachable_worlds(
                start_seed=447, count=2, expected_runtime={"runtime": "test"})
            self.assertEqual(seeds, [448, 454])
            self.assertEqual([call.args[0]["environment_seed"] for call in resets.call_args_list], list(range(447, 455)))
            self.assertEqual(metadata["selection"]["validation"], selector.REACHABILITY_VALIDATION)
            self.assertEqual(len(metadata["candidate_checks"]), 8)
            self.assertEqual(selector.verify_worlds(seeds, metadata), 2)
            with patch.object(selector, "qualify_world", return_value={"accepted": False}):
                with self.assertRaisesRegex(ValueError, "resource and static reachability"):
                    selector.verify_worlds(seeds, metadata)

    def test_default_cli_uses_resource_and_reachability_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pool.json"
            with (patch.object(selector, "select_reachable_worlds", return_value=(
                    [447], {"selection": {"last_scanned_seed": 447}})) as select,
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(selector.main(["--start-seed", "447", "--count", "1", "--output", str(output)]), 0)
            select.assert_called_once_with(start_seed=447, count=1)

    def test_qualified_selection_rejects_a_changed_runtime_before_resetting_worlds(self):
        with patch("shared.environment.reset_episode") as reset:
            with self.assertRaisesRegex(ValueError, "runtime or environment"):
                selector.select_reachable_worlds(start_seed=447, count=8, expected_runtime={})
        reset.assert_not_called()
