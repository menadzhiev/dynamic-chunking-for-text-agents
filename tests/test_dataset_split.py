"""Group leakage, task balance, deterministic assignment and persistent world roles."""

import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest

splitter = importlib.import_module("tasks.02_prepare_dataset.scripts.dataset_split")


def examples(size=200):
    return [{"id": f"{world}:{task}:{g}:{step}", "environment_seed": world,
             "generation_seed": g, "task": task, "decision_index": step}
            for world in range(size)
            for task in ("place_table", "make_wood_pickaxe", "collect_iron")
            if task != "collect_iron" or world < 80
            for g in (0, 1) for step in (1, 2)]


class DatasetSplitTests(unittest.TestCase):
    def test_exact_global_quotas_task_balance_and_group_integrity(self):
        rows = examples()
        plan = splitter.build_plan(rows)
        parts, worlds = splitter.partition(rows, plan)
        self.assertEqual({s: len(w) for s, w in worlds.items()}, {"train": 160, "validation": 20, "test": 20})
        splitter.validate_partition(parts, expected_ids=[r["id"] for r in rows])
        _, report = splitter.reports(parts, splitter.DEFAULT_RATIOS)
        for row in report:
            self.assertEqual(row["worlds"], row["target_worlds"])
        # All four steps/attempts of every task/world move as one group.
        for world in range(200):
            self.assertEqual(sum(any(r["environment_seed"] == world for r in batch) for batch in parts.values()), 1)

    def test_assignment_is_independent_of_row_order_and_duplicate_world_steps(self):
        rows = examples()
        first = splitter.build_plan(rows)
        self.assertEqual(first, splitter.build_plan(list(reversed(rows))))
        self.assertEqual(first, splitter.build_plan(rows + rows))

    def test_legacy_ratios_remain_available_with_a_separate_persisted_plan(self):
        legacy = dict(train=.7,validation=.1,test=.2)
        rows = examples()
        with tempfile.TemporaryDirectory() as tmp:
            old_path=splitter.plan_path(tmp,legacy,42)
            new_path=splitter.plan_path(tmp,splitter.DEFAULT_RATIOS,42)
            self.assertNotEqual(old_path,new_path)
            before=splitter.build_plan(rows,ratios=legacy,path=old_path)
            splitter.build_plan(rows,path=new_path)
            self.assertEqual(splitter.build_plan(rows,ratios=legacy,path=old_path),before)
            self.assertEqual({s:len(v) for s,v in before['world_split'].items()},dict(train=140,validation=20,test=40))

    def test_saved_world_roles_survive_more_tasks_and_new_worlds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            before = splitter.build_plan(examples(100), path=path)
            after = splitter.build_plan(examples(200), path=path)
            for split in splitter.SPLITS:
                self.assertTrue(set(before["world_split"][split]) <= set(after["world_split"][split]))
            changed_coverage = examples(200) + [{"environment_seed": 150, "task": "collect_iron"}]
            self.assertEqual(after, splitter.build_plan(changed_coverage, path=path))
            with self.assertRaisesRegex(ValueError, "different settings"):
                splitter.build_plan(examples(), ratios={"train": .6, "validation": .2, "test": .2}, path=path)

    def test_validator_rejects_world_overlap_even_across_different_tasks(self):
        parts, _ = splitter.partition(examples(), splitter.build_plan(examples()))
        bad = copy.deepcopy(parts)
        victim = bad["train"][0]
        bad["test"].append({**victim, "task": "another_task", "generation_seed": 91, "id": "new_id"})
        with self.assertRaisesRegex(ValueError, "World leakage"):
            splitter.validate_partition(bad)

    def test_validator_rejects_non_subset_and_missing_or_duplicate_examples(self):
        rows = examples()
        parts, _ = splitter.partition(rows, splitter.build_plan(rows))
        bad = copy.deepcopy(parts)
        candidate = next(r for r in bad["test"] if r["task"] == "collect_iron")
        bad["test"] = [r for r in bad["test"] if not (
            r["environment_seed"] == candidate["environment_seed"] and r["task"] == "place_table")]
        with self.assertRaisesRegex(ValueError, "absent from place_table"):
            splitter.validate_partition(bad)
        bad = copy.deepcopy(parts)
        bad["test"].pop()
        with self.assertRaisesRegex(ValueError, "lost or added"):
            splitter.validate_partition(bad, expected_ids=[r["id"] for r in rows])
        bad = copy.deepcopy(parts)
        bad["test"].append(dict(bad["test"][0]))
        with self.assertRaisesRegex(ValueError, "Repeated example"):
            splitter.validate_partition(bad)
        wrong_worlds = {s: sorted({r["environment_seed"] for r in batch}) for s, batch in parts.items()}
        wrong_worlds["test"] = wrong_worlds["test"][1:]
        with self.assertRaisesRegex(ValueError, "displayed/saved"):
            splitter.validate_partition(parts, expected_worlds=wrong_worlds)

    def test_invalid_ratios_and_too_few_worlds_fail(self):
        for ratios in ({"train": .7, "validation": .1, "test": .3},
                       {"train": 1, "validation": 0, "test": 0},
                       {"train": True, "validation": .1, "test": .2}):
            with self.assertRaises(ValueError):
                splitter.build_plan(examples(), ratios=ratios)
        with self.assertRaisesRegex(ValueError, "Not enough worlds"):
            splitter.build_plan(examples(2))


if __name__ == "__main__":
    unittest.main()
