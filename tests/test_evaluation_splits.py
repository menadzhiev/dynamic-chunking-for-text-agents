"""Train diagnostics must stay distinct from held-out evaluation."""
import importlib
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ev = importlib.import_module('tasks.03_train_gpt2.src.evaluation_workflow')


class SplitEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {'world_split': {'train': [1, 2], 'validation': [3], 'test': [4, 5]}}

    def test_default_test_still_rejects_training_and_validation(self):
        self.assertEqual(ev.select_worlds(self.manifest, {}), [4, 5])
        for seed in (1, 3):
            with self.assertRaisesRegex(ValueError, 'cannot use'):
                ev.select_worlds(self.manifest, {'world_seeds': [seed]})

    def test_train_and_validation_are_explicit_and_cannot_cross_splits(self):
        self.assertEqual(ev.select_worlds(self.manifest, {'evaluation_split': 'train', 'world_limit': 1}), [1])
        self.assertEqual(ev.select_worlds(self.manifest, {'evaluation_split': 'validation'}), [3])
        for split, seed in [('train', 3), ('train', 4), ('validation', 1), ('validation', 4)]:
            with self.assertRaisesRegex(ValueError, 'only saved'):
                ev.select_worlds(self.manifest, {'evaluation_split': split, 'world_seeds': [seed]})
        with self.assertRaisesRegex(ValueError, 'evaluation_split'):
            ev.select_worlds(self.manifest, {'evaluation_split': 'typo'})

    def test_selected_examples_use_correct_split_worlds_and_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            rows = [dict(id='yes', environment_seed=1, task='place_table'),
                    dict(id='wrong-world', environment_seed=2, task='place_table'),
                    dict(id='wrong-task', environment_seed=1, task='collect_iron')]
            ev.storage.write_rows(source / 'data/train.jsonl', rows)
            ev.storage.write_rows(source / 'data/test.jsonl', [dict(id='test-only', environment_seed=4, task='place_table')])
            settings = dict(evaluation_split='train', offline_scope='selected', tasks=['place_table'])
            self.assertEqual([r['id'] for r in ev.select_examples(source, settings, [1])], ['yes'])
            settings['offline_scope'] = 'all'
            self.assertEqual(ev.select_examples(source, settings, [1]), rows)
            settings['offline_scope'] = 'selected'
            with self.assertRaisesRegex(ValueError, 'No saved'):
                ev.select_examples(source, settings, [99])

    def test_train_summary_cannot_be_reported_as_full_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = SimpleNamespace(training_dir=Path('model'), run_dir=Path(tmp),
                settings=dict(evaluation_split='train', offline_scope='selected', checkpoint='best', tasks=['place_table']),
                world_seeds=[1], training_manifest=self.manifest, test_examples=[{'id': 'train'}],
                offline_metrics=[{'loss': 1}], online_rows=[dict(task='place_table', world=1, success=True)])
            with patch.object(ev.storage, 'update_manifest'):
                result = ev.finish_evaluation(session)
            self.assertEqual(result['evaluation_split'], 'train')
            self.assertTrue(result['diagnostic_only'])
            self.assertFalse(result['is_full_test_world_set'])


if __name__ == '__main__':
    unittest.main()
