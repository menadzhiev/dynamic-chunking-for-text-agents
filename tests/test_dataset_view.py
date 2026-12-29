"""The train preview reports real split statistics and the unmodified model input."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from shared.experiment_tools import dataset_view


def fixture():
    def row(key,task,world,trajectory):
        return dict(id=key,task=task,environment_seed=world,context=dict(trajectory_id=trajectory),
                    prompt='EXACT_PROMPT_'+task,completion='EXACT_TARGET_'+task)
    return dict(manifest=dict(dataset_id='preview-fixture',world_split=dict(train=[1,2],validation=[3],test=[4]),
                             split_settings=dict(validation_fraction=.1,test_fraction=.1)),
                parts=dict(train=[row('a1','alpha',1,'a'),row('a2','alpha',1,'a'),row('b1','beta',2,'b')],
                           validation=[row('a3','alpha',3,'c')],test=[row('b2','beta',4,'d')]))


class DatasetViewTests(unittest.TestCase):
    def test_counts_trajectories_worlds_examples_and_actual_proportions(self):
        preview=dataset_view.describe(fixture())
        self.assertEqual(preview['total_examples'],5)
        self.assertEqual(preview['total_worlds'],4)
        self.assertEqual(preview['split_ratios'],dict(train=.8,validation=.1,test=.1))
        train=preview['split_summary'][0]
        self.assertEqual((train['worlds'],train['trajectories'],train['examples']),(2,2,3))
        self.assertEqual((train['world_percent'],train['example_percent']),(50.,60.))
        alpha=next(r for r in preview['task_summary'] if r['split']=='train' and r['task']=='alpha')
        self.assertEqual((alpha['worlds'],alpha['trajectories'],alpha['examples']),(1,1,2))

    def test_json_roundtrip_and_selected_prompt_are_exact_without_duplicate_return_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'preview.json'
            dataset_view.write_preview(fixture(),path)
            preview=json.loads(path.read_text())
        with patch('IPython.display.display'),contextlib.redirect_stdout(io.StringIO()) as stream:
            result=dataset_view.show_preview(preview,task='beta')
        self.assertIsNone(result)
        self.assertIn('EXACT_PROMPT_beta',stream.getvalue())
        self.assertIn('EXACT_TARGET_beta',stream.getvalue())
        self.assertNotIn('EXACT_PROMPT_alpha',stream.getvalue())
