"""Stopped GPT-2 checkpoints are verified without altering training artifacts."""
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer, models
from transformers import GPT2Config, GPT2LMHeadModel

from shared.experiment_tools import config, prompting, results
from shared.experiment_tools.io import save_json, sha256, update_manifest, write_rows


class InterruptedEvaluationTests(unittest.TestCase):
    def setUp(self):
        config._active.set(None)
        self.addCleanup(lambda: config._active.set(None))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.run, _ = results.new_run('gpt2', '5m', 'training', dict(epochs=20), self.root/'runs')
        cfg = GPT2Config(vocab_size=16,n_positions=256,n_ctx=256,n_embd=8,n_head=2,n_layer=1,
                         n_inner=16,bos_token_id=0,eos_token_id=1,pad_token_id=2)
        self.model = GPT2LMHeadModel(cfg)
        save_json(self.run/'model_config.json',cfg.to_dict())
        checkpoint=self.run/'checkpoints/best'
        self.model.save_pretrained(checkpoint,safe_serialization=True)
        tokenizer=Tokenizer(models.BPE(vocab={'<|bos|>':0,'<|eos|>':1,'<|pad|>':2,'<|unk|>':3,'a':4},
                                       merges=[],unk_token='<|unk|>'))
        tokenizer.save(str(checkpoint/'tokenizer.json'))
        self.marker=dict(run_id=self.run.name,variant='5m',metrics=dict(epoch=2,train_loss=.5,validation_loss=2.))
        save_json(checkpoint/'training_run.json',self.marker)
        worlds=dict(train=[11],validation=[12],test=[13])
        snapshots={}
        for split, seeds in worlds.items():
            name=f'data/{split}.jsonl'
            write_rows(self.run/name,[dict(id=split,task='place_table',environment_seed=seeds[0],
                prompt='Observation',completion='<reasoning>Move.</reasoning><action>LEFT</action>')])
            snapshots[name]=sha256(self.run/name)
        (self.run/'prompt.py').write_text(
            'def build_prompt(instruction, observation, history=(), *, history_steps=5):\n    return observation\n')
        builder=prompting.load_builder(self.run/'prompt.py')
        snapshots['prompt.py']=sha256(self.run/'prompt.py')
        relative='shared/responses.py'
        target=self.run/'source_code'/relative;target.parent.mkdir(parents=True)
        shutil.copy2(config.PROJECT_ROOT/relative,target)
        update_manifest(self.run,status='interrupted',completed_epochs=2,best_epoch=2,
            snapshots=snapshots,source_code={relative:sha256(target)},world_split=worlds,
            input_format=prompting.FORMAT,input_builder_sha256=builder.digest,history_steps=5,
            prompt=builder.metadata,teacher_models=['fixture'])

    def test_interrupted_run_is_opt_in_and_verification_is_read_only(self):
        before=(self.run/'manifest.json').read_bytes()
        weights_before=sha256(self.run/'checkpoints/best/model.safetensors')
        with self.assertRaises(ValueError):results.verify(self.run,'gpt2','5m')
        manifest=results.verify(self.run,'gpt2','5m',allow_interrupted=True)
        self.assertEqual(manifest['status'],'interrupted')
        self.assertEqual(manifest['checkpoint_verification']['epochs'],dict(best=2))
        self.assertIn('checkpoints/best/model.safetensors',manifest['checkpoint_files'])
        self.assertEqual((self.run/'manifest.json').read_bytes(),before)
        self.assertEqual(sha256(self.run/'checkpoints/best/model.safetensors'),weights_before)

    def test_latest_selects_stopped_run_and_rejects_active_training(self):
        with self.assertRaises(ValueError):results.resolve('gpt2','5m','latest',self.root/'runs')
        path,_=results.resolve('gpt2','5m','latest',self.root/'runs',allow_interrupted=True)
        self.assertEqual(path,self.run)
        update_manifest(self.run,status='training')
        with self.assertRaisesRegex(ValueError,'ещё обучается'):
            results.resolve('gpt2','5m','latest',self.root/'runs',allow_interrupted=True)

    def test_unfinished_checkpoint_overwrite_is_rejected(self):
        marker=self.run/'checkpoints/best/training_run.json'
        weights=marker.parent/'model.safetensors'
        future=marker.stat().st_mtime_ns+1_000_000
        os.utime(weights,ns=(future,future))
        with self.assertRaisesRegex(ValueError,'Запись checkpoint не завершена'):
            results.verify(self.run,'gpt2','5m',allow_interrupted=True)

    def test_corrupt_optional_final_does_not_hide_valid_best(self):
        final=self.run/'checkpoints/final'
        shutil.copytree(self.run/'checkpoints/best',final)
        (final/'model.safetensors').write_bytes(b'broken')
        save_json(final/'training_run.json',self.marker)
        manifest=results.verify(self.run,'gpt2','5m',allow_interrupted=True)
        self.assertEqual(manifest['checkpoint_verification']['epochs'],dict(best=2))
        self.assertIn('final',manifest['checkpoint_verification']['unavailable'])

    def test_damaged_data_snapshot_is_still_rejected(self):
        (self.run/'data/train.jsonl').write_text('changed')
        with self.assertRaisesRegex(ValueError,'Контрольная сумма'):
            results.verify(self.run,'gpt2','5m',allow_interrupted=True)

    def test_checkpoint_with_missing_model_parameters_is_rejected(self):
        from safetensors.torch import save_file
        checkpoint=self.run/'checkpoints/best'
        save_file({'transformer.wte.weight':self.model.transformer.wte.weight.detach()},
                  str(checkpoint/'model.safetensors'))
        save_json(checkpoint/'training_run.json',self.marker)
        with self.assertRaisesRegex(ValueError,'Набор параметров'):
            results.verify(self.run,'gpt2','5m',allow_interrupted=True)

    def test_evaluation_opens_saved_best_without_a_final_or_training_manifest_changes(self):
        workflow=importlib.import_module('tasks.03_train_gpt2.src.evaluation_workflow')
        storage=workflow.storage
        original_new=storage.new_run
        settings=dict(training_run=str(self.run),checkpoint='best',evaluation_split='validation',
            offline_scope='selected',device='cpu',batch_size=1,num_threads=1,max_new_tokens=8,
            examples_per_task=1,tasks=['place_table'],world_seeds=[12],world_limit=None,allow_interrupted=True)
        before=(self.run/'manifest.json').read_bytes()
        with patch.object(storage,'new_run',side_effect=lambda *a,**k:
                          original_new(*a,**k,stage_root=self.root/'evaluation-stage')):
            session=workflow.prepare_evaluation('5m',settings)
        workflow.load_model(session)
        self.assertEqual(session.training_manifest['status'],'interrupted')
        self.assertEqual(session.world_seeds,[12])
        saved=json.loads((session.run_dir/'manifest.json').read_text())
        self.assertEqual(saved['training_status'],'interrupted')
        self.assertEqual(saved['checkpoint_verification']['mode'],'computed_after_interruption')
        self.assertEqual((self.run/'manifest.json').read_bytes(),before)
        for key,value in self.model.state_dict().items():
            import torch
            torch.testing.assert_close(session.model.state_dict()[key],value)


if __name__=='__main__':unittest.main()
