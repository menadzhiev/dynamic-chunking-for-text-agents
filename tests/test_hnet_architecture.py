"""Portable architecture, exact checkpoint restoration and pinned-author CPU parity."""
from pathlib import Path
from copy import deepcopy
import importlib
import json
import tempfile
import unittest
from unittest.mock import patch
import torch
import yaml

from shared.experiment_tools import config
model=importlib.import_module('tasks.04_train_hnet.src.model')
architecture=importlib.import_module('tasks.04_train_hnet.src.architecture')


def tiny():
    c=model.load_config();c.update(arch_layout=['m1',['T1'],'m1'],d_model=[32,64],
        d_intermediate=[0,128],n_positions=512)
    c['attn_cfg'].update(num_heads=[1,2],rotary_emb_dim=[32,32],window_size=[-1,-1])
    c['ssm_cfg'].update(d_state=4,chunk_size=16)
    return c


class HNetArchitectureTests(unittest.TestCase):
    def test_full_model_templates_match_pinned_author(self):
        from hnet_cpu_reference import load
        torch.set_num_threads(2)
        author = load()
        for size, count in (('5m', 5780656), ('10m', 9977008)):
            with self.subTest(size=size), torch.no_grad():
                values = model.load_config(size)
                portable = model.create_model(config=values).eval()
                reference = author(architecture.backbone_config(values)).eval()
                self.assertEqual(sum(p.numel() for p in portable.parameters()), count)
                self.assertEqual({k: tuple(v.shape) for k, v in portable.state_dict().items()},
                                 {k: tuple(v.shape) for k, v in reference.state_dict().items()})
                reference.load_state_dict(portable.state_dict(), strict=True)
                ids = torch.tensor([[0, 80, 81, 82, 1]])
                mask = torch.ones_like(ids, dtype=torch.bool)
                torch.testing.assert_close(portable(ids).logits, reference(ids, mask=mask).logits,
                                           atol=2e-5, rtol=2e-4)

    def test_pinned_author_model_has_identical_parameters_logits_and_gradients(self):
        from hnet_cpu_reference import load
        torch.set_num_threads(2)
        values=tiny();portable=model.create_model(config=values)
        reference=load()(architecture.backbone_config(values))
        self.assertEqual({k:tuple(v.shape) for k,v in portable.state_dict().items()},
                         {k:tuple(v.shape) for k,v in reference.state_dict().items()})
        reference.load_state_dict(portable.state_dict(),strict=True)
        ids=torch.randint(3,259,(1,23));mask=torch.ones_like(ids,dtype=torch.bool)
        a=portable(ids).logits;b=reference(ids,mask=mask).logits
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)
        (a.square().mean()).backward();(b.square().mean()).backward()
        for (name,p),(other,q) in zip(portable.named_parameters(),reference.named_parameters()):
            self.assertEqual(name,other)
            if p.grad is not None or q.grad is not None:
                torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=5e-3,msg=name)

    def test_upstream_named_weights_load_locally_without_cuda_or_current_templates(self):
        from hnet_cpu_reference import load
        cfg=tiny();reference=load()(architecture.backbone_config(cfg))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'config.json').write_text(json.dumps(cfg));torch.save(reference.state_dict(),p/'model.pt')
            with patch.object(model,'load_config',side_effect=AssertionError('No template reads')):
                loaded=model.HNetLM.from_pretrained(p)
            ids=torch.randint(3,259,(1,15));mask=torch.ones_like(ids,dtype=torch.bool)
            torch.testing.assert_close(loaded(ids).logits,reference(ids,mask=mask).logits,atol=2e-5,rtol=2e-4)



    def test_checkpoint_architecture_integrity_and_legacy_32_head_weights(self):
        values=tiny();values['implementation']='goombalab_hnet_pytorch_backend_v1';values['ssm_cfg'].pop('headdim')
        x=model.create_model(config=values);self.assertEqual(x.config.ssm_cfg['headdim'],32)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model';x.save_pretrained(p)
            y=model.HNetLM.from_pretrained(p)
            self.assertEqual(y.config.ssm_cfg['headdim'],32)
            state=x.state_dict();legacy={k.replace('.mixer.conv1d.','.mixer.conv.').replace('.mixer.Wqkv.','.mixer.qkv.').replace('.mlp.fc','.fc'):v for k,v in state.items()}
            (p/'checkpoint.json').unlink();torch.save(legacy,p/'model.pt')
            model.HNetLM.from_pretrained(p)
            # Metadata protects new checkpoints against accidental architectural edits.
            q=Path(tmp)/'new';model.create_model(config=tiny()).save_pretrained(q)
            cfg=json.loads((q/'config.json').read_text());cfg['ssm_cfg']['headdim']=32;(q/'config.json').write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'Архитектура'):model.HNetLM.from_pretrained(q)







class CloudPortableTests(unittest.TestCase):
    def test_one_portable_implementation_on_all_platforms(self):
        stage=config.PROJECT_ROOT/'tasks/04_train_hnet'
        source=stage/'templates/experiment/experiment.yaml'
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'experiment.yaml';m=yaml.safe_load(source.read_text())
            self.assertNotIn('backend',m['model'])
            for platform in ('local','kaggle','colab'):
                m['platform']=platform;p.write_text(yaml.safe_dump(m))
                cfg=config.load(p)
                self.assertNotIn('backend',cfg)
                self.assertEqual(cfg['model_config']['ssm_cfg']['headdim'],64)
            m['model']['backend']='upstream_cuda';p.write_text(yaml.safe_dump(m))
            with self.assertRaisesRegex(ValueError,'Выбор backend удалён'):config.load(p)

    def test_kaggle_and_colab_ship_portable_without_native_extension_requirements(self):
        import shutil,zipfile
        from shared.experiment_tools import packaging
        stage=config.PROJECT_ROOT/'tasks/04_train_hnet'
        for platform in ('kaggle','colab'):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory(prefix='test_bundle_',dir=stage/'experiments') as tmp:
                exp=Path(tmp);shutil.copytree(stage/'templates/experiment',exp,dirs_exist_ok=True)
                payload=exp/'fixture.zip';payload.write_bytes(b'dataset bytes')
                p=exp/'experiment.yaml';m=yaml.safe_load(p.read_text());m['platform']=platform
                m['data']['archive']=str(payload);p.write_text(yaml.safe_dump(m))
                archive,notebook=packaging.build(config.load(exp))
                self.assertEqual(notebook.parent.name,platform)
                with zipfile.ZipFile(archive) as z:
                    manifest=json.loads(z.read('manifest.json'))
                    self.assertEqual(manifest['implementation'],'hnet_portable')
                    self.assertNotIn('backend',manifest)
                    frozen=yaml.safe_load(z.read('code/'+manifest['experiment_path']+'/experiment.yaml'))
                    self.assertNotIn('backend',frozen['model'])
                    self.assertIn('code/tasks/04_train_hnet/src/portable/__init__.py',z.namelist())
                    self.assertFalse(any('upstream_cuda' in name or '/src/backends/' in name for name in z.namelist()))
                    requirements=z.read('code/tasks/04_train_hnet/requirements.txt').decode()
                    self.assertNotIn('flash-attn',requirements);self.assertNotIn('mamba_ssm',requirements)
                n=json.loads(notebook.read_text())
                self.assertFalse(any('backend=manifest' in ''.join(c['source']) for c in n['cells']))


if __name__=='__main__':unittest.main()
