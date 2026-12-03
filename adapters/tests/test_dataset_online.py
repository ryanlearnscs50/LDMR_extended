"""Native CPU Runner acceptance for online hook contracts, not CNN/AP evidence."""
from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from mmengine.config import Config
from mmengine.model import BaseModel
from mmengine.runner import Runner
from torch.utils.data import DataLoader

from ldmr_unidet3d import dataset_host
from ldmr_unidet3d import dataset_online
from ldmr_unidet3d.dataset_collection import load_dataset_collection
from ldmr_unidet3d.dataset_replay_host import DatasetLDMRReviewSampler
from ldmr_unidet3d.sequence import sha256
from test_dataset_replay_host import pool, snapshots, identity_collate


def test_measurement_restores_rng_and_mixed_module_modes_on_failure():
    model = torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Dropout())
    model.train();model[0].eval()
    modes=[m.training for m in model.modules()]
    torch.manual_seed(23);np.random.seed(24);random.seed(25)
    expected=(torch.rand(2),np.random.rand(2),random.random())
    torch.manual_seed(23);np.random.seed(24);random.seed(25)
    with pytest.raises(RuntimeError):
        with dataset_online.isolated_measurement(model):
            assert all(not m.training for m in model.modules())
            torch.rand(100);np.random.rand(100);random.random()
            raise RuntimeError('fixture measurement failure')
    assert modes==[m.training for m in model.modules()]
    assert torch.equal(torch.rand(2),expected[0])
    assert np.array_equal(np.random.rand(2),expected[1]) and random.random()==expected[2]


class ScalarTrainingModel(BaseModel):
    """A real differentiable CPU update; no detector predictions are claimed."""
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.tensor(0.))

    def forward(self,inputs=None,data_samples=None,mode="loss"):
        return dict(loss=(self.weight-1).square())

    def train_step(self,data,optim_wrapper):
        loss=(self.weight-1).square()
        optim_wrapper.update_params(loss)
        return dict(loss=loss.detach())


class FixtureObserver:
    def __init__(self,context):
        self.context=context
    def measure(self,model):
        # Measurements deliberately synthetic; test real runner scheduling and
        # original review sampler only. RNG/mode isolation is tested separately.
        dataset=pool()
        step=int(model.weight.item()>0)
        return snapshots(dataset)[step]['seats']
    def close(self):
        pass


def setup_runner(tmp_path,monkeypatch,*,wrong_pool=False,observer=FixtureObserver):
    dataset=pool()
    p=dataset.protocol
    loader=DataLoader(dataset,batch_size=1,num_workers=0,
        sampler=DatasetLDMRReviewSampler(dataset),collate_fn=identity_collate)
    model=ScalarTrainingModel()
    prior=tmp_path/'prior.pth'
    torch.save(dict(state_dict=model.state_dict(),meta=dict(
        dataset_incremental_protocol_id=p.identity,dataset_incremental_stage=1)),prior)
    source=tmp_path/'source.py';source.write_text('fixture source\n')
    context=dict(version=1,protocol_id=p.identity,stage=2,expected_steps=[],
        q_metric='f1',iou_thr=.25,eps=1e-9,seed=200,diagnostic_scene_limit=2,
        inputs={str(prior):sha256(prior)},sources={str(source):sha256(source)},
        seats=[dict(scene_id=r['sample_idx'],save_stage=r['replay_from_stage'],
                    lidar_path=r['lidar_path']) for r in dataset.ldmr_records])
    if wrong_pool:context['seats'].pop()
    plan=tmp_path/'context.json';plan.write_text(json.dumps(context))
    hook=dataset_online.DatasetLDReviewHook(str(plan),sha256(plan),p.classes,4,allow_diagnostic=True)
    monkeypatch.setattr(dataset_online,'DatasetLDObserver',observer)
    runner=Runner(model=model,default_scope='mmdet3d',work_dir=str(tmp_path/'run'),train_dataloader=loader,
        train_cfg=dict(by_epoch=True,max_epochs=4),optim_wrapper=dict(optimizer=dict(type='SGD',lr=.1)),
        custom_hooks=[hook],default_hooks=dict(checkpoint=None,logger=None),
        load_from=str(prior),cfg=Config(dict(load_from=str(prior))))
    return runner,hook


def test_actual_cpu_runner_saves_initialization_reviews_and_seals_complete_collection(tmp_path,monkeypatch):
    runner,hook=setup_runner(tmp_path,monkeypatch)
    runner.train()
    assert runner.model.weight.item()>0
    assert [s['step'] for s in hook.snapshots]==hook.steps
    assert len(hook.reviews)==len(hook.steps)-2
    assert hook.sampler.review_k==len(hook.reviews)-1
    zero=torch.load(hook.output/'epoch_0.pth',map_location='cpu')
    final=torch.load(hook.output/f'epoch_{hook.steps[-1]}.pth',map_location='cpu')
    assert zero['state_dict']['weight'].item()==0
    assert final['state_dict']['weight'].item()>0
    assert zero['meta']['epoch']==0 and zero['meta']['dataset_initialized_from_stage']==1
    assert final['meta']['epoch']==4
    accepted=load_dataset_collection(hook.output,hook.protocol,2,expected_steps=hook.steps,
        expected_complete_sha256=sha256(hook.output/'complete.json'),allow_diagnostic=True)
    assert len(accepted['snapshots'])==len(hook.steps)
    # A self-consistent reseal of a wrong review schedule still cannot replace
    # the original deterministic sampler semantics.
    complete=json.loads((hook.output/'complete.json').read_text())
    review_name=next(iter(complete['online_reviews']))
    original_review=(hook.output/review_name).read_text()
    review=json.loads(original_review);review['indices']=[0]*len(review['indices'])
    (hook.output/review_name).write_text(json.dumps(review))
    complete['online_reviews'][review_name]=sha256(hook.output/review_name)
    (hook.output/'complete.json').write_text(json.dumps(complete))
    with pytest.raises(ValueError,match='original LD-drop sampler'):
        load_dataset_collection(hook.output,hook.protocol,2,expected_steps=hook.steps,
            expected_complete_sha256=sha256(hook.output/'complete.json'),allow_diagnostic=True)
    (hook.output/review_name).write_text(original_review)
    complete['online_reviews'][review_name]=sha256(hook.output/review_name)
    (hook.output/'complete.json').write_text(json.dumps(complete))
    with pytest.raises(ValueError,match='diagnostic'):
        load_dataset_collection(hook.output,hook.protocol,2,expected_steps=hook.steps,
            expected_complete_sha256=sha256(hook.output/'complete.json'))


def test_wrong_training_pool_fails_before_optimizer_update(tmp_path,monkeypatch):
    runner,hook=setup_runner(tmp_path,monkeypatch,wrong_pool=True)
    with pytest.raises(ValueError,match='exact native training pool'):
        runner.train()
    assert runner.model.weight.item()==0
    assert not (Path(runner.work_dir)/'dataset_ld/complete.json').exists()


def test_failed_online_measurement_never_seals_partial_training(tmp_path,monkeypatch):
    class BrokenObserver(FixtureObserver):
        def measure(self,model):
            if model.weight.item()>0:
                raise RuntimeError('fixture inference failed')
            return super().measure(model)
    runner,hook=setup_runner(tmp_path,monkeypatch,observer=BrokenObserver)
    with pytest.raises(RuntimeError,match='inference failed'):
        runner.train()
    assert not (hook.output/'complete.json').exists()
