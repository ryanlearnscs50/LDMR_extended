import numpy as np
import pytest
import torch
from mmdet3d.core.points import DepthPoints
from ldmr_cdcil.tr3d_dataset import CDCILTR3DDataset
from ldmr_cdcil.tr3d_configuration import build_train_loader,pipeline
from ldmr_cdcil.tr3d_transforms import CDCILTR3DPointSample,CDCILTR3DColor
from ldmr_cdcil.contract import stage_spec


@pytest.mark.parametrize('stage',range(1,7))
def test_reference_sampler_padding_and_partial_final_batch(stage):
    n=stage_spec(stage)['samples_per_epoch']
    loaders=[build_train_loader(list(range(n)),rank=r,seed=17,workers=0) for r in (0,1)]
    shards=[list(x.sampler) for x in loaders]
    assert len(shards[0])==len(shards[1])==(n+1)//2
    assert set(shards[0]+shards[1])==set(range(n))
    assert all(len(x)==stage_spec(stage)['steps_per_epoch'] for x in loaders)
    for loader in loaders:loader.sampler.set_epoch(1)
    assert list(loaders[0].sampler)!=shards[0]
    assert sum(len(batch) for batch in loaders[0])==(n+1)//2


def test_partition_draws_from_full_entry_and_never_crosses_area(monkeypatch):
    ds=object.__new__(CDCILTR3DDataset)
    ds.stage=3;ds.test_mode=False;ds.groups=[[0,1,2,3],[4,5,6]];ds.ends=[1,2]
    ds.prepare_train_data=lambda index:index
    monkeypatch.setattr(np.random,'randint',lambda low,high:high-1)
    assert ds[0]==3 and ds[1]==6
    with pytest.raises(IndexError):ds[2]


def test_scannet_uses_sampler_index_without_extra_scene_draw(monkeypatch):
    ds=object.__new__(CDCILTR3DDataset)
    ds.stage=1;ds.test_mode=False;ds.ends=[4];ds.prepare_train_data=lambda index:index
    def forbidden(*args):raise AssertionError('unexpected random scene')
    monkeypatch.setattr(np.random,'randint',forbidden)
    assert ds[3]==3


def test_native_capped_replacement_sampling_and_arkit_color_chain():
    values=torch.arange(30,dtype=torch.float32).reshape(5,6)
    points=DepthPoints(values.clone(),points_dim=6,attribute_dims={'color':[3,4,5]})
    np.random.seed(12);expected=np.random.choice(range(5),5)
    np.random.seed(12);out=CDCILTR3DPointSample(10)({'points':points})
    assert torch.equal(out['points'].tensor,values[expected])
    rgb=DepthPoints(torch.tensor([[0.,0.,0.,0.,.5,1.]]),points_dim=6,attribute_dims={'color':[3,4,5]})
    result={'points':rgb}
    CDCILTR3DColor([0,0,0],[255,255,255],True)(result)
    CDCILTR3DColor([127.5]*3,127.5)(result)
    assert torch.equal(rgb.color,torch.tensor([[-1.,0.,1.]]))


def test_unmapped_native_transform_fails_closed():
    with pytest.raises(ValueError,match='unmapped'):
        pipeline([dict(type='NewReferenceAugmentation')],['chair'],True)


def test_test_pipeline_retains_legacy_outer_augmentation_dimension():
    native=[dict(type='LoadPointsFromFile'),dict(type='GlobalAlignment'),
        dict(type='MultiScaleFlipAug3D',transforms=[dict(type='NormalizePointsColor_',color_mean=[127.5]*3)])]
    result=pipeline(native,['chair'],False)
    assert [t['type'] for t in result]==['LoadPointsFromFile','GlobalAlignment','MultiScaleFlipAug3D']
    assert result[-1]['flip'] is False
    assert result[-1]['transforms'][-1]['keys']==['points']
