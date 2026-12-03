from copy import deepcopy
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from mmengine.structures import InstanceData
from mmdet3d.structures import DepthInstance3DBoxes
from unidet3d.structures import InstanceData_
from incremental.model import UniDet3DIncremental
from ldmr_cdcil.mask_pseudo import CDCILMaskPseudoUniDet3D, mask_pseudo_pipeline
from ldmr_cdcil.contract import stage_spec
from ldmr_cdcil.contexts import prediction_context


def boxes(rows):
    return DepthInstance3DBoxes(torch.tensor(rows,dtype=torch.float32).reshape(-1,6),box_dim=6,with_yaw=False,origin=(.5,.5,.5))


def model():
    m=CDCILMaskPseudoUniDet3D.__new__(CDCILMaskPseudoUniDet3D)
    torch.nn.Module.__init__(m)
    m.query_thr=100
    m.train_cfg=NS(topk=1)
    m.cdcil_stage=3
    m.cdcil_teacher_context=prediction_context(2,['s3dis'])
    return m


def target(pseudo=True):
    gt=InstanceData_(bboxes_3d=boxes([[0,0,0,1,1,1]]),labels_3d=torch.tensor([stage_spec(3)['classes'].index('chair')]),
        sp_masks=torch.tensor([[True,True,False,False]]),sp_centers=torch.tensor([[0.,0,0],[1,0,0],[10,0,0],[11,0,0]]))
    if pseudo:
        gt.cdcil_pseudo=InstanceData(bboxes_3d=boxes([[10,0,0,1,1,1]]),
            labels_3d=torch.tensor([stage_spec(2)['classes'].index('cabinet')]),scores_3d=torch.ones(1))
    return gt


@pytest.mark.parametrize('threshold',[100,2])
def test_preserve_native_gt_rows_and_select_queries_once(monkeypatch,threshold):
    m=model();m.query_thr=threshold;gt=target();original=deepcopy(gt);calls=[]
    native=UniDet3DIncremental._select_queries
    def spy(self,x,gts):
        calls.append(1)
        return native(self,x,gts)
    monkeypatch.setattr(UniDet3DIncremental,'_select_queries',spy)
    _,_,out=m._select_queries([torch.arange(8).reshape(4,2).float()],[gt])
    assert calls==[1]
    gt=out[0]
    assert torch.equal(gt.bboxes_3d.tensor[:1],original.bboxes_3d.tensor)
    assert torch.equal(gt.labels_3d[:1],original.labels_3d)
    assert torch.equal(gt.sp_masks[:1],original.sp_masks)
    assert gt.sp_masks[1].tolist()==[False,False,True,False]
    assert gt.labels_3d[1]==stage_spec(3)['classes'].index('cabinet')
    assert gt.query_masks.shape==(2,min(4,threshold))
    assert 'cdcil_pseudo' not in gt


@pytest.mark.parametrize('with_field',[True,False])
def test_empty_pseudo_is_exact_native_query_path(with_field):
    m=model();m.query_thr=2;gt=target(False)
    if with_field:
        gt.cdcil_pseudo=InstanceData(bboxes_3d=boxes([]),labels_3d=torch.empty(0,dtype=torch.long),scores_3d=torch.empty(0))
    original=target(False);x=[torch.arange(8).reshape(4,2).float()]
    torch.manual_seed(23);a=m._select_queries(x,[gt]);state=torch.get_rng_state()
    torch.manual_seed(23);b=UniDet3DIncremental._select_queries(m,x,[original])
    assert torch.equal(state,torch.get_rng_state())
    for key in ('labels_3d','sp_masks','sp_centers','query_masks'):
        assert torch.equal(getattr(a[2][0],key),getattr(b[2][0],key))
    assert torch.equal(a[0][0],b[0][0])


def test_conflicting_or_current_annotated_pseudo_does_not_replace_gt():
    m=model();gt=target()
    gt.cdcil_pseudo.bboxes_3d=boxes([[0,0,0,1,1,1]])
    m._select_queries([torch.ones(4,2)],[gt])
    assert len(gt.labels_3d)==1
    gt=target();gt.cdcil_pseudo.labels_3d[:]=stage_spec(2)['classes'].index('chair')
    m._select_queries([torch.ones(4,2)],[gt])
    assert len(gt.labels_3d)==1


def test_pipeline_preserves_native_steps_and_refuses_elastic_deformation():
    from incremental.config_builders import load_joint_cfg,dataset_registry,stage_train_entries
    reg=dataset_registry(load_joint_cfg())
    for entry in stage_train_entries(reg,'s3dis',3):
        original=deepcopy(entry['pipeline']);out=mask_pseudo_pipeline(original,dict(stage=3))
        stripped=[s for s in out if s['type']!='CDCILLoadMaskPseudo']
        stripped[-1]['type']='Pack3DDetInputs_'
        assert stripped==original
        broken=deepcopy(original)
        next(s for s in broken if s['type']=='ElasticTransfrom')['p']=1.
        with pytest.raises(ValueError,match='elastic'):mask_pseudo_pipeline(broken,dict(stage=3))


@pytest.mark.parametrize('elastic',[False,True])
def test_loss_owns_scratch_samples_and_uses_reference_coordinate_shift(monkeypatch,elastic):
    from mmdet3d.structures import Det3DDataSample, PointData
    m=model();m.voxel_size=.02
    m.decoder=NS(datasets=['s3dis'],datasets_cls_idxs=[list(range(28))+[-1]],
                 outs_cls=[None,None,NS(out_features=29)])
    m.bbox_by_mask=[True];m.target_by_distance=[False]
    sample=Det3DDataSample(metainfo=dict(lidar_path='/data/s3dis/scene.bin'))
    sample.gt_instances_3d=target(False)
    sample.gt_pts_seg=PointData(sp_pts_mask=torch.tensor([0,1]))
    sample.cdcil_pseudo_instances=target().cdcil_pseudo
    before=deepcopy(sample)
    points=torch.tensor([[2.,3,4,0,0,0],[3,4,5,0,0,0]])
    inputs=dict(points=[points])
    if elastic: inputs['elastic_coords']=[points[:,:3]/m.voxel_size]
    def fake_loss(self,batch,samples,**kwargs):
        assert samples[0] is not sample
        pseudo=samples[0].gt_instances_3d.cdcil_pseudo
        assert torch.allclose(pseudo.bboxes_3d.gravity_center,torch.tensor([[8.,-3,-4]]))
        samples[0].gt_pts_seg.sp_pts_mask+=100
        return {'loss':torch.tensor(1.)}
    monkeypatch.setattr(UniDet3DIncremental,'loss',fake_loss)
    assert m.loss(inputs,[sample])['loss']==1
    assert torch.equal(sample.gt_pts_seg.sp_pts_mask,before.gt_pts_seg.sp_pts_mask)
    assert torch.equal(sample.cdcil_pseudo_instances.bboxes_3d.tensor,before.cdcil_pseudo_instances.bboxes_3d.tensor)
    assert 'cdcil_pseudo' not in sample.gt_instances_3d


@pytest.mark.parametrize('yaw',[0.,.2])
def test_load_host_zero_yaw_storage_but_reject_oriented_teacher(tmp_path,yaw):
    from ldmr_cdcil.mask_pseudo import CDCILLoadMaskPseudo
    path=tmp_path/'s3dis'/'scene.bin'
    transform=CDCILLoadMaskPseudo.__new__(CDCILLoadMaskPseudo)
    transform.payload=dict(predictions={str(path):dict(boxes=[[1,2,3,1,1,1,yaw]],labels=[0],scores=[1.])})
    sample=dict(lidar_path=str(path))
    if yaw:
        with pytest.raises(ValueError,match='axis-aligned'):transform(sample)
    else:
        out=transform(sample)
        assert not out['gt_bboxes_3d'].with_yaw
        assert torch.equal(out['gt_bboxes_3d'].gravity_center,torch.tensor([[1.,2,3]]))
        with pytest.raises(ValueError,match='unmodified'):transform(out)
