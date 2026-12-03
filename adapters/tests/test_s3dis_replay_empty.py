from copy import deepcopy
import numpy as np
import torch
from ldmr_unidet3d.dataset_transforms import DatasetReplayS3DISMapping, DatasetBoxesFromMasks
from mmdet3d.structures import DepthPoints
from unidet3d.transforms_3d import PointDetClassMappingS3DIS


def sample(labels):
    return dict(pts_instance_mask=np.array([0,0,1,1]),
                pts_semantic_mask=np.array(labels), sp_pts_mask=np.array([0,0,1,1]),
                points=DepthPoints(torch.tensor([[0.,0.,0.],[1.,1.,1.],[2.,2.,2.],[3.,3.,3.]]),points_dim=3))


def test_empty_native_targets_keep_points_and_empty_boxes():
    row=sample([0,0,1,1]);points=row['points']
    got=DatasetReplayS3DISMapping([7,8])(row)
    assert got['points'] is points
    assert got['gt_labels_3d'].shape==(0,)
    assert got['gt_sp_masks'].shape==(0,2)
    assert (got['pts_instance_mask']==-1).all()
    got=DatasetBoxesFromMasks()(got)
    assert len(got['gt_bboxes_3d']) == 0
    assert not got['gt_bboxes_3d'].with_yaw


def test_nonempty_native_outputs_are_unchanged():
    row=sample([7,7,8,8])
    expected=PointDetClassMappingS3DIS([7,8])(deepcopy(row))
    got=DatasetReplayS3DISMapping([7,8])(deepcopy(row))
    for key in ('gt_labels_3d','gt_sp_masks'):
        assert torch.equal(got[key],expected[key])
    assert np.array_equal(got['pts_instance_mask'],expected['pts_instance_mask'])
