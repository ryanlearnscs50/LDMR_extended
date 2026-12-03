import torch
from mmdet3d.structures import DepthInstance3DBoxes
from ldmr_cdcil.joint_host import CDCILJointUniDet3D
from unidet3d.unidet3d import UniDet3D


def test_empty_targets_and_native_nonempty_parity():
    model=object.__new__(CDCILJointUniDet3D)
    points=torch.randn(24,3)
    empty=DepthInstance3DBoxes(torch.zeros(0,6),box_dim=6,with_yaw=False)
    masks=model.get_targets(points,empty,6)
    assert masks.shape==(0,24) and masks.dtype==torch.bool
    for n in (1,3,10):
        boxes=DepthInstance3DBoxes(torch.cat([torch.randn(n,3),torch.ones(n,3)],1),box_dim=6,with_yaw=False)
        assert torch.equal(model.get_targets(points,boxes,6),UniDet3D.get_targets(model,points,boxes,6))


def test_empty_gt_native_criterion_has_finite_background_gradient():
    from mmdet3d.registry import MODELS
    from unidet3d.structures import InstanceData_
    from incremental.config_builders import load_joint_cfg
    cfg = load_joint_cfg()
    criterion=MODELS.build(cfg.model.criterion)
    cls=torch.randn(12,19,requires_grad=True)
    gt=InstanceData_(labels_3d=torch.zeros(0,dtype=torch.long),query_masks=torch.zeros(0,12,dtype=torch.bool),bboxes_3d=DepthInstance3DBoxes(torch.zeros(0,6),box_dim=6,with_yaw=False))
    loss=criterion.get_layer_loss(dict(cls_preds=[cls],bboxes=[torch.ones(12,6)]),[gt],['scannet'])
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(cls.grad).all() and cls.grad.abs().sum()>0
