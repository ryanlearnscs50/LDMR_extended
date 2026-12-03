import torch
import pytest
from ldmr_cdcil.tr3d_joint_head import CanonicalJointLoss


def test_canonical_joint_focal_loss_has_no_unannotated_gradients():
    from mmdet.models.losses import FocalLoss
    native=FocalLoss(use_sigmoid=True,reduction='none')
    wrapped=CanonicalJointLoss(native);wrapped.indices=[3,1]
    logits=torch.zeros(3,5,requires_grad=True)
    targets=torch.tensor([3,1,5])
    actual=wrapped(logits,targets)
    expected=native(logits[:,[3,1]],torch.tensor([0,1,2]))
    torch.testing.assert_allclose(actual,expected)
    actual.sum().backward()
    assert not torch.count_nonzero(logits.grad[:,[0,2,4]])
    assert torch.count_nonzero(logits.grad[:,[1,3]])==6
    assert wrapped.state_dict()==native.state_dict()


def test_canonical_joint_loss_fails_without_scene_context():
    wrapped=CanonicalJointLoss(torch.nn.Identity())
    with pytest.raises(ValueError):wrapped(torch.zeros(1,5),torch.tensor([1]))
