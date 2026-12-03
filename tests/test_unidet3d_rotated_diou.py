"""Real rotated DIoU algebra against an independent 3D oracle on CPU.

Only the CUDA polygon-intersection primitive is replaced for zero-yaw boxes.
The model's real corner conversion, height overlap and DIoU code execute.
"""
import importlib
import torch
import pytest

native = importlib.import_module('unidet3d.rotated_iou_loss')
corrected = importlib.import_module('ldmr_unidet3d.rotated_diou')


def rectangle_intersection(a, b):
    lower = torch.maximum(a.min(dim=-2).values, b.min(dim=-2).values)
    upper = torch.minimum(a.max(dim=-2).values, b.max(dim=-2).values)
    return (upper-lower).clamp(min=0).prod(dim=-1), None


def oracle(a, b):
    alo, ahi = a[..., :3]-a[..., 3:6]/2, a[..., :3]+a[..., 3:6]/2
    blo, bhi = b[..., :3]-b[..., 3:6]/2, b[..., :3]+b[..., 3:6]/2
    intersection=(torch.minimum(ahi,bhi)-torch.maximum(alo,blo)).clamp(min=0).prod(-1)
    union=a[..., 3:6].prod(-1)+b[..., 3:6].prod(-1)-intersection
    diagonal=(torch.maximum(ahi,bhi)-torch.minimum(alo,blo)).square().sum(-1)
    return intersection/union-(a[..., :3]-b[..., :3]).square().sum(-1)/diagonal


@pytest.fixture(autouse=True)
def cpu_intersection(monkeypatch):
    monkeypatch.setattr(native,'oriented_box_intersection_2d',rectangle_intersection)
    monkeypatch.setattr(corrected,'oriented_box_intersection_2d',rectangle_intersection)


def test_vertical_disjoint_boxes_receive_center_gradient():
    a=torch.tensor([[[0.,0.,3.,2.,2.,2.,0.]]],requires_grad=True)
    b=torch.tensor([[[0.,0.,0.,2.,2.,2.,0.]]])
    old=native.diff_diou_rotated_3d(a,b)
    new=corrected.diff_diou_rotated_3d(a,b)
    assert old.item()==0
    torch.testing.assert_close(new,torch.tensor([[-9./33.]]))
    assert torch.autograd.grad(old,a,retain_graph=True)[0][0,0,2].item()==0
    assert torch.autograd.grad(new,a)[0][0,0,2].item()<0


def test_same_center_width_error_is_not_center_distance():
    a=torch.tensor([[[0.,0.,0.,4.,2.,2.,0.]]])
    b=torch.tensor([[[0.,0.,0.,2.,2.,2.,0.]]])
    torch.testing.assert_close(corrected.diff_diou_rotated_3d(a,b),torch.tensor([[.5]]))
    torch.testing.assert_close(native.diff_diou_rotated_3d(a,b),torch.tensor([[1./3.]]))


def test_full_3d_oracle_and_gradients_for_population():
    generator=torch.Generator().manual_seed(201)
    a=torch.cat([torch.randn(3,64,3,generator=generator,dtype=torch.float64),
                 .2+3*torch.rand(3,64,3,generator=generator,dtype=torch.float64),
                 torch.zeros(3,64,1,dtype=torch.float64)],-1).requires_grad_()
    b=torch.cat([torch.randn(3,64,3,generator=generator,dtype=torch.float64),
                 .2+3*torch.rand(3,64,3,generator=generator,dtype=torch.float64),
                 torch.zeros(3,64,1,dtype=torch.float64)],-1)
    actual=corrected.diff_diou_rotated_3d(a,b);expected=oracle(a,b)
    torch.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-10)
    actual_grad=torch.autograd.grad(actual.sum(),a,retain_graph=True)[0]
    expected_grad=torch.autograd.grad(expected.sum(),a)[0]
    torch.testing.assert_close(actual_grad[...,:6],expected_grad[...,:6],rtol=1e-9,atol=1e-9)


def test_registry_loss_and_matcher_broadcast_shapes():
    from mmdet3d.registry import MODELS
    loss=MODELS.build(dict(type='LDMRRotatedIoU3DLoss',mode='diou',reduction='none'))
    a=torch.tensor([[0.,0.,3.,2.,2.,2.,0.],[0.,0.,0.,4.,2.,2.,0.]])
    b=torch.tensor([[0.,0.,0.,2.,2.,2.,0.],[0.,0.,0.,2.,2.,2.,0.]])
    torch.testing.assert_close(loss(a,b),1-oracle(a,b))
    aa=a[:,None].expand(2,2,7);bb=b[None].expand(2,2,7)
    torch.testing.assert_close(loss(aa,bb),1-oracle(aa,bb))
