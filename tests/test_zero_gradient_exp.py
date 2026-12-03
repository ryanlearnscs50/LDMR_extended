import pytest
import torch
from types import SimpleNamespace
from mmdet3d.models.utils.zero_gradient_exp import zero_gradient_exp
from mmdet3d.models.dense_heads.tr3d_head import TR3DHead


def test_finite_value_gradient_and_gradcheck():
    x=torch.tensor([-4.,0.,2.,10.],dtype=torch.double,requires_grad=True)
    g=torch.tensor([0.,2.,-1.,0.],dtype=torch.double)
    assert torch.equal(zero_gradient_exp(x),torch.exp(x))
    assert torch.equal(torch.autograd.grad(zero_gradient_exp(x),x,g)[0],torch.autograd.grad(torch.exp(x),x,g)[0])
    assert torch.autograd.gradcheck(zero_gradient_exp,(x,))


def test_unused_overflow_zero_active_overflow_preserved():
    x=torch.tensor([101.,101.,2.],requires_grad=True)
    y=zero_gradient_exp(x)
    assert torch.isinf(y[:2]).all()
    g=torch.autograd.grad(y,x,torch.tensor([0.,1.,1.]))[0]
    assert g[0]==0 and torch.isinf(g[1]) and g[2]==torch.exp(x[2])


@pytest.mark.parametrize('incoming',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_incoming_still_rejected(incoming):
    x=torch.tensor([1.],requires_grad=True)
    assert not torch.isfinite(torch.autograd.grad(zero_gradient_exp(x),x,torch.tensor([incoming]))[0]).all()


@pytest.mark.parametrize('enabled',[False,True])
def test_head_opt_in_scopes_dimension_exp_only(enabled):
    raw=torch.tensor([[0.,0.,0.,101.,0.,0.]],requires_grad=True)
    x=SimpleNamespace(decomposition_permutations=[torch.tensor([0])],coordinates=torch.zeros((1,4)))
    head=SimpleNamespace(zero_gradient_bbox_exp=enabled,bbox_conv=lambda x:SimpleNamespace(features=raw),cls_conv=lambda x:SimpleNamespace(features=torch.ones((1,2))),voxel_size=.02)
    original=torch.exp
    boxes,classes,points=TR3DHead._forward_single(head,x)
    assert torch.exp is original and torch.isinf(boxes[0][0,3])
    grad=torch.autograd.grad(boxes[0][0,4],raw)[0]
    assert bool(torch.isfinite(grad).all())==enabled
