"""Invalid updates must stop before AdamW state or parameters change."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mmcv.runner import OptimizerHook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from ldmr_tr3d.finite_optimizer import FiniteOptimizerHook


def runner(tmp_path):
    model = torch.nn.Linear(2, 1)
    return SimpleNamespace(model=model, optimizer=torch.optim.AdamW(model.parameters(), lr=.001),
        log_buffer=SimpleNamespace(update=lambda *args: None), work_dir=str(tmp_path), epoch=2, iter=7)


def test_finite_updates_match_original_exactly(tmp_path):
    a, b = runner(tmp_path), runner(tmp_path)
    b.model.load_state_dict(a.model.state_dict())
    for _ in range(3):
        for r, hook in ((a, OptimizerHook(grad_clip=dict(max_norm=10, norm_type=2))),
                        (b, FiniteOptimizerHook(grad_clip=dict(max_norm=10, norm_type=2)))):
            r.outputs = dict(loss=r.model(torch.tensor([[2., 3.]])).square().sum(), num_samples=1)
            hook.after_train_iter(r)
        for x,y in zip(a.model.parameters(), b.model.parameters()):
            assert torch.equal(x,y)
        for key, state in a.optimizer.state_dict()['state'].items():
            for name, x in state.items():
                assert torch.equal(x, b.optimizer.state_dict()['state'][key][name])
    assert not (tmp_path/'optimizer_failure.json').exists()


@pytest.mark.parametrize('failure', ['nan_loss', 'inf_loss', 'finite_loss_bad_gradient', 'norm_overflow'])
def test_invalid_updates_leave_weights_and_optimizer_untouched(tmp_path, failure):
    r=runner(tmp_path)
    before={k:v.clone() for k,v in r.model.state_dict().items()}
    if failure=='finite_loss_bad_gradient':
        # sqrt(0) has finite forward value and nonfinite derivative.
        loss=(r.model.weight-r.model.weight.detach()).sqrt().sum()
    elif failure=='norm_overflow':
        loss=(r.model.weight*1e30).sum()
    else:
        loss=r.model.weight.sum()*float('nan' if failure=='nan_loss' else 'inf')
    r.outputs=dict(loss=loss, num_samples=1)
    with pytest.raises((RuntimeError,FloatingPointError)):
        FiniteOptimizerHook(grad_clip=dict(max_norm=10,norm_type=2)).after_train_iter(r)
    assert not r.optimizer.state
    assert all(torch.equal(before[k],v) for k,v in r.model.state_dict().items())
    receipt=json.loads((tmp_path/'optimizer_failure.json').read_text())
    assert (receipt['epoch'],receipt['iteration'])==(3,8)
    if failure=='finite_loss_bad_gradient':assert 'weight' in receipt['nonfinite_gradient_parameters']


@pytest.mark.parametrize('clip', [None, {}, {'max_norm':10,'error_if_nonfinite':False}])
def test_cannot_disable_gradient_guard(clip):
    with pytest.raises(ValueError):FiniteOptimizerHook(grad_clip=clip)
